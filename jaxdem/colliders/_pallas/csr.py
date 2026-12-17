# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Pallas Triton CSR kernels: variable-length force evaluation & history remap."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Callable

import jax
import jax.numpy as jnp

from dataclasses import replace

from .config import (
    has_manual_axes,
    is_pallas_enabled,
    pl,
    platform_dispatch,
    shape_dtype,
    triton_compiler_params,
)
from .refs import (
    ArgPack,
    PackLayout,
    RefView,
    batched_pallas,
    store1,
    store_vec,
    triton_cross,
)
from .triton_jaxpr import (
    ForceSpec,
    _count_jaxpr_eqns,
    compile_force_spec,
    eval_force_pair,
    eval_force_pre,
)

if TYPE_CHECKING:  # pragma: no cover
    from ...state import State
    from ...system import System

_CSR_BLOCK = 32
_REMAP_BLOCK = 32
_MAX_ROUTER_SPLIT_ENTRIES = 16


def _extract_router_entries(
    force_model: Any, dim: int
) -> list[tuple[int, int, Any, int, int]] | None:
    """Return non-empty upper-triangle ``(a, b, law, hist_off, hist_w)`` for a ``ForceRouter``."""
    from ...forces.law_combiner import LawCombiner
    from ...forces.router import ForceRouter

    # Per-entry kernels evaluate the table laws directly, which is the router's
    # force only when a subclass does not override it.
    if (
        not isinstance(force_model, ForceRouter)
        or type(force_model).force is not ForceRouter.force
    ):
        return None
    S = len(force_model.table)
    if S < 2:
        return None
    entries: list[tuple[int, int, Any, int, int]] = []
    offset = 0
    for a in range(S):
        for b in range(a, S):
            law = force_model.table[a][b]
            width = math.prod(law.history_shape(dim))
            is_empty = isinstance(law, LawCombiner) and len(law.laws) == 0
            if not is_empty:
                entries.append((a, b, law, offset, width))
            offset += width
    if len(entries) > _MAX_ROUTER_SPLIT_ENTRIES:
        return None
    return entries


def _run_pallas_csr_forces(
    fspec: ForceSpec,
    layout: PackLayout,
    N: int,
    args: tuple[Any, ...],
    batched: tuple[bool, ...],
    batch_size: int,
    *,
    species_pair: tuple[int, int] | None = None,
    hist_offset: int = 0,
    hist_stride: int | None = None,
    add_prev_f: bool = False,
    add_prev_t: bool = False,
    add_clump_torque: bool = True,
) -> tuple[jax.Array, ...]:
    """Launch Triton CSR force kernel (1D unbatched or 2D batched) for any ``ForceModel``."""
    dim, ang_dim, t_dim = fspec.dim, fspec.ang_dim, fspec.torque_width
    has_batch = batch_size > 0
    dtype = fspec.out_dtype
    cap = args[layout.index["nbr"]].shape[-1]
    write_hist = fspec.has_history and fspec.advance_history
    emit_torque = fspec.has_torque or (add_clump_torque and not fspec.only_spheres)
    alias_f = "f_acc" in layout.index
    alias_t = emit_torque and ("t_acc" in layout.index)
    h_stride = fspec.hist_width if hist_stride is None else hist_stride
    skip_empty_pair_warp = species_pair is not None and (
        species_pair[0] != species_pair[1]
        or _count_jaxpr_eqns(fspec.compiled.closed_jaxpr.jaxpr) > 16
    )

    f_shape = (batch_size, N * dim) if has_batch else (N * dim,)
    t_shape = (batch_size, N * t_dim) if has_batch else (N * t_dim,)
    out_shapes: list[Any] = [shape_dtype(f_shape, dtype)]
    if emit_torque:
        out_shapes.append(shape_dtype(t_shape, dtype))

    in_out_aliases: dict[int, int] = {}
    kernel_args = list(args)
    kernel_batched = list(batched)

    def _alias_buf(name: str, shape: tuple[int, ...], out_idx: int) -> int:
        idx = layout.index[name]
        if has_batch and not kernel_batched[idx]:
            kernel_args[idx] = jnp.broadcast_to(kernel_args[idx][None, :], shape)
            kernel_batched[idx] = True
        in_out_aliases[idx] = out_idx
        return idx

    if alias_f:
        _alias_buf("f_acc", f_shape, 0)
    if alias_t:
        _alias_buf("t_acc", t_shape, 1)
    if write_hist:
        h_shape = (batch_size, cap * h_stride) if has_batch else (cap * h_stride,)
        idx_hist = _alias_buf("hist", h_shape, len(out_shapes))
        out_shapes.append(shape_dtype(h_shape, kernel_args[idx_hist].dtype))

    # One warp per program: each warp loops only to its own 32 rows' max degree
    # without wasting an extra warp on a 32-lane block.
    BLOCK = _CSR_BLOCK

    def kernel(*refs: Any) -> None:
        n_in = len(kernel_args)
        out_refs = refs[n_in:]
        f_out_ref = out_refs[0]
        t_out_ref = out_refs[1] if emit_torque else None
        h_out_ref = out_refs[-1] if write_hist else None

        pid = pl.program_id(0)
        b = pl.program_id(1) if has_batch else 0
        rv = RefView(refs[:n_in], tuple(kernel_batched), layout, b, has_batch)

        i = pid * BLOCK + jnp.arange(BLOCK)
        m_i = i < N

        if species_pair is not None:
            sp_a, sp_b = species_pair
            sp_i = rv.load1("sp", i, m_i, other=-1)
            row_ok = (
                m_i & (sp_i == sp_a)
                if sp_a == sp_b
                else m_i & ((sp_i == sp_a) | (sp_i == sp_b))
            )
        else:
            sp_i = jnp.zeros((BLOCK,), dtype=jnp.int32)
            row_ok = m_i

        def _do_rows() -> None:
            start = rv.load1("off", i, row_ok, other=0)
            end = rv.load1("off", i + 1, row_ok, other=0)
            max_deg = jnp.max(jnp.where(row_ok, end - start, 0))
            ppr_i = (
                rv.load_vec("ppr", i, dim, row_ok)
                if (add_clump_torque and rv.has("ppr"))
                else ()
            )

            pre_env = eval_force_pre(fspec, rv, i, row_ok)

            z_f = tuple(jnp.zeros((BLOCK,), dtype=dtype) for _ in range(dim))
            z_t = tuple(jnp.zeros((BLOCK,), dtype=dtype) for _ in range(t_dim))
            init_carry = z_f + z_t if fspec.has_torque else z_f

            def body(
                k: jax.Array, carry: tuple[jax.Array, ...]
            ) -> tuple[jax.Array, ...]:
                slot = start + k
                in_row = row_ok & (slot < end)
                nbr_j = rv.load1(
                    "nbr", slot, in_row, other=-1, eviction_policy="evict_first"
                )
                has_nbr = in_row & (nbr_j >= 0)
                j = jnp.where(has_nbr, nbr_j, 0)
                # The build already dropped same-clump and bond-excluded pairs, and
                # ID rewiring requires invalidation, so no per-pair re-check here.
                active = has_nbr & (i != j)
                if species_pair is not None:
                    sp_a, sp_b = species_pair
                    sp_j = rv.load1("sp", j, active, other=-1)
                    if sp_a == sp_b:
                        active = active & (sp_j == sp_a)
                    else:
                        active = active & (sp_j == (sp_a + sp_b) - sp_i)
                if skip_empty_pair_warp:

                    def _eval_active() -> tuple[
                        tuple[jax.Array, ...], tuple[jax.Array, ...]
                    ]:
                        return eval_force_pair(
                            fspec,
                            pre_env,
                            rv,
                            j,
                            active,
                            slot=slot,
                            hist_out_ref=h_out_ref,
                            hist_offset=hist_offset,
                            hist_stride=h_stride,
                        )

                    df, dt_vec = jax.lax.cond(
                        jnp.sum(active.astype(jnp.int32)) != 0,
                        _eval_active,
                        lambda: (z_f, z_t),
                    )
                else:
                    df, dt_vec = eval_force_pair(
                        fspec,
                        pre_env,
                        rv,
                        j,
                        active,
                        slot=slot,
                        hist_out_ref=h_out_ref,
                        hist_offset=hist_offset,
                        hist_stride=h_stride,
                    )
                new_f = tuple(carry[d] + df[d] for d in range(dim))
                if fspec.has_torque:
                    new_t = tuple(carry[dim + d] + dt_vec[d] for d in range(t_dim))
                    return new_f + new_t
                return new_f

            res = jax.lax.fori_loop(0, max_deg, body, init_carry)
            f_res = res[:dim]
            if add_prev_f:
                f_prev = rv.load_vec("f_acc", i, dim, row_ok)
                f_res = tuple(f_prev[d] + f_res[d] for d in range(dim))
            store_vec(f_out_ref, b, has_batch, i, dim, f_res, row_ok)
            if emit_torque and t_out_ref is not None:
                t_res = res[dim : dim + t_dim] if fspec.has_torque else z_t
                if add_clump_torque and not fspec.only_spheres:
                    cr = triton_cross(dim, ppr_i, f_res)
                    t_res = (
                        tuple(t_res[d] + cr[d] for d in range(ang_dim))
                        + t_res[ang_dim:]
                    )
                if add_prev_t:
                    t_prev = rv.load_vec("t_acc", i, t_dim, row_ok)
                    t_res = tuple(t_prev[d] + t_res[d] for d in range(t_dim))
                store_vec(t_out_ref, b, has_batch, i, t_dim, t_res, row_ok)

        if species_pair is not None:
            jax.lax.cond(
                jnp.sum(row_ok.astype(jnp.int32)) != 0,
                _do_rows,
                lambda: None,
            )
        else:
            _do_rows()

    grid = (pl.cdiv(N, BLOCK), batch_size) if has_batch else (pl.cdiv(N, BLOCK),)
    out_spec = tuple(out_shapes) if len(out_shapes) > 1 else out_shapes[0]
    raw = pl.pallas_call(
        kernel,
        out_shape=out_spec,
        grid=grid,
        input_output_aliases=in_out_aliases,
        compiler_params=triton_compiler_params(num_warps=1, num_stages=2),
    )(*kernel_args)
    return raw if isinstance(raw, tuple) else (raw,)


def _history_index_fits(history: Any) -> bool:
    """False when a flat history index ``slot * width + c`` passes the index integer.

    The force and the remap kernels compute that index in the integer of the
    pair slots, which is int32 without x64. The pure path indexes slot and
    component separately, so it has no such limit.
    """
    from .._partition import _index_limit

    return int(history.size) < _index_limit()


def can_use_pallas_csr_forces(
    state: State,
    system: System,
    *,
    advance_history: bool,
    quasistatic: bool,
) -> bool:
    if not is_pallas_enabled() or state.N == 0 or has_manual_axes(state, system):
        return False
    history = getattr(system.collider, "history", None)
    if history is not None and not _history_index_fits(history):
        return False
    pos = state.pos
    entries = _extract_router_entries(system.force_model, int(pos.shape[-1]))
    if entries is not None:
        return all(
            compile_force_spec(
                law,
                state,
                replace(system, force_model=law),
                pos,
                advance_history=advance_history,
                quasistatic=quasistatic,
                pack=ArgPack(),
            )
            is not None
            for _, _, law, _, _ in entries
        )
    return (
        compile_force_spec(
            system.force_model,
            state,
            system,
            pos,
            advance_history=advance_history,
            quasistatic=quasistatic,
            pack=ArgPack(),
        )
        is not None
    )


def _pallas_csr_router_forces(
    entries: list[tuple[int, int, Any, int, int]],
    state: State,
    system: System,
    pos: jax.Array,
    advance_history: bool,
    quasistatic: bool,
    pure_fallback: Callable[[], tuple[jax.Array, jax.Array, jax.Array]],
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Evaluate a multi-species ``ForceRouter`` via one lightweight Triton kernel per entry."""
    from ...utils.linalg import add_lever_torque

    col: Any = system.collider
    n = state.N
    dim = int(pos.shape[-1])
    total_hist_width = math.prod(system.force_model.history_shape(dim))
    only_spheres = bool(state.only_spheres)

    if not entries:
        return (
            jnp.zeros_like(state.force),
            jnp.zeros_like(state.torque),
            col.history,
        )

    pr_flat = (
        jnp.concatenate((pos, state.rad.astype(pos.dtype)[:, None]), axis=-1).reshape(
            -1
        )
        if dim == 3
        else None
    )
    sp_arr = state.species_id
    off_arr = col.row_offsets
    nbr_arr = col.neighbor_list

    compiled_entries: list[
        tuple[
            ForceSpec,
            PackLayout,
            tuple[int, int],
            int,
            bool,
            bool,
            bool,
            slice,
        ]
    ] = []
    all_static_args: list[jax.Array] = []
    any_torque = False
    any_write_hist = False

    for idx_e, (sp_a, sp_b, law, h_off, _h_w) in enumerate(entries):
        pack = ArgPack()
        pack.add("off", off_arr)
        pack.add("nbr", nbr_arr)
        pack.add("sp", sp_arr)
        if pr_flat is not None:
            pack.add("pr", pr_flat)

        sub_sys = replace(system, force_model=law)
        fspec = compile_force_spec(
            law,
            state,
            sub_sys,
            pos,
            advance_history=advance_history,
            quasistatic=quasistatic,
            pack=pack,
            pr_pos_ref="pr" if dim == 3 else None,
            pr_rad_ref="pr" if dim == 3 else None,
        )
        if fspec is None:
            return pure_fallback()

        static_args, base_layout = pack.build()
        n_base = len(static_args)
        ext_index = dict(base_layout.index)
        ext_index["f_acc"] = n_base
        next_slot = n_base + 1
        if fspec.has_torque:
            ext_index["t_acc"] = next_slot
            next_slot += 1
        if fspec.has_history:
            ext_index["hist"] = next_slot
            next_slot += 1
        ext_layout = PackLayout(ext_index, dict(base_layout.slices))

        add_prev_f = idx_e > 0
        add_prev_t = any_torque and fspec.has_torque
        if fspec.has_torque:
            any_torque = True
        if fspec.has_history and fspec.advance_history:
            any_write_hist = True

        start_sl = len(all_static_args)
        all_static_args.extend(static_args)
        compiled_entries.append(
            (
                fspec,
                ext_layout,
                (sp_a, sp_b),
                h_off,
                add_prev_f,
                add_prev_t,
                fspec.has_history and fspec.advance_history,
                slice(start_sl, len(all_static_args)),
            )
        )

    out_dtype = compiled_entries[0][0].out_dtype

    def _make_entry_eval(
        fs: ForceSpec,
        ly: PackLayout,
        sp_pair: tuple[int, int],
        h_off: int,
        apf: bool,
        apt: bool,
    ) -> Callable[..., Any]:
        return batched_pallas(
            lambda kargs, batched, bsz: _run_pallas_csr_forces(
                fs,
                ly,
                n,
                kargs,
                batched,
                bsz,
                species_pair=sp_pair,
                hist_offset=h_off,
                hist_stride=total_hist_width if fs.has_history else None,
                add_prev_f=apf,
                add_prev_t=apt,
                add_clump_torque=False,
            )
        )

    gpu_evals = [
        _make_entry_eval(fspec, ext_layout, sp_pair, h_off, add_prev_f, add_prev_t)
        for (
            fspec,
            ext_layout,
            sp_pair,
            h_off,
            add_prev_f,
            add_prev_t,
            _,
            _,
        ) in compiled_entries
    ]

    def gpu_wrapped(
        st: Any, sy: Any, *kargs: Any
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        f_buf = jnp.zeros_like(st.force, dtype=out_dtype).reshape(-1)
        t_buf = (
            jnp.zeros_like(st.torque, dtype=out_dtype).reshape(-1)
            if any_torque
            else None
        )
        h_buf = sy.collider.history.reshape(-1) if total_hist_width > 0 else None

        for gpu_fn, (
            fspec,
            _ly,
            _sp,
            _ho,
            _apf,
            _apt,
            write_h,
            sl,
        ) in zip(gpu_evals, compiled_entries, strict=True):
            call_args = list(kargs[sl])
            call_args.append(f_buf)
            if fspec.has_torque:
                assert t_buf is not None
                call_args.append(t_buf)
            if fspec.has_history:
                assert h_buf is not None
                call_args.append(h_buf)
            out = gpu_fn(*call_args)
            f_buf = out[0]
            if fspec.has_torque:
                t_buf = out[1]
            if write_h:
                h_buf = out[-1]

        force = f_buf.reshape(n, dim)
        torque = (
            t_buf.reshape(st.torque.shape)
            if (any_torque and t_buf is not None)
            else jnp.zeros_like(st.torque)
        )
        if not only_spheres:
            torque = add_lever_torque(torque, st._pos_p_rot, force)
        hist = (
            h_buf.reshape(sy.collider.history.shape)
            if (any_write_hist and h_buf is not None)
            else sy.collider.history
        )
        return force, torque, hist

    def cpu_wrapped(
        _st: Any, _sy: Any, *_kargs: Any
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return pure_fallback()

    return platform_dispatch(gpu_wrapped, cpu_wrapped, state, system, *all_static_args)


def pallas_csr_forces(
    state: State,
    system: System,
    advance_history: bool,
    quasistatic: bool,
    pure_fallback: Callable[[], tuple[jax.Array, jax.Array, jax.Array]],
    *,
    pos: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Evaluate CSR NeighborList forces (+ torque + history) via Pallas Triton on GPU."""
    if not is_pallas_enabled() or state.N == 0 or has_manual_axes(state, system):
        return pure_fallback()
    if pos is None:
        pos = state.pos

    entries = _extract_router_entries(system.force_model, int(pos.shape[-1]))
    if entries is not None:
        return _pallas_csr_router_forces(
            entries,
            state,
            system,
            pos,
            advance_history,
            quasistatic,
            pure_fallback,
        )

    col: Any = system.collider
    n = state.N
    dim = int(pos.shape[-1])
    hist_width = math.prod(system.force_model.history_shape(dim))

    pack = ArgPack()
    pack.add("off", col.row_offsets)
    pack.add("nbr", col.neighbor_list)
    if dim == 3:
        # One aligned (x, y, z, r) record per gather: one L2 sector instead of
        # ~2.3. In 2D the extra pack pass costs what it saves.
        rad_col = state.rad.astype(pos.dtype)[:, None]
        pack.add("pr", jnp.concatenate((pos, rad_col), axis=-1).reshape(-1))
    if not state.only_spheres:
        pack.add("ppr", state._pos_p_rot.reshape(-1))
    if hist_width > 0:
        pack.add("hist", col.history.reshape(-1))

    fspec = compile_force_spec(
        system.force_model,
        state,
        system,
        pos,
        advance_history=advance_history,
        quasistatic=quasistatic,
        pack=pack,
        pr_pos_ref="pr" if dim == 3 else None,
        pr_rad_ref="pr" if dim == 3 else None,
    )
    if fspec is None:
        return pure_fallback()

    flat_args, layout = pack.build()
    write_hist = fspec.has_history and fspec.advance_history

    gpu_eval = batched_pallas(
        lambda kargs, batched, bsz: _run_pallas_csr_forces(
            fspec, layout, n, kargs, batched, bsz
        )
    )

    def gpu_wrapped(
        st: Any, sy: Any, *kargs: Any
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        out = gpu_eval(*kargs)
        force = out[0].reshape(n, dim)
        if fspec.has_torque or (not fspec.only_spheres):
            torque = out[1].reshape(n, fspec.torque_width)
        else:
            torque = jnp.zeros_like(st.torque)
        hist = (
            out[-1].reshape(sy.collider.history.shape)
            if write_hist
            else sy.collider.history
        )
        return force, torque, hist

    def cpu_wrapped(
        _st: Any, _sy: Any, *_kargs: Any
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return pure_fallback()

    return platform_dispatch(gpu_wrapped, cpu_wrapped, state, system, *flat_args)


# ---------------------------------------------------------------------------
# Row-local CSR history remapping (replaces global O(E log E) sort on rebuild)
# ---------------------------------------------------------------------------


def _run_pallas_remap_history(
    hist_width: int,
    layout: PackLayout,
    args: tuple[Any, ...],
    batched: tuple[bool, ...],
    batch_size: int,
) -> jax.Array:
    has_batch = batch_size > 0
    old_off = args[layout.index["old_off"]]
    new_nbr = args[layout.index["new_nbr"]]
    idx_out = layout.index["out_init"]
    N = old_off.shape[-1] - 1
    cap = new_nbr.shape[-1]
    H = hist_width

    k_args = list(args)
    k_batched = list(batched)
    out_shape = (batch_size, cap * H) if has_batch else (cap * H,)
    if has_batch and not k_batched[idx_out]:
        k_args[idx_out] = jnp.broadcast_to(k_args[idx_out][None, :], out_shape)
        k_batched[idx_out] = True

    BLOCK = _REMAP_BLOCK

    def kernel(*refs: Any) -> None:
        n_in = len(k_args)
        new_h_ref = refs[n_in]
        pid = pl.program_id(0)
        b = pl.program_id(1) if has_batch else 0
        rv = RefView(refs[:n_in], tuple(k_batched), layout, b, has_batch)

        i = pid * BLOCK + jnp.arange(BLOCK)
        m_i = i < N
        o_st = rv.load1("old_off", i, m_i, other=0)
        o_en = rv.load1("old_off", i + 1, m_i, other=0)
        n_st = rv.load1("new_off", i, m_i, other=0)
        n_en = rv.load1("new_off", i + 1, m_i, other=0)
        max_old = jnp.max(jnp.where(m_i, o_en - o_st, 0))
        max_new = jnp.max(jnp.where(m_i, n_en - n_st, 0))

        def new_loop(kn: jax.Array, _: None) -> None:
            s_new = n_st + kn
            in_new = m_i & (s_new < n_en)
            dst = rv.load1("new_nbr", s_new, in_new, other=-1)
            active = in_new & (dst >= 0)

            def scan_old(ko: jax.Array, match_slot: jax.Array) -> jax.Array:
                s_old = o_st + ko
                in_old = active & (s_old < o_en)
                od = rv.load1("old_nbr", s_old, in_old, other=-2)
                return jnp.where(in_old & (od == dst), s_old, match_slot)

            found_slot = jax.lax.fori_loop(
                0, max_old, scan_old, jnp.full((BLOCK,), -1, dtype=o_st.dtype)
            )
            found = active & (found_slot >= 0)
            o_base = jnp.where(found, found_slot, 0) * H
            n_base = s_new * H
            for c in range(H):
                val = rv.load1("old_h", o_base + c, found, other=0.0)
                store1(new_h_ref, b, has_batch, n_base + c, val, found)
            return None

        jax.lax.fori_loop(0, max_new, new_loop, None)

    grid = (pl.cdiv(N, BLOCK), batch_size) if has_batch else (pl.cdiv(N, BLOCK),)
    return pl.pallas_call(
        kernel,
        out_shape=shape_dtype(out_shape, k_args[idx_out].dtype),
        grid=grid,
        input_output_aliases={idx_out: 0},
        compiler_params=triton_compiler_params(num_warps=1, num_stages=2),
    )(*k_args)


def pallas_remap_csr_history(
    old_hist: jax.Array,
    old_offsets: jax.Array,
    old_nbr: jax.Array,
    new_offsets: jax.Array,
    new_nbr: jax.Array,
    initialized: jax.Array,
    pure_fallback: Callable[[], jax.Array],
) -> jax.Array:
    """Remap CSR pair history via row-local Triton scan (no global sort)."""
    if (
        not is_pallas_enabled()
        or old_nbr.size == 0
        or old_hist.size == 0
        or not _history_index_fits(old_hist)
        or old_offsets.shape[-1] <= 1
        or has_manual_axes(old_hist, old_offsets, old_nbr, new_offsets, new_nbr)
    ):
        return pure_fallback()

    tail_shape = old_hist.shape[1:]
    H = math.prod(tail_shape)
    if H <= 0 or H > 32:
        return pure_fallback()
    cap = new_nbr.shape[0]

    layout = PackLayout(
        index={
            "old_h": 0,
            "old_off": 1,
            "old_nbr": 2,
            "new_off": 3,
            "new_nbr": 4,
            "out_init": 5,
        },
        slices={},
    )
    gpu_remap = batched_pallas(
        lambda kargs, batched, bsz: _run_pallas_remap_history(
            H, layout, kargs, batched, bsz
        ),
        single_output=True,
    )

    def _pure_remap(
        oh: jax.Array,
        init: jax.Array,
        o_off: jax.Array,
        o_nbr: jax.Array,
        n_off: jax.Array,
        n_nbr: jax.Array,
    ) -> jax.Array:
        from .._neighbor_cache import pair_sources, remap_history

        old_src = pair_sources(
            type("_C", (), {"neighbor_list": o_nbr, "row_offsets": o_off})()
        )
        new_src = pair_sources(
            type("_C", (), {"neighbor_list": n_nbr, "row_offsets": n_off})()
        )
        return remap_history(oh, old_src, o_nbr, new_src, n_nbr, init)

    def gpu_wrapped(*kargs: Any) -> jax.Array:
        from .._partition import _shared_all

        oh_f, o_off, o_nbr, n_off, n_nbr, init_f = kargs
        max_old = jnp.max(o_off[1:] - o_off[:-1], initial=0)
        max_new = jnp.max(n_off[1:] - n_off[:-1], initial=0)
        # Row-local linear scan is O(deg^2); switch to O(E log E) sort+bsearch
        # when any row has high degree (e.g., large wall/drum facets).
        use_local = _shared_all(jnp.maximum(max_old, max_new) <= 256)
        return jax.lax.cond(
            use_local,
            lambda _: gpu_remap(*kargs).reshape((cap,) + tail_shape),
            lambda _: _pure_remap(
                oh_f.reshape(old_hist.shape),
                init_f.reshape((cap,) + tail_shape),
                o_off,
                o_nbr,
                n_off,
                n_nbr,
            ),
            None,
        )

    def cpu_wrapped(
        oh_f: jax.Array,
        o_off: jax.Array,
        o_nbr: jax.Array,
        n_off: jax.Array,
        n_nbr: jax.Array,
        init_f: jax.Array,
    ) -> jax.Array:
        return _pure_remap(
            oh_f.reshape(old_hist.shape),
            init_f.reshape((cap,) + tail_shape),
            o_off,
            o_nbr,
            n_off,
            n_nbr,
        )

    @jax.custom_jvp
    def _remap_ad(
        oh: jax.Array,
        init: jax.Array,
        o_off: jax.Array,
        o_nbr: jax.Array,
        n_off: jax.Array,
        n_nbr: jax.Array,
    ) -> jax.Array:
        return platform_dispatch(
            gpu_wrapped,
            cpu_wrapped,
            oh.reshape(-1),
            o_off,
            o_nbr,
            n_off,
            n_nbr,
            init.reshape(-1),
        )

    @_remap_ad.defjvp
    def _remap_ad_jvp(primals: Any, tangents: Any) -> Any:
        p_oh, p_init, p_ooff, p_onbr, p_noff, p_nnbr = primals
        t_oh, t_init, *_ = tangents
        return (
            _remap_ad(*primals),
            jax.jvp(
                lambda a, b: _pure_remap(a, b, p_ooff, p_onbr, p_noff, p_nnbr),
                (p_oh, p_init),
                (t_oh, t_init),
            )[1],
        )

    return _remap_ad(old_hist, initialized, old_offsets, old_nbr, new_offsets, new_nbr)
