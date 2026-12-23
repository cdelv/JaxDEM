# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""CSR neighbor-list GPU kernels: force evaluation and history remap.

Each kernel is plain JAX for one row (one thread); :mod:`.mosaic` compiles it.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Callable

import jax
import jax.numpy as jnp
from jax import lax

from ...state import _suspend_rotation_cache_refresh
from ...utils.linalg import add_lever_torque
from .config import has_manual_axes, is_pallas_enabled, platform_dispatch

if TYPE_CHECKING:  # pragma: no cover
    from ...state import State
    from ...system import System

Forces = tuple[jax.Array, jax.Array, jax.Array]


def _csr_kernel(
    pos: jax.Array,
    state: State,
    system: System,
    advance_history: bool,
    quasistatic: bool,
) -> Callable[[], Forces] | None:
    """Prepare the row kernel; ``None`` when the force law has no GPU form."""
    from .mosaic import gpu_map  # only where the kernels are on: see ``config``

    col: Any = system.collider
    model = system.force_model
    write = col.history.size > 0 and advance_history
    # A 3D row has about ten neighbors. Two for each turn let their reads
    # overlap; it does not pay with history or in the short rows of 2D.
    by_two = col.history.size == 0 and pos.shape[-1] == 3

    def csr_forces(
        i: jax.Array,
        offsets: jax.Array,
        neighbors: jax.Array,
        pos: jax.Array,
        state: State,
        system: System,
        force: jax.Array,
        torque: jax.Array,
        history: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        def slot(k: jax.Array, carry: Any) -> Any:
            f, t, history = carry
            j = neighbors[k]
            # The build dropped the same-clump and bonded pairs already. A mask,
            # not a branch: then the reads for ``i`` move out of the loop.
            valid = (j >= 0) & (i != j)
            old = history[k]
            df, dt, new = system.force_model.force(
                i,
                jnp.maximum(j, 0),
                pos,
                state,
                system,
                old,
                advance_history=advance_history,
                quasistatic=quasistatic,
            )
            if write:
                history = lax.cond(
                    valid & jnp.any(new != old),
                    lambda h: h.at[k].set(new),
                    lambda h: h,
                    history,
                )
            f += jnp.where(valid, df, 0)
            if model.has_pair_torque:
                t += jnp.where(valid, dt, 0)
            return f, t, history

        init = (jnp.zeros_like(force[i]), jnp.zeros_like(torque[i]), history)
        start, end = offsets[i], offsets[i + 1]
        if by_two:
            pairs = (end - start) // 2

            def two_slots(n: jax.Array, carry: Any) -> Any:
                return slot(start + 2 * n + 1, slot(start + 2 * n, carry))

            init = lax.fori_loop(0, pairs, two_slots, init)
            start = start + 2 * pairs
        f, t, history = lax.fori_loop(start, end, slot, init)
        if not state.only_spheres:  # in the kernel: in XLA it costs a second launch
            t = add_lever_torque(t, state._pos_p_rot[i], f)
        return force.at[i].set(f), torque.at[i].set(t), history

    with _suspend_rotation_cache_refresh():
        run = gpu_map(
            csr_forces,
            state.N,
            col.row_offsets,
            col.neighbor_list,
            pos,
            state,
            system,
            inout=(  # each row writes its force and torque: no zero fill
                lax.empty(state.force.shape, state.force.dtype),  # type: ignore[no-untyped-call]
                lax.empty(state.torque.shape, state.torque.dtype),  # type: ignore[no-untyped-call]
                col.history,
            ),
            name="jaxdem_csr_forces",
            block=128 if write else 512,  # measured: history writes like small blocks
        )
    return run


def can_use_pallas_csr_forces(
    state: State,
    system: System,
    *,
    advance_history: bool,
    quasistatic: bool,
) -> bool:
    if not is_pallas_enabled() or state.N == 0 or has_manual_axes(state, system):
        return False
    kernel = _csr_kernel(state.pos, state, system, advance_history, quasistatic)
    return kernel is not None


def pallas_csr_forces(
    state: State,
    system: System,
    advance_history: bool,
    quasistatic: bool,
    pure_fallback: Callable[[], Forces],
    *,
    pos: jax.Array | None = None,
) -> Forces:
    """Evaluate CSR NeighborList forces (+ torque + history) on the GPU."""
    if not is_pallas_enabled() or state.N == 0 or has_manual_axes(state, system):
        return pure_fallback()

    def gpu(pos: jax.Array, state: State, system: System) -> Forces:
        run = _csr_kernel(pos, state, system, advance_history, quasistatic)
        return pure_fallback() if run is None else run()

    return platform_dispatch(
        gpu,
        lambda *_: pure_fallback(),
        state.pos if pos is None else pos,
        state,
        system,
    )


# ---------------------------------------------------------------------------
# Row-local CSR history remapping (replaces global O(E log E) sort on rebuild)
# ---------------------------------------------------------------------------


def _remap_row(
    i: jax.Array,
    old_history: jax.Array,
    old_offsets: jax.Array,
    old_nbr: jax.Array,
    new_offsets: jax.Array,
    new_nbr: jax.Array,
    history: jax.Array,
) -> tuple[jax.Array]:
    """Copy the history of each pair of row ``i`` to its new slot."""

    def new_slot(k: jax.Array, history: jax.Array) -> jax.Array:
        j = new_nbr[k]
        found = lax.fori_loop(
            old_offsets[i],
            old_offsets[i + 1],
            lambda s, found: jnp.where(old_nbr[s] == j, s, found),
            jnp.full_like(old_offsets[i], -1),
        )
        return lax.cond(
            (j >= 0) & (found >= 0),
            lambda h: h.at[k].set(old_history[found]),
            lambda h: h,
            history,
        )

    return (lax.fori_loop(new_offsets[i], new_offsets[i + 1], new_slot, history),)


def pallas_remap_csr_history(
    old_hist: jax.Array,
    old_offsets: jax.Array,
    old_nbr: jax.Array,
    new_offsets: jax.Array,
    new_nbr: jax.Array,
    initialized: jax.Array,
    pure_fallback: Callable[[], jax.Array],
) -> jax.Array:
    """Remap CSR pair history with a row-local scan on the GPU (no global sort)."""
    if (
        not is_pallas_enabled()
        or old_nbr.size == 0
        or old_hist.size == 0
        or old_offsets.shape[-1] <= 1
        or has_manual_axes(old_hist, old_offsets, old_nbr, new_offsets, new_nbr)
    ):
        return pure_fallback()
    if math.prod(old_hist.shape[1:]) > 32:
        return pure_fallback()

    def _pure_remap(
        oh: jax.Array,
        o_off: jax.Array,
        o_nbr: jax.Array,
        n_off: jax.Array,
        n_nbr: jax.Array,
        init: jax.Array,
    ) -> jax.Array:
        from .._neighbor_cache import pair_sources, remap_history

        old_src = pair_sources(
            type("_C", (), {"neighbor_list": o_nbr, "row_offsets": o_off})()
        )
        new_src = pair_sources(
            type("_C", (), {"neighbor_list": n_nbr, "row_offsets": n_off})()
        )
        return remap_history(oh, old_src, o_nbr, new_src, n_nbr, init)

    def gpu_wrapped(
        oh: jax.Array,
        o_off: jax.Array,
        o_nbr: jax.Array,
        n_off: jax.Array,
        n_nbr: jax.Array,
        init: jax.Array,
    ) -> jax.Array:
        from .._partition import _shared_all
        from .mosaic import gpu_map

        run = gpu_map(
            _remap_row,
            o_off.shape[0] - 1,
            oh,
            o_off,
            o_nbr,
            n_off,
            n_nbr,
            inout=(init,),
            name="jaxdem_remap_history",
        )
        if run is None:
            return _pure_remap(oh, o_off, o_nbr, n_off, n_nbr, init)
        max_old = jnp.max(o_off[1:] - o_off[:-1], initial=0)
        max_new = jnp.max(n_off[1:] - n_off[:-1], initial=0)
        # Row-local linear scan is O(deg^2); switch to O(E log E) sort+bsearch
        # when any row has high degree (e.g., large wall/drum facets).
        use_local = _shared_all(jnp.maximum(max_old, max_new) <= 256)
        return lax.cond(
            use_local,
            lambda _: run()[0],
            lambda _: _pure_remap(oh, o_off, o_nbr, n_off, n_nbr, init),
            None,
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
            gpu_wrapped, _pure_remap, oh, o_off, o_nbr, n_off, n_nbr, init
        )

    @_remap_ad.defjvp
    def _remap_ad_jvp(primals: Any, tangents: Any) -> Any:
        p_oh, p_init, p_ooff, p_onbr, p_noff, p_nnbr = primals
        t_oh, t_init, *_ = tangents
        return (
            _remap_ad(*primals),
            jax.jvp(
                lambda a, b: _pure_remap(a, p_ooff, p_onbr, p_noff, p_nnbr, b),
                (p_oh, p_init),
                (t_oh, t_init),
            )[1],
        )

    return _remap_ad(old_hist, initialized, old_offsets, old_nbr, new_offsets, new_nbr)
