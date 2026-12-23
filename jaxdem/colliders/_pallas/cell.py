# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Sorted-grid GPU kernels: CellList/MultiCellList forces and neighbor pair build.

Each kernel is plain JAX for one particle (one thread); :mod:`.mosaic` compiles it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, cast

import jax
import jax.numpy as jnp
from jax import lax

from ...domains import SearchGeometry
from ...state import _suspend_rotation_cache_refresh
from ...utils.linalg import norm2
from .. import valid_interaction_mask
from .config import has_manual_axes, is_pallas_enabled, platform_dispatch

if TYPE_CHECKING:  # pragma: no cover
    from ...system import System


@dataclass(frozen=True)
class GridTopology:
    """Grid-stencil wrapping geometry read from the public ``Domain`` protocol."""

    dim: int
    periodic: bool
    shear: bool = False
    alpha: int = 0
    beta: int = 1


def extract_grid_topology(domain: Any, dim: int) -> GridTopology | None:
    """Derive grid-stencil topology from ``domain.search_geometry`` and ``domain.periodic``."""
    if dim not in (2, 3):
        return None
    geom = getattr(domain, "search_geometry", None)
    if geom is SearchGeometry.ORTHOGONAL:
        return GridTopology(dim=dim, periodic=bool(domain.periodic))
    if geom is SearchGeometry.SHEAR_PERIODIC and all(
        hasattr(domain, attr) for attr in ("alpha", "beta", "gamma", "box_size")
    ):
        return GridTopology(
            dim=dim,
            periodic=True,
            shear=True,
            alpha=int(domain.alpha),
            beta=int(domain.beta),
        )
    return None


def prepare_le_cell_shifts(
    topo: GridTopology,
    grid_dims: jax.Array,
    eff_cell_size: jax.Array,
    domain: Any,
) -> jax.Array:
    """Compute compact shear-periodic cell-shift metadata ``(lo_pos, lo_neg, hi_pos, hi_neg)``."""
    a, b_ax = topo.alpha, topo.beta
    dims_a = grid_dims[a].astype(int)
    shift_mag = domain.gamma * domain.box_size[b_ax] / eff_cell_size[a]
    s_pos, s_neg = -shift_mag, shift_mag
    lo_pos, hi_pos = jnp.floor(s_pos).astype(int), jnp.ceil(s_pos).astype(int)
    lo_neg, hi_neg = jnp.floor(s_neg).astype(int), jnp.ceil(s_neg).astype(int)
    return jnp.stack(
        (
            jnp.mod(lo_pos, dims_a),
            jnp.mod(lo_neg, dims_a),
            (hi_pos != lo_pos).astype(int),
            (hi_neg != lo_neg).astype(int),
        )
    )


# ---------------------------------------------------------------------------
# Traversal pieces shared by both kernels
# ---------------------------------------------------------------------------


def _wrap(v: jax.Array, n: jax.Array) -> jax.Array:
    return jnp.where(v < 0, v + n, jnp.where(v >= n, v - n, v))


def _visit_stencil(
    topo: GridTopology,
    r: int,
    merge: bool,
    coords: jax.Array,
    dims: jax.Array,
    strides: jax.Array,
    shifts: jax.Array | None,
    visit: Callable[[jax.Array, jax.Array, Any], Any],
    carry: Any,
) -> Any:
    """Call ``visit(lo, hi, carry)`` for each cell-hash range of the stencil.

    With ``merge``, the cells that are contiguous along x make one range, split
    only where it wraps around the box.
    """
    a, b = topo.alpha, topo.beta
    merge = merge and (not topo.shear or a == 0)
    width = 2 * r + 1
    # One digit for each axis. A sheared axis can reach one cell more.
    radix = [width + (topo.shear and k == a) for k in range(topo.dim)]
    if merge:
        radix[0] = 1

    def segment(n: jax.Array, carry: Any) -> Any:
        digits = []
        for base in radix:
            digits.append(n % base)
            n = n // base
        start: tuple[Any, ...] = (0, True, 0, 0)
        h, ok, shift, extra = start
        if shifts is not None:
            raw = coords[b] + digits[b] - r
            image = jnp.where(raw < 0, -1, jnp.where(raw >= dims[b], 1, 0))
            h = (raw - image * dims[b]) * strides[b]
            shift = jnp.where(image == 0, 0, jnp.where(image > 0, shifts[0], shifts[1]))
            extra = jnp.where(image == 0, 0, jnp.where(image > 0, shifts[2], shifts[3]))

        def sheared(v: jax.Array) -> jax.Array:
            return _wrap(_wrap(v, dims[a]), dims[a])

        for k in range(int(merge), topo.dim):
            if topo.shear and k == b:
                continue
            raw = coords[k] + digits[k] - r
            if topo.shear and k == a:
                w = sheared(raw + shift)
                ok &= digits[k] < width + extra
            elif topo.periodic:
                w = _wrap(raw, dims[k])
            else:
                w = raw
                ok &= (w >= 0) & (w < dims[k])
            h += w * strides[k]

        if not merge:
            return visit(h, jnp.where(ok, h + 1, h), carry)
        center, size = coords[0], dims[0]
        if topo.shear:
            center = sheared(center + shift)
        lo, hi = center - r, center + r + 1 + extra
        x0, x1 = jnp.maximum(lo, 0), jnp.minimum(hi, size)
        carry = visit(h + x0, jnp.where(ok, h + x1, h + x0), carry)
        if not topo.periodic:
            return carry
        # The part that wraps around the box: empty for most particles.
        x0 = jnp.where(lo < 0, lo + size, 0)
        x1 = jnp.where(lo < 0, size, jnp.maximum(hi - size, 0))
        return visit(h + x0, jnp.where(ok, h + x1, h + x0), carry)

    return lax.fori_loop(0, math.prod(radix), segment, carry)


def _eligible(
    s: jax.Array,
    k: jax.Array,
    clumps: jax.Array | None,
    bonds: jax.Array,
    ids: jax.Array,
    interact_same: jax.Array,
) -> jax.Array:
    """True where the sorted particles ``s`` and ``k`` can interact."""
    ci, ck = (s, k) if clumps is None else (clumps[s], clumps[k])
    return valid_interaction_mask(ci, ck, bonds[k], ids[s], interact_same).astype(bool)


def _pruned_end(
    system: System,
    point: jax.Array,
    reach: jax.Array,
    center: jax.Array,
    half: jax.Array,
    start: jax.Array,
    end: jax.Array,
) -> jax.Array:
    """``end``, or ``start`` when the box of the cell is out of ``reach``."""
    dr = system.domain.displacement(point, center[start], system)
    near = jnp.all(jnp.abs(dr) <= reach + half[start])
    return jnp.where((end > start) & near, end, start)


def _tiles(start: jax.Array, end: jax.Array) -> jax.Array:
    from .._partition import PAIR_UNROLL

    return (end - start + PAIR_UNROLL - 1) // PAIR_UNROLL


# ---------------------------------------------------------------------------
# Kernel: sorted-grid CellList / MultiCellList forces
# ---------------------------------------------------------------------------


def _cell_forces(
    s: jax.Array,
    data: dict[str, Any],
    force: jax.Array,
    torque: jax.Array,
    tiles: jax.Array,
    *,
    topo: GridTopology,
    r: int,
    do_prune: bool,
    count_tiles: bool,
    want_torque: bool,
    quasistatic: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Force and torque on sorted particle ``s`` from its grid stencil."""
    pos, state, system = data["pos"], data["state"], data["system"]
    model = system.force_model
    history = model.init_history((), pos.shape[-1])
    clumps = None if state.only_spheres else state.clump_id

    def cell(lo: jax.Array, hi: jax.Array, carry: Any) -> Any:
        f, t, tile = carry
        start, end = data["cell_offsets"][lo], data["cell_offsets"][hi]
        if do_prune:
            end = _pruned_end(
                system,
                pos[s],
                data["radius"][s],
                data["center"],
                data["half"],
                start,
                end,
            )
        if count_tiles:
            tile += _tiles(start, end)

        def candidate(k: jax.Array, acc: Any) -> Any:
            ok = _eligible(
                s,
                k,
                clumps,
                state.bond_id,
                state.orig_id,
                system.interact_same_bond_id,
            )
            # A mask, not a branch: the loads of ``s`` then leave the loop.
            df, dt, _ = model.force(
                s,
                k,
                pos,
                state,
                system,
                history,
                advance_history=False,
                quasistatic=quasistatic,
            )
            f = acc[0] + jnp.where(ok, df, 0)
            return f, (acc[1] + jnp.where(ok, dt, 0) if want_torque else acc[1])

        f, t = lax.fori_loop(start, end, candidate, (f, t))
        return f, t, tile

    zero_t = jnp.zeros_like(torque[0]) if want_torque else 0
    f, t, tile = _visit_stencil(
        topo,
        r,
        not (do_prune or count_tiles),
        data["coords"][s],
        data["dims"],
        data["strides"],
        data["shifts"],
        cell,
        (jnp.zeros_like(force[0]), zero_t, jnp.zeros((), data["cell_offsets"].dtype)),
    )
    # Write to the original order: no extra unpermute pass.
    out = state.orig_id[s]
    force = force.at[out].set(f)
    if want_torque:
        torque = torque.at[out].set(t)
    if count_tiles:
        tiles = tiles.at[s].set(tile)
    return force, torque, tiles


def try_pallas_cell_forces(
    state_s: Any,
    system: System,
    pos_s: jax.Array,
    coords_s: jax.Array,
    cell_offsets: jax.Array,
    dims_i: jax.Array,
    strides_i: jax.Array,
    eff_cell_size: jax.Array,
    perm: jax.Array,
    hash_overflow: jax.Array,
    r: int,
    *,
    do_prune: bool,
    cell_center: jax.Array | None,
    cell_half: jax.Array | None,
    search_rad_s: jax.Array | None,
    tile_capacity: int | None,
    want_torque: bool,
    quasistatic: bool,
    pure_fallback: Callable[[], tuple[Any, jax.Array]],
) -> tuple[Any, jax.Array] | None:
    """Run sorted-grid CellList forces on the GPU when supported, else ``None``."""
    if (
        not is_pallas_enabled()
        or r < 1
        or has_manual_axes(state_s, system, pos_s, cell_offsets)
    ):
        return None
    n, dim = pos_s.shape
    topo = extract_grid_topology(system.domain, dim)
    if topo is None:
        return None
    count_tiles = tile_capacity is not None
    data = {
        "pos": pos_s,
        "state": state_s,
        "system": system,
        "coords": coords_s,
        "cell_offsets": cell_offsets,
        "dims": dims_i,
        "strides": strides_i,
        "shifts": prepare_le_cell_shifts(topo, dims_i, eff_cell_size, system.domain)
        if topo.shear
        else None,
        "center": cell_center,
        "half": cell_half,
        "radius": search_rad_s,
    }

    def gpu(overflow: jax.Array, data: dict[str, Any]) -> tuple[Any, jax.Array]:
        from .mosaic import gpu_map  # only where the kernels are on: see ``config``

        state, system = data["state"], data["system"]
        with _suspend_rotation_cache_refresh():
            i = jnp.zeros((), int)
            f, t, _ = jax.eval_shape(
                lambda: system.force_model.force(
                    i,
                    i,
                    data["pos"],
                    state,
                    system,
                    system.force_model.init_history((), dim),
                    advance_history=False,
                    quasistatic=quasistatic,
                )
            )
            run = gpu_map(
                partial(
                    _cell_forces,
                    topo=topo,
                    r=r,
                    do_prune=do_prune,
                    count_tiles=count_tiles,
                    want_torque=want_torque,
                    quasistatic=quasistatic,
                ),
                n,
                data,
                inout=(  # each particle writes its force and torque: no zero fill
                    lax.empty((n, *f.shape), f.dtype),  # type: ignore[no-untyped-call]
                    lax.empty((n if want_torque else 0, *t.shape), t.dtype),  # type: ignore[no-untyped-call]
                    jnp.zeros((n if count_tiles else 0,), cell_offsets.dtype),
                ),
                name="jaxdem_cell_forces",
            )
        if run is None:
            return pure_fallback()
        force, torque, tiles = run()
        if tile_capacity is not None:
            overflow |= jnp.sum(tiles, dtype=tiles.dtype) > tile_capacity
        return ((force, torque) if want_torque else force), overflow

    return platform_dispatch(gpu, lambda *_: pure_fallback(), hash_overflow, data)


# ---------------------------------------------------------------------------
# Kernels: sorted-grid CSR pair builder (count, then fill)
# ---------------------------------------------------------------------------


def _visit_pairs(
    s: jax.Array,
    data: dict[str, Any],
    on_pair: Callable[[jax.Array, jax.Array, Any], Any],
    carry: Any,
    *,
    topo: GridTopology,
    r: int,
    do_prune: bool,
    count_tiles: bool,
) -> tuple[Any, jax.Array]:
    """Call ``on_pair(k, accepted, carry)`` for each candidate ``k`` of ``s``."""
    system, pos, cell_offsets = data["system"], data["pos"], data["cell_offsets"]
    n = pos.shape[0]
    point = pos[s]
    cutoff = data["cutoff"]
    radius, center_s, half_s = data["radius"], data["aabb_center"], data["aabb_half"]

    def candidates(start: jax.Array, end: jax.Array, carry: Any) -> Any:
        carry, tile = carry
        if count_tiles:
            tile += _tiles(start, end)

        def candidate(k: jax.Array, carry: Any) -> Any:
            ok = _eligible(
                s,
                k,
                data["clumps"],
                data["bonds"],
                data["perm"],
                data["interact_same"],
            )
            d2 = norm2(system.domain.displacement(point, pos[k], system))
            ok &= d2 <= cutoff * cutoff
            if radius is not None:
                reach = radius[s] + radius[k] + data["skin"]
                ok &= d2 <= reach * reach
            if half_s is not None:
                dr = system.domain.displacement(center_s[s], center_s[k], system)
                ok &= half_s[k, 0] >= 0.0
                ok &= jnp.all(jnp.abs(dr) <= half_s[s] + half_s[k] + data["skin"])
            return on_pair(k, ok, carry)

        return lax.fori_loop(start, end, candidate, carry), tile

    def cell(lo: jax.Array, hi: jax.Array, carry: Any) -> Any:
        start, end = cell_offsets[lo], cell_offsets[hi]
        if do_prune:
            end = _pruned_end(
                system, point, cutoff, data["center"], data["half"], start, end
            )
        return candidates(start, end, carry)

    def stencil(carry: Any) -> Any:
        return _visit_stencil(
            topo,
            r,
            not (do_prune or count_tiles),
            data["coords"][s],
            data["dims"],
            data["strides"],
            data["shifts"],
            cell,
            carry,
        )

    def traverse(carry: Any) -> Any:
        if data["n_small"] is None:
            return stencil(carry)
        # Large bodies sit past ``n_small``: each particle checks all of them.
        n_small = data["n_small"]
        end = jnp.asarray(n, n_small.dtype)
        return lax.cond(
            s < n_small,
            lambda c: candidates(n_small, end, stencil(c)),
            lambda c: candidates(jnp.zeros_like(end), end, c),
            carry,
        )

    init = (carry, jnp.zeros((), cell_offsets.dtype))
    if half_s is None:
        return traverse(init)
    return lax.cond(half_s[s, 0] >= 0.0, traverse, lambda c: c, init)


def _count_pairs(
    s: jax.Array,
    data: dict[str, Any],
    counts: jax.Array,
    tiles: jax.Array,
    **static: Any,
) -> tuple[jax.Array, jax.Array]:
    total, tile = _visit_pairs(
        s,
        data,
        lambda k, ok, total: total + ok,
        jnp.zeros((), counts.dtype),
        **static,
    )
    counts = counts.at[data["perm"][s]].set(total)
    if static["count_tiles"]:
        tiles = tiles.at[s].set(tile)
    return counts, tiles


def _fill_pairs(
    s: jax.Array,
    data: dict[str, Any],
    offsets: jax.Array,
    neighbors: jax.Array,
    **static: Any,
) -> tuple[jax.Array]:
    perm = data["perm"]
    i = perm[s]
    end = offsets[i + 1]

    def write(k: jax.Array, ok: jax.Array, carry: Any) -> Any:
        cursor, neighbors = carry
        ok &= cursor < end
        neighbors = lax.cond(
            ok, lambda a: a.at[cursor].set(perm[k]), lambda a: a, neighbors
        )
        return cursor + ok, neighbors

    (_, neighbors), _ = _visit_pairs(s, data, write, (offsets[i], neighbors), **static)
    return (neighbors,)


def try_pallas_build_pairs(
    pos_s: jax.Array,
    coords_s: jax.Array,
    cell_offsets: jax.Array,
    dims_i: jax.Array,
    strides_i: jax.Array,
    eff_cell_size: jax.Array,
    perm: jax.Array,
    clumps_s: jax.Array,
    bonds_s: jax.Array,
    search_radii_s: jax.Array | None,
    system: System,
    cutoff: jax.Array,
    skin: jax.Array,
    interact_same: Any,
    hash_overflow: jax.Array,
    r: int,
    capacity: int | None,
    *,
    only_spheres: bool = False,
    do_prune: bool,
    cell_center: jax.Array | None,
    cell_half: jax.Array | None,
    tile_capacity: int | None,
    pure_fallback: Callable[[], tuple[Any, ...]],
    n_small: jax.Array | None = None,
    aabb_center_s: jax.Array | None = None,
    aabb_half_s: jax.Array | None = None,
) -> tuple[Any, ...] | None:
    """Build CSR neighbor pairs on the GPU when supported, else ``None``."""
    domain = system.domain
    if (
        not is_pallas_enabled()
        or r < 1
        or has_manual_axes(pos_s, cell_offsets, perm, domain)
    ):
        return None
    n, dim = pos_s.shape
    topo = extract_grid_topology(domain, dim)
    if topo is None:
        return None

    from .._partition import _capacity_offsets

    count_tiles = tile_capacity is not None
    dtype = pos_s.dtype
    has_aabbs = aabb_center_s is not None and aabb_half_s is not None
    data = {
        "system": system,
        "pos": pos_s,
        "coords": coords_s,
        "cell_offsets": cell_offsets,
        "dims": dims_i,
        "strides": strides_i,
        "shifts": prepare_le_cell_shifts(topo, dims_i, eff_cell_size, domain)
        if topo.shear
        else None,
        "perm": perm,
        "clumps": None if only_spheres else clumps_s,
        "bonds": bonds_s,
        "interact_same": jnp.asarray(interact_same),
        "cutoff": jnp.asarray(cutoff, dtype=dtype),
        "skin": jnp.asarray(skin, dtype=dtype),
        "radius": search_radii_s,
        "aabb_center": cast(Any, aabb_center_s).astype(dtype) if has_aabbs else None,
        "aabb_half": cast(Any, aabb_half_s).astype(dtype) if has_aabbs else None,
        "center": cell_center,
        "half": cell_half,
        "n_small": None
        if n_small is None
        else jnp.asarray(n_small, dtype=cell_offsets.dtype),
    }
    static: dict[str, Any] = {"topo": topo, "r": r, "do_prune": do_prune}

    def gpu(overflow: jax.Array, data: dict[str, Any]) -> tuple[Any, ...]:
        from .mosaic import gpu_map

        with _suspend_rotation_cache_refresh():
            count = gpu_map(
                partial(_count_pairs, count_tiles=count_tiles, **static),
                n,
                data,
                inout=(
                    jnp.zeros((n,), cell_offsets.dtype),
                    jnp.zeros((n if count_tiles else 0,), cell_offsets.dtype),
                ),
                name="jaxdem_count_pairs",
            )
        if count is None:
            return pure_fallback()
        counts, tiles = count()
        if tile_capacity is not None:
            overflow |= jnp.sum(tiles, dtype=tiles.dtype) > tile_capacity
        if capacity is None:
            return counts, overflow
        offsets, pair_overflow = _capacity_offsets(counts, capacity)
        overflow |= pair_overflow
        neighbors = jnp.full_like(counts, -1, shape=(capacity,), dtype=int)
        if capacity == 0:
            return neighbors, offsets, overflow
        with _suspend_rotation_cache_refresh():
            fill = gpu_map(
                partial(_fill_pairs, count_tiles=False, **static),
                n,
                data,
                offsets,
                inout=(neighbors,),
                name="jaxdem_fill_pairs",
            )
        if fill is None:
            return pure_fallback()
        return fill()[0], offsets, overflow

    return platform_dispatch(gpu, lambda *_: pure_fallback(), hash_overflow, data)
