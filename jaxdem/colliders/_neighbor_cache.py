# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Fixed-capacity packed directed pairs for the Verlet cache.

Two search passes count neighbors and fill a shared pool without a per-particle
capacity. The static cell path instead filters and packs fixed tile batches
in one pass. CSR offsets identify each row. The static cell path evaluates
fixed pair batches. Other backends evaluate occupied CSR rows in bounded
batches. Small pools use a single flat pass to reduce launch overhead.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.custom_batching import custom_vmap

from dataclasses import dataclass, replace
from functools import partial
from typing import Any

from ..utils.linalg import add_lever_torque, cross, norm, norm2
from . import valid_interaction_mask
from ._cell_lookup import _cell_starts
from ._partition import (
    _build_dense_cell_table,
    _capacity_offsets,
    _compacted_stencil_decode,
    _cpu_stencil_loop,
    _dedup_periodic_stencil,
    _dense_grid_stats,
    _dense_stencil_prefix_batch,
    _effective_cell_size,
    _get_spatial_partition_grid,
    _loose_cell_aabbs,
    _neighbor_hashes_from_coords,
    _prepare_dense_grid,
    _shared_all,
    _shared_max,
    _sorted_cell_run_ends,
    _vec_sum,
    shared_bounded_loop,
)

_SEARCH_BATCH_SIZE = 65_536
# Large row batches minimize launch/sync overhead while bounding workspace at huge N.
_DEFAULT_ROW_BATCH_SIZE = 131_072
_ROW_BATCH_SIZE = {2: _DEFAULT_ROW_BATCH_SIZE, 3: _DEFAULT_ROW_BATCH_SIZE}
# Bound the force-law working set independently of the allocated pair pool.
_FIXED_PAIR_BATCH_SIZE = 262_144
_HISTORY_PAIR_BATCH_SIZE = 32_768
_HISTORY_PREFIX_SIZE = 4_096
# Below this many batched neighbor ids and history values, a copy of the pools
# costs less than the host reads of one loop for each rebuild branch.
_IN_PLACE_POOL_SIZE = 2**22


@custom_vmap
def _shared_any(required: Any) -> Any:
    return required


@_shared_any.def_vmap
def _shared_any_mapped(axis_size: int, in_batched: Any, required: Any) -> Any:
    return _shared_any(jnp.any(required)), False


def _with_axes(current: Any, prototype: Any) -> Any:
    """Join manual-axis variance without changing values or executing the prototype."""
    return jax.tree.map(
        lambda value, proposed: jax.lax.select(jnp.asarray(True), value, proposed),
        current,
        prototype,
    )


def _prefix_capacities(
    capacity: int, minimum: int = _FIXED_PAIR_BATCH_SIZE
) -> tuple[int, ...]:
    """List fixed pair prefixes in doubling steps."""
    prefixes = []
    prefix = min(capacity, minimum)
    while prefix < capacity:
        prefixes.append(prefix)
        prefix = min(2 * prefix, capacity)
    return (*prefixes, capacity)


def _prefix_dispatch(
    evaluate: Any,
    minimum: int = _FIXED_PAIR_BATCH_SIZE,
    scalar_limit: int | None = None,
) -> Any:
    """Select one fixed prefix after the maximum over explicit batch axes."""

    @custom_vmap
    def dispatch(state: Any, system: Any) -> Any:
        capacity = system.collider.neighbor_list.shape[-1]
        if scalar_limit is not None and capacity <= scalar_limit:
            return evaluate(capacity, state, system)
        capacities = _prefix_capacities(capacity, minimum)
        if len(capacities) == 1:
            return evaluate(capacities[0], state, system)
        used = jnp.max(system.collider.row_offsets[..., -1], initial=0)
        index = sum(used > prefix for prefix in capacities[:-1])
        branches = tuple(partial(evaluate, prefix) for prefix in capacities)
        return jax.lax.switch(index, branches, state, system)

    @dispatch.def_vmap
    def mapped(axis_size: int, in_batched: Any, state: Any, system: Any) -> Any:
        axes = jax.tree.map(lambda batched: 0 if batched else None, in_batched)

        def evaluate_batch(prefix: int, states: Any, systems: Any) -> Any:
            return jax.vmap(
                partial(evaluate, prefix), in_axes=tuple(axes), axis_size=axis_size
            )(states, systems)

        # A fresh dispatcher lets an outer vmap collect another explicit axis.
        # Only the outermost call selects a prefix for the whole current batch.
        output = _prefix_dispatch(evaluate_batch, minimum)(state, system)
        return output, jax.tree.map(lambda _: True, output)

    return dispatch


def _uses_static_cache(col: Any) -> bool:
    """Select fixed traversal for the static cell backend."""
    return _uses_static_tiles(col.secondary_collider)


def _uses_static_tiles(collider: Any) -> bool:
    """Select static traversal when the cell backend has a tile budget."""
    return getattr(collider, "tile_capacity", None) is not None


def _uses_fixed_cache(col: Any, dim: int) -> bool:
    """Use fixed blocks for static backends and small history caches."""
    return _uses_static_cache(col) or (
        col.history.size > 0 and col.neighbor_list.size < 2 * dim * _ROW_BATCH_SIZE[dim]
    )


def _uses_flat_cache(col: Any, dim: int) -> bool:
    """Return the original flat traversal policy for output dtype compatibility."""
    capacity = col.neighbor_list.size
    if _uses_static_cache(col):
        return capacity <= _FIXED_PAIR_BATCH_SIZE
    return capacity < 2 * dim * _ROW_BATCH_SIZE[dim]


def _same_manual_axes(left: Any, right: Any) -> bool:
    """Keep independent force and torque axes when their reductions differ."""
    left_type, right_type = jax.typeof(left), jax.typeof(right)
    return getattr(
        left_type, "manual_axis_type", getattr(left_type, "vma", None)
    ) == getattr(right_type, "manual_axis_type", getattr(right_type, "vma", None))


def _fixed_pool_reduce(
    col: Any,
    initial: Any,
    evaluate: Any,
    history: Any = None,
    prefix_capacity: int | None = None,
    preserve_dtype: bool = True,
    join_forces: bool = False,
) -> Any:
    """Visit a fixed pair prefix in batches with fixed loop bounds.

    CSR rows can hold any fraction of the pool. The selected prefix covers all
    occupied slots without an occupancy bound for individual rows.
    The pair law only needs a fixed batch of temporary arrays at each step.
    """
    n = col.row_offsets.size - 1
    capacity = col.neighbor_list.size if prefix_capacity is None else prefix_capacity
    totals = jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + x.shape), initial)
    if n == 0 or capacity == 0:
        return totals, history
    sources = pair_sources(replace(col, neighbor_list=col.neighbor_list[:capacity]))
    width = min(
        capacity,
        _FIXED_PAIR_BATCH_SIZE if history is None else _HISTORY_PAIR_BATCH_SIZE,
    )
    full = capacity // width * width

    def batch(totals: Any, slots: Any, cast_totals: bool = False) -> Any:
        src = sources[slots]
        values, updated = evaluate(
            jnp.minimum(src, n - 1), col.neighbor_list[slots], slots
        )
        if cast_totals:
            totals = jax.tree.map(
                lambda total, value: total.astype(value.dtype), totals, values
            )
        # Padding has source N and drops outside the output. CSR source IDs
        # retain the same directed-pair order as the existing cache.
        if (
            join_forces
            and totals[0].dtype == totals[1].dtype
            and values[0].dtype == values[1].dtype
            and _same_manual_axes(totals[0], totals[1])
            and _same_manual_axes(values[0], values[1])
        ):
            force_width = totals[0].shape[-1]
            joined = (
                jnp.concatenate(totals, axis=-1)
                .at[src]
                .add(jnp.concatenate(values, axis=-1), mode="drop")
            )
            totals = (joined[..., :force_width], joined[..., force_width:])
        else:
            totals = jax.tree.map(
                lambda total, value: total.at[src].add(value, mode="drop"),
                totals,
                values,
            )
        return totals, updated

    # The first batch gives each carry the force law's manual-axis variance.
    # This also covers a shared state with different histories per replica.
    totals, first = batch(totals, jnp.arange(width), not preserve_dtype)
    if history is None:
        totals = jax.lax.fori_loop(
            1,
            full // width,
            lambda index, carry: batch(carry, index * width + jnp.arange(width))[0],
            totals,
        )
        if full < capacity:
            totals, _ = batch(totals, jnp.arange(full, capacity))
        return totals, None

    history_dtype = history.dtype if preserve_dtype else first.dtype

    def step(totals: Any, index: Any) -> Any:
        totals, updated = batch(totals, index * width + jnp.arange(width))
        return totals, updated.astype(history_dtype)

    # Each block writes disjoint slots. Carry only force totals through the loop.
    totals, following = jax.lax.scan(step, totals, jnp.arange(1, full // width))
    chunks = [
        first.astype(history_dtype),
        following.reshape((full - width,) + history.shape[1:]),
    ]
    if full < capacity:
        totals, tail = batch(totals, jnp.arange(full, capacity))
        chunks.append(tail.astype(history_dtype))
    if capacity < history.shape[0]:
        chunks.append(history[capacity:].astype(history_dtype))
    return totals, jnp.concatenate(chunks, axis=0)


def _csr_sources(row_offsets: Any, capacity: int) -> jax.Array:
    n = row_offsets.shape[0] - 1
    if capacity == 0:
        return jnp.empty((0,), dtype=int)
    # Duplicate starts belong to empty rows; the last row at that offset wins.
    starts = (
        jnp.zeros(capacity + 1, dtype=int).at[row_offsets[:-1]].max(jnp.arange(n))
    )
    sources = jax.lax.cummax(starts, axis=0)[:-1]
    return jnp.where(jnp.arange(capacity) < row_offsets[-1], sources, n)


def pair_sources(col: Any) -> jax.Array:
    """Decode CSR source IDs for operations that need a flat edge list."""
    return _csr_sources(col.row_offsets, col.neighbor_list.size)


def build_pairs(
    state: Any,
    system: Any,
    cutoff: Any,
    capacity: int,
    *,
    search_radii: Any | None = None,
    skin: Any = 0.0,
    search_aabbs: tuple[Any, Any] | None = None,
) -> tuple[Any, ...]:
    """Build pairs within a scalar search bound and optional per-pair reaches/AABBs."""
    from ._static_cell import _search_neighbor_pairs

    if _uses_static_tiles(system.collider):
        return _search_neighbor_pairs(
            state, system, cutoff, capacity, search_radii, skin
        )
    return _search_pairs(
        state, system, cutoff, capacity, search_radii, skin, search_aabbs=search_aabbs
    )


@jax.jit
def count_pairs(
    state: Any,
    system: Any,
    cutoff: Any,
    *,
    search_radii: Any | None = None,
    skin: Any = 0.0,
    search_aabbs: tuple[Any, Any] | None = None,
) -> tuple[Any, Any]:
    """Return directed row counts and search overflow without allocating pairs.

    The arguments are those of :func:`build_pairs`, and the counts are the
    row lengths of the pairs that it builds.
    """
    from ._static_cell import _search_neighbor_pairs

    if _uses_static_tiles(system.collider):
        counts, overflow = _search_neighbor_pairs(
            state, system, cutoff, None, search_radii, skin
        )
        return counts, overflow
    counts, overflow = _search_pairs(
        state, system, cutoff, None, search_radii, skin, search_aabbs=search_aabbs
    )
    return counts, overflow


def _search_pair_candidates(
    data: Any, rows: Any, cursor: Any, end: Any, *, need_dst: bool = True
) -> tuple[Any, Any]:
    (
        pos,
        pos_s,
        perm,
        clumps,
        clumps_s,
        bonds_s,
        system,
        cutoff_sq,
        search_radii,
        search_radii_s,
        skin,
        aabb_c,
        aabb_h,
        aabb_c_s,
        aabb_h_s,
    ) = data
    n = perm.shape[0]
    indices = cursor[..., None] + jnp.arange(4)
    safe = jnp.minimum(indices, n - 1)
    src = jnp.minimum(rows, n - 1)
    valid = (rows[:, None, None] < n) & (indices < end[..., None])
    delta = system.domain.displacement(pos[src, None, None, :], pos_s[safe], system)
    distance_sq = norm2(delta)
    valid &= distance_sq <= cutoff_sq
    if search_radii is not None:
        reach = search_radii[src, None, None] + search_radii_s[safe] + skin
        valid &= distance_sq <= reach**2
    if aabb_c is not None and aabb_h is not None:
        dr_ab = system.domain.displacement(
            aabb_c[src, None, None, :], aabb_c_s[safe], system
        )
        valid &= (
            (aabb_h[src, None, None, 0] >= 0.0)
            & (aabb_h_s[safe, 0] >= 0.0)
            & jnp.all(
                jnp.abs(dr_ab) <= aabb_h[src, None, None, :] + aabb_h_s[safe] + skin,
                axis=-1,
            )
        )
    valid &= valid_interaction_mask(
        clumps_s[safe],
        clumps[src, None, None],
        bonds_s[safe],
        src[:, None, None],
        system.interact_same_bond_id,
    ).astype(bool)
    dst = perm[safe] if need_dst else safe
    return dst, valid


def _count_search_step(index: Any, counts: Any, operands: Any) -> Any:
    data, rows, begin, end = operands
    _, valid = _search_pair_candidates(
        data, rows, begin + 4 * index, end, need_dst=False
    )
    return counts + valid.sum(axis=-1)


def _fill_search_step(index: Any, carry: Any, operands: Any) -> Any:
    data, rows, begin, end, slot_ends = operands
    slots, neighbors = carry
    dst, valid = _search_pair_candidates(
        data, rows, begin + 4 * index, end, need_dst=True
    )
    ranks = jnp.cumsum(valid, axis=-1) - 1
    remaining = slot_ends - slots
    writes = slots[..., None] + jnp.minimum(ranks, remaining[..., None])
    capacity = neighbors.shape[0]
    writes = jnp.where(valid & (ranks < remaining[..., None]), writes, capacity)
    neighbors = neighbors.at[writes].set(dst, mode="drop")
    return slots + jnp.minimum(valid.sum(axis=-1), remaining), neighbors


_count_search_loop = shared_bounded_loop(_count_search_step, first_step=True)
_fill_search_loop = shared_bounded_loop(_fill_search_step)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class _SearchState:
    """Particle data read by the discrete neighbor search."""

    pos: Any
    clump_id: Any
    bond_id: Any
    only_spheres: bool = jax.tree.static(default=False)

    @property
    def N(self) -> int:
        return int(self.pos.shape[0])


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class _SearchCells:
    """Cell geometry read by the discrete neighbor search."""

    cell_size: Any
    neighbor_mask: Any


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class _SearchSystem:
    """Domain, cell geometry, and exclusions read by the neighbor search."""

    domain: Any
    collider: Any
    interact_same_bond_id: Any


def _compact_search_inputs(state: Any, system: Any) -> tuple[Any, Any] | None:
    """Keep built-in search dependencies; preserve custom-domain system access."""
    from ..domains.free import FreeDomain
    from ..domains.lees_edwards import LeesEdwardsDomain
    from ..domains.periodic import PeriodicDomain
    from ..domains.reflect import ReflectDomain
    from ..domains.reflect_sphere import ReflectSphereDomain
    from .naive import NaiveSimulator

    domain = system.domain
    if type(domain) not in (
        FreeDomain,
        PeriodicDomain,
        LeesEdwardsDomain,
        ReflectDomain,
        ReflectSphereDomain,
    ):
        return None
    collider = system.collider
    if hasattr(collider, "neighbor_mask"):
        collider = _SearchCells(collider.cell_size, collider.neighbor_mask)
    elif type(collider) is NaiveSimulator:
        collider = replace(
            collider, history=jnp.zeros((0, 0, 0)), overflow=jnp.asarray(False)
        )
    else:
        return None

    # Keep the built-in domain methods. Search does not read rate or cache
    # fields, so local constants avoid retaining their input array arguments.
    fields = {"inv_box_size": jnp.zeros(domain.box_size.shape, domain.box_size.dtype)}
    if type(collider) is NaiveSimulator:
        fields["anchor"] = jnp.zeros(domain.anchor.shape, domain.anchor.dtype)
        if not domain.periodic:
            fields["box_size"] = jnp.ones(domain.box_size.shape, domain.box_size.dtype)
    if type(domain) is FreeDomain:
        fields.update(
            box_size=jnp.ones(domain.box_size.shape, domain.box_size.dtype),
            anchor=jnp.zeros(domain.anchor.shape, domain.anchor.dtype),
        )
    if type(domain) in (PeriodicDomain, LeesEdwardsDomain):
        fields["box_rate"] = jnp.zeros(domain.box_rate.shape, domain.box_rate.dtype)
    if type(domain) is LeesEdwardsDomain:
        for name in ("gamma_dot", "alpha_axis", "beta_axis"):
            value = getattr(domain, name)
            fields[name] = jnp.zeros(value.shape, value.dtype)
    if type(domain) in (ReflectDomain, ReflectSphereDomain):
        value = domain.restitution_coefficient
        fields["restitution_coefficient"] = jnp.zeros(value.shape, value.dtype)
    return (
        _SearchState(
            state.pos,
            state.clump_id,
            state.bond_id,
            only_spheres=bool(getattr(state, "only_spheres", False)),
        ),
        _SearchSystem(
            replace(domain, **fields), collider, system.interact_same_bond_id
        ),
    )


def _search_pairs(
    state: Any,
    system: Any,
    cutoff: Any,
    capacity: int | None,
    search_radii: Any | None,
    skin: Any,
    *,
    search_aabbs: tuple[Any, Any] | None = None,
) -> tuple[Any, ...]:
    """Keep scalar search and share traversal for explicit environment batches."""
    compact = _compact_search_inputs(state, system)
    if compact is None:
        # Custom domains can read any full-system field through their methods.
        return _search_pairs_scalar(
            state, system, cutoff, capacity, search_radii, skin, search_aabbs
        )
    state, system = compact
    # Search outputs are discrete. The later force evaluation reads the original
    # differentiable state and system, outside this custom batching boundary.
    state, system, cutoff, search_radii, skin, search_aabbs = jax.tree.map(
        jax.lax.stop_gradient, (state, system, cutoff, search_radii, skin, search_aabbs)
    )

    @custom_vmap
    def dispatch(
        state: Any,
        system: Any,
        cutoff: Any,
        search_radii: Any,
        skin: Any,
        search_aabbs: Any,
    ) -> Any:
        return _search_pairs_scalar(
            state, system, cutoff, capacity, search_radii, skin, search_aabbs
        )

    @dispatch.def_vmap
    def mapped(
        axis_size: int,
        in_batched: Any,
        state: Any,
        system: Any,
        cutoff: Any,
        search_radii: Any,
        skin: Any,
        search_aabbs: Any,
    ) -> Any:
        axes = jax.tree.map(lambda batched: 0 if batched else None, in_batched)
        result = jax.vmap(
            lambda state, system, cutoff, search_radii, skin, search_aabbs: (
                _search_pairs_batched(
                    state, system, cutoff, capacity, search_radii, skin, search_aabbs
                )
            ),
            in_axes=tuple(axes),
            axis_size=axis_size,
        )(state, system, cutoff, search_radii, skin, search_aabbs)
        return result, jax.tree.map(lambda _: True, result)

    return dispatch(state, system, cutoff, search_radii, skin, search_aabbs)


def _prepare_search_partition(
    state: Any, system: Any, cutoff: Any
) -> tuple[Any, Any, Any, Any, Any]:
    """Return ``(system, perm, starts, ends, hash_overflow)`` for cell or naive search."""
    n = state.N
    collider = system.collider
    rows = jnp.arange(n)
    pos = state.pos
    if hasattr(collider, "neighbor_mask"):
        system = system.domain.update_bounds(pos, system, padding=cutoff)
        cell_size = _effective_cell_size(collider, cutoff)
        (
            perm,
            hashes,
            p_coords,
            grid_dims,
            grid_strides,
            eff_cell_size,
            hash_overflow,
        ) = _get_spatial_partition_grid(pos, system, cell_size, rows)
        stencil = _neighbor_hashes_from_coords(
            p_coords,
            grid_dims,
            grid_strides,
            eff_cell_size,
            collider.neighbor_mask,
            system.domain,
        )
        stencil = _dedup_periodic_stencil(
            stencil, grid_dims, collider.neighbor_mask, system.domain
        )
        starts = _cell_starts(hashes, stencil)
        safe = jnp.minimum(starts, n - 1)
        present = (starts < n) & (hashes[safe] == stencil)
        ends = jnp.where(present, _sorted_cell_run_ends(hashes)[safe], starts)
    else:
        # The all-pairs backend uses one cell, retaining O(N^2) search cost.
        from .naive import NaiveSimulator

        if not isinstance(collider, NaiveSimulator):
            raise ValueError("NeighborList requires CellList, MultiCellList, or naive")
        perm = rows
        starts = jnp.zeros((n, 1), dtype=int)
        ends = jnp.full((n, 1), n, dtype=int)
        hash_overflow = jnp.asarray(False)
    return system, perm, starts, ends, hash_overflow


def _search_pairs_naive(
    state: Any,
    system: Any,
    cutoff: Any,
    capacity: int | None,
    search_radii: Any | None,
    skin: Any,
    search_aabbs: tuple[Any, Any] | None = None,
) -> tuple[Any, ...]:
    """Chunked all-pairs neighbor-list builder for the naive secondary backend."""
    n = state.N
    pos = state.pos
    cutoff_sq = cutoff**2
    cols = jnp.arange(n)
    row_chunk = min(n, 256)
    padded_n = (n + row_chunk - 1) // row_chunk * row_chunk
    batches = jnp.arange(padded_n).reshape(-1, row_chunk)

    def pair_mask(rows: Any) -> Any:
        safe_rows = jnp.minimum(rows, n - 1)
        delta = system.domain.displacement(
            pos[safe_rows, None, :], pos[None, :, :], system
        )
        dist_sq = norm2(delta)
        valid = (rows[:, None] < n) & (dist_sq <= cutoff_sq)
        if search_radii is not None:
            reach = search_radii[safe_rows, None] + search_radii[None, :] + skin
            valid &= dist_sq <= reach**2
        if search_aabbs is not None:
            aabb_c, aabb_h = search_aabbs
            dr_ab = system.domain.displacement(
                aabb_c[safe_rows, None, :], aabb_c[None, :, :], system
            )
            valid &= (
                (aabb_h[safe_rows, None, 0] >= 0.0)
                & (aabb_h[None, :, 0] >= 0.0)
                & jnp.all(
                    jnp.abs(dr_ab)
                    <= aabb_h[safe_rows, None, :] + aabb_h[None, :, :] + skin,
                    axis=-1,
                )
            )
        valid &= valid_interaction_mask(
            state.clump_id[None, :],
            state.clump_id[safe_rows, None],
            state.bond_id[None, :, :],
            safe_rows[:, None],
            system.interact_same_bond_id,
        ).astype(bool)
        return valid

    counts = jax.lax.map(lambda rows: pair_mask(rows).sum(axis=1), batches).reshape(-1)[
        :n
    ]
    if capacity is None:
        return counts, jnp.asarray(False)
    offsets, overflow = _capacity_offsets(counts, capacity)
    neighbors = jnp.full_like(counts, -1, shape=(capacity,), dtype=int)
    if capacity == 0:
        return neighbors, offsets, overflow

    def fill_chunk(neighbors: Any, rows: Any) -> tuple[Any, None]:
        safe_rows = jnp.minimum(rows, n - 1)
        valid = pair_mask(rows)
        base = offsets[safe_rows]
        budget = jnp.where(rows < n, offsets[safe_rows + 1] - base, 0)
        ranks = jnp.cumsum(valid, axis=1) - 1
        writes = jnp.where(
            valid & (ranks < budget[:, None]),
            base[:, None] + jnp.minimum(ranks, budget[:, None]),
            capacity,
        )
        dst = jnp.broadcast_to(cols[None, :], valid.shape)
        neighbors = neighbors.at[writes].set(dst, mode="drop")
        return neighbors, None

    neighbors, _ = jax.lax.scan(fill_chunk, neighbors, batches)
    return neighbors, offsets, overflow


def _csr_slot_intervals(
    offsets: Any, counts: Any, rows: Any, safe_rows: Any, n: int
) -> tuple[Any, Any]:
    """Disjoint per-cell write intervals ``(slots, slot_ends)`` in a particle's pooled row."""
    base = offsets[safe_rows, None]
    budget = jnp.where(rows < n, offsets[safe_rows + 1] - offsets[safe_rows], 0)
    slot_ends = base + jnp.minimum(counts[safe_rows].cumsum(axis=1), budget[:, None])
    slots = jnp.concatenate((base, slot_ends[:, :-1]), axis=1)
    return slots, slot_ends


def _dense_sorted_search_pairs(
    state: Any,
    system: Any,
    cell_size: Any,
    neighbor_mask: Any,
    cutoff: Any,
    capacity: int | None,
    search_radii: Any | None,
    skin: Any,
    *,
    prune_cells: bool = False,
    tile_capacity: int | None = None,
    fallback_fn: Any,
    search_aabbs: tuple[Any, Any] | None = None,
    tail_mask: Any | None = None,
    n_small: Any | None = None,
) -> tuple[Any, ...]:
    """Fast 2-pass dense sorted-grid outer-scan neighbor-list builder.

    Avoids ``(N, M)`` stencil/start/end buffers, binary search, ``while_loop``
    host syncs, and atomic scatter-adds. When ``tail_mask`` and ``n_small`` are
    provided, masked large primitives are placed in a contiguous tail bin
    ``[n_small, N)`` outside the fine cell table and tested directly against all
    particles (dual-scale broad-phase). Falls back cleanly to ``fallback_fn``
    when the grid is sparse, wraps onto itself, or exceeds the dense width cap.
    """
    n = state.N
    pos = state.pos
    iota = jax.lax.iota(dtype=int, size=n)
    meta, use_dense = _prepare_dense_grid(
        pos,
        system,
        cell_size,
        neighbor_mask,
        iota,
        prune_cells=prune_cells,
        tail_mask=tail_mask,
    )
    perm = meta.perm
    p_cell_hash = meta.p_cell_hash
    p_cell_coords = meta.p_cell_coords
    grid_dims = meta.grid_dims
    grid_strides = meta.grid_strides
    eff_cell_size = meta.eff_cell_size
    hash_overflow = meta.hash_overflow
    cap_dense = meta.cap_dense
    periodic = meta.periodic
    has_shear = meta.has_shear
    do_prune = meta.do_prune
    shear_r = meta.shear_r
    use_compact_shear = meta.use_compact_shear
    has_tail = n_small is not None

    def run_dense(cap: int) -> tuple[Any, ...]:
        pos_s = pos[perm]
        coords_s = p_cell_coords[perm].astype(int)
        clumps_s = state.clump_id[perm]
        bonds_s = state.bond_id[perm]
        search_radii_s = None if search_radii is None else search_radii[perm]
        aabb_c_s = None if search_aabbs is None else search_aabbs[0][perm]
        aabb_h_s = None if search_aabbs is None else search_aabbs[1][perm]
        dims_i = grid_dims.astype(int)
        strides_i = grid_strides.astype(int)
        offsets_mask = neighbor_mask.astype(int)
        cutoff_sq = cutoff**2
        interact_same = system.interact_same_bond_id

        cell_counts, cell_offsets = _build_dense_cell_table(p_cell_hash, cap)

        if do_prune:
            cell_center, cell_half = _loose_cell_aabbs(pos_s, pos_s, p_cell_hash)
        else:
            cell_center = cell_half = None

        chunk_size = min(n, 65_536)

        def run_pure_dense_build() -> tuple[Any, ...]:
            def stencil_prefix_batch(
                b_iota: Any, b_coords: Any
            ) -> tuple[Any, Any, Any, Any]:
                return _dense_stencil_prefix_batch(
                    b_iota,
                    b_coords,
                    n=n,
                    pos_s=pos_s,
                    dims_i=dims_i,
                    strides_i=strides_i,
                    eff_cell_size=eff_cell_size,
                    grid_dims=grid_dims,
                    grid_strides=grid_strides,
                    neighbor_mask=neighbor_mask,
                    offsets_mask=offsets_mask,
                    cell_offsets=cell_offsets,
                    system=system,
                    cap=cap,
                    periodic=periodic,
                    has_shear=has_shear,
                    use_compact_shear=use_compact_shear,
                    shear_r=shear_r,
                    do_prune=do_prune,
                    cell_center=cell_center,
                    cell_half=cell_half,
                    prune_rad=cutoff if do_prune else None,
                )

            (
                pre_starts,
                _pre_lens,
                pre_pref,
                pre_totals,
                max_total,
                tile_overflow,
            ) = _dense_grid_stats(
                n,
                chunk_size,
                iota,
                coords_s,
                stencil_prefix_batch,
                cell_counts=cell_counts,
                dims_i=dims_i,
                strides_i=strides_i,
                offsets_mask=offsets_mask,
                periodic=periodic,
                has_shear=has_shear,
                do_prune=do_prune,
                tile_capacity=tile_capacity,
                hash_overflow=hash_overflow,
            )

            def eval_candidates(
                b_iota: Any,
                starts_m: Any,
                pref_m: Any,
                totals: Any,
                slots: Any,
            ) -> tuple[Any, Any]:
                def one(s: Any, st_m: Any, pr_m: Any, tot: Any) -> tuple[Any, Any]:
                    k = _compacted_stencil_decode(st_m, pr_m, slots)
                    sk = jnp.minimum(k, n - 1)
                    dr = system.domain.displacement(pos_s[s], pos_s[sk], system)
                    dist_sq = norm2(dr)
                    valid = (slots < tot) & (dist_sq <= cutoff_sq)
                    if has_tail:
                        valid = valid & (s < n_small)
                    if search_radii_s is not None:
                        reach = search_radii_s[s] + search_radii_s[sk] + skin
                        valid = valid & (dist_sq <= reach * reach)
                    if aabb_c_s is not None and aabb_h_s is not None:
                        dr_ab = system.domain.displacement(
                            aabb_c_s[s], aabb_c_s[sk], system
                        )
                        valid = (
                            valid
                            & (aabb_h_s[s, 0] >= 0.0)
                            & (aabb_h_s[sk, 0] >= 0.0)
                            & jnp.all(
                                jnp.abs(dr_ab) <= aabb_h_s[s] + aabb_h_s[sk] + skin,
                                axis=-1,
                            )
                        )
                    valid = valid & valid_interaction_mask(
                        clumps_s[sk],
                        clumps_s[s],
                        bonds_s[sk],
                        perm[s],
                        interact_same,
                    ).astype(bool)
                    return perm[sk], valid

                return jax.vmap(one)(b_iota, starts_m, pref_m, totals)

            if has_tail:
                tile_l = 32
                l_off = jnp.arange(tile_l, dtype=int)
                row_chunk = min(n, 4096)
                padded_n = (n + row_chunk - 1) // row_chunk * row_chunk
                row_batches = jnp.arange(padded_n, dtype=int).reshape(-1, row_chunk)

                def large_pair_mask(
                    rows_s: Any, lk: Any, lk_ok: Any
                ) -> tuple[Any, Any]:
                    safe_r = jnp.minimum(rows_s, n - 1)
                    safe_l = jnp.minimum(lk, n - 1)
                    dr = system.domain.displacement(
                        pos_s[safe_r, None, :], pos_s[None, safe_l, :], system
                    )
                    d2 = norm2(dr)
                    geo = (rows_s[:, None] < n) & lk_ok[None, :] & (d2 <= cutoff_sq)
                    if search_radii_s is not None:
                        reach = (
                            search_radii_s[safe_r, None]
                            + search_radii_s[None, safe_l]
                            + skin
                        )
                        geo = geo & (d2 <= reach * reach)
                    if aabb_c_s is not None and aabb_h_s is not None:
                        dr_ab = system.domain.displacement(
                            aabb_c_s[safe_r, None, :],
                            aabb_c_s[None, safe_l, :],
                            system,
                        )
                        geo = (
                            geo
                            & (aabb_h_s[safe_r, None, 0] >= 0.0)
                            & (aabb_h_s[None, safe_l, 0] >= 0.0)
                            & jnp.all(
                                jnp.abs(dr_ab)
                                <= aabb_h_s[safe_r, None, :]
                                + aabb_h_s[None, safe_l, :]
                                + skin,
                                axis=-1,
                            )
                        )
                    ok_fwd = geo & valid_interaction_mask(
                        clumps_s[None, safe_l],
                        clumps_s[safe_r, None],
                        bonds_s[None, safe_l, :],
                        perm[safe_r, None],
                        interact_same,
                    ).astype(bool)
                    ok_rev = (
                        geo
                        & (rows_s[:, None] < n_small)
                        & valid_interaction_mask(
                            clumps_s[safe_r, None],
                            clumps_s[None, safe_l],
                            bonds_s[safe_r, None, :],
                            perm[None, safe_l],
                            interact_same,
                        ).astype(bool)
                    )
                    return ok_fwd, ok_rev

                def count_large_all() -> Any:
                    def tile_body(carry: tuple[Any, Any]) -> tuple[Any, Any]:
                        k0, cnt_s = carry
                        lk = k0 + l_off
                        lk_ok = lk < n

                        def row_step(acc_l: Any, rows_s: Any) -> tuple[Any, Any]:
                            ok_fwd, ok_rev = large_pair_mask(rows_s, lk, lk_ok)
                            return acc_l + ok_rev.sum(axis=0, dtype=int), ok_fwd.sum(
                                axis=1, dtype=int
                            )

                        cnt_l_tile, cnt_fwd_chunks = jax.lax.scan(
                            row_step, jnp.zeros((tile_l,), dtype=int), row_batches
                        )
                        cnt_s = cnt_s + cnt_fwd_chunks.reshape(-1)[:n]
                        w_l = jnp.where(lk_ok, lk, n)
                        cnt_s = cnt_s.at[w_l].add(cnt_l_tile, mode="drop")
                        return k0 + tile_l, cnt_s

                    _, cnt_large_s = jax.lax.while_loop(
                        lambda c: c[0] < n,
                        tile_body,
                        (n_small, jnp.zeros((n,), dtype=int)),
                    )
                    return cnt_large_s

                def fill_large_all(neighbors: Any, offsets: Any, cursor_s: Any) -> Any:
                    assert capacity is not None
                    end_s = offsets[perm + 1]

                    def fill_tile(carry: tuple[Any, Any, Any]) -> tuple[Any, Any, Any]:
                        k0, cur_s, nbr = carry
                        lk = k0 + l_off
                        lk_ok = lk < n
                        safe_l = jnp.minimum(lk, n - 1)
                        dst_l = perm[safe_l]

                        def row_fill(
                            st_carry: tuple[Any, Any, Any], rows_s: Any
                        ) -> tuple[tuple[Any, Any, Any], None]:
                            cur_l, cur_rows, nbr_in = st_carry
                            safe_r = jnp.minimum(rows_s, n - 1)
                            ok_fwd, ok_rev = large_pair_mask(rows_s, lk, lk_ok)
                            r_base = cur_rows[safe_r]
                            r_end = end_s[safe_r]
                            rk_f = jnp.cumsum(ok_fwd, axis=1, dtype=int) - 1
                            w_f = jnp.where(
                                ok_fwd & (r_base[:, None] + rk_f < r_end[:, None]),
                                r_base[:, None] + rk_f,
                                capacity,
                            )
                            nbr_in = nbr_in.at[w_f].set(
                                jnp.broadcast_to(dst_l[None, :], ok_fwd.shape),
                                unique_indices=True,
                                mode="drop",
                            )
                            inc_r = jnp.where(
                                rows_s < n, ok_fwd.sum(axis=1, dtype=int), 0
                            )
                            w_r_idx = jnp.where(rows_s < n, safe_r, n)
                            cur_rows = cur_rows.at[w_r_idx].add(inc_r, mode="drop")
                            l_end = end_s[safe_l]
                            rk_rev = jnp.cumsum(ok_rev, axis=0, dtype=int) - 1
                            w_rev = jnp.where(
                                ok_rev & (cur_l[None, :] + rk_rev < l_end[None, :]),
                                cur_l[None, :] + rk_rev,
                                capacity,
                            )
                            nbr_in = nbr_in.at[w_rev].set(
                                jnp.broadcast_to(perm[safe_r][:, None], ok_rev.shape),
                                unique_indices=True,
                                mode="drop",
                            )
                            cur_l = cur_l + ok_rev.sum(axis=0, dtype=int)
                            return (cur_l, cur_rows, nbr_in), None

                        # A large row of this tile gets two kinds of entries in
                        # this pass: the large members of the tile (forward
                        # writes, at its row cursor) and the small rows
                        # (reverse writes). Start the reverse writes after
                        # the forward ones, or the two overwrite each other
                        # and the pairs of two large members are lost.
                        own_fwd, _ = large_pair_mask(lk, lk, lk_ok)
                        init_l_cur = cur_s[safe_l] + own_fwd.sum(axis=1, dtype=int)
                        (final_l_cur, cur_s, nbr), _ = jax.lax.scan(
                            row_fill, (init_l_cur, cur_s, nbr), row_batches
                        )
                        w_l = jnp.where(lk_ok, safe_l, n)
                        cur_s = cur_s.at[w_l].set(final_l_cur, mode="drop")
                        return k0 + tile_l, cur_s, nbr

                    _, _, neighbors = jax.lax.while_loop(
                        lambda c: c[0] < n, fill_tile, (n_small, cursor_s, neighbors)
                    )
                    return neighbors

            widths = (0, 8, 16, 32, 48, 64, 96)

            def _run_within_width(_: Any) -> tuple[Any, ...]:
                cnt_large_s = count_large_all() if has_tail else None

                def build_width(width: int) -> tuple[Any, ...]:
                    if width == 0:
                        cnt_ss_s = jnp.zeros_like(cell_counts, shape=(n,), dtype=int)
                        cnt_tot_s = (
                            cnt_ss_s + cnt_large_s
                            if cnt_large_s is not None
                            else cnt_ss_s
                        )
                        counts = (
                            jnp.empty_like(cnt_tot_s)
                            .at[perm]
                            .set(cnt_tot_s, unique_indices=True)
                        )
                        if capacity is None:
                            return counts, tile_overflow
                        offsets, pair_overflow = _capacity_offsets(counts, capacity)
                        nbr = jnp.full_like(counts, -1, shape=(capacity,), dtype=int)
                        ov = tile_overflow | pair_overflow
                        return (
                            (nbr, offsets, ov, offsets[perm])
                            if has_tail
                            else (nbr, offsets, ov)
                        )

                    slots = jax.lax.iota(dtype=int, size=width)
                    if n <= chunk_size:
                        assert (
                            pre_starts is not None
                            and pre_pref is not None
                            and pre_totals is not None
                        )
                        dst_s, val_s = eval_candidates(
                            iota, pre_starts, pre_pref, pre_totals, slots
                        )
                        cnt_ss_s = val_s.sum(axis=1, dtype=int)
                        cnt_tot_s = (
                            cnt_ss_s + cnt_large_s
                            if cnt_large_s is not None
                            else cnt_ss_s
                        )
                        counts = (
                            jnp.empty_like(cnt_tot_s)
                            .at[perm]
                            .set(cnt_tot_s, unique_indices=True)
                        )
                        if capacity is None:
                            return counts, tile_overflow
                        offsets, pair_overflow = _capacity_offsets(counts, capacity)
                        overflow = tile_overflow | pair_overflow
                        neighbors = jnp.full_like(
                            counts, -1, shape=(capacity,), dtype=int
                        )
                        base_s = offsets[perm]
                        if capacity == 0:
                            return (
                                (neighbors, offsets, overflow, base_s)
                                if has_tail
                                else (neighbors, offsets, overflow)
                            )
                        end_s = offsets[perm + 1]
                        ranks = jnp.cumsum(val_s, axis=1, dtype=int) - 1
                        writes = jnp.where(
                            val_s & (base_s[:, None] + ranks < end_s[:, None]),
                            base_s[:, None] + ranks,
                            capacity,
                        )
                        neighbors = neighbors.at[writes].set(
                            dst_s, unique_indices=True, mode="drop"
                        )
                        return (
                            (neighbors, offsets, overflow, base_s + cnt_ss_s)
                            if has_tail
                            else (neighbors, offsets, overflow)
                        )

                    full = n // chunk_size * chunk_size
                    iota_g = iota[:full].reshape(-1, chunk_size)
                    coords_g = coords_s[:full].reshape(
                        -1, chunk_size, coords_s.shape[-1]
                    )

                    def count_chunk(x: tuple[Any, Any]) -> Any:
                        bi, bc = x
                        st_c, _, pr_c, tot_c = stencil_prefix_batch(bi, bc)
                        _, val_c = eval_candidates(bi, st_c, pr_c, tot_c, slots)
                        return val_c.sum(axis=1, dtype=int)

                    cnt_ss_s = jax.lax.map(count_chunk, (iota_g, coords_g)).reshape(
                        full
                    )
                    if full < n:
                        cnt_ss_s = jnp.concatenate(
                            (cnt_ss_s, count_chunk((iota[full:], coords_s[full:]))),
                            axis=0,
                        )
                    cnt_tot_s = (
                        cnt_ss_s + cnt_large_s if cnt_large_s is not None else cnt_ss_s
                    )
                    counts = (
                        jnp.empty_like(cnt_tot_s)
                        .at[perm]
                        .set(cnt_tot_s, unique_indices=True)
                    )
                    if capacity is None:
                        return counts, tile_overflow
                    offsets, pair_overflow = _capacity_offsets(counts, capacity)
                    overflow = tile_overflow | pair_overflow
                    neighbors = jnp.full_like(counts, -1, shape=(capacity,), dtype=int)
                    base_all = offsets[perm]
                    if capacity == 0:
                        return (
                            (neighbors, offsets, overflow, base_all)
                            if has_tail
                            else (neighbors, offsets, overflow)
                        )
                    end_all = offsets[perm + 1]

                    def fill_chunk(
                        nbr: Any, x: tuple[Any, Any, Any, Any]
                    ) -> tuple[Any, None]:
                        bi, bc, b_base, b_end = x
                        st_c, _, pr_c, tot_c = stencil_prefix_batch(bi, bc)
                        dst_c, val_c = eval_candidates(bi, st_c, pr_c, tot_c, slots)
                        ranks = jnp.cumsum(val_c, axis=1, dtype=int) - 1
                        writes = jnp.where(
                            val_c & (b_base[:, None] + ranks < b_end[:, None]),
                            b_base[:, None] + ranks,
                            capacity,
                        )
                        nbr = nbr.at[writes].set(
                            dst_c, unique_indices=True, mode="drop"
                        )
                        return nbr, None

                    neighbors, _ = jax.lax.scan(
                        fill_chunk,
                        neighbors,
                        (
                            iota_g,
                            coords_g,
                            base_all[:full].reshape(-1, chunk_size),
                            end_all[:full].reshape(-1, chunk_size),
                        ),
                    )
                    if full < n:
                        neighbors, _ = fill_chunk(
                            neighbors,
                            (
                                iota[full:],
                                coords_s[full:],
                                base_all[full:],
                                end_all[full:],
                            ),
                        )
                    return (
                        (neighbors, offsets, overflow, base_all + cnt_ss_s)
                        if has_tail
                        else (neighbors, offsets, overflow)
                    )

                branch_idx = sum((max_total > w).astype(int) for w in widths[:-1])
                branches = tuple(
                    partial(lambda w, _: build_width(w), w) for w in widths
                )
                res = jax.lax.switch(branch_idx, branches, None)
                if has_tail and capacity is not None:
                    neighbors, offsets, overflow, cursor_s = res
                    if capacity > 0:
                        neighbors = fill_large_all(neighbors, offsets, cursor_s)
                    return neighbors, offsets, overflow
                return res

            return jax.lax.cond(
                max_total <= widths[-1],
                _run_within_width,
                lambda _: fallback_fn(),
                None,
            )

        def run_cpu_cell_loop() -> tuple[Any, ...]:
            """On-the-fly stencil cell loop on CPU (avoids binary search and width cap)."""
            max_cc = _shared_max(jnp.max(cell_counts, initial=0))
            pr_s = (
                None
                if search_radii_s is None
                else jnp.concatenate((pos_s, search_radii_s[:, None]), axis=-1)
            )
            sr_skin = None if search_radii_s is None else search_radii_s + skin

            def pair_valid(k: Any, e0: Any) -> tuple[Any, Any]:
                sk = jnp.minimum(k, n - 1)
                if pr_s is not None and sr_skin is not None:
                    pr_k = pr_s[sk]
                    dist_sq = norm2(
                        system.domain.displacement(pos_s, pr_k[:, :-1], system)
                    )
                    reach = sr_skin + pr_k[:, -1]
                    val = (k < e0) & (dist_sq <= cutoff_sq) & (dist_sq <= reach * reach)
                else:
                    dist_sq = norm2(system.domain.displacement(pos_s, pos_s[sk], system))
                    val = (k < e0) & (dist_sq <= cutoff_sq)
                if aabb_c_s is not None and aabb_h_s is not None:
                    dr_ab = system.domain.displacement(aabb_c_s, aabb_c_s[sk], system)
                    val = (
                        val
                        & (aabb_h_s[:, 0] >= 0.0)
                        & (aabb_h_s[sk, 0] >= 0.0)
                        & jnp.all(
                            jnp.abs(dr_ab) <= aabb_h_s + aabb_h_s[sk] + skin, axis=-1
                        )
                    )
                ci, cj = (sk, iota) if state.only_spheres else (clumps_s[sk], clumps_s)
                val = val & valid_interaction_mask(
                    ci, cj, bonds_s[sk], perm, interact_same
                ).astype(bool)
                return sk, val

            cnt_s = _cpu_stencil_loop(
                coords_s, offsets_mask, dims_i, strides_i, cell_offsets, max_cc, periodic,
                jnp.zeros_like(cell_counts, shape=(n,), dtype=int),
                lambda k, e0, c: c + pair_valid(k, e0)[1].astype(int),
            )
            counts = jnp.empty_like(cnt_s).at[perm].set(cnt_s, unique_indices=True)
            if capacity is None:
                return counts, hash_overflow
            offsets, pair_overflow = _capacity_offsets(counts, capacity)
            overflow = hash_overflow | pair_overflow
            neighbors = jnp.full_like(counts, -1, shape=(capacity,), dtype=int)
            if capacity == 0:
                return neighbors, offsets, overflow
            base_all, end_all = offsets[perm], offsets[perm + 1]

            def fill_step(k: Any, e0: Any, carry: tuple[Any, Any]) -> tuple[Any, Any]:
                cur, nb = carry
                sk, val = pair_valid(k, e0)
                w = jnp.where(val & (cur < end_all), cur, capacity)
                nb = nb.at[w].set(perm[sk], unique_indices=True, mode="drop")
                return cur + val.astype(int), nb

            _, neighbors = _cpu_stencil_loop(
                coords_s, offsets_mask, dims_i, strides_i, cell_offsets, max_cc, periodic,
                (base_all, neighbors), fill_step,
            )
            return neighbors, offsets, overflow

        def run_pure_fallback() -> tuple[Any, ...]:
            from ._pallas import has_manual_axes

            if (
                not has_shear
                and not do_prune
                and not has_tail
                and tile_capacity is None
                and not has_manual_axes(state, system)
            ):
                return jax.lax.platform_dependent(
                    cpu=run_cpu_cell_loop, default=run_pure_dense_build
                )
            return run_pure_dense_build()

        if shear_r >= 1 and (not has_shear or use_compact_shear):
            from ._pallas import try_pallas_build_pairs

            pallas_res = try_pallas_build_pairs(
                pos_s,
                coords_s,
                cell_offsets,
                dims_i,
                strides_i,
                eff_cell_size,
                perm,
                clumps_s,
                bonds_s,
                search_radii_s,
                system,
                cutoff,
                skin,
                interact_same,
                hash_overflow,
                shear_r,
                capacity,
                only_spheres=bool(state.only_spheres),
                do_prune=do_prune,
                cell_center=cell_center,
                cell_half=cell_half,
                tile_capacity=tile_capacity,
                pure_fallback=run_pure_fallback,
                n_small=n_small,
                aabb_center_s=aabb_c_s,
                aabb_half_s=aabb_h_s,
            )
            if pallas_res is not None:
                return pallas_res

        return run_pure_fallback()

    return jax.lax.cond(
        use_dense,
        lambda _: run_dense(cap_dense),
        lambda _: fallback_fn(),
        None,
    )


def _search_pairs_impl(
    state: Any,
    system: Any,
    cutoff: Any,
    capacity: int | None,
    search_radii: Any | None,
    skin: Any,
    *,
    shared_loop: bool,
    search_aabbs: tuple[Any, Any] | None = None,
) -> tuple[Any, ...]:
    n = state.N
    if n == 0:
        if capacity is None:
            return jnp.zeros((0,), dtype=int), jnp.asarray(False)
        return (
            jnp.full((capacity,), -1, dtype=int),
            jnp.zeros((1,), dtype=int),
            jnp.asarray(False),
        )
    if not hasattr(system.collider, "neighbor_mask"):
        from .naive import NaiveSimulator

        if not isinstance(system.collider, NaiveSimulator):
            raise ValueError("NeighborList requires CellList, MultiCellList, or naive")
        return _search_pairs_naive(
            state, system, cutoff, capacity, search_radii, skin, search_aabbs
        )

    def run_legacy() -> tuple[Any, ...]:
        sys_p, perm, starts, ends, hash_overflow = _prepare_search_partition(
            state, system, cutoff
        )
        pos = state.pos
        pos_s = pos[perm]
        clumps_s = state.clump_id[perm]
        bonds_s = state.bond_id[perm]
        search_radii_s = None if search_radii is None else search_radii[perm]
        aabb_c = None if search_aabbs is None else search_aabbs[0]
        aabb_h = None if search_aabbs is None else search_aabbs[1]
        aabb_c_s = None if aabb_c is None else aabb_c[perm]
        aabb_h_s = None if aabb_h is None else aabb_h[perm]
        batch_size = min(n, _SEARCH_BATCH_SIZE)
        padded_n = (n + batch_size - 1) // batch_size * batch_size
        batches = jnp.arange(padded_n).reshape(-1, batch_size)
        data = (
            pos,
            pos_s,
            perm,
            state.clump_id,
            clumps_s,
            bonds_s,
            sys_p,
            cutoff**2,
            search_radii,
            search_radii_s,
            skin,
            aabb_c,
            aabb_h,
            aabb_c_s,
            aabb_h_s,
        )

        def count_batch(rows: Any) -> Any:
            safe_rows = jnp.minimum(rows, n - 1)
            begin = starts[safe_rows]
            end = jnp.where(rows[:, None] < n, ends[safe_rows], begin)
            if shared_loop:
                steps = jnp.max((end - begin + 3) // 4, initial=0)
                initial = jnp.zeros_like(pos, shape=begin.shape, dtype=int)
                return _count_search_loop(steps, initial, (data, rows, begin, end))

            def step(carry: Any) -> Any:
                cursor, count = carry
                _, valid = _search_pair_candidates(
                    data, rows, cursor, end, need_dst=False
                )
                return cursor + 4, count + valid.sum(axis=-1)

            return jax.lax.while_loop(
                lambda x: jnp.any(x[0] < end),
                step,
                (
                    begin,
                    jnp.zeros_like(
                        _search_pair_candidates(data, rows, begin, end, need_dst=False)[
                            1
                        ].sum(axis=-1)
                    ),
                ),
            )[1]

        counts = jax.lax.map(count_batch, batches).reshape(padded_n, -1)[:n]
        if capacity is None:
            return counts.sum(axis=1), hash_overflow
        offsets, overflow = _capacity_offsets(counts.sum(axis=1), capacity)
        overflow = overflow | hash_overflow
        neighbors = jnp.full_like(counts, -1, shape=(capacity,), dtype=int)
        if capacity == 0:
            return neighbors, offsets, overflow

        def fill_batch(neighbors: Any, rows: Any) -> Any:
            safe_rows = jnp.minimum(rows, n - 1)
            slots, slot_ends = _csr_slot_intervals(offsets, counts, rows, safe_rows, n)
            begin = starts[safe_rows]
            end = jnp.where(rows[:, None] < n, ends[safe_rows], begin)
            if shared_loop:
                steps = jnp.max(
                    jnp.where(slot_ends > slots, (end - begin + 3) // 4, 0), initial=0
                )
                _, neighbors = _fill_search_loop(
                    steps, (slots, neighbors), (data, rows, begin, end, slot_ends)
                )
                return neighbors, None

            def step(carry: Any) -> Any:
                cursor, cur_slots, cur_neighbors = carry
                dst, valid = _search_pair_candidates(
                    data, rows, cursor, end, need_dst=True
                )
                ranks = jnp.cumsum(valid, axis=-1) - 1
                remaining = slot_ends - cur_slots
                writes = cur_slots[..., None] + jnp.minimum(ranks, remaining[..., None])
                writes = jnp.where(
                    valid & (ranks < remaining[..., None]), writes, capacity
                )
                cur_neighbors = cur_neighbors.at[writes].set(dst, mode="drop")
                return (
                    cursor + 4,
                    cur_slots + jnp.minimum(valid.sum(axis=-1), remaining),
                    cur_neighbors,
                )

            *_, neighbors = jax.lax.while_loop(
                lambda x: jnp.any(x[1] < slot_ends),
                step,
                (begin, slots, neighbors),
            )
            return neighbors, None

        neighbors, _ = jax.lax.scan(fill_batch, neighbors, batches)
        return neighbors, offsets, overflow

    def run_single_scale(_: Any = None) -> tuple[Any, ...]:
        sys_b = system.domain.update_bounds(state.pos, system, padding=cutoff)
        cell_size = _effective_cell_size(sys_b.collider, cutoff)
        return _dense_sorted_search_pairs(
            state,
            sys_b,
            cell_size,
            sys_b.collider.neighbor_mask,
            cutoff,
            capacity,
            search_radii,
            skin,
            prune_cells=False,
            tile_capacity=None,
            fallback_fn=run_legacy,
            search_aabbs=search_aabbs,
        )

    if search_radii is not None and n >= 32:
        eff_r = (
            jnp.where(search_aabbs[1][:, 0] >= 0.0, search_radii, 0.0)
            if search_aabbs is not None
            else search_radii
        )
        r_min = jnp.min(search_radii)
        r_max = jnp.max(eff_r)
        eps_r = jnp.asarray(1e-6, dtype=search_radii.dtype)
        # Skip O(N log N) median sort completely on monodisperse / <=5:1 spheres.
        maybe_split = _shared_all(r_max > 5.0 * jnp.maximum(r_min, eps_r))
        max_large = min(max(n // 4, 1), 2048)

        def _calc_split(_: Any) -> tuple[Any, Any, Any, Any]:
            r_med = jnp.median(search_radii)
            r_thresh = jnp.maximum(2.0 * r_med, eps_r)
            is_large = eff_r > r_thresh
            n_large = jnp.sum(is_large, dtype=int)
            n_small = n - n_large
            small_cutoff = jnp.minimum(cutoff, 2.0 * r_thresh + skin)
            use_split = _shared_all(
                (n_large > 0)
                & (n_large <= max_large)
                & (r_max > 2.5 * r_thresh)
                & (small_cutoff > 0.0)
            )
            return use_split, is_large, n_small, small_cutoff

        def _no_split(_: Any) -> tuple[Any, Any, Any, Any]:
            return (
                jnp.asarray(False),
                jnp.zeros((n,), dtype=bool),
                jnp.asarray(n, dtype=int),
                jnp.asarray(cutoff, dtype=search_radii.dtype),
            )

        use_split, is_large, n_small, small_cutoff = jax.lax.cond(
            maybe_split, _calc_split, _no_split, None
        )

        def run_mixed_scale(_: Any) -> tuple[Any, ...]:
            neighbor_mask = system.collider.neighbor_mask
            stencil_reach = jnp.maximum(jnp.max(jnp.abs(neighbor_mask)), 1)
            small_cell_size = small_cutoff / stencil_reach
            sys_s = system.domain.update_bounds(state.pos, system, padding=small_cutoff)
            return _dense_sorted_search_pairs(
                state,
                sys_s,
                small_cell_size,
                neighbor_mask,
                cutoff,
                capacity,
                search_radii,
                skin,
                prune_cells=False,
                tile_capacity=None,
                fallback_fn=run_legacy,
                search_aabbs=search_aabbs,
                tail_mask=is_large,
                n_small=n_small,
            )

        return jax.lax.cond(use_split, run_mixed_scale, run_single_scale, None)

    return run_single_scale()


def _search_pairs_scalar(
    state: Any,
    system: Any,
    cutoff: Any,
    capacity: int | None,
    search_radii: Any | None,
    skin: Any,
    search_aabbs: tuple[Any, Any] | None = None,
) -> tuple[Any, ...]:
    return _search_pairs_impl(
        state,
        system,
        cutoff,
        capacity,
        search_radii,
        skin,
        shared_loop=False,
        search_aabbs=search_aabbs,
    )


def _search_pairs_batched(
    state: Any,
    system: Any,
    cutoff: Any,
    capacity: int | None,
    search_radii: Any | None,
    skin: Any,
    search_aabbs: tuple[Any, Any] | None = None,
) -> tuple[Any, ...]:
    return _search_pairs_impl(
        state,
        system,
        cutoff,
        capacity,
        search_radii,
        skin,
        shared_loop=True,
        search_aabbs=search_aabbs,
    )


def remap_history(
    old: Any, old_src: Any, old_dst: Any, new_src: Any, new_dst: Any, initialized: Any
) -> Any:
    """Lexicographic pair lookup without N*N integer keys or quadratic matches."""
    if old_dst.size == 0 or old.size == 0:
        return initialized
    src, dst, order = jax.lax.sort(
        (old_src, old_dst, jnp.arange(old_dst.size)), num_keys=2
    )
    lo = jnp.zeros_like(new_dst, dtype=int)
    hi = jnp.full_like(new_dst, old_dst.size, dtype=int)

    def step(_: Any, bounds: Any) -> Any:
        lo, hi = bounds
        mid = (lo + hi) // 2
        idx = jnp.minimum(mid, old_dst.size - 1)
        less = (src[idx] < new_src) | ((src[idx] == new_src) & (dst[idx] < new_dst))
        return jnp.where(less, mid + 1, lo), jnp.where(less, hi, mid)

    # Old keys and new source IDs can have axes absent from new destinations.
    lo, hi = step(0, (lo, hi))
    lo, _ = jax.lax.fori_loop(1, old_dst.size.bit_length(), step, (lo, hi))
    idx = jnp.minimum(lo, old_dst.size - 1)
    found = (
        (lo < old_dst.size)
        & (src[idx] == new_src)
        & (dst[idx] == new_dst)
        & (new_dst >= 0)
    )
    found = found.reshape(found.shape + (1,) * (initialized.ndim - found.ndim))
    return jnp.where(found, old[order[idx]], initialized)


def _remap_csr_sort(
    old_history: Any,
    initialized: Any,
    old_offsets: Any,
    old_dst: Any,
    new_offsets: Any,
    new_dst: Any,
) -> Any:
    return remap_history(
        old_history,
        _csr_sources(old_offsets, old_dst.size),
        old_dst,
        _csr_sources(new_offsets, new_dst.size),
        new_dst,
        initialized,
    )


@jax.custom_jvp
def _remap_csr_history_cpu(
    old_history: Any,
    initialized: Any,
    old_offsets: Any,
    old_dst: Any,
    new_offsets: Any,
    new_dst: Any,
) -> Any:
    """Remap CSR pair history by scanning each particle's old row on CPU."""
    n = int(old_offsets.shape[0]) - 1
    if n == 0 or old_dst.size == 0 or old_history.size == 0 or new_dst.size == 0:
        return initialized
    old_cap, new_cap = old_dst.size, new_dst.size
    os, oe = old_offsets[:-1], old_offsets[1:]
    ns, ne = new_offsets[:-1], new_offsets[1:]
    max_old = _shared_max(jnp.max(oe - os, initial=0))
    max_new = _shared_max(jnp.max(ne - ns, initial=0))
    use_local = _shared_all(jnp.maximum(max_old, max_new) <= 128)
    hist_extra = (1,) * (initialized.ndim - 1)

    def _scan_rows(_: Any) -> Any:
        def new_lane_body(l_new: Any, h_out: Any) -> Any:
            slots_new = ns + l_new
            safe_new = jnp.minimum(slots_new, new_cap - 1)
            dst_new = new_dst[safe_new]
            valid_new = (slots_new < ne) & (dst_new >= 0)

            def old_lane_body(l_old: Any, h_val: Any) -> Any:
                slots_old = os + l_old
                safe_old = jnp.minimum(slots_old, old_cap - 1)
                hit = valid_new & (slots_old < oe) & (old_dst[safe_old] == dst_new)
                return jnp.where(
                    hit.reshape((n,) + hist_extra), old_history[safe_old], h_val
                )

            matched = jax.lax.fori_loop(
                0, max_old, old_lane_body, initialized[safe_new]
            )
            w = jnp.where(valid_new, slots_new, new_cap)
            return h_out.at[w].set(matched, unique_indices=True, mode="drop")

        return jax.lax.fori_loop(0, max_new, new_lane_body, initialized)

    return jax.lax.cond(
        use_local,
        _scan_rows,
        lambda _: _remap_csr_sort(
            old_history, initialized, old_offsets, old_dst, new_offsets, new_dst
        ),
        None,
    )


@_remap_csr_history_cpu.defjvp
def _remap_csr_history_cpu_jvp(primals: Any, tangents: Any) -> Any:
    p_oh, p_init, p_ooff, p_odst, p_noff, p_ndst = primals
    t_oh, t_init, *_ = tangents
    return (
        _remap_csr_history_cpu(*primals),
        jax.jvp(
            lambda oh, init: _remap_csr_sort(oh, init, p_ooff, p_odst, p_noff, p_ndst),
            (p_oh, p_init),
            (t_oh, t_init),
        )[1],
    )


def _valid_pairs(neighbors: Any) -> tuple[Any, Any]:
    # The cache build already drops same-clump and bond-excluded pairs; editing
    # clump_id, bond_id, or interact_same_bond_id requires explicit invalidation.
    return jnp.maximum(neighbors, 0), neighbors >= 0


def pair_values(
    state: Any,
    system: Any,
    pos: Any,
    sources: Any,
    neighbors: Any,
    history: Any,
    *,
    advance_history: bool,
    quasistatic: bool = False,
) -> tuple[Any, ...]:
    """Evaluate scalar-pair laws with shared positions and interaction masking."""
    i = sources
    j, valid = _valid_pairs(neighbors)
    force, torque, updated = jax.vmap(
        lambda a, b, h: system.force_model.force(
            a,
            b,
            pos,
            state,
            system,
            h,
            advance_history=advance_history,
            quasistatic=quasistatic,
        ),
        in_axes=(None if i.ndim == 0 else 0, 0, 0),
    )(i, j, history)
    force = jnp.where(valid[:, None], force, 0.0)
    torque = jnp.where(valid[:, None], torque, 0.0)
    if advance_history:
        initialized = system.force_model.init_history(neighbors.shape, state.dim)
        mask = valid.reshape(valid.shape + (1,) * (updated.ndim - 1))
        updated = jnp.where(mask, updated, initialized)
    else:
        updated = history
    return force, torque, updated


def _build_one_cache(
    state: Any,
    system: Any,
    cutoff: Any,
    metric: Any,
    facet_id: Any,
) -> Any:
    """Unconditionally rebuild a single replica's CSR neighbor list and remap history."""
    from ._pallas import pallas_remap_csr_history

    col = system.collider
    search_radii = system.force_model.search_radii(state, system)
    search_aabbs = system.force_model.search_aabbs(state, system)
    nl, offsets, overflow = build_pairs(
        state,
        replace(system, collider=col.secondary_collider),
        cutoff + col.skin,
        col.neighbor_list.size,
        search_radii=search_radii,
        skin=col.skin,
        search_aabbs=search_aabbs,
    )
    initialized = system.force_model.init_history(nl.shape, state.dim) + jnp.zeros_like(
        col.history
    )
    if col.history.size:
        for source in (nl, offsets, col.neighbor_list, col.row_offsets):
            initialized = initialized + jnp.zeros_like(
                source, shape=col.history.shape, dtype=col.history.dtype
            )
    def _remap_fallback() -> Any:
        from ._pallas import has_manual_axes

        args = (col.history, initialized, col.row_offsets, col.neighbor_list, offsets, nl)
        if has_manual_axes(state, system):
            return _remap_csr_sort(*args)
        return jax.lax.platform_dependent(
            cpu=lambda: _remap_csr_history_cpu(*args),
            default=lambda: _remap_csr_sort(*args),
        )

    history = jax.lax.cond(
        col.n_build_times == 0,
        lambda _: initialized,
        lambda _: pallas_remap_csr_history(
            col.history,
            col.row_offsets,
            col.neighbor_list,
            offsets,
            nl,
            initialized,
            _remap_fallback,
        ),
        None,
    )
    return replace(
        col,
        neighbor_list=nl,
        row_offsets=offsets,
        history=history,
        overflow=overflow,
        old_pos=state.pos,
        n_build_times=col.n_build_times + 1,
        metric_snapshot=metric,
        physical_cutoff_snapshot=cutoff,
        skin_snapshot=col.skin,
        skin_budget=col.skin,
        facet_id_snapshot=facet_id,
        invalidated=jnp.zeros_like(col.invalidated),
    )


@custom_vmap
def _rebuild_selected(
    needs_build: Any,
    state: Any,
    system: Any,
    cutoff: Any,
    metric: Any,
    facet_id: Any,
) -> Any:
    """Rebuild only replicas with ``needs_build=True``, sub-batching under ``vmap``."""
    return jax.lax.cond(
        needs_build,
        lambda _: _build_one_cache(state, system, cutoff, metric, facet_id),
        lambda _: system.collider,
        None,
    )


@_rebuild_selected.def_vmap
def _rebuild_selected_vmap(
    axis_size: int,
    in_batched: Any,
    needs_build: Any,
    state: Any,
    system: Any,
    cutoff: Any,
    metric: Any,
    facet_id: Any,
) -> Any:
    needs_b, state_b, sys_b, cut_b, met_b, fid_b = in_batched
    # The loops below carry the collider, so every leaf needs the batch axis.
    col = jax.tree.map(
        lambda x, b: x if b else jnp.broadcast_to(x, (axis_size,) + x.shape),
        system.collider,
        sys_b.collider,
    )
    sys_b = replace(sys_b, collider=jax.tree.map(lambda _: True, sys_b.collider))
    payload_b = (state_b, sys_b, cut_b, met_b, fid_b)
    axes = jax.tree.map(lambda b: 0 if b else None, payload_b)

    def run_all(cur: Any) -> Any:
        def one(nb: Any, *p: Any) -> Any:
            return jax.lax.cond(
                nb,
                lambda _: _build_one_cache(*p),
                lambda _: p[1].collider,
                None,
            )

        return jax.vmap(
            one, in_axes=(0 if needs_b else None, *axes), axis_size=axis_size
        )(needs_build, state, replace(system, collider=cur), cutoff, metric, facet_id)

    n_dirty = jnp.sum(needs_build, dtype=int)

    def run_subbatch(k: int, cur: Any) -> Any:
        ranks = jnp.cumsum(needs_build, dtype=int) - 1
        dirty_idx = (
            jnp.zeros((k,), dtype=int)
            .at[jnp.where(needs_build, ranks, k)]
            .set(jnp.arange(axis_size), mode="drop")
        )
        payload = (state, replace(system, collider=cur), cutoff, metric, facet_id)
        gathered = jax.tree.map(
            lambda x, b: x[dirty_idx] if b else x, payload, payload_b
        )
        rebuilt_k = jax.vmap(_build_one_cache, in_axes=axes, axis_size=k)(*gathered)
        if k == 1:
            # The one index is in bounds. A scatter would first read the old
            # slot back to drop an out-of-bounds write.
            return jax.tree.map(
                lambda old, new: jax.lax.dynamic_update_slice_in_dim(
                    old, new, dirty_idx[0], 0
                ),
                cur,
                rebuilt_k,
            )
        w_idx = jnp.where(jnp.arange(k) < n_dirty, dirty_idx, axis_size)
        return jax.tree.map(
            lambda old, new: old.at[w_idx].set(new, mode="drop"), cur, rebuilt_k
        )

    # Rebuild only the dirty replicas even for small batches: selecting whole
    # pools after rebuilding every replica cost 27% of B=6 step time.
    ks = tuple(k for k in (1, 4, 16) if needs_b and k < axis_size)
    branch_idx = sum((n_dirty > k).astype(int) for k in ks)
    branches = tuple(partial(run_subbatch, k) for k in ks) + (run_all,)
    if col.neighbor_list.size + col.history.size < _IN_PLACE_POOL_SIZE:
        col = jax.lax.cond(
            n_dirty > 0,
            lambda cur: jax.lax.switch(branch_idx, branches, cur),
            lambda cur: cur,
            col,
        )
    else:
        # One 0-or-1-iteration loop for each branch: XLA updates the pools of a
        # loop carry in place, but a conditional copies them.
        for index, rebuild in enumerate(branches):
            col = jax.lax.while_loop(
                lambda carry: carry[0],
                lambda carry: (jnp.asarray(False), rebuild(carry[1])),
                ((n_dirty > 0) & (branch_idx == index), col),
            )[1]
    return col, jax.tree.map(lambda _: True, col)


def _skin_left(col: Any, cutoff: Any) -> Any:
    """Skin that carried deformations and a change of reach have not spent.

    A change of reach spends skin as travel does. A flexible facet changes its
    reach at each step, so an exact comparison would build at each step.
    """
    return col.skin_budget - jnp.abs(cutoff - col.physical_cutoff_snapshot)


def carry_frame(
    col: Any,
    previous: Any,
    current: Any,
    matrix: Any,
    anchor: Any,
    contraction: Any,
) -> Any:
    """Carry the build positions and geometry snapshot through a linear map.

    The list holds every pair whose separation ``d`` at the build positions,
    through any periodic image, is within its reach plus the skin budget
    ``b``. ``matrix`` takes the build positions about ``anchor`` and every
    image vector of the ``previous`` geometry to the ``current`` one, so each
    such separation becomes ``matrix @ d``, no shorter than ``contraction *
    |d|``. An unlisted pair of reach ``c`` then stays farther than
    ``contraction * (c + b)``, which leaves the budget
    ``b - (1 - contraction) * (c + b)``; a map that shortens nothing leaves it
    unchanged. Travel is afterwards measured from the carried positions in
    the current geometry, so particles that the domain moved by the same map
    have spent no skin by it.

    The cache is carried only while its snapshot is the ``previous``
    geometry. Otherwise it is returned unchanged and the next validity check
    sees the geometry change.
    """
    carried = jnp.all(previous == col.metric_snapshot)
    shrink = jnp.maximum(1.0 - contraction, 0.0)
    budget = col.skin_budget - shrink * (col.physical_cutoff_snapshot + col.skin_budget)
    moved = anchor + (col.old_pos - anchor) @ matrix.T
    return replace(
        col,
        old_pos=jnp.where(carried, moved, col.old_pos),
        metric_snapshot=jnp.where(carried, current, col.metric_snapshot),
        skin_budget=jnp.where(carried, budget, col.skin_budget),
    )


@dataclass(frozen=True, slots=True)
class _CacheCheck:
    """Shared cache-validity predicates for rebuild, fused step, and deferred checks."""

    metric: Any
    cutoff: Any
    facet_id: Any
    pos: Any
    displacement: Any | None
    rebuild: Any
    geometry_changed: Any
    state: Any
    system: Any
    horizon: int

    def travel_displacement(self, col: Any) -> Any:
        if self.displacement is not None:
            return self.displacement
        max_disp2 = jnp.max(norm2(self.pos - col.old_pos), initial=0.0)
        return 2.0 * jnp.sqrt(jax.lax.stop_gradient(max_disp2))

    def needs_rebuild(self, domain: Any, col: Any, *, gated: bool = True) -> Any:
        """Whether the cache must be rebuilt, including after a geometry change.

        ``gated=False`` evaluates the geometry branch without a conditional,
        for callers that only run once the geometry is known to have changed.
        """
        scale = domain.search_geometry_scale(col.metric_snapshot)
        if scale is None:
            need_drift = self.geometry_changed & (~self.rebuild)
            return self.rebuild | jax.lax.cond(
                _shared_any(need_drift),
                lambda _: need_drift
                & (
                    self.travel_displacement(col)
                    + domain.search_geometry_drift(col.metric_snapshot, col.old_pos)
                    > _skin_left(col, self.cutoff)
                ),
                lambda _: jnp.zeros_like(need_drift, dtype=bool),
                None,
            )
        if not gated:
            return self._rescaled_needs_rebuild(domain, col, scale)
        return jax.lax.cond(
            _shared_any(self.geometry_changed),
            lambda _: self._rescaled_needs_rebuild(domain, col, scale),
            lambda _: self.rebuild,
            None,
        )

    def _rescaled_needs_rebuild(self, domain: Any, col: Any, scale: Any) -> Any:
        """Rebuild decision once the periodic geometry differs from the last build.

        Travel is measured from the old positions carried along with the box.
        With ``x = anchor + scale * (x0 - anchor) + u``, a pair's separation
        through a fixed image is ``scale * r0 + u_i - u_j`` plus the image
        motion the scale does not carry, so its old separation is at most
        ``(r + 2 max|u| + drift) / min(scale)``. A pair now within its reach
        ``c`` was therefore listed (old separation ``<= c + skin``) while
        ``2 max|u| + drift + (1 - min(scale)) * (c + skin) <= skin``. The
        plain travel test in ``rebuild`` charges the carried motion itself and
        applies only while the geometry is unchanged.
        """
        dim = self.pos.shape[-1]
        other = (
            (col.n_build_times == 0)
            | col.invalidated
            | jnp.any(self.metric[dim + 1 :] != col.metric_snapshot[dim + 1 :])
            | (col.skin != col.skin_snapshot)
            | (self.facet_id != col.facet_id_snapshot)
        )
        ref = col.old_pos + (scale - 1.0) * (col.old_pos - domain.anchor)
        if self.horizon > 0:
            travel = 2.0 * _motion_bound(
                self.state, self.system, self.pos, ref, self.horizon
            )
        else:
            max_disp2 = jnp.max(norm2(self.pos - ref), initial=0.0)
            travel = 2.0 * jnp.sqrt(jax.lax.stop_gradient(max_disp2))
        skin = _skin_left(col, self.cutoff) - jnp.maximum(
            1.0 - jnp.min(scale), 0.0
        ) * (col.physical_cutoff_snapshot + col.skin)
        drift = domain.search_geometry_drift(col.metric_snapshot, col.old_pos)
        return jnp.where(
            self.geometry_changed, other | (travel + drift > skin), self.rebuild
        )


def _max_facet_id(state: Any) -> Any:
    if state.only_spheres:
        return jnp.asarray(-1, dtype=state.facet_id.dtype)
    if state.facet_ids_extra.shape[-1] == 0:
        return jnp.max(state.facet_id, initial=-1)
    return jnp.maximum(
        jnp.max(state.facet_id, initial=-1),
        jnp.max(state.facet_ids_extra, initial=-1),
    )


def _motion_bound(state: Any, system: Any, pos: Any, ref: Any, horizon: int) -> Any:
    """Largest per-sphere travel from ``ref`` since the last build, plus predicted travel.

    Each sphere adds a heuristic ``t |v| + t^2 |a| / 2`` estimate with
    ``t = horizon * dt`` (linear speed, clump rotational speed, and linear
    acceleration; angular acceleration and future force growth are caught on
    deferred steps by :func:`_flag_skin_violation`).
    """
    travel = norm(pos - ref)
    speed = norm(state.vel)
    if not state.only_spheres:
        speed = speed + norm(state.ang_vel) * norm(state._pos_p_rot)
    safe_mass = jnp.where(state.fixed, 1.0, state.mass)
    accel = jnp.where(state.fixed, 0.0, norm(state.force) / safe_mass)
    t = horizon * system.dt
    return jnp.max(
        jax.lax.stop_gradient(travel + t * speed + 0.5 * t * t * accel),
        initial=0.0,
    )


def _inspect_cache(state: Any, system: Any, pos: Any, *, horizon: int) -> _CacheCheck:
    """Evaluate all cache-validity predicates shared by checked and deferred paths."""
    col = system.collider
    dim = state.dim
    metric = system.domain.search_geometry_snapshot()
    if metric.shape != (dim + 3,):
        raise ValueError(
            f"Domain.search_geometry_snapshot() must have shape {(dim + 3,)}"
        )
    max_search_rad = jnp.max(
        system.force_model.search_radii(state, system), initial=0.0
    )
    cutoff = jnp.maximum(col.cutoff, 2 * max_search_rad)
    facet_id = _max_facet_id(state)
    skin = _skin_left(col, cutoff)

    if horizon > 0:
        displacement = 2.0 * _motion_bound(state, system, pos, col.old_pos, horizon)
        skin_spent = displacement > skin
    else:
        displacement = None
        skin_spent = (skin < 0.0) | jnp.any(
            4.0 * norm2(pos - col.old_pos) > skin * skin
        )

    rebuild = (
        skin_spent
        | (col.n_build_times == 0)
        | col.invalidated
        | jnp.any(metric[dim + 1 :] != col.metric_snapshot[dim + 1 :])
        | (col.skin != col.skin_snapshot)
        | (facet_id != col.facet_id_snapshot)
    )
    geometry_changed = jnp.any(metric != col.metric_snapshot)
    return _CacheCheck(
        metric=metric,
        cutoff=cutoff,
        facet_id=facet_id,
        pos=pos,
        displacement=displacement,
        rebuild=rebuild,
        geometry_changed=geometry_changed,
        state=state,
        system=system,
        horizon=horizon,
    )


def _check_and_rebuild_body(
    state: Any, system: Any, pos: Any, *, zero_copy_while: bool
) -> Any:
    """Shared body for ``check_and_rebuild`` (while-loop primal, cond JVP/VJP)."""
    from ._pallas import has_manual_axes as _has_manual_axes

    col = system.collider
    chk = _inspect_cache(state, system, pos, horizon=col._check_horizon)
    use_subbatch = zero_copy_while and not _has_manual_axes(state, system)

    if col.history.size and _has_manual_axes(state, system):
        col = _with_axes(
            col,
            _build_one_cache(
                state,
                replace(system, collider=col),
                chk.cutoff,
                chk.metric,
                chk.facet_id,
            ),
        )

    def maybe_rebuild(cur_col: Any) -> Any:
        needs_build = chk.needs_rebuild(system.domain, cur_col)
        if use_subbatch:
            # No cond around it: a conditional copies the pools it passes on.
            return _rebuild_selected(
                needs_build,
                state,
                replace(system, collider=cur_col),
                chk.cutoff,
                chk.metric,
                chk.facet_id,
            )
        return jax.lax.cond(
            _shared_any(needs_build),
            lambda _: jax.lax.cond(
                needs_build,
                lambda __: _build_one_cache(
                    state,
                    replace(system, collider=cur_col),
                    chk.cutoff,
                    chk.metric,
                    chk.facet_id,
                ),
                lambda __: cur_col,
                None,
            ),
            lambda _: cur_col,
            None,
        )

    do_check = _shared_any(chk.rebuild | chk.geometry_changed)
    if zero_copy_while:
        # A 0-or-1-iteration while_loop lets XLA alias the carry buffer in place
        # on the ~98% no-rebuild steps, avoiding a full copy of neighbor_list
        # and history (29-205+ MB per step!) that lax.cond's false branch inserts.
        _, collider = jax.lax.while_loop(
            lambda carry: carry[0],
            lambda carry: (jnp.asarray(False), maybe_rebuild(carry[1])),
            (do_check, col),
        )
    else:
        collider = jax.lax.cond(
            do_check,
            lambda _: maybe_rebuild(col),
            lambda _: col,
            None,
        )
    return replace(system, collider=collider)


@jax.custom_jvp
def _check_and_rebuild_impl(state: Any, system: Any, pos: Any) -> Any:
    return _check_and_rebuild_body(state, system, pos, zero_copy_while=True)


@_check_and_rebuild_impl.defjvp
def _check_and_rebuild_jvp(primals: Any, tangents: Any) -> Any:
    primal_out = _check_and_rebuild_impl(*primals)
    tangent_out = jax.jvp(
        lambda st, sy, p: _check_and_rebuild_body(st, sy, p, zero_copy_while=False),
        primals,
        tangents,
    )[1]
    return primal_out, tangent_out


def check_and_rebuild(state: Any, system: Any, *, pos: Any | None = None) -> Any:
    """Rebuild the pooled pair cache when the Verlet skin budget is exhausted.

    Particle motion since the last build and any change of the periodic
    geometry since the last build are both charged against the skin: a pair
    separation can change by at most twice the largest displacement, plus
    the domain's bound on image motion. After a box rescale, displacement is
    measured from the old positions carried along with the box, so a rescale
    that moves particles with the box spends only the contraction of the
    list radius. Changes to the search axes, the
    required reach, or the skin itself always rebuild. Adding facets also
    rebuilds, even when an existing larger primitive keeps the global reach
    unchanged. Manual rewiring of ``clump_id``, ``bond_id``, or
    ``interact_same_bond_id`` requires explicit invalidation.
    """
    pos = state.pos if pos is None else pos
    if system.collider._check_horizon < 0:
        return _flag_skin_violation(state, system, pos)
    return _check_and_rebuild_impl(state, system, pos)


def _flag_skin_violation(state: Any, system: Any, pos: Any) -> Any:
    """Deferred step: keep the cache and raise ``overflow`` if it becomes invalid.

    Detects skin exhaustion and cache invalidation without repairing; raise
    ``skin`` or lower ``check_every`` if overflow is observed.
    """
    col = system.collider
    chk = _inspect_cache(state, system, pos, horizon=0)
    exceeded = chk.needs_rebuild(system.domain, col)
    return replace(system, collider=replace(col, overflow=col.overflow | exceeded))


@jax.jit
def reindex_history(state: Any, system: Any, old: Any, new_to_old: jax.Array) -> Any:
    """Build a resized cache and transfer history by original particle index.

    ``system.collider`` must be allocated for ``state``. ``new_to_old[k]`` is
    the original index of particle ``k`` in the reduced state. Both endpoints
    of each new directed pair are mapped to the old cache before looking up
    history. New pairs and padding use the force law's initialized history.
    """
    system = check_and_rebuild(state, system)
    if old.history.size == 0:
        return system
    col = system.collider
    indices = jnp.concatenate((new_to_old, jnp.full((1,), -1, dtype=new_to_old.dtype)))
    source = indices[pair_sources(col)]
    target = indices[jnp.where(col.neighbor_list >= 0, col.neighbor_list, state.N)]
    history = remap_history(
        old.history,
        pair_sources(old),
        old.neighbor_list,
        source,
        target,
        col.history,
    )
    return replace(system, collider=replace(col, history=history))


def _row_reduce(col: Any, initial: Any, evaluate: Any, history: Any = None) -> Any:
    """Reduce bounded row batches, optionally writing disjoint history slots."""
    n, capacity = col.row_offsets.size - 1, col.neighbor_list.size
    if n == 0 or capacity == 0:
        totals = jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + x.shape), initial)
        return totals, history
    dim = col.old_pos.shape[-1]
    width = 16
    batch_size = _ROW_BATCH_SIZE[dim]
    lanes = jnp.arange(width)

    def batch(history: Any, rows: Any) -> Any:
        indices, starts, ends = rows
        limit = jnp.max(ends - starts)
        totals = jax.tree.map(
            lambda x: jnp.broadcast_to(x, (indices.size,) + x.shape), initial
        )

        def body(carry: Any) -> Any:
            offset, totals, history = carry
            slots = starts[:, None] + offset + lanes
            valid = slots < ends[:, None]
            safe = jnp.minimum(slots, capacity - 1)
            neighbors = jnp.where(valid, col.neighbor_list[safe], -1)
            values, updated = evaluate(indices, neighbors, safe)
            totals = jax.tree.map(lambda a, b: a + b.sum(axis=1), totals, values)
            if history is not None:
                # CSR rows own disjoint intervals. Padding is dropped rather
                # than allowed to overwrite the following row's history.
                history = history.at[jnp.where(valid, slots, capacity)].set(
                    updated, mode="drop", unique_indices=True
                )
            return offset + width, totals, history

        carry = (0, totals, history)
        if history is not None:
            carry = _with_axes(carry, body(carry))
            carry = jax.lax.cond(
                _shared_any(limit > 0), body, lambda current: current, carry
            )
        _, totals, history = jax.lax.while_loop(lambda c: c[0] < limit, body, carry)
        return history, totals

    rows = (jnp.arange(n), col.row_offsets[:-1], col.row_offsets[1:])
    if n <= batch_size:
        history, totals = batch(history, rows)
        return totals, history
    full = n // batch_size * batch_size
    if history is not None:
        proposed, _ = batch(history, jax.tree.map(lambda x: x[:batch_size], rows))
        history = _with_axes(history, proposed)
    history, batches = jax.lax.scan(
        batch,
        history,
        jax.tree.map(lambda x: x[:full].reshape(-1, batch_size), rows),
    )
    totals = jax.tree.map(lambda x: x.reshape((full,) + x.shape[2:]), batches)
    if full < n:
        history, tail = batch(history, jax.tree.map(lambda x: x[full:], rows))
        totals = jax.tree.map(lambda a, b: jnp.concatenate((a, b)), totals, tail)
    return totals, history


_CSR_DEGREE_BUCKETS = (0, 2, 4, 8, 12, 16, 24, 32, 64)
# (base_w, tail_w) two-tier CSR buckets for large N when a tiny outlier tail
# inflates max_deg far above typical particle degree (e.g., dilute or clumped).
_CSR_TWO_TIER_SPECS = ((2, 6), (3, 9), (8, 12), (12, 12), (16, 16))
_CSR_TWO_TIER_MIN_N = 4_096


def _eval_csr_chunked(
    state: Any,
    system: Any,
    advance_history: bool,
    quasistatic: bool,
    row_i: Any,
    row_start: Any,
    row_end: Any,
    width: int,
    history: Any = None,
) -> tuple[Any, Any]:
    """Evaluate CSR rows ``(row_i, row_start, row_end)`` up to ``width`` lanes."""
    col = system.collider
    m, capacity = int(row_i.shape[0]), col.neighbor_list.size
    pos = state.pos
    has_torque = system.force_model.has_pair_torque
    h_cur = col.history if history is None else history
    has_history = h_cur.size > 0
    write_history = has_history and advance_history
    batch_size = 16_384 if write_history else 65_536
    lanes = jnp.arange(width)
    empty_hist = system.force_model.init_history((width,), state.dim)

    def eval_row(i: Any, start: Any, end: Any, h_src: Any) -> Any:
        slots = start + lanes
        in_row = slots < end
        safe = jnp.minimum(slots, capacity - 1)
        nbr = col.neighbor_list[safe]
        j = jnp.maximum(nbr, 0)
        valid = in_row & (nbr >= 0)
        h_in = h_src[safe] if has_history else empty_hist
        f, t, h_new = jax.vmap(
            lambda b, h: system.force_model.force(
                i,
                b,
                pos,
                state,
                system,
                h,
                advance_history=advance_history,
                quasistatic=quasistatic,
            )
        )(j, h_in)
        f_masked = jnp.where(valid[:, None], f, 0.0)
        ft = (
            f_masked
            if not has_torque
            else (f_masked, jnp.where(valid[:, None], t, 0.0))
        )
        if not write_history:
            return ft
        h_mask = valid.reshape(valid.shape + (1,) * (h_new.ndim - 1))
        h_out = jnp.where(h_mask, h_new, empty_hist)
        w_slots = jnp.where(in_row, slots, capacity)
        return ft, h_out, w_slots

    def eval_batch_stateless(batch_rows: Any) -> Any:
        b_i, b_start, b_end = batch_rows
        raw = jax.vmap(lambda a, s, e: eval_row(a, s, e, h_cur))(b_i, b_start, b_end)
        if not has_torque:
            return _vec_sum(raw, 1)
        return _vec_sum(raw[0], 1), _vec_sum(raw[1], 1)

    def eval_batch_stateful(h_buf: Any, batch_rows: Any) -> tuple[Any, Any]:
        b_i, b_start, b_end = batch_rows
        ft_raw, h_out, w_slots = jax.vmap(lambda a, s, e: eval_row(a, s, e, h_buf))(
            b_i, b_start, b_end
        )
        ft_sum = (
            _vec_sum(ft_raw, 1)
            if not has_torque
            else (_vec_sum(ft_raw[0], 1), _vec_sum(ft_raw[1], 1))
        )
        h_buf = h_buf.at[w_slots].set(
            h_out.astype(h_buf.dtype), unique_indices=True, mode="drop"
        )
        return h_buf, ft_sum

    rows_all = (row_i, row_start, row_end)
    if not write_history:
        if m <= batch_size:
            return eval_batch_stateless(rows_all), h_cur
        full = m // batch_size * batch_size
        grouped = jax.tree.map(lambda x: x[:full].reshape(-1, batch_size), rows_all)
        out = jax.lax.map(eval_batch_stateless, grouped)
        out = jax.tree.map(lambda x: x.reshape((full,) + x.shape[2:]), out)
        if full < m:
            tail = eval_batch_stateless(jax.tree.map(lambda x: x[full:], rows_all))
            out = jax.tree.map(lambda a, b: jnp.concatenate((a, b), axis=0), out, tail)
        return out, h_cur

    if m <= batch_size:
        h_buf, out = eval_batch_stateful(h_cur, rows_all)
        return out, h_buf
    full = m // batch_size * batch_size
    grouped = jax.tree.map(lambda x: x[:full].reshape(-1, batch_size), rows_all)
    h_buf, out = jax.lax.scan(eval_batch_stateful, h_cur, grouped)
    out = jax.tree.map(lambda x: x.reshape((full,) + x.shape[2:]), out)
    if full < m:
        h_buf, tail = eval_batch_stateful(
            h_buf, jax.tree.map(lambda x: x[full:], rows_all)
        )
        out = jax.tree.map(lambda a, b: jnp.concatenate((a, b), axis=0), out, tail)
    return out, h_buf


def _finalize_csr_forces(state: Any, system: Any, out: Any) -> tuple[Any, Any]:
    """Attach clump center-of-mass lever-arm torque to summed pair forces."""
    if not system.force_model.has_pair_torque:
        force = out
        torque = (
            jnp.zeros_like(state.torque)
            if state.only_spheres
            else cross(state._pos_p_rot, force)
        )
    else:
        force, torque = out
        if not state.only_spheres:
            torque = add_lever_torque(torque, state._pos_p_rot, force)
    return force, torque


def _eval_csr_width(
    state: Any,
    system: Any,
    advance_history: bool,
    quasistatic: bool,
    width: int,
    history: Any = None,
) -> tuple[Any, Any, Any]:
    """Evaluate CSR rows for a fixed degree bucket via variadic ``_vec_sum``."""
    col = system.collider
    h_cur = col.history if history is None else history
    if width == 0:
        return jnp.zeros_like(state.force), jnp.zeros_like(state.torque), h_cur
    n = state.N
    write_hist = h_cur.size > 0 and advance_history
    out, h_out = _eval_csr_chunked(
        state,
        system,
        advance_history,
        quasistatic,
        jnp.arange(n),
        col.row_offsets[:-1],
        col.row_offsets[1:],
        width,
        history=h_cur,
    )
    force, torque = _finalize_csr_forces(state, system, out)
    return force, torque, h_out if write_hist else h_cur


def _eval_csr_two_tier(
    state: Any,
    system: Any,
    advance_history: bool,
    quasistatic: bool,
    base_w: int,
    cap_tail: int,
    tail_w: int,
    history: Any = None,
) -> tuple[Any, Any, Any]:
    """Evaluate first ``base_w`` lanes for all rows, then compact overflow rows."""
    col = system.collider
    h_cur = col.history if history is None else history
    n = state.N
    starts = col.row_offsets[:-1]
    ends = col.row_offsets[1:]
    iota = jnp.arange(n)
    write_hist = h_cur.size > 0 and advance_history

    out, h_buf = _eval_csr_chunked(
        state,
        system,
        advance_history,
        quasistatic,
        iota,
        starts,
        ends,
        base_w,
        history=h_cur,
    )

    over = (ends - starts) > base_w
    ranks = jnp.cumsum(over, dtype=int) - 1
    slot = jnp.where(over, ranks, cap_tail)
    tail_i = jnp.full((cap_tail,), -1, dtype=int).at[slot].set(iota, mode="drop")
    valid_tail = tail_i >= 0
    safe_i = jnp.maximum(tail_i, 0)
    t_start = starts[safe_i] + base_w
    t_end = jnp.where(valid_tail, ends[safe_i], t_start)

    tail_out, h_buf = _eval_csr_chunked(
        state,
        system,
        advance_history,
        quasistatic,
        safe_i,
        t_start,
        t_end,
        tail_w,
        history=h_buf,
    )
    w_idx = jnp.where(valid_tail, safe_i, n)
    out = jax.tree.map(lambda a, da: a.at[w_idx].add(da, mode="drop"), out, tail_out)
    force, torque = _finalize_csr_forces(state, system, out)
    return force, torque, h_buf if write_hist else h_cur


def _csr_dispatch_index(n: int, deg: Any, max_deg: Any) -> tuple[Any, bool]:
    """Return ``(index, use_two_tier)`` selecting single- or two-tier CSR branch.

    Single-tier indices occupy ``0 .. len(_CSR_DEGREE_BUCKETS)`` (with the last
    index being the large-degree fallback). Two-tier indices follow immediately
    when ``n >= _CSR_TWO_TIER_MIN_N``.
    """
    single_idx = sum((max_deg > b).astype(int) for b in _CSR_DEGREE_BUCKETS)
    if n < _CSR_TWO_TIER_MIN_N:
        return single_idx, False
    cap_tail = max(n // 16, 64)
    n_single = len(_CSR_DEGREE_BUCKETS) + 1
    # Check two-tier specs in reverse so the narrowest valid base_w wins.
    idx = single_idx
    for k in range(len(_CSR_TWO_TIER_SPECS) - 1, -1, -1):
        base_w, tail_w = _CSR_TWO_TIER_SPECS[k]
        min_trigger = 4 if base_w == 3 else base_w
        n_over = _shared_max(jnp.sum(deg > base_w, dtype=int))
        ok = (
            (max_deg > min_trigger)
            & (max_deg <= base_w + tail_w)
            & (n_over <= cap_tail)
        )
        idx = jnp.where(ok, n_single + k, idx)
    return idx, True


def _eval_csr_large(
    state: Any,
    system: Any,
    advance_history: bool,
    quasistatic: bool,
    history: Any = None,
) -> tuple[Any, Any, Any]:
    """Fallback row-batched CSR evaluator when max degree exceeds bucket range."""
    col = system.collider
    h_cur = col.history if history is None else history
    pos = state.pos
    has_torque = system.force_model.has_pair_torque
    write_hist = h_cur.size > 0 and advance_history

    def evaluate(i: Any, neighbors: Any, slots: Any) -> Any:
        f, t, h = pair_values(
            state,
            system,
            pos,
            i,
            neighbors,
            h_cur[slots],
            advance_history=advance_history,
            quasistatic=quasistatic,
        )
        return (f if not has_torque else (f, t)), (h if write_hist else None)

    def evaluate_rows(i: Any, neighbors: Any, slots: Any) -> Any:
        ft, h = jax.vmap(evaluate)(i, neighbors, slots)
        return ft, h if write_hist else None

    initial = (
        jnp.zeros_like(state.force, shape=state.force.shape[1:])
        if not has_torque
        else (
            jnp.zeros_like(state.force, shape=state.force.shape[1:]),
            jnp.zeros_like(state.torque, shape=state.torque.shape[1:]),
        )
    )
    out, out_hist = _row_reduce(
        col,
        initial,
        evaluate_rows,
        h_cur if write_hist else None,
    )
    force, torque = _finalize_csr_forces(state, system, out)
    return force, torque, out_hist if write_hist else h_cur


_CSR_STATEFUL_BUCKETS = (0, 8, 16, 32, 64)


def _eval_csr_cpu(
    state: Any,
    system: Any,
    advance_history: bool,
    quasistatic: bool,
) -> tuple[Any, Any, Any]:
    """Evaluate CSR rows in L2/L3-friendly unrolled lane blocks on CPU."""
    col = system.collider
    n, capacity = state.N, col.neighbor_list.size
    h_cur = col.history
    if n == 0 or capacity == 0:
        return jnp.zeros_like(state.force), jnp.zeros_like(state.torque), h_cur

    pos = state.pos
    starts, ends = col.row_offsets[:-1], col.row_offsets[1:]
    iota = jax.lax.iota(dtype=int, size=n)
    has_torque = system.force_model.has_pair_torque
    has_history = h_cur.size > 0
    write_history = has_history and advance_history
    chunk_size = 16_384 if write_history else 65_536
    block_w = 4

    def eval_chunk(h_buf: Any, rows: tuple[Any, Any, Any]) -> tuple[Any, Any]:
        bi, bs, be = rows
        m = int(bi.shape[0])
        max_deg = _shared_max(jnp.max(be - bs, initial=0))
        n_iters = (max_deg + block_w - 1) // block_w
        z_f = jnp.zeros((m, state.force.shape[-1]), dtype=state.force.dtype)
        z_t = jnp.zeros((m, state.torque.shape[-1]), dtype=state.torque.dtype)
        empty_hist = system.force_model.init_history((m,), state.dim)

        def eval_one(lane: Any, h_state: Any) -> tuple[Any, Any, Any, Any]:
            slots = bs + lane
            in_row = slots < be
            safe = jnp.minimum(slots, capacity - 1)
            nbr = col.neighbor_list[safe]
            valid = in_row & (nbr >= 0)
            j = jnp.where(valid, nbr, bi)
            h_in = h_state[safe] if has_history else empty_hist
            f, t, h_new = jax.vmap(
                lambda a, b, h: system.force_model.force(
                    a, b, pos, state, system, h,
                    advance_history=advance_history, quasistatic=quasistatic,
                )
            )(bi, j, h_in)
            df = valid.astype(f.dtype)[:, None] * f
            dt = valid.astype(t.dtype)[:, None] * t if has_torque else None
            if not write_history:
                return df, dt, None, None
            h_mask = valid.reshape((m,) + (1,) * (h_new.ndim - 1))
            h_val = jnp.where(h_mask, h_new, empty_hist).astype(h_state.dtype)
            return df, dt, jnp.where(in_row, slots, capacity), h_val

        init_acc: Any = (z_f, z_t) if has_torque else z_f
        if not write_history:
            def body_stateless(it: Any, acc: Any) -> Any:
                base = it * block_w
                for lane in range(block_w):
                    df, dt, _, _ = eval_one(base + lane, h_buf)
                    acc = (acc[0] + df, acc[1] + dt) if has_torque else (acc + df)
                return acc

            return h_buf, jax.lax.fori_loop(0, n_iters, body_stateless, init_acc)

        lanes = jax.lax.iota(dtype=int, size=block_w)

        def body_stateful(it: Any, carry: Any) -> Any:
            acc, h_state = carry
            df, dt, w_all, h_all = jax.vmap(
                lambda lane: eval_one(it * block_w + lane, h_state), out_axes=1
            )(lanes)
            h_state = h_state.at[w_all].set(h_all, unique_indices=True, mode="drop")
            if has_torque:
                return (acc[0] + _vec_sum(df, 1), acc[1] + _vec_sum(dt, 1)), h_state
            return acc + _vec_sum(df, 1), h_state

        out, h_buf = jax.lax.fori_loop(0, n_iters, body_stateful, (init_acc, h_buf))
        return h_buf, out

    rows_all = (iota, starts, ends)
    if n <= chunk_size:
        h_out, out = eval_chunk(h_cur, rows_all)
    else:
        full = n // chunk_size * chunk_size
        grouped = jax.tree.map(lambda x: x[:full].reshape(-1, chunk_size), rows_all)
        if write_history:
            h_out, out = jax.lax.scan(eval_chunk, h_cur, grouped)
        else:
            h_out = h_cur
            out = jax.lax.map(lambda r: eval_chunk(h_cur, r)[1], grouped)
        out = jax.tree.map(lambda x: x.reshape((full,) + x.shape[2:]), out)
        if full < n:
            h_out, tail = eval_chunk(h_out, jax.tree.map(lambda x: x[full:], rows_all))
            out = jax.tree.map(lambda a, b: jnp.concatenate((a, b), axis=0), out, tail)

    force, torque = _finalize_csr_forces(state, system, out)
    return force, torque, h_out if write_history else h_cur


def _bucketed_csr_forces_default(
    state: Any,
    system: Any,
    quasistatic: bool,
    *,
    advance_history: bool = False,
) -> tuple[Any, Any, Any]:
    """Single-kernel degree-bucketed (or two-tier) CSR reduction."""
    col = system.collider
    n = state.N
    deg = col.row_offsets[1:] - col.row_offsets[:-1]
    max_deg = _shared_max(jnp.max(deg, initial=0))
    has_history = col.history.size > 0
    # Pass history as the explicit switch operand (not captured in `system`) so
    # XLA can alias the large history buffer in place across switch branches.
    h_op = col.history
    sys_eval = (
        replace(
            system,
            collider=replace(col, history=jnp.empty((0,), dtype=col.history.dtype)),
        )
        if has_history
        else system
    )
    buckets: tuple[int, ...]
    if has_history:
        # Stateful force laws (e.g. Cundall-Strack, combiners) have large jaxprs;
        # coarse buckets cut compile time 3x while keeping runtime throughput.
        buckets = _CSR_STATEFUL_BUCKETS
        branch_idx = sum((max_deg > b).astype(int) for b in buckets)
        use_two_tier = False
    else:
        buckets = _CSR_DEGREE_BUCKETS
        branch_idx, use_two_tier = _csr_dispatch_index(n, deg, max_deg)
    branches: tuple[Any, ...] = tuple(
        partial(
            lambda w, h: _eval_csr_width(
                state, sys_eval, advance_history, quasistatic, w, history=h
            ),
            b,
        )
        for b in buckets
    ) + (
        lambda h: _eval_csr_large(
            state, sys_eval, advance_history, quasistatic, history=h
        ),
    )
    if use_two_tier:
        cap_tail = max(n // 16, 64)
        branches = branches + tuple(
            partial(
                lambda bw, tw, h: _eval_csr_two_tier(
                    state,
                    sys_eval,
                    advance_history,
                    quasistatic,
                    bw,
                    cap_tail,
                    tw,
                    history=h,
                ),
                bw,
                tw,
            )
            for bw, tw in _CSR_TWO_TIER_SPECS
        )
    return jax.lax.switch(branch_idx, branches, h_op)


def _bucketed_csr_forces(
    state: Any,
    system: Any,
    quasistatic: bool,
    *,
    advance_history: bool = False,
) -> tuple[Any, Any, Any]:
    from ._pallas import has_manual_axes

    if has_manual_axes(state, system):
        return _bucketed_csr_forces_default(
            state, system, quasistatic, advance_history=advance_history
        )
    return jax.lax.platform_dependent(
        state,
        system,
        cpu=lambda st, sy: _eval_csr_cpu(st, sy, advance_history, quasistatic),
        default=lambda st, sy: _bucketed_csr_forces_default(
            st, sy, quasistatic, advance_history=advance_history
        ),
    )


@partial(jax.custom_jvp, nondiff_argnums=(2,))
def rebuild_and_forces(
    state: Any, system: Any, quasistatic: bool = False
) -> tuple[Any, Any, Any]:
    """Check rebuild and evaluate stateless CSR forces in a single host-synced switch.

    Eliminates the back-to-back ``cond`` + ``switch`` GPU-to-CPU sync pair on
    the common no-rebuild path (~90-99% of simulation steps). On CPU, host syncs
    are free so the zero-copy ``check_and_rebuild`` + ``_bucketed_csr_forces``
    path avoids copying ``neighbor_list`` out of ``lax.switch`` every step.
    """
    from ._pallas import can_use_pallas_csr_forces, pallas_csr_forces

    if can_use_pallas_csr_forces(
        state, system, advance_history=False, quasistatic=quasistatic
    ):
        pos = state.pos
        sys_new = check_and_rebuild(state, system, pos=pos)

        def _pure_stateless() -> tuple[Any, Any, Any]:
            return _bucketed_csr_forces(state, sys_new, quasistatic)

        force, torque, _ = pallas_csr_forces(
            state, sys_new, False, quasistatic, _pure_stateless, pos=pos
        )
        return sys_new, force, torque

    if system.collider._check_horizon < 0:
        sys_new = _flag_skin_violation(state, system, state.pos)
        force, torque, _ = _bucketed_csr_forces(state, sys_new, quasistatic)
        return sys_new, force, torque

    def _cpu_path(st: Any, sy: Any) -> tuple[Any, Any, Any]:
        sys_new = check_and_rebuild(st, sy, pos=st.pos)
        force, torque, _ = _bucketed_csr_forces(st, sys_new, quasistatic)
        return sys_new, force, torque

    return jax.lax.platform_dependent(
        state,
        system,
        cpu=_cpu_path,
        default=lambda st, sy: _rebuild_and_forces_switch(st, sy, quasistatic),
    )


def _rebuild_and_forces_switch(
    state: Any, system: Any, quasistatic: bool
) -> tuple[Any, Any, Any]:
    col, pos = system.collider, state.pos
    n = state.N
    chk = _inspect_cache(state, system, pos, horizon=col._check_horizon)
    needs_check = _shared_any(chk.rebuild | chk.geometry_changed)

    deg = col.row_offsets[1:] - col.row_offsets[:-1]
    max_deg = _shared_max(jnp.max(deg, initial=0))
    bucket_idx, use_two_tier = _csr_dispatch_index(n, deg, max_deg)
    dispatch_idx = jnp.where(needs_check, 0, bucket_idx + 1)

    rescalable = system.domain.search_geometry_scale(col.metric_snapshot) is not None

    def do_rebuild_and_eval(_: Any) -> tuple[Any, Any, Any]:
        if rescalable:
            # A changed box sends every step here, and the list usually stays
            # valid. Skipping the rebuild through a zero-iteration loop keeps
            # the cache in place instead of copying it out of a conditional.
            _, checked = jax.lax.while_loop(
                lambda carry: carry[0],
                lambda carry: (
                    jnp.asarray(False),
                    check_and_rebuild(
                        state, replace(system, collider=carry[1])
                    ).collider,
                ),
                (_shared_any(chk.needs_rebuild(system.domain, col, gated=False)), col),
            )
            sys_new = replace(system, collider=checked)
        else:
            sys_new = check_and_rebuild(state, system)
        col_new = sys_new.collider
        max_d = _shared_max(
            jnp.max(col_new.row_offsets[1:] - col_new.row_offsets[:-1], initial=0)
        )
        coarse = (0, 8, 16, 32, 64)
        idx = sum((max_d > b).astype(int) for b in coarse)
        f, t, _ = jax.lax.switch(
            idx,
            tuple(
                partial(
                    lambda w, _: _eval_csr_width(state, sys_new, False, quasistatic, w),
                    b,
                )
                for b in coarse
            )
            + (lambda _: _eval_csr_large(state, sys_new, False, quasistatic),),
            None,
        )
        return col_new, f, t

    def do_width(w: int, _: Any) -> tuple[Any, Any, Any]:
        f, t, _ = _eval_csr_width(state, system, False, quasistatic, w)
        return col, f, t

    def do_large(_: Any) -> tuple[Any, Any, Any]:
        f, t, _ = _eval_csr_large(state, system, False, quasistatic)
        return col, f, t

    branches: tuple[Any, ...] = (
        (do_rebuild_and_eval,)
        + tuple(partial(do_width, b) for b in _CSR_DEGREE_BUCKETS)
        + (do_large,)
    )
    if use_two_tier:
        cap_tail = max(n // 16, 64)

        def do_two_tier(bw: int, tw: int, _: Any) -> tuple[Any, Any, Any]:
            f, t, _ = _eval_csr_two_tier(
                state, system, False, quasistatic, bw, cap_tail, tw
            )
            return col, f, t

        branches = branches + tuple(
            partial(do_two_tier, bw, tw) for bw, tw in _CSR_TWO_TIER_SPECS
        )
    new_col, force, torque = jax.lax.switch(dispatch_idx, branches, None)
    return replace(system, collider=new_col), force, torque


@rebuild_and_forces.defjvp
def _rebuild_and_forces_jvp(quasistatic: bool, primals: Any, tangents: Any) -> Any:
    def fixed_path(state: Any, system: Any) -> tuple[Any, Any, Any]:
        rebuilt = check_and_rebuild(state, system)
        f, t, _ = _flat_forces(state, rebuilt, False, quasistatic)
        return rebuilt, f, t

    return (
        rebuild_and_forces(*primals, quasistatic),
        jax.jvp(fixed_path, primals, tangents)[1],
    )


@jax.custom_jvp
def energy(state: Any, system: Any) -> Any:
    """Sum half-weighted directed-pair energies over the cache."""
    pos = state.pos
    col = system.collider

    if (
        (col.history.size == 0 or col.neighbor_list.size > _HISTORY_PREFIX_SIZE)
        and state.N > 0
        and col.neighbor_list.size > 0
    ):
        n, capacity = state.N, col.neighbor_list.size
        starts = col.row_offsets[:-1]
        ends = col.row_offsets[1:]
        max_deg = _shared_max(jnp.max(ends - starts, initial=0))
        batch_size = _ROW_BATCH_SIZE[state.dim]
        rows_all = (jnp.arange(n), starts, ends)
        has_history = col.history.size > 0

        def eval_e_width(width: int) -> Any:
            if width == 0:
                return jnp.asarray(0.0, dtype=pos.dtype)
            lanes = jnp.arange(width)
            empty_hist = system.force_model.init_history((width,), state.dim)

            def eval_row(i: Any, start: Any, end: Any) -> Any:
                slots = start + lanes
                in_row = slots < end
                safe = jnp.minimum(slots, capacity - 1)
                nbr = col.neighbor_list[safe]
                j = jnp.maximum(nbr, 0)
                valid = in_row & (nbr >= 0)
                h_in = col.history[safe] if has_history else empty_hist
                e = jax.vmap(
                    lambda b, h: system.force_model.energy(i, b, pos, state, system, h)
                )(j, h_in)
                return jnp.sum(jnp.where(valid, e, 0.0))

            if n <= batch_size:
                row_e = jax.vmap(eval_row)(*rows_all)
            else:
                row_e = jax.lax.map(
                    lambda r: eval_row(*r), rows_all, batch_size=batch_size
                )
            return 0.5 * jnp.sum(row_e)

        def eval_e_large() -> Any:
            def evaluate(i: Any, neighbors: Any, slots: Any) -> Any:
                j, valid = _valid_pairs(neighbors)
                e = jax.vmap(
                    lambda b, h: system.force_model.energy(i, b, pos, state, system, h)
                )(j, col.history[slots])
                return jnp.where(valid, e, 0.0)

            rows, _ = _row_reduce(
                col,
                jnp.zeros_like(pos, shape=()),
                lambda i, neighbors, slots: (
                    jax.vmap(evaluate)(i, neighbors, slots),
                    None,
                ),
            )
            return 0.5 * rows.sum()

        buckets = _CSR_STATEFUL_BUCKETS if has_history else _CSR_DEGREE_BUCKETS
        branch_idx = sum((max_deg > b).astype(int) for b in buckets)
        branches = tuple(partial(lambda w, _: eval_e_width(w), b) for b in buckets) + (
            lambda _: eval_e_large(),
        )
        return jax.lax.switch(branch_idx, branches, None)

    if _uses_fixed_cache(system.collider, state.dim):
        minimum = (
            _HISTORY_PREFIX_SIZE
            if system.collider.history.size
            else _FIXED_PAIR_BATCH_SIZE
        )
        return _prefix_dispatch(_fixed_pool_energy, minimum)(state, system)

    def evaluate(i: Any, neighbors: Any, slots: Any) -> Any:
        j, valid = _valid_pairs(neighbors)
        e = jax.vmap(
            lambda b, h: system.force_model.energy(i, b, pos, state, system, h)
        )(j, system.collider.history[slots])
        return jnp.where(valid, e, 0.0)

    rows, _ = _row_reduce(
        system.collider,
        jnp.zeros_like(pos, shape=()),
        lambda i, neighbors, slots: (jax.vmap(evaluate)(i, neighbors, slots), None),
    )
    return 0.5 * rows.sum()


def _fixed_pool_energy(prefix: int, state: Any, system: Any) -> Any:
    """Evaluate one fixed prefix of the energy cache."""
    pos = state.pos

    def values(i: Any, neighbors: Any, slots: Any) -> Any:
        j, valid = _valid_pairs(neighbors)
        energies = jax.vmap(
            lambda a, b, h: system.force_model.energy(a, b, pos, state, system, h)
        )(i, j, system.collider.history[slots])
        return jnp.where(valid, energies, 0.0), None

    rows, _ = _fixed_pool_reduce(
        system.collider,
        jnp.zeros_like(pos, shape=()),
        values,
        prefix_capacity=prefix,
    )
    return 0.5 * rows.sum()


@partial(jax.custom_jvp, nondiff_argnums=(2, 3))
def forces(
    state: Any, system: Any, advance_history: bool, quasistatic: bool = False
) -> tuple[Any, ...]:
    """Accumulate cached pairs by row, preserving or advancing packed history."""
    from ._pallas import can_use_pallas_csr_forces, pallas_csr_forces

    col = system.collider
    n, capacity = state.N, col.neighbor_list.size
    if n == 0 or capacity == 0:
        return jnp.zeros_like(state.force), jnp.zeros_like(state.torque), col.history

    use_default_row_batch = _ROW_BATCH_SIZE.get(state.dim) == _DEFAULT_ROW_BATCH_SIZE

    def _pure_forces() -> tuple[Any, ...]:
        from ._pallas import has_manual_axes

        if use_default_row_batch:
            if col.history.size > 0 and capacity <= _HISTORY_PREFIX_SIZE:
                return _flat_forces(state, system, advance_history, quasistatic)
            if col.history.size == 0 or not has_manual_axes(state, system):
                return _bucketed_csr_forces(
                    state, system, quasistatic, advance_history=advance_history
                )
        pos = state.pos
        if _uses_fixed_cache(col, state.dim):
            minimum = (
                _HISTORY_PREFIX_SIZE if col.history.size else _FIXED_PAIR_BATCH_SIZE
            )
            if capacity <= minimum:
                return _flat_forces(state, system, advance_history, quasistatic)

            def evaluate_prefix(prefix: int, st: Any, sy: Any) -> Any:
                return _fixed_pool_forces(
                    st, sy, advance_history, quasistatic, prefix_capacity=prefix
                )

            return _prefix_dispatch(
                evaluate_prefix,
                minimum,
                scalar_limit=_HISTORY_PAIR_BATCH_SIZE if col.history.size else None,
            )(state, system)
        write_history = col.history.size > 0 and advance_history

        def evaluate(i: Any, neighbors: Any, slots: Any) -> Any:
            return pair_values(
                state,
                system,
                pos,
                i,
                neighbors,
                col.history[slots],
                advance_history=advance_history,
                quasistatic=quasistatic,
            )

        def evaluate_rows(i: Any, neighbors: Any, slots: Any) -> Any:
            f, t, h = jax.vmap(evaluate)(i, neighbors, slots)
            return (f, t), h if write_history else None

        (force, torque), history = _row_reduce(
            col,
            (
                jnp.zeros_like(state.force, shape=state.force.shape[1:]),
                jnp.zeros_like(state.torque, shape=state.torque.shape[1:]),
            ),
            evaluate_rows,
            (
                system.force_model.init_history((capacity,), state.dim)
                + jnp.zeros_like(col.history)
                if write_history
                else None
            ),
        )
        return (
            force,
            add_lever_torque(torque, state._pos_p_rot, force),
            history if write_history else col.history,
        )

    if use_default_row_batch and can_use_pallas_csr_forces(
        state, system, advance_history=advance_history, quasistatic=quasistatic
    ):
        return pallas_csr_forces(
            state, system, advance_history, quasistatic, _pure_forces
        )
    return _pure_forces()


def _fixed_pool_forces(
    state: Any,
    system: Any,
    advance_history: bool,
    quasistatic: bool,
    prefix_capacity: int | None = None,
) -> tuple[Any, ...]:
    """Evaluate the fixed pool with bounded force-law intermediates."""
    col = system.collider
    pos = state.pos
    write_history = col.history.size > 0 and advance_history

    def evaluate(i: Any, neighbors: Any, slots: Any) -> Any:
        f, t, h = pair_values(
            state,
            system,
            pos,
            i,
            neighbors,
            col.history[slots],
            advance_history=advance_history,
            quasistatic=quasistatic,
        )
        return (f, t), h if write_history else None

    (force, torque), history = _fixed_pool_reduce(
        col,
        (
            jnp.zeros_like(pos, shape=state.force.shape[1:], dtype=state.force.dtype),
            jnp.zeros_like(pos, shape=state.torque.shape[1:], dtype=state.torque.dtype),
        ),
        evaluate,
        (
            system.force_model.init_history(col.neighbor_list.shape, state.dim)
            + jnp.zeros_like(pos, shape=col.history.shape, dtype=col.history.dtype)
            if write_history
            else None
        ),
        prefix_capacity=prefix_capacity,
        preserve_dtype=not _uses_flat_cache(col, state.dim),
        join_forces=(
            col.history.size > 0
            and col.neighbor_list.size <= _HISTORY_PAIR_BATCH_SIZE
            and prefix_capacity in (None, col.neighbor_list.size)
        ),
    )
    return (
        force,
        add_lever_torque(torque, state._pos_p_rot, force),
        history if write_history else col.history,
    )


# The dynamic backend cannot transpose its row loops. Differentiate the same
# pair laws over fixed cache slots, which also serve small static pools.
@energy.defjvp
def _energy_jvp(primals: Any, tangents: Any) -> Any:
    def fixed_pairs(state: Any, system: Any) -> Any:
        col = system.collider
        if state.N == 0 or col.neighbor_list.size == 0:
            return jnp.asarray(0.0, dtype=state.pos.dtype)
        i = jnp.minimum(pair_sources(col), max(state.N - 1, 0))
        j, valid = _valid_pairs(col.neighbor_list)
        pos = state.pos
        values = jax.vmap(
            lambda a, b, h: system.force_model.energy(a, b, pos, state, system, h)
        )(i, j, col.history)
        return 0.5 * jnp.where(valid, values, 0.0).sum()

    return energy(*primals), jax.jvp(fixed_pairs, primals, tangents)[1]


def _flat_forces(
    state: Any, system: Any, advance_history: bool, quasistatic: bool
) -> tuple[Any, ...]:
    """Evaluate fixed pool slots for a small cache or an AD tangent."""
    col = system.collider
    if state.N == 0 or col.neighbor_list.size == 0:
        return jnp.zeros_like(state.force), jnp.zeros_like(state.torque), col.history
    src = pair_sources(col)
    f, t, history = pair_values(
        state,
        system,
        state.pos,
        jnp.minimum(src, state.N - 1),
        col.neighbor_list,
        col.history,
        advance_history=advance_history,
        quasistatic=quasistatic,
    )
    # Padding has source N. Drop it instead of adding to an extra bucket.
    if (
        col.history.size > 0
        and col.neighbor_list.size <= _HISTORY_PAIR_BATCH_SIZE
        and f.dtype == t.dtype
        and _same_manual_axes(f, t)
    ):
        force_width = f.shape[-1]
        joined = jax.ops.segment_sum(
            jnp.concatenate((f, t), axis=-1), src, num_segments=state.N
        )
        force, torque = joined[..., :force_width], joined[..., force_width:]
    else:
        force = jax.ops.segment_sum(f, src, num_segments=state.N)
        torque = jax.ops.segment_sum(t, src, num_segments=state.N)
    return force, add_lever_torque(torque, state._pos_p_rot, force), history


@forces.defjvp
def _forces_jvp(
    advance_history: bool, quasistatic: bool, primals: Any, tangents: Any
) -> Any:
    def fixed_pairs(state: Any, system: Any) -> Any:
        return _flat_forces(state, system, advance_history, quasistatic)

    return (
        forces(*primals, advance_history, quasistatic),
        jax.jvp(fixed_pairs, primals, tangents)[1],
    )


def refresh(
    state: Any, old: Any, new: Any, force_model: Any, *, reset_history: bool
) -> Any:
    same_n = old.old_pos.shape[0] == state.N
    old_size, new_size = old.neighbor_list.size, new.neighbor_list.size
    tail = old.history.shape[1:]
    has_history = tail != (0,)
    if not reset_history:
        if has_history and (not same_n or new_size < old_size):
            raise ValueError(
                "Changing particle count or shrinking history capacity requires reset_history=True"
            )
        if force_model is not None and tail != force_model.history_shape(state.dim):
            raise ValueError(
                "Changing the force-model history shape requires reset_history=True"
            )
    if reset_history or not same_n:
        if force_model is None and has_history:
            raise ValueError("force_model is required to initialize refreshed history")
        history = (
            new.history
            if force_model is None
            else force_model.init_history(new.neighbor_list.shape, state.dim)
        )
        return replace(new, history=history)
    if new_size > old_size and has_history and force_model is None:
        raise ValueError("force_model is required to initialize expanded history")
    size = min(old_size, new_size)
    history = (
        force_model.init_history(new.neighbor_list.shape, state.dim)
        if force_model is not None
        else jnp.empty((new_size,) + tail, old.history.dtype)
    )
    history = history.at[:size].set(old.history[:size])
    return replace(
        new,
        neighbor_list=new.neighbor_list.at[:size].set(old.neighbor_list[:size]),
        row_offsets=jnp.minimum(old.row_offsets, new_size),
        history=history,
        n_build_times=old.n_build_times,
        old_pos=old.old_pos,
        overflow=old.overflow,
        invalidated=jnp.asarray(True),
    )
