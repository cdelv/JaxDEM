# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Contact forces, stress, coordination, friction, and rattler analysis.

Diagnostics use the configured collider and evaluate the force law without
advancing contact history. :func:`get_contacts` collects the sphere contacts
once; counts, grouped contacts, friction, and rattlers are host-side functions
of that list. Only the stress has a compiled reduction that needs no list.

Network functions take ``level``, which selects the nodes of the network:

``"sphere"``
    Every sphere is a node.
``"clump"``
    Every rigid body is a node. A free sphere is its own clump.
``"body"``
    Every set of spheres joined by bonds or by clump membership is a node,
    such as a deformable particle. Without bonds this is the clump level.

Node IDs are sphere indices at the sphere level and clump IDs at the clump
level. A body's ID is the smallest clump ID among its members, so the levels
coincide whenever a state has no clumps or no bonds.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

import dataclasses
import math
import warnings
from dataclasses import replace
from functools import cache, partial
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np

from ..colliders import valid_interaction_mask
from ._pair_candidates import (
    _check_search,
    _collect_pair_candidates,
    _prepare_system,
    _record_overflow,
    _validate_state,
)
from .linalg import cross, dot, norm

if TYPE_CHECKING:
    from ..state import State
    from ..system import System

Level = Literal["sphere", "clump", "body"]


class ContactData(NamedTuple):
    """Directed active contacts for one configuration, without padding.

    Attributes
    ----------
    pair_ids : jax.Array
        Sphere indices ``(i, j)``, shape ``(M, 2)``. Each entry describes
        the force and torque on ``i`` from ``j``. Reciprocal interactions
        have entries in both directions.
    forces : jax.Array
        Pair forces, shape ``(M, dim)``.
    torques : jax.Array
        Pair torques about the clump COM of ``i``, shape ``(M, 1 | 3)``.
        Includes the force law's intrinsic torque and the member offset moment.
    displacements : jax.Array
        Domain-aware displacement from sphere ``j`` to sphere ``i``,
        shape ``(M, dim)``.

    Notes
    -----
    An entry is active when its force or torque is nonzero. Skin-only
    candidates and excluded interactions are absent. This is a snapshot;
    reuse it only with the configuration from which it was collected.
    """

    pair_ids: jax.Array
    forces: jax.Array
    torques: jax.Array
    displacements: jax.Array


class GroupContactData(NamedTuple):
    """Sparse directed contacts between nodes, one row per contacting pair.

    Attributes
    ----------
    group_ids : jax.Array
        Sorted node IDs at the requested level, including nodes with no
        contacts.
    pair_ids : jax.Array
        Node IDs ``(I, J)``, shape ``(K, 2)``.
    forces : jax.Array
        Total force on node ``I`` from node ``J``, shape ``(K, dim)``.
    torques : jax.Array
        Total moment about the reference point of ``I``, shape ``(K, 1 | 3)``.
        Includes intrinsic torques and force lever arms.
    displacements : jax.Array
        Domain-aware displacement from the reference point of ``J`` to that
        of ``I``, shape ``(K, dim)``. The reference point is the sphere
        center, the clump COM, or the mean ``pos_c`` of a body's members.
    friction : jax.Array
        Magnitude ratio ``|F_t| / |F_n|`` relative to the axis joining the
        reference points, shape ``(K,)``. A purely tangential nonzero force
        has ratio infinity. Zero net force has ratio zero. Coincident
        reference points with nonzero net force have ratio NaN because the
        axis is undefined.
    sphere_counts : jax.Array
        Number of distinct participating spheres on each side, shape ``(K, 2)``.
    contact_counts : jax.Array
        Number of directed sphere contacts contributing to each row.
    """

    group_ids: jax.Array
    pair_ids: jax.Array
    forces: jax.Array
    torques: jax.Array
    displacements: jax.Array
    friction: jax.Array
    sphere_counts: jax.Array
    contact_counts: jax.Array


def _pair_values(
    state: State,
    system: System,
    i: jax.Array,
    j: jax.Array,
    history: jax.Array,
    valid: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Evaluate one pair block with moments about the source clump COM."""
    pos = state.pos
    i = jnp.broadcast_to(i, j.shape)
    safe_i = jnp.clip(i, 0, state.N - 1)
    safe_j = jnp.clip(j, 0, state.N - 1)
    force, torque, _ = jax.vmap(
        lambda a, b, h: system.force_model.force(
            a, b, pos, state, system, h, advance_history=False
        )
    )(safe_i, safe_j, history)
    force = jnp.where(valid[:, None], force, 0.0)
    torque = jnp.where(valid[:, None], torque, 0.0)
    torque = torque + cross(state._pos_p_rot[safe_i], force)
    displacement = system.domain.displacement(pos[safe_i], pos[safe_j], system)
    return force, torque, jnp.where(valid[:, None], displacement, 0.0)


def _body_labels(clump_id: object, bond_id: object) -> np.ndarray:
    """Dense body label of every sphere, ``int32`` of shape ``(N,)``.

    Bodies are the connected components of the bond graph together with clump
    membership. Leading batch dimensions are dropped because the topology is
    shared across a batch.
    """
    import scipy.sparse as sp  # type: ignore[import-untyped]

    clump = np.asarray(clump_id)
    bonds = np.asarray(bond_id)
    n = clump.shape[-1]
    if not n:
        return np.zeros(0, dtype=np.int32)
    clump = clump.reshape(-1, n)[0]
    bonds = bonds.reshape(-1, n, bonds.shape[-1])[0]
    _, first, member = np.unique(clump, return_index=True, return_inverse=True)
    sources = np.repeat(np.arange(n), bonds.shape[-1])
    targets = bonds.reshape(-1)
    bonded = (targets >= 0) & (targets < n)
    rows = np.concatenate((np.arange(n), sources[bonded]))
    cols = np.concatenate((first[member.reshape(-1)], targets[bonded]))
    graph = sp.coo_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n))
    labels = sp.csgraph.connected_components(graph, directed=False)[1]
    return np.asarray(labels, dtype=np.int32)


def _body_offsets(
    state: State, system: System, group_id: jax.Array | None
) -> jax.Array:
    """Offset of every sphere from the reference point of its body.

    A free sphere is its own body. A rigid clump is referenced by its COM.
    Spheres joined by bonds form one body referenced by the mean ``pos_c`` of
    its members, the point that a box rescaling translates. ``group_id``
    supplies the body labels; without it they are derived from the bond graph
    by a host callback, which is skipped when the state has no bond slots.
    """
    if group_id is None:
        if not state.N or state.bond_id.shape[-1] == 0:
            return state._pos_p_rot
        group_id = jax.pure_callback(
            _body_labels,
            jax.ShapeDtypeStruct((state.N,), jnp.int32),  # type: ignore[no-untyped-call]
            state.clump_id,
            state.bond_id,
            vmap_method="sequential",
        )
    first = jax.ops.segment_min(jnp.arange(state.N), group_id, num_segments=state.N)
    from_anchor = system.domain.displacement(
        state.pos_c, state.pos_c[first[group_id]], system
    )
    count = jnp.bincount(group_id, length=state.N)
    mean = (
        jax.ops.segment_sum(from_anchor, group_id, num_segments=state.N)
        / (jnp.maximum(count, 1)[:, None])
    )
    return state._pos_p_rot + from_anchor - mean[group_id]


def _body_displacements(
    offsets: jax.Array, i: jax.Array, j: jax.Array, displacement: jax.Array
) -> jax.Array:
    """Convert sphere displacements to displacements between body references."""
    n = offsets.shape[0]
    i = jnp.clip(jnp.broadcast_to(i, j.shape), 0, n - 1)
    j = jnp.clip(j, 0, n - 1)
    return displacement - (offsets[i] - offsets[j])


def _virial_values(
    state: State,
    system: System,
    i: jax.Array,
    j: jax.Array,
    history: jax.Array,
    valid: jax.Array,
    offsets: jax.Array,
) -> jax.Array:
    force, _, displacement = _pair_values(state, system, i, j, history, valid)
    displacement = _body_displacements(offsets, i, j, displacement)
    virial = displacement[:, :, None] * force[:, None, :]
    return jnp.where((valid & (i < j))[:, None, None], virial, 0.0)


def _cell_virial(
    acc: jax.Array,
    i: jax.Array,
    j: jax.Array,
    pos: jax.Array,
    state: State,
    valid: jax.Array,
    *,
    system: System,
    offsets: jax.Array,
) -> jax.Array:
    history = system.force_model.init_history(j.shape, state.dim)
    return acc + _virial_values(state, system, i, j, history, valid > 0, offsets)


@jax.jit
def _reduce_virial(
    state: State, system: System, group_id: jax.Array | None = None
) -> tuple[System, jax.Array]:
    """Sum the contact virial over the collider's native pair traversal.

    No pair array is collected. Returns one partial virial per sphere, shape
    ``(N, dim, dim)``, or NaN when the search overflowed.
    """
    from ..colliders import (
        Collider,
        DynamicCellList,
        DynamicMultiCellList,
        NaiveSimulator,
        NeighborList,
    )
    from ..colliders._neighbor_cache import _valid_pairs, pair_sources
    from ..colliders.cell_list import _traverse_pairs as cell_traverse
    from ..colliders.multi_cell_list import _traverse_pairs as multi_traverse

    system = _prepare_system(state, system)
    collider = system.collider
    offsets = _body_offsets(state, system, group_id)
    initial = jnp.zeros((state.dim, state.dim), dtype=state.pos_c.dtype)
    if not state.N or type(collider) is Collider:
        rows = jnp.zeros((state.N, *initial.shape), dtype=initial.dtype)
        overflow = jnp.asarray(False)
    elif isinstance(collider, NeighborList):
        sources = pair_sources(collider)
        i = jnp.minimum(sources, state.N - 1)
        j, valid = _valid_pairs(collider.neighbor_list)
        values = _virial_values(state, system, i, j, collider.history, valid, offsets)
        rows = jax.ops.segment_sum(values, sources, num_segments=state.N + 1)[: state.N]
        overflow = collider.overflow
    elif isinstance(collider, (DynamicCellList, DynamicMultiCellList)):
        reach = jnp.max(system.force_model.search_radii(state, system), initial=0.0)
        search_range = jnp.maximum(jnp.max(jnp.abs(collider.neighbor_mask)), 1)
        cell_size = jnp.maximum(collider.cell_size, 2 * reach / search_range)
        traverse = (
            multi_traverse
            if isinstance(collider, DynamicMultiCellList)
            else cell_traverse
        )
        rows, overflow = traverse(
            state,
            system,
            cell_size,
            collider.neighbor_mask,
            partial(_cell_virial, system=system, offsets=offsets),
            initial,
        )
    elif isinstance(collider, NaiveSimulator):
        from ..colliders.naive import _dense_history

        neighbors = jnp.arange(state.N)
        history = _dense_history(state, system, collider.history)

        def row(args: tuple[jax.Array, jax.Array]) -> jax.Array:
            i, row_history = args
            valid = valid_interaction_mask(
                state.clump_id[i],
                state.clump_id,
                state.bond_id[i],
                neighbors,
                system.interact_same_bond_id,
            ).astype(bool)
            return _virial_values(
                state, system, i, neighbors, row_history, valid, offsets
            ).sum(axis=0)

        rows = jax.lax.map(row, (neighbors, history), batch_size=min(state.N, 32))
        overflow = jnp.asarray(False)
    else:
        raise NotImplementedError(
            f"Pair traversal is unavailable for {type(collider).__name__}."
        )
    rows = jnp.where(overflow, jnp.nan, rows)
    return _record_overflow(system, overflow), rows


@cache
def _stress_force_type(model_type: type, trace_only: bool) -> type:
    """Force law that also reports each pair's virial after its torque.

    The pair virial ``Rij outer Fij / 2`` is appended to the torque as
    ``dim**2`` extra channels, or its trace ``Rij . Fij / 2`` as one channel
    with ``trace_only``. Colliders sum those channels per sphere in the same
    loop as the forces, so the contact stress costs no second traversal.
    """

    @jax.tree_util.register_dataclass
    @dataclasses.dataclass(slots=True)
    class StressForce(model_type):  # type: ignore[misc, valid-type]
        @property
        def has_pair_torque(self) -> bool:
            return True

        @staticmethod
        def force(
            i: jax.Array,
            j: jax.Array,
            pos: jax.Array,
            state: State,
            system: System,
            history: jax.Array,
            *,
            advance_history: bool = True,
            quasistatic: bool = False,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            force, torque, history = model_type.force(  # type: ignore[attr-defined]
                i,
                j,
                pos,
                state,
                system,
                history,
                advance_history=advance_history,
                quasistatic=quasistatic,
            )
            dim = force.shape[-1]
            # The caller stores each sphere's body offset in the velocity field.
            lever = system.domain.displacement(pos[i], pos[j], system) - (
                state.vel[i] - state.vel[j]
            )
            if trace_only:
                virial = 0.5 * jnp.sum(lever * force, axis=-1, keepdims=True)
            else:
                lever = jnp.broadcast_to(lever, force.shape)
                virial = 0.5 * (lever[..., :, None] * force[..., None, :])
                virial = virial.reshape(force.shape[:-1] + (dim * dim,))
            angular = 1 if dim == 2 else 3
            return (
                force,
                jnp.concatenate((torque[..., :angular], virial), axis=-1),
                history,
            )

    return StressForce


def _forces_and_virial(
    state: State, system: System, offsets: jax.Array, *, trace_only: bool = False
) -> tuple[State, System, jax.Array]:
    """Pair forces, torques, and the contact virial tensor in one collider pass.

    Forces are rate-independent and history is not advanced, as in a
    quasistatic evaluation. The virial is ``sum(i < j, Rij outer Fij)`` with
    ``Rij`` between body reference points; ``offsets`` are the body offsets of
    :func:`_body_offsets`. Returns the state with pair forces and torques, the
    system with any refreshed collider cache, and the virial of shape
    ``(dim, dim)``. ``trace_only`` accumulates and returns only its scalar
    trace, which is all a pressure needs and is cheaper.
    """
    model = system.force_model
    dim, angular = state.dim, state.torque.shape[-1]
    substitute = _stress_force_type(type(model), trace_only)(
        **{f.name: getattr(model, f.name) for f in dataclasses.fields(model)}
    )
    channels = 1 if trace_only else dim * dim
    wide = jnp.zeros(
        state.torque.shape[:-1] + (angular + channels,), dtype=state.torque.dtype
    )
    probe, evaluated = system.collider.compute_force(
        replace(state, vel=offsets, torque=wide),
        replace(system, force_model=substitute),
        advance_history=False,
        quasistatic=True,
    )
    virial = jnp.sum(probe.torque[..., angular:], axis=-2)
    virial = virial[..., 0] if trace_only else virial.reshape(dim, dim)
    evaluated_state = replace(
        state, force=probe.force, torque=probe.torque[..., :angular]
    )
    return evaluated_state, replace(evaluated, force_model=model), virial


@jax.jit
def _evaluate_contacts(
    state: State,
    system: System,
    pairs: jax.Array,
    history: jax.Array,
    valid: jax.Array,
) -> ContactData:
    if not pairs.shape[0]:
        return _empty_contacts(state)

    def evaluate(args: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, ...]:
        pair, pair_history, pair_valid = args
        f, t, dr = _pair_values(
            state, system, pair[:1], pair[1:], pair_history[None], pair_valid[None]
        )
        return f[0], t[0], dr[0]

    force, torque, displacement = jax.lax.map(
        evaluate, (pairs, history, valid), batch_size=min(pairs.shape[0], 4096)
    )
    return ContactData(pairs, force, torque, displacement)


def _empty_contacts(state: State) -> ContactData:
    return ContactData(
        jnp.empty((0, 2), dtype=int),
        jnp.empty((0, state.dim), dtype=state.pos_c.dtype),
        jnp.empty((0, state.ang_vel.shape[-1]), dtype=state.pos_c.dtype),
        jnp.empty((0, state.dim), dtype=state.pos_c.dtype),
    )


def get_contacts(state: State, system: System) -> tuple[State, System, ContactData]:
    """Collect active directed contacts from the configured collider.

    NeighborList uses its current cache, rebuilding when invalid. Cell and
    naive colliders use an automatically sized packed output buffer. No dense
    per-particle neighbor array is constructed and no query capacity is needed.
    The input state and contact history are not advanced. Use the returned
    system to retain any refreshed cache.

    This host-side operation returns variable-length arrays. Reuse the returned
    ContactData through the ``contacts`` keyword of other diagnostics while
    the configuration is unchanged. The stress and pressure can instead
    traverse directly without collecting contacts.

    Raises
    ------
    ValueError
        Search results are incomplete or pair forces/torques are nonfinite.
    """
    system, pairs, valid, history = _collect_pair_candidates(state, system)
    data = _evaluate_contacts(state, system, pairs, history, valid)
    active = valid & (
        jnp.any(data.forces != 0, axis=1) | jnp.any(data.torques != 0, axis=1)
    )
    data = jax.tree.map(lambda x: x[active], data)
    if not bool(
        jnp.all(jnp.isfinite(data.forces)) & jnp.all(jnp.isfinite(data.torques))
    ):
        raise ValueError("Contact forces and torques must be finite.")
    order = jnp.lexsort((data.pair_ids[:, 1], data.pair_ids[:, 0]))
    return state, system, jax.tree.map(lambda x: x[order], data)


def _contacts_or_collect(
    state: State, system: System, contacts: ContactData | None
) -> tuple[State, System, ContactData]:
    _validate_state(state)
    return (
        get_contacts(state, system) if contacts is None else (state, system, contacts)
    )


def compute_contact_stress_tensor(
    state: State,
    system: System,
    *,
    volume: float | jax.Array | None = None,
    contacts: ContactData | None = None,
    group_id: jax.Array | None = None,
) -> tuple[State, System, jax.Array]:
    r"""Return the contact virial stress ``sum(i < j, Rij outer Fij) / V``.

    ``Fij`` is the contact force on sphere ``i`` from sphere ``j`` and ``Rij``
    points from the body holding ``j`` to the body holding ``i`` using the
    domain's image rule. A body is a free sphere, a rigid clump referenced by
    its COM, or a set of bonded spheres referenced by the mean ``pos_c`` of its
    members. Bodies keep their shape when the box is rescaled, so the pressure
    equals ``-dU/dV`` for that rescaling, and contacts inside one body do not
    contribute. For bonded bodies in force balance this is the total stress,
    bonded forces included. Compression has positive diagonal stress. Volume
    defaults to the product of the current domain's box lengths.

    ``group_id`` optionally supplies integer body labels of shape ``(N,)`` in
    ``[0, N)``, as for :func:`scale_to_packing_fraction <jaxdem.utils.packing_utils.scale_to_packing_fraction>`. Without it, states with
    bonds derive the labels from the bond graph through a host callback.

    This reduction is JIT-compatible and does not collect a contact list.
    An optional ContactData snapshot avoids reevaluating the force law.
    History and particle dynamics are unchanged. An incomplete search raises
    on the host; compiled calls return NaN and set the returned system's
    search-overflow flag.
    """
    _validate_state(state)
    if contacts is None:
        system, rows = _reduce_virial(state, system, group_id)
        _check_search(system)
        virial = rows.sum(axis=0)
    else:
        i, j = contacts.pair_ids.T
        offsets = _body_offsets(state, system, group_id)
        displacements = _body_displacements(offsets, i, j, contacts.displacements)
        virial = jnp.einsum("ni,nj->nij", displacements, contacts.forces)
        virial = jnp.where((i < j)[:, None, None], virial, 0.0).sum(axis=0)
    if volume is None:
        volume = jnp.prod(system.domain.box_size)
    return state, system, virial / volume


def compute_contact_pressure(
    state: State,
    system: System,
    *,
    volume: float | jax.Array | None = None,
    contacts: ContactData | None = None,
    group_id: jax.Array | None = None,
) -> tuple[State, System, jax.Array]:
    """Return contact pressure, ``trace(stress) / dim``, positive in compression.

    Search settings and history come from the system. See
    :func:`compute_contact_stress_tensor <jaxdem.utils.contacts.compute_contact_stress_tensor>` for normalization and overflow rules.
    """
    state, system, stress = compute_contact_stress_tensor(
        state, system, volume=volume, contacts=contacts, group_id=group_id
    )
    return state, system, jnp.trace(stress) / state.dim


def _level_labels(state: State, level: str) -> np.ndarray:
    """Node ID of every sphere at ``level``, shape ``(N,)``."""
    if level not in ("sphere", "clump", "body"):
        raise ValueError("level must be 'sphere', 'clump', or 'body'.")
    if level == "sphere":
        return np.arange(state.N)
    clump = np.asarray(state.clump_id)
    if level == "clump" or not state.N or state.bond_id.shape[-1] == 0:
        return clump
    body = _body_labels(clump, state.bond_id)
    lowest = np.full(int(body.max()) + 1, np.iinfo(clump.dtype).max, clump.dtype)
    np.minimum.at(lowest, body, clump)
    return np.asarray(lowest[body])


def _node_slots(state: State, level: str) -> int:
    """Length of an array indexed by node ID at ``level``."""
    if level == "sphere":
        return state.N
    return int(jnp.max(state.clump_id, initial=-1)) + 1


def _node_offsets(
    state: State, system: System, labels: np.ndarray, level: str
) -> jax.Array:
    """Offset of every sphere from its node's reference point."""
    if level == "sphere":
        return jnp.zeros_like(state._pos_p_rot)
    if level == "clump":
        return state._pos_p_rot
    dense = np.unique(labels, return_inverse=True)[1].reshape(-1)
    return _body_offsets(state, system, jnp.asarray(dense))


def _node_pairs(state: State, data: ContactData, level: str) -> np.ndarray:
    """Node IDs of the force-bearing sphere contacts between different nodes."""
    labels = _level_labels(state, level)
    pairs = np.asarray(data.pair_ids)
    force_bearing = np.any(np.asarray(data.forces) != 0, axis=1)
    nodes = labels[pairs[force_bearing]].reshape(-1, 2)
    return np.asarray(nodes[nodes[:, 0] != nodes[:, 1]])


def count_sphere_contacts(
    state: State,
    system: System,
    *,
    level: Level = "sphere",
    contacts: ContactData | None = None,
) -> tuple[State, System, jax.Array]:
    """Count the force-bearing sphere contacts of every node at ``level``.

    Several sphere contacts between the same two nodes count separately, and
    contacts inside one node are not counted. The result is indexed by node
    ID: shape ``(N,)`` at the sphere level and ``(max(clump_id) + 1,)``
    otherwise.
    """
    state, system, data = _contacts_or_collect(state, system, contacts)
    nodes = _node_pairs(state, data, level)
    counts = np.bincount(nodes[:, 0], minlength=_node_slots(state, level))
    return state, system, jnp.asarray(counts)


def count_contacts(
    state: State,
    system: System,
    *,
    level: Level = "sphere",
    contacts: ContactData | None = None,
) -> tuple[State, System, jax.Array]:
    """Count the distinct contacting neighbors of every node at ``level``.

    A neighbor counts once however many sphere contacts join the two nodes,
    even when their forces cancel. At the sphere level this equals
    :func:`count_sphere_contacts`. The result is indexed by node ID.
    """
    state, system, data = _contacts_or_collect(state, system, contacts)
    nodes = np.unique(_node_pairs(state, data, level), axis=0)
    counts = np.bincount(nodes[:, 0], minlength=_node_slots(state, level))
    return state, system, jnp.asarray(counts)


@jax.jit
def _pair_friction(forces: jax.Array, displacements: jax.Array) -> jax.Array:
    """Return ``|r cross F| / |r dot F|`` without normalizing the pair axis."""
    normal = jnp.abs(dot(forces, displacements))
    tangent = norm(cross(displacements, forces))
    ratio = jnp.where(normal > 0, tangent / jnp.where(normal > 0, normal, 1), jnp.inf)
    ratio = jnp.where(jnp.any(displacements != 0, axis=-1), ratio, jnp.nan)
    return jnp.where(jnp.any(forces != 0, axis=-1), ratio, 0.0)


def get_group_contacts(
    state: State,
    system: System,
    *,
    level: Level = "sphere",
    contacts: ContactData | None = None,
) -> tuple[State, System, GroupContactData]:
    """Return the contact network between the nodes at ``level``.

    Sphere contacts between the same two nodes are summed into one row holding
    the net force, the moment about the node's reference point, the
    displacement between reference points, and the resulting friction ratio.
    Contacts inside one node are left out.

    A row exists when at least one of its sphere contacts has a nonzero force
    or torque. Net-force cancellation does not erase the interaction or its
    sphere participation counts. Output storage scales with the nodes and
    contacting pairs.
    """
    state, system, data = _contacts_or_collect(state, system, contacts)
    labels = _level_labels(state, level)
    group_ids, members = np.unique(labels, return_inverse=True)
    members = members.reshape(-1)
    pairs = np.asarray(data.pair_ids)
    active = np.any(np.asarray(data.forces) != 0, axis=1) | np.any(
        np.asarray(data.torques) != 0, axis=1
    )
    gi, gj = members[pairs[:, 0]], members[pairs[:, 1]]
    slots = np.flatnonzero(active & (gi != gj))
    i, j = pairs[slots, 0], pairs[slots, 1]
    group_pairs, first, inverse, counts = np.unique(
        np.column_stack((gi[slots], gj[slots])),
        axis=0,
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )
    inverse = inverse.reshape(-1)
    k = group_pairs.shape[0]
    sphere_counts = np.zeros((k, 2), dtype=int)
    for side, spheres in enumerate((i, j)):
        participation = np.unique(np.column_stack((inverse, spheres)), axis=0)
        sphere_counts[:, side] = np.bincount(participation[:, 0], minlength=k)

    offsets = _node_offsets(state, system, labels, level)
    forces = data.forces[slots]
    # Contact torques are about the clump COM; move them to the node reference.
    moments = data.torques[slots] + cross(offsets[i] - state._pos_p_rot[i], forces)
    segments = jnp.asarray(inverse)
    force = jax.ops.segment_sum(forces, segments, num_segments=k)
    torque = jax.ops.segment_sum(moments, segments, num_segments=k)
    displacement = (data.displacements[slots] - (offsets[i] - offsets[j]))[first]
    result = GroupContactData(
        jnp.asarray(group_ids),
        jnp.asarray(group_ids[group_pairs]),
        force,
        torque,
        displacement,
        _pair_friction(force, displacement),
        jnp.asarray(sphere_counts),
        jnp.asarray(counts),
    )
    return state, system, result


def _prune_rattlers(
    group_i: np.ndarray,
    group_j: np.ndarray,
    group_ids: np.ndarray,
    rows: np.ndarray,
    zc: int,
    dof: int,
    check_rank: bool,
    rank_tol: float | None,
) -> tuple[jax.Array, jax.Array]:
    if isinstance(zc, bool) or not isinstance(zc, (int, np.integer)) or zc < 0:
        raise ValueError("zc must be a nonnegative integer.")
    if rank_tol is not None and (not math.isfinite(rank_tol) or rank_tol < 0):
        raise ValueError("contact_rank_tol must be finite and nonnegative.")
    active = np.ones(len(group_ids), dtype=bool)
    order = np.argsort(group_i, kind="stable")
    counts = np.bincount(group_i, minlength=len(group_ids))
    starts = np.concatenate(([0], np.cumsum(counts)))
    while np.any(active):
        keep = active[group_i] & active[group_j]
        counts = np.bincount(group_i[keep], minlength=len(group_ids))
        remove = active & (counts < max(zc, 1))
        if check_rank:
            for group in np.flatnonzero(active & ~remove):
                indices = order[starts[group] : starts[group + 1]]
                block = rows[indices[keep[indices]]]
                if np.linalg.matrix_rank(block, tol=rank_tol) < dof:
                    remove[group] = True
        if not np.any(remove):
            break
        active[remove] = False
    if group_ids.size and not np.any(active):
        warnings.warn("No valid particles remain after rattler pruning.", stacklevel=3)
    return jnp.asarray(group_ids[~active]), jnp.asarray(group_ids[active])


def get_rattler_ids(
    state: State,
    system: System,
    *,
    level: Level = "sphere",
    zc: int | None = None,
    check_contact_rank: bool = False,
    contact_rank_tol: float | None = None,
    contacts: ContactData | None = None,
) -> tuple[State, System, jax.Array, jax.Array]:
    """Return rattler and non-rattler node IDs at ``level`` by iterative pruning.

    Nodes with fewer than ``zc`` sphere contacts to other surviving nodes are
    removed, followed by the nodes left under-coordinated by those removals.

    At the sphere level a node has ``dim`` translational degrees of freedom
    and only force-bearing contacts count. At the clump and body levels a node
    moves as a rigid object with ``dim + angular_dof`` degrees of freedom, and
    contacts carrying only a torque count too. ``zc`` defaults to one more
    than the degrees of freedom.

    ``check_contact_rank`` additionally requires that a node's normalized
    contact rows span all of its degrees of freedom: forces at the sphere
    level, forces and moments about the node's reference point otherwise.
    ``contact_rank_tol`` is the absolute singular-value threshold. The test is
    local, treating each node's neighbors as fixed, and assumes force balance.

    This host-side analysis does not remove particles or alter contact history.
    Use :func:`remove_rattlers <jaxdem.utils.contacts.remove_rattlers>` to construct a reduced state afterward.
    """
    state, system, data = _contacts_or_collect(state, system, contacts)
    labels = _level_labels(state, level)
    group_ids, members = np.unique(labels, return_inverse=True)
    members = members.reshape(-1)
    pairs = np.asarray(data.pair_ids)
    force = np.asarray(data.forces)
    scale = np.linalg.norm(force, axis=1)
    if level == "sphere":
        dof = state.dim
        rows = force
        active = scale > 0
    else:
        dof = state.dim + state.ang_vel.shape[-1]
        offsets = _node_offsets(state, system, labels, level)
        i = pairs[:, 0]
        torque = np.asarray(
            data.torques + cross(offsets[i] - state._pos_p_rot[i], data.forces)
        )
        scale = np.where(scale > 0, scale, np.linalg.norm(torque, axis=1))
        rows = np.concatenate((force, torque), axis=1)
        active = members[pairs[:, 0]] != members[pairs[:, 1]]
    rows = rows / np.where(scale > 0, scale, 1)[:, None]
    pairs, rows = pairs[active], rows[active]
    rattlers, non_rattlers = _prune_rattlers(
        members[pairs[:, 0]],
        members[pairs[:, 1]],
        group_ids,
        rows,
        dof + 1 if zc is None else zc,
        dof,
        check_contact_rank,
        contact_rank_tol,
    )
    return state, system, rattlers, non_rattlers


def remove_rattlers(
    state: State,
    system: System,
    rattler_ids: jax.Array,
    *,
    level: Level = "sphere",
) -> tuple[State, System]:
    """Remove the rattler nodes at ``level`` and rebuild a matching system.

    ``rattler_ids`` are node IDs as returned by :func:`get_rattler_ids` for
    the same ``level``. Rigid bodies are never split: at the sphere level the
    whole clump holding a listed sphere is removed.

    The function drops the rattler spheres from the state and re-indexes
    its ``clump_id``, ``bond_id``, and contact facet connectivity arrays.
    Contact faces touching a removed node are dropped; surviving shared
    incidences are preserved. The returned system is a
    :func:`dataclasses.replace` copy of the input, so it preserves every
    field (``domain``, ``mat_table``, integrators, user hooks, ``dt``,
    ``time``, and any future additions to :class:`System <jaxdem.system.System>`) by default.
    Only the state-size-dependent fields change:

    * The function rebuilds ``collider`` via its ``Create`` method for
      stateful colliders (``NeighborList``, cell lists) and passes it
      through unchanged for stateless ones (``naive``). It recovers
      Create's config kwargs from the current collider via introspection
      (see :func:`jaxdem.colliders.refresh_collider`).
      ``NeighborList`` transfers the complete history of each surviving
      directed pair through the particle index mapping, including tangential
      displacement and previous contact normals. New pairs use the force
      law's history initializer. Force evaluation does not advance history.
    * The function rebuilds ``force_manager`` so that its per-particle
      buffers (``external_force``, ``external_force_com``,
      ``external_torque``) are sized for the reduced state. ``gravity``,
      ``force_functions``, ``energy_functions``, and ``is_com_force``
      stay unchanged.

    Parameters
    ----------
    state : State
        Current simulation state.
    system : System
        Current system. The rebuilt system carries over all fields except
        the state-size-dependent ones listed above.
    rattler_ids : jax.Array
        1-D array of node IDs to remove.
    level : {"sphere", "clump", "body"}
        Level of ``rattler_ids``.

    Returns
    -------
    state : State
        New state with rattler spheres removed and IDs re-indexed.
    system : System
        New system with matching state shape.

    Notes
    -----
    **DP / bonded force models.** When ``system.bonded_force_model`` is a
    :class:`DeformableParticleModel <jaxdem.bonded_forces.deformable_particle.DeformableParticleModel>`, its topology arrays (``elements``,
    ``edges``, ``element_adjacency``, …) reference nodes by
    particle array. :func:`remove_rattlers <jaxdem.utils.contacts.remove_rattlers>` re-indexes ``bond_id`` in
    the state but does **not** remap the bonded-model topology, because
    the correct behavior is ambiguous (an element that partially
    straddles removed nodes could be dropped, re-triangulated, or
    flagged). The function emits a warning when a bonded model is
    present. Users with DP systems should handle the topology remap
    manually.

    **Custom collider settings.** Any collider Create-kwarg whose name
    is not a field on the current collider (e.g. ``number_density`` and
    ``safety_factor`` on :class:`NeighborList <jaxdem.colliders.neighbor_list.NeighborList>`) gets Create's default
    value. Preserving those settings requires explicitly supplying them
    when reconstructing the collider.
    """
    from ..colliders import refresh_collider
    from ..forces.force_manager import ForceManager

    # 1. State update.
    ids = np.asarray(rattler_ids).reshape(-1).astype(int)
    labels = _level_labels(state, "clump" if level == "sphere" else level)
    if level == "sphere":
        ids = labels[ids]
    keep = jnp.asarray(~np.isin(labels, ids))
    idx = jnp.where(keep)[0]
    new_state = jax.tree.map(lambda x: x[idx], state)
    N_new = idx.shape[0]
    _, new_clump_id = jnp.unique(new_state.clump_id, return_inverse=True, size=N_new)
    new_state.clump_id = new_clump_id

    # ``bond_id`` is an adjacency list of neighbor *indices* padded with
    # -1, not dense labels, so it must be remapped through an old-idx ->
    # new-idx table (padding and removed neighbors stay -1).
    new_idx = jnp.arange(N_new, dtype=int)
    idx_remap = jnp.full((state.N,), -1, dtype=int)
    idx_remap = idx_remap.at[idx].set(new_idx)
    old_bond_id = new_state.bond_id
    keep_bond = old_bond_id >= 0
    new_state.bond_id = jnp.where(
        keep_bond, idx_remap[jnp.where(keep_bond, old_bond_id, 0)], -1
    )

    # Facet connectivity also stores array indices. Drop faces touching a
    # removed node and promote a surviving shared incidence into the first
    # slot when its previous first face was removed.
    facet_ids = jnp.concatenate(
        (new_state.facet_id[:, None], new_state.facet_ids_extra), axis=-1
    )
    facet_vertices = jnp.concatenate(
        (new_state.facet_vertices[:, None, :], new_state.facet_vertices_extra),
        axis=-2,
    )
    mapped_vertices = jnp.where(
        facet_vertices >= 0, idx_remap[jnp.maximum(facet_vertices, 0)], -1
    )
    valid_facet = (facet_ids >= 0) & jnp.all(mapped_vertices >= 0, axis=-1)
    facet_ids = jnp.where(valid_facet, facet_ids, -1)
    mapped_vertices = jnp.where(valid_facet[..., None], mapped_vertices, -1)
    order = jnp.argsort(~valid_facet, axis=-1, stable=True)
    facet_ids = jnp.take_along_axis(facet_ids, order, axis=-1)
    mapped_vertices = jnp.take_along_axis(mapped_vertices, order[..., None], axis=-2)
    new_state.facet_id = facet_ids[:, 0]
    new_state.facet_vertices = mapped_vertices[:, 0, :]
    new_state.facet_ids_extra = facet_ids[:, 1:]
    new_state.facet_vertices_extra = mapped_vertices[:, 1:, :]

    # 2. Rebuild the collider (if stateful).
    new_collider = refresh_collider(
        new_state, system.collider, system.force_model, reset_history=True
    )

    # 3. Rebuild the force manager. Its force_functions / energy_functions /
    # is_com_force static tuples — including any bonded-model
    # force_and_energy_fns appended by the original System.create — are
    # preserved, while the per-particle external_force / external_torque
    # buffers are resized to the new state.
    fm = system.force_manager
    fm_entries = list(
        zip(fm.force_functions, fm.energy_functions, fm.is_com_force, strict=True)
    )
    new_force_manager = ForceManager.create(
        state_shape=new_state.shape,
        gravity=fm.gravity,
        force_functions=fm_entries,
    )

    # 4. Warn about DP/bonded-model topology going stale.
    if system.bonded_force_model is not None:
        warnings.warn(
            "remove_rattlers does not remap bonded_force_model topology. "
            "If removed nodes are referenced by the bonded model's "
            "elements / edges / adjacencies, the returned system will be "
            "inconsistent; remap the topology manually.",
            stacklevel=2,
        )

    # 5. Use dataclasses.replace so every other System field (including
    # any added later) is preserved automatically.
    new_system = replace(
        system,
        collider=new_collider,
        force_manager=new_force_manager,
    )

    # Transfer surviving pair history, then refresh forces without advancing
    # history or repeating integrator setup.
    new_system = system.collider.reindex_history(new_state, new_system, idx)
    new_state, new_system = new_system.collider.compute_force(
        new_state, new_system, advance_history=False
    )
    new_state, new_system = new_system.force_manager.apply(new_state, new_system)
    new_system = replace(
        new_system,
        search_overflow=new_system.search_overflow | new_system.collider.overflow,
    )

    return new_state, new_system


__all__ = [
    "ContactData",
    "GroupContactData",
    "compute_contact_pressure",
    "compute_contact_stress_tensor",
    "count_contacts",
    "count_sphere_contacts",
    "get_contacts",
    "get_group_contacts",
    "get_rattler_ids",
    "remove_rattlers",
]
