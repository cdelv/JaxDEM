# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Force model router selecting laws based on species pairs."""

from __future__ import annotations

import jax
import jax.numpy as jnp

import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, cast

from . import ForceModel, _union_search_aabbs
from .law_combiner import LawCombiner

if TYPE_CHECKING:  # pragma: no cover
    from ..state import State
    from ..system import System


@ForceModel.register("forcerouter")
@jax.tree_util.register_dataclass
@dataclass(slots=True)
class ForceRouter(ForceModel):
    r"""A `ForceModel` that selects the force law from the species of the interacting particles.

    The router holds a symmetric :math:`S \times S` lookup table of force laws,
    where :math:`S` is the number of species. For a particle pair
    :math:`(i, j)`, the router evaluates the law at
    ``table[species_id[i]][species_id[j]]``.

    Notes
    -----
    - Use :meth:`from_dict <jaxdem.forces.router.ForceRouter.from_dict>` to build the table from a mapping of species pairs.
      Pairs not present in the mapping default to an empty :class:`LawCombiner <jaxdem.forces.law_combiner.LawCombiner>`,
      which produces zero force, torque, and energy.
    - Dispatch evaluates each upper-triangle entry and selects the result with
      :func:`jax.lax.select_n`. The cost grows quadratically with the number
      of species, for scalar and batched calls alike.
    - :attr:`required_material_properties <jaxdem.forces.router.ForceRouter.required_material_properties>` is the union of the requirements of
      all laws in the table.
    """

    # Keep the table as pytree data so configurable law arrays participate in
    # transformations just like laws held by LawCombiner.
    table: tuple[tuple[ForceModel, ...], ...] = field(default=())
    """A symmetric :math:`S \\times S` table where entry ``table[a][b]`` is the :class:`ForceModel <jaxdem.forces.ForceModel>` that governs interactions between species ``a`` and ``b``.
    The router reads the entries with ``a <= b`` only, and the constructor does not check the table: :meth:`from_dict <jaxdem.forces.router.ForceRouter.from_dict>` does."""

    @property
    def supports_analytical_energy_gradient(self) -> bool:
        """Whether every law reachable through the table supports minimization."""
        return all(
            law.supports_analytical_energy_gradient
            for a, row in enumerate(self.table)
            for law in row[a:]
        )

    @property
    def has_pair_torque(self) -> bool:
        return any(
            law.has_pair_torque for a, row in enumerate(self.table) for law in row[a:]
        )

    @property
    def supports_sorted_order(self) -> bool:
        return all(
            law.supports_sorted_order
            for a, row in enumerate(self.table)
            for law in row[a:]
        )

    @property
    def species_capacity(self) -> int | None:
        """Smallest capacity imposed by this table or a nested router."""
        capacities = [len(self.table)]
        capacities.extend(
            capacity
            for a, row in enumerate(self.table)
            for law in row[a:]
            if (capacity := law.species_capacity) is not None
        )
        return min(capacities)

    def history_shape(self, dim: int) -> tuple[int, ...]:
        return (
            sum(
                math.prod(self.table[a][b].history_shape(dim))
                for a in range(len(self.table))
                for b in range(a, len(self.table))
            ),
        )

    def init_history(self, pair_shape: tuple[int, ...], dim: int) -> jax.Array:
        histories = [
            self.table[a][b]
            .init_history(pair_shape, dim)
            .reshape((*pair_shape, math.prod(self.table[a][b].history_shape(dim))))
            for a in range(len(self.table))
            for b in range(a, len(self.table))
        ]
        if not histories:
            return ForceModel.init_history(self, pair_shape, dim)
        return jnp.concatenate(histories, axis=-1)

    def search_radii(self, state: State, system: System) -> jax.Array:
        """Conservative per-primitive reach across every routable law."""
        radii = jnp.zeros_like(state.rad)
        for a, row in enumerate(self.table):
            for law in row[a:]:
                sub_system = dataclasses.replace(system, force_model=law)
                radii = jnp.maximum(radii, law.search_radii(state, sub_system))
        return radii

    def search_aabbs(
        self, state: State, system: System
    ) -> tuple[jax.Array, jax.Array] | None:
        """Species-aware union of per-primitive AABBs when any routable law supplies them."""
        S = len(self.table)
        sp = state.species_id
        entries: list[tuple[ForceModel, jax.Array | None]] = []
        for a in range(S):
            for b in range(a, S):
                law = self.table[a][b]
                if isinstance(law, LawCombiner) and len(law.laws) == 0:
                    continue
                sp_mask = (sp == a) if a == b else ((sp == a) | (sp == b))
                entries.append((law, sp_mask))
        return _union_search_aabbs(state, system, entries)

    @staticmethod
    @jax.jit(static_argnames=("advance_history", "quasistatic"), inline=True)
    @partial(jax.named_call, name="ForceRouter.force")
    def force(
        i: int,
        j: int,
        pos: jax.Array,
        state: State,
        system: System,
        history: jax.Array,
        *,
        advance_history: bool = True,
        quasistatic: bool = False,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        router = cast(ForceRouter, system.force_model)
        S = len(router.table)

        si = state.species_id[i]
        sj = state.species_id[j]
        lo, hi = jnp.minimum(si, sj), jnp.maximum(si, sj)
        idx = lo * (2 * S - 1 - lo) // 2 + hi

        entries: list[tuple[ForceModel, tuple[int, ...], int, int]] = []
        offset = 0
        for a in range(S):
            for b in range(a, S):
                law = router.table[a][b]
                child_shape = law.history_shape(pos.shape[-1])
                width = math.prod(child_shape)
                entries.append((law, child_shape, offset, width))
                offset += width
        has_history = history.shape[-1] > 0
        # A law without torque sizes its zero torque from ``state.torque``,
        # which holds extra channels in a virial pass. A law with torque
        # returns the angular width. Keep that width for every law.
        angular = 1 if pos.shape[-1] == 2 else 3

        if jnp.ndim(idx) == 0 and len(entries) > 1:

            def _make_branch(
                law: ForceModel,
                child_shape: tuple[int, ...],
                off: int,
                width: int,
            ) -> Callable[[None], tuple[jax.Array, jax.Array, jax.Array]]:
                def _branch(_: None) -> tuple[jax.Array, jax.Array, jax.Array]:
                    h_ab = history[..., off : off + width].reshape(
                        (*history.shape[:-1], *child_shape)
                    )
                    sys_law = dataclasses.replace(system, force_model=law)
                    f, t, nh = law.force(
                        i,
                        j,
                        pos,
                        state,
                        sys_law,
                        h_ab,
                        advance_history=advance_history,
                        quasistatic=quasistatic,
                    )
                    f_out = jnp.asarray(f, dtype=float)
                    t_out = jnp.asarray(t, dtype=float)[..., :angular]
                    if not has_history or width == 0:
                        return f_out, t_out, history
                    nh_flat = nh.reshape((*history.shape[:-1], width)).astype(
                        history.dtype
                    )
                    parts: list[jax.Array] = []
                    if off > 0:
                        parts.append(history[..., :off])
                    parts.append(nh_flat)
                    if off + width < history.shape[-1]:
                        parts.append(history[..., off + width :])
                    new_h = (
                        parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=-1)
                    )
                    return f_out, t_out, new_h

                return _branch

            branches = tuple(
                _make_branch(law, cshape, off, width)
                for law, cshape, off, width in entries
            )
            return jax.lax.switch(idx, branches, None)

        f_results: list[jax.Array] = []
        t_results: list[jax.Array] = []
        history_parts: list[jax.Array] = []

        for (law, child_shape, off, width), (a, b) in zip(
            entries,
            ((a, b) for a in range(S) for b in range(a, S)),
            strict=True,
        ):
            h_flat = history[..., off : off + width]
            h_ab = h_flat.reshape((*history.shape[:-1], *child_shape))
            sys_law = dataclasses.replace(system, force_model=law)
            f, t, nh = law.force(
                i,
                j,
                pos,
                state,
                sys_law,
                h_ab,
                advance_history=advance_history,
                quasistatic=quasistatic,
            )

            f_results.append(jnp.asarray(f, dtype=float))
            t_results.append(jnp.asarray(t, dtype=float)[..., :angular])

            if has_history and width > 0:
                mask = (lo == a) & (hi == b)
                nh_flat = nh.reshape((*history.shape[:-1], width))
                history_parts.append(jnp.where(mask[..., None], nh_flat, h_flat))

        idx_f = idx
        if jnp.ndim(idx) > 0:
            while idx_f.ndim < f_results[0].ndim:
                idx_f = idx_f[..., None]
            idx_f = jnp.broadcast_to(idx_f, f_results[0].shape)

        idx_t = idx
        if jnp.ndim(idx) > 0:
            while idx_t.ndim < t_results[0].ndim:
                idx_t = idx_t[..., None]
            idx_t = jnp.broadcast_to(idx_t, t_results[0].shape)

        f_final = jax.lax.select_n(idx_f, *f_results)
        t_final = jax.lax.select_n(idx_t, *t_results)

        if not has_history:
            new_history = history
        elif len(history_parts) == 1:
            new_history = history_parts[0]
        else:
            new_history = jnp.concatenate(history_parts, axis=-1)
        return f_final, t_final, new_history

    @property
    def required_material_properties(self) -> tuple[str, ...]:
        """Names of the material properties this force model needs.

        The sorted union of the material properties required by all laws in
        the table. Each name must be present in :attr:`System.mat_table <jaxdem.system.System.mat_table>`.
        Used for validation.
        """
        return tuple(
            sorted(
                {
                    p
                    for a, row in enumerate(self.table)
                    for law in row[a:]
                    for p in law.required_material_properties
                }
            )
        )

    @staticmethod
    @partial(jax.named_call, name="ForceRouter.from_dict")
    def from_dict(S: int, mapping: dict[tuple[int, int], ForceModel]) -> ForceRouter:
        """Build a :class:`ForceRouter <jaxdem.forces.router.ForceRouter>` from a mapping of species pairs to force laws.

        The router symmetrizes the mapping: entry ``(a, b)`` also fills
        ``(b, a)``. Pairs not present in the mapping default to an empty
        :class:`LawCombiner <jaxdem.forces.law_combiner.LawCombiner>` (zero force, torque, and energy).

        Parameters
        ----------
        S : int
            Number of species. The resulting table has shape ``S x S``.
        mapping : dict[tuple[int, int], ForceModel]
            Mapping from species-index pairs to the force law that governs
            interactions between those species.

        Returns
        -------
        ForceRouter
            A router with the fully populated, symmetric lookup table.

        Raises
        ------
        ValueError
            If ``S`` is less than 1, or if a key names a species outside
            ``[0, S)``.

        """
        if S < 1:
            raise ValueError(f"S must be 1 or more, got {S}.")
        empty = LawCombiner()  # zero-force default
        m: list[list[ForceModel]] = [[empty for _ in range(S)] for _ in range(S)]
        for (a, b), law in mapping.items():
            if not (0 <= a < S and 0 <= b < S):
                raise ValueError(
                    f"The key ({a}, {b}) names a species outside [0, {S}), "
                    f"with S={S}."
                )
            m[a][b] = m[b][a] = law
        return ForceRouter(table=tuple(tuple(r) for r in m))

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="ForceRouter.energy")
    def energy(
        i: int,
        j: int,
        pos: jax.Array,
        state: State,
        system: System,
        history: jax.Array,
    ) -> jax.Array:
        """Compute the pair energy with the law the species select.

        Every law in the table is evaluated on its own slice of the
        concatenated history and the result is selected by species pair.

        Parameters
        ----------
        i : int
            Index of the first particle.
        j : int
            Index of the second particle.
        pos : jax.Array
            Particle positions used to evaluate the interaction.
        state : State
            Current state of the simulation.
        system : System
            Simulation system configuration.
        history : jax.Array
            Concatenated pair history of the table's laws.

        Returns
        -------
        jax.Array
            Scalar potential energy computed by the law at
            ``table[species_id[i]][species_id[j]]``.

        """
        router = cast(ForceRouter, system.force_model)
        S = len(router.table)
        si = state.species_id[i]
        sj = state.species_id[j]
        idx = si * S + sj

        e_map = {}
        offset = 0
        for a in range(S):
            for b in range(a, S):
                law = router.table[a][b]
                child_shape = law.history_shape(pos.shape[-1])
                width = math.prod(child_shape)
                child_history = history[..., offset : offset + width].reshape(
                    (*history.shape[:-1], *child_shape)
                )
                sub_system = dataclasses.replace(system, force_model=law)
                e = law.energy(i, j, pos, state, sub_system, child_history)
                e_map[(a, b)] = jnp.asarray(e, dtype=float)
                if a != b:
                    e_map[(b, a)] = e_map[(a, b)]
                offset += width

        e_results = [e_map[(a, b)] for a in range(S) for b in range(S)]
        idx_e = idx
        if jnp.ndim(idx) > 0:
            while idx_e.ndim < e_results[0].ndim:
                idx_e = idx_e[..., None]
            idx_e = jnp.broadcast_to(idx_e, e_results[0].shape)
        return jax.lax.select_n(idx_e, *e_results)


__all__ = ["ForceRouter"]
