# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Periodic boundary-condition domain."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Self, cast

from . import Domain, SearchGeometry

if TYPE_CHECKING:  # pragma: no cover
    from ..state import State
    from ..system import System


def _image_span(
    previous_box: jax.Array, box: jax.Array, old_pos: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Bound pair image counts by the coordinate span at the last cache build."""
    lengths = jnp.minimum(box, jnp.where(previous_box > 0, previous_box, box))
    if old_pos.shape[0] == 0:
        return jnp.ones_like(box), lengths
    span = jnp.max(old_pos, axis=0) - jnp.min(old_pos, axis=0)
    return jnp.maximum(jnp.ceil(span / lengths), 1.0), lengths


@Domain.register("periodic")
@jax.tree_util.register_dataclass
@dataclass(slots=True)
class PeriodicDomain(Domain):
    """A `Domain` implementation that enforces periodic boundary conditions.

    Particles that move out of one side of the simulation box re-enter from the
    opposite side. The domain computes the displacement vector between
    particles with the minimum image convention.

    The nearest image is the only one that interacts. Each box side must
    therefore be longer than twice the largest contact distance, which is the
    sum of two radii for the contact laws. The domain does not check this: in
    a shorter box a pair that touches two copies of its partner counts one.

    ``box_rate`` is the time derivative of ``box_size``. Periodic images of a
    particle move at ``image * box_rate``, which :meth:`relative_velocity <jaxdem.domains.periodic.PeriodicDomain.relative_velocity>`
    subtracts. Time stepping does not advance ``box_size``; set ``box_rate``
    when a protocol changes the box continuously, and leave it zero otherwise.
    Discrete rescaling goes through :meth:`Domain.resize <jaxdem.domains.Domain.resize>`.
    """

    search_geometry = SearchGeometry.ORTHOGONAL

    box_rate: jax.Array = field(
        default_factory=lambda: jnp.zeros((0,), dtype=float), kw_only=True
    )
    """Time derivative of ``box_size``, shape ``(dim,)``.

    A periodic image of particle ``j`` sits at ``pos_j + image * box_size``
    and moves at ``image * box_rate`` when the box changes. Contact laws read
    the relative velocity through :meth:`relative_velocity <jaxdem.domains.periodic.PeriodicDomain.relative_velocity>`, which subtracts
    that image velocity; without it a pair interacting across a boundary
    would see the change of its image offset as sliding and wind up its
    tangential spring. :meth:`Domain.resize <jaxdem.domains.Domain.resize>` sets this rate for the duration
    of its history update and zero means a fixed box.
    """

    @classmethod
    def Create(
        cls,
        dim: int,
        box_size: jax.Array | None = None,
        anchor: jax.Array | None = None,
        *,
        box_rate: jax.Array | None = None,
        **kw: Any,
    ) -> Self:
        """Construct a periodic box; ``box_rate`` defaults to zero."""
        rate = (
            jnp.zeros(dim, dtype=float)
            if box_rate is None
            else jnp.asarray(box_rate, dtype=float)
        )
        if rate.shape != (dim,):
            raise ValueError(
                f"box_rate must have shape ({dim},), got shape {rate.shape}."
            )
        # Two-arg super: dataclass(slots=True) recreates the class.
        return super(PeriodicDomain, cls).Create(
            dim, box_size=box_size, anchor=anchor, box_rate=rate, **kw
        )

    def rates_between(self, old: Domain, dt: jax.Array) -> Domain:
        """Set ``box_rate`` from the box change since ``old``."""
        return replace(self, box_rate=(self.box_size - old.box_size) / dt)

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="PeriodicDomain.relative_velocity")
    def relative_velocity(
        ri: jax.Array,
        rj: jax.Array,
        vi: jax.Array,
        vj: jax.Array,
        system: System,
    ) -> jax.Array:
        """Subtract the moving-image velocity from the contact relative velocity.

        Particle centers select the image, even when velocities include rotation.
        """
        domain = cast("PeriodicDomain", system.domain)
        inv_box = 1.0 / domain.box_size
        return vi - vj - jnp.round((ri - rj) * inv_box) * domain.box_rate

    def search_geometry_snapshot(self) -> jax.Array:
        """Return periodic box geometry used by search caches."""
        return jnp.concatenate(
            (self.box_size, jnp.zeros((3,), dtype=self.box_size.dtype))
        )

    def search_geometry_scale(self, previous: jax.Array) -> jax.Array:
        """Return the per-axis box scale; periodic images move exactly with it.

        With ``x = anchor + scale * (x0 - anchor) + u`` for each particle, the
        separation of a pair through any fixed image is ``scale * r0 + u_i -
        u_j``, because the image offsets ``n * L`` scale with the box. A box
        change therefore adds no image motion beyond the scale itself.
        """
        old_box = previous[: self.box_size.size]
        known = old_box > 0
        return jnp.where(known, self.box_size / jnp.where(known, old_box, 1.0), 1.0)

    @staticmethod
    @jax.jit(inline=True)
    def _shift(pos: jax.Array, system: System) -> jax.Array:
        domain = system.domain
        return domain.anchor + jnp.mod(pos - domain.anchor, domain.box_size)

    @property
    def periodic(self) -> bool:
        """Whether the domain enforces periodic boundary conditions."""
        return True

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="PeriodicDomain.displacement")
    def displacement(ri: jax.Array, rj: jax.Array, system: System) -> jax.Array:
        r"""Compute the minimum image displacement vector between two particles :math:`r_i` and :math:`r_j`.

        For periodic boundary conditions, the displacement is the
        shortest vector that connects :math:`r_j` to :math:`r_i`, possibly by
        crossing periodic boundaries.

        Parameters
        ----------
        ri : jax.Array
            Position vector of the first particle :math:`r_i`.
        rj : jax.Array
            Position vector of the second particle :math:`r_j`.
        system : System
            The configuration of the simulation, containing the `domain` instance
            with `anchor` and `box_size` for periodicity.

        Returns
        -------
        jax.Array
            The minimum image displacement vector:

            .. math::
                & r_{ij} = (r_i - a) - (r_j - a) \\
                & r_{ij} = r_{ij} - B \cdot \text{round}(r_{ij}/B)

            where:
                - :math:`a` is the domain anchor (:attr:`Domain.anchor <jaxdem.domains.Domain.anchor>`)
                - :math:`B` is the domain box size (:attr:`Domain.box_size <jaxdem.domains.Domain.box_size>`)

        """
        rij = ri - rj
        inv_box = 1.0 / system.domain.box_size
        return rij - system.domain.box_size * jnp.round(rij * inv_box)

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="PeriodicDomain.shift")
    def shift(state: State, system: System) -> tuple[State, System]:
        r"""Wrap particles back into the primary simulation box.

        .. math::
            r = r - B \cdot \text{floor}((r - a)/B)

        where:
            - :math:`a` is the domain anchor (:attr:`Domain.anchor <jaxdem.domains.Domain.anchor>`)
            - :math:`B` is the domain box size (:attr:`Domain.box_size <jaxdem.domains.Domain.box_size>`)

        Parameters
        ----------
        state : State
            The current state of the simulation.
        system : System
            The configuration of the simulation.

        Returns
        -------
        Tuple[State, System]
            The updated `State` object with wrapped particle positions, and the
            `System` object.

        Notes
        -----
        A clump is wrapped as one body. The vertices of a deformable particle
        are wrapped one at a time, and the bonded forces use plain differences
        of positions. Do not wrap a state that holds deformable particles: one
        that the wrap cuts at a boundary gets a wrong energy and wrong forces.
        A run needs no wrap, the forces use the nearest image.

        When the images move (a ``box_rate``, or the shear rate of a
        Lees-Edwards box), the copy of a body in the primary box has another
        velocity than the body. The wrap gives each body the velocity of its
        copy, so the wrapped state is the same physical state: each pair keeps
        its relative velocity.

        """
        # Wrap by the clump representative (the body center `pos_c`, shared by all
        # members of a clump) rather than per-sphere positions: per-sphere wrapping
        # would give clump members straddling a boundary different shifts and tear
        # the clump apart.
        pos_c = system.domain._shift(state.pos_c, system)
        # The old and the new place are one image vector apart. The image rule
        # of the domain gives the velocity of that image. It is zero when the
        # images are at rest, and the velocity then stays bit for bit.
        state.vel = system.domain.relative_velocity(
            state.pos_c, pos_c, state.vel, 0.0, system
        )
        state.pos_c = pos_c
        return state, system


__all__ = ["PeriodicDomain"]
