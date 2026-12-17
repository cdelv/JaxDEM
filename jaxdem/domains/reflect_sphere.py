# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Reflective boundary-condition domain."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Self, cast

from . import Domain, SearchGeometry
from ._toc import end_velocity, verlet_collision

if TYPE_CHECKING:  # pragma: no cover
    from ..state import State
    from ..system import System


@Domain.register("reflectsphere")
@jax.tree_util.register_dataclass
@dataclass(slots=True)
class ReflectSphereDomain(Domain):
    """A `Domain` implementation that enforces reflective boundary conditions only for spheres.
    This dedicated version exists for performance.

    When a particle moves beyond the defined `box_size`, the domain reflects
    its position back into the box. It also reverses the velocity component
    normal to the boundary, scaled by `restitution_coefficient`.

    Notes
    -----
    - The reflection occurs at the boundaries defined by `anchor` and `anchor + box_size`.
    - With ``restitution_coefficient = 1`` (the default) a bounce keeps the
      energy of a body that moves freely or under a constant force such as
      gravity. A contact force that acts on the body while it bounces adds
      energy, of the order of ``(omega * dt)**2`` of the energy of the bounce
      for a contact of angular frequency ``omega``. A dense packing that presses
      on the walls then heats up. For such a system use a restitution below 1,
      or a smaller time step.

    """

    search_geometry = SearchGeometry.ORTHOGONAL

    restitution_coefficient: jax.Array

    @classmethod
    def Create(
        cls,
        dim: int,
        box_size: jax.Array | None = None,
        anchor: jax.Array | None = None,
        restitution_coefficient: float | jax.Array = 1.0,
        **kw: Any,
    ) -> Self:
        """Default factory method for the ReflectSphereDomain class.

        Parameters
        ----------
        dim : int
            The dimensionality of the domain (e.g., 2, 3).
        box_size : jax.Array, optional
            The size of the domain along each dimension. If not provided,
            defaults to an array of ones with shape `(dim,)`.
        anchor : jax.Array, optional
            The anchor (origin) of the domain. If not provided,
            defaults to an array of zeros with shape `(dim,)`.
        restitution_coefficient : float or jax.Array
            Restitution coefficient between 0 and 1 to modulate energy conservation with wall.

        Returns
        -------
        ReflectSphereDomain
            A new instance with the specified or default configuration.

        Raises
        ------
        ValueError
            If `box_size` or `anchor` have the wrong shape, or if
            `restitution_coefficient` is not one number or is outside
            `(0, 1]`. A traced `restitution_coefficient` is not checked.

        """
        # A traced value has no check, so that jax.vmap and jax.jit can build
        # a batch of domains. The check reads a NumPy value: inside jax.jit a
        # comparison of a concrete JAX array is traced too.
        if not isinstance(restitution_coefficient, jax.core.Tracer):
            host = np.asarray(restitution_coefficient)
            if host.size != 1:
                raise ValueError(
                    "restitution_coefficient takes one number, got an array of "
                    f"shape {host.shape}. For a batch of domains use jax.vmap "
                    "over the value."
                )
            if not (0.0 < host <= 1.0):
                raise ValueError(
                    "restitution_coefficient must be in (0, 1], got "
                    f"{restitution_coefficient}."
                )
        # Explicit two-arg super: dataclass(slots=True) recreates the class, so
        # zero-arg super()'s __class__ cell points at the discarded original
        # and raises TypeError on Python < 3.14.
        return super(ReflectSphereDomain, cls).Create(
            dim,
            box_size=box_size,
            anchor=anchor,
            restitution_coefficient=jnp.asarray(restitution_coefficient, dtype=float),
            **kw,
        )

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="ReflectSphereDomain.apply")
    def apply(state: State, system: System) -> tuple[State, System]:
        r"""Apply reflective boundary conditions to particles.

        The method checks particles against the domain boundaries.
        When a particle moves beyond a boundary, the method reflects its
        position back into the box. It also reverses the velocity component
        normal to that boundary, scaled by the restitution coefficient :math:`e`.

        For each coordinate, the sphere center is bounded by
        :math:`l=a+R` and :math:`u=a+B-R`, where :math:`a` is the anchor,
        :math:`B` the box size, and :math:`R` the sphere radius. The shared
        Verlet collision solver computes the collision fraction
        :math:`\alpha\in[0,1]` from the endpoint position, velocity, and
        acceleration :math:`a_{acc}`. The Euler integrator stores the velocity
        of the middle of a step, so for that integrator :math:`v` is the stored
        velocity plus half a step of acceleration. For a crossed wall with
        closing velocity:

        .. math::
            v_{col} &= v + (\alpha-1)\Delta t\,a_{acc} \\
            \Delta v &= -(1+e)v_{col} \\
            v' &= v + \Delta v \\
            r' &= r + \Delta v(1-\alpha)\Delta t

        Fixed particles and coordinates without a closing wall receive no
        impulse. Geometric position mirroring is the constant-speed elastic
        special case of this remaining-time correction. The restitution
        coefficient is :math:`e`.

        With :math:`e<1`, a steady force such as gravity can press a free
        sphere on the wall again in the same step, after its bounce. One bounce
        for each step cannot hold that sphere: it would sink through the wall
        by :math:`g\,\Delta t^2 (1-e) / (2(1+e))` each step. The method stops
        such a sphere at the wall: :math:`r' \leftarrow \min(\max(r', l), u)`,
        and the velocity toward the wall becomes zero. With :math:`e=1` there
        is no rest, and the bounce is the only wall action.

        Parameters
        ----------
        state : State
            The current state of the simulation.
        system : System
            The configuration of the simulation.

        Returns
        -------
        Tuple[State, System]
            The updated `State` object with reflected positions and velocities,
            and the `System` object.

        Note
        -----
        - Only works for states with *ONLY* spheres.

        """
        domain = cast(ReflectSphereDomain, system.domain)
        e = domain.restitution_coefficient
        pos = state.pos_c

        rad = state.rad[:, None]
        lo = system.domain.anchor + rad
        hi = system.domain.anchor + system.domain.box_size - rad

        over_lo = jnp.maximum(0.0, lo - pos)
        over_hi = jnp.maximum(0.0, pos - hi)

        inv_mass = 1.0 / state.mass
        acc = state.force * inv_mass[:, None]

        wall_sign = (over_lo > 0).astype(float) - (over_hi > 0).astype(float)
        delta = over_lo + over_hi

        vel_end = end_velocity(state.vel, acc, system)
        alpha, closing_mask = verlet_collision(
            vel_end, acc, delta, wall_sign, system.dt
        )
        alpha = jnp.where(wall_sign != 0.0, alpha, 1.0)

        dt_remaining = (1.0 - alpha) * system.dt
        v_col = vel_end - dt_remaining * acc

        dv = -(1.0 + e) * v_col * closing_mask
        dv_flat = jnp.where(state.fixed[:, None], 0.0, dv)

        vel = state.vel + dv_flat
        pos_c = state.pos_c + dv_flat * dt_remaining
        # Rest. With e < 1 a steady force can press a sphere on the wall again
        # in the same step, after its bounce. That second meeting has no bounce:
        # the sphere stops at the wall. Without this it sinks through the wall,
        # a little each step.
        again = (
            (e < 1.0)
            & closing_mask
            & ~state.fixed[:, None]
            & ((pos_c < lo) | (pos_c > hi))
        )
        state.vel = jnp.where(again & (vel * wall_sign < 0.0), 0.0, vel)
        state.pos_c = jnp.where(again, jnp.clip(pos_c, lo, hi), pos_c)
        return state, system


__all__ = ["ReflectSphereDomain"]
