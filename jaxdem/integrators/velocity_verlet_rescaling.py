# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Velocity Verlet integrator with periodic velocity-rescaling thermostat."""

from __future__ import annotations

import jax
import jax.numpy as jnp

import math
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, cast

from . import LinearIntegrator, free_mask
from .velocity_verlet import VelocityVerlet
from ..utils.thermal import (
    _host_value,
    _temperature_scale,
    compute_translational_kinetic_energy_per_particle,
    compute_rotational_kinetic_energy_per_particle,
    count_dynamic_dofs,
)

if TYPE_CHECKING:  # pragma: no cover
    from ..state import State
    from ..system import System


@LinearIntegrator.register("verlet_rescaling")
@jax.tree_util.register_dataclass
@dataclass(slots=True)
class VelocityVerletRescaling(VelocityVerlet):
    r"""Velocity Verlet with periodic velocity-rescaling thermostat.

    Every ``rescale_every`` steps, the integrator uniformly rescales the
    translational (and optionally rotational) velocities so the instantaneous
    kinetic temperature matches ``temperature``. Between rescalings the
    dynamics are purely Newtonian (standard Velocity Verlet, inherited from
    :class:`VelocityVerlet <jaxdem.integrators.velocity_verlet.VelocityVerlet>`).

    The integrator applies the rescaling in ``step_after_force``, after both
    terminal kicks. System runs the rotational hook before the linear hook.
    With nonzero kinetic energy,
    terminal velocities on rescaling steps reach the target temperature.
    Multiplicative rescaling leaves a zero-kinetic-energy state at zero.

    The thermostat statistics exclude fixed particles. Center-of-mass drift
    uses each rigid body's total mass exactly once, independent of its member
    count. Rescaling never modifies prescribed velocities of fixed particles.

    Parameters
    ----------
    k_B : jax.Array
        Boltzmann constant (set to 1.0 for reduced units).
    temperature : jax.Array
        Target temperature :math:`T`.
    rescale_every : jax.Array
        Rescale velocities every this many steps (scalar integer).
    can_rotate : jax.Array
        Whether to include rotational DOF in the thermostat (0 or 1).
        When 1, the thermostat also rescales the angular velocities and
        counts rotational kinetic energy toward the temperature.
    subtract_drift : jax.Array
        Whether to remove center-of-mass drift before rescaling (0 or 1).
        When 1, the integrator subtracts the center-of-mass velocity on
        rescaling steps before it measures the temperature. Mainly relevant
        for small systems.
    """

    k_B: jax.Array
    temperature: jax.Array
    rescale_every: jax.Array
    can_rotate: jax.Array
    subtract_drift: jax.Array

    @classmethod
    def Create(
        cls,
        temperature: float | jax.Array = 1.0,
        k_B: float | jax.Array = 1.0,
        rescale_every: int | jax.Array = 1,
        can_rotate: bool = False,
        subtract_drift: bool = False,
    ) -> "VelocityVerletRescaling":
        """Create the thermostat from plain Python values.

        `temperature`, `k_B` and `rescale_every` can be traced scalars too, so
        that ``jax.vmap`` over a value builds a batch of thermostats.

        Parameters
        ----------
        temperature : float, default 1.0
            Target temperature.
        k_B : float, default 1.0
            Boltzmann constant (1.0 for reduced units).
        rescale_every : int, default 1
            Rescale velocities every this many steps.
        can_rotate : bool, default False
            Include rotational DOF in the thermostat.
        subtract_drift : bool, default False
            Remove center-of-mass drift before rescaling.

        Raises
        ------
        ValueError
            If `temperature` or `k_B` is an array with a shape, `temperature`
            is negative or not finite, `k_B` is not finite and positive, or
            `rescale_every` is not a positive Python integer. A traced value
            is not checked.
        """
        # As in Langevin.Create: a traced value has no check (its host value
        # is None), so that jax.vmap and jax.jit can build the thermostat.
        target, boltzmann = _host_value(temperature), _host_value(k_B)
        for name, number in (("temperature", target), ("k_B", boltzmann)):
            if number is not None and number.ndim != 0:
                raise ValueError(
                    f"`{name}` takes one number, got an array of shape "
                    f"{number.shape}. For a batch of thermostats use jax.vmap "
                    "over the value."
                )
        if target is not None and (not math.isfinite(target) or target < 0):
            raise ValueError("`temperature` must be finite and nonnegative.")
        if boltzmann is not None and (not math.isfinite(boltzmann) or boltzmann <= 0):
            raise ValueError("`k_B` must be finite and positive.")
        if not isinstance(rescale_every, jax.core.Tracer) and (
            isinstance(rescale_every, bool)
            or not isinstance(rescale_every, int)
            or rescale_every <= 0
        ):
            raise ValueError("`rescale_every` must be a positive integer.")
        return cls(
            k_B=jnp.asarray(k_B, dtype=float),
            temperature=jnp.asarray(temperature, dtype=float),
            rescale_every=jnp.asarray(rescale_every, dtype=int),
            can_rotate=jnp.asarray(can_rotate, dtype=int),
            subtract_drift=jnp.asarray(subtract_drift, dtype=int),
        )

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="VelocityVerletRescaling.step_after_force")
    def step_after_force(state: State, system: System) -> tuple[State, System]:
        """Complete the translational kick, then rescale terminal velocities."""
        state, system = VelocityVerlet.step_after_force(state, system)
        integrator = cast(VelocityVerletRescaling, system.linear_integrator)
        can_rot = integrator.can_rotate

        # --- Conditional velocity rescaling ---
        should_rescale = (system.step_count % integrator.rescale_every) == 0

        free = free_mask(state)  # (..., N, 1) bool
        free_f = free.astype(state.vel.dtype)
        if state.only_spheres:
            member_mass = state.mass
        else:
            member_count = jnp.bincount(state.clump_id, length=state.N)[state.clump_id]
            member_mass = state.mass / member_count
        free_mass = member_mass * free_f[..., 0]
        total_free_mass = jnp.sum(free_mass)
        total_free_mass = jnp.where(total_free_mass == 0, 1.0, total_free_mass)
        drift = jnp.sum(state.vel * free_mass[..., None], axis=-2, keepdims=True)
        drift = drift / total_free_mass
        drift = drift * (should_rescale * integrator.subtract_drift)
        state.vel = jnp.where(free, state.vel - drift, state.vel)

        ke_total = jnp.sum(
            (
                compute_translational_kinetic_energy_per_particle(state)
                + compute_rotational_kinetic_energy_per_particle(state) * can_rot
            )
            * free_f[..., 0],
            axis=-1,
        )

        _, n_dof_v, n_dof_w = count_dynamic_dofs(
            state, can_rotate=True, subtract_drift=False
        )
        dim = state.vel.shape[-1]
        n_dof = (
            jnp.maximum(n_dof_v - dim * integrator.subtract_drift, 0)
            + n_dof_w * can_rot
        )

        T_current = 2.0 * ke_total / (integrator.k_B * jnp.maximum(n_dof, 1.0))
        scale = _temperature_scale(T_current, integrator.temperature)
        scale = jnp.where(should_rescale, scale, 1.0)[..., None, None]

        state.vel = jnp.where(free, state.vel * scale, state.vel)
        state.ang_vel = jnp.where(
            free & (can_rot != 0), state.ang_vel * scale, state.ang_vel
        )

        return state, system


__all__ = ["VelocityVerletRescaling"]
