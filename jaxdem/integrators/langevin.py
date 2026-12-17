# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Langevin Integrator"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, cast

from . import LinearIntegrator, free_mask

if TYPE_CHECKING:  # pragma: no cover
    from ..state import State
    from ..system import System


@LinearIntegrator.register("langevin")
@jax.tree_util.register_dataclass
@dataclass(slots=True)
class Langevin(LinearIntegrator):
    r"""Langevin thermostat integrator for the translational degrees of freedom.

    Integrate the underdamped Langevin equation

    .. math::
        m\,\dot{\vec{v}} = \vec{F} - m \gamma \vec{v} + \sqrt{2 m \gamma k_B T}\, \vec{\eta}(t)

    The scheme is the BAOAB splitting (Leimkuhler & Matthews): half kick (B),
    half drift (A), exact Ornstein-Uhlenbeck update of the velocity (O), half
    drift (A), and a final half kick (B) after the force evaluation. The O-step
    samples the friction and Gaussian noise exactly. This drives the system
    toward the canonical distribution at temperature :math:`T`.

    Fixed particles keep their prescribed velocities and are not thermostatted.

    Parameters
    ----------
    gamma : jax.Array
        Friction (collision) coefficient :math:`\gamma` with units of inverse
        time. It controls how strongly the thermostat damps and rethermalizes
        the velocities.
    k_B : jax.Array
        Boltzmann constant (set to 1.0 for reduced units).
    temperature : jax.Array
        Target temperature :math:`T` of the thermostat.

    """

    gamma: jax.Array
    k_B: jax.Array
    temperature: jax.Array

    @classmethod
    def Create(cls, *, gamma: float, k_B: float, temperature: float) -> Langevin:
        """Create the integrator from plain Python values.

        The three values become floating point arrays, as the other numeric
        leaves of a :class:`~jaxdem.System`. An array works as well.

        Parameters
        ----------
        gamma : float
            Friction coefficient, in inverse time.
        k_B : float
            Boltzmann constant (1.0 for reduced units).
        temperature : float
            Target temperature.

        Raises
        ------
        ValueError
            If a value is negative or not finite. Such a value gives a noise
            amplitude that is NaN, and with it NaN velocities. A traced value
            is not checked.
        """
        values: dict[str, Any] = {
            "gamma": gamma,
            "k_B": k_B,
            "temperature": temperature,
        }
        for name, value in values.items():
            if isinstance(value, jax.core.Tracer):
                continue
            number = np.asarray(value, dtype=float)
            if not bool(np.all(np.isfinite(number) & (number >= 0.0))):
                raise ValueError(
                    f"`{name}` must be finite and nonnegative. Got {value}."
                )
        return cls(
            gamma=jnp.asarray(gamma, dtype=float),
            k_B=jnp.asarray(k_B, dtype=float),
            temperature=jnp.asarray(temperature, dtype=float),
        )

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="Langevin.step_before_force")
    def step_before_force(state: State, system: System) -> tuple[State, System]:
        r"""Perform the BAOA part of the BAOAB step.

        Apply a half kick with the current forces, a half drift, the exact
        Ornstein-Uhlenbeck velocity update

        .. math::
            \vec{v} \leftarrow c_1 \vec{v} + c_2 \vec{\eta}, \qquad
            c_1 = e^{-\gamma \Delta t}, \qquad
            c_2 = \sqrt{\tfrac{k_B T}{m}\left(1 - e^{-2\gamma \Delta t}\right)}

        with :math:`\vec{\eta} \sim \mathcal{N}(0, 1)`, and a second half
        drift. The method splits ``system.key`` to draw the noise. Fixed
        particles keep their prescribed velocities.

        Parameters
        ----------
        state : State
            Current state of the simulation.
        system : System
            Simulation system configuration.

        Returns
        -------
        Tuple[State, System]
            The updated state and system.

        """
        langevin = cast(Langevin, system.linear_integrator)
        dt = system.dt
        gamma = langevin.gamma
        kT = langevin.k_B * langevin.temperature
        mask = free_mask(state)

        accel = state.force / state.mass[..., None]
        state.vel += (dt / 2) * accel * mask

        state.pos_c += (dt / 2) * state.vel

        c1 = jnp.exp(-gamma * dt)
        # Double-where: at temperature 0 or friction 0 the variance is exactly
        # zero, and the derivative of sqrt there is infinite. Without it each
        # gradient through the noise amplitude is NaN at a finite value.
        variance = kT / state.mass * -jnp.expm1(-2.0 * gamma * dt)
        zero = variance == 0.0
        c2 = jnp.where(zero, 0.0, jnp.sqrt(jnp.where(zero, 1.0, variance)))[..., None]
        system.key, noise_key = jax.random.split(system.key)  # split
        body_noise = jax.random.normal(
            noise_key, shape=state.vel.shape, dtype=state.vel.dtype
        )
        noise = body_noise[state.clump_id]
        # O-step: thermostat only the free particles; fixed particles keep their
        # prescribed velocities (multiplying by the mask would permanently zero them).
        # One sample per clump keeps every rigid body's translational velocity
        # coherent.  Unique clump IDs retain the usual independent sphere noise.
        state.vel = jnp.where(mask, c1 * state.vel + c2 * noise, state.vel)

        state.pos_c += (dt / 2) * state.vel

        return state, system

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="Langevin.step_after_force")
    def step_after_force(state: State, system: System) -> tuple[State, System]:
        r"""Perform the final B (half kick) part of the BAOAB step.

        Update the velocities of the free particles with the new forces:
        :math:`\vec{v} \leftarrow \vec{v} + \tfrac{\Delta t}{2} \vec{F}/m`.

        Parameters
        ----------
        state : State
            Current state of the simulation.
        system : System
            Simulation system configuration.

        Returns
        -------
        Tuple[State, System]
            The updated state and system.

        """
        mask = free_mask(state)
        accel = state.force / state.mass[..., None]
        state.vel += (system.dt / 2) * accel * mask
        return state, system


__all__ = ["Langevin"]
