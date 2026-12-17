# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Langevin dynamics at constant temperature and pressure."""

from __future__ import annotations

import jax
import jax.numpy as jnp

import math
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, cast

from . import LinearIntegrator
from .langevin import Langevin
from ..utils.thermal import _host_value

if TYPE_CHECKING:  # pragma: no cover
    from ..state import State
    from ..system import System


@LinearIntegrator.register("langevin_npt")
@jax.tree_util.register_dataclass
@dataclass(slots=True)
class LangevinNPT(Langevin):
    r"""Langevin thermostat with an isotropic stochastic cell-rescaling barostat.

    Each step runs the BAOAB Langevin update of
    :class:`Langevin <jaxdem.integrators.langevin.Langevin>` and, before the
    force evaluation, rescales the periodic box by the stochastic
    cell-rescaling rule of Bernetti and Bussi (J. Chem. Phys. 153, 114107,
    2020). With :math:`\epsilon = \ln V`,

    .. math::

        d\epsilon = -\frac{\beta_T}{\tau_p}\,(P_0 - P)\,dt
        + \sqrt{\frac{2 k_B T \beta_T}{V \tau_p}}\,dW, \qquad
        P = \frac{2 K + W}{d\,V},

    where :math:`K` is the translational kinetic energy of the bodies and
    :math:`W` the trace of the contact virial with lever arms between body
    reference points. Body reference points are scaled by
    :math:`\mu = e^{d\epsilon / d}` about the domain anchor and body velocities
    by :math:`1 / \mu`; bodies keep their shape and orientation. Together with
    the thermostat this samples the isothermal-isobaric distribution
    :math:`\propto e^{-(K + U + P_0 V) / k_B T}`.

    A body is a sphere or a rigid clump, or a set of bonded spheres when
    ``group_id`` labels them. The virial comes from the force pass of the
    step, so the pressure uses the contacts of the previous configuration and
    the current velocities. Only the ratio ``compressibility / tau_p`` enters
    the dynamics. The domain must be periodic.
    :meth:`System.initialize <jaxdem.system.System.initialize>` stores the
    contact virial of the initial state; without it the first step sees only
    the kinetic pressure.

    Parameters
    ----------
    gamma : jax.Array
        Friction coefficient of the thermostat, in inverse time.
    k_B : jax.Array
        Boltzmann constant (1.0 for reduced units).
    temperature : jax.Array
        Target temperature :math:`T`.
    pressure : jax.Array
        Target pressure :math:`P_0`.
    tau_p : jax.Array
        Relaxation time :math:`\tau_p` of the barostat.
    compressibility : jax.Array
        Estimate of the isothermal compressibility :math:`\beta_T`.
    group_id : jax.Array
        Integer body labels of shape ``(N,)`` in ``[0, N)`` for bonded bodies,
        or an empty array when every sphere or clump is its own body.
    virial : jax.Array
        Trace of the contact virial from the latest force pass.
    """

    pressure: jax.Array
    tau_p: jax.Array
    compressibility: jax.Array
    group_id: jax.Array
    virial: jax.Array

    @classmethod
    def Create(
        cls,
        temperature: float | jax.Array = 1.0,
        pressure: float | jax.Array = 1.0,
        gamma: float | jax.Array = 1.0,
        tau_p: float | jax.Array = 1.0,
        compressibility: float | jax.Array = 1.0,
        k_B: float | jax.Array = 1.0,
        group_id: jax.Array | None = None,
    ) -> LangevinNPT:
        """Create the integrator from plain Python values.

        Each value can be a scalar array too, so that ``jax.vmap`` over a
        value builds a batch of integrators.

        Parameters
        ----------
        temperature : float, default 1.0
            Target temperature.
        pressure : float, default 1.0
            Target pressure.
        gamma : float, default 1.0
            Thermostat friction coefficient, in inverse time.
        tau_p : float, default 1.0
            Barostat relaxation time.
        compressibility : float, default 1.0
            Estimate of the isothermal compressibility.
        k_B : float, default 1.0
            Boltzmann constant (1.0 for reduced units).
        group_id : jax.Array, optional
            Integer body labels of shape ``(N,)`` in ``[0, N)`` for states
            whose bodies are sets of bonded spheres.

        Raises
        ------
        ValueError
            If a value is an array with a shape, if `temperature` or `gamma`
            is negative or not finite, `pressure` is not finite, or `tau_p`,
            `compressibility` or `k_B` is not finite and positive. A traced
            value is not checked.
        """
        # As in Langevin.Create: a traced value has no check (its host value
        # is None), so that jax.vmap and jax.jit can build the integrator.
        host = {
            "temperature": _host_value(temperature),
            "pressure": _host_value(pressure),
            "gamma": _host_value(gamma),
            "tau_p": _host_value(tau_p),
            "compressibility": _host_value(compressibility),
            "k_B": _host_value(k_B),
        }
        for name, number in host.items():
            if number is not None and number.ndim != 0:
                raise ValueError(
                    f"`{name}` takes one number, got an array of shape "
                    f"{number.shape}. For a batch of integrators use jax.vmap "
                    "over the value."
                )
        target, load, friction = host["temperature"], host["pressure"], host["gamma"]
        if target is not None and (not math.isfinite(target) or target < 0):
            raise ValueError("`temperature` must be finite and nonnegative.")
        if load is not None and not math.isfinite(load):
            raise ValueError("`pressure` must be finite.")
        if friction is not None and (not math.isfinite(friction) or friction < 0):
            raise ValueError("`gamma` must be finite and nonnegative.")
        for name in ("tau_p", "compressibility", "k_B"):
            number = host[name]
            if number is not None and (not math.isfinite(number) or number <= 0):
                raise ValueError(f"`{name}` must be finite and positive.")
        labels = (
            jnp.zeros((0,), dtype=int)
            if group_id is None
            else jnp.asarray(group_id, dtype=int)
        )
        return cls(
            gamma=jnp.asarray(gamma, dtype=float),
            k_B=jnp.asarray(k_B, dtype=float),
            temperature=jnp.asarray(temperature, dtype=float),
            pressure=jnp.asarray(pressure, dtype=float),
            tau_p=jnp.asarray(tau_p, dtype=float),
            compressibility=jnp.asarray(compressibility, dtype=float),
            group_id=labels,
            virial=jnp.asarray(0.0, dtype=float),
        )

    @staticmethod
    def _groups(integrator: LangevinNPT) -> jax.Array | None:
        """Body labels, or ``None`` when every sphere or clump is its own body."""
        return integrator.group_id if integrator.group_id.shape[-1] else None

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="LangevinNPT.initialize")
    def initialize(state: State, system: System) -> tuple[State, System]:
        """Store the contact virial of the initial state."""
        from ..utils.contacts import compute_forces_and_virial

        if not system.domain.periodic:
            raise ValueError("Pressure coupling needs a periodic domain.")
        npt = cast(LangevinNPT, system.linear_integrator)
        _, system, virial = compute_forces_and_virial(
            state,
            system,
            group_id=LangevinNPT._groups(npt),
            trace_only=True,
            advance_history=False,
        )
        return state, replace(system, linear_integrator=replace(npt, virial=virial))

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="LangevinNPT.compute_force")
    def compute_force(state: State, system: System) -> tuple[State, System]:
        """Evaluate the pair forces and keep the contact virial of the same pass."""
        from ..utils.contacts import compute_forces_and_virial

        npt = cast(LangevinNPT, system.linear_integrator)
        state, system, virial = compute_forces_and_virial(
            state, system, group_id=LangevinNPT._groups(npt), trace_only=True
        )
        return state, replace(system, linear_integrator=replace(npt, virial=virial))

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="LangevinNPT.step_before_force")
    def step_before_force(state: State, system: System) -> tuple[State, System]:
        r"""Run the BAOA part of the Langevin step, then rescale the box.

        The strain increment :math:`d\epsilon` is drawn with one Euler-Maruyama
        step of the cell-rescaling equation, using a second split of
        ``system.key``. The box, the body reference points and the body
        velocities are rescaled before the forces of the step are evaluated,
        so those forces belong to the rescaled configuration.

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
        from ..utils.thermal import _free_bodies_snapshot, _member_mass_snapshot

        if not system.domain.periodic:
            raise ValueError("Pressure coupling needs a periodic domain.")
        state, system = Langevin.step_before_force(state, system)
        npt = cast(LangevinNPT, system.linear_integrator)
        dim = state.dim
        dt = system.dt
        box = system.domain.box_size
        volume = jnp.prod(box)
        groups = LangevinNPT._groups(npt)
        free = _free_bodies_snapshot(state)[0][..., None]
        # Each member carries its share of the body mass, fixed bodies none.
        mass = jnp.where(free, _member_mass_snapshot(state)[..., None], 0.0)
        if groups is None:
            kinetic = 0.5 * jnp.sum(mass * state.vel * state.vel)
        else:
            momentum = jax.ops.segment_sum(
                mass * state.vel, groups, num_segments=state.N
            )
            group_mass = jax.ops.segment_sum(mass[..., 0], groups, num_segments=state.N)
            body_vel = momentum / jnp.where(group_mass > 0, group_mass, 1.0)[:, None]
            kinetic = 0.5 * jnp.sum(momentum * body_vel)
        pressure = (2.0 * kinetic + npt.virial) / (dim * volume)

        rate = npt.compressibility / npt.tau_p
        kT = npt.k_B * npt.temperature
        system.key, noise_key = jax.random.split(system.key)
        noise = jax.random.normal(noise_key, dtype=state.pos_c.dtype)
        # Double-where: at temperature 0 the variance is exactly zero, and the
        # derivative of sqrt there is infinite. Without it each gradient
        # through the noise amplitude is NaN at a finite value.
        variance = 2.0 * kT * rate * dt / volume
        zero = variance == 0.0
        amplitude = jnp.where(zero, 0.0, jnp.sqrt(jnp.where(zero, 1.0, variance)))
        strain = -rate * (npt.pressure - pressure) * dt + amplitude * noise
        scale = jnp.exp(strain / dim)

        state, system = system.domain.resize(state, system, box * scale, groups)
        if groups is None:
            state.vel = jnp.where(free, state.vel / scale, state.vel)
        else:
            shift = (1.0 / scale - 1.0) * body_vel[groups]
            state.vel = jnp.where(free, state.vel + shift, state.vel)
        return state, system


__all__ = ["LangevinNPT"]
