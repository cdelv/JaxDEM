# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Time-integration interfaces and implementations."""

from __future__ import annotations

import jax

from abc import ABC
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from ..factory import Factory

if TYPE_CHECKING:  # pragma: no cover
    from ..state import State
    from ..system import System


@jax.jit(inline=True)
def free_mask(state: State) -> jax.Array:
    """Compute the per-particle mask that selects the free (non-fixed) particles.

    Returns a boolean array of shape `(..., N, 1)` that is `True` for free
    particles and `False` for fixed ones. Multiplying a `(..., N, dim)` update
    by this mask zeroes the update on fixed particles. Their prescribed
    velocities stay untouched. Integrators use this mask to respect
    :attr:`jaxdem.State.fixed <jaxdem.state.State.fixed>`.
    """
    return (~state.fixed)[..., None]


@jax.tree_util.register_dataclass
@dataclass(slots=True)
class Integrator(Factory, ABC):
    """Abstract base class that defines the interface for time-stepping.

    Example
    --------
    To define a custom integrator, inherit from :class:`Integrator <jaxdem.integrators.Integrator>` and implement its abstract methods:

    >>> @Integrator.register("myCustomIntegrator")
    ... @jax.tree_util.register_dataclass
    ... @dataclass(slots=True)
    ... class MyCustomIntegrator(Integrator):
    ...     ...

    """

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="Integrator.step_before_force")
    def step_before_force(state: State, system: System) -> tuple[State, System]:
        """Advance the simulation state before the force evaluation.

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
        return state, system

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="Integrator.compute_force")
    def compute_force(state: State, system: System) -> tuple[State, System]:
        """Evaluate the pair forces of a step.

        System calls the linear integrator's implementation between the
        ``step_before_force`` and ``step_after_force`` hooks. The default
        evaluates the collider. Override it to collect a quantity from the
        same pass, such as the contact virial of
        :func:`compute_forces_and_virial <jaxdem.utils.contacts.compute_forces_and_virial>`
        for pressure coupling.

        Parameters
        ----------
        state : State
            Current state of the simulation.
        system : System
            Simulation system configuration.

        Returns
        -------
        Tuple[State, System]
            The state with pair forces and torques, and the updated system.

        """
        return system.collider.compute_force(state, system)

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="Integrator.step_after_force")
    def step_after_force(state: State, system: System) -> tuple[State, System]:
        """Advance the simulation state after the force evaluation.

        System runs the rotational hook before the linear hook, so linear
        thermostats can use both terminal velocities.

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
        return state, system

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="Integrator.initialize")
    def initialize(state: State, system: System) -> tuple[State, System]:
        """Initialize the integrator.

        Called by ``System.initialize`` after initial forces and torques have
        been computed. Override this hook for integrator-specific setup, such
        as a backward half-kick for staggered velocities. The default returns
        the state and system unchanged. Initialization must not advance the
        simulation clock or perform an ordinary position/orientation step.

        Parameters
        ----------
        state : State
            Current state of the simulation.
        system : System
            Simulation system configuration.

        Returns
        -------
        Tuple[State, System]
            The state and system after initialization.

        Example
        -------

        >>> state, system = system.initialize(state, system)

        """
        return state, system


@jax.tree_util.register_dataclass
@dataclass(slots=True)
class LinearIntegrator(Integrator):
    """Namespace for translation/linear-time integrators.

    Purpose
    -------
    Groups integrators that update linear state (e.g., position and velocity).
    Concrete methods (e.g., DirectEuler) subclass this to register with the
    Factory and to show that they operate on linear kinematics.
    """


@jax.tree_util.register_dataclass
@dataclass(slots=True)
class RotationIntegrator(Integrator):
    """Namespace for rotation/angular-time integrators.

    Purpose
    -------
    Groups integrators that update angular state (e.g., orientation, angular
    velocity). Concrete methods (e.g., DirectEulerRotation) subclass this to
    register with the Factory and to show that they operate on rotational
    kinematics.
    """


LinearIntegrator.register("")(LinearIntegrator)
RotationIntegrator.register("")(RotationIntegrator)


from .direct_euler import DirectEuler
from .langevin import Langevin
from .langevin_npt import LangevinNPT
from .spiral import Spiral
from .velocity_verlet import VelocityVerlet
from .velocity_verlet_rescaling import VelocityVerletRescaling
from .velocity_verlet_spiral import VelocityVerletSpiral

__all__ = [
    "DirectEuler",
    "Integrator",
    "Langevin",
    "LangevinNPT",
    "LinearIntegrator",
    "free_mask",
    "RotationIntegrator",
    "Spiral",
    "VelocityVerlet",
    "VelocityVerletRescaling",
    "VelocityVerletSpiral",
]
