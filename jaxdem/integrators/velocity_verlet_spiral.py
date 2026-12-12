# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Angular-velocity integrator based on the spiral scheme."""

from __future__ import annotations

import jax

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from ..utils.quaternion import Quaternion
from . import RotationIntegrator, free_mask
from .spiral import _ssprk3_omega_step

if TYPE_CHECKING:  # pragma: no cover
    from ..state import State
    from ..system import System


@RotationIntegrator.register("verletspiral")
@jax.tree_util.register_dataclass
@dataclass(slots=True)
class VelocityVerletSpiral(RotationIntegrator):
    """Leapfrog spiral integrator for angular velocities adapted to Velocity Verlet.

    The implementation follows the velocity update described in
    `del Valle et al. (2023) <https://doi.org/10.1016/j.cpc.2023.109077>`_.
    Sphere mode uses isotropic inertia to integrate angular velocity in the
    lab frame. Quaternion updates retain the physical spin.
    """

    @staticmethod
    def _half_kick(state: State, dt_2: jax.Array) -> jax.Array:
        use_body_frame = state.dim == 3 and not state.only_spheres
        if use_body_frame:
            ang_vel = state.q.rotate_back(state.q, state.ang_vel)
            torque = state.q.rotate_back(state.q, state.torque)
        else:
            ang_vel = state.ang_vel
            torque = state.torque
        return _ssprk3_omega_step(
            ang_vel,
            torque,
            state.inertia,
            1.0 / state.inertia,
            dt_2,
            free_mask(state),
            only_spheres=state.only_spheres,
        )

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="VelocityVerletSpiral.step_before_force")
    def step_before_force(state: State, system: System) -> tuple[State, System]:
        r"""Advance the angular state by one half-step before the force calculation with the spiral leapfrog scheme.

        A third-order Runge–Kutta scheme (SSPRK3) integrates the rigid-body angular
        momentum equations in the principal axis frame. The method updates the
        quaternion with the spiral leapfrog algorithm.

        - SPIRAL algorithm:

        .. math::
            q(t + \Delta t) = q(t) \cdot e^{\left(\frac{\Delta t}{2}\omega(t + \Delta t/2)\right)}

        The angular velocity and its derivative are purely imaginary quaternions.
        The scalar part is zero and the vector part equals the vector. The
        exponential map of a purely imaginary quaternion is

        .. math::
            e^u = \cos(|u|) + \frac{\vec{u}}{|u|}\sin(|u|)

        SSPRK3 then updates the angular velocity:

        .. math::
            & \vec{\omega}(t + \Delta t/2) = \vec{\omega}(t) + \frac{1}{6}(k_1 + k_2 + 4k_3) \\
            & k_1 = \Delta t/2\; \dot{\vec{\omega}}(\vec{\omega}(t), \vec{\tau}(t)) \\
            & k_2 = \Delta t/2\; \dot{\vec{\omega}}(\vec{\omega}(t) + k_1, \vec{\tau}(t)) \\
            & k_3 = \Delta t/2\; \dot{\vec{\omega}}(\vec{\omega}(t) + (k_1 + k_2)/4, \vec{\tau}(t))

        The angular velocity derivative depends on the torque and the angular velocity:

        .. math::
            \dot{\vec{\omega}} = (\tau - \vec{\omega} \times (I \vec{\omega}))I^{-1}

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

        Reference
        -----------
        del Valle et. al, SPIRAL: An efficient algorithm for the integration of the equation of rotational motion, https://doi.org/10.1016/j.cpc.2023.109077.

        """
        ang_vel = VelocityVerletSpiral._half_kick(state, 0.5 * system.dt)

        # Rotation vector whose half-angle is dt/2*|w|.
        dq = Quaternion.from_small_rotvec(system.dt * ang_vel)

        # Lab-frame increments multiply on the left. Body-frame increments
        # multiply on the right.
        q_next = dq @ state.q if state.only_spheres else state.q @ dq
        state.q = q_next.unit(q_next)

        if state.dim == 3 and not state.only_spheres:
            state.ang_vel = state.q.rotate(state.q, ang_vel)  # to lab
        else:
            state.ang_vel = ang_vel

        return state, system

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="VelocityVerletSpiral.step_after_force")
    def step_after_force(state: State, system: System) -> tuple[State, System]:
        r"""Advance the angular velocity by one half-step after the force calculation with the spiral leapfrog scheme.

        A third-order Runge–Kutta scheme (SSPRK3) integrates the rigid-body angular
        momentum equations in the principal axis frame. This half-kick uses the
        torques computed at the new positions. The quaternion does not change here.

        .. math::
            & \vec{\omega}(t + \Delta t) = \vec{\omega}(t + \Delta t/2) + \frac{1}{6}(k_1 + k_2 + 4k_3) \\
            & k_1 = \Delta t/2\; \dot{\vec{\omega}}(\vec{\omega}(t + \Delta t/2), \vec{\tau}(t + \Delta t)) \\
            & k_2 = \Delta t/2\; \dot{\vec{\omega}}(\vec{\omega}(t + \Delta t/2) + k_1, \vec{\tau}(t + \Delta t)) \\
            & k_3 = \Delta t/2\; \dot{\vec{\omega}}(\vec{\omega}(t + \Delta t/2) + (k_1 + k_2)/4, \vec{\tau}(t + \Delta t))

        The angular velocity derivative depends on the torque and the angular velocity:

        .. math::
            \dot{\vec{\omega}} = (\tau - \vec{\omega} \times (I \vec{\omega}))I^{-1}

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

        Reference
        -----------
        del Valle et. al, SPIRAL: An efficient algorithm for the integration of the equation of rotational motion, https://doi.org/10.1016/j.cpc.2023.109077.

        """
        ang_vel = VelocityVerletSpiral._half_kick(state, 0.5 * system.dt)

        if state.dim == 3 and not state.only_spheres:
            state.ang_vel = state.q.rotate(state.q, ang_vel)  # to lab
        else:
            state.ang_vel = ang_vel

        return state, system


__all__ = ["VelocityVerletSpiral"]
