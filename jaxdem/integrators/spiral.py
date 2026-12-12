# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Angular-velocity integrator based on the spiral scheme."""

from __future__ import annotations

import jax

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from ..utils.linalg import cross
from ..utils.quaternion import Quaternion
from . import RotationIntegrator, free_mask

if TYPE_CHECKING:  # pragma: no cover
    from ..state import State
    from ..system import System


@jax.jit(inline=True)
@partial(jax.named_call, name="spiral.omega_dot")
def omega_dot(
    w: jax.Array, torque: jax.Array, inertia: jax.Array, inv_inertia: jax.Array
) -> jax.Array:
    """Compute the time derivative of the angular velocity for diagonal inertia."""
    D = w.shape[-1]
    if D == 3:
        return (torque - cross(w, inertia * w)) * inv_inertia
    if D == 1:
        return torque * inv_inertia

    raise ValueError(f"omega_dot supports D in {{1,3}}, got shape {w.shape}")


def _ssprk3_omega_step(
    ang_vel: jax.Array,
    torque: jax.Array,
    inertia: jax.Array,
    inv_inertia: jax.Array,
    dt: jax.Array,
    mask: jax.Array,
    *,
    only_spheres: bool,
    w_dot: jax.Array | None = None,
) -> jax.Array:
    """Advance body-frame angular velocity by ``dt`` with SSPRK3 (or Euler for spheres)."""
    if only_spheres:
        rate = torque * inv_inertia if w_dot is None else w_dot
        return ang_vel + mask * dt * rate
    k1 = dt * (
        omega_dot(ang_vel, torque, inertia, inv_inertia) if w_dot is None else w_dot
    )
    k2 = dt * omega_dot(ang_vel + k1, torque, inertia, inv_inertia)
    k3 = dt * omega_dot(ang_vel + 0.25 * (k1 + k2), torque, inertia, inv_inertia)
    return ang_vel + mask * (k1 + k2 + 4.0 * k3) / 6.0


@RotationIntegrator.register("spiral")
@jax.tree_util.register_dataclass
@dataclass(slots=True)
class Spiral(RotationIntegrator):
    """Non-leapfrog spiral integrator for angular velocities.

    The implementation follows the velocity update described in
    `del Valle et al. (2023) <https://doi.org/10.1016/j.cpc.2023.109077>`_.
    Sphere mode uses constant angular acceleration within each kick. It
    retains the quaternion factors and frame conversions of this scheme.
    """

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="spiral.step_after_force")
    def step_after_force(state: State, system: System) -> tuple[State, System]:
        r"""Advance angular velocities by a single time step.

        A third-order Runge–Kutta scheme (SSPRK3) integrates the rigid-body angular
        momentum equations in the principal axis frame. The method updates the
        quaternion with the spiral non-leapfrog algorithm.

        - SPIRAL algorithm:

        .. math::
            q(t + \Delta t) = q(t) \cdot e^{\left(\frac{\Delta t}{2}\omega\right)}  \cdot e^{\left(\frac{\Delta t^2}{4}\dot{\omega}\right)}

        The angular velocity and its derivative are purely imaginary quaternions.
        The scalar part is zero and the vector part equals the vector. The
        exponential map of a purely imaginary quaternion is

        .. math::
            e^u = \cos(|u|) + \frac{\vec{u}}{|u|}\sin(|u|)

        SSPRK3 then updates the angular velocity:

        .. math::
            & \vec{\omega}(t + \Delta t) = \vec{\omega}(t) + \frac{1}{6}(k_1 + k_2 + 4k_3) \\
            & k_1 = \Delta t\; \dot{\vec{\omega}}(\vec{\omega}(t), \vec{\tau}(t + \Delta t)) \\
            & k_2 = \Delta t\; \dot{\vec{\omega}}(\vec{\omega}(t) + k_1, \vec{\tau}(t + \Delta t)) \\
            & k_3 = \Delta t\; \dot{\vec{\omega}}(\vec{\omega}(t) + (k_1 + k_2)/4, \vec{\tau}(t + \Delta t))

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
            The updated state and system after one time step.


        Reference
        ----------
        del Valle et. al, SPIRAL: An efficient algorithm for the integration of the equation of rotational motion, https://doi.org/10.1016/j.cpc.2023.109077.

        """
        inv_inertia = 1.0 / state.inertia
        mask = free_mask(state)

        if state.dim == 3:
            ang_vel = state.q.rotate_back(state.q, state.ang_vel)
            torque = state.q.rotate_back(state.q, state.torque)
        else:
            ang_vel = state.ang_vel  # (N, 1)
            torque = state.torque  # (N, 1)
        if state.only_spheres:
            w_dot = torque * inv_inertia * mask
        else:
            w_dot = omega_dot(ang_vel, torque, state.inertia, inv_inertia) * mask

        # Rotation vectors whose half-angles are dt/2*|w| and (dt/2)^2*|w_dot|.
        dq = Quaternion.from_small_rotvec(
            system.dt * ang_vel
        ) @ Quaternion.from_small_rotvec(0.5 * system.dt * system.dt * w_dot)

        q_next = state.q @ dq
        state.q = q_next.unit(q_next)

        ang_vel = _ssprk3_omega_step(
            ang_vel,
            torque,
            state.inertia,
            inv_inertia,
            system.dt,
            mask,
            only_spheres=state.only_spheres,
            w_dot=w_dot,
        )

        if state.dim == 3:
            state.ang_vel = state.q.rotate(state.q, ang_vel)  # to lab
        else:
            state.ang_vel = ang_vel

        return state, system


__all__ = ["Spiral"]
