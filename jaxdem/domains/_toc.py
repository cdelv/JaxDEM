# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Shared Verlet-consistent time-of-collision (TOC) root solver for reflective domains."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

if TYPE_CHECKING:  # pragma: no cover
    from ..system import System


def verlet_collision(
    v_end: jax.Array,
    acc: jax.Array,
    delta: jax.Array,
    wall_sign: jax.Array,
    dt: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    r"""Solve the Verlet-consistent time-of-collision fraction :math:`\alpha`.

    Under Velocity Verlet, the end-of-step velocity :math:`v` and acceleration
    :math:`a` are known after the step. The velocities entering the position
    update then follow as

    .. math::
        v_0 = v - a \Delta t, \qquad v_{mid} = v - \tfrac{1}{2} a \Delta t

    and the collision time fraction :math:`\alpha \in [0, 1]` solves the
    quadratic

    .. math::
        A \alpha^2 + B \alpha + C = 0

    with :math:`A = \tfrac{1}{2} a_n \Delta t^2`, :math:`B = v_{0,n} \Delta t`,
    :math:`C = -(\delta + v_{mid,n} \Delta t)`, evaluated with the numerically
    stable form

    .. math::
        \alpha = \frac{2 (-C)}{B - \sqrt{B^2 - 4 A C}}

    when :math:`B < 0` and the standard form otherwise. Coefficients are
    normalized by a common length scale before solving, so changing length
    units does not underflow or overflow the discriminant. The square root uses
    the double-``where`` idiom so reverse-mode gradients stay finite when the
    solver clamps the discriminant to zero.

    Parameters
    ----------
    v_end : jax.Array
        Velocity (of the contact point or particle) at the end of the step.
    acc : jax.Array
        Acceleration (of the contact point or particle) during the step.
    delta : jax.Array
        Penetration depth past the wall (positive value).
    wall_sign : jax.Array
        Sign of the inward wall normal per coordinate (+1 lower wall,
        -1 upper wall, 0 no contact).
    dt : jax.Array
        The time step.

    Returns
    -------
    tuple[jax.Array, jax.Array]
        The collision time fraction :math:`\alpha`, clipped to ``[0, 1]``,
        and a mask that is true where the velocity at that time points into
        the wall.

    Notes
    -----
    The velocity at the moment of collision then follows (also
    Verlet-consistently) as ``v_col = v_end + (alpha - 1) * dt * acc``.

    The path of a step can stay past the wall from its start to its end. It
    then has no collision time in the step, and :math:`\alpha` is its turning
    point, where the velocity along the wall normal is zero. The sign of that
    computed zero is round-off. For such a path the mask takes the velocity
    at the start of the step: a contact that moves into the wall then gets
    :math:`\alpha = 0`, and a contact that moves away from the wall then is
    not a collision in this step.
    """
    v_0 = v_end - dt * acc
    v_mid = v_end - 0.5 * dt * acc

    v_0_n = v_0 * wall_sign
    v_mid_n = v_mid * wall_sign
    acc_n = acc * wall_sign

    A_pos = 0.5 * acc_n * dt * dt
    B_pos = v_0_n * dt
    d_wall_pos = delta + v_mid_n * dt

    scale = jnp.maximum(
        jnp.maximum(jnp.abs(A_pos), jnp.abs(B_pos)), jnp.abs(d_wall_pos)
    )
    # The root is homogeneous of degree zero; differentiating the scale is unnecessary.
    scale = jax.lax.stop_gradient(jnp.where(scale > 0.0, scale, 1.0))
    A_pos, B_pos, d_wall_pos = A_pos / scale, B_pos / scale, d_wall_pos / scale

    disc = B_pos * B_pos + 4.0 * A_pos * d_wall_pos
    crosses = disc >= 0.0
    disc = jnp.maximum(0.0, disc)
    # Double-where: sqrt must never see 0, even in the untaken branch,
    # otherwise reverse-mode gradients at disc=0 are NaN.
    safe_disc = jnp.where(disc > 0.0, disc, 1.0)
    sqrt_disc = jnp.where(disc > 0.0, jnp.sqrt(safe_disc), 0.0)

    alpha_stable = jnp.where(
        B_pos < 0,
        2.0 * d_wall_pos / jnp.where(B_pos - sqrt_disc != 0.0, B_pos - sqrt_disc, -1.0),
        (-B_pos - sqrt_disc) / jnp.where(A_pos != 0.0, 2.0 * A_pos, 1.0),
    )
    alpha = jnp.clip(alpha_stable, 0.0, 1.0)
    v_col = jnp.where(crosses, v_end + (alpha - 1.0) * dt * acc, v_0)
    return alpha, v_col * wall_sign < 0.0


def verlet_collision_fraction(
    v_end: jax.Array,
    acc: jax.Array,
    delta: jax.Array,
    wall_sign: jax.Array,
    dt: jax.Array,
) -> jax.Array:
    r"""The collision time fraction :math:`\alpha` of :func:`verlet_collision`."""
    return verlet_collision(v_end, acc, delta, wall_sign, dt)[0]


def end_velocity(vel: jax.Array, acc: jax.Array, system: System) -> jax.Array:
    """Velocity at the end of the last step, which the collision solver needs.

    Velocity Verlet stores that velocity. The Euler integrator stores the
    velocity that moved the position. That is the velocity of the middle of
    the step, so the end velocity is half a step of acceleration later.
    """
    from ..integrators.direct_euler import DirectEuler

    if isinstance(system.linear_integrator, DirectEuler):
        return vel + 0.5 * system.dt * acc
    return vel


__all__ = ["verlet_collision", "verlet_collision_fraction"]
