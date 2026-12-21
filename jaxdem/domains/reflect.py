# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Reflective boundary-condition domain."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from dataclasses import dataclass
from functools import partial
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Self, cast

from ..utils.linalg import cross, cross_3X3D_1X2D
from ..utils.quaternion import Quaternion
from . import Domain, SearchGeometry
from ._toc import end_velocity, verlet_collision

if TYPE_CHECKING:  # pragma: no cover
    from ..state import State
    from ..system import System


@Domain.register("reflect")
@jax.tree_util.register_dataclass
@dataclass(slots=True)
class ReflectDomain(Domain):
    """A `Domain` implementation that enforces reflective boundary conditions.

    When a particle moves beyond the defined `box_size`, the domain reflects
    its position back into the box. It also reverses the velocity component
    normal to the boundary.

    Notes
    -----
    With ``restitution_coefficient = 1`` (the default) a bounce keeps the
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
        """Default factory method for the Domain class.

        This method constructs a new Domain instance with a box-shaped domain
        of the given dimensionality. If you do not provide `box_size` or
        `anchor`, they default to the values below.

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
        ReflectDomain
            A new instance of the Domain subclass with the specified
            or default configuration.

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
        return super(ReflectDomain, cls).Create(
            dim,
            box_size=box_size,
            anchor=anchor,
            restitution_coefficient=jnp.asarray(restitution_coefficient, dtype=float),
            **kw,
        )

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="ReflectDomain.apply")
    def apply(state: State, system: System) -> tuple[State, System]:
        r"""Apply reflective boundary conditions to particles.

        The method checks particles against the domain boundaries. When a
        particle moves beyond a boundary, the method reflects it. The
        impulse-momentum equations for rigid bodies govern the reflection.

        **Velocity Update (Impulse)**

        .. math::
            \vec{v}' &= \vec{v} + \frac{1}{m}\vec{J} \\
            \vec{\omega}' &= \vec{\omega} + \mathbf{I}^{-1} (\vec{r}_{p} \times \vec{J})

        where the impulse vector :math:`J` is:

        .. math::
            \vec{J} = \frac{-(1+e)(\vec{v}_{contact} \cdot \hat{n})}{\frac{1}{m} + [\mathbf{I}^{-1} (\vec{r}_{p} \times \hat{n})] \cdot (\vec{r}_{p} \times \hat{n})} \hat{n}

        and the velocity of the contact point :math:`\vec{v}_{contact}` is:

        .. math::
            \vec{v}_{contact} = \vec{v} + \vec{\omega} \times \vec{r}_{p}

        **Several Spheres on One Wall**

        Two or more spheres of a body can be past a wall in the same step, as
        for a body that lands flat or that lies on the wall. The spheres that
        move toward the wall act as one contact at their mean position:
        :math:`\vec{r}_{p}` and :math:`\vec{v}_{contact}` are the means over
        those spheres, and the collision time is the earliest of theirs. An
        impulse for each sphere alone is too weak, because their torques
        cancel. An impulse for the deepest sphere only lets the other spheres
        go deeper while they wait. A sphere that moves away from the wall at
        its collision time gets no impulse. A sphere that stays past the wall
        for the whole step has no collision time in it, and the start of the
        step counts: the sphere takes part if it moves toward the wall then.
        If a body is past the two opposite walls of one axis, the wall with
        the deeper sphere acts in that step.

        **Several Walls in One Step**

        Two or three walls can act on one body in the same step, as in a
        corner. Their impulses come one axis after the other, and each uses
        the velocity that the earlier impulses left. Each impulse alone is
        elastic for :math:`e = 1`, so their sum is elastic too.

        **Verlet Time-of-Collision Correction**

        The shared Verlet-consistent solver
        :func:`jaxdem.domains._toc.verlet_collision` (also used by
        :class:`ReflectSphereDomain <jaxdem.domains.reflect_sphere.ReflectSphereDomain>`) computes the collision time fraction
        :math:`\alpha \in [0, 1]` per clump and per wall axis at the contact
        point. Before the impulse, the method reconstructs the contact-point velocity and
        angular velocity at the moment of collision as
        :math:`v_{col} = v + (\alpha - 1) \Delta t\, a`. It then integrates
        the post-impulse velocity change over the remaining
        :math:`(1 - \alpha) \Delta t` to correct positions and orientations.
        A change of orientation keeps the angular momentum
        :math:`\mathbf{I} \vec{\omega}` of the body, not its angular velocity,
        because :math:`\mathbf{I}` in the lab frame turns with the body.
        The Euler integrator stores the velocity of the middle of a step. For
        that integrator the method adds half a step of acceleration to get the
        end velocity :math:`v`.

        **Resting Contact**

        With :math:`e < 1`, a steady force such as gravity can press a contact
        on the wall again in the same step, after its bounce. One bounce for
        each step cannot hold that body: it would sink through the wall, a
        little each step. After the bounce, a contact that is still past the
        wall moves to the wall. If it still moves toward the wall, a second
        impulse with no restitution stops it. Both use the same rigid-body
        equations. With :math:`e = 1` there is no rest, and the bounce is the
        only wall action.

        **Definitions**

        - :math:`\vec{r}_c`: Particle center of mass position (:attr:`jaxdem.State.pos_c <jaxdem.state.State.pos_c>`).
        - :math:`\vec{r}_{p}`: Vector from COM to contact sphere in the lab frame (:attr:`jaxdem.State.pos_p <jaxdem.state.State.pos_p>`).
        - :math:`\vec{v}`: Particle linear velocity (:attr:`jaxdem.State.vel <jaxdem.state.State.vel>`).
        - :math:`\vec{\omega}`: Particle angular velocity (:attr:`jaxdem.State.ang_vel <jaxdem.state.State.ang_vel>`).
        - :math:`\hat{n}`: Boundary normal vector (pointing into the domain).
        - :math:`\delta`: Penetration depth (positive value).
        - :math:`e`: Coefficient of restitution.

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

        Reference
        ----------
        https://www.myphysicslab.com/engine2D/collision-en.html

        """
        if state.only_spheres:
            from .reflect_sphere import ReflectSphereDomain

            return ReflectSphereDomain.apply(state, system)
        domain = cast(ReflectDomain, system.domain)
        e = domain.restitution_coefficient
        pos_p_lab = state._pos_p_rot
        pos = state.pos_c + pos_p_lab

        rad = state.rad[..., None]
        lo = system.domain.anchor + rad
        hi = system.domain.anchor + system.domain.box_size - rad
        over_lo = jnp.maximum(0.0, lo - pos)
        over_hi = jnp.maximum(0.0, pos - hi)
        from ..colliders._partition import _shared_all

        single_body = _shared_all(
            jnp.all(
                state.clump_id == jax.lax.iota(dtype=state.clump_id.dtype, size=state.N)
            )
        )

        def _apply_body(
            *, is_clumped: bool
        ) -> tuple[jax.Array, jax.Array, Quaternion, jax.Array]:
            inv_mass = 1.0 / state.mass
            inv_inertia = 1.0 / state.inertia

            if state.dim == 3:
                i0, i1, i2 = (
                    inv_inertia[..., 0],
                    inv_inertia[..., 1],
                    inv_inertia[..., 2],
                )

                def lab_axes(
                    q: Quaternion,
                ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], ...]:
                    """The lab axes in the frame of each body: the rows of its rotation matrix."""
                    qw = q.w[..., 0]
                    qx, qy, qz = q.xyz[..., 0], q.xyz[..., 1], q.xyz[..., 2]
                    return (
                        (
                            1.0 - 2.0 * (qy * qy + qz * qz),
                            2.0 * (qx * qy - qw * qz),
                            2.0 * (qx * qz + qw * qy),
                        ),
                        (
                            2.0 * (qx * qy + qw * qz),
                            1.0 - 2.0 * (qx * qx + qz * qz),
                            2.0 * (qy * qz - qw * qx),
                        ),
                        (
                            2.0 * (qx * qz - qw * qy),
                            2.0 * (qy * qz + qw * qx),
                            1.0 - 2.0 * (qx * qx + qy * qy),
                        ),
                    )

                (r00, r01, r02), (r10, r11, r12), (r20, r21, r22) = lab_axes(state.q)

                def rot_denom(lever: jax.Array, q: Quaternion) -> jax.Array:
                    """`(r x n) . I^-1 (r x n)` for one lever on each wall axis."""
                    out = []
                    for axis, (nx, ny, nz) in enumerate(lab_axes(q)):
                        lx, ly, lz = (lever[..., axis, k] for k in range(3))
                        cx = ly * nz - lz * ny
                        cy = lz * nx - lx * nz
                        cz = lx * ny - ly * nx
                        out.append(i0 * cx * cx + i1 * cy * cy + i2 * cz * cz)
                    return jnp.stack(out, axis=-1)

            else:

                def rot_denom(lever: jax.Array, q: Quaternion) -> jax.Array:
                    """`(r x n) . I^-1 (r x n)` for one lever on each wall axis."""
                    qw = q.w[..., 0]
                    qz = q.xyz[..., 2]
                    c = qw * qw - qz * qz
                    s = 2.0 * qw * qz
                    c0 = lever[..., 0, 0] * (-s) - lever[..., 0, 1] * c
                    c1 = lever[..., 1, 0] * c - lever[..., 1, 1] * s
                    return jnp.stack((c0 * c0, c1 * c1), axis=-1) * inv_inertia

            def one_contact(
                mask: jax.Array, q: Quaternion
            ) -> tuple[jax.Array, Callable[[jax.Array], jax.Array], jax.Array]:
                """Share, mean and impulse denominator for the members in `mask`.

                The members of a body that meet a wall together act as one
                contact at their mean position. An impulse for each member
                alone is too weak, because their torques cancel. `q` is the
                orientation of the bodies.
                """
                if is_clumped:
                    count = jax.ops.segment_sum(
                        mask, state.clump_id, num_segments=state.N
                    )
                    share = mask / jnp.maximum(count, 1.0)[state.clump_id]

                    def mean(x: jax.Array) -> jax.Array:
                        w = share.reshape(share.shape + (1,) * (x.ndim - share.ndim))
                        return jax.ops.segment_sum(
                            w * x, state.clump_id, num_segments=state.N
                        )[state.clump_id]

                else:
                    share = mask

                    def mean(x: jax.Array) -> jax.Array:
                        return x

                lever = mean(
                    jnp.broadcast_to(
                        state.pos_p[..., None, :], (*mask.shape, state.dim)
                    )
                )
                denom = inv_mass[..., None] + rot_denom(lever, q)
                return share, mean, jnp.where(denom == 0.0, 1.0, denom)

            acc_clump = state.force * inv_mass[..., None]
            v_contact_step = end_velocity(
                state.vel, acc_clump, system
            ) + cross_3X3D_1X2D(state.ang_vel, pos_p_lab)

            if state.dim == 3:
                tx, ty, tz = (
                    state.torque[..., 0],
                    state.torque[..., 1],
                    state.torque[..., 2],
                )
                wx, wy, wz = (
                    state.ang_vel[..., 0],
                    state.ang_vel[..., 1],
                    state.ang_vel[..., 2],
                )
                tbx = r00 * tx + r10 * ty + r20 * tz
                tby = r01 * tx + r11 * ty + r21 * tz
                tbz = r02 * tx + r12 * ty + r22 * tz
                wbx = r00 * wx + r10 * wy + r20 * wz
                wby = r01 * wx + r11 * wy + r21 * wz
                wbz = r02 * wx + r12 * wy + r22 * wz
                I0, I1, I2 = (
                    state.inertia[..., 0],
                    state.inertia[..., 1],
                    state.inertia[..., 2],
                )
                abx = (tbx - (wby * (I2 * wbz) - wbz * (I1 * wby))) * i0
                aby = (tby - (wbz * (I0 * wbx) - wbx * (I2 * wbz))) * i1
                abz = (tbz - (wbx * (I1 * wby) - wby * (I0 * wbx))) * i2
                alpha_rot = jnp.stack(
                    (
                        r00 * abx + r01 * aby + r02 * abz,
                        r10 * abx + r11 * aby + r12 * abz,
                        r20 * abx + r21 * aby + r22 * abz,
                    ),
                    axis=-1,
                )
            else:
                alpha_rot = state.torque * inv_inertia

            acc_contact = acc_clump + cross_3X3D_1X2D(alpha_rot, pos_p_lab)
            # A wall acts on all the members of a body that are past it and
            # move into it, as one contact. With the deepest member only, the
            # other members go deeper each step while they wait, and a body
            # that rocks on an elastic floor sinks through it.
            own_sign = (over_lo > 0).astype(float) - (over_hi > 0).astype(float)
            alpha, closes = verlet_collision(
                v_contact_step,
                acc_contact,
                jnp.maximum(over_lo, over_hi),
                own_sign,
                system.dt,
            )
            close_lo = jnp.where(closes, over_lo, 0.0)
            close_hi = jnp.where(closes, over_hi, 0.0)
            if is_clumped:
                hit = jnp.any((close_lo > 0.0) | (close_hi > 0.0), axis=-1)
                hit_cid = jnp.where(hit, state.clump_id, state.N)
                body_over = jnp.maximum(
                    0.0,
                    jax.ops.segment_max(
                        jnp.concatenate((close_lo, close_hi), axis=-1),
                        hit_cid,
                        num_segments=state.N,
                    )[state.clump_id],
                )
                max_lo = body_over[..., : state.dim]
                max_hi = body_over[..., state.dim :]
            else:
                max_lo = close_lo
                max_hi = close_hi
            # One wall of an axis acts on a body in a step: the one with the
            # deeper member. The two walls together are not one contact.
            lo_acts = max_lo >= max_hi
            acts_lo = (close_lo > 0) * lo_acts
            acts_hi = (close_hi > 0) * ~lo_acts
            wall_sign = acts_lo.astype(float) - acts_hi.astype(float)
            active_mask = jnp.abs(wall_sign)
            # A wall impulse acts along its own axis only, so each axis keeps
            # its own collision time.
            alpha = jnp.where(active_mask > 0, alpha, 1.0)
            if is_clumped:
                active_cid = jnp.where(
                    jnp.any(active_mask > 0.0, axis=-1), state.clump_id, state.N
                )
                alpha_clump = jnp.minimum(
                    1.0,
                    jax.ops.segment_min(alpha, active_cid, num_segments=state.N),
                )
                alpha_clump_flat = alpha_clump[state.clump_id]
            else:
                alpha_clump_flat = alpha

            dt_factor = (alpha_clump_flat - 1.0) * system.dt
            v_contact = v_contact_step + dt_factor * acc_contact
            weight, mean, denom = one_contact(active_mask, state.q)

            def kick(
                j: jax.Array, q: Quaternion, lever: jax.Array
            ) -> tuple[jax.Array, jax.Array]:
                """Change of velocity of each body for impulses `j` at its members.

                `q` is the orientation of the bodies and `lever` the position
                of each member from its center of mass, in the lab frame.
                """
                dv_particle = j * inv_mass[..., None]
                if state.dim == 2:
                    d_omega_lab = cross(lever, j) * inv_inertia
                else:
                    d_omega_lab = q.rotate(
                        q, inv_inertia * q.rotate_back(q, cross(lever, j))
                    )
                update = jnp.concatenate((dv_particle, d_omega_lab), axis=-1)
                if is_clumped:
                    update = jax.ops.segment_sum(
                        update, state.clump_id, num_segments=state.N
                    )[state.clump_id]
                update = jnp.where(state.fixed[..., None], 0.0, update)
                return update[..., : state.dim], update[..., state.dim :]

            def turned(
                q: Quaternion, theta: jax.Array, ang_vel: jax.Array
            ) -> tuple[Quaternion, jax.Array]:
                """Turn each body by `theta` and keep its angular momentum.

                The inertia in the lab frame turns with the body. The same
                angular velocity after the turn is thus a different angular
                momentum, and a body that lies on a wall gets a spin.
                """
                if state.dim == 2:
                    zero = jnp.zeros_like(theta)
                    theta = jnp.concatenate([zero, zero, theta], axis=-1)
                q_new = Quaternion.unit(Quaternion.from_small_rotvec(theta) @ q)
                if state.dim == 3:
                    momentum = q.rotate(q, state.inertia * q.rotate_back(q, ang_vel))
                    # A body with no turn keeps its angular velocity bit for bit.
                    ang_vel = jnp.where(
                        jnp.any(theta != 0.0, axis=-1, keepdims=True),
                        q_new.rotate(
                            q_new, inv_inertia * q_new.rotate_back(q_new, momentum)
                        ),
                        ang_vel,
                    )
                return q_new, ang_vel

            # Two walls can act on one body in the same step. Their impulses
            # come one axis after the other, and each uses the velocity that
            # the earlier ones left. Impulses that all use the first velocity
            # are not elastic as a sum: the body gains or loses energy.
            dv_flat = jnp.zeros_like(state.vel)
            d_omega_net_flat = jnp.zeros_like(state.ang_vel)
            closing = []
            for axis in range(state.dim):
                v_rel_dot_n = mean(
                    v_contact + dv_flat + cross_3X3D_1X2D(d_omega_net_flat, pos_p_lab)
                )[..., axis]
                closing.append((v_rel_dot_n * wall_sign[..., axis]) < 0.0)
                j_magnitude = -(1.0 + e) * v_rel_dot_n / denom[..., axis]
                j_magnitude *= weight[..., axis] * closing[-1]
                dv, d_omega = kick(
                    jnp.zeros_like(v_contact).at[..., axis].set(j_magnitude),
                    state.q,
                    pos_p_lab,
                )
                dv_flat = dv_flat + dv
                d_omega_net_flat = d_omega_net_flat + d_omega
            closing_mask = jnp.stack(closing, axis=-1)
            vel_out = state.vel + dv_flat
            dt_remaining = (1.0 - alpha_clump_flat) * system.dt
            # ponytail: the rotation uses the earliest wall of the body. It is
            # exact for spheres (no wall torque); weight each axis' torque by its
            # own remaining time if clumps in corners need more accuracy.
            q_out, ang_vel_out = turned(
                state.q,
                d_omega_net_flat * jnp.max(dt_remaining, axis=-1, keepdims=True),
                state.ang_vel + d_omega_net_flat,
            )
            pos_c_out = state.pos_c + dv_flat * dt_remaining

            # Rest. With e < 1 a steady force can press a contact on the wall
            # again in the same step, after its bounce. That second meeting has
            # no bounce: the contact stops at the wall. Without this the body
            # sinks through the wall, a little each step.
            lever = q_out.rotate(q_out, state.pos_p)
            pos_out = pos_c_out + lever
            left = jnp.maximum(
                0.0, jnp.where(wall_sign > 0, lo - pos_out, pos_out - hi)
            )
            again = active_mask * closing_mask * (left > 0.0)
            share, mean, denom = one_contact(again * (e < 1.0), q_out)
            # The members of a contact stop as one contact. A member that
            # moves into the wall while their mean leaves it is a spin, and
            # an impulse that stops this member alone adds energy.
            stop = share * wall_sign / denom
            # As for the bounce, the stops come one axis after the other, and
            # each uses the velocity that the earlier ones left. One stop
            # takes energy out. Stops at two or three walls that all use the
            # first velocity can add energy: a thin body in a corner left
            # with three times its kinetic energy.
            dv_rest = jnp.zeros_like(vel_out)
            d_omega_rest = jnp.zeros_like(ang_vel_out)
            for axis in range(state.dim):
                approach = jnp.minimum(
                    0.0,
                    mean(
                        (
                            vel_out
                            + dv_rest
                            + cross_3X3D_1X2D(ang_vel_out + d_omega_rest, lever)
                        )
                        * wall_sign
                    )[..., axis],
                )
                dv, d_omega = kick(
                    jnp.zeros_like(vel_out)
                    .at[..., axis]
                    .set(-approach * stop[..., axis]),
                    q_out,
                    lever,
                )
                dv_rest = dv_rest + dv
                d_omega_rest = d_omega_rest + d_omega
            move, turn = kick(mean(left) * stop, q_out, lever)
            vel_out = vel_out + dv_rest
            pos_c_out = pos_c_out + move
            q_out, ang_vel_out = turned(q_out, turn, ang_vel_out + d_omega_rest)
            return vel_out, ang_vel_out, q_out, pos_c_out

        state.vel, state.ang_vel, state.q, state.pos_c = jax.lax.cond(
            single_body,
            lambda _: _apply_body(is_clumped=False),
            lambda _: _apply_body(is_clumped=True),
            None,
        )
        return state, system
