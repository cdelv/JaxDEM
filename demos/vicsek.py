# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Vicsek dynamics for the flock demos: disks and cells.

The integrators work for spheres, rigid clumps and deformable particles, with
any contact law. The neighbor averages come out of the force pass, so there is
no neighbor table and no second search.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

import dataclasses
from dataclasses import dataclass, replace
from functools import cache
from typing import Any

import numpy as np

from common import rgb
from jaxdem.integrators import LinearIntegrator, free_mask
from jaxdem.utils.linalg import cross, dot, norm2, unit


@cache
def _aligning_law(model_type: type, grouped: bool) -> type:
    """Subclass of a contact law that also reports what each neighbor contributes.

    After the torque it appends the velocity of sphere ``j`` and a one when
    ``j`` lies within the alignment radius of ``i``, and zeros otherwise.
    Colliders sum those channels per sphere in the same loop as the forces.
    With ``grouped``, spheres of one labelled body are not neighbors.
    """

    @jax.tree_util.register_dataclass
    @dataclass(slots=True)
    class AligningLaw(model_type):  # type: ignore[misc, valid-type]
        @property
        def has_pair_torque(self) -> bool:
            return True

        @property
        def supports_sorted_order(self) -> bool:
            # Body labels are stored in the original particle order.
            return not grouped and model_type.supports_sorted_order.fget(self)

        def search_radii(self, state: Any, system: Any) -> jax.Array:
            reach = 0.5 * system.linear_integrator.neighbor_radius
            return jnp.maximum(model_type.search_radii(self, state, system), reach)

        @staticmethod
        def force(
            i: Any,
            j: Any,
            pos: jax.Array,
            state: Any,
            system: Any,
            history: jax.Array,
            *,
            advance_history: bool = True,
            quasistatic: bool = False,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            force, torque, history = model_type.force(
                i,
                j,
                pos,
                state,
                system,
                history,
                advance_history=advance_history,
                quasistatic=quasistatic,
            )
            vicsek = system.linear_integrator
            distance2 = norm2(system.domain.displacement(pos[i], pos[j], system))
            near = distance2 <= vicsek.neighbor_radius**2
            if grouped:
                near = near & (vicsek.group_id[i] != vicsek.group_id[j])
            near = jnp.broadcast_to(near[..., None], (*force.shape[:-1], 1))
            near = near.astype(force.dtype)
            angular = 1 if force.shape[-1] == 2 else 3
            channels = (torque[..., :angular], near * state.vel[j], near)
            return force, jnp.concatenate(channels, axis=-1), history

    return AligningLaw


@jax.tree_util.register_dataclass
@dataclass(slots=True)
class Vicsek(LinearIntegrator):
    r"""Self-propelled bodies that align with their neighbors.

    A body is a sphere, a rigid clump, or a set of bonded spheres labelled by
    ``group_id``. Each step sets the velocity of body :math:`b` to

    .. math::

        \mathbf v_b = v_0\, \hat{\mathbf n}\left(
        \langle \mathbf v \rangle_b + \mu \mathbf F_b \right),

    where :math:`\langle \mathbf v \rangle_b` averages the velocities of the
    spheres within ``neighbor_radius`` of each member, itself included, over
    the members, :math:`\mathbf F_b` is the mean force on the members, and
    :math:`\hat{\mathbf n}` normalizes its argument and applies the noise of
    the subclass. Each body draws one noise sample per step.

    Members of a labelled body also move relative to it with the velocity
    :math:`\mu (\mathbf f_i - \mathbf F_b)`, so a deformable body relaxes its
    shape while it travels. Spheres and clumps have no such motion.

    With ``additive`` forces, only the neighbor velocities set the heading, and
    every sphere moves with
    :math:`v_0 \hat{\mathbf n}(\langle \mathbf v \rangle_b) + \mu \mathbf f_i`.
    The speed is then free, so crowded bodies slow down instead of turning.

    The neighbor sums come from the force pass of the step, so the collider
    must search at least ``neighbor_radius``.
    :meth:`System.initialize <jaxdem.system.System.initialize>` must run before
    the first step.

    Parameters
    ----------
    neighbor_radius : jax.Array
        Center distance within which spheres align.
    v0 : jax.Array
        Speed of every body.
    eta : jax.Array
        Noise strength, between 0 and 1. See the subclass.
    mobility : jax.Array
        Velocity per unit force :math:`\mu`.
    additive : bool
        Add forces to the velocity instead of letting them steer the heading.
    update_every : int
        Steps between two choices of heading.
    group_id : jax.Array
        Body label of every sphere in ``[0, N)``, or an empty array when every
        sphere or clump is its own body.
    neighbor_sum : jax.Array
        Neighbor velocity sum and neighbor count of every sphere from the
        latest force pass, shape ``(N, dim + 1)``.
    heading : jax.Array
        Current unit heading of every sphere's body, shape ``(N, dim)``.
    """

    neighbor_radius: jax.Array
    v0: jax.Array
    eta: jax.Array
    mobility: jax.Array
    group_id: jax.Array
    neighbor_sum: jax.Array
    heading: jax.Array
    additive: bool = jax.tree.static()
    update_every: int = jax.tree.static()

    @classmethod
    def Create(
        cls,
        neighbor_radius: float,
        v0: float = 1.0,
        eta: float = 0.2,
        mobility: float = 1.0,
        group_id: jax.Array | None = None,
        additive: bool = False,
        update_every: int = 1,
    ) -> Vicsek:
        """Create the integrator from plain Python values."""
        labels = jnp.zeros((0,), int) if group_id is None else jnp.asarray(group_id)
        return cls(
            neighbor_radius=jnp.asarray(neighbor_radius, dtype=float),
            v0=jnp.asarray(v0, dtype=float),
            eta=jnp.asarray(eta, dtype=float),
            mobility=jnp.asarray(mobility, dtype=float),
            group_id=labels,
            neighbor_sum=jnp.zeros((0, 0), dtype=float),
            heading=jnp.zeros((0, 0), dtype=float),
            additive=additive,
            update_every=update_every,
        )

    @staticmethod
    def _heading(base: jax.Array, system: Any, key: jax.Array) -> jax.Array:
        """Noisy unit heading from one preferred velocity per body label."""
        raise NotImplementedError

    @staticmethod
    def initialize(state: Any, system: Any) -> tuple[Any, Any]:
        """Allocate the neighbor sums and take the headings from the velocities."""
        empty = jnp.zeros((state.N, state.dim + 1), dtype=state.vel.dtype)
        vicsek = replace(
            system.linear_integrator, neighbor_sum=empty, heading=unit(state.vel)
        )
        return state, replace(system, linear_integrator=vicsek)

    @staticmethod
    def compute_force(state: Any, system: Any) -> tuple[Any, Any]:
        """Evaluate the pair forces and the neighbor sums in one pass."""
        vicsek, model = system.linear_integrator, system.force_model
        angular = state.torque.shape[-1]
        law = _aligning_law(type(model), vicsek.group_id.size > 0)(
            **{f.name: getattr(model, f.name) for f in dataclasses.fields(model)}
        )
        width = angular + state.dim + 1
        wide = jnp.zeros((state.N, width), dtype=state.torque.dtype)
        out, system = system.collider.compute_force(
            replace(state, torque=wide), replace(system, force_model=law)
        )
        vicsek = replace(vicsek, neighbor_sum=out.torque[:, angular:])
        return (
            replace(state, force=out.force, torque=out.torque[:, :angular]),
            replace(system, force_model=model, linear_integrator=vicsek),
        )

    @staticmethod
    def step_after_force(state: Any, system: Any) -> tuple[Any, Any]:
        """Choose the new headings and move every body."""
        vicsek, dim, n = system.linear_integrator, state.dim, state.N
        grouped = vicsek.group_id.size > 0
        body = vicsek.group_id if grouped else state.clump_id

        def body_mean(values: jax.Array) -> jax.Array:
            """Average over the members of every body, indexed by label."""
            ones = jnp.ones((n, 1), dtype=values.dtype)
            total = jax.ops.segment_sum(
                jnp.concatenate((values, ones), axis=-1), body, num_segments=n
            )
            return total[:, :-1] / jnp.maximum(total[:, -1:], 1.0)

        velocity_sum = vicsek.neighbor_sum[:, :dim] + state.vel
        aligned = velocity_sum / (vicsek.neighbor_sum[:, dim:] + 1.0)
        drift = vicsek.mobility * state.force
        means = body_mean(jnp.concatenate((aligned, drift, state.vel), axis=-1))
        base = means[:, :dim]
        if not vicsek.additive:
            base = base + means[:, dim : 2 * dim]
        # A body without a preferred direction keeps its heading.
        base = jnp.where(norm2(base)[:, None] > 0, base, means[:, 2 * dim :])

        system.key, key = jax.random.split(system.key)
        heading = type(vicsek)._heading(base, system, key)[body]
        if vicsek.update_every > 1:
            due = system.step_count % vicsek.update_every == 0
            heading = jnp.where(due, heading, vicsek.heading)
        system.linear_integrator = replace(vicsek, heading=heading)
        vel = vicsek.v0 * heading
        if vicsek.additive:
            vel = vel + drift
        elif grouped:
            vel = vel + drift - means[body, dim : 2 * dim]
        state.vel = jnp.where(free_mask(state), vel, state.vel)
        state.pos_c = state.pos_c + system.dt * state.vel
        return state, system


def _random_directions(key: jax.Array, like: jax.Array) -> jax.Array:
    """Isotropic unit vectors with the shape of ``like``."""
    return unit(jax.random.normal(key, like.shape, dtype=like.dtype))


@LinearIntegrator.register("vicsek_intrinsic")
@jax.tree_util.register_dataclass
@dataclass(slots=True)
class VicsekIntrinsic(Vicsek):
    r"""Vicsek dynamics with intrinsic (angular) noise.

    The heading is turned by an angle drawn uniformly from
    :math:`[-\pi\eta, \pi\eta]`, about a random axis in 3D.
    """

    @staticmethod
    def _heading(base: jax.Array, system: Any, key: jax.Array) -> jax.Array:
        angle_key, axis_key = jax.random.split(key)
        limit = jnp.pi * system.linear_integrator.eta
        angle = limit * jax.random.uniform(
            angle_key, (base.shape[0], 1), dtype=base.dtype, minval=-1.0
        )
        u, c, s = unit(base), jnp.cos(angle), jnp.sin(angle)
        if base.shape[-1] == 2:
            return c * u + s * jnp.stack((-u[:, 1], u[:, 0]), axis=-1)
        k = _random_directions(axis_key, base)
        return c * u + s * cross(k, u) + (1.0 - c) * dot(k, u)[:, None] * k


@LinearIntegrator.register("vicsek_extrinsic")
@jax.tree_util.register_dataclass
@dataclass(slots=True)
class VicsekExtrinsic(Vicsek):
    r"""Vicsek dynamics with extrinsic (vectorial) noise.

    A vector of length :math:`\eta v_0` and random direction is added to the
    preferred velocity before it is normalized.
    """

    @staticmethod
    def _heading(base: jax.Array, system: Any, key: jax.Array) -> jax.Array:
        vicsek = system.linear_integrator
        kick = vicsek.eta * vicsek.v0 * _random_directions(key, base)
        return unit(base + kick)


def polarization(heading: np.ndarray) -> np.ndarray:
    """Length of the mean heading: 0 for disorder, 1 for a perfect flock."""
    return np.linalg.norm(np.mean(heading, axis=-2), axis=-1)


WHEEL = np.array([rgb(c) for c in ("#e9c46a", "#e76f51", "#9d4e7c", "#4d6fb3", "#2a9d8f")])


def heading_colors(heading: np.ndarray) -> np.ndarray:
    """Color of each heading, from a wheel of the palette of the demos."""
    turn = np.arctan2(heading[..., 1], heading[..., 0]) / (2 * np.pi) % 1.0 * len(WHEEL)
    low = turn.astype(int) % len(WHEEL)
    part = (turn % 1.0)[..., None]
    return WHEEL[low] * (1 - part) + WHEEL[(low + 1) % len(WHEEL)] * part


def images(pos: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Positions wrapped into the box, with their eight periodic copies."""
    shift = np.array([(i, j) for i in (0, -1, 1) for j in (0, -1, 1)]) * box
    return (np.mod(pos, box) + shift[:, None]).reshape(-1, 2)
