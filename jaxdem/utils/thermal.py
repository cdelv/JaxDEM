# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project – https://github.com/cdelv/JaxDEM
"""Utility functions to compute thermodynamic quantities."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import dataclasses
import math
from functools import partial
from typing import TYPE_CHECKING, Any, Callable

from .linalg import dot, norm2

if TYPE_CHECKING:
    from ..state import State
    from ..system import System


@jax.jit
def _translational_ke_snapshot(state: State) -> jax.Array:
    return 0.5 * _member_mass_snapshot(state) * norm2(state.vel)


def _map_snapshots(
    fn: Callable[..., Any], state: State, system: System | None = None
) -> Any:
    """Map a single-snapshot kernel over every leading state axis."""
    mapped = fn
    for _ in range(state.pos_c.ndim - 2):
        mapped = jax.vmap(mapped)
    return mapped(state) if system is None else mapped(state, system)


@partial(
    jax.named_call, name="thermal.compute_translational_kinetic_energy_per_particle"
)
def compute_translational_kinetic_energy_per_particle(state: State) -> jax.Array:
    r"""Compute the translational kinetic energy per particle.

    .. math::
        E_{trans} = \frac{1}{2} m |v|^2

    Notes
    -----
    - The function divides the energy of clump members by the number of
      spheres in the clump.

    Parameters
    ----------
    state : State
        The current state of the system containing particle masses and velocities.

    Returns
    -------
    jax.Array
        Energy with shape ``(..., N)``. Every leading batch or trajectory axis
        is preserved; the last axis is always the particle axis.

    """
    return _map_snapshots(_translational_ke_snapshot, state)


@jax.jit
def _rotational_ke_snapshot(state: State) -> jax.Array:
    if state.only_spheres:
        return 0.5 * dot(state.ang_vel, state.inertia * state.ang_vel)
    count = jnp.bincount(state.clump_id, length=state.N)[state.clump_id]
    if state.dim == 2:
        w_body = state.ang_vel
    else:
        w_body = state.q.rotate_back(state.q, state.ang_vel)
    return 0.5 * dot(w_body, state.inertia * w_body) / count


@partial(jax.named_call, name="thermal.compute_rotational_kinetic_energy_per_particle")
def compute_rotational_kinetic_energy_per_particle(state: State) -> jax.Array:
    r"""Compute the rotational kinetic energy per particle.

    .. math::
        E_{rot} = \frac{1}{2} \vec{\omega}^T I \vec{\omega}

    Notes
    -----
    - The function divides the energy of clump members by the number of
      spheres in the clump.

    Parameters
    ----------
    state : State
        The current state of the system containing inertia, orientation, and angular velocity.

    Returns
    -------
    jax.Array
        Energy with shape ``(..., N)``. Leading batch and trajectory axes are
        preserved.

    """
    return _map_snapshots(_rotational_ke_snapshot, state)


@jax.jit
@partial(jax.named_call, name="thermal.compute_translational_kinetic_energy")
def compute_translational_kinetic_energy(state: State) -> jax.Array:
    r"""Compute the total translational kinetic energy of the system.

    .. math::
        E_{trans, total} = \sum_{i} \frac{1}{2} m_i |v_i|^2

    Parameters
    ----------
    state : State
        The current state of the system.

    Returns
    -------
    jax.Array
        The scalar sum of translational kinetic energy across all particles.

    """
    return jnp.sum(compute_translational_kinetic_energy_per_particle(state), axis=-1)


@jax.jit
@partial(jax.named_call, name="thermal.compute_rotational_kinetic_energy")
def compute_rotational_kinetic_energy(state: State) -> jax.Array:
    r"""Compute the total rotational kinetic energy of the system.

    .. math::
        E_{rot, total} = \sum_{i} \frac{1}{2} \vec{\omega}_i^T I_i \vec{\omega}_i

    Parameters
    ----------
    state : State
        The current state of the system.

    Returns
    -------
    jax.Array
        The scalar sum of rotational kinetic energy across all particles.

    """
    return jnp.sum(compute_rotational_kinetic_energy_per_particle(state), axis=-1)


@jax.jit(inline=True)
def _potential_energy_snapshot(state: State, system: System) -> jax.Array:
    pe_force_manager = system.force_manager.compute_potential_energy(state, system)
    _, _, pe_collider = system.collider.compute_potential_energy(state, system)
    return pe_force_manager + pe_collider


@partial(jax.named_call, name="thermal.compute_potential_energy")
def compute_potential_energy(state: State, system: System) -> jax.Array:
    r"""Compute the total potential energy of the system.
    The function sums the potential energy from the force models in the
    collider. It also sums the gravity and force functions in the force
    manager that have a potential energy.

    .. math::
        E_{pot, total} = \sum_{i} U(r_i)

    Parameters
    ----------
    state : State
        The current state of the system.
    system : System
        The system definition containing the collider.

    Returns
    -------
    jax.Array
        Potential energy for each snapshot. The result is scalar for an
        unbatched state and has the state's leading shape for stacked states;
        the system must have matching leading axes.

    """
    if system.dt.ndim != state.pos_c.ndim - 2:
        raise ValueError("State and system leading axes must match.")
    return _map_snapshots(_potential_energy_snapshot, state, system)


@jax.jit
@partial(jax.named_call, name="thermal.compute_energy")
def compute_energy(state: State, system: System) -> jax.Array:
    """Compute the total mechanical energy of the system.

    .. math::
        E_{total} = E_{pot, total} + E_{trans, total} + E_{rot, total}

    Parameters
    ----------
    state : State
        The current state of the system.
    system : System
        The system definition containing physics parameters and colliders.

    Returns
    -------
    jax.Array
        The total energy (scalar) of the system.

    """
    Pe = compute_potential_energy(state, system)
    Ke_t = compute_translational_kinetic_energy(state)
    Ke_r = compute_rotational_kinetic_energy(state)
    return Pe + Ke_t + Ke_r


def _free_bodies_snapshot(state: State) -> tuple[jax.Array, jax.Array]:
    """Per-sphere mask of free bodies and the number of free bodies.

    A rigid body is free only when none of its members is fixed.
    """
    if state.only_spheres:
        free = ~state.fixed
        return free, jnp.sum(free)
    counts = jnp.bincount(state.clump_id, length=state.N)
    fixed_counts = jnp.bincount(
        state.clump_id, weights=state.fixed.astype(int), length=state.N
    )
    free_body = (counts > 0) & (fixed_counts == 0)
    return free_body[state.clump_id], jnp.sum(free_body)


def _member_mass_snapshot(state: State) -> jax.Array:
    """Body mass shared equally among its member spheres."""
    if state.only_spheres:
        return state.mass
    return state.mass / jnp.bincount(state.clump_id, length=state.N)[state.clump_id]


def _count_dynamic_dofs_snapshot(
    state: State, can_rotate: bool, subtract_drift: bool
) -> tuple[jax.Array, jax.Array, jax.Array]:
    _, free_count = _free_bodies_snapshot(state)
    n_dof_v = (free_count - (subtract_drift & (free_count > 0))) * state.vel.shape[-1]
    n_dof_w = free_count * state.ang_vel.shape[-1] * can_rotate
    n_dof = n_dof_v + n_dof_w
    return n_dof, n_dof_v, n_dof_w


def count_dynamic_dofs(
    state: State, can_rotate: bool = True, subtract_drift: bool = False
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Count the number of degrees of freedom for the dynamics.

    Parameters
    ----------
    state : State
        Current simulation state.
    can_rotate : bool
        Whether to include rigid body rotations.
    subtract_drift : bool
        If True, do not count the center-of-mass translation as a degree
        of freedom (usually only relevant for small systems).

    Returns
    -------
    tuple[jax.Array, jax.Array, jax.Array]
        Total, translational, and rotational counts. Each is scalar for one
        snapshot and has the leading state shape for stacked snapshots.
    """
    kernel = partial(
        _count_dynamic_dofs_snapshot,
        can_rotate=can_rotate,
        subtract_drift=subtract_drift,
    )
    return _map_snapshots(kernel, state)


def _prng_key(seed: int | jax.Array) -> jax.Array:
    """Accept an integer seed or an existing PRNG key."""
    if isinstance(seed, jax.Array) and (
        jnp.issubdtype(seed.dtype, jax.dtypes.prng_key) or seed.shape == (2,)
    ):
        return seed
    return jax.random.PRNGKey(seed)


def _random_velocities_snapshot(
    state: State, key: jax.Array, can_rotate: bool
) -> tuple[jax.Array, jax.Array]:
    """Draw Maxwell-Boltzmann velocities at unit ``k_B T`` for one snapshot.

    Each free body gets translational velocity components with variance
    ``1 / mass`` and body-frame angular velocity components with variance
    ``1 / inertia``, so every degree of freedom carries the same mean energy.
    Members of a rigid body share one draw. Fixed bodies keep their velocities.
    """
    v_key, w_key = jax.random.split(key)
    free, _ = _free_bodies_snapshot(state)
    free = free[:, None]

    def inverse_sqrt(x: jax.Array) -> jax.Array:
        return jnp.where(x > 0, 1.0 / jnp.sqrt(jnp.where(x > 0, x, 1.0)), 0.0)

    draw = jax.random.normal(v_key, state.vel.shape, dtype=state.vel.dtype)
    vel = draw[state.clump_id] * inverse_sqrt(state.mass)[:, None]
    vel = jnp.where(free, vel, state.vel)
    if not can_rotate:
        return vel, state.ang_vel
    draw = jax.random.normal(w_key, state.ang_vel.shape, dtype=state.ang_vel.dtype)
    ang_vel = draw[state.clump_id] * inverse_sqrt(state.inertia)  # body frame
    if state.dim == 3:
        ang_vel = state.q.rotate(state.q, ang_vel)
    return vel, jnp.where(free, ang_vel, state.ang_vel)


def _host_value(value: Any) -> Any:
    """NumPy value of a concrete argument, or ``None`` for a traced one.

    A value check reads this. A traced argument has no value and gets no
    check, so that ``jax.jit`` and ``jax.vmap`` work. Inside ``jax.jit`` a
    comparison of a concrete JAX array is traced too: the NumPy value is not.
    """
    return None if isinstance(value, jax.core.Tracer) else np.asarray(value)


def _validate_k_B(k_B: Any) -> None:
    """Reject a concrete Boltzmann constant that is not finite and positive."""
    number = _host_value(k_B)
    if number is not None and (not math.isfinite(number) or number <= 0):
        raise ValueError("`k_B` must be finite and positive.")


def compute_temperature(
    state: State,
    can_rotate: bool = True,
    subtract_drift: bool = False,
    k_B: float | jax.Array = 1.0,
) -> jax.Array:
    """Compute the temperature ``2 KE / (k_B n_dof)`` of the free bodies.

    Velocities are used as given; no drift is removed from them.

    Parameters
    ----------
    state : State
        Current simulation state. Leading batch and trajectory axes are
        preserved in the result.
    can_rotate : bool, optional
        Whether to include rigid body rotations.
    subtract_drift : bool, optional
        If True, do not count the center-of-mass translation as a degree of
        freedom. Use this when the total momentum is constrained to zero.
        The kinetic energy itself is unchanged.
    k_B : float or jax.Array, optional
        Boltzmann constant (default is 1.0).

    Raises
    ------
    ValueError
        If `k_B` is not finite and positive. A traced `k_B` (under
        ``jax.jit`` or ``jax.vmap``) is not checked.

    Notes
    -----
    `can_rotate` is a Python boolean that selects the code path: it cannot be
    a traced value.

    """
    _validate_k_B(k_B)
    n_dof, _, _ = count_dynamic_dofs(state, can_rotate, subtract_drift)
    free, _ = _map_snapshots(_free_bodies_snapshot, state)
    ke = jnp.sum(
        compute_translational_kinetic_energy_per_particle(state) * free, axis=-1
    )
    if can_rotate:
        ke += jnp.sum(
            compute_rotational_kinetic_energy_per_particle(state) * free, axis=-1
        )
    safe_dof = jnp.where(n_dof > 0, n_dof, 1)
    return jnp.where(n_dof > 0, 2 * ke / (k_B * safe_dof), 0.0)


def _validate_temperature(target_temperature: Any, k_B: Any) -> None:
    """Reject invalid thermal setup before changing velocities.

    A traced value is not checked.
    """
    target = _host_value(target_temperature)
    if target is not None and (not math.isfinite(target) or target < 0):
        raise ValueError("`target_temperature` must be finite and nonnegative.")
    _validate_k_B(k_B)


def set_temperature(
    state: State,
    target_temperature: float | jax.Array,
    can_rotate: bool = True,
    subtract_drift: bool = False,
    seed: int | jax.Array = 0,
    k_B: float | jax.Array = 1.0,
) -> State:
    """Draw Maxwell-Boltzmann velocities at exactly the desired temperature.

    Velocity components of each free body have variance proportional to
    ``1 / mass`` and body-frame angular velocity components to ``1 / inertia``.
    The sample is then rescaled so its temperature equals the target. Fixed
    bodies keep their velocities. Stacked states receive independent draws
    for every snapshot.

    Parameters
    ----------
    state : State
        Current simulation state, with any leading batch or trajectory axes.
    target_temperature : float or jax.Array
        Desired target temperature.
    can_rotate : bool, optional
        Whether to thermalize rigid body rotations. Angular velocities are
        left unchanged otherwise.
    subtract_drift : bool, optional
        If True, remove the center-of-mass velocity of the free bodies and do
        not count it as a degree of freedom.
    seed : int | jax.Array, optional
        Integer seed or PRNG key.
    k_B : float or jax.Array, optional
        Boltzmann constant (default is 1.0).

    Raises
    ------
    ValueError
        If `target_temperature` is negative or not finite, or `k_B` is not
        finite and positive. A traced value (under ``jax.jit`` or
        ``jax.vmap``) is not checked.

    Notes
    -----
    `can_rotate` and `subtract_drift` are Python booleans that select the
    code path: they cannot be traced values.

    """
    _validate_temperature(target_temperature, k_B)
    key = _prng_key(seed)
    lead = state.pos_c.shape[:-2]
    draw = partial(_random_velocities_snapshot, can_rotate=can_rotate)
    if lead:
        keys = jax.random.split(key, math.prod(lead))
        keys = keys.reshape(*lead, *keys.shape[1:])
        for _ in lead:
            draw = jax.vmap(draw)
        vel, ang_vel = draw(state, keys)
    else:
        vel, ang_vel = draw(state, key)
    state = dataclasses.replace(state, vel=vel, ang_vel=ang_vel)
    return scale_to_temperature(
        state, target_temperature, can_rotate, subtract_drift, k_B
    )


@jax.jit(inline=True)
def _temperature_scale(temperature: jax.Array, target: jax.Array | float) -> jax.Array:
    """Multiplicative scale with finite zero-target and zero-energy derivatives."""
    active = (temperature > 0.0) & (target > 0.0)
    safe_temperature = jnp.where(active, temperature, 1.0)
    safe_target = jnp.where(active, target, 1.0)
    scale = jnp.sqrt(safe_target) / jnp.sqrt(safe_temperature)
    return jnp.where(target > 0.0, scale, 0.0)


def scale_to_temperature(
    state: State,
    target_temperature: float | jax.Array,
    can_rotate: bool = True,
    subtract_drift: bool = False,
    k_B: float | jax.Array = 1.0,
) -> State:
    """Scale the velocities of the free bodies to a desired temperature.

    Parameters
    ----------
    state : State
        Current simulation state. Each snapshot of a stacked state is scaled
        independently.
    target_temperature : float or jax.Array
        Desired target temperature.
    can_rotate : bool, optional
        Whether rotations count toward the temperature. Angular velocities
        are left unchanged otherwise.
    subtract_drift : bool, optional
        If True, remove the center-of-mass velocity of the free bodies and do
        not count it as a degree of freedom.
    k_B : float or jax.Array, optional
        Boltzmann's constant (default is 1.0).

    Raises
    ------
    ValueError
        If `target_temperature` is negative or not finite, or `k_B` is not
        finite and positive. A traced value (under ``jax.jit`` or
        ``jax.vmap``) is not checked.

    Notes
    -----
    `can_rotate` and `subtract_drift` are Python booleans that select the
    code path: they cannot be traced values.

    """
    _validate_temperature(target_temperature, k_B)
    free, _ = _map_snapshots(_free_bodies_snapshot, state)
    if subtract_drift:
        free_mass = _map_snapshots(_member_mass_snapshot, state) * free
        total_free_mass = jnp.sum(free_mass, axis=-1, keepdims=True)
        # Guard only the all-fixed (zero total mass) case; clamping to 1.0
        # would silently corrupt the drift for total masses < 1.
        safe_total_free_mass = jnp.where(total_free_mass == 0, 1.0, total_free_mass)
        v_drift = (
            jnp.sum(state.vel * free_mass[..., None], axis=-2, keepdims=True)
            / safe_total_free_mass[..., None]
        )
        vel = state.vel - v_drift * free[..., None]
    else:
        vel = state.vel

    temperature = compute_temperature(
        dataclasses.replace(state, vel=vel), can_rotate, subtract_drift, k_B
    )
    scale = _temperature_scale(temperature, target_temperature)[..., None, None]
    vel = jnp.where(free[..., None], vel * scale, state.vel)
    # Angular velocities are scaled only when rotations participate in the
    # temperature; otherwise they are left untouched.
    ang_vel = jnp.where(
        free[..., None] & jnp.asarray(can_rotate),
        state.ang_vel * scale,
        state.ang_vel,
    )
    # A new state: the one of the caller keeps its velocities.
    return dataclasses.replace(state, vel=vel, ang_vel=ang_vel)
