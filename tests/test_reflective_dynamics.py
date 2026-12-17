# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Known collision times, restitution and rigid-body wall impulses."""

import jax
import jax.numpy as jnp

import numpy as np
import pytest

import jaxdem as jd
from jaxdem.domains._toc import verlet_collision_fraction


@pytest.mark.parametrize("x64", [False, True])
def test_collision_fraction_is_independent_of_length_units(x64):
    with jax.enable_x64(x64):
        scale = jnp.array([1e-30, 1e-12, 1.0, 1e12, 1e30])[:, None]
        # Constant speed, accelerating toward a wall, and initially receding.
        velocity = scale * jnp.array([-1.0, -2.0, -3.0])
        acceleration = scale * jnp.array([0.0, -1.0, -4.0])
        penetration = scale * jnp.array([0.5, 0.875, 0.625])
        result = jax.jit(verlet_collision_fraction)(
            velocity, acceleration, penetration, jnp.ones_like(velocity), jnp.array(1.0)
        )
        np.testing.assert_allclose(
            result, np.broadcast_to([0.5, 0.5, 0.75], result.shape), rtol=2e-6
        )

        # Inactive coordinates and the zero discriminant must not poison AD.
        def solve(values):
            return verlet_collision_fraction(*values, jnp.array(1.0), jnp.array(1.0))

        for values in ([0.0, 0.0, 0.0], [-1.0, 0.0, 0.5], [0.0, -2.0, 0.0]):
            assert np.isfinite(jax.jacrev(solve)(jnp.asarray(values))).all()
        derivatives = jax.vmap(jax.jacrev(solve))(scale * jnp.array([-1.0, 0.0, 0.5]))
        np.testing.assert_allclose(
            derivatives * scale,
            np.broadcast_to([-0.5, 0.125, -1.0], derivatives.shape),
            rtol=3e-6,
        )


@pytest.mark.parametrize("domain", ["reflect", "reflectsphere"])
@pytest.mark.parametrize("restitution", [0.5, 1.0])
def test_wall_collision_uses_remaining_step_time(domain, restitution):
    scale = 1e-12
    state = jd.State.create(
        pos=jnp.array([[0.6, 1.0]]) * scale,
        rad=jnp.array([0.1]) * scale,
        vel=jnp.array([[-1.0, 0.0]]) * scale,
    )
    system = jd.System.create(
        state=state,
        dt=1.0,
        collider_type="",
        rotation_integrator_type="",
        domain_type=domain,
        domain_kw={
            "box_size": jnp.array([2.0, 2.0]) * scale,
            "restitution_coefficient": restitution,
        },
    )
    # Reflection corrects the preceding drift at the start of the next step.
    advanced, _ = jd.System.step(state, system, n=2)
    np.testing.assert_allclose(advanced.vel / scale, [[restitution, 0]], atol=1e-7)
    np.testing.assert_allclose(
        advanced.pos / scale, [[0.1 + 1.5 * restitution, 1.0]], atol=1e-7
    )


@pytest.mark.parametrize("restitution", [0.5, 1.0])
def test_rigid_wall_impulse_transfers_translation_into_rotation(restitution):
    state = jd.State.create(
        pos=jnp.array([[0.0, 1.0], [0.0, 1.0]]),
        pos_p=jnp.array([[-0.1, 0.5], [0.1, -0.5]]),
        clump_id=jnp.zeros(2, dtype=int),
        mass=jnp.full(2, 2.0),
        inertia=jnp.full((2, 1), 0.5),
        vel=jnp.array([[-1.0, 0.0], [-1.0, 0.0]]),
        rad=jnp.full(2, 0.1),
    )
    system = jd.System.create(
        state=state,
        dt=0.4,
        collider_type="",
        domain_type="reflect",
        domain_kw={
            "box_size": jnp.array([4.0, 4.0]),
            "restitution_coefficient": restitution,
        },
    )
    reflected, _ = system.domain.apply(state, system)
    impulse = 1 + restitution  # 1/m + r_y^2/I = 1.
    vx, omega = -1 + impulse / 2, -impulse
    np.testing.assert_allclose(reflected.vel, [[vx, 0], [vx, 0]], atol=1e-7)
    np.testing.assert_allclose(reflected.ang_vel, [[omega], [omega]], atol=1e-7)
    np.testing.assert_allclose(vx - 0.5 * omega, restitution)
    kinetic = vx**2 + 0.25 * omega**2
    np.testing.assert_allclose(kinetic, 1 - 0.5 * (1 - restitution**2))


@pytest.mark.parametrize("domain", ["reflect", "reflectsphere"])
@pytest.mark.parametrize("with_clump", [False, True])
def test_corner_collision_uses_one_collision_time_per_wall(domain, with_clump):
    if with_clump and domain == "reflectsphere":
        pytest.skip("reflectsphere supports sphere-only states")
    # A sphere under constant acceleration crosses two walls in one step.
    # Each wall is an independent 1D bounce: the sphere reaches the wall at
    # 0.1 with velocity v_wall, then moves for the remaining time tau.
    restitution, wall = 0.5, 0.1
    v_wall = np.array([-1.0, -2.0])
    tau = np.array([0.75, 0.25])
    acc = np.array([-0.4, 0.8])
    pos = wall + v_wall * tau + 0.5 * acc * tau**2
    vel = v_wall + acc * tau
    expected_pos = wall - restitution * v_wall * tau + 0.5 * acc * tau**2
    expected_vel = -restitution * v_wall + acc * tau
    if with_clump:
        # A clump far from the walls sends the sphere through the clump branch.
        state = jd.State.create(
            pos=jnp.array([pos, [2.0, 2.0], [2.0, 2.0]]),
            pos_p=jnp.array([[0.0, 0.0], [-0.2, 0.0], [0.2, 0.0]]),
            clump_id=jnp.array([0, 1, 1]),
            vel=jnp.array([vel, [0.0, 0.0], [0.0, 0.0]]),
            rad=jnp.full(3, 0.1),
        )
    else:
        state = jd.State.create(
            pos=jnp.array([pos]), vel=jnp.array([vel]), rad=jnp.array([0.1])
        )
    state.force = state.force.at[0].set(state.mass[0] * acc)
    system = jd.System.create(
        state=state,
        dt=1.0,
        collider_type="",
        domain_type=domain,
        domain_kw={
            "box_size": jnp.array([4.0, 4.0]),
            "restitution_coefficient": restitution,
        },
    )
    reflected, _ = system.domain.apply(state, system)
    np.testing.assert_allclose(reflected.pos[0], expected_pos, atol=1e-6)
    np.testing.assert_allclose(reflected.vel[0], expected_vel, atol=1e-6)


def _kinetic(state, index=0):
    """Kinetic energy of the body of particle `index`."""
    spin = state.ang_vel
    if state.dim == 3:
        spin = state.q.rotate_back(state.q, spin)
    return float(
        0.5 * state.mass[index] * jnp.sum(state.vel[index] ** 2)
        + 0.5 * jnp.sum(state.inertia[index] * spin[index] ** 2)
    )


def _clump_of(points, rad):
    """A valid clump from sphere centers, with the mass properties of their union."""
    points = np.asarray(points, dtype=float)
    table = jd.MaterialTable.from_materials(
        [jd.Material.create("elastic", young=1e4, poisson=0.3, density=1.0)]
    )
    state = jd.State.add_clump(
        jd.State.create(dim=points.shape[1]),
        pos=jnp.asarray(points),
        rad=jnp.full(len(points), rad),
    )
    state = jd.utils.compute_clump_properties(state, table)
    state.validate(strict_clumps=True)
    return state


def _one_wall_call(state, vel, spin, box, restitution):
    """One call of the wall on a clump with the given velocity and spin."""
    state.vel = jnp.tile(jnp.asarray(vel), (state.N, 1))
    state.ang_vel = jnp.full((state.N, 1), spin)
    system = jd.System.create(
        state=state,
        dt=1e-2,
        domain_type="reflect",
        domain_kw={
            "box_size": jnp.asarray(box),
            "restitution_coefficient": restitution,
        },
    )
    start = _kinetic(state)
    state, _ = system.domain.apply(state, system)
    return state, start


@pytest.mark.parametrize("tilt", [0.5, 1.2])
def test_the_wall_stops_a_contact_at_the_orientation_after_its_bounce(tilt):
    """A weight presses a tilted pair on the floor: one bounce, then a stop.

    The lower sphere is past the floor for the whole step, so its bounce is at
    the start of the step, and the pair turns with its new spin for one `dt`.
    The weight still presses the sphere on the floor, and the wall stops it:
    its velocity along the wall normal is then zero. The lever of the sphere
    in that velocity is the lever after the turn. With the lever of before
    the turn, the stop left a velocity of 5e-3 for a speed of 2.
    """
    gravity, dt, e = 100.0, 1e-2, 0.25
    speed = 2.0 * gravity * dt
    with jax.enable_x64():
        low = np.array([1.0, 0.02])
        high = low + 0.8 * np.array([np.cos(tilt), np.sin(tilt)])
        state = _clump_of([low, high], 0.1)
        lever = np.asarray(state.pos[0] - state.pos_c[0])
        mass, inertia = float(state.mass[0]), float(state.inertia[0, 0])
        state.force = jnp.tile(jnp.asarray([0.0, -gravity * mass]), (state.N, 1))
        state, _ = _one_wall_call(state, [0.0, -speed], 0.0, [8.0, 8.0], e)
        # The bounce: the sphere meets the floor with its velocity of the
        # start of the step, and the impulse acts at the lever of the sphere.
        impulse = (1.0 + e) * (speed - gravity * dt)
        impulse /= 1.0 / mass + lever[0] ** 2 / inertia
        turn = lever[0] * impulse / inertia * dt
        assert abs(turn) > 5e-3
        lever_x = lever[0] * np.cos(turn) - lever[1] * np.sin(turn)
        normal = float(state.vel[0, 1]) + float(state.ang_vel[0, 0]) * lever_x
        # The library turns a body with a series. Its error is turn**5 / 960.
        np.testing.assert_allclose(normal, 0.0, atol=1e-10)
        assert float(state.vel[0, 1]) > -speed
