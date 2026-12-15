# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Langevin dynamics at constant pressure: ensemble, pressure control, body scaling."""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

import jaxdem as jd
from jaxdem.utils import contacts as contact
from jaxdem.utils import thermal


def _materials():
    return jd.MaterialTable.from_materials(
        [jd.Material.create("elastic", young=1.0, poisson=0.5, density=1.0)],
        matcher=jd.MaterialMatchmaker.create("harmonic"),
    )


def _system(state, box, *, dt, collider="", collider_kw=None, rotate=False, **npt):
    return jd.System.create(
        state=state,
        dt=dt,
        linear_integrator_type="langevin_npt",
        linear_integrator_kw=npt,
        **({} if rotate else {"rotation_integrator_type": None}),
        domain_type="periodic",
        domain_kw={"box_size": jnp.asarray(box, dtype=float)},
        collider_type=collider,
        collider_kw=collider_kw or {},
        mat_table=_materials(),
        key=jax.random.PRNGKey(5),
    )


def _instantaneous(state, system):
    """Volume, kinetic energy and the integrator's contact virial of one frame."""
    kinetic = jnp.sum(thermal.compute_translational_kinetic_energy(state))
    volume = jnp.prod(system.domain.box_size)
    return volume, kinetic, system.linear_integrator.virial


def test_ideal_gas_samples_the_isobaric_volume_distribution():
    """Without interactions P(V) ~ V^N exp(-P0 V / kT), so <V> = (N + 1) kT / P0."""
    n, kT, target = 8, 1.0, 1.0
    rng = np.random.default_rng(0)
    side = np.sqrt((n + 1) * kT / target)
    state = jd.State.create(
        pos=jnp.asarray(rng.uniform(0, side, (n, 2))),
        rad=jnp.full(n, 0.1),
        mass=jnp.ones(n),
    )
    state = thermal.set_temperature(state, kT, can_rotate=False, seed=1)
    system = _system(
        state,
        [side, side],
        dt=2e-3,
        temperature=kT,
        pressure=target,
        gamma=2.0,
        tau_p=1.0,
        compressibility=1.0,
    )
    state, system = jd.System.initialize(state, system)

    state, system = system.step(state, system, n=20_000)
    _, _, (volume, _, virial) = system.trajectory_rollout(
        state, system, n=10_000, stride=100, save_fn=_instantaneous
    )

    mean = (n + 1) * kT / target
    np.testing.assert_array_equal(virial, 0.0)
    assert abs(float(jnp.mean(volume)) - mean) < 0.4
    assert float(jnp.var(volume)) == pytest.approx(mean * kT / target, rel=0.25)


@pytest.mark.parametrize("collider", ["NeighborList", "CellList"])
def test_soft_spheres_hold_the_target_pressure_and_temperature(collider):
    n, kT, target = 64, 2e-3, 3e-2
    rng = np.random.default_rng(2)
    rad = np.where(np.arange(n) % 2 == 0, 0.5, 0.7)
    side = np.sqrt(np.sum(np.pi * rad**2) / 0.9)
    state = jd.State.create(
        pos=jnp.asarray(rng.uniform(0, side, (n, 2))),
        rad=jnp.asarray(rad),
        mass=jnp.ones(n),
    )
    options = {"state": state}
    if collider == "NeighborList":
        options.update(
            cutoff=1.4, skin=0.3, max_neighbors=48, secondary_collider_type="naive"
        )
    system = _system(
        state,
        [side, side],
        dt=2e-2,
        collider=collider,
        collider_kw=options,
        temperature=kT,
        pressure=target,
        gamma=1.0,
        tau_p=1.0,
        compressibility=1.0,
    )
    state, system = jd.System.initialize(state, system)
    start_volume = float(jnp.prod(system.domain.box_size))

    state, system = system.step(state, system, n=30_000)
    state, system, (volume, kinetic, virial) = system.trajectory_rollout(
        state, system, n=2_000, stride=25, save_fn=_instantaneous
    )

    assert not bool(system.search_overflow)
    pressure = (2.0 * kinetic + virial) / (2 * volume)
    assert float(jnp.mean(pressure)) == pytest.approx(target, rel=0.03)
    assert float(jnp.mean(kinetic)) / n == pytest.approx(kT, rel=0.1)
    assert abs(float(jnp.mean(volume)) / start_volume - 1.0) > 1e-3
    # The stored virial is the contact virial of the final configuration.
    _, _, contact_pressure = contact.compute_contact_pressure(state, system)
    np.testing.assert_allclose(
        system.linear_integrator.virial / (2 * volume[-1]), contact_pressure, rtol=1e-9
    )


def test_rigid_clumps_hold_the_target_pressure():
    from jaxdem.utils.particle_creation import create_ga_state, distribute_bodies

    kT, target = 1e-3, 2e-2
    state = create_ga_state(
        N=16,
        nv=3,
        dim=2,
        particle_radius=0.5,
        asperity_radius=0.3,
        core_type="phantom",
        n_samples=256,
        mesh_type="fibonacci",
        seed=7,
    )
    state, box = distribute_bodies(state, phi=0.5, seed=7)
    state = thermal.set_temperature(state, kT, can_rotate=True, seed=3)
    system = _system(
        state,
        box,
        dt=1e-2,
        collider="naive",
        rotate=True,
        temperature=kT,
        pressure=target,
        gamma=1.0,
        tau_p=1.0,
        compressibility=1.0,
    )
    state, system = jd.System.initialize(state, system)
    offsets = np.asarray(state.pos_p)

    state, system = system.step(state, system, n=30_000)
    state, system, (volume, kinetic, virial) = system.trajectory_rollout(
        state, system, n=2_000, stride=25, save_fn=_instantaneous
    )

    pressure = (2.0 * kinetic + virial) / (2 * volume)
    assert float(jnp.mean(pressure)) == pytest.approx(target, rel=0.05)
    np.testing.assert_array_equal(state.pos_p, offsets)
    _, _, contact_pressure = contact.compute_contact_pressure(state, system)
    np.testing.assert_allclose(
        system.linear_integrator.virial / (2 * volume[-1]), contact_pressure, rtol=1e-9
    )


@pytest.mark.parametrize("grouped", [False, True])
def test_one_step_rescales_body_positions_and_velocities(grouped):
    """With no forces, friction or noise the barostat acts on a free drift."""
    n, dt, target, rate = 6, 1e-2, 0.7, 2.0
    rng = np.random.default_rng(4)
    box = np.array([5.0, 4.0])
    state = jd.State.create(
        pos=jnp.asarray(rng.uniform(1.0, 3.0, (n, 2))),
        rad=jnp.full(n, 0.1),
        mass=jnp.asarray(rng.uniform(1.0, 3.0, n)),
        vel=jnp.asarray(rng.normal(size=(n, 2))),
    )
    labels = np.array([0, 0, 0, 3, 3, 5])
    system = _system(
        state,
        box,
        dt=dt,
        temperature=0.0,
        pressure=target,
        gamma=0.0,
        tau_p=1.0,
        compressibility=rate,
        **({"group_id": jnp.asarray(labels)} if grouped else {}),
    )
    state, system = jd.System.initialize(state, system)
    drifted = np.asarray(state.pos_c + dt * state.vel)
    mass, vel = np.asarray(state.mass), np.asarray(state.vel)

    after, after_system = system.step(state, system, n=1)

    if grouped:
        body = np.unique(labels, return_inverse=True)[1]
        count = np.bincount(body)[body][:, None]
        body_mass = np.bincount(body, weights=mass)[body][:, None]
        reference = (
            np.stack(
                [np.bincount(body, weights=drifted[:, d]) for d in range(2)], axis=1
            )[body]
            / count
        )
        body_vel = (
            np.stack(
                [np.bincount(body, weights=mass * vel[:, d]) for d in range(2)], axis=1
            )[body]
            / body_mass
        )
        kinetic = 0.5 * np.sum(body_mass / count * body_vel**2)
    else:
        reference, body_vel = drifted, vel
        kinetic = 0.5 * np.sum(mass[:, None] * vel**2)
    volume = np.prod(box)
    strain = -rate * (target - 2.0 * kinetic / (2 * volume)) * dt
    scale = np.exp(strain / 2)

    np.testing.assert_allclose(after_system.domain.box_size, box * scale, rtol=1e-12)
    np.testing.assert_allclose(
        after.pos_c, drifted + (reference - 0.0) * (scale - 1.0), rtol=1e-12
    )
    np.testing.assert_allclose(
        after.vel, vel + (1.0 / scale - 1.0) * body_vel, rtol=1e-12
    )


def test_a_free_domain_is_refused():
    state = jd.State.create(pos=jnp.zeros((2, 2)), rad=jnp.full(2, 0.1))
    system = jd.System.create(
        state=state,
        linear_integrator_type="langevin_npt",
        rotation_integrator_type=None,
        domain_type="free",
        collider_type="",
        mat_table=_materials(),
    )
    with pytest.raises(ValueError, match="periodic"):
        jd.System.initialize(state, system)
    with pytest.raises(ValueError, match="periodic"):
        system.step(state, system, n=1)
