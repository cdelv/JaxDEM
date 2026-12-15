# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Relaxation at a target pressure for spheres, clumps, bonded bodies and friction."""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import optax
import pytest

import jaxdem as jd
from jaxdem.minimizers import TerminationReason, minimize
from jaxdem.utils import contacts as contact

TOL = 1e-9


def _materials():
    return jd.MaterialTable.from_materials(
        [jd.Material.create("elastic", young=1.0, poisson=0.5, density=1.0)],
        matcher=jd.MaterialMatchmaker.create("harmonic"),
    )


def _collider_options(state, collider, cutoff):
    if collider == "NeighborList":
        return {
            "state": state,
            "cutoff": cutoff,
            "skin": 0.3,
            "max_neighbors": 48,
            "secondary_collider_type": "naive",
        }
    return {} if collider == "naive" else {"state": state}


def _spheres(
    n=48,
    phi=0.9,
    dim=2,
    collider="naive",
    minimizer=jd.minimizers.fire,
    domain_type="periodic",
    domain_kw=None,
    mat_table=None,
    force_model=None,
):
    rng = np.random.default_rng(3)
    rad = np.where(np.arange(n) % 2 == 0, 0.5, 0.7)
    volume = np.sum(np.pi * rad**2 if dim == 2 else 4 / 3 * np.pi * rad**3)
    box = (volume / phi) ** (1 / dim)
    state = jd.State.create(
        pos=jnp.asarray(rng.uniform(0, box, (n, dim))),
        rad=jnp.asarray(rad),
        mass=jnp.ones(n),
    )
    system = jd.System.create(
        state=state,
        dt=0.05,
        minimizer=minimizer,
        minimizer_kw={"dt": 0.05},
        domain_type=domain_type,
        domain_kw={"box_size": jnp.full(dim, box), **(domain_kw or {})},
        collider_type=collider,
        collider_kw=_collider_options(state, collider, 1.4),
        mat_table=_materials() if mat_table is None else mat_table,
        **({} if force_model is None else {"force_model": force_model}),
    )
    return state, system


def _relax(state, system, target, **kw):
    return minimize(
        state,
        system,
        max_steps=40_000,
        force_tol=TOL,
        target_pressure=target,
        pressure_tol=TOL,
        **kw,
    )


def _check(result, target):
    """Converged, force balanced, and at the target by the public pressure."""
    assert bool(result.converged), TerminationReason(int(result.reason)).name
    assert float(result.info.force_max) <= TOL
    assert float(result.info.torque_max) <= TOL
    _, _, pressure = contact.compute_contact_pressure(result.state, result.system)
    np.testing.assert_allclose(pressure, target, atol=2 * TOL)


@pytest.mark.parametrize(
    "collider", ["naive", "NeighborList", "CellList", "MultiCellList"]
)
@pytest.mark.parametrize("factor", [0.5, 2.0])
def test_spheres_reach_target_pressure_from_either_side(collider, factor):
    state, system = _spheres(collider=collider)
    fixed = minimize(state, system, max_steps=20_000, force_tol=TOL)
    _, _, start = contact.compute_contact_pressure(fixed.state, fixed.system)
    target = factor * float(start)

    result = _relax(state, system, target)

    _check(result, target)
    box, old = result.system.domain.box_size, system.domain.box_size
    # Lower pressure needs a larger box; the box stays square.
    assert bool(jnp.all((box > old) if factor < 1 else (box < old)))
    np.testing.assert_allclose(box / old, box[0] / old[0], rtol=1e-12)


def test_fixed_volume_minimization_ignores_the_pressure_arguments():
    state, system = _spheres()
    plain = minimize(state, system, max_steps=500, force_tol=TOL)
    explicit = minimize(
        state,
        system,
        max_steps=500,
        force_tol=TOL,
        target_pressure=None,
        pressure_tol=1.0,
        box_mass=1.0,
    )
    for a, b in zip(jax.tree.leaves(plain), jax.tree.leaves(explicit), strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(plain.system.domain.box_size, system.domain.box_size)


def test_three_dimensional_spheres_reach_target_pressure():
    state, system = _spheres(n=64, phi=0.7, dim=3, collider="CellList")
    _check(_relax(state, system, 2e-2), 2e-2)


def test_shear_strain_is_kept_under_lees_edwards():
    state, system = _spheres(domain_type="leesedwards", domain_kw={"gamma": 0.1})
    result = _relax(state, system, 2e-2)
    _check(result, 2e-2)
    assert float(result.system.domain.gamma) == 0.1


@pytest.mark.parametrize("collider", ["naive", "NeighborList"])
def test_rigid_clumps_reach_target_pressure(collider):
    from jaxdem.utils.particle_creation import create_ga_state, distribute_bodies

    state = create_ga_state(
        N=12,
        nv=3,
        dim=2,
        particle_radius=0.5,
        asperity_radius=0.3,
        core_type="phantom",
        n_samples=256,
        mesh_type="fibonacci",
        seed=1,
    )
    state, box = distribute_bodies(state, phi=0.55, seed=1)
    system = jd.System.create(
        state=state,
        dt=0.05,
        minimizer=jd.minimizers.fire,
        minimizer_kw={"dt": 0.05},
        domain_type="periodic",
        domain_kw={"box_size": box},
        collider_type=collider,
        collider_kw=_collider_options(state, collider, 1.3),
        mat_table=_materials(),
    )
    shape = np.asarray(state.pos_p)

    result = _relax(state, system, 5e-3)

    _check(result, 5e-3)
    # Bodies translate and rotate; they are not deformed by the box change.
    np.testing.assert_allclose(
        np.linalg.norm(result.state.pos_p, axis=-1), np.linalg.norm(shape, axis=-1)
    )
    assert float(jnp.prod(result.system.domain.box_size)) < float(jnp.prod(box))


@pytest.mark.parametrize("collider", ["naive", "NeighborList"])
def test_bonded_bodies_reach_target_pressure(collider):
    rng = np.random.default_rng(5)
    n_bodies, nv, box = 7, 6, 4.2
    angle = 2 * np.pi * np.arange(nv) / nv
    ring = 0.5 * np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    centers = rng.uniform(0, box, (n_bodies, 2))
    pos = (centers[:, None] + ring).reshape(-1, 2)
    node = np.arange(n_bodies * nv).reshape(n_bodies, nv)
    following = np.roll(node, -1, axis=1)
    bond_id = np.stack((np.roll(node, 1, axis=1), following), axis=-1).reshape(-1, 2)
    state = jd.State.create(
        pos=jnp.asarray(pos),
        rad=jnp.full(len(pos), 0.3),
        mass=jnp.ones(len(pos)),
        bond_id=jnp.asarray(bond_id),
    )
    model = jd.BondedForceModel.create(
        "deformableparticlemodel",
        vertices=pos,
        elements=np.stack((node, following), axis=-1).reshape(-1, 2),
        elements_id=np.repeat(np.arange(n_bodies), nv),
        ec=np.full(n_bodies, 2.0),
        em=np.full(n_bodies * nv, 1.5),
        gamma=np.full(n_bodies * nv, 0.1),
    )
    system = jd.System.create(
        state=state,
        dt=0.02,
        minimizer=jd.minimizers.fire,
        minimizer_kw={"dt": 0.02},
        domain_type="periodic",
        domain_kw={"box_size": jnp.full(2, box)},
        collider_type=collider,
        collider_kw=(
            {"max_neighbors": 24, "cutoff": 0.6, "skin": 0.05}
            if collider == "NeighborList"
            else {}
        ),
        bonded_force_model=model,
        mat_table=_materials(),
    )

    result = _relax(state, system, 2e-2)

    _check(result, 2e-2)
    # The reported pressure is the body-level one, which bond forces do not enter.
    _, _, sphere_level = contact.compute_contact_pressure(
        result.state, result.system, group_id=jnp.arange(state.N)
    )
    assert abs(float(sphere_level) - 2e-2) > 1e-4


def test_frictional_spheres_reach_target_pressure_and_advance_history():
    table = jd.MaterialTable.from_materials(
        [
            jd.Material.create(
                "elasticfrict",
                density=1.0,
                young=1.0,
                poisson=0.0,
                e=1.0,
                mu=0.5,
                mu_r=0.0,
            )
        ]
    )
    state, system = _spheres(
        collider="NeighborList",
        mat_table=table,
        force_model=jd.forces.CundallStrackForce(),
    )
    state, system = jd.System.initialize(state, system)

    result = _relax(state, system, 2e-2)

    _check(result, 2e-2)
    assert float(jnp.max(jnp.abs(result.system.collider.history))) > 0


@pytest.mark.parametrize(
    "minimizer,options",
    [
        (jd.minimizers.fire, {"dt": 0.05}),
        (jd.minimizers.damped_newtonian, {"dt": 0.05}),
        (jd.minimizers.conjugate_gradient, {}),
        (optax.lbfgs, {}),
    ],
    ids=["fire", "damped_newtonian", "conjugate_gradient", "lbfgs"],
)
@pytest.mark.parametrize("collider", ["NeighborList", "CellList"])
def test_every_optimizer_reaches_the_same_pressure(minimizer, options, collider):
    state, base = _spheres(collider=collider)
    system = jd.System.create(
        state=state,
        dt=0.05,
        minimizer=minimizer,
        minimizer_kw=options,
        domain_type="periodic",
        domain_kw={"box_size": base.domain.box_size},
        collider_type=collider,
        collider_kw=_collider_options(state, collider, 1.4),
        mat_table=_materials(),
    )
    _check(_relax(state, system, 4e-2), 4e-2)


def test_line_search_optimizer_relaxes_clumps():
    from jaxdem.utils.particle_creation import create_ga_state, distribute_bodies

    state = create_ga_state(
        N=10,
        nv=3,
        dim=2,
        particle_radius=0.5,
        asperity_radius=0.3,
        core_type="phantom",
        n_samples=256,
        mesh_type="fibonacci",
        seed=2,
    )
    state, box = distribute_bodies(state, phi=0.55, seed=2)
    system = jd.System.create(
        state=state,
        minimizer=optax.lbfgs,
        domain_type="periodic",
        domain_kw={"box_size": box},
        collider_type="naive",
        mat_table=_materials(),
    )
    _check(_relax(state, system, 5e-3), 5e-3)


def test_box_mass_changes_the_path_not_the_target():
    state, system = _spheres()
    _check(_relax(state, system, 3e-2, box_mass=200.0), 3e-2)


def test_unsupported_configurations_are_refused():
    state, system = _spheres()
    free = jd.System.create(
        state=state,
        minimizer=jd.minimizers.fire,
        minimizer_kw={"dt": 0.05},
        mat_table=_materials(),
    )
    with pytest.raises(ValueError, match="periodic domain"):
        minimize(state, free, target_pressure=0.01)

    custom = jd.System.create(
        state=state,
        minimizer=jd.minimizers.fire,
        minimizer_kw={"dt": 0.05},
        domain_type="periodic",
        domain_kw={"box_size": system.domain.box_size},
        mat_table=_materials(),
        target_fn=lambda s, y: jnp.sum(s.pos_c**2),
    )
    with pytest.raises(ValueError, match="target_fn"):
        minimize(state, custom, target_pressure=0.01)


def test_system_method_forwards_the_target_pressure():
    state, system = _spheres()
    result = system.minimize(
        state,
        system,
        max_steps=40_000,
        force_tol=TOL,
        target_pressure=3e-2,
        pressure_tol=TOL,
    )
    _check(result, 3e-2)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize(
    "collider", ["naive", "NeighborList", "CellList", "MultiCellList"]
)
def test_one_pass_matches_separate_force_and_stress_evaluations(dim, collider):
    """The virial summed in the force pass equals the sum over collected contacts."""
    from jaxdem.utils.particle_creation import create_ga_state, distribute_bodies

    state = create_ga_state(
        N=10,
        nv=3 if dim == 2 else 4,
        dim=dim,
        particle_radius=0.5,
        asperity_radius=0.3,
        core_type="phantom",
        n_samples=256,
        mesh_type="fibonacci",
        seed=4,
    )
    state, box = distribute_bodies(state, phi=0.3, seed=4)
    system = jd.System.create(
        state=state,
        domain_type="periodic",
        domain_kw={"box_size": box},
        collider_type=collider,
        collider_kw=_collider_options(state, collider, 1.3),
        mat_table=_materials(),
    )
    # Shrink the box until the clumps overlap.
    packed = 4.0 * jd.utils.compute_packing_fraction(state, system)
    state, system = jd.utils.scale_to_packing_fraction(state, system, packed)
    state, system = jd.System.initialize(state, system)
    expected, system = system.collider.compute_force(
        state, system, advance_history=False, quasistatic=True
    )
    _, _, contacts = contact.get_contacts(state, system)
    _, _, stress = contact.compute_contact_stress_tensor(
        state, system, contacts=contacts
    )
    assert float(jnp.max(jnp.abs(expected.force))) > 0

    evaluated, _, virial = jax.jit(
        lambda st, sy: contact.compute_forces_and_virial(
            st, sy, advance_history=False, quasistatic=True
        )
    )(state, system)

    np.testing.assert_allclose(evaluated.force, expected.force, atol=1e-12)
    np.testing.assert_allclose(evaluated.torque, expected.torque, atol=1e-12)
    assert evaluated.torque.shape == state.torque.shape
    np.testing.assert_allclose(
        virial / jnp.prod(system.domain.box_size), stress, rtol=1e-9, atol=1e-12
    )


def _thermal_clumps(collider, frictional=False):
    """Overlapping clumps with nonzero velocities, optionally with sliding friction."""
    from jaxdem.utils.particle_creation import create_ga_state, distribute_bodies

    state = create_ga_state(
        N=12,
        nv=3,
        dim=2,
        particle_radius=0.5,
        asperity_radius=0.3,
        core_type="phantom",
        n_samples=256,
        mesh_type="fibonacci",
        seed=7,
    )
    state, box = distribute_bodies(state, phi=0.3, seed=7)
    system = jd.System.create(
        state=state,
        dt=1e-3,
        domain_type="periodic",
        domain_kw={"box_size": box},
        collider_type=collider,
        collider_kw=_collider_options(state, collider, 1.3),
        **(
            {
                "force_model": jd.forces.CundallStrackForce(),
                "mat_table": jd.MaterialTable.from_materials(
                    [
                        jd.Material.create(
                            "elasticfrict",
                            density=1.0,
                            young=1.0,
                            poisson=0.0,
                            e=0.8,
                            mu=0.5,
                            mu_r=0.0,
                        )
                    ]
                ),
            }
            if frictional
            else {"mat_table": _materials()}
        ),
    )
    packed = 4.0 * jd.utils.compute_packing_fraction(state, system)
    state, system = jd.utils.scale_to_packing_fraction(state, system, packed)
    state = jd.utils.thermal.set_temperature(
        state, 1e-3, can_rotate=True, subtract_drift=True, seed=3
    )
    return jd.System.initialize(state, system)


@pytest.mark.parametrize(
    ("collider", "frictional"),
    [
        ("naive", False),
        ("naive", True),
        ("NeighborList", False),
        ("NeighborList", True),
        ("CellList", False),
    ],
)
def test_dynamic_pass_matches_the_plain_force_pass(collider, frictional):
    """A dynamic, history-advancing pass returns the collider's own forces."""
    state, system = _thermal_clumps(collider, frictional)
    expected, advanced = system.collider.compute_force(state, system)
    # The contact list reads the advanced history that the pass forces used.
    _, _, contacts = contact.get_contacts(state, advanced)
    _, _, stress = contact.compute_contact_stress_tensor(
        state, advanced, contacts=contacts
    )

    evaluated, evaluated_system, virial = jax.jit(contact.compute_forces_and_virial)(
        state, system
    )
    _, _, trace = jax.jit(
        lambda st, sy: contact.compute_forces_and_virial(st, sy, trace_only=True)
    )(state, system)

    assert float(jnp.max(jnp.abs(expected.force))) > 0
    np.testing.assert_allclose(evaluated.force, expected.force, atol=1e-12)
    np.testing.assert_allclose(evaluated.torque, expected.torque, atol=1e-12)
    np.testing.assert_array_equal(state.vel, evaluated.vel)
    if frictional:
        assert float(jnp.max(jnp.abs(advanced.collider.history))) > 0
        np.testing.assert_allclose(
            evaluated_system.collider.history, advanced.collider.history, atol=1e-12
        )
    volume = jnp.prod(system.domain.box_size)
    np.testing.assert_allclose(virial / volume, stress, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(trace, jnp.trace(virial), rtol=1e-9, atol=1e-12)


def test_an_integrator_can_collect_the_virial_from_the_step_force_pass():
    """Overriding the force hook leaves the trajectory unchanged and tracks pressure."""
    from dataclasses import dataclass, replace

    from jaxdem.integrators import LinearIntegrator, VelocityVerlet

    @LinearIntegrator.register("verlet_with_virial_test")
    @jax.tree_util.register_dataclass
    @dataclass(slots=True)
    class VerletWithVirial(VelocityVerlet):
        virial: jax.Array

        @staticmethod
        def compute_force(state, system):
            state, system, virial = contact.compute_forces_and_virial(
                state, system, trace_only=True
            )
            integrator = replace(system.linear_integrator, virial=virial)
            return state, replace(system, linear_integrator=integrator)

    state, system = _thermal_clumps("NeighborList")
    tracked = replace(system, linear_integrator=VerletWithVirial(virial=jnp.zeros(())))
    plain_state, plain_system = system.step(state, system, n=25)
    tracked_state, tracked_system = tracked.step(state, tracked, n=25)

    np.testing.assert_allclose(tracked_state.pos_c, plain_state.pos_c, atol=1e-12)
    np.testing.assert_allclose(tracked_state.vel, plain_state.vel, atol=1e-12)
    np.testing.assert_allclose(tracked_state.ang_vel, plain_state.ang_vel, atol=1e-12)
    _, _, pressure = contact.compute_contact_pressure(plain_state, plain_system)
    volume = jnp.prod(plain_system.domain.box_size)
    assert float(pressure) > 0
    np.testing.assert_allclose(
        tracked_system.linear_integrator.virial / (plain_state.dim * volume),
        pressure,
        rtol=1e-9,
    )
