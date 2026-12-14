# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Contact analysis follows simulation searches without diagnostic capacities."""

import jax
import jax.numpy as jnp

from dataclasses import replace

import numpy as np
import pytest

import jaxdem as jd
from jaxdem.colliders._neighbor_cache import pair_sources
from jaxdem.utils import contacts as contact
from jaxdem.utils.linalg import cross

BACKENDS = ("naive", "CellList", "MultiCellList", "neighbor-cell", "neighbor-multi")


def make_system(state, backend="naive", *, capacity=None, domain="periodic"):
    options = {}
    if backend.startswith("neighbor-"):
        options = {
            "max_neighbors": state.N if capacity is None else capacity,
            "cutoff": 2 * float(jnp.max(state.rad, initial=0.0)),
            "skin": 0.05,
            "secondary_collider_type": (
                "CellList" if backend == "neighbor-cell" else "MultiCellList"
            ),
        }
        backend = "NeighborList"
    material = jd.Material.create("elastic", young=1.0, poisson=0.5, density=1.0)
    table = jd.MaterialTable.from_materials(
        [material], matcher=jd.MaterialMatchmaker.create("harmonic")
    )
    return jd.System.create(
        state=state,
        collider_type=backend,
        collider_kw=options,
        domain_type=domain,
        domain_kw={
            "box_size": jnp.full(state.dim, 8.0),
            **({"gamma": 0.3} if domain == "leesedwards" else {}),
        },
        mat_table=table,
        dt=0.01,
    )


def snapshot(dim=2):
    pos = np.array([[0.1, 0.2], [7.8, 0.25], [2.0, 2.0], [2.6, 2.0], [5.0, 5.0]])
    pos = np.pad(pos, ((0, 0), (0, dim - 2)))
    return jd.State.create(pos=pos, rad=jnp.full(5, 0.4))


@pytest.mark.parametrize(
    "backend,dim,domain",
    [
        ("naive", 2, "periodic"),
        ("CellList", 2, "periodic"),
        ("MultiCellList", 2, "periodic"),
        ("neighbor-cell", 2, "periodic"),
        ("neighbor-multi", 2, "periodic"),
        ("neighbor-multi", 3, "leesedwards"),
    ],
)
def test_direct_reductions_and_contacts_match_force_and_virial(backend, dim, domain):
    state = snapshot(dim)
    system = make_system(state, backend, domain=domain)
    _, system, data = contact.get_contacts(state, system)
    assert data.pair_ids.shape == (4, 2)
    np.testing.assert_array_equal(data.pair_ids, [[0, 1], [1, 0], [2, 3], [3, 2]])
    assert np.all(np.linalg.norm(data.forces, axis=1) > 0)

    reference, _ = jd.colliders.NaiveSimulator.compute_force(
        replace(state), replace(system, collider=jd.Collider.create("naive"))
    )
    totals = np.zeros((state.N, dim))
    np.add.at(totals, np.asarray(data.pair_ids)[:, 0], np.asarray(data.forces))
    np.testing.assert_allclose(totals, reference.force, rtol=2e-5, atol=2e-6)
    dr = np.asarray(data.displacements)
    ids = np.asarray(data.pair_ids)
    keep = ids[:, 0] < ids[:, 1]
    expected = np.einsum("ni,nj->ij", dr[keep], np.asarray(data.forces)[keep]) / 8**dim

    _, _, stress = jax.jit(contact.compute_contact_stress_tensor)(state, system)
    _, _, reused = contact.compute_contact_stress_tensor(state, system, contacts=data)
    _, _, pressure = jax.jit(contact.compute_contact_pressure)(state, system)
    _, _, counts = contact.count_sphere_contacts(state, system)
    np.testing.assert_allclose(stress, expected, rtol=2e-5, atol=1e-8)
    np.testing.assert_allclose(reused, expected, rtol=2e-5, atol=1e-8)
    np.testing.assert_allclose(pressure, np.trace(expected) / dim, rtol=2e-5)
    np.testing.assert_array_equal(counts, [1, 1, 1, 1, 0])


@pytest.mark.parametrize(
    "backend,include_bonds",
    [
        ("naive", False),
        ("CellList", False),
        ("MultiCellList", False),
        ("NeighborList", False),
        ("NeighborList", True),
    ],
)
def test_excluded_pairs_match_exact_forces_energy_and_diagnostics(
    backend, include_bonds
):
    pos = np.array([[0.0, 0.0], [0.55, 0.25], [1.2, -0.1]])
    # Supply asymmetric bond_id to verify State.create symmetrizes it.
    state = jd.State.create(
        pos=jnp.asarray(pos), rad=jnp.full(3, 0.8), bond_id=[[1, -1], [2, -1], [-1, -1]]
    )
    assert set(int(x) for x in np.asarray(state.bond_id[1]) if x >= 0) == {0, 2}
    table = jd.MaterialTable.from_materials(
        [jd.Material.create("elastic", young=1.0, poisson=0.25, density=1.0)]
    )
    system = jd.System.create(
        state=state,
        mat_table=table,
        collider_type=backend,
        collider_kw=(
            {
                "max_neighbors": 3,
                "cutoff": 1.6,
                "secondary_collider_type": "CellList",
            }
            if backend == "NeighborList"
            else {}
        ),
        interact_same_bond_id=include_bonds,
    )
    pairs = [(0, 1), (0, 2), (1, 2)] if include_bonds else [(0, 2)]
    expected_force, expected_energy = np.zeros_like(pos), 0.0
    for i, j in pairs:
        delta = pos[i] - pos[j]
        distance = np.linalg.norm(delta)
        overlap = 1.6 - distance
        force = overlap * delta / distance
        expected_force[i] += force
        expected_force[j] -= force
        expected_energy += 0.5 * overlap**2

    evaluated, updated = jd.System.evaluate_forces(state, system)
    np.testing.assert_allclose(evaluated.force, expected_force, rtol=2e-6, atol=1e-7)
    _, _, energy = updated.collider.compute_potential_energy(state, updated)
    np.testing.assert_allclose(energy, expected_energy, rtol=2e-6)
    _, _, contacts = contact.get_contacts(state, updated)
    actual_pairs = {tuple(pair) for pair in np.asarray(contacts.pair_ids)}
    assert contacts.pair_ids.shape[0] == 2 * len(pairs)
    assert actual_pairs == {(i, j) for a, b in pairs for i, j in [(a, b), (b, a)]}
    _, _, direct_counts = contact.count_sphere_contacts(state, updated)
    _, _, cached_counts = contact.count_sphere_contacts(
        state, updated, contacts=contacts
    )
    np.testing.assert_array_equal(direct_counts, cached_counts)
    _, _, direct_p = contact.compute_contact_pressure(state, updated, volume=10.0)
    _, _, cached_p = contact.compute_contact_pressure(
        state, updated, contacts=contacts, volume=10.0
    )
    np.testing.assert_allclose(direct_p, cached_p, rtol=2e-5, atol=1e-8)


@pytest.mark.parametrize("composition", ["combiner", "router"])
def test_diagnostics_follow_long_range_force_reach(composition):
    direction = np.array([0.6, 0.8])
    distance = 3.2
    state = jd.State.create(
        pos=jnp.array([[0.0, 0.0], distance * direction]),
        rad=jnp.array([0.4, 0.6]),
        species_id=jnp.array([0, 1]),
    )
    table = jd.MaterialTable.from_materials(
        [jd.Material.create("lj", density=1.0, epsilon=1.0)]
    )
    lj = jd.ForceModel.create("lennardjones", cutoff_ratio=4.0)
    law = (
        jd.LawCombiner(laws=(lj, jd.ForceModel.create("wca")))
        if composition == "combiner"
        else jd.ForceRouter.from_dict(2, {(0, 1): lj})
    )
    system = jd.System.create(
        state=state,
        force_model=law,
        mat_table=table,
        collider_type="NeighborList",
        collider_kw={
            "secondary_collider_type": "CellList",
            "cutoff": 0.5,
            "skin": 0.1,
            "max_neighbors": 3,
        },
        domain_type="periodic",
        domain_kw={"box_size": jnp.full(2, 16.0)},
    )
    _, updated, data = contact.get_contacts(state, system)
    np.testing.assert_array_equal(data.pair_ids, [[0, 1], [1, 0]])
    force_on_zero = (
        -24.0 / distance * (2.0 / distance**12 - 1.0 / distance**6) * direction
    )
    totals = np.zeros((2, 2))
    np.add.at(totals, np.asarray(data.pair_ids)[:, 0], np.asarray(data.forces))
    np.testing.assert_allclose(totals, [force_on_zero, -force_on_zero], rtol=3e-6)
    _, _, stress = contact.compute_contact_stress_tensor(state, updated)
    expected_stress = np.outer(-distance * direction, force_on_zero) / 16.0**2
    np.testing.assert_allclose(stress, expected_stress, rtol=3e-6)
    _, _, pressure = contact.compute_contact_pressure(state, updated)
    np.testing.assert_allclose(pressure, np.trace(expected_stress) / 2, rtol=3e-6)


def test_pooled_cache_supports_more_than_one_hundred_contacts_in_one_row():
    grid = (
        np.stack(np.meshgrid(np.arange(11), np.arange(11)), axis=-1).reshape(-1, 2)
        * 0.02
        + 1
    )
    isolated = np.column_stack((5.0 + 2 * np.arange(20), np.full(20, 4.0)))
    state = jd.State.create(
        pos=np.concatenate((grid, isolated)), rad=jnp.full(141, 0.5)
    )
    system = make_system(state, "neighbor-cell", capacity=103)
    box = jnp.full(2, 100.0)
    system = replace(
        system, domain=replace(system.domain, box_size=box, inv_box_size=1 / box)
    )
    _, system, data = contact.get_contacts(state, system)
    assert not bool(system.collider.overflow)
    assert data.pair_ids.shape == (121 * 120, 2)
    builds = int(system.collider.n_build_times)
    _, system, counts = contact.count_sphere_contacts(state, system)
    assert int(system.collider.n_build_times) == builds
    np.testing.assert_array_equal(counts[:121], np.full(121, 120))
    np.testing.assert_array_equal(counts[121:], 0)
    _, returned, repeated = contact.get_contacts(state, system)
    np.testing.assert_array_equal(repeated.pair_ids, data.pair_ids)
    assert int(returned.collider.n_build_times) == builds


def frictional_system(dim):
    centers = np.pad(
        np.array([[0.5, 1.0], [0.5, 1.0], [1.3, 1.0]]), ((0, 0), (0, dim - 2))
    )
    offsets = np.pad(
        np.array([[0.0, -0.2], [0.0, 0.2], [0.0, 0.0]]), ((0, 0), (0, dim - 2))
    )
    velocity = np.zeros((3, dim))
    velocity[2, 1] = 0.2
    omega = np.zeros((3, 1 if dim == 2 else 3))
    omega[:2, -1] = 0.1
    state = jd.State.create(
        pos=centers,
        pos_p=offsets,
        rad=jnp.full(3, 0.5),
        clump_id=jnp.array([0, 0, 1]),
        vel=velocity,
        ang_vel=omega,
    )
    material = jd.Material.create(
        "elasticfrict", young=100.0, poisson=0.0, density=1.0, e=1.0, mu=10.0, mu_r=0.3
    )
    system = jd.System.create(
        state=state,
        force_model_type="cundallstrack",
        mat_table=jd.MaterialTable.from_materials([material]),
        dt=0.01,
        collider_type="NeighborList",
        collider_kw={"cutoff": 1.0, "skin": 0.05, "max_neighbors": 4},
        domain_type="periodic",
        domain_kw={"box_size": jnp.full(dim, 8.0)},
    )
    state, system = jd.System.initialize(state, system)
    return system.collider.compute_force(state, system)


def history_by_pair(system):
    col = system.collider
    valid = np.asarray(col.neighbor_list) >= 0
    return {
        (int(i), int(j)): np.asarray(h)
        for i, j, h in zip(
            np.asarray(pair_sources(col))[valid],
            np.asarray(col.neighbor_list)[valid],
            np.asarray(col.history)[valid],
            strict=True,
        )
    }


@pytest.mark.parametrize("dim", [2, 3])
def test_history_and_force_law_torques_survive_rebuild_and_repeated_analysis(dim):
    state, system = frictional_system(dim)
    before = history_by_pair(system)
    moved = replace(state, pos_c=state.pos_c.at[2, 0].add(0.06))
    original = [np.asarray(x).copy() for x in jax.tree.leaves((moved, system))]
    _, updated, data = contact.get_contacts(moved, system)
    assert int(updated.collider.n_build_times) == int(system.collider.n_build_times) + 1
    after = history_by_pair(updated)
    assert before.keys() == after.keys()
    for pair in before:
        np.testing.assert_array_equal(before[pair], after[pair])
    expected_force, expected_torque = [], []
    for i, j in np.asarray(data.pair_ids):
        f, t, _ = system.force_model.force(
            i,
            j,
            moved.pos,
            moved,
            updated,
            jnp.asarray(before[(i, j)]),
            advance_history=False,
        )
        expected_force.append(f)
        expected_torque.append(t + cross(moved._pos_p_rot[i], f))
    np.testing.assert_allclose(data.forces, expected_force, rtol=2e-5, atol=1e-6)
    np.testing.assert_allclose(data.torques, expected_torque, rtol=2e-5, atol=1e-6)
    for _ in range(2):
        _, updated, _ = contact.compute_contact_pressure(moved, updated)
        _, updated, _ = contact.count_sphere_contacts(moved, updated)
        _, updated, _ = contact.get_contacts(moved, updated)
    for pair, history in history_by_pair(updated).items():
        np.testing.assert_array_equal(history, before[pair])
    for old, new in zip(original, jax.tree.leaves((moved, system)), strict=True):
        np.testing.assert_array_equal(old, new)


def test_group_contacts_preserve_cancelling_interactions():
    world = jnp.array([[0.0, 0.0], [2.0, 1.0], [0.8, 0.0], [1.2, 1.0]])
    centers = jnp.array([[1.0, 0.4], [1.0, 0.4], [1.0, 0.6], [1.0, 0.6]])
    state = jd.State.create(
        pos=centers,
        pos_p=world - centers,
        rad=jnp.full(4, 0.5),
        clump_id=jnp.array([0, 0, 1, 1]),
    )
    system = make_system(state)
    _, _, groups = contact.get_group_contacts(state, system, level="clump")
    np.testing.assert_array_equal(groups.pair_ids, [[0, 1], [1, 0]])
    np.testing.assert_allclose(
        groups.forces, 0, atol=1e-14 if jax.config.jax_enable_x64 else 1e-6
    )
    np.testing.assert_allclose(
        groups.friction, 0, atol=1e-14 if jax.config.jax_enable_x64 else 1e-6
    )
    np.testing.assert_array_equal(groups.sphere_counts, [[2, 2], [2, 2]])
    np.testing.assert_array_equal(groups.contact_counts, [2, 2])
    _, _, per_clump = contact.count_sphere_contacts(state, system, level="clump")
    _, _, clumps = contact.count_contacts(state, system, level="clump")
    _, _, spheres = contact.count_contacts(state, system)
    np.testing.assert_array_equal(per_clump, [2, 2])
    np.testing.assert_array_equal(clumps, [1, 1])
    np.testing.assert_array_equal(spheres, [1, 1, 1, 1])
    for level in ("clump", "body"):
        _, _, same = contact.get_group_contacts(state, system, level=level)
        np.testing.assert_array_equal(same.pair_ids, groups.pair_ids)
        np.testing.assert_array_equal(same.forces, groups.forces)


def test_body_level_groups_bonded_spheres_with_periodic_centroids():
    state = jd.State.create(
        pos=[[7.8, 1.0], [0.2, 1.4], [0.9, 1.5], [1.3, 1.9]],
        rad=jnp.full(4, 0.5),
        bond_id=[[1], [0], [3], [2]],
    )
    system = make_system(state)
    _, system, data = contact.get_contacts(state, system)
    _, _, groups = contact.get_group_contacts(
        state, system, level="body", contacts=data
    )
    np.testing.assert_array_equal(groups.group_ids, [0, 2])
    np.testing.assert_array_equal(groups.pair_ids, [[0, 2], [2, 0]])
    np.testing.assert_allclose(groups.friction, 12 / 41, atol=1e-6)
    np.testing.assert_array_equal(groups.sphere_counts, [[1, 1], [1, 1]])
    _, _, neighbors = contact.count_contacts(state, system, level="body", contacts=data)
    np.testing.assert_array_equal(neighbors, [1, 0, 1, 0])
    _, _, spheres = contact.get_group_contacts(state, system, contacts=data)
    np.testing.assert_array_equal(spheres.pair_ids, data.pair_ids)
    np.testing.assert_array_equal(spheres.displacements, data.displacements)
    _, _, rattlers, kept = contact.get_rattler_ids(
        state, system, level="body", zc=1, contacts=data
    )
    assert rattlers.size == 0
    np.testing.assert_array_equal(kept, [0, 2])
    reduced, _ = contact.remove_rattlers(state, system, jnp.array([2]), level="body")
    assert reduced.N == 2
    np.testing.assert_array_equal(reduced.bond_id, [[1], [0]])


def test_clump_rank_uses_contact_torques():
    state = jd.State.create(
        pos=np.column_stack((np.arange(4), np.zeros(4))), rad=jnp.full(4, 0.5)
    )
    system = make_system(state)
    pairs = jnp.asarray([(i, j) for i in range(4) for j in range(4) if i != j])
    forces = jnp.tile(jnp.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]), (4, 1))
    torques = jnp.tile(jnp.array([[0.0], [0.0], [1.0]]), (4, 1))
    data = contact.ContactData(pairs, forces, torques, jnp.zeros_like(forces))
    _, _, rattlers, non_rattlers = contact.get_rattler_ids(
        state, system, level="clump", zc=3, check_contact_rank=True, contacts=data
    )
    assert rattlers.size == 0
    np.testing.assert_array_equal(non_rattlers, np.arange(4))
    with pytest.warns(UserWarning, match="No valid particles remain"):
        _, _, rattlers, non_rattlers = contact.get_rattler_ids(
            state,
            system,
            level="clump",
            zc=3,
            check_contact_rank=True,
            contacts=data._replace(torques=jnp.zeros_like(torques)),
        )
    np.testing.assert_array_equal(rattlers, np.arange(4))
    assert non_rattlers.size == 0


@pytest.mark.parametrize("backend", ("naive", "neighbor-cell"))
def test_empty_configurations(backend):
    state = jd.State.create(dim=2)
    system = make_system(state, backend)
    _, _, data = contact.get_contacts(state, system)
    assert data.pair_ids.shape == (0, 2)
    for level in ("sphere", "clump", "body"):
        for fn in (contact.count_sphere_contacts, contact.count_contacts):
            _, _, result = fn(state, system, level=level)
            assert result.shape == (0,)
        _, _, groups = contact.get_group_contacts(state, system, level=level)
        assert groups.pair_ids.shape == (0, 2)
        _, _, rattlers, non_rattlers = contact.get_rattler_ids(
            state, system, level=level
        )
        assert rattlers.size == non_rattlers.size == 0
    _, _, pressure = contact.compute_contact_pressure(state, system)
    assert pressure == 0


def test_incomplete_collider_fails_on_host_and_marks_compiled_results():
    state = snapshot()
    system = make_system(state, "neighbor-cell", capacity=0)
    for fn in (
        contact.get_contacts,
        contact.compute_contact_pressure,
        contact.count_sphere_contacts,
    ):
        with pytest.raises(ValueError, match="configured collider overflowed"):
            fn(state, system)
    _, returned, pressure = jax.jit(contact.compute_contact_pressure)(state, system)
    assert bool(returned.search_overflow)
    assert jnp.isnan(pressure)


def test_contact_pressure_uses_explicit_volume():
    state = snapshot()
    system = make_system(state)
    _, _, default = contact.compute_contact_pressure(state, system)
    _, _, pressure = contact.compute_contact_pressure(state, system, volume=2.0)
    np.testing.assert_allclose(pressure * 2.0, default * 8.0**state.dim)


@pytest.mark.parametrize("backend", ("naive", "neighbor-cell"))
@pytest.mark.parametrize("dim", [2, 3])
def test_rigid_body_pressure_matches_energy_derivative(backend, dim):
    """Clump stress uses COM lever arms, so pressure equals ``-dU/dV``."""
    from jaxdem.utils import compute_packing_fraction, scale_to_packing_fraction

    rng = np.random.default_rng(dim)
    n_clumps, per_clump, box = 12, 3, 4.0
    centers = rng.uniform(0, box, (n_clumps, dim))
    offsets = rng.normal(scale=0.25, size=(n_clumps, per_clump, dim))
    state = jd.State.create(
        pos=jnp.asarray(np.repeat(centers, per_clump, axis=0)),
        pos_p=jnp.asarray(offsets.reshape(-1, dim)),
        rad=jnp.full(n_clumps * per_clump, 0.45),
        clump_id=jnp.repeat(jnp.arange(n_clumps), per_clump),
    )
    system = make_system(state, backend)
    state, system = system.collider.compute_force(state, system)
    assert np.any(np.asarray(state._pos_p_rot) != 0)

    volume = float(jnp.prod(system.domain.box_size))
    phi = float(compute_packing_fraction(state, system))

    def energy(factor):
        scaled, scaled_system = scale_to_packing_fraction(state, system, phi / factor)
        return float(jnp.sum(jd.utils.compute_potential_energy(scaled, scaled_system)))

    eps = 1e-5
    expected = -(energy(1 + eps) - energy(1 - eps)) / (2 * eps * volume)
    assert expected > 0
    _, _, pressure = jax.jit(contact.compute_contact_pressure)(state, system)
    _, _, data = contact.get_contacts(state, system)
    _, _, reused = contact.compute_contact_pressure(state, system, contacts=data)
    np.testing.assert_allclose(pressure, expected, rtol=1e-6)
    np.testing.assert_allclose(reused, expected, rtol=1e-6)


@pytest.mark.parametrize("backend", ("naive", "CellList", "neighbor-cell"))
def test_bonded_body_pressure_matches_energy_derivative(backend):
    """Bonded bodies use member-mean lever arms, so pressure equals ``-dU/dV``."""
    from jaxdem.utils import compute_packing_fraction, scale_to_packing_fraction

    rng = np.random.default_rng(5)
    n_bodies, nv, box = 7, 6, 5.0
    angle = 2 * np.pi * np.arange(nv) / nv
    ring = 0.5 * np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    centers = rng.uniform(0, box, (n_bodies, 2))
    pos = centers[:, None] + ring * rng.uniform(0.85, 1.15, (n_bodies, nv, 1))
    pos = pos.reshape(-1, 2)
    node = np.arange(n_bodies * nv).reshape(n_bodies, nv)
    following = np.roll(node, -1, axis=1)
    bond_id = np.stack((np.roll(node, 1, axis=1), following), axis=-1).reshape(-1, 2)
    elements = np.stack((node, following), axis=-1).reshape(-1, 2)
    state = jd.State.create(
        pos=jnp.asarray(pos), rad=jnp.full(len(pos), 0.3), bond_id=jnp.asarray(bond_id)
    )
    rest = (centers[:, None] + ring).reshape(-1, 2)
    model = jd.BondedForceModel.create(
        "deformableparticlemodel",
        vertices=rest,
        elements=elements,
        elements_id=np.repeat(np.arange(n_bodies), nv),
        ec=np.full(n_bodies, 2.0),
        em=np.full(n_bodies * nv, 1.5),
        gamma=np.full(n_bodies * nv, 0.1),
    )
    options = {}
    if backend == "neighbor-cell":
        options = {"max_neighbors": 24, "cutoff": 0.6, "skin": 0.05}
    system = jd.System.create(
        state=state,
        collider_type="NeighborList" if options else backend,
        collider_kw=options,
        domain_type="periodic",
        domain_kw={"box_size": jnp.full(2, box)},
        bonded_force_model=model,
        dt=0.01,
    )
    state, system = system.collider.compute_force(state, system)
    labels = jnp.repeat(jnp.arange(n_bodies), nv)
    volume = box**2
    phi = float(compute_packing_fraction(state, system))

    def energy(factor):
        scaled, scaled_system = scale_to_packing_fraction(state, system, phi / factor)
        return float(jnp.sum(jd.utils.compute_potential_energy(scaled, scaled_system)))

    eps = 1e-5
    expected = -(energy(1 + eps) - energy(1 - eps)) / (2 * eps * volume)
    assert abs(expected) > 1e-4
    _, _, pressure = jax.jit(contact.compute_contact_pressure)(state, system)
    _, _, labelled = jax.jit(contact.compute_contact_pressure)(
        state, system, group_id=labels
    )
    _, _, data = contact.get_contacts(state, system)
    _, _, reused = contact.compute_contact_pressure(state, system, contacts=data)
    for value in (pressure, labelled, reused):
        np.testing.assert_allclose(value, expected, rtol=1e-6)
    # Lever arms between spheres give a different, incorrect value.
    i, j = np.asarray(data.pair_ids).T
    sphere_virial = np.sum((np.asarray(data.displacements) * data.forces)[i < j])
    assert abs(sphere_virial / (2 * volume) - expected) > 1e-3 * abs(expected)
