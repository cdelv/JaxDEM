# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""A deformed box must not let the cached neighbor list miss a contact.

``Domain.resize`` and ``LeesEdwardsDomain.shear`` carry the cached list with
the deformation, and a box changed directly is handled at the next validity
check. Either way a deformation that moves particles with the box spends
little skin. Every case here compares the cached-list forces with an
all-pairs calculation.
"""

import jax

jax.config.update("jax_enable_x64", True)

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

import jaxdem as jd

CUTOFF, SKIN = 1.4, 0.3
LIST_RADIUS = CUTOFF + SKIN
ASPECT = {2: np.array([1.0, 1.25]), 3: np.array([1.0, 1.25, 0.9])}
ISOTROPIC = (0.9, 1.0 - 1e-6, 1.2)


def _materials():
    return jd.MaterialTable.from_materials(
        [jd.Material.create("elastic", young=1.0, poisson=0.5, density=1.0)],
        matcher=jd.MaterialMatchmaker.create("harmonic"),
    )


def _system(state, box, collider, domain_type="periodic", gamma=0.0, check_every=1):
    domain_kw = {"box_size": jnp.asarray(box)}
    if domain_type == "leesedwards":
        domain_kw["gamma"] = gamma
    collider_kw = {}
    if collider == "NeighborList":
        collider_kw = {
            "state": state,
            "cutoff": CUTOFF,
            "skin": SKIN,
            "max_neighbors": 96,
            "secondary_collider_type": "naive",
            "check_every": check_every,
        }
    return jd.System.create(
        state=state,
        domain_type=domain_type,
        domain_kw=domain_kw,
        collider_type=collider,
        collider_kw=collider_kw,
        mat_table=_materials(),
    )


def _spheres(dim, domain_type, *, n=None, spread=False, gamma=0.3, seed=0, vel=None):
    """Overlapping random spheres in a non-cubic box, with a cached list and an all-pairs twin.

    ``spread`` stores each sphere in a random periodic image, so coordinates
    span several boxes as they do in a long unwrapped run.
    """
    rng = np.random.default_rng(seed)
    n = n or {2: 300, 3: 400}[dim]
    phi = {2: 0.9, 3: 0.6}[dim]
    rad = np.where(np.arange(n) % 2 == 0, 0.5, 0.7)
    volume = np.sum(np.pi * rad**2 if dim == 2 else 4 / 3 * np.pi * rad**3)
    box = ASPECT[dim] * (volume / phi / np.prod(ASPECT[dim])) ** (1 / dim)
    pos = rng.uniform(0, box, (n, dim))
    if spread:
        images = rng.integers(-2, 3, (n, dim))
        pos = pos + images * box
        if domain_type == "leesedwards":
            pos[:, 0] += images[:, 1] * gamma * box[1]
    state = jd.State.create(
        pos=jnp.asarray(pos),
        rad=jnp.asarray(rad),
        mass=jnp.ones(n),
        **({} if vel is None else {"vel": jnp.asarray(rng.normal(0, vel, (n, dim)))}),
    )
    cached = _system(state, box, "NeighborList", domain_type, gamma)
    exact = _system(state, box, "naive", domain_type, gamma)
    return state, cached, exact


def _force(system):
    return jax.jit(lambda s, y: y.collider.compute_force(s, y))


def _rescaled(state, domain, scale, noise, rng, dgamma=0.0):
    """Carry the particles with a per-axis box ``scale``, then move each by ``noise``."""
    unit = rng.normal(size=state.pos_c.shape)
    unit /= np.linalg.norm(unit, axis=-1, keepdims=True)
    pos_c = domain.anchor + scale * (state.pos_c - domain.anchor)
    new_domain = replace(domain, box_size=domain.box_size * scale)
    if dgamma:
        shift = dgamma * (pos_c[:, domain.beta] - domain.anchor[domain.beta])
        pos_c = pos_c.at[:, domain.alpha].add(shift)
        new_domain = replace(new_domain, gamma=domain.gamma + dgamma)
    return replace(state, pos_c=pos_c + noise * jnp.asarray(unit)), new_domain


def _compare(cached_force, exact_force, state, cached, exact, domain):
    """Assert the cached list reproduces the all-pairs forces; return its build count."""
    listed, listed_system = cached_force(state, replace(cached, domain=domain))
    reference, _ = exact_force(state, replace(exact, domain=domain))
    assert not bool(listed_system.collider.overflow)
    assert float(jnp.max(jnp.abs(reference.force))) > 0.0
    np.testing.assert_allclose(listed.force, reference.force, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(listed.torque, reference.torque, rtol=1e-9, atol=1e-10)
    return int(listed_system.collider.n_build_times)


@pytest.mark.parametrize("spread", [False, True])
@pytest.mark.parametrize("domain_type", ["periodic", "leesedwards"])
@pytest.mark.parametrize("dim", [2, 3])
def test_rescale_inside_the_skin_budget_keeps_the_list(dim, domain_type, spread):
    state, cached, exact = _spheres(dim, domain_type, spread=spread)
    cached_force, exact_force = _force(cached), _force(exact)
    _, cached = cached_force(state, cached)
    built = int(cached.collider.n_build_times)
    rng = np.random.default_rng(1)

    scales = [np.full(dim, s) for s in ISOTROPIC]
    if domain_type == "periodic":
        # Anisotropic scaling of a sheared box moves its images; see the next test.
        scales += [np.array([0.93, 1.1, 1.0])[:dim], np.array([1.05, 0.96, 0.9])[:dim]]
    for scale in scales:
        budget = SKIN - max(1.0 - scale.min(), 0.0) * LIST_RADIUS
        assert budget > 0.0
        for fraction in (0.0, 0.5, 0.97):
            moved, domain = _rescaled(
                state, cached.domain, jnp.asarray(scale), fraction * budget / 2, rng
            )
            builds = _compare(cached_force, exact_force, moved, cached, exact, domain)
            assert builds == built, (scale, fraction)
        moved, domain = _rescaled(
            state, cached.domain, jnp.asarray(scale), 1.05 * budget / 2, rng
        )
        builds = _compare(cached_force, exact_force, moved, cached, exact, domain)
        assert builds == built + 1, scale


@pytest.mark.parametrize("domain_type", ["periodic", "leesedwards"])
@pytest.mark.parametrize("dim", [2, 3])
def test_random_box_changes_never_miss_a_contact(dim, domain_type):
    state, cached, exact = _spheres(dim, domain_type, spread=True, seed=2)
    cached_force, exact_force = _force(cached), _force(exact)
    _, cached = cached_force(state, cached)
    built = int(cached.collider.n_build_times)
    rng = np.random.default_rng(3)

    kept = 0
    for trial in range(40):
        if trial % 2:
            scale = np.full(dim, rng.uniform(0.85, 1.15))
        else:
            scale = rng.uniform(0.85, 1.15, dim)
        budget = max(SKIN - max(1.0 - scale.min(), 0.0) * LIST_RADIUS, 0.0)
        noise = rng.uniform(0.0, 1.3) * budget / 2
        dgamma = 0.0
        if domain_type == "leesedwards" and trial % 4 >= 2:
            dgamma = rng.uniform(-2e-3, 2e-3)
        moved, domain = _rescaled(
            state, cached.domain, jnp.asarray(scale), noise, rng, dgamma
        )
        builds = _compare(cached_force, exact_force, moved, cached, exact, domain)
        kept += builds == built
    # The comparison only tests the stale list when the list was kept.
    assert kept >= 5


def test_unmoved_particles_in_a_rescaled_box_stay_correct():
    # Changing the box alone is not an affine move: the travel bound charges it.
    state, cached, exact = _spheres(2, "periodic", seed=4)
    cached_force, exact_force = _force(cached), _force(exact)
    _, cached = cached_force(state, cached)
    for strain in (1e-6, 1e-3, 1e-2, -1e-2, 0.1):
        domain = replace(cached.domain, box_size=cached.domain.box_size * (1 + strain))
        _compare(cached_force, exact_force, state, cached, exact, domain)


def test_resize_keeps_the_list_until_the_contraction_spends_the_skin():
    state, cached, exact = _spheres(2, "periodic", n=1024, seed=5)
    cached_force, exact_force = _force(cached), _force(exact)
    _, cached = cached_force(state, cached)
    built = int(cached.collider.n_build_times)
    box = cached.domain.box_size
    # The box is about 20 list radii wide, so 2% moves the far corner by more than the skin.
    assert 0.02 * float(jnp.min(box)) > SKIN

    for scale, rebuilds in ((0.98, 0), (1.3, 0), (1.0 - 1.1 * SKIN / LIST_RADIUS, 1)):
        moved, resized = cached.domain.resize(state, cached, box * scale)
        builds = _compare(
            cached_force, exact_force, moved, resized, exact, resized.domain
        )
        assert builds == built + rebuilds, scale


def test_resize_keeps_the_list_for_rigid_clumps():
    from jaxdem.utils.particle_creation import create_ga_state, distribute_bodies

    state = create_ga_state(
        N=40,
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
    cached = _system(state, box, "NeighborList")
    exact = _system(state, box, "naive")
    cached_force, exact_force = _force(cached), _force(exact)

    # Compress first so that clumps overlap and carry torques.
    state, cached = cached.domain.resize(state, cached, cached.domain.box_size * 0.8)
    _, cached = cached_force(state, cached)
    built = int(cached.collider.n_build_times)
    exact = replace(exact, domain=cached.domain)
    reference, _ = exact_force(state, exact)
    assert float(jnp.max(jnp.abs(reference.torque))) > 0.0

    # Members keep their offsets, so each moves by strain times its offset only.
    for scale in (0.99, 1.02):
        moved, resized = cached.domain.resize(
            state, cached, cached.domain.box_size * scale
        )
        builds = _compare(
            cached_force, exact_force, moved, resized, exact, resized.domain
        )
        assert builds == built, scale


@pytest.mark.parametrize("check_every", [1, 4])
def test_dynamics_after_a_resize_match_all_pairs(check_every):
    state, _, exact = _spheres(2, "periodic", n=200, seed=6, vel=0.05)
    box = exact.domain.box_size
    cached = _system(state, box, "NeighborList", check_every=check_every)
    state, cached = jd.System.initialize(state, cached)
    built = int(cached.collider.n_build_times)

    moved, cached = cached.domain.resize(state, cached, box * 0.99)
    # Both runs start from forces evaluated in the resized box.
    reference, _ = jd.System.step(
        *jd.System.initialize(moved, replace(exact, domain=cached.domain)), n=24
    )
    listed, cached = jd.System.step(*jd.System.initialize(moved, cached), n=24)
    assert not bool(cached.search_overflow)
    np.testing.assert_allclose(listed.pos, reference.pos, rtol=0, atol=1e-9)
    # 24 steps at this speed travel far less than the skin.
    assert int(cached.collider.n_build_times) == built


def _step(cached_force, exact_force, state, cached, exact):
    """Evaluate both colliders at ``cached``'s domain; return the updated cache."""
    listed, cached = cached_force(state, cached)
    reference, _ = exact_force(state, replace(exact, domain=cached.domain))
    assert not bool(cached.collider.overflow)
    assert float(jnp.max(jnp.abs(reference.force))) > 0.0
    np.testing.assert_allclose(listed.force, reference.force, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(listed.torque, reference.torque, rtol=1e-9, atol=1e-10)
    return cached


def _jostle(state, amplitude, rng):
    unit = rng.normal(size=state.pos_c.shape)
    unit /= np.linalg.norm(unit, axis=-1, keepdims=True)
    return replace(state, pos_c=state.pos_c + amplitude * jnp.asarray(unit))


@pytest.mark.parametrize("domain_type", ["periodic", "leesedwards"])
def test_resize_and_shear_carry_the_cache_frame(domain_type):
    """A carried cache sees an unchanged geometry and keeps its list."""
    state, cached, exact = _spheres(2, domain_type, seed=6)
    cached_force, exact_force = _force(cached), _force(exact)
    _, cached = cached_force(state, cached)
    built = int(cached.collider.n_build_times)
    budget = float(cached.collider.skin_budget)
    assert budget == SKIN

    state, cached = cached.domain.resize(state, cached, cached.domain.box_size * 0.99)
    np.testing.assert_array_equal(
        cached.collider.metric_snapshot, cached.domain.search_geometry_snapshot()
    )
    np.testing.assert_allclose(cached.collider.old_pos, state.pos, atol=1e-12)
    assert float(cached.collider.skin_budget) == pytest.approx(
        SKIN - 0.01 * LIST_RADIUS, rel=1e-12
    )
    cached = _step(cached_force, exact_force, state, cached, exact)

    if domain_type == "leesedwards":
        state, cached = cached.domain.shear(state, cached, 0.01)
        np.testing.assert_array_equal(
            cached.collider.metric_snapshot, cached.domain.search_geometry_snapshot()
        )
        np.testing.assert_allclose(cached.collider.old_pos, state.pos, atol=1e-12)
        cached = _step(cached_force, exact_force, state, cached, exact)

    assert int(cached.collider.n_build_times) == built
    assert float(cached.collider.skin_budget) < budget


@pytest.mark.parametrize("spread", [False, True])
@pytest.mark.parametrize("domain_type", ["periodic", "leesedwards"])
@pytest.mark.parametrize("dim", [2, 3])
def test_carried_deformations_never_miss_a_contact(dim, domain_type, spread):
    """Random sequences of rescales, shear steps and particle motion."""
    state, cached, exact = _spheres(dim, domain_type, spread=spread, seed=7)
    cached_force, exact_force = _force(cached), _force(exact)
    cached = _step(cached_force, exact_force, state, cached, exact)
    rng = np.random.default_rng(8)

    kept, builds = 0, int(cached.collider.n_build_times)
    for trial in range(60):
        kind = trial % 3
        if kind == 0:
            scale = np.full(dim, rng.uniform(0.98, 1.02))
        elif kind == 1:
            scale = rng.uniform(0.98, 1.02, dim)
        if kind < 2:
            box = cached.domain.box_size * jnp.asarray(scale)
            state, cached = cached.domain.resize(state, cached, box)
        elif domain_type == "leesedwards":
            state, cached = cached.domain.shear(state, cached, rng.uniform(-0.03, 0.03))
        state = _jostle(state, rng.uniform(0.0, 0.03), rng)
        cached = _step(cached_force, exact_force, state, cached, exact)
        kept += int(cached.collider.n_build_times) == builds
        builds = int(cached.collider.n_build_times)
    # The comparison only tests a carried list on the steps that kept it.
    assert kept >= 30


def test_shear_keeps_the_list_until_the_strain_spends_the_skin():
    state, cached, exact = _spheres(2, "leesedwards", n=1024, gamma=0.0, seed=9)
    cached_force, exact_force = _force(cached), _force(exact)
    cached = _step(cached_force, exact_force, state, cached, exact)
    built = int(cached.collider.n_build_times)
    # One image across the gradient boundary moves by the strain times the box.
    assert 0.02 * float(cached.domain.box_size[1]) > SKIN

    # Each step shortens a separation by at most half its strain, so the skin
    # lasts until the list radius has shrunk to the cutoff.
    step = 4e-3
    lasting = 2.0 * np.log(LIST_RADIUS / CUTOFF)
    shear = jax.jit(lambda s, y: y.domain.shear(s, y, step))
    for k in range(1, int(1.2 * lasting / step)):
        state, cached = shear(state, cached)
        if k % 10 == 0:
            cached = _step(cached_force, exact_force, state, cached, exact)
            rebuilt = int(cached.collider.n_build_times) > built
            assert rebuilt == (k * step > lasting), k * step
    assert int(cached.collider.n_build_times) == built + 1


def test_shear_keeps_the_list_for_rigid_clumps():
    from jaxdem.utils.particle_creation import create_ga_state, distribute_bodies

    state = create_ga_state(
        N=40,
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
    cached = _system(state, box, "NeighborList", "leesedwards")
    exact = _system(state, box, "naive", "leesedwards")
    cached_force, exact_force = _force(cached), _force(exact)

    # Compress first so that clumps overlap and carry torques.
    state, cached = cached.domain.resize(state, cached, cached.domain.box_size * 0.8)
    cached = _step(cached_force, exact_force, state, cached, exact)
    built = int(cached.collider.n_build_times)

    # Members keep their offsets, so each travels by strain times its offset.
    for _ in range(20):
        state, cached = cached.domain.shear(state, cached, 5e-3)
        cached = _step(cached_force, exact_force, state, cached, exact)
    assert int(cached.collider.n_build_times) == built
