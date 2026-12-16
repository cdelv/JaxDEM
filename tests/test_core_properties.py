# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Core physics properties, each compared with a plain numpy pair sum.

The reference values use no JaxDEM code: all pairs, the nearest periodic
image and the spring law ``F = k * overlap``.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

import jaxdem as jd
from jaxdem.utils.thermal import compute_potential_energy

# A neighbor list is built by a cell list, or by all pairs after the "+".
COLLIDERS = (
    "naive",
    "cell_list",
    "multi_cell_list",
    "neighbor_list",
    "neighbor_list+naive",
)
STIFFNESS = 400.0


def _numpy_springs(pos, rad, box):
    """Energy and forces of the springs between all pairs of spheres."""
    sep = pos[:, None] - pos[None]
    sep -= box * np.round(sep / box)
    dist = np.linalg.norm(sep, axis=-1)
    np.fill_diagonal(dist, np.inf)
    overlap = np.maximum(0.0, rad[:, None] + rad[None] - dist)
    energy = 0.25 * STIFFNESS * np.sum(overlap**2)
    force = STIFFNESS * np.sum((overlap / dist)[..., None] * sep, axis=1)
    return energy, force


def _gas(dim, collider, dt=1e-3):
    """Spheres with a radius ratio of 3 at random places in a periodic box."""
    rng = np.random.default_rng(dim)
    n = 60 if dim == 2 else 80
    rad = rng.uniform(0.2, 0.6, n)
    box = 8.0 if dim == 2 else 5.0
    state = jd.State.create(
        pos=rng.uniform(0.0, box, (n, dim)),
        rad=rad,
        vel=rng.normal(0.0, 1.0, (n, dim)),
        mass=rng.uniform(0.5, 2.0, n),
    )
    material = jd.Material.create("elastic", young=STIFFNESS, poisson=0.3, density=1.0)
    options = {}
    collider, _, builder = collider.partition("+")
    if collider == "neighbor_list":
        options["collider_kw"] = {"cutoff": 1.25, "skin": 0.1, "max_neighbors": 64}
    if builder:
        options["collider_kw"]["secondary_collider_type"] = builder
    system = jd.System.create(
        state=state,
        dt=dt,
        mat_table=jd.MaterialTable.from_materials([material]),
        force_model_type="spring",
        collider_type=collider,
        domain_type="periodic",
        domain_kw={"box_size": jnp.full(dim, box)},
        **options,
    )
    state, system = jd.System.initialize(state, system)
    return state, system, box


def _energy(state, system):
    kinetic = 0.5 * jnp.sum(state.mass[:, None] * state.vel**2)
    return float(compute_potential_energy(state, system) + kinetic)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("collider", COLLIDERS)
def test_force_pass_matches_a_numpy_pair_sum(collider, dim):
    state, system, box = _gas(dim, collider)
    system.check_overflow()
    energy, force = _numpy_springs(np.asarray(state.pos), np.asarray(state.rad), box)

    np.testing.assert_allclose(state.force, force, rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(
        compute_potential_energy(state, system), energy, rtol=1e-12
    )
    np.testing.assert_allclose(jnp.sum(state.force, axis=0), 0.0, atol=1e-9)


@pytest.mark.parametrize("collider", COLLIDERS)
def test_periodic_run_keeps_momentum_energy_and_the_box(collider):
    errors = []
    for dt, steps in ((1e-3, 400), (5e-4, 800)):
        state, system, box = _gas(2, collider, dt=dt)
        momentum = jnp.sum(state.mass[:, None] * state.vel, axis=0)
        start, worst = _energy(state, system), 0.0
        for _ in range(8):
            state, system = jd.System.step(state, system, n=steps // 8)
            worst = max(worst, abs(_energy(state, system) - start) / start)
        system.check_overflow()
        errors.append(worst)

        assert bool(jnp.all(jnp.isfinite(state.pos) & jnp.isfinite(state.vel)))
        # A step does not wrap the positions. The shift does, and the energy
        # does not see it.
        assert bool(jnp.any((state.pos < 0.0) | (state.pos >= box)))
        wrapped, _ = system.domain.shift(state, system)
        assert bool(jnp.all((wrapped.pos >= 0.0) & (wrapped.pos < box)))
        np.testing.assert_allclose(
            compute_potential_energy(wrapped, system),
            compute_potential_energy(state, system),
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            jnp.sum(state.mass[:, None] * state.vel, axis=0), momentum, atol=1e-10
        )
    # Velocity Verlet: half the time step gives a quarter of the energy error.
    assert errors[0] < 5e-4
    assert errors[1] < 0.4 * errors[0]


def test_neighbor_list_run_matches_the_all_pairs_run():
    lists = ("neighbor_list", "neighbor_list+naive")
    final = {}
    for collider in ("naive", *lists):
        state, system, box = _gas(2, collider)
        state, system = jd.System.step(state, system, n=400)
        system.check_overflow()
        final[collider] = (np.asarray(state.pos), system)
    for collider in lists:
        # The spheres travel through many times the skin, so the list is
        # built again.
        assert int(final[collider][1].collider.n_build_times) > 10
        shift = final[collider][0] - final["naive"][0]
        shift -= box * np.round(shift / box)
        np.testing.assert_allclose(shift, 0.0, atol=1e-9)


def test_free_pair_conserves_linear_and_angular_momentum():
    state = jd.State.create(
        pos=jnp.asarray([[0.0, 0.0, 0.0], [1.6, 0.45, 0.2]]),
        rad=jnp.asarray([0.5, 0.8]),
        vel=jnp.asarray([[1.0, 0.0, 0.0], [-0.7, 0.1, 0.0]]),
        mass=jnp.asarray([1.0, 2.5]),
    )
    material = jd.Material.create("elastic", young=STIFFNESS, poisson=0.3, density=1.0)
    system = jd.System.create(
        state=state,
        dt=1e-3,
        mat_table=jd.MaterialTable.from_materials([material]),
        force_model_type="spring",
    )
    state, system = jd.System.initialize(state, system)

    def momenta(st):
        linear = st.mass[:, None] * st.vel
        return jnp.sum(linear, axis=0), jnp.sum(jnp.cross(st.pos, linear), axis=0)

    linear, angular = momenta(state)
    start = _energy(state, system)
    touched = False
    for _ in range(10):
        state, system = jd.System.step(state, system, n=100)
        touched |= bool(jnp.any(state.force != 0.0))
        np.testing.assert_allclose(momenta(state)[0], linear, atol=1e-12)
        np.testing.assert_allclose(momenta(state)[1], angular, atol=1e-12)
    assert touched
    assert bool(jnp.all(state.force == 0.0))  # the spheres are apart again
    np.testing.assert_allclose(_energy(state, system), start, rtol=2e-4)
