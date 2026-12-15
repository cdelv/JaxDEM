# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Correlation functions and structure against direct loops and known cases."""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import j0, j1

from jaxdem.analysis import (
    cage_relative,
    chi4,
    correlate,
    isf,
    log_steps,
    msd,
    overlap,
    radial_distribution,
    unwrap_angles,
)
from jaxdem.analysis.bessel import j0 as jax_j0


def _walk(frames, shape, seed=0):
    return np.random.default_rng(seed).normal(0, 0.3, (frames, *shape)).cumsum(0)


def _looped(value, pos, steps, lag, mask):
    """Particle averages of ``value`` for every pair of frames ``lag`` apart."""
    return np.array(
        [
            value(pos[j] - pos[i])[..., mask].mean(-1)
            for i in range(len(steps))
            for j in range(len(steps))
            if steps[j] - steps[i] == lag
        ]
    )


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("uneven", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_correlations_match_direct_loops(dim, uneven, masked):
    steps = log_steps(60, 20, per_decade=5) if uneven else 3 * np.arange(25)
    pos = _walk(len(steps), (2, 7, dim))
    mask = np.arange(7) % 2 == 0 if masked else np.ones(7, bool)
    k = 2.0
    cases = [
        (msd, {}, lambda dr: (dr**2).sum(-1)),
        (
            isf,
            {"k": k},
            lambda dr: (j0 if dim == 2 else lambda x: np.sinc(x / np.pi))(
                k * np.linalg.norm(dr, axis=-1)
            ),
        ),
        (overlap, {"cutoff": 0.8}, lambda dr: np.linalg.norm(dr, axis=-1) < 0.8),
    ]
    for kernel, params, value in cases:
        result = correlate(
            kernel, pos, steps, mask=mask if masked else None, batch_size=5, **params
        )
        assert result.mean.shape == (len(result.lags), 2)
        for b, lag in enumerate(result.lags):
            direct = _looped(value, pos, steps, lag, mask)
            assert result.counts[b] == len(direct)
            np.testing.assert_allclose(result.mean[b], direct.mean(0), atol=2e-6)
            np.testing.assert_allclose(result.variance[b], direct.var(0), atol=2e-6)


def test_lags_and_starts_are_chosen_from_the_frames():
    steps = log_steps(1000, 100)
    assert steps[0] == 0 and steps[-1] == 1000 and np.all(np.diff(steps) > 0)
    assert set(range(0, 1001, 100)) <= set(steps.tolist())
    pos = _walk(len(steps), (3, 2))
    result = correlate(msd, pos, steps, max_starts=4)
    assert result.lags[0] == 1 and result.lags[-1] > 500
    assert 20 <= len(result.lags) <= 35
    assert result.counts.max() == 4 and result.counts.min() >= 1
    np.testing.assert_array_equal(
        correlate(msd, pos, steps, lags=[500, 100]).lags, [100, 500]
    )
    with pytest.raises(ValueError, match="steps apart"):
        correlate(msd, pos, steps, lags=[1001])
    with pytest.raises(ValueError, match="increase"):
        correlate(msd, pos, steps[::-1])


def test_scattering_function_accepts_several_wavenumbers():
    velocity = np.array([[1.7, 0.3], [-0.3, 0.3], [0.2, -2.0]])
    pos = np.arange(4)[:, None, None] * velocity
    k = np.array([0.0, 4.9, 5.1, 10.0])
    result = correlate(isf, pos, lags=[2], k=jnp.asarray(k))
    expected = j0(2 * np.linalg.norm(velocity, axis=-1)[:, None] * k).mean(0)
    np.testing.assert_allclose(result.mean[0], expected, atol=2e-6)
    x = jnp.array([0.0, 4.99, 5.01, 11.0])
    np.testing.assert_allclose(jax_j0(x), j0(np.asarray(x)), atol=1e-6)
    np.testing.assert_allclose(
        jax.vmap(jax.grad(jax_j0))(x), -j1(np.asarray(x)), atol=2e-6
    )


def test_chi4_pools_the_fluctuations_of_starts_and_copies():
    pos = _walk(30, (4, 50, 2), seed=2)
    result = correlate(overlap, pos, cutoff=0.7, lags=[1, 5])
    for b, lag in enumerate((1, 5)):
        q = (np.linalg.norm(pos[lag:] - pos[:-lag], axis=-1) < 0.7).mean(-1)
        assert float(chi4(result, 50)[b]) == pytest.approx(50 * q.var(), rel=1e-6)


def test_cage_relative_motion_ignores_what_the_neighbors_share():
    rng = np.random.default_rng(1)
    box = np.array([9.0, 7.0])
    start = rng.uniform(0, 1, (2, 40, 2)) * box + rng.integers(-2, 3, (2, 40, 2)) * box
    end = start + rng.normal(0, 0.2, start.shape)
    moved = np.asarray(cage_relative(jnp.asarray(start), jnp.asarray(end), box, 2.0))
    for s in range(2):
        for i in range(40):
            dr = start[s] - start[s, i]
            dr -= box * np.round(dr / box)
            near = np.linalg.norm(dr, axis=-1) < 2.0
            near[i] = False
            shared = (end[s] - start[s])[near].mean(0) if near.any() else 0.0
            np.testing.assert_allclose(moved[s, i], end[s, i] - shared, atol=1e-12)
    # A uniform drift vanishes for every particle that has a neighbor.
    pos = start[0] + np.arange(5)[:, None, None] * np.array([0.4, -0.1])
    result = correlate(msd, pos, cage={"box": jnp.asarray(box), "cutoff": 4.0})
    np.testing.assert_allclose(result.mean, 0.0, atol=1e-20)


@pytest.mark.parametrize("dim", [2, 3])
def test_radial_distribution_counts_neighbors(dim):
    rng = np.random.default_rng(3)
    box = np.array([6.0, 7.0, 8.0])[:dim]
    pos = rng.uniform(0, 1, (200, 2, 60, dim)) * box
    r, g = radial_distribution(pos, box, r_max=3.0, bins=12)
    assert g.shape == (2, 12)
    np.testing.assert_allclose(g[:, 3:], 1.0, atol=0.08)  # an ideal gas

    big = np.arange(60) < 20
    for mask, other in ((big, None), (big, ~big)):
        ends = mask if other is None else other
        _, g = radial_distribution(pos, box, r_max=3.0, bins=12, mask=mask, other=other)
        dr = pos[:, :, :, None] - pos[:, :, None]
        dr -= box * np.round(dr / box)
        distance = np.linalg.norm(dr, axis=-1)[
            ..., mask[:, None] & ends & ~np.eye(60, dtype=bool)
        ]
        edges = np.linspace(0, 3, 13)
        counts = np.stack([np.histogram(distance[:, s], edges)[0] for s in range(2)])
        ball = (np.pi if dim == 2 else 4 / 3 * np.pi) * edges**dim
        ideal = distance[:, 0].size * np.diff(ball) / np.prod(box)
        np.testing.assert_allclose(g, counts / ideal, rtol=1e-9)
    with pytest.raises(ValueError, match="half"):
        radial_distribution(pos, box, r_max=3.1)


def test_rotation_angles_unwrap_branch_crossings_and_quaternion_signs():
    angle = np.deg2rad([170, 210, 260, 310, 370])[:, None] + np.array([0.0, 0.2])
    sign = np.array([1, -1, 1, -1, 1])[:, None]
    w = (sign * np.cos(angle / 2))[..., None]
    xyz = np.zeros((5, 2, 3))
    xyz[..., 2] = sign * np.sin(angle / 2)
    unwrapped = unwrap_angles(jnp.asarray(w), jnp.asarray(xyz))
    np.testing.assert_allclose(unwrapped[..., 0], angle, atol=1e-9)
    turn = np.deg2rad(200)
    result = correlate(msd, unwrapped, lags=[4])
    np.testing.assert_allclose(result.mean, [turn**2], rtol=1e-9)
    result = correlate(isf, unwrapped, lags=[4], k=2.0)
    np.testing.assert_allclose(result.mean, [np.cos(2 * turn)], atol=1e-9)
