# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Static structure of particle configurations."""

from __future__ import annotations

import jax
import jax.numpy as jnp

import operator
from functools import partial

import numpy as np
from numpy.typing import ArrayLike

from ..utils.linalg import norm


@partial(jax.jit, static_argnames=("bins",))
def _distance_histogram(
    positions: jax.Array, box: jax.Array, width: float, bins: int, weight: jax.Array
) -> jax.Array:
    """Weighted number of ordered pairs in each distance bin, over all frames."""

    def one_copy(pos: jax.Array, lengths: jax.Array) -> jax.Array:
        separation = pos[:, None] - pos[None]
        separation = separation - lengths * jnp.round(separation / lengths)
        index = jnp.minimum(norm(separation) / width, bins).astype(int)
        return jnp.zeros(bins + 1, weight.dtype).at[index].add(weight)[:-1]

    def one_frame(total: jax.Array, pos: jax.Array) -> tuple[jax.Array, None]:
        return total + jax.vmap(one_copy)(pos, box), None

    start = jnp.zeros((positions.shape[1], bins), weight.dtype)
    return jax.lax.scan(one_frame, start, positions)[0]


def radial_distribution(
    positions: ArrayLike,
    box: ArrayLike,
    *,
    r_max: float,
    bins: int = 200,
    mask: ArrayLike | None = None,
    other: ArrayLike | None = None,
) -> tuple[np.ndarray, jax.Array]:
    """Radial distribution function in a periodic box, averaged over frames.

    Parameters
    ----------
    positions : array_like
        Shape ``(frames, ..., N, dim)``. Axes between the frames and the
        particles are independent copies and stay in the result.
    box : array_like
        Box lengths, shape ``(dim,)``, or ``(..., dim)`` for copies of
        different size.
    r_max : float
        Largest distance, at most half of the shortest box length.
    bins : int
        Number of distance bins.
    mask, other : array_like, optional
        Particles of shape ``(N,)`` at the two ends of each pair, such as two
        species. ``mask`` defaults to all particles and ``other`` to ``mask``.

    Returns
    -------
    r : numpy.ndarray
        Bin centers, shape ``(bins,)``.
    g : jax.Array
        Distribution of shape ``(..., bins)``, one for an ideal gas. It is NaN
        where no pair exists, as for one particle: the ratio of zero pairs to
        the zero pairs of the ideal gas has no value.

    Raises
    ------
    ValueError
        If ``positions`` has no frame axis, no frame or no particle, if its
        last axis is not 2 or 3 long, if ``r_max`` is not positive, or if
        ``bins`` is not a whole number of at least 1.
    """
    positions = jnp.asarray(positions)
    if positions.ndim < 3 or positions.shape[0] == 0 or positions.shape[-2] == 0:
        raise ValueError(
            "positions must have shape (frames, ..., N, dim) with at least one "
            f"frame and one particle, got {positions.shape}"
        )
    if positions.shape[-1] not in (2, 3):
        # The volume of a shell below is the one of a disk or of a ball.
        raise ValueError(
            "positions must have 2 or 3 coordinates for each particle, got "
            f"{positions.shape[-1]}"
        )
    try:
        bins = operator.index(bins)
    except TypeError:
        raise ValueError(f"bins must be a whole number, got {bins!r}") from None
    if bins < 1:
        raise ValueError(f"bins must be at least 1, got {bins}")
    if not r_max > 0:
        raise ValueError(f"r_max must be positive, got {r_max}")
    frames, *batch, n, dim = positions.shape
    box = jnp.broadcast_to(jnp.asarray(box), (*batch, dim)).reshape(-1, dim)
    if r_max > 0.5 * float(jnp.min(box)) * (1 + 1e-6):
        raise ValueError("r_max must not exceed half of the shortest box length")
    one = np.ones(n, bool) if mask is None else np.asarray(mask, bool)
    two = one if other is None else np.asarray(other, bool)
    weight = (one[:, None] & two[None]) & ~np.eye(n, dtype=bool)
    counts = _distance_histogram(
        positions.reshape(frames, -1, n, dim),
        box,
        r_max / bins,
        bins,
        jnp.asarray(weight, dtype=float),
    )
    edges = np.linspace(0.0, r_max, bins + 1)
    ball = np.pi * edges**2 if dim == 2 else 4.0 / 3.0 * np.pi * edges**3
    ideal = frames * weight.sum() * np.diff(ball) / jnp.prod(box, axis=-1)[:, None]
    return 0.5 * (edges[1:] + edges[:-1]), (counts / ideal).reshape(*batch, bins)
