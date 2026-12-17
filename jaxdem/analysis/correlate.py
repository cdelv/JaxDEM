# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Averages over pairs of saved frames as functions of their lag time."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from collections.abc import Callable, Mapping
from functools import partial
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from ..utils.linalg import norm2


class Correlation(NamedTuple):
    """Result of :func:`correlate`, with one entry per lag.

    ``mean`` and ``variance`` have shape ``(lags, ...)``, where the trailing
    axes are the batch axes of the trajectory and any axes the kernel adds.
    Both are taken over start frames, after averaging over particles.
    """

    lags: np.ndarray
    mean: jax.Array
    variance: jax.Array
    counts: np.ndarray


def log_steps(
    total: int, period: int, per_decade: int = 10, shortest: int = 1
) -> np.ndarray:
    """Steps at which to save a trajectory of ``total`` steps.

    The spacing is logarithmic from ``shortest`` to ``period`` and starts again
    at the next period, so short lags have one start per period and long lags are
    multiples of the period. Pass ``np.diff(steps, prepend=0)`` as the
    ``strides`` of :meth:`System.trajectory_rollout <jaxdem.system.System.trajectory_rollout>`.
    """
    if not 1 <= shortest <= period <= total:
        raise ValueError("shortest, period and total must increase from 1")
    if not 0 < per_decade < np.inf:
        raise ValueError(f"per_decade must be positive and finite, got {per_decade}")
    points = 1 + int(np.ceil(per_decade * np.log10(period / shortest)))
    offsets = np.rint(np.geomspace(shortest, period, points)).astype(int)
    steps = np.arange(0, total, period)[:, None] + np.append(0, offsets)
    return np.unique(np.append(steps[steps <= total], total))


def _common_lags(steps: np.ndarray, per_decade: int) -> np.ndarray:
    """The lag with the most pairs of frames in each logarithmic interval.

    Lags shorter than the first spacing only join frames of a log sequence
    that happen to be close, and are left out.
    """
    starts = np.unique(np.linspace(0, len(steps) - 1, min(len(steps), 256)).astype(int))
    differences = (steps - steps[starts, None]).ravel()
    lags, counts = np.unique(
        differences[differences >= steps[1] - steps[0]], return_counts=True
    )
    interval = np.floor(per_decade * np.log10(lags) + 0.5)
    order = np.lexsort((-counts, interval))
    return np.sort(lags[order][np.unique(interval[order], return_index=True)[1]])


def _frame_pairs(
    steps: np.ndarray, lags: np.ndarray, max_starts: int | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frames ``(first, second)`` at every lag, and the index of that lag."""
    first, second, index = [], [], []
    for k, lag in enumerate(lags):
        later = np.minimum(np.searchsorted(steps, steps + lag), len(steps) - 1)
        i = np.flatnonzero(steps[later] == steps + lag)
        if max_starts is not None and len(i) > max_starts:
            i = i[np.linspace(0, len(i) - 1, max_starts).astype(int)]
        first.append(i)
        second.append(later[i])
        index.append(np.full(len(i), k))
    return np.concatenate(first), np.concatenate(second), np.concatenate(index)


def cage_relative(
    start: jax.Array, end: jax.Array, box: jax.Array, cutoff: jax.Array
) -> jax.Array:
    """Subtract from ``end`` the mean displacement of each particle's neighbors.

    The neighbors are the particles within ``cutoff`` at ``start``, in a
    periodic box. The result minus ``start`` is the motion relative to the
    cage, without the long-wavelength drift of 2D systems.
    """
    box = jnp.asarray(box)[..., None, None, :]
    separation = start[..., :, None, :] - start[..., None, :, :]
    separation = separation - box * jnp.round(separation / box)
    near = norm2(separation) < cutoff**2
    near = (near & ~jnp.eye(start.shape[-2], dtype=bool)).astype(start.dtype)
    total = jnp.einsum("...ij,...jd->...id", near, end - start)
    return end - total / jnp.maximum(near.sum(-1, keepdims=True), 1)


@partial(jax.jit, static_argnames=("kernel", "batch_size"))
def _pair_means(
    kernel: Callable[..., jax.Array],
    data: Any,
    first: jax.Array,
    second: jax.Array,
    mask: jax.Array | None,
    cage: Mapping[str, Any] | None,
    params: Mapping[str, Any],
    batch_size: int,
) -> jax.Array:
    """Kernel value of every pair of frames, averaged over the particles."""

    def one(pair: tuple[jax.Array, jax.Array]) -> jax.Array:
        start, end = (jax.tree.map(lambda x, f=f: x[f], data) for f in pair)
        axis = jax.tree.leaves(start)[0].ndim - 2
        if cage is not None:
            end = cage_relative(start, end, **cage)
        values = kernel(start, end, **params)
        if not -values.ndim <= axis < values.ndim:
            # Shapes are static: this check runs one time, when jax traces.
            raise ValueError(
                "data must have shape (frames, ..., N, dim): the kernel returned "
                f"shape {values.shape} for one frame, which has no particle axis"
            )
        if mask is None:
            return jnp.mean(values, axis=axis)
        weight = mask.reshape(mask.shape + (1,) * (values.ndim - axis - 1))
        weight = jnp.broadcast_to(weight, values.shape)
        return jnp.sum(weight * values, axis=axis) / jnp.sum(weight, axis=axis)

    return jax.lax.map(one, (first, second), batch_size=batch_size)


def correlate(
    kernel: Callable[..., jax.Array],
    data: Any,
    steps: ArrayLike | None = None,
    *,
    lags: ArrayLike | None = None,
    per_decade: int = 10,
    max_starts: int | None = None,
    mask: ArrayLike | None = None,
    cage: Mapping[str, Any] | None = None,
    batch_size: int | None = None,
    **params: Any,
) -> Correlation:
    """Average a pair function of a trajectory over particles and start frames.

    Parameters
    ----------
    kernel : callable
        ``kernel(start, end, **params)`` takes the data of two frames and
        returns one value per particle, such as :func:`msd <jaxdem.analysis.kernels.msd>`.
        Extra axes may follow the particle axis.
    data : jax.Array or pytree of jax.Array
        Trajectory of shape ``(frames, ..., N, dim)``. Axes between the frames
        and the particles are independent copies and stay in the result.
        Positions must be unwrapped.
    steps : array_like, optional
        Increasing integer step of every frame. Frames may be unevenly spaced.
        Defaults to ``0, 1, 2, ...``.
    lags : array_like, optional
        Lags in steps. By default about ``per_decade`` lags per decade are
        chosen from those that the frames contain. A negative lag gives the
        kernel a later frame as ``start`` and an earlier frame as ``end``.
    per_decade : int, optional
        Number of default lags per decade, used when ``lags`` is not given.
        Must be positive and finite. Default 10.
    max_starts : int, optional
        Largest number of start frames per lag, spread evenly over the run.
        At least 1.
    mask : array_like, optional
        Particles to average over, such as one species, of shape ``(N,)``.
    cage : mapping, optional
        ``{"box": ..., "cutoff": ...}`` replaces the displacements by those
        relative to the neighbors. See :func:`cage_relative`.
    batch_size : int, optional
        Pairs of frames evaluated at once. Lower it to save memory.
    **params
        Passed to ``kernel``.

    Raises
    ------
    ValueError
        If ``data`` holds no array or has no particle axis, if ``steps`` does
        not hold one increasing integer for each of at least two frames, if
        ``lags`` is empty or names a lag that no two frames have, if
        ``per_decade`` is not positive and finite, or if ``max_starts`` is not
        positive.
    """
    data = jax.tree.map(jnp.asarray, data)
    leaves = jax.tree.leaves(data)
    if not leaves:
        raise ValueError("data must hold at least one array")
    frames = len(leaves[0])
    times = np.arange(frames) if steps is None else np.asarray(steps)
    if times.shape != (frames,) or not np.issubdtype(times.dtype, np.integer):
        raise ValueError("steps must hold one integer per frame")
    if frames < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("steps must increase and cover at least two frames")
    if max_starts is not None and max_starts < 1:
        raise ValueError(f"max_starts must be at least 1, got {max_starts}")
    if lags is None:
        if not 0 < per_decade < np.inf:
            raise ValueError(
                f"per_decade must be positive and finite, got {per_decade}"
            )
        chosen = _common_lags(times, per_decade)
    else:
        chosen = np.unique(np.asarray(lags, dtype=int))
        if chosen.size == 0:
            raise ValueError("lags must hold at least one lag")
    first, second, index = _frame_pairs(times, chosen, max_starts)
    counts = np.bincount(index, minlength=len(chosen))
    if np.any(counts == 0):
        raise ValueError(f"no frames are {chosen[counts == 0].tolist()} steps apart")
    if batch_size is None:
        batch_size = 16 if cage is None else 1
    values = _pair_means(
        kernel,
        data,
        jnp.asarray(first),
        jnp.asarray(second),
        None if mask is None else jnp.asarray(mask, dtype=float),
        cage,
        params,
        batch_size,
    )

    def lag_mean(x: jax.Array) -> jax.Array:
        total = jax.ops.segment_sum(x, index, num_segments=len(chosen))
        return total / counts.reshape((-1,) + (1,) * (x.ndim - 1))

    mean = lag_mean(values)
    return Correlation(chosen, mean, lag_mean((values - mean[index]) ** 2), counts)


def chi4(overlap: Correlation, particles: int) -> jax.Array:
    r"""Four-point susceptibility :math:`N (\langle Q^2 \rangle - \langle Q \rangle^2)`.

    ``overlap`` is the result of :func:`correlate` with the kernel
    :func:`overlap <jaxdem.analysis.kernels.overlap>`, and ``particles`` the
    number of particles in each average. The fluctuations are taken over start
    frames and over the copies of a batch together.
    """
    axes = tuple(range(1, overlap.mean.ndim))
    spread = overlap.mean - jnp.mean(overlap.mean, axis=axes, keepdims=True)
    return particles * jnp.mean(overlap.variance + spread**2, axis=axes)
