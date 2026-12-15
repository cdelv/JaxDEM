# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Functions of two frames for :func:`correlate <jaxdem.analysis.correlate.correlate>`.

Each takes the positions of two frames, of shape ``(..., N, dim)``, and returns
one value per particle. They act on displacements only, so unwrapped angles of
shape ``(..., N, 1)`` work too.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..utils.linalg import norm, norm2
from .bessel import j0


def msd(start: jax.Array, end: jax.Array) -> jax.Array:
    """Squared displacement."""
    return norm2(end - start)


def isf(start: jax.Array, end: jax.Array, *, k: jax.Array) -> jax.Array:
    r"""Self intermediate scattering function at wavenumber ``k``.

    This is :math:`\cos(\mathbf k \cdot \Delta\mathbf r)` averaged over the
    directions of :math:`\mathbf k`: :math:`J_0(kr)` in 2D and
    :math:`\sin(kr)/kr` in 3D. An array ``k`` adds a trailing axis.
    """
    dim = start.shape[-1]
    k = jnp.asarray(k)
    distance = norm(end - start)
    x = distance * k if k.ndim == 0 else distance[..., None] * k
    if dim == 1:
        return jnp.cos(x)
    if dim == 2:
        return j0(x)
    return jnp.sinc(x / jnp.pi)


def overlap(start: jax.Array, end: jax.Array, *, cutoff: jax.Array) -> jax.Array:
    """One for a particle that moved less than ``cutoff``, else zero."""
    return (norm2(end - start) < cutoff**2).astype(start.dtype)


def unwrap_angles(w: jax.Array, xyz: jax.Array) -> jax.Array:
    """Cumulative 2D rotation angle of a quaternion trajectory.

    Takes ``state.q.w`` and ``state.q.xyz`` with a leading frame axis and
    returns angles of shape ``(frames, ..., N, 1)``.
    """
    angle = 2.0 * jnp.arctan2(xyz[..., 2:], w)
    turn = jnp.diff(angle, axis=0, prepend=angle[:1])
    turn = (turn + jnp.pi) % (2 * jnp.pi) - jnp.pi
    return angle[:1] + jnp.cumsum(turn, axis=0)
