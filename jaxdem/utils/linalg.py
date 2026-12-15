# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Utility functions to help with linear algebra."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from functools import partial


@jax.jit(inline=True)
@partial(jax.named_call, name="utils.harmonic_mean")
def harmonic_mean(a: jax.Array, b: jax.Array) -> jax.Array:
    """Return ``2*a*b/(a+b)`` without dimensionful products; both zero gives zero."""
    zero = (a == 0.0) & (b == 0.0)
    small = jnp.where(jnp.abs(a) < jnp.abs(b), a, b)
    large = jnp.where(jnp.abs(a) < jnp.abs(b), b, a)
    small = jnp.where(zero, 1.0, small)
    large = jnp.where(zero, 1.0, large)
    # Power-of-two scaling keeps both the ratio and its derivatives in range.
    mantissa, exponent = jnp.frexp(large)
    ratio = jnp.ldexp(small, -exponent) / mantissa
    return jnp.where(zero, 0.0, small / (0.5 + 0.5 * ratio))


@jax.jit(inline=True)
@partial(jax.named_call, name="utils.cross")
def cross(a: jax.Array, b: jax.Array) -> jax.Array:
    r"""Computes the cross product of two vectors, 'a' and 'b', along their last axis.

    For 3D vectors (:math:`D=3`), the result is a vector orthogonal to both 'a' and 'b':

    .. math::
        \vec{c} = \vec{a} \times \vec{b} = (a_y b_z - a_z b_y) \mathbf{i} + (a_z b_x - a_x b_z) \mathbf{j} + (a_x b_y - a_y b_x) \mathbf{k}

    For 2D vectors (:math:`D=2`), the result is the scalar magnitude of the 3D cross product:

    .. math::
        c = a_x b_y - a_y b_x

    Parameters
    ----------
    a : jax.Array
        First vector. Shape `(..., D)`, where `D` is the dimension (2 or 3).
    b : jax.Array
        Second vector. Shape `(..., D)`.

    Returns
    -------
    jax.Array
        The cross product.
        - If D=3: shape is `(..., 3)`.
        - If D=2: shape is `(..., 1)`.

    Raises
    ------
    ValueError
        If the last dimension is not 2 or 3, or if the dimensions of 'a' and 'b' do not match.
    """
    if a.shape[-1] != b.shape[-1]:
        raise ValueError(
            f"The last dimension of 'a' ({a.shape[-1]}) must match the last dimension of 'b' ({b.shape[-1]})."
        )

    if a.shape[-1] not in (2, 3):
        raise ValueError(
            f"Cross product is only defined for 2D or 3D vectors. The last dimension of the input array is {a.shape[-1]}."
        )

    if a.shape[-1] == 2:
        return a[..., 0:1] * b[..., 1:2] - a[..., 1:2] * b[..., 0:1]

    ax, ay, az = a[..., 0:1], a[..., 1:2], a[..., 2:3]
    bx, by, bz = b[..., 0:1], b[..., 1:2], b[..., 2:3]
    return jnp.concatenate(
        (ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx), axis=-1
    )


@jax.jit(inline=True)
@partial(jax.named_call, name="utils.dot")
def dot(a: jax.Array, b: jax.Array) -> jax.Array:
    r"""Dot product of vectors along the last axis.

    .. math::
        c = \vec{a} \cdot \vec{b} = \sum_{i} a_i b_i

    Parameters
    ----------
    a : jax.Array
        First vector. Shape `(..., D)`.
    b : jax.Array
        Second vector. Shape `(..., D)`.

    Returns
    -------
    jax.Array
        The dot product. Shape `(...)`.
    """
    if a.ndim > 0 and b.ndim > 0 and a.shape[-1] == b.shape[-1]:
        d = a.shape[-1]
        if d == 3:
            return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]
        if d == 2:
            return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]
    return jnp.vecdot(a, b)


@jax.jit(inline=True)
@partial(jax.named_call, name="utils.norm2")
def norm2(v: jax.Array) -> jax.Array:
    r"""Squared norm of vectors along the last axis.

    .. math::
        \|v\|^2 = \vec{v} \cdot \vec{v} = \sum_{i} v_i^2

    Parameters
    ----------
    v : jax.Array
        Input vector. Shape `(..., D)`.

    Returns
    -------
    jax.Array
        The squared norm. Shape `(...)`.
    """
    return dot(v, v)


def _scaled_vector(v: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Rescale before squaring without differentiating the numerical scale."""
    scale = jax.lax.stop_gradient(jnp.max(jnp.abs(v), axis=-1, initial=0.0))
    scale = jnp.where(scale == 0.0, 1.0, scale)
    return v / scale[..., None], scale


@jax.jit(inline=True)
@partial(jax.named_call, name="utils.norm")
def norm(v: jax.Array) -> jax.Array:
    r"""Norm (magnitude) of vectors along the last axis.

    .. math::
        \|v\| = \sqrt{\sum_{i} v_i^2}

    Parameters
    ----------
    v : jax.Array
        Input vector. Shape `(..., D)`.

    Returns
    -------
    jax.Array
        The norm. Shape `(...)`.
    """
    v, scale = _scaled_vector(v)
    n2 = norm2(v)
    zero = n2 == 0.0
    safe_n2 = jnp.where(zero, 1.0, n2)
    return jnp.where(zero, 0.0, jnp.sqrt(safe_n2) * scale)


@jax.jit(inline=True)
@partial(jax.named_call, name="utils.unit")
def unit(v: jax.Array) -> jax.Array:
    r"""Normalize vectors to unit vectors along the last axis.

    If the vector is zero, the result is zero.

    .. math::
        \hat{v} = \begin{cases} \frac{\vec{v}}{\|v\|} & \text{if } \|v\| > 0 \\ \vec{0} & \text{otherwise} \end{cases}

    Parameters
    ----------
    v : jax.Array
        Input vector. Shape `(..., D)`.

    Returns
    -------
    jax.Array
        Unit vector. Shape `(..., D)`.
    """
    v, _ = _scaled_vector(v)
    n2 = norm2(v)
    safe_n2 = jnp.where(n2 == 0.0, 1.0, n2)
    inv_norm = jax.lax.rsqrt(safe_n2)
    return v * inv_norm[..., None]


@jax.jit(inline=True)
@partial(jax.named_call, name="utils.unit_and_norm")
def unit_and_norm(v: jax.Array) -> tuple[jax.Array, jax.Array]:
    r"""Normalize vectors along the last axis and return both unit vectors and norms.

    Parameters
    ----------
    v : jax.Array
        Input vector. Shape `(..., D)`.

    Returns
    -------
    Tuple[jax.Array, jax.Array]
        A tuple of (unit vectors, norms).
    """
    v, scale = _scaled_vector(v)
    n2 = norm2(v)
    zero = n2 == 0.0
    safe_n2 = jnp.where(zero, 1.0, n2)
    inv_norm = jnp.where(zero, 0.0, jax.lax.rsqrt(safe_n2))
    norm_v = jnp.where(zero, 0.0, jnp.sqrt(safe_n2) * scale)
    return v * inv_norm[..., None], norm_v


def add_lever_torque(torque: jax.Array, arm: jax.Array, force: jax.Array) -> jax.Array:
    """Add the moment ``arm x force`` to the angular components of ``torque``.

    A force law may append extra per-pair channels after its torque. Colliders
    sum them per sphere like the torque itself, and the lever moment is added
    to the leading angular components only, so the extra channels come back
    as plain pair sums.
    """
    lever = cross(arm, force)
    width = lever.shape[-1]
    if torque.shape[-1] == width:
        return torque + lever
    return torque.at[..., :width].add(lever)


@jax.jit(inline=True)
@partial(jax.named_call, name="utils.cross_3X3D_1X2D")
def cross_3X3D_1X2D(w: jax.Array, r: jax.Array) -> jax.Array:
    r"""Compute the cross product of an angular velocity ``w`` and a position
    vector ``r``. The result is the tangential velocity ``v = w x r``.

    For 3D vectors, the function uses the standard 3D cross product:

    .. math::
        \vec{v} = \vec{w} \times \vec{r}

    For 2D vectors, angular velocity :math:`w` is a scalar (z-component) and position :math:`\vec{r}` is 2D:

    .. math::
        \vec{v} = (-w \cdot r_y, \, w \cdot r_x)

    Parameters
    ----------
    w : jax.Array
        Angular velocity. Shape `(..., 3)` in 3D. In 2D, either a true
        scalar (shape `()`) or a trailing singleton axis, shape `(..., 1)`.
        A bare `(N,)` array is rejected.
    r : jax.Array
        Position vector. Shape `(..., 3)` or `(..., 2)`.

    Returns
    -------
    jax.Array
        Tangential velocity. Shape matches `r`.

    Raises
    ------
    ValueError
        If dimensions are incompatible.
    """
    if r.shape[-1] == 2:
        dim_w = w.shape[-1] if w.ndim > 0 else 0
        if dim_w not in (0, 1):
            raise ValueError(
                f"For a 2D position vector (r.shape[-1]=2), angular velocity 'w' must be a scalar or have a last dimension of 1 (representing w_z). Got last dimension: {dim_w}."
            )

        # (0, 0, w_z) x (r_x, r_y, 0) = (-w_z * r_y, w_z * r_x, 0)
        v_x = -w * r[..., 1:2]
        v_y = w * r[..., 0:1]
        return jnp.concatenate([v_x, v_y], axis=-1)

    return cross(w, r)
