# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Backend detection, runtime configuration, and ``platform_dependent`` dispatch."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Callable

import jax

try:
    from .mosaic import gpu_map as _gpu_map  # noqa: F401

    _HAS_MOSAIC_GPU = True
except Exception:  # pragma: no cover
    _HAS_MOSAIC_GPU = False

__all__ = [
    "has_manual_axes",
    "is_pallas_enabled",
    "pallas_enabled",
    "platform_dispatch",
    "set_pallas_enabled",
]

_PALLAS_OVERRIDE: bool | None = None


def _env_disables_pallas() -> bool:
    return os.environ.get("JAXDEM_DISABLE_PALLAS", "") == "1"


def _want_pallas() -> bool:
    if _PALLAS_OVERRIDE is not None:
        return _PALLAS_OVERRIDE
    return not _env_disables_pallas()


def _is_cuda(dev: Any) -> bool:
    plat = getattr(dev, "platform", "")
    if plat == "cuda":
        return True
    name = type(dev).__name__.lower()
    return plat == "gpu" and "rocm" not in name and "amd" not in name


def is_pallas_enabled() -> bool:
    """Return ``True`` when the CUDA kernels are available and enabled."""
    if not _HAS_MOSAIC_GPU or not _want_pallas():
        return False
    try:
        return any(_is_cuda(dev) for dev in jax.devices())
    except Exception:
        return False


def set_pallas_enabled(enabled: bool | None, *, clear_caches: bool = True) -> None:
    """Enable, disable, or reset the Pallas (Mosaic GPU) kernels at runtime.

    Parameters
    ----------
    enabled : bool or None
        ``True`` enables the kernels on a CUDA backend, ``False`` forces the
        Pure-JAX implementation everywhere, and ``None`` restores the default
        behavior controlled by the ``JAXDEM_DISABLE_PALLAS`` environment
        variable.
    clear_caches : bool, optional
        When ``True`` (default) and the effective state changes, call
        ``jax.clear_caches()`` so previously compiled ``@jax.jit`` functions
        (such as :meth:`System.step <jaxdem.system.System.step>`) recompile with
        the new backend choice.
    """
    global _PALLAS_OVERRIDE
    prev = is_pallas_enabled()
    _PALLAS_OVERRIDE = None if enabled is None else bool(enabled)
    if clear_caches and is_pallas_enabled() != prev:
        jax.clear_caches()  # type: ignore[no-untyped-call]


@contextmanager
def pallas_enabled(enabled: bool, *, clear_caches: bool = True) -> Iterator[None]:
    """Temporarily enable or disable the Pallas (Mosaic GPU) kernels."""
    prev_override = _PALLAS_OVERRIDE
    set_pallas_enabled(enabled, clear_caches=clear_caches)
    try:
        yield
    finally:
        set_pallas_enabled(prev_override, clear_caches=clear_caches)


def has_manual_axes(*objs: Any) -> bool:
    """Return ``True`` if any array leaf carries manual ``shard_map`` axes."""
    for obj in objs:
        for leaf in jax.tree_util.tree_leaves(obj):
            if hasattr(leaf, "dtype"):
                try:
                    t = jax.typeof(leaf)
                    mat = getattr(t, "manual_axis_type", None)
                    if mat is not None:
                        if (
                            getattr(mat, "varying", None)
                            or getattr(mat, "unreduced", None)
                            or getattr(mat, "reduced", None)
                        ):
                            return True
                    elif getattr(t, "vma", None):
                        return True
                except Exception:
                    pass
    return False


def platform_dispatch(
    pallas_fn: Callable[..., Any], pure_fn: Callable[..., Any], *args: Any
) -> Any:
    """Dispatch to ``pallas_fn`` on CUDA and ``pure_fn`` on all other backends."""
    if not is_pallas_enabled():
        return pure_fn(*args)
    return jax.lax.platform_dependent(*args, default=pure_fn, cuda=pallas_fn)
