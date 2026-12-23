# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""GPU kernels for variable-length collider traversals, built on Mosaic GPU.

Mosaic GPU is the GPU backend of JAX Pallas. Each kernel is a plain JAX
function for one particle, and :mod:`.mosaic` compiles it, with *any*
``ForceModel`` and ``Domain`` that it calls. CUDA GPUs run the kernels.
CPU, TPU, ROCm, Metal, unsupported primitives, and automatic differentiation
use the Pure-JAX path.

Control activation via :func:`set_pallas_enabled`, :func:`pallas_enabled`, or
the ``JAXDEM_DISABLE_PALLAS=1`` environment variable.
"""

from __future__ import annotations

from .cell import extract_grid_topology, try_pallas_build_pairs, try_pallas_cell_forces
from .config import (
    has_manual_axes,
    is_pallas_enabled,
    pallas_enabled,
    set_pallas_enabled,
)
from .csr import (
    can_use_pallas_csr_forces,
    pallas_csr_forces,
    pallas_remap_csr_history,
)

__all__ = [
    "can_use_pallas_csr_forces",
    "extract_grid_topology",
    "has_manual_axes",
    "is_pallas_enabled",
    "pallas_csr_forces",
    "pallas_enabled",
    "pallas_remap_csr_history",
    "set_pallas_enabled",
    "try_pallas_build_pairs",
    "try_pallas_cell_forces",
]
