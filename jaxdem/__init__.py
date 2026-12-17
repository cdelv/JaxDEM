# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""JaxDEM module."""

from __future__ import annotations

from importlib import import_module as _import_module
from importlib.metadata import PackageNotFoundError, version as _package_version
from typing import TYPE_CHECKING, Any

try:
    __version__ = _package_version("JaxDEM")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0+unknown"

from . import utils
from .bonded_forces import BondedForceModel
from .colliders import (
    Collider,
    is_pallas_enabled,
    pallas_enabled,
    set_pallas_enabled,
)
from .domains import Domain
from .factory import Factory
from .forces import (
    ForceManager,
    ForceModel,
    ForceRouter,
    LawCombiner,
)
from .integrators import Integrator, LinearIntegrator, RotationIntegrator
from .material_matchmakers import MaterialMatchmaker
from .materials import Material, MaterialTable
from .minimizers import damped_newtonian, fire, minimize
from .state import BodyTopology, State, body_topology
from .system import System

if TYPE_CHECKING:
    from . import analysis as analysis
    from .writers import (
        CheckpointLoader as CheckpointLoader,
        CheckpointModelLoader as CheckpointModelLoader,
        CheckpointModelWriter as CheckpointModelWriter,
        CheckpointTrainerLoader as CheckpointTrainerLoader,
        CheckpointTrainerWriter as CheckpointTrainerWriter,
        CheckpointWriter as CheckpointWriter,
        H5Writer as H5Writer,
        VTKBaseWriter,
        VTKWriter,
    )


__all__ = [
    "__version__",
    "BondedForceModel",
    "BodyTopology",
    "Collider",
    "Domain",
    "Factory",
    "ForceManager",
    "ForceModel",
    "ForceRouter",
    "H5Writer",
    "Integrator",
    "LawCombiner",
    "LinearIntegrator",
    "Material",
    "MaterialMatchmaker",
    "MaterialTable",
    "is_pallas_enabled",
    "pallas_enabled",
    "set_pallas_enabled",
    "minimize",
    "fire",
    "damped_newtonian",
    "RotationIntegrator",
    "State",
    "System",
    "VTKBaseWriter",
    "VTKWriter",
    "utils",
    "body_topology",
]


# Loaded from ``jaxdem.writers`` at the first access.
_WRITER_NAMES = frozenset(
    {
        "CheckpointLoader",
        "CheckpointModelLoader",
        "CheckpointModelWriter",
        "CheckpointTrainerLoader",
        "CheckpointTrainerWriter",
        "CheckpointWriter",
        "H5Writer",
        "VTKBaseWriter",
        "VTKWriter",
    }
)


def __getattr__(name: str) -> Any:
    if name in _WRITER_NAMES:
        from . import writers

        value = getattr(writers, name)
        globals()[name] = value
        return value
    if name in {"analysis", "writers"}:
        # The import binds the submodule as ``jaxdem.analysis``.
        return _import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    # No import here: ``dir`` must not load ``jaxdem.writers``. As in
    # ``jaxdem.writers``, a checkpoint name is listed only where ``orbax``
    # can be imported.
    lazy = {
        name
        for name in _WRITER_NAMES
        if not name.startswith("Checkpoint") or utils._installed("orbax")
    }
    return sorted(set(globals()) | set(__all__) | lazy | {"analysis", "writers"})
