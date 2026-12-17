# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Interface for defining data writers.

This module provides the high-level VTKWriter, H5Writer, and CheckpointWriter
front ends.
It also provides the VTKBaseWriter plugin interface and concrete writers
(e.g., VTKSpheresWriter, VTKDomainWriter) that export JAX-based simulation
snapshots to files.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..factory import Factory
from ..utils import _installed

if TYPE_CHECKING:
    from ..state import State
    from ..system import System


def _report_missing_vtk(write: Callable[..., None]) -> Callable[..., None]:
    """Give ``write`` the message of :class:`VTKWriter` when ``vtk`` is absent."""

    @wraps(write)
    def guarded(*args: Any, **kw: Any) -> None:
        try:
            write(*args, **kw)
        except ModuleNotFoundError as exc:
            if exc.name in {"vtk", "vtkmodules"}:
                raise ImportError(
                    "VTK output requires pip install 'JaxDEM[io]'."
                ) from exc
            raise

    setattr(guarded, "_reports_missing_vtk", True)
    return guarded


@dataclass(slots=True)
class VTKBaseWriter(Factory, ABC):
    """Abstract base class for writers that output simulation data.

    Concrete subclasses implement the `write` method to convert a snapshot
    (:class:`jaxdem.State <jaxdem.state.State>`, :class:`jaxdem.System <jaxdem.system.System>` pair) into a specific file format.

    Example
    --------
    To define a custom VTK writer, inherit from `VTKBaseWriter` and implement its abstract methods:

    >>> @VTKBaseWriter.register("my_custom_vtk_writer")
    ... @dataclass(slots=True)
    ... class MyCustomVTKWriter(VTKBaseWriter):
    ...     ...

    """

    def __init_subclass__(cls, **kw: Any) -> None:
        # Each concrete writer imports ``vtk`` inside its ``write``. A direct
        # call does not pass through VTKWriter, which checks for the package,
        # so the check is added here, one time for each ``write``
        # (``dataclass(slots=True)`` builds each class a second time, which
        # is also why ``super`` takes the class by name).
        super(VTKBaseWriter, cls).__init_subclass__(**kw)
        write = cls.__dict__.get("write")
        if isinstance(write, classmethod) and not hasattr(
            write.__func__, "_reports_missing_vtk"
        ):
            setattr(cls, "write", classmethod(_report_missing_vtk(write.__func__)))

    @classmethod
    def is_active(cls, state: State, system: System) -> bool:
        """Check whether this writer has data to write for the given state and system."""
        return True

    @staticmethod
    def _write_polydata(
        poly: Any, filename: Path, binary: bool, *, label: str = "VTK writer"
    ) -> None:
        """Shared epilogue: write a ``vtkPolyData`` object to ``filename``.

        Parameters
        ----------
        poly : vtk.vtkPolyData
            The polydata object to write.
        filename : Path
            Target path of the ``.vtp`` file.
        binary : bool
            If True, write compressed binary. If False, write ASCII.
        label : str
            Human-readable writer name used in the error message.
        """
        import vtk  # type: ignore[import-untyped]

        writer = vtk.vtkXMLPolyDataWriter()
        writer.SetFileName(str(filename))
        writer.SetInputData(poly)
        if binary:
            writer.SetDataModeToAppended()
            compressor = vtk.vtkZLibDataCompressor()
            writer.SetCompressor(compressor)
        else:
            writer.SetDataModeToAscii()
        ok = writer.Write()
        if ok != 1:
            raise RuntimeError(f"{label} failed")

    @classmethod
    @abstractmethod
    def write(
        cls,
        state: State,
        system: System,
        filename: Path,
        binary: bool,
    ) -> None:
        """Write information from a simulation snapshot to a VTK PolyData file.

        Concrete writers implement this method.
        :class:`VTKWriter <jaxdem.writers.vtk_writer.VTKWriter>` converts all
        JAX arrays to NumPy arrays before it calls `write`. The writers of
        JaxDEM also accept JAX arrays in a direct call, with a `state` and a
        `system` that have no leading axes. A direct call writes the positions
        as they are: only ``VTKWriter`` wraps them into the domain first.

        Parameters
        ----------
        state : State
            The simulation :class:`jaxdem.State <jaxdem.state.State>` snapshot to write.
        system : System
            The simulation :class:`jaxdem.System <jaxdem.system.System>` configuration.
        filename : Path
            Target path of the VTK file. The caller guarantees that the
            parent directory exists.
        binary : bool
            If `True`, write the VTK file in binary mode. If `False`,
            write it in ASCII (human-readable) mode.

        """
        raise NotImplementedError


if TYPE_CHECKING:
    from .checkpoints import (
        CheckpointLoader as CheckpointLoader,
        CheckpointModelLoader as CheckpointModelLoader,
        CheckpointModelWriter as CheckpointModelWriter,
        CheckpointTrainerLoader as CheckpointTrainerLoader,
        CheckpointTrainerWriter as CheckpointTrainerWriter,
        CheckpointWriter as CheckpointWriter,
    )

from .h5_writer import H5Writer
from .vtk_deformable_particle_writer import (
    VTKDeformableEdgeAdjacenciesWriter,
    VTKDeformableEdgesWriter,
    VTKDeformableElementsWriter,
)
from .vtk_domain_writer import VTKDomainWriter
from .vtk_facets_writer import VTKFacetsWriter
from .vtk_spheres_writer import VTKFacetSpheresWriter, VTKSpheresWriter
from .vtk_writer import VTKWriter

__all__ = [
    "H5Writer",
    "VTKBaseWriter",
    "VTKDeformableEdgeAdjacenciesWriter",
    "VTKDeformableEdgesWriter",
    "VTKDeformableElementsWriter",
    "VTKDomainWriter",
    "VTKSpheresWriter",
    "VTKFacetSpheresWriter",
    "VTKFacetsWriter",
    "VTKWriter",
]


# Loaded at the first access: they need the optional ``orbax`` package.
_CHECKPOINT_NAMES = frozenset(
    {
        "CheckpointLoader",
        "CheckpointModelLoader",
        "CheckpointModelWriter",
        "CheckpointTrainerLoader",
        "CheckpointTrainerWriter",
        "CheckpointWriter",
    }
)


def __getattr__(name: str) -> Any:
    if name in _CHECKPOINT_NAMES:
        try:
            from . import checkpoints
        except ModuleNotFoundError as exc:
            if exc.name is not None and exc.name.startswith("orbax"):
                raise ImportError(
                    "Checkpoint support requires pip install 'JaxDEM[io]'."
                ) from exc
            raise
        value = getattr(checkpoints, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    # The checkpoint names are listed only where ``orbax`` is installed.
    # ``help`` and ``inspect.getmembers`` read each listed name, and must keep
    # working on an installation without the ``io`` extra.
    lazy = _CHECKPOINT_NAMES if _installed("orbax") else frozenset()
    return sorted(set(globals()) | set(__all__) | lazy)
