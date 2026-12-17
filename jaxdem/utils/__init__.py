# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Utility functions used to set up simulations and analyze the output."""

from __future__ import annotations

from importlib import import_module
from importlib.util import find_spec
from typing import Any

from .angles import angle, angle_x, signed_angle, signed_angle_x
from .clumps import compute_clump_properties
from .contacts import (
    ContactData,
    GroupContactData,
    compute_contact_pressure,
    compute_contact_stress_tensor,
    compute_forces_and_virial,
    compute_fractional_overlap,
    count_contacts,
    count_sphere_contacts,
    get_contacts,
    get_group_contacts,
    get_rattler_ids,
    remove_rattlers,
)
from .dynamical_matrix import (
    bonded_hessian,
    clump_non_bonded_hessian,
    non_bonded_hessian,
    pair_non_bonded_hessian,
    zero_mode_mask,
)
from .environment import (
    advance_action,
    cross_lidar_2d,
    cross_lidar_3d,
    env_step,
    env_trajectory_rollout,
    lidar_2d,
    lidar_3d,
)
from .grid_state import grid_state
from .jamming import (
    JammingInfo,
    JamReason,
    JamResult,
    jam_band,
    jam_bisection,
)
from .linalg import cross, cross_3X3D_1X2D, dot, norm, norm2, unit, unit_and_norm
from .meshes import (
    generate_arclength_mesh,
    generate_faceted_mesh,
    generate_fibonacci_sphere_mesh,
    generate_helix_mesh,
    generate_icosphere_mesh,
    generate_thomson_mesh,
    generate_torus_mesh,
)
from .neighbor_list_sizing import (
    CandidateStatistics,
    NeighborCapacityEstimate,
    estimate_neighbor_capacity,
    measure_neighbor_candidates,
)
from .packing_utils import (
    CompressionReason,
    CompressionResult,
    compute_packing_fraction,
    compute_particle_volume,
    quasistatic_compress_to_packing_fraction,
    scale_to_packing_fraction,
)
from .quaternion import Quaternion
from .post_processing import (
    ClumpContactNetwork,
    PackingAnalysis,
    PackingData,
    SphereContactNetwork,
    analyze_packing,
)
from .randomize_orientations import randomize_orientations
from .serialization import decode_callable, encode_callable
from .thermal import (
    compute_energy,
    compute_potential_energy,
    compute_rotational_kinetic_energy,
    compute_rotational_kinetic_energy_per_particle,
    compute_temperature,
    compute_translational_kinetic_energy,
    compute_translational_kinetic_energy_per_particle,
    scale_to_temperature,
    set_temperature,
)


def _installed(package: str) -> bool:
    """Whether ``package`` can be imported. It is not imported."""
    try:
        return find_spec(package) is not None
    except (ImportError, ValueError):
        return False


__all__ = [
    "advance_action",
    "CandidateStatistics",
    "ClumpContactNetwork",
    "CompressionReason",
    "CompressionResult",
    "ContactData",
    "GroupContactData",
    "JamReason",
    "JamResult",
    "JammingInfo",
    "NeighborCapacityEstimate",
    "PackingAnalysis",
    "PackingData",
    "Quaternion",
    "SphereContactNetwork",
    "analyze_packing",
    "angle",
    "angle_x",
    "bonded_hessian",
    "clump_non_bonded_hessian",
    "compute_clump_properties",
    "compute_contact_pressure",
    "compute_contact_stress_tensor",
    "compute_energy",
    "compute_forces_and_virial",
    "compute_fractional_overlap",
    "compute_packing_fraction",
    "compute_particle_volume",
    "compute_potential_energy",
    "compute_rotational_kinetic_energy",
    "compute_rotational_kinetic_energy_per_particle",
    "compute_temperature",
    "compute_translational_kinetic_energy",
    "compute_translational_kinetic_energy_per_particle",
    "count_contacts",
    "count_sphere_contacts",
    "cross",
    "cross_3X3D_1X2D",
    "cross_lidar_2d",
    "cross_lidar_3d",
    "decode_callable",
    "dot",
    "encode_callable",
    "env_step",
    "env_trajectory_rollout",
    "estimate_neighbor_capacity",
    "generate_arclength_mesh",
    "generate_faceted_mesh",
    "generate_fibonacci_sphere_mesh",
    "generate_helix_mesh",
    "generate_icosphere_mesh",
    "generate_thomson_mesh",
    "generate_torus_mesh",
    "get_contacts",
    "get_group_contacts",
    "get_rattler_ids",
    "grid_state",
    "jam_band",
    "jam_bisection",
    "lidar_2d",
    "lidar_3d",
    "measure_neighbor_candidates",
    "non_bonded_hessian",
    "norm",
    "norm2",
    "pair_non_bonded_hessian",
    "quasistatic_compress_to_packing_fraction",
    "randomize_orientations",
    "remove_rattlers",
    "scale_to_packing_fraction",
    "scale_to_temperature",
    "set_temperature",
    "signed_angle",
    "signed_angle_x",
    "unit",
    "unit_and_norm",
    "zero_mode_mask",
]


# Loaded at the first access: they need the optional ``h5py`` package.
_LAZY = {
    "h5": ".h5",
    "load_legacy": ".load_legacy",
    "load": ".h5",
    "save": ".h5",
    "load_legacy_dp": ".load_legacy",
    "load_legacy_simulation": ".load_legacy",
    "load_legacy_state": ".load_legacy",
    "load_legacy_system": ".load_legacy",
}


def __getattr__(name: str) -> Any:
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        module = import_module(module_name, __name__)
        value = module if name in {"h5", "load_legacy"} else getattr(module, name)
    except ModuleNotFoundError as exc:
        if exc.name == "h5py":
            raise ImportError(
                "HDF5 support requires pip install 'JaxDEM[io]'."
            ) from exc
        raise
    globals()[name] = value
    return value


# The lazy names are public only where ``h5py`` is installed. A star import,
# ``help`` and ``inspect.getmembers`` read each name of ``__all__`` and of
# ``dir()``, and must keep working on an installation without the ``io`` extra.
_HAS_H5PY = _installed("h5py")
if _HAS_H5PY:
    __all__ += sorted(set(_LAZY) - {"h5", "load_legacy"})


def __dir__() -> list[str]:
    lazy = set(_LAZY) if _HAS_H5PY else set()
    return sorted(set(globals()) | set(__all__) | lazy)
