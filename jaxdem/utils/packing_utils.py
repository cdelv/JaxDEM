# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Utility functions for calculating and changing the packing fraction."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from dataclasses import dataclass
from enum import IntEnum
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from ..minimizers import TerminationReason

if TYPE_CHECKING:
    from ..state import State
    from ..system import System


@jax.jit
def compute_particle_volume(
    state: State,
) -> jax.Array:  # This is not the proper instantaneous volume for DPs
    """Return the total particle volume."""
    seg = jax.ops.segment_max(state.volume, state.clump_id, num_segments=state.N)
    return jnp.sum(jnp.maximum(seg, 0.0))


@jax.jit
def compute_packing_fraction(state: State, system: System) -> jax.Array:
    """Return the packing fraction ``total_particle_volume / box_volume``.

    The box volume is ``prod(system.domain.box_size)``, independent of its anchor.
    """
    return compute_particle_volume(state) / jnp.prod(system.domain.box_size)


def _host_body_grouping(clump_id: Any, bond_id: Any) -> Any:
    """Host-side per-particle body labels (int32, shape ``(N,)``).

    Uses the connected components of the bond graph together with clump
    membership when the state contains DPs, otherwise falls back to
    ``clump_id``. A clump with a bonded member is thus one body with the
    particles it is bonded to: the bond graph alone splits the clump. The
    function flattens batch/trajectory leading dimensions (the bond topology
    is static across a batch).
    """
    import numpy as np

    from .contacts import _body_labels
    from .particle_creation import _bond_graph_components

    clump_ids_np = np.asarray(clump_id)
    bond_ids_np = np.asarray(bond_id)
    n = clump_ids_np.shape[-1]

    # Flatten batch/trajectory dimensions if present
    clump_ids_np = clump_ids_np.reshape(-1, n)[0]
    bond_ids_np = bond_ids_np.reshape(-1, n, bond_ids_np.shape[-1])[0]

    n_unique_bond, _ = _bond_graph_components(bond_ids_np)
    has_dps = n_unique_bond < n

    if has_dps:
        return _body_labels(clump_ids_np, bond_ids_np)
    return clump_ids_np.astype(np.int32)


@jax.jit
def _scale_to_packing_fraction_grouped(
    state: State, system: System, new_packing_fraction: float, group_id: jax.Array
) -> tuple[State, System]:
    """Rescale the box (preserving its aspect ratio) to ``new_packing_fraction``.

    ``group_id`` is the per-particle body label (see :func:`_host_body_grouping`).
    It is an argument so callers running compression/jamming loops can compute
    it once (the bond topology is static) instead of paying a host callback
    per iteration.
    """
    # All box dimensions are scaled by a single common factor so anisotropic
    # boxes keep their aspect ratio and positions stay inside the box. The
    # domain moves each body about the anchor, keeps body sizes, and advances
    # any pair history for the affine step.
    box_size = system.domain.box_size
    scale_factor = (
        compute_particle_volume(state) / (new_packing_fraction * jnp.prod(box_size))
    ) ** (1.0 / state.dim)
    return system.domain.resize(state, system, box_size * scale_factor, group_id)


@jax.jit
def scale_to_packing_fraction(
    state: State,
    system: System,
    new_packing_fraction: float,
    *,
    group_id: jax.Array | None = None,
) -> tuple[State, System]:
    """Rescale the box to ``new_packing_fraction``, preserving its aspect ratio.

    ``group_id`` optionally supplies integer body labels of shape ``(N,)``
    in ``[0, N)``. Members with the same label translate together. Use clump
    labels for rigid bodies and bond-graph connected components for deformable
    bodies. Reindex labels after particle reordering and recompute them whenever
    body membership or bond topology changes; their correspondence to the current
    state is the caller's responsibility.

    Without labels, a host callback derives them from the current state. Pass
    precomputed labels for repeated rescaling or device-only execution. This
    function acts on one snapshot; use ``jax.vmap`` for independent snapshots,
    mapping their labels too when topology differs, or broadcasting one label
    array when topology is shared. The callback convenience path uses sequential
    callbacks under ``vmap``.

    Raises
    ------
    ValueError
        If ``new_packing_fraction`` is empty.
    """
    if jnp.size(new_packing_fraction) == 0:  # a shape: known at trace time
        raise ValueError(
            "new_packing_fraction must be a number, got an empty value of "
            f"shape {jnp.shape(new_packing_fraction)}."
        )
    if group_id is None:
        group_id = jax.pure_callback(
            _host_body_grouping,
            jax.ShapeDtypeStruct((state.N,), jnp.int32),  # type: ignore[no-untyped-call]
            state.clump_id,
            state.bond_id,
            vmap_method="sequential",
        )
    else:
        group_id = jnp.asarray(group_id)
        if group_id.shape != (state.N,) or not jnp.issubdtype(
            group_id.dtype, jnp.integer
        ):
            raise ValueError("group_id must be an integer array of shape (N,).")
    return _scale_to_packing_fraction_grouped(
        state, system, new_packing_fraction, group_id
    )


class CompressionReason(IntEnum):
    """Why quasistatic compression stopped."""

    MAX_STEPS = 0
    TARGET_REACHED = 1
    MINIMIZATION_FAILED = 2


@dataclass(frozen=True)
class CompressionResult:
    """Compression output; four-value unpacking remains supported.

    ``minimizer_reason`` distinguishes exhaustion, nonfinite values, and
    search overflow when ``reason`` is ``MINIMIZATION_FAILED``. If the first
    relaxation fails, no accepted energy exists and ``energy`` is NaN.
    """

    state: State
    system: System
    packing_fraction: jax.Array
    energy: jax.Array
    steps: int
    reason: CompressionReason
    minimizer_reason: TerminationReason

    @property
    def converged(self) -> bool:
        """Whether ``reason`` is ``CompressionReason.TARGET_REACHED``."""
        return self.reason == CompressionReason.TARGET_REACHED

    def __iter__(self) -> Iterator[Any]:
        yield self.state
        yield self.system
        yield self.packing_fraction
        yield self.energy

    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int | slice) -> Any:
        return tuple(self)[index]


def quasistatic_compress_to_packing_fraction(
    state: State,
    system: System,
    target_phi: float,
    *,
    step: float = 1e-3,
    phi_tolerance: float = 1e-10,
    force_tol: float = 1e-12,
    torque_tol: float | None = None,
    max_n_min_steps_per_outer: int = 1_000_000,
    max_n_outer_steps: int = 1_000_000,
    progress: bool = False,
) -> CompressionResult:
    """Quasi-statically compress (or decompress) toward ``target_phi``.

    Alternates :func:`scale_to_packing_fraction <jaxdem.utils.packing_utils.scale_to_packing_fraction>` with :func:`minimize <jaxdem.minimizers.routines.minimize>` in
    steps no larger than ``step`` in packing fraction. The final step is
    truncated so the target is hit exactly (within ``phi_tolerance``).
    Works in both directions: if ``target_phi > current_phi`` the box
    shrinks and the particles move closer. If ``target_phi <
    current_phi`` the box grows and the system relaxes.

    The function minimizes the state once up front and after each change
    of packing fraction. The returned potential energy can remain positive
    at mechanical equilibrium above jamming.

    Parameters
    ----------
    state, system
        Current state/system. Any domain type that :func:`scale_to_packing_fraction <jaxdem.utils.packing_utils.scale_to_packing_fraction>`
        supports works.
    target_phi
        Target packing fraction.
    step
        Maximum magnitude of the per-outer-step increment in phi. Smaller
        values are more quasistatic (and cost more). 1e-3 is a reasonable
        default for dense compressions.
    phi_tolerance
        Absolute tolerance on the terminal packing fraction. It is at least
        8 machine epsilons of the state's precision times ``target_phi``,
        which is 6e-7 in single precision for a target of 0.62.
    force_tol, torque_tol
        Absolute force and torque tolerances for mechanical relaxation.
    max_n_min_steps_per_outer
        Minimizer steps allowed per minimization (per outer step).
    max_n_outer_steps
        Hard cap on outer iterations (safety net).
    progress
        If ``True`` and ``tqdm`` is importable, wrap the outer loop in a
        progress bar. Otherwise silent.

    Returns
    -------
    CompressionResult
        Inspect ``reason`` and ``minimizer_reason`` before accepting a packing.
        Failure returns the last accepted state/system. Four-value unpacking
        remains available. ``packing_fraction`` is
        ``compute_packing_fraction(state, system)`` at exit. ``energy`` is the
        PE after the last minimization.
    """
    import math

    if not math.isfinite(target_phi) or target_phi <= 0:
        raise ValueError("target_phi must be finite and positive.")
    if not math.isfinite(step) or step == 0:
        raise ValueError("step must be finite and nonzero.")
    if not math.isfinite(phi_tolerance) or phi_tolerance < 0:
        raise ValueError("phi_tolerance must be finite and nonnegative.")
    if (
        isinstance(max_n_outer_steps, bool)
        or not isinstance(max_n_outer_steps, int)
        or max_n_outer_steps < 0
    ):
        raise ValueError("max_n_outer_steps must be a nonnegative Python integer.")

    failure_reasons = (
        TerminationReason.MAX_STEPS,
        TerminationReason.NONFINITE,
        TerminationReason.SEARCH_OVERFLOW,
    )
    result = system.minimize(
        state,
        system,
        max_steps=max_n_min_steps_per_outer,
        force_tol=force_tol,
        torque_tol=torque_tol,
    )
    minimizer_reason = TerminationReason(int(result.reason))
    if minimizer_reason in failure_reasons:
        return CompressionResult(
            state,
            system,
            compute_packing_fraction(state, system),
            jnp.full_like(result.energy, jnp.nan),
            0,
            CompressionReason.MINIMIZATION_FAILED,
            minimizer_reason,
        )
    state, system, _, pe = result
    current_phi = float(compute_packing_fraction(state, system))
    step_mag = abs(float(step))
    group_id = jnp.asarray(_host_body_grouping(state.clump_id, state.bond_id))

    iter_range: Any = range(max_n_outer_steps)
    if progress:
        try:
            from tqdm import tqdm  # type: ignore[import-untyped]

            iter_range = tqdm(iter_range, total=max_n_outer_steps, desc="Compressing")
        except ImportError:
            pass

    # The packing fraction of a state cannot be set closer than a few
    # roundings of its precision, which is above 1e-10 in single precision.
    eps = float(jnp.finfo(state.pos_c.dtype).eps)  # type: ignore[no-untyped-call]
    phi_tolerance = max(phi_tolerance, 8.0 * eps * float(target_phi))
    steps = 0
    reason = CompressionReason.MAX_STEPS
    for _ in iter_range:
        remaining = float(target_phi) - current_phi
        if abs(remaining) <= phi_tolerance:
            break
        delta = (1.0 if remaining > 0.0 else -1.0) * min(step_mag, abs(remaining))
        trial_state, trial_system = _scale_to_packing_fraction_grouped(
            state, system, current_phi + delta, group_id
        )
        result = trial_system.minimize(
            trial_state,
            trial_system,
            max_steps=max_n_min_steps_per_outer,
            force_tol=force_tol,
            torque_tol=torque_tol,
        )
        minimizer_reason = TerminationReason(int(result.reason))
        if minimizer_reason in failure_reasons:
            reason = CompressionReason.MINIMIZATION_FAILED
            break
        state, system, _, pe = result
        current_phi = float(compute_packing_fraction(state, system))
        steps += 1

    if (
        reason != CompressionReason.MINIMIZATION_FAILED
        and abs(target_phi - current_phi) <= phi_tolerance
    ):
        reason = CompressionReason.TARGET_REACHED
    return CompressionResult(
        state,
        system,
        jnp.asarray(current_phi),
        jnp.asarray(pe),
        steps,
        reason,
        minimizer_reason,
    )
