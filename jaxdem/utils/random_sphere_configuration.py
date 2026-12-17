# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Generate random, energy-minimized sphere configurations in 2D or 3D."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from typing import Any
from collections.abc import Sequence

import numpy as np

from ..factory import _normalize_key
from ..materials import Material, MaterialTable
from ..material_matchmakers import MaterialMatchmaker
from ..state import State, _hypersphere_volume
from ..system import System
from ..minimizers import TerminationReason, fire


def _broadcast(arr: Any, is_scalar: bool) -> jax.Array:
    arr = jnp.asarray(arr)
    if arr.ndim == 0 and not is_scalar:
        raise ValueError("This is not a scalar array!")
    if arr.ndim == 0:
        return arr.reshape(1, 1)
    if arr.ndim == 1:
        if is_scalar:
            return arr[:, None]
        return arr[None, :]
    return arr


def _broadcast_system_axis(arr: jax.Array, size: int, name: str) -> jax.Array:
    if arr.shape[0] not in (size, 1):
        raise ValueError(
            f"{name} has {arr.shape[0]} systems, but another argument has {size}. "
            "Each argument must have the same number of systems, or one."
        )
    return jnp.broadcast_to(arr, (size, arr.shape[1]))


def _check_particle_radii(particle_radii: jax.Array, dim: int) -> None:
    """Refuse radii that give a system no volume: the box size comes from it.

    The count is static. Only concrete values are checked: a tracer passes.
    """
    if particle_radii.shape[-1] == 0:
        raise ValueError("particle_radii must hold at least one radius: it is empty.")
    if isinstance(particle_radii, jax.core.Tracer):
        return
    total = np.sum(np.asarray(_hypersphere_volume(particle_radii, dim)), axis=-1)
    if not bool(np.all(np.isfinite(total) & (total > 0.0))):
        raise ValueError(
            "particle_radii must be finite and give each system a positive total "
            f"volume, got a total volume of {total.tolist()}."
        )


def _check_phi_and_box_aspect(phi: Any, box_aspect: Any) -> None:
    """Refuse a packing fraction or a box aspect that is not finite and positive.

    Only a concrete value is checked: a tracer passes.
    """
    for name, value in (("phi", phi), ("box_aspect", box_aspect)):
        if value is None or isinstance(value, jax.core.Tracer):
            continue
        number = np.asarray(value, dtype=float)
        if not bool(np.all(np.isfinite(number) & (number > 0.0))):
            raise ValueError(f"{name} must be finite and positive, got {value}.")


def random_sphere_configuration(
    particle_radii: Sequence[float] | Sequence[Sequence[float]],
    phi: float | Sequence[float],
    dim: int,
    seed: int | None = None,
    collider_type: str = "naive",
    box_aspect: Sequence[float] | Sequence[Sequence[float]] | None = None,
    force_tol: float = 1e-12,
    domain_type: str = "periodic",
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Generate one or more random sphere packings at a target packing fraction.

    The function builds systems of spherical particles, draws particle
    positions uniformly at random inside a rectangular box, and then
    minimizes the potential energy to get a mechanically stable
    configuration.

    The function supports **batching over multiple independent "systems"**.
    It treats the leading axis as the system index and broadcasts any
    length-1 inputs to match the maximum number of systems inferred from
    the inputs.

    Parameters
    ----------
    particle_radii
        Particle radii for one system or multiple systems.

        - **Single system**: a 1D sequence of length ``N`` (radii for each particle).
        - **Multiple systems**: a 2D sequence with shape ``(S, N)`` (one radii list per system).

        The function converts this to a JAX array with shape ``(S, N)``.
    phi
        Target packing fraction(s).

        - **Scalar**: a single float applied to all systems.
        - **Per-system**: a 1D sequence of length ``S``.

        The function converts this to a JAX array with shape ``(S, 1)`` and
        then broadcasts/pads it to match the inferred number of systems.
    dim
        Spatial dimension (e.g. 2 or 3).
    seed
        RNG seed used to initialize particle positions. If ``None``, a random seed is
        drawn via NumPy.

        Note: the function uses a **single** JAX PRNGKey to generate the full
        position array of shape ``(S, N, dim)``.
    collider_type
        Collision detection backend. Must be one of ``"naive"`` or ``"celllist"``.
    box_aspect
        Box aspect ratios for the periodic domain.

        - If ``None``, defaults to ``jnp.ones(dim)``.
        - Otherwise must be a 1D sequence of length ``dim``.

        The function broadcasts/pads this to shape ``(S, dim)``.

        (Even though the type annotation allows a sequence-of-sequences, the current
        implementation requires ``len(box_aspect) == dim`` before broadcasting, so
        per-system ``(S, dim)`` input is not accepted here.)
    force_tol
        Absolute tolerance on the maximum free-sphere force norm.
    domain_type
        Boundary condition for the analogue sphere system. Must be a
        registered :class:`Domain <jaxdem.domains.Domain>` type (e.g. ``"periodic"`` or
        ``"reflect"``). Default ``"periodic"``.
        With ``"reflect"`` the faces of the box repel the spheres during the
        relaxation, so each sphere ends between the faces. A domain with
        other walls gets no wall in the relaxation.

    Returns
    -------
    pos
        Particle positions after minimization.

        - If ``S > 1``: shape ``(S, N, dim)``.
        - If ``S == 1``: shape ``(N, dim)`` due to ``squeeze()``.
    box_size
        Periodic box size vectors.

        - If ``S > 1``: shape ``(S, dim)``.
        - If ``S == 1``: shape ``(dim,)`` due to ``squeeze()``.

    Notes
    -----
    - **Broadcasting rule**: any input provided for a single system (leading dimension 1)
      is replicated to match the maximum ``S`` inferred from ``particle_radii``, ``phi``,
      and ``box_aspect``.
    - The final ``squeeze()`` calls can also drop other singleton dimensions (e.g. if
      ``N == 1``). If you need stable rank/shape, remove the squeezes.

    Raises
    ------
    ValueError
        If ``phi`` or an entry of ``box_aspect`` is not finite and positive,
        or if ``particle_radii`` is empty, is not finite, or gives a system
        no positive total volume.
    RuntimeError
        If any sphere system fails mechanical relaxation.

    """
    _check_phi_and_box_aspect(phi, box_aspect)
    # handle seed assignment
    if seed is None:
        seed = int(np.random.randint(0, int(1e9)))

    collider_type = _normalize_key(collider_type)
    if collider_type not in [
        "naive",
        "celllist",
    ]:
        raise ValueError(
            f"Collider type {collider_type} not understood.  Must be one of [naive, celllist]"
        )
    box_aspect_input = (
        jnp.ones(dim) if box_aspect is None else jnp.asarray(box_aspect, dtype=float)
    )
    if dim != len(box_aspect_input):
        raise ValueError(
            f"Box aspect ({len(box_aspect_input)}) and spatial dimension ({dim}) do not match."
        )

    # Broadcast inputs so we can precompute per-system box sizes here, draw
    # random positions uniformly inside each box, and then delegate the
    # state/system build + minimize to `minimize_sphere_configuration`.
    particle_radii_arr = _broadcast(particle_radii, is_scalar=False)
    phi_arr = _broadcast(phi, is_scalar=True)
    box_aspect_arr = _broadcast(box_aspect_input, is_scalar=False)

    N_systems = max(
        arr.shape[0] for arr in [particle_radii_arr, phi_arr, box_aspect_arr]
    )
    particle_radii_arr = _broadcast_system_axis(
        particle_radii_arr, N_systems, "particle_radii"
    )
    phi_arr = _broadcast_system_axis(phi_arr, N_systems, "phi")
    box_aspect_arr = _broadcast_system_axis(box_aspect_arr, N_systems, "box_aspect")

    N = particle_radii_arr.shape[1]

    # Disk/sphere volumes, using the same formula as State.create.
    vol_per_particle = _hypersphere_volume(particle_radii_arr, dim)
    total_vol = jnp.sum(vol_per_particle, axis=1)  # (S,)
    # scale chosen so that prod(box_size) = prod(scale * aspect) = total_vol / phi.
    scale = (total_vol / (phi_arr[:, 0] * jnp.prod(box_aspect_arr, axis=1))) ** (
        1 / dim
    )
    box_size = scale[:, None] * box_aspect_arr  # (S, dim)

    key = jax.random.PRNGKey(seed)
    pos = (
        jax.random.uniform(key, (N_systems, N, dim), minval=0, maxval=1)
        * box_size[:, None, :]
    )
    if _normalize_key(domain_type) == "reflect":
        # A box with walls: each sphere starts between the faces.
        reach = particle_radii_arr[:, :, None]
        pos = reach + pos * (1.0 - 2.0 * reach / box_size[:, None, :])

    return minimize_sphere_configuration(
        particle_radii=particle_radii_arr,
        pos=pos,
        phi=phi_arr,
        dim=dim,
        collider_type=collider_type,
        box_aspect=box_aspect,
        force_tol=force_tol,
        domain_type=domain_type,
    )


def minimize_sphere_configuration(
    particle_radii: Sequence[float] | Sequence[Sequence[float]] | jax.Array,
    pos: Sequence[Sequence[float]] | Sequence[Sequence[Sequence[float]]] | jax.Array,
    phi: float | Sequence[float] | jax.Array,
    dim: int,
    collider_type: str = "naive",
    box_aspect: Sequence[float] | Sequence[Sequence[float]] | None = None,
    force_tol: float = 1e-12,
    domain_type: str = "periodic",
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Minimize a user-supplied sphere configuration at a target packing fraction.

    The function builds a box whose volume is ``sum(particle_volume) / phi``
    (with the requested aspect ratio), places the particles at ``pos`` in
    that box, and FIRE-minimizes the potential energy.

    Parameters
    ----------
    particle_radii
        Particle radii for one or multiple systems.

        - **Single system**: 1D sequence of length ``N``.
        - **Multiple systems**: 2D sequence of shape ``(S, N)``.
    pos
        Particle centers in **absolute** coordinates (same frame as the final
        box anchored at the origin). Shape ``(N, dim)`` or ``(S, N, dim)``.
        The minimization does not wrap the positions into a periodic box, so
        a returned center can be outside ``[0, box)``. The forces use the
        nearest image.
    phi
        Target packing fraction. Scalar or 1D sequence of length ``S``.
    dim
        Spatial dimension (2 or 3).
    collider_type
        Collision-detection backend, ``"naive"`` or ``"celllist"``.
    box_aspect
        Aspect ratios of the periodic box. ``None`` defaults to
        ``jnp.ones(dim)``. Shape ``(dim,)``, broadcast to ``(S, dim)``.
    force_tol
        Absolute tolerance on the maximum free-sphere force norm.
    domain_type
        Boundary condition for the analogue sphere system. Must be a
        registered :class:`Domain <jaxdem.domains.Domain>` type (e.g. ``"periodic"`` or
        ``"reflect"``). Default ``"periodic"``.
        With ``"reflect"`` the faces of the box repel the spheres during the
        relaxation, so each sphere ends between the faces. A domain with
        other walls gets no wall in the relaxation.

    Returns
    -------
    pos
        Minimized particle positions (shape ``(S, N, dim)``, squeezed if
        ``S == 1``).
    box_size
        Periodic box size vector(s) (shape ``(S, dim)``, squeezed if
        ``S == 1``).

    Raises
    ------
    ValueError
        If ``phi`` or an entry of ``box_aspect`` is not finite and positive,
        or if ``particle_radii`` is empty, is not finite, or gives a system
        no positive total volume.
    RuntimeError
        If any sphere system fails mechanical relaxation.
    """
    _check_phi_and_box_aspect(phi, box_aspect)
    collider_type = _normalize_key(collider_type)
    if collider_type not in [
        "naive",
        "celllist",
    ]:
        raise ValueError(
            f"Collider type {collider_type} not understood.  Must be one of [naive, celllist]"
        )
    box_aspect_input = (
        jnp.ones(dim) if box_aspect is None else jnp.asarray(box_aspect, dtype=float)
    )
    if dim != len(box_aspect_input):
        raise ValueError(
            f"Box aspect ({len(box_aspect_input)}) and spatial dimension ({dim}) do not match."
        )

    particle_radii_arr = _broadcast(particle_radii, is_scalar=False)
    _check_particle_radii(particle_radii_arr, dim)
    phi_arr = _broadcast(phi, is_scalar=True)
    box_aspect_arr = _broadcast(box_aspect_input, is_scalar=False)

    pos_arr = jnp.asarray(pos, dtype=float)
    if pos_arr.ndim == 2:
        pos_arr = pos_arr[None, :, :]
    if pos_arr.ndim != 3:
        raise ValueError(
            f"pos must have shape (N, dim) or (S, N, dim); got {pos_arr.shape}"
        )
    if pos_arr.shape[-1] != dim:
        raise ValueError(
            f"pos last axis must equal dim={dim}; got pos.shape={pos_arr.shape}."
        )
    if pos_arr.shape[1] != particle_radii_arr.shape[1]:
        raise ValueError(
            f"pos has N={pos_arr.shape[1]} particles but particle_radii has "
            f"N={particle_radii_arr.shape[1]}."
        )

    N_systems = max(
        arr.shape[0] for arr in [particle_radii_arr, phi_arr, box_aspect_arr, pos_arr]
    )
    particle_radii_arr = _broadcast_system_axis(
        particle_radii_arr, N_systems, "particle_radii"
    )
    phi_arr = _broadcast_system_axis(phi_arr, N_systems, "phi")
    box_aspect_arr = _broadcast_system_axis(box_aspect_arr, N_systems, "box_aspect")
    if pos_arr.shape[0] == 1 and N_systems > 1:
        pos_arr = jnp.broadcast_to(pos_arr, (N_systems, *pos_arr.shape[1:]))
    if pos_arr.shape[0] != N_systems:
        raise ValueError(
            f"pos leading axis {pos_arr.shape[0]} does not match N_systems={N_systems}."
        )

    e_int = 1.0
    mass = 1.0
    dt = 1e-2
    N = particle_radii_arr.shape[1]

    mats = [Material.create("elastic", young=e_int, poisson=0.5, density=1.0)]
    matcher = MaterialMatchmaker.create("harmonic")
    mat_table = MaterialTable.from_materials(mats, matcher=matcher)

    concrete_sr = None
    if collider_type == "celllist":
        concrete_rad = np.asarray(particle_radii)
        concrete_min = np.min(concrete_rad)
        concrete_max = np.max(concrete_rad)
        concrete_alpha = concrete_max / concrete_min
        concrete_sr = int(1 if concrete_alpha < 2.5 else 4)

    # The minimizer does not call the domain, so the faces of a box with walls
    # act as a force here: the linear repulsion of a contact of the spheres.
    # The minimization needs the energy of each force of the force manager.
    def _face_overlaps(
        pos: jax.Array, state: State, system: System
    ) -> tuple[jax.Array, jax.Array]:
        inside = pos - system.domain.anchor
        reach = state.rad[..., None]
        low = jnp.maximum(0.0, reach - inside)
        high = jnp.maximum(0.0, inside + reach - system.domain.box_size)
        return low, high

    def _face_force(
        pos: jax.Array, state: State, system: System
    ) -> tuple[jax.Array, jax.Array]:
        low, high = _face_overlaps(pos, state, system)
        return e_int * (low - high), jnp.zeros_like(state.torque)

    def _face_energy(pos: jax.Array, state: State, system: System) -> jax.Array:
        low, high = _face_overlaps(pos, state, system)
        return 0.5 * e_int * jnp.sum(low**2 + high**2, axis=-1)

    force_manager_kw = (
        {"force_functions": [(_face_force, _face_energy)]}
        if _normalize_key(domain_type) == "reflect"
        else None
    )

    def _build_state(i: jax.Array) -> tuple[State, System]:
        state = State.create(
            pos=pos_arr[i], rad=particle_radii_arr[i], mass=mass * jnp.ones(N)
        )

        # box aspect = [a, b, c] -> box size = scale * box_aspect, with scale
        # chosen so that prod(box_size) = sum(particle_volume) / phi.
        scale = (
            jnp.sum(state.volume) / (phi_arr[i] * jnp.prod(box_aspect_arr[i]))
        ) ** (1 / dim)
        box_size = scale * jnp.array(box_aspect_arr[i])

        collider_kw = {}
        if collider_type == "celllist":
            collider_kw = {"state": state, "search_range": concrete_sr}

        system = System.create(
            state_shape=state.shape,
            dt=dt,
            minimizer=fire,
            minimizer_kw={"dt": dt},
            domain_type=domain_type,
            force_model_type="spring",
            collider_type=collider_type,
            collider_kw=collider_kw,
            mat_table=mat_table,
            domain_kw={
                "box_size": box_size,
            },
            force_manager_kw=force_manager_kw,
        )
        return state, system

    state, system = jax.vmap(_build_state)(jnp.arange(N_systems))
    assert jnp.all(
        jnp.isclose(
            jnp.sum(state.volume, axis=-1) / jnp.prod(system.domain.box_size, axis=-1),
            phi_arr.squeeze(),
        )
    )
    result = jax.vmap(
        lambda st, sys: sys.minimize(
            st,
            sys,
            max_steps=1_000_000,
            force_tol=force_tol,
        )
    )(state, system)
    if not bool(jnp.all(result.converged)):
        reasons = [TerminationReason(int(r)).name for r in np.ravel(result.reason)]
        raise RuntimeError(f"Sphere relaxation failed: {reasons}.")
    return result.state.pos.squeeze(), result.system.domain.box_size.squeeze()
