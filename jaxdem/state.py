# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Defines the simulation State."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

import contextlib
import dataclasses
import threading
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import partial
from operator import attrgetter
from typing import TYPE_CHECKING, Any, cast, final

from .utils import linalg
from .utils.quaternion import Quaternion

if TYPE_CHECKING:  # pragma: no cover
    from .materials import MaterialTable

_ROTATION_REFRESH_GUARD = threading.local()


@contextlib.contextmanager
def _suspend_rotation_cache_refresh() -> Iterator[None]:
    """Keep existing ``_pos_p_rot`` leaves intact across read-only JAX unflattens."""
    prev = getattr(_ROTATION_REFRESH_GUARD, "active", False)
    _ROTATION_REFRESH_GUARD.active = True
    try:
        yield
    finally:
        _ROTATION_REFRESH_GUARD.active = prev


#: Diagonal regularization added to inertia computed from facet/mesh geometry,
#: as ``mass * INERTIA_REGULARIZATION`` (units of mass, so the bias is exactly
#: 1e-4 relative only for bodies of unit length scale). Degenerate geometry
#: (collinear or coplanar vertices) yields zero inertia about some axis, which
#: would make ``1/I`` in the rotation integrators infinite; this floor keeps
#: angular accelerations finite at the cost of a small bias in the affected
#: principal moment.
INERTIA_REGULARIZATION = 1e-4


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class BodyTopology:
    """Particle-to-body mapping with at most ``N`` padded body slots."""

    member_to_body: jax.Array
    representative: jax.Array
    valid: jax.Array
    fixed: jax.Array
    member_count: jax.Array

    def gather_members(self, body_values: jax.Array) -> jax.Array:
        """Replicate body-slot values onto their particle members."""
        extra = body_values.ndim - self.member_to_body.ndim
        index = self.member_to_body.reshape(self.member_to_body.shape + (1,) * extra)
        return jnp.take_along_axis(body_values, index, axis=-(extra + 1))

    def gather_representatives(self, member_values: jax.Array) -> jax.Array:
        """Read one value per body from its representative member."""
        extra = member_values.ndim - self.representative.ndim
        index = self.representative.reshape(self.representative.shape + (1,) * extra)
        values = jnp.take_along_axis(member_values, index, axis=-(extra + 1))
        mask = self.valid.reshape(self.valid.shape + (1,) * extra)
        return jnp.where(mask, values, jnp.zeros_like(values))


@jax.jit
def body_topology(clump_id: jax.Array, fixed: jax.Array) -> BodyTopology:
    """Derive a padded logical-body view from particle-shaped state fields."""
    n = clump_id.shape[-1]
    if n == 0:
        empty_int = jnp.zeros(clump_id.shape, dtype=clump_id.dtype)
        empty_bool = jnp.zeros(clump_id.shape, dtype=bool)
        return BodyTopology(
            member_to_body=clump_id,
            representative=empty_int,
            valid=empty_bool,
            fixed=empty_bool,
            member_count=empty_int,
        )
    flat_ids = clump_id.reshape((-1, n))
    flat_fixed = fixed.reshape((-1, n))
    indices = jnp.arange(n, dtype=clump_id.dtype)

    def one(
        ids: jax.Array, member_fixed: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        count = jnp.bincount(ids, length=n)
        representative = jax.ops.segment_min(indices, ids, num_segments=n)
        representative = jnp.where(count > 0, representative, 0)
        body_fixed = jax.ops.segment_max(
            member_fixed.astype(jnp.int32), ids, num_segments=n
        ).astype(bool)
        body_fixed = (count > 0) & body_fixed
        return representative, count > 0, body_fixed, count

    representative, valid, body_fixed, member_count = jax.vmap(one)(
        flat_ids, flat_fixed
    )
    lead = clump_id.shape[:-1]
    return BodyTopology(
        member_to_body=clump_id,
        representative=representative.reshape((*lead, n)),
        valid=valid.reshape((*lead, n)),
        fixed=body_fixed.reshape((*lead, n)),
        member_count=member_count.reshape((*lead, n)),
    )


@jax.jit(inline=True, static_argnames=("dim",))
def _hypersphere_volume(rad: jax.Array, dim: int) -> jax.Array:
    """Disk area or sphere volume, including the empty dimensionless state."""
    if dim == 2:
        return jnp.pi * rad**2
    if dim == 3:
        return (4.0 * jnp.pi / 3.0) * rad**3
    if dim == 0 and rad.size == 0:
        return jnp.empty_like(rad)
    raise ValueError("Particle volume requires dimension 2 or 3.")


@final
@dataclass(slots=True)
class State:
    r"""The complete simulation state for a system of N particles in 2D or 3D.

    Notes
    ------
    `State` supports these data layouts:

    - **Single snapshot:**
        `pos.shape = (N, dim)` for particle properties (e.g., `pos`, `vel`, `force`),
        and `(N,)` for scalar properties (e.g., `rad`, `mass`).
        In this case, `batch_size` is 1.

    - **Batched states:**
        `pos.shape = (B, N, dim)` for particle properties, and `(B, N)` for scalar properties.
        Here, `B` is the batch dimension (`batch_size = pos.shape[0]`).

    - **Trajectories of a single simulation:**
        `pos.shape = (T, N, dim)` for particle properties, and `(T, N)` for scalar properties.
        Here, `T` is the trajectory dimension.

    - **Trajectories of batched states:**
        `pos.shape = (T_1, T_2, ..., T_k, B, N, dim)` for particle properties,
        and `(T_1, T_2, ..., T_k, B, N)` for scalar properties.

        - The dimension immediately preceding `N` (i.e., `pos.shape[-3]`) is
          always the **batch dimension (`B`)**. This is what
          :attr:`batch_size` returns.

        - All leading dimensions before it (`T_1, T_2, ... T_k`) are **trajectory dimensions**.
            They are **flattened at save time** if there is more than 1 trajectory dimension.

    The class is `final` and cannot be subclassed.

    Derivatives: ``pos`` reads a stored copy of the rotated offsets
    ``R(q) @ pos_p`` (the leaf ``_pos_p_rot``). An assignment or a
    ``dataclasses.replace`` of ``q`` or ``pos_p`` refreshes that copy, and a
    pytree rebuild keeps it. So ``jax.grad`` of a function with respect to a
    whole `State` gives zero for ``q`` and ``pos_p``, and puts their part on
    ``_pos_p_rot``. For these derivatives, differentiate with respect to
    arrays and build the state inside the function with
    ``dataclasses.replace(state, q=..., pos_p=...)``, or start the function
    with ``state = dataclasses.replace(state)``.

    Example
    --------
    Creating a simple 2D state for 4 particles:

    >>> import jaxdem as jdem
    >>> import jax.numpy as jnp
    >>> import jax
    >>>
    >>> positions = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    >>> state = jdem.State.create(pos=positions)
    >>>
    >>> print(f"Number of particles (N): {state.N}")
    >>> print(f"Spatial dimension (dim): {state.dim}")
    >>> print(f"Positions: {state.pos}")

    Creating a batched state:

    >>> batched_state = jax.vmap(lambda _: jdem.State.create(pos=positions))(jnp.arange(10))
    >>>
    >>> print(f"Batch size: {batched_state.batch_size}")  # 10
    >>> print(f"Positions shape: {batched_state.pos.shape}")

    """

    pos_c: jax.Array
    """
    Array of particle center of mass positions. Shape is `(..., N, dim)`.

    For rigid clump members this is the **clump's** center of mass, identical
    on every member. The sphere's own center is the computed property ``pos``.
    """

    pos_p: jax.Array
    """
    Vector relative to the center of mass (pos_p = pos - pos_c) in the principal reference frame. This field should be constant. Shape is `(..., N, dim)`.
    """

    vel: jax.Array
    """
    Array of particle center of mass velocities. Shape is `(..., N, dim)`.

    For rigid clump members this is the clump COM velocity, identical on every member.
    """

    force: jax.Array
    """
    Array of particle forces. Shape is `(..., N, dim)`.

    For rigid clump members, every member stores the **total** aggregated clump force.
    """

    q: Quaternion
    """
    Quaternion representing the orientation of the particle.

    For rigid clump members this is the clump orientation, identical on every member.
    Assigning a complete new ``state.q`` refreshes the rotated-offset cache.
    Quaternion components are immutable; replace the complete quaternion
    instead of assigning ``state.q.w`` or ``state.q.xyz``.
    """

    ang_vel: jax.Array
    """
    Array of particle center of mass angular velocities. Shape is `(..., N, 1 | 3)` depending on 2D or 3D simulations.

    For rigid clump members this is the clump angular velocity, identical on every member.
    """

    torque: jax.Array
    """
    Array of particle torques. Shape is `(..., N, 1 | 3)` depending on 2D or 3D simulations.

    For rigid clump members, every member stores the **total** aggregated clump torque about the clump COM.
    """

    rad: jax.Array
    """
    Array of particle radii. Shape is `(..., N)`.
    """

    _rad: jax.Array
    """
    Array of particle search radii. Shape is `(..., N)`.
    """

    volume: jax.Array
    """
    Array of particle volumes (or areas if 2D). Shape is `(..., N)`.

    Per-sphere by default; when an explicit clump volume is passed to
    :py:meth:`State.add_clump`, it is replicated on every member.
    """

    mass: jax.Array
    """
    Array of particle masses. Shape is `(..., N)`.

    For rigid clump members, every member stores the **total** clump mass, not a per-member share.
    """

    inertia: jax.Array
    """
    Inertia tensor in the principal axis frame `(..., N, 1 | 3)` depending on 2D or 3D simulations.

    For rigid clump members, every member stores the **total** clump inertia tensor.
    """

    clump_id: jax.Array
    """
    Array of clump identifiers. Particles with the same clump_id belong to the same rigid body. Shape is `(..., N)`.
    IDs must be between 0 and N - 1.
    """

    bond_id: jax.Array
    """
    Array of connected neighbors for contact filtering. For each particle, it stores the array indices
    of the neighbor particles it is connected to. Connected particles do not interact.
    Shape is `(..., N, max_num_neighbors)`. Empty slots contain -1.
    """

    mat_id: jax.Array
    """
    Array of material IDs for each particle. Shape is `(..., N)`.
    """

    species_id: jax.Array
    """
    Array of species IDs for each particle. Shape is `(..., N)`.
    """

    fixed: jax.Array
    """
    Boolean array marking particles with prescribed motion. Shape is `(..., N)`.

    Their linear and angular velocities are unaffected by forces and torques.
    Zero prescribed velocities keep them stationary.

    Identical on every member of a rigid clump.
    """

    facet_id: jax.Array = field(default_factory=lambda: jnp.zeros((0,), dtype=int))
    """
    Array of facet identifiers. Shape is `(..., N)`.
    """

    facet_vertices: jax.Array = field(
        default_factory=lambda: jnp.zeros((0, 0), dtype=int)
    )
    """
    Vertex indices of each particle's first incident facet. Shape is `(..., N, dim)`.
    """

    facet_ids_extra: jax.Array = field(
        default_factory=lambda: jnp.zeros((0, 0), dtype=int), kw_only=True
    )
    """
    Additional incident facet IDs, padded with -1. Shape is `(..., N, K)`.
    The first incidence remains in ``facet_id``; ordinary and legacy facet
    states have ``K=0``.
    """

    facet_vertices_extra: jax.Array = field(
        default_factory=lambda: jnp.zeros((0, 0, 0), dtype=int), kw_only=True
    )
    """
    Vertex indices for additional incident facets. Shape is `(..., N, K, dim)`.
    Unused incidences contain only -1.
    """

    _pos_p_rot: jax.Array = field(default_factory=lambda: jnp.zeros((0, 0)))
    """
    Internal rotated offset ``R(q) @ pos_p``, refreshed automatically when
    ``q`` or ``pos_p`` is replaced. Sphere mode keeps a zero-offset buffer
    and disables cache updates.
    """

    only_spheres: bool = jax.tree.static(default=False, kw_only=True)
    """Skip rigid-body work for independent spheres with isotropic inertia.

    This static flag is a caller promise: clump IDs are unique, body offsets
    are zero, and contact facets are absent. Sphere spin remains active.
    """

    def __post_init__(self) -> None:
        """Build the derived rotated-offset cache from the current inputs."""
        # Older direct constructors and checkpoint payloads have no extra
        # incidence fields. Match their empty axes to the particle layout.
        try:
            if self.facet_ids_extra.shape == (
                0,
                0,
            ) and self.facet_vertices_extra.shape == (0, 0, 0):
                self.facet_ids_extra = jnp.full(
                    (*self.pos_c.shape[:-1], 0), -1, dtype=int
                )
                self.facet_vertices_extra = jnp.full(
                    (*self.pos_c.shape[:-1], 0, self.pos_c.shape[-1]), -1, dtype=int
                )
        except (AttributeError, TypeError, IndexError):
            pass
        if self.only_spheres:
            try:
                if self._pos_p_rot.shape != self.pos_p.shape:
                    self._pos_p_rot = jnp.zeros(
                        self.pos_p.shape, dtype=self.pos_p.dtype
                    )
            except (AttributeError, TypeError):
                pass
        self._try_refresh_rotation_cache()

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)
        if name in ("q", "pos_p", "only_spheres") and hasattr(self, "_pos_p_rot"):
            self._try_refresh_rotation_cache()

    def _try_refresh_rotation_cache(self) -> None:
        """Refresh when geometry is concrete; tolerate JAX reconstruction values."""
        if getattr(self, "only_spheres", False):
            return
        if getattr(_ROTATION_REFRESH_GUARD, "active", False):
            try:
                if self._pos_p_rot.shape == self.pos_p.shape:
                    return
            except AttributeError:
                pass
        try:
            self.refresh_rotation_cache()
        except (AttributeError, TypeError, IndexError, ValueError):
            # Tree reconstruction can supply placeholders or abstract leaves.
            # Malformed physical inputs remain the responsibility of validate().
            pass

    @partial(jax.named_call, name="State.refresh_rotation_cache")
    def refresh_rotation_cache(self) -> State:
        """Explicitly rebuild the derived rotated body offsets.

        Whole-field assignment to ``state.q`` or ``state.pos_p`` refreshes the
        cache automatically, so ordinary geometry edits need no manual refresh.
        Unlike the reconstruction hooks, this method raises on invalid inputs.
        It returns without updating the cache when ``only_spheres=True``.
        """
        if self.only_spheres:
            return self
        self._pos_p_rot = self.q.rotate(self.q, self.pos_p)
        return self

    def body_topology(self) -> BodyTopology:
        """Return the derived, padded logical rigid-body topology.

        Body slots are indexed by ``clump_id`` and have static size ``N``;
        ``valid`` marks occupied slots. Particle-shaped fields remain the hot
        runtime and checkpoint representation.
        """
        return body_topology(self.clump_id, self.fixed)

    def body_mass_properties(self, *, validate: bool = False) -> dict[str, jax.Array]:
        """Return padded logical-body properties derived from representatives.

        ``valid`` selects occupied records. Supply finalized, replicated
        whole-body mass, volume, and inertia: this view uses representatives
        without summing or computing clump union properties. Pass
        ``validate=True`` on the host to verify replicated clump fields first.
        """
        if validate:
            self.validate(strict_clumps=True)
        topology = self.body_topology()
        return {
            "valid": topology.valid,
            "representative": topology.representative,
            "member_count": topology.member_count,
            "fixed": topology.fixed,
            "mass": topology.gather_representatives(self.mass),
            "volume": topology.gather_representatives(self.volume),
            "inertia": topology.gather_representatives(self.inertia),
        }

    @property
    def N(self) -> int:
        """Number of particles in the state."""
        return self.pos_c.shape[-2]

    @property
    def dim(self) -> int:
        """Spatial dimension of the simulation."""
        return self.pos_c.shape[-1]

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the position array ``pos_c``, e.g. ``(N, dim)`` or ``(B, N, dim)``."""
        return self.pos_c.shape

    @property
    def batch_size(self) -> int:
        """Return the batch size of the state."""
        return 1 if self.pos_c.ndim < 3 else self.pos_c.shape[-3]

    @property
    @partial(jax.named_call, name="State.pos")
    def pos(self) -> jax.Array:
        """Return the position of each sphere in the state.
        ``pos_c`` is the center of mass and ``pos_p`` is the vector relative to
        the center of mass in the principal reference frame, such that
        ``pos = pos_c + R(q) @ pos_p`` where ``R(q)`` rotates ``pos_p`` to the
        lab frame.
        """
        if self.only_spheres:
            return self.pos_c
        return self.pos_c + self._pos_p_rot

    @partial(jax.jit, inline=True)
    @partial(jax.named_call, name="State.velocity_at")
    def velocity_at(self, index: jax.Array | int, offset: jax.Array) -> jax.Array:
        """Return velocity at an offset from a member sphere's center.

        The lever arm is measured from the rigid body's center of mass, so it
        includes the rotated body-frame member offset and ``offset``.
        """
        arm = offset if self.only_spheres else self._pos_p_rot[..., index, :] + offset
        return self.vel[..., index, :] + linalg.cross_3X3D_1X2D(
            self.ang_vel[..., index, :], arm
        )

    @property
    @partial(jax.named_call, name="State.is_valid")
    def is_valid(self) -> bool:
        """Check if the internal representation of the State is consistent.

        Verifies that:

            - The spatial dimension (`dim`) is either 2 or 3.

            - All position-like arrays (`pos_c`, `pos_p`, `vel`, `force`) have the same shape.

            - All angular-like arrays (`ang_vel`, `torque`, `inertia`) have the same shape.

            - All scalar-per-particle arrays (`rad`, `mass`, `clump_id`, `bond_id`, `mat_id`, `species_id`, `fixed`) have a shape consistent with `pos.shape[:-1]`.

        Returns
        -------
        bool
            `True` if the state is internally consistent, `False` otherwise.

        """
        return next(self._shape_errors(), None) is None

    def _shape_errors(self) -> Iterator[str]:
        """Yield one message for each field whose shape does not fit ``pos_c``.

        :attr:`is_valid` stops at the first message. :meth:`create` reports
        them all, with the name and the shape of each field and no array.
        """
        shape = self.pos_c.shape
        if not ((self.dim in (2, 3)) or (self.N == 0 and self.dim == 0)):
            yield f"`pos_c` has shape {shape}, and its last axis must be 2 or 3"
            return
        lead = shape[:-1]
        expected = {
            **dict.fromkeys(
                ("pos_p", "_pos_p_rot", "vel", "force", "facet_vertices"), shape
            ),
            **dict.fromkeys(
                ("ang_vel", "torque", "inertia"), (*lead, 1 if self.dim == 2 else 3)
            ),
            "q.w": (*lead, 1),
            "q.xyz": (*lead, 3),
            **dict.fromkeys(
                (
                    "rad",
                    "_rad",
                    "mass",
                    "volume",
                    "clump_id",
                    "mat_id",
                    "species_id",
                    "fixed",
                    "facet_id",
                ),
                lead,
            ),
        }
        for name, want in expected.items():
            got = attrgetter(name)(self).shape
            if got != want:
                yield f"`{name}` has shape {got}, expected {want}"
        for name in ("bond_id", "facet_ids_extra"):
            got = getattr(self, name).shape
            if got[:-1] != lead:
                yield f"`{name}` has shape {got}, expected {lead} + (K,)"
        # With a `facet_ids_extra` that fits, this is its shape and `dim`.
        want = (*lead, *self.facet_ids_extra.shape[-1:], self.dim)
        if self.facet_vertices_extra.shape != want:
            yield (
                f"`facet_vertices_extra` has shape "
                f"{self.facet_vertices_extra.shape}, expected {want}"
            )

    def _shape_report(self) -> str:
        """Name each field whose shape does not fit, for an error message."""
        return "; ".join(self._shape_errors()) + "."

    def validate(
        self,
        *,
        num_materials: int | None = None,
        num_species: int | None = None,
        strict_clumps: bool = True,
        quaternion_atol: float = 1e-5,
    ) -> None:
        """Validate physical values at an explicit host boundary.

        This method synchronizes array values and raises ``ValueError``. It is
        intentionally opt-in and must be called outside compiled stepping.
        Low-level constructors remain permissive so callers may assemble
        placeholder clump volume and inertia before validating the final state.
        """
        if not self.is_valid:
            raise ValueError(
                "State array shapes are inconsistent. " + self._shape_report()
            )
        finite_fields = (
            "pos_c",
            "pos_p",
            "vel",
            "force",
            "rad",
            "_rad",
            "volume",
            "mass",
            "inertia",
            "ang_vel",
            "torque",
            "facet_vertices",
            "facet_vertices_extra",
        )
        if any(
            not bool(jnp.all(jnp.isfinite(getattr(self, n)))) for n in finite_fields
        ):
            raise ValueError("State contains non-finite physical values.")
        if not bool(jnp.all(jnp.isfinite(self.q.w))) or not bool(
            jnp.all(jnp.isfinite(self.q.xyz))
        ):
            raise ValueError("State contains non-finite quaternion components.")
        if bool(jnp.any(self.rad < 0)) or bool(jnp.any(self._rad < 0)):
            raise ValueError("Particle and search radii must be nonnegative.")
        if bool(jnp.any(self.volume < 0)):
            raise ValueError("Volume must be nonnegative.")
        for name in (
            "clump_id",
            "bond_id",
            "mat_id",
            "species_id",
            "facet_id",
            "facet_vertices",
            "facet_ids_extra",
            "facet_vertices_extra",
        ):
            if not jnp.issubdtype(getattr(self, name).dtype, jnp.integer):
                raise ValueError(f"{name} must have an integer dtype.")
        if not jnp.issubdtype(self.fixed.dtype, jnp.bool_):
            raise ValueError("fixed must have a boolean dtype.")
        self._validate_contact_topology()
        q_norm2 = self.q.w[..., 0] ** 2 + jnp.sum(self.q.xyz**2, axis=-1)
        if not bool(jnp.all(jnp.abs(q_norm2 - 1.0) <= quaternion_atol)):
            raise ValueError("State orientations must be unit quaternions.")
        if not self.only_spheres:
            expected_pos_p_rot = self.q.rotate(self.q, self.pos_p)
            if not bool(jnp.allclose(self._pos_p_rot, expected_pos_p_rot)):
                raise ValueError(
                    "Rotated-offset cache is stale; call refresh_rotation_cache()."
                )
        if self.N:
            if bool(jnp.any((self.clump_id < 0) | (self.clump_id >= self.N))):
                raise ValueError("clump_id entries must lie in [0, N).")
            if bool(jnp.any((self.bond_id < -1) | (self.bond_id >= self.N))):
                raise ValueError("bond_id entries must be -1 or lie in [0, N).")
            if bool(jnp.any(self.mat_id < 0)):
                raise ValueError("mat_id entries must be nonnegative.")
            if bool(jnp.any(self.species_id < 0)):
                raise ValueError("species_id entries must be nonnegative.")
            if num_materials is not None and bool(
                jnp.any(self.mat_id >= num_materials)
            ):
                raise ValueError("mat_id is outside the material table.")
            if num_species is not None and bool(
                jnp.any(self.species_id >= num_species)
            ):
                raise ValueError("species_id is outside the force router table.")
        dynamic = ~self.fixed
        if bool(jnp.any(dynamic & (self.mass <= 0))):
            raise ValueError("Dynamic bodies require positive mass.")
        if bool(jnp.any(dynamic[..., None] & (self.inertia <= 0))):
            raise ValueError("Dynamic bodies require positive principal inertia.")
        if strict_clumps and self.N:
            replicated = (
                "pos_c",
                "vel",
                "force",
                "ang_vel",
                "torque",
                "mass",
                "volume",
                "inertia",
                "fixed",
            )
            topology = self.body_topology()
            fields = [(name, getattr(self, name)) for name in replicated]
            fields.extend((("q.w", self.q.w), ("q.xyz", self.q.xyz)))
            for name, arr in fields:
                expected = topology.gather_members(topology.gather_representatives(arr))
                if not bool(jnp.all(arr == expected)):
                    raise ValueError(f"Clump field '{name}' is not replicated.")

    def _validate_contact_topology(self) -> None:
        """Check complete facet incidences at a host-side topology boundary."""
        import numpy as np

        ids = np.concatenate(
            (np.asarray(self.facet_id)[..., None], np.asarray(self.facet_ids_extra)),
            axis=-1,
        )
        vertices = np.concatenate(
            (
                np.asarray(self.facet_vertices)[..., None, :],
                np.asarray(self.facet_vertices_extra),
            ),
            axis=-2,
        )
        if np.any(ids < -1) or np.any(vertices < -1) or np.any(vertices >= self.N):
            raise ValueError(
                "Facet IDs must be -1 or nonnegative; vertices must be -1 "
                "or lie in [0, N)."
            )
        if np.any(np.where(ids[..., None] == -1, vertices != -1, vertices < 0)):
            raise ValueError("Facet IDs and vertex padding are inconsistent.")
        if np.any((ids[..., 0] == -1) & np.any(ids[..., 1:] >= 0, axis=-1)):
            raise ValueError("Additional facets require a first facet incidence.")
        if self.N == 0:
            return
        flat_ids = ids.reshape((-1, self.N, ids.shape[-1]))
        flat_vertices = vertices.reshape((-1, self.N, ids.shape[-1], self.dim))
        for snapshot_ids, snapshot_vertices in zip(
            flat_ids, flat_vertices, strict=True
        ):
            seen: dict[int, tuple[int, ...]] = {}
            members: dict[int, set[int]] = {}
            for node, slot in np.argwhere(snapshot_ids >= 0):
                facet = int(snapshot_ids[node, slot])
                face = tuple(int(v) for v in snapshot_vertices[node, slot])
                if len(set(face)) != self.dim or int(node) not in face:
                    raise ValueError(
                        "Each facet incidence must contain its node "
                        "and distinct vertices."
                    )
                if facet in seen and seen[facet] != face:
                    raise ValueError("A facet ID has inconsistent vertex connectivity.")
                if int(node) in members.setdefault(facet, set()):
                    raise ValueError(
                        "A node cannot store the same facet incidence twice."
                    )
                seen[facet] = face
                members[facet].add(int(node))
            if any(members[facet] != set(face) for facet, face in seen.items()):
                raise ValueError("Every facet vertex must store its facet incidence.")
            if len({tuple(sorted(face)) for face in seen.values()}) != len(seen):
                raise ValueError("Duplicate contact facets are not supported.")

    @staticmethod
    def _pad_facet_incidences(state: State, extra_count: int) -> State:
        """Give states a common incidence capacity before merge or stack."""
        padding = extra_count - state.facet_ids_extra.shape[-1]
        if padding == 0:
            return state
        return dataclasses.replace(
            state,
            facet_ids_extra=jnp.pad(
                state.facet_ids_extra,
                ((0, 0),) * (state.facet_ids_extra.ndim - 1) + ((0, padding),),
                constant_values=-1,
            ),
            facet_vertices_extra=jnp.pad(
                state.facet_vertices_extra,
                ((0, 0),) * (state.facet_vertices_extra.ndim - 2)
                + ((0, padding), (0, 0)),
                constant_values=-1,
            ),
        )

    def _next_facet_id(self) -> jax.Array:
        """Return one beyond all IDs, including faces stored only in extra slots."""
        return (
            jnp.maximum(
                jnp.max(self.facet_id, initial=-1),
                jnp.max(self.facet_ids_extra, initial=-1),
            )
            + 1
        )

    @staticmethod
    @partial(jax.named_call, name="State.create")
    def create(
        pos: ArrayLike | None = None,
        *,
        dim: int | None = None,
        only_spheres: bool = False,
        pos_p: ArrayLike | None = None,
        vel: ArrayLike | None = None,
        force: ArrayLike | None = None,
        q: Quaternion | None | ArrayLike | None = None,
        ang_vel: ArrayLike | None = None,
        torque: ArrayLike | None = None,
        rad: ArrayLike | None = None,
        _rad: ArrayLike | None = None,
        volume: ArrayLike | None = None,
        mass: ArrayLike | None = None,
        inertia: ArrayLike | None = None,
        clump_id: ArrayLike | None = None,
        bond_id: ArrayLike | Sequence[Sequence[int]] | None = None,
        mat_id: ArrayLike | None = None,
        species_id: ArrayLike | None = None,
        fixed: ArrayLike | None = None,
        facet_id: ArrayLike | None = None,
        facet_vertices: ArrayLike | None = None,
        facet_ids_extra: ArrayLike | None = None,
        facet_vertices_extra: ArrayLike | None = None,
        mat_table: MaterialTable | None = None,
    ) -> State:
        r"""Factory method to create a new :class:`State` instance.

        This method fills in default values and makes the array shapes of all
        state attributes consistent.

        Parameters
        ----------
        only_spheres : bool, optional
            Static opt-in for independent spheres. Defaults to False. Requires
            unique clump IDs, zero body offsets, no facets, and isotropic inertia.
            This promise skips body reductions and rotated-offset cache updates.
        pos : jax.typing.ArrayLike or None, optional
            Array of particle center of mass positions, equivalent to state.pos_c.
            Expected shape: `(..., N, dim)`.
            If `None` and you give no other per-particle argument, the method
            creates an empty state. With `dim=None`, shape is `(0, 0)` (wildcard
            empty). With `dim=2|3`, shape is `(0, dim)`.
            If `None` and you give another per-particle argument (`rad`, `vel`,
            `clump_id`, ...), the method takes the particle count and the batch
            shape from that argument and puts every particle at the origin. The
            dimension is `dim`, or else the one that a vector argument implies
            (`pos_p`, `vel`, `force`, `facet_vertices`, `facet_vertices_extra`,
            or `ang_vel`, `torque`, `inertia` with 1 component in 2D and 3 in
            3D), or else 3. Arguments that disagree in shape or dimension raise
            `ValueError`.
        dim : int or None, optional
            Spatial dimension, used only when `pos is None`. Must be 2 or 3.
            If `None` and no argument implies a dimension, an empty state has
            wildcard dimension semantics (it can merge with 2D or 3D states),
            and a state with particles is 3D.
        pos_p : jax.typing.ArrayLike
            Vector relative to the center of mass (pos_p = pos - pos_c) in the
            principal reference frame. This field should be constant. Shape is `(..., N, dim)`.
        vel : jax.typing.ArrayLike or None, optional
            Initial velocities of particles. If `None`, defaults to zeros.
            Expected shape: `(..., N, dim)`.
        force : jax.typing.ArrayLike or None, optional
            Initial forces on particles. If `None`, defaults to zeros.
            Expected shape: `(..., N, dim)`.
        q : Quaternion or array-like, optional
            Initial particle orientations. If `None`, defaults to identity quaternions.
            Accepted shapes: quaternion objects or arrays of shape `(..., N, 4)` with
            components ordered as `(w, x, y, z)`.
        ang_vel : jax.typing.ArrayLike or None, optional
            Initial angular velocities of particles. If `None`, defaults to zeros.
            Expected shape: `(..., N, 1)` in 2D or `(..., N, 3)` in 3D.
        torque : jax.typing.ArrayLike or None, optional
            Initial torques on particles. If `None`, defaults to zeros.
            Expected shape: `(..., N, 1)` in 2D or `(..., N, 3)` in 3D.
        rad : jax.typing.ArrayLike or None, optional
            Radii of particles. If `None`, defaults to ones.
            Expected shape: `(..., N)`.
        _rad : jax.typing.ArrayLike or None, optional
            Broad-phase search radii of particles, used by cell-list/neighbor
            colliders to size the contact-detection box. If `None`, defaults
            to `rad`. Expected shape: `(..., N)`.
        volume : jax.typing.ArrayLike or None, optional
            Volume of particles (or area in 2D). If `None`, defaults to hypersphere volumes of the radii.
            Expected shape: `(..., N)`.
        mass : jax.typing.ArrayLike or None, optional
            Masses of particles. If `None`, defaults to ones. The method
            ignores `mass` when you provide `mat_table`.
            Expected shape: `(..., N)`.
        inertia : jax.typing.ArrayLike or None, optional
            Moments of inertia in the principal axes frame. If `None`, defaults to
            solid disks (2D) or spheres (3D). A particle with a radius of zero
            gets ``mass * INERTIA_REGULARIZATION``, because a body that moves
            needs a positive inertia.
            Expected shape: `(..., N, 1)` in 2D or `(..., N, 3)` in 3D.
        clump_id : jax.typing.ArrayLike or None, optional
            Unique identifiers for clumps. If `None`, defaults to
            :func:`jnp.arange`. Expected shape: `(..., N)`. The method relabels
            the given ids to `0, 1, ...` in sorted order, for each batch member:
            `[5, 5, 9]` becomes `[0, 0, 1]`.
        bond_id : jax.typing.ArrayLike or None, optional
            List of connected index values for each particle, storing the indices of
            the particles it is connected to. Pass a nested list
            (possibly with uneven lengths), or a 2D array.
            The method symmetrizes the connections and pads them with -1.
            An entry is -1 (no partner) or an index in `[0, N)`: another value
            raises `ValueError`.
            If `None`, defaults to no connections (shape `(..., N, 1)` filled with -1).
        mat_id : jax.typing.ArrayLike or None, optional
            Material IDs for particles. If `None`, defaults to zeros.
            Expected shape: `(..., N)`.
        species_id : jax.typing.ArrayLike or None, optional
            Species IDs for particles. If `None`, defaults to zeros.
            Expected shape: `(..., N)`.
        fixed : jax.typing.ArrayLike or None, optional
            Boolean array indicating fixed particles. If `None`, defaults to all `False`.
            Expected shape: `(..., N)`.
        facet_id : jax.typing.ArrayLike or None, optional
            Facet identifiers. `-1` marks particles that are not facet
            vertices. If `None`, defaults to all `-1`.
            Expected shape: `(..., N)`.
        facet_vertices : jax.typing.ArrayLike or None, optional
            Vertex indices for the facet each particle belongs to.
            `-1` marks non-facet particles. If `None`, defaults to all `-1`.
            Expected shape: `(..., N, dim)`.
        facet_ids_extra : jax.typing.ArrayLike or None, optional
            Additional incident facet IDs, with -1 padding. Defaults to an empty
            incidence axis. Expected shape: `(..., N, K)`.
        facet_vertices_extra : jax.typing.ArrayLike or None, optional
            Connectivity of additional incident facets, with -1 padding.
            Expected shape: `(..., N, K, dim)`.
        mat_table : MaterialTable or None, optional
            Optional material table providing per-material densities. When you
            provide `mat_table`, the method ignores the `mass` argument and
            computes particle masses from `density` and particle volume.
            A `mat_id` that is not an index of the table then raises
            `ValueError`, unless it is traced.

        Returns
        -------
        State
            A new `State` instance with all attributes correctly initialized and shaped.

        Raises
        ------
        ValueError
            If `pos` is not `(..., N, dim)` with `dim` 2 or 3, or if another
            argument has a shape that does not fit `pos`. No argument
            broadcasts: `rad` needs one value for each particle. The message
            names the argument, its shape and the shape that fits.

        Example
        -------
        Creating a 3D state for 5 particles:

        >>> import jaxdem as jdem
        >>> import jax.numpy as jnp
        >>>
        >>> my_pos = jnp.array([[0.,0.,0.], [1.,0.,0.], [0.,1.,0.], [0.,0.,1.], [1.,1.,1.]])
        >>> my_rad = jnp.array([0.5, 0.5, 0.5, 0.5, 0.5])
        >>> my_mass = jnp.array([1.0, 1.0, 1.0, 1.0, 1.0])
        >>>
        >>> state_5_particles = jdem.State.create(pos=my_pos, rad=my_rad, mass=my_mass)
        >>> print(f"Shape of positions: {state_5_particles.pos.shape}")
        >>> print(f"Radii: {state_5_particles.rad}")

        """
        if pos is None:
            inferred_shape: tuple[int, ...] | None = None  # (..., N)
            inferred_dim: int | None = dim

            def _update_shape(shape: tuple[int, ...], name: str) -> None:
                nonlocal inferred_shape
                if inferred_shape is None:
                    inferred_shape = shape
                elif inferred_shape != shape:
                    raise ValueError(
                        f"Inconsistent particle shapes while inferring state from arguments: "
                        f"expected {inferred_shape}, got {shape} for `{name}`."
                    )

            def _update_dim(d: int, name: str) -> None:
                nonlocal inferred_dim
                if d not in (2, 3):
                    raise ValueError(
                        f"`{name}` implies invalid dim={d}. Expected 2 or 3."
                    )
                if inferred_dim is None:
                    inferred_dim = d
                elif inferred_dim != d:
                    raise ValueError(
                        f"Conflicting dimensions while inferring state from arguments: "
                        f"dim={inferred_dim} vs dim={d} from `{name}`."
                    )

            vector_fields = {
                "pos_p": pos_p,
                "vel": vel,
                "force": force,
                "facet_vertices": facet_vertices,
            }
            for name, arr in vector_fields.items():
                if arr is None:
                    continue
                a = jnp.asarray(arr)
                if a.ndim < 2:
                    raise ValueError(
                        f"`{name}` must have shape (..., N, dim). Got shape={a.shape}."
                    )
                _update_shape(tuple(a.shape[:-1]), name)
                _update_dim(int(a.shape[-1]), name)

            angular_fields = {
                "ang_vel": ang_vel,
                "torque": torque,
                "inertia": inertia,
            }
            for name, arr in angular_fields.items():
                if arr is None:
                    continue
                a = jnp.asarray(arr)
                if a.ndim < 2:
                    raise ValueError(
                        f"`{name}` must have shape (..., N, 1|3). Got shape={a.shape}."
                    )
                _update_shape(tuple(a.shape[:-1]), name)
                last = int(a.shape[-1])
                if last == 1:
                    _update_dim(2, name)
                elif last == 3:
                    _update_dim(3, name)
                else:
                    raise ValueError(
                        f"`{name}` last axis must be 1 (2D) or 3 (3D). Got {last}."
                    )

            scalar_fields = {
                "rad": rad,
                "_rad": _rad,
                "volume": volume,
                "mass": mass,
                "clump_id": clump_id,
                "mat_id": mat_id,
                "species_id": species_id,
                "fixed": fixed,
                "facet_id": facet_id,
            }
            for name, arr in scalar_fields.items():
                if arr is None:
                    continue
                a = jnp.asarray(arr)
                if a.ndim < 1:
                    raise ValueError(
                        f"`{name}` must have shape (..., N). Got shape={a.shape}."
                    )
                _update_shape(tuple(a.shape), name)

            if bond_id is not None:
                try:
                    a = jnp.asarray(bond_id)
                    if a.ndim >= 1:
                        _update_shape(tuple(a.shape[:-1]), "bond_id")
                except (ValueError, TypeError):
                    pass

            if facet_ids_extra is not None:
                a = jnp.asarray(facet_ids_extra)
                if a.ndim < 2:
                    raise ValueError("`facet_ids_extra` must have shape (..., N, K).")
                _update_shape(tuple(a.shape[:-1]), "facet_ids_extra")
            if facet_vertices_extra is not None:
                a = jnp.asarray(facet_vertices_extra)
                if a.ndim < 3:
                    raise ValueError(
                        "`facet_vertices_extra` must have shape (..., N, K, dim)."
                    )
                _update_shape(tuple(a.shape[:-2]), "facet_vertices_extra")
                _update_dim(int(a.shape[-1]), "facet_vertices_extra")

            if q is not None:
                if isinstance(q, Quaternion):
                    if q.w.shape[-1] != 1 or q.xyz.shape[-1] != 3:
                        raise ValueError(
                            "Quaternion fields must have w.shape[-1]==1 and xyz.shape[-1]==3."
                        )
                    _update_shape(tuple(q.w.shape[:-1]), "q")
                    if q.xyz.shape[:-1] != q.w.shape[:-1]:
                        raise ValueError(
                            "Quaternion `w` and `xyz` leading shapes must match."
                        )
                else:
                    q_arr = jnp.asarray(q)
                    if q_arr.ndim < 2 or q_arr.shape[-1] != 4:
                        raise ValueError(
                            f"`q` array must have shape (..., N, 4). Got shape={q_arr.shape}."
                        )
                    _update_shape(tuple(q_arr.shape[:-1]), "q")

            if inferred_shape is None:
                if inferred_dim is None:
                    pos_c = jnp.zeros((0, 0), dtype=float)
                else:
                    if inferred_dim not in (2, 3):
                        raise ValueError(
                            "State.create(..., pos=None) requires dim in (2, 3) or None. "
                            f"Got dim={inferred_dim}."
                        )
                    pos_c = jnp.zeros((0, inferred_dim), dtype=float)
            else:
                if inferred_shape == ():
                    raise ValueError(
                        "State.create(..., pos=None) needs an argument of shape "
                        "(..., N) to infer the number of particles. `bond_id` "
                        "must have shape (..., N, K) and `q` shape (..., N, 4)."
                    )
                if inferred_dim is None:
                    inferred_dim = 3
                if inferred_dim not in (2, 3):
                    raise ValueError(
                        f"Invalid inferred dim={inferred_dim}. Expected 2 or 3."
                    )
                pos_c = jnp.zeros((*inferred_shape, inferred_dim), dtype=float)
        else:
            pos_c = jnp.asarray(pos, dtype=float)
            if pos_c.ndim < 2:
                raise ValueError(
                    "`pos` must have shape (..., N, dim), one row for each "
                    f"particle. Got shape={pos_c.shape}."
                )

        N = pos_c.shape[-2]
        dim = pos_c.shape[-1]
        if dim not in (2, 3) and (N, dim) != (0, 0):
            raise ValueError(
                "`pos` must have shape (..., N, dim) with dim 2 or 3. "
                f"Got shape={pos_c.shape}."
            )
        ang_dim = 1 if dim == 2 else 3
        lead = pos_c.shape[:-1]
        ang_shape = (*lead, ang_dim)

        def _fit(
            name: str, value: ArrayLike | None, dtype: type, want: tuple[int, ...]
        ) -> jax.Array | None:
            # No argument broadcasts, so a shape that does not fit the
            # positions fails. Say so here, before the arithmetic below does.
            if value is None:
                return None
            arr = jnp.asarray(value, dtype=dtype)
            if arr.shape != want:
                raise ValueError(
                    f"`{name}` must have shape {want} to fit the positions of "
                    f"shape {pos_c.shape}. Got shape={arr.shape}."
                )
            return arr

        pos_p = _fit("pos_p", pos_p, float, pos_c.shape)
        vel = _fit("vel", vel, float, pos_c.shape)
        force = _fit("force", force, float, pos_c.shape)
        facet_vertices = _fit("facet_vertices", facet_vertices, int, pos_c.shape)
        ang_vel = _fit("ang_vel", ang_vel, float, ang_shape)
        torque = _fit("torque", torque, float, ang_shape)
        inertia = _fit("inertia", inertia, float, ang_shape)
        rad = _fit("rad", rad, float, lead)
        _rad = _fit("_rad", _rad, float, lead)
        volume = _fit("volume", volume, float, lead)
        if mat_table is None:  # with a material table the method ignores `mass`
            mass = _fit("mass", mass, float, lead)
        clump_id = _fit("clump_id", clump_id, int, lead)
        mat_id = _fit("mat_id", mat_id, int, lead)
        species_id = _fit("species_id", species_id, int, lead)
        fixed = _fit("fixed", fixed, bool, lead)
        facet_id = _fit("facet_id", facet_id, int, lead)

        pos_p = (
            jnp.zeros_like(pos_c, dtype=float)
            if pos_p is None
            else jnp.asarray(pos_p, dtype=float)
        )
        vel = (
            jnp.zeros_like(pos_c, dtype=float)
            if vel is None
            else jnp.asarray(vel, dtype=float)
        )
        force = (
            jnp.zeros_like(pos_c, dtype=float)
            if force is None
            else jnp.asarray(force, dtype=float)
        )

        if q is None:
            q_quat = Quaternion.create(
                jnp.ones((*pos_c.shape[:-1], 1), dtype=float),
                jnp.zeros((*pos_c.shape[:-1], 3), dtype=float),
            )
        elif not isinstance(q, Quaternion):
            # If it's ArrayLike, assume (..., 4) with [w, x, y, z]
            q_arr = cast(jax.Array, _fit("q", q, float, (*lead, 4)))
            q_quat = Quaternion.create(
                w=q_arr[..., 0:1],
                xyz=q_arr[..., 1:],
            )
        else:
            q_quat = q
            if q.w.shape != (*lead, 1) or q.xyz.shape != (*lead, 3):
                raise ValueError(
                    f"`q` must have `w` of shape {(*lead, 1)} and `xyz` of shape "
                    f"{(*lead, 3)} to fit the positions of shape {pos_c.shape}. "
                    f"Got shapes {q.w.shape} and {q.xyz.shape}."
                )

        ang_vel = (
            jnp.zeros(ang_shape, dtype=float)
            if ang_vel is None
            else jnp.asarray(ang_vel, dtype=float)
        )
        torque = (
            jnp.zeros_like(ang_vel, dtype=float)
            if torque is None
            else jnp.asarray(torque, dtype=float)
        )

        rad = (
            jnp.ones(pos_c.shape[:-1], dtype=float)
            if rad is None
            else jnp.asarray(rad, dtype=float)
        )
        volume = (
            _hypersphere_volume(rad, dim)
            if volume is None
            else jnp.asarray(volume, dtype=float)
        )

        relabel_clumps = clump_id is not None
        clump_id = (
            jnp.broadcast_to(jnp.arange(N, dtype=int), pos_c.shape[:-1])
            if clump_id is None
            else jnp.asarray(clump_id, dtype=int)
        )
        if bond_id is None:
            bond_id = jnp.full((*pos_c.shape[:-1], 1), -1, dtype=int)
        else:
            import numpy as np

            n_lead = len(pos_c.shape[:-1])  # number of (..., N) axes

            # Convert input (array, JAX array, or nested lists with uneven
            # lengths) to a (..., N, W) numpy int array padded with -1.
            # A single host transfer at most; no per-element device syncs.
            conn_np: Any
            try:
                conn_np = np.asarray(bond_id, dtype=int)
                bond_shape = conn_np.shape
                if conn_np.ndim == n_lead:
                    # One uid per particle: (..., N) -> (..., N, 1)
                    conn_np = conn_np[..., None]
            except (ValueError, TypeError):
                # Nested python lists with uneven lengths (unbatched input).
                rows: list[list[int]] = []
                for item in list(cast(Any, bond_id))[:N]:
                    if hasattr(item, "__iter__") and not isinstance(item, str):
                        vals = np.asarray(item).ravel().tolist()
                    else:
                        vals = [item]
                    rows.append([int(v) for v in vals if v is not None])
                width = max(max((len(r) for r in rows), default=0), 1)
                conn_np = np.full((N, width), -1, dtype=int)
                for i, r in enumerate(rows):
                    conn_np[i, : len(r)] = r
                bond_shape = conn_np.shape
            if conn_np.shape[:-1] != lead:
                raise ValueError(
                    f"`bond_id` must have shape {lead} or {lead} + (K,) to fit "
                    f"the positions of shape {pos_c.shape}. Got shape={bond_shape}."
                )
            # The symmetrization below drops an entry that names no particle,
            # so the bond would be lost with no message.
            stray = conn_np[(conn_np < -1) | (conn_np >= N)]
            if stray.size:
                raise ValueError(
                    "`bond_id` entries must be -1 (no partner) or the index of a "
                    f"particle in [0, {N}). Got {int(stray[0])}."
                )

            def _symmetrize(conn: Any) -> Any:
                # conn: (N, W) int array of neighbor uids, -1 padded.
                w = max(conn.shape[-1], 1)
                rows_idx = np.repeat(np.arange(N), conn.shape[-1])
                cols = conn.reshape(-1)
                valid_mask = (cols >= 0) & (cols < N)
                i_idx = rows_idx[valid_mask]
                j_idx = cols[valid_mask]
                if i_idx.size == 0:
                    return np.full((N, w), -1, dtype=int)
                pairs = np.unique(
                    np.stack(
                        (
                            np.concatenate((i_idx, j_idx)),
                            np.concatenate((j_idx, i_idx)),
                        ),
                        axis=1,
                    ),
                    axis=0,
                )
                counts = np.bincount(pairs[:, 0], minlength=N)
                max_deg = max(int(counts.max()), w)
                out = np.full((N, max_deg), -1, dtype=int)
                starts = np.cumsum(counts) - counts
                slot = np.arange(pairs.shape[0]) - starts[pairs[:, 0]]
                out[pairs[:, 0], slot] = pairs[:, 1]
                return out

            if conn_np.ndim == 2:
                bond_np = _symmetrize(conn_np)
            else:
                # Batched: symmetrize each (N, W) slice independently.
                flat = conn_np.reshape((-1, *conn_np.shape[-2:]))
                outs = [_symmetrize(c) for c in flat]
                max_deg = max(o.shape[-1] for o in outs)
                outs = [
                    np.pad(
                        o,
                        ((0, 0), (0, max_deg - o.shape[-1])),
                        constant_values=-1,
                    )
                    for o in outs
                ]
                bond_np = np.stack(outs).reshape((*conn_np.shape[:-2], N, max_deg))
            bond_id = jnp.asarray(bond_np, dtype=int)

        mat_id = (
            jnp.zeros(pos_c.shape[:-1], dtype=int)
            if mat_id is None
            else jnp.asarray(mat_id, dtype=int)
        )
        species_id = (
            jnp.zeros(pos_c.shape[:-1], dtype=int)
            if species_id is None
            else jnp.asarray(species_id, dtype=int)
        )
        fixed = (
            jnp.zeros(pos_c.shape[:-1], dtype=bool)
            if fixed is None
            else jnp.asarray(fixed, dtype=bool)
        )
        facet_id = (
            jnp.full(pos_c.shape[:-1], -1, dtype=int)
            if facet_id is None
            else jnp.asarray(facet_id, dtype=int)
        )
        facet_vertices = (
            jnp.full(pos_c.shape, -1, dtype=int)
            if facet_vertices is None
            else jnp.asarray(facet_vertices, dtype=int)
        )
        extra_count = (
            jnp.asarray(facet_ids_extra).shape[-1]
            if facet_ids_extra is not None
            else (
                jnp.asarray(facet_vertices_extra).shape[-2]
                if facet_vertices_extra is not None
                else 0
            )
        )
        facet_ids_extra = (
            jnp.full((*pos_c.shape[:-1], extra_count), -1, dtype=int)
            if facet_ids_extra is None
            else jnp.asarray(facet_ids_extra, dtype=int)
        )
        facet_vertices_extra = (
            jnp.full((*pos_c.shape[:-1], extra_count, dim), -1, dtype=int)
            if facet_vertices_extra is None
            else jnp.asarray(facet_vertices_extra, dtype=int)
        )

        if mat_table is not None:
            if not isinstance(mat_id, jax.core.Tracer):
                import numpy as np

                # The lookup below takes the last material for such an id.
                ids = np.asarray(mat_id)
                stray = ids[(ids < 0) | (ids >= len(mat_table))]
                if stray.size:
                    raise ValueError(
                        f"`mat_id` entries must lie in [0, {len(mat_table)}), the "
                        f"size of `mat_table`. Got {int(stray[0])}."
                    )
            density = mat_table.density[mat_id]
            mass = density * volume
        else:
            mass = (
                jnp.ones(pos_c.shape[:-1], dtype=float)
                if mass is None
                else jnp.asarray(mass, dtype=float)
            )

        coeff = 0.5 if dim == 2 else 0.4
        sphere_inertia = coeff * mass * rad**2
        # A point (radius zero) has no sphere inertia, and the rotation
        # integrators divide by the inertia: it gets the floor of a facet.
        inertia_scalar = jnp.where(
            sphere_inertia > 0, sphere_inertia, mass * INERTIA_REGULARIZATION
        )
        inertia = (
            inertia_scalar[..., None] * jnp.ones_like(ang_vel, dtype=float)
            if inertia is None
            else jnp.asarray(inertia, dtype=float)
        )

        if N > 0 and relabel_clumps:
            # Relabel clump ids into [0, N) independently per batch: a global
            # unique over a batched (..., N) array can see more than N distinct
            # ids and would corrupt the labels.
            def _relabel(ids: jax.Array) -> jax.Array:
                return jnp.unique(ids, return_inverse=True, size=N)[1]

            flat_ids = clump_id.reshape((-1, N))
            clump_id = jax.vmap(_relabel)(flat_ids).reshape(clump_id.shape)

        # Copy so rad and _rad never share a buffer: aliased leaves break
        # argument donation in jitted entry points (XLA rejects donating the
        # same buffer twice).
        _rad = jnp.copy(rad) if _rad is None else jnp.asarray(_rad, dtype=float)

        state = State(
            pos_c=pos_c,
            pos_p=pos_p,
            vel=vel,
            force=force,
            q=q_quat,
            ang_vel=ang_vel,
            torque=torque,
            rad=rad,
            _rad=_rad,
            volume=volume,
            mass=mass,
            inertia=inertia,
            clump_id=jnp.asarray(clump_id),
            bond_id=jnp.asarray(bond_id),
            facet_id=facet_id,
            facet_vertices=facet_vertices,
            facet_ids_extra=facet_ids_extra,
            facet_vertices_extra=facet_vertices_extra,
            mat_id=mat_id,
            species_id=species_id,
            fixed=fixed,
            only_spheres=only_spheres,
        )

        if not state.is_valid:
            raise ValueError("State is not valid: " + state._shape_report())

        return state

    @staticmethod
    @partial(jax.named_call, name="State.merge")
    def merge(state1: State, state2: State | Sequence[State]) -> State:
        r"""Merge one or more :class:`State` instances into a single new :class:`State`.

        This method concatenates the particles from the provided state(s) onto `state1`.
        The method shifts clump_ids, bond_ids, and facet IDs to keep them
        unique across the merged system.

        Parameters
        ----------
        state1 : State
            The first `State` instance. Its particles will appear first in the merged state.
        state2 : State or Sequence[State]
            The second `State` or a list/tuple of `State` instances to append.

        Returns
        -------
        State
            A new `State` instance containing all particles from both input states.

        Raises
        ------
        ValueError
            If an input state is invalid, or if the spatial dimension (`dim`)
            or batch size (`batch_size`) does not match between states.

        Example
        -------
        >>> import jaxdem as jdem
        >>> import jax.numpy as jnp
        >>>
        >>> state_a = jdem.State.create(pos=jnp.array([[0.0, 0.0], [1.0, 1.0]]), clump_id=jnp.array([0, 1]))
        >>> state_b = jdem.State.create(pos=jnp.array([[2.0, 2.0], [3.0, 3.0]]), clump_id=jnp.array([0, 1]))
        >>> merged_state = jdem.State.merge(state_a, [state_b, state_b, state_b])
        >>> merged_state = jdem.State.merge(state_a, state_b)
        >>>
        >>> print(f"Merged state N: {merged_state.N}")  # Expected: 4
        >>> print(f"Merged state positions:\\n{merged_state.pos}")
        >>> print(f"Merged state clump_ids: {merged_state.clump_id}")  # Expected: [0, 1, 2, 3]

        """
        states_to_merge = [state2] if isinstance(state2, State) else list(state2)
        all_states = [state1, *states_to_merge]

        for s in all_states:
            if not s.is_valid:
                raise ValueError("Invalid state detected: " + s._shape_report())

        non_empty = [s for s in all_states if s.N > 0]

        if not non_empty:
            # Validate that any non-wildcard empty states agree on dim/batch.
            ref = next((s for s in all_states if s.dim != 0), None)
            for s in all_states:
                if ref is not None:
                    if s.dim != 0:
                        if s.dim != ref.dim:
                            raise ValueError("Dimension mismatch")
                    if s.batch_size != ref.batch_size:
                        raise ValueError("Batch size mismatch")
            return all_states[-1]

        ref = non_empty[0]
        pos_ndim = ref.pos_c.ndim
        for s in all_states:
            if s.N == 0:
                if s.dim != 0:
                    if s.dim != ref.dim:
                        raise ValueError("Dimension mismatch")
                # An empty state with no batch axis merges with each batch.
                if s.pos_c.ndim > 2 and s.batch_size != ref.batch_size:
                    raise ValueError("Batch size mismatch")
            else:
                if s.dim != ref.dim:
                    raise ValueError("Dimension mismatch")
                if s.batch_size != ref.batch_size:
                    raise ValueError("Batch size mismatch")

        if len(non_empty) == 1:
            return non_empty[0]

        # Shift IDs of each state by the cumulative offsets of the preceding states.
        c_offset = jnp.asarray(0, dtype=int)
        idx_offset = jnp.asarray(0, dtype=int)
        f_offset = jnp.asarray(0, dtype=int)
        shifted: list[State] = []
        extra_count = max(s.facet_ids_extra.shape[-1] for s in non_empty)
        only_spheres = all(s.only_spheres for s in non_empty)
        for s in non_empty:
            s = State._pad_facet_incidences(s, extra_count)
            shifted.append(
                dataclasses.replace(
                    s,
                    only_spheres=only_spheres,
                    clump_id=s.clump_id + c_offset,
                    bond_id=jnp.where(s.bond_id != -1, s.bond_id + idx_offset, -1),
                    facet_id=jnp.where(s.facet_id != -1, s.facet_id + f_offset, -1),
                    facet_vertices=jnp.where(
                        s.facet_vertices != -1, s.facet_vertices + idx_offset, -1
                    ),
                    facet_ids_extra=jnp.where(
                        s.facet_ids_extra != -1, s.facet_ids_extra + f_offset, -1
                    ),
                    facet_vertices_extra=jnp.where(
                        s.facet_vertices_extra != -1,
                        s.facet_vertices_extra + idx_offset,
                        -1,
                    ),
                )
            )
            c_offset = c_offset + jnp.max(s.clump_id) + 1
            idx_offset = idx_offset + s.N
            f_offset = f_offset + s._next_facet_id()

        # Single concatenation pass per leaf.
        def cat(*leaves: jax.Array) -> jax.Array:
            # If we are merging bond_id (or any array where the axis after the
            # particle axis mismatches), pad with -1. The last axis of a scalar
            # leaf of a batched state is the particle axis: no padding there.
            if leaves[0].ndim >= pos_ndim and len({a.shape[-1] for a in leaves}) > 1:
                max_w = max(a.shape[-1] for a in leaves)
                leaves = tuple(
                    jnp.pad(
                        a,
                        ((0, 0),) * (a.ndim - 1) + ((0, max_w - a.shape[-1]),),
                        constant_values=-1,
                    )
                    for a in leaves
                )
            # Extra facet connectivity has two trailing axes; all other
            # vector/adjacency fields have one, and scalar fields have none.
            axis = -(leaves[0].ndim - pos_ndim + 2)
            return jnp.concatenate(leaves, axis=axis)

        current_state = jax.tree.map(cat, shifted[0], *shifted[1:])

        if not current_state.is_valid:
            raise ValueError(
                "Merged state is not valid: " + current_state._shape_report()
            )

        return current_state

    @staticmethod
    @partial(jax.named_call, name="State.add")
    def add(
        state: State,
        pos: ArrayLike,
        *,
        pos_p: ArrayLike | None = None,
        vel: ArrayLike | None = None,
        force: ArrayLike | None = None,
        q: Quaternion | None | ArrayLike | None = None,
        ang_vel: ArrayLike | None = None,
        torque: ArrayLike | None = None,
        rad: ArrayLike | None = None,
        _rad: ArrayLike | None = None,
        volume: ArrayLike | None = None,
        mass: ArrayLike | None = None,
        inertia: ArrayLike | None = None,
        clump_id: ArrayLike | None = None,
        bond_id: ArrayLike | None = None,
        mat_id: ArrayLike | None = None,
        species_id: ArrayLike | None = None,
        fixed: ArrayLike | None = None,
        mat_table: MaterialTable | None = None,
    ) -> State:
        """Add new particles to an existing :class:`State` instance and return a new `State`.

        Parameters
        ----------
        state : State
            The existing `State` to which the method adds particles.
        pos : jax.typing.ArrayLike
            Array of particle center of mass positions, equivalent to state.pos_c.
            Expected shape: `(..., N, dim)`.
        pos_p : jax.typing.ArrayLike
            Vector relative to the center of mass (pos_p = pos - pos_c) in the
            principal reference frame. This field should be constant. Shape is `(..., N, dim)`.
        vel : jax.typing.ArrayLike or None, optional
            Velocities of the new particle(s). Defaults to zeros.
        force : jax.typing.ArrayLike or None, optional
            Forces of the new particle(s). Defaults to zeros.
        q : Quaternion or array-like, optional
            Initial orientations of the new particle(s). Defaults to identity quaternions.
        ang_vel : jax.typing.ArrayLike or None, optional
            Angular velocities of the new particle(s). Defaults to zeros.
        torque : jax.typing.ArrayLike or None, optional
            Torques of the new particle(s). Defaults to zeros.
        rad : jax.typing.ArrayLike or None, optional
            Radii of the new particle(s). Defaults to ones.
        _rad : jax.typing.ArrayLike or None, optional
            Broad-phase search radii of the new particle(s), used by
            cell-list/neighbor colliders to size the contact-detection box.
            Defaults to `rad`.
        volume : jax.typing.ArrayLike or None, optional
            Volume of the new particle(s) (or area in 2D). Defaults to hypersphere volumes of the radii.
        mass : jax.typing.ArrayLike or None, optional
            Masses of the new particle(s). Defaults to ones. The method
            ignores `mass` when you provide `mat_table`.
        inertia : jax.typing.ArrayLike or None, optional
            Moments of inertia of the new particle(s). Defaults to solid disks (2D)
            or spheres (3D).
        clump_id : jax.typing.ArrayLike or None, optional
            clump_ids of the new clump(s). If `None`, the method generates new IDs.
        bond_id : jax.typing.ArrayLike or None, optional
            List of connected index values for each particle, storing the indices of
            the particles it is connected to. Pass a nested list
            (possibly with uneven lengths), or a 2D array.
            The method symmetrizes the connections and pads them with -1.
            If `None`, defaults to no connections.
        mat_id : jax.typing.ArrayLike or None, optional
            Material IDs of the new particle(s). Defaults to zeros.
        species_id : jax.typing.ArrayLike or None, optional
            Species IDs of the new particle(s). Defaults to zeros.
        fixed : jax.typing.ArrayLike or None, optional
            Fixed status of the new particle(s). Defaults to all `False`.
        mat_table : MaterialTable or None, optional
            Optional material table providing per-material densities. When you
            provide `mat_table`, the method computes masses from `density` and
            particle volume.

        Returns
        -------
        State
            A new `State` instance containing all particles from the original
            `state` plus the newly added particles.

        Raises
        ------
        ValueError
            If the new or merged state is invalid, or batch size or dimension
            differs between existing and new particles.

        Example
        -------
        >>> import jaxdem as jdem
        >>> import jax.numpy as jnp
        >>>
        >>> # Initial state with 4 particles
        >>> state = jdem.State.create(pos=jnp.zeros((4, 2)))
        >>> print(f"Original state N: {state.N}, clump_ids: {state.clump_id}")
        >>>
        >>> # Add a single new particle
        >>> state_with_added_particle = jdem.State.add(
        ...     state,
        ...     pos=jnp.array([[10.0, 10.0]]),
        ...     rad=jnp.array([0.5]),
        ...     mass=jnp.array([2.0]),
        ... )
        >>> print(f"New state N: {state_with_added_particle.N}, clump_ids: {state_with_added_particle.clump_id}")
        >>> print(f"New particle position: {state_with_added_particle.pos[-1]}")
        >>>
        >>> # Add multiple new particles
        >>> state_multiple_added = jdem.State.add(
        ...     state,
        ...     pos=jnp.array([[10.0, 10.0], [11.0, 11.0], [12.0, 12.0]]),
        ... )
        >>> print(f"State with multiple added N: {state_multiple_added.N}, clump_ids: {state_multiple_added.clump_id}")

        """
        state2 = State.create(
            pos=pos,
            only_spheres=state.only_spheres,
            pos_p=pos_p,
            vel=vel,
            force=force,
            q=q,
            ang_vel=ang_vel,
            torque=torque,
            rad=rad,
            _rad=_rad,
            volume=volume,
            mass=mass,
            inertia=inertia,
            clump_id=clump_id,
            bond_id=bond_id,
            mat_id=mat_id,
            species_id=species_id,
            fixed=fixed,
            mat_table=mat_table,
        )
        return State.merge(state, state2)

    @staticmethod
    @partial(jax.named_call, name="State.stack")
    def stack(states: Sequence[State]) -> State:
        r"""Concatenate a sequence of :class:`State` snapshots into a trajectory or batch along axis 0.

        Use this method to collect simulation snapshots over time into a single
        `State` object where the leading dimension represents time, or to
        prepare a batched state.

        Parameters
        ----------
        states : Sequence[State]
            A sequence (e.g., list, tuple) of :class:`State` instances to be stacked.

        Returns
        -------
        State
            A new :class:`State` instance where each attribute is a JAX array with an
            additional leading dimension representing the stacked trajectory.
            For example, if input `pos` was `(N, dim)`, output `pos` will be `(T, N, dim)`.

        Raises
        ------
        ValueError
            If the sequence is empty, an input or stacked state is invalid,
            or if there is a mismatch in
            spatial dimension (`dim`), batch size (`batch_size`), or
            number of particles (`N`) between the states in the sequence.

        Notes
        -----
        - The method does not shift clump_ids, because the leading axis represents **time** (or another batch dimension), not new particles.
        - The method pads `bond_id` and the extra facet incidences with -1 to the widest state.

        Example
        -------
        >>> import jaxdem as jdem
        >>> import jax.numpy as jnp
        >>>
        >>> # Create a sequence of 3 simple 2D snapshots
        >>> snapshot1 = jdem.State.create(pos=jnp.array([[0.,0.], [1.,1.]]), vel=jnp.array([[0.1,0.], [0.0,0.1]]))
        >>> snapshot2 = jdem.State.create(pos=jnp.array([[0.1,0.], [1.,1.1]]), vel=jnp.array([[0.1,0.], [0.0,0.1]]))
        >>> snapshot3 = jdem.State.create(pos=jnp.array([[0.2,0.], [1.,1.2]]), vel=jnp.array([[0.1,0.], [0.0,0.1]]))
        >>>
        >>> trajectory_state = State.stack([snapshot1, snapshot2, snapshot3])
        >>>
        >>> print(f"Trajectory positions shape: {trajectory_state.pos.shape}") # Expected: (3, 2, 2)
        >>> print(f"Positions at time step 0:\\n{trajectory_state.pos[0]}")
        >>> print(f"Positions at time step 1:\\n{trajectory_state.pos[1]}")

        """
        states = list(states)
        if not states:
            raise ValueError("State.stack() received an empty list")

        ref = states[0]
        if not ref.is_valid:
            raise ValueError("first state is invalid: " + ref._shape_report())

        # ---------- consistency checks ---------------------------------
        for s in states[1:]:
            if not s.is_valid:
                raise ValueError("one state is invalid: " + s._shape_report())
            if s.dim != ref.dim:
                raise ValueError("dimension mismatch")
            if s.batch_size != ref.batch_size:
                raise ValueError("batch size mismatch")
            if s.N != ref.N:
                raise ValueError("particle count mismatch")

        # ---------- concatenate every leaf -----------------------------
        extra_count = max(s.facet_ids_extra.shape[-1] for s in states)
        states = [State._pad_facet_incidences(s, extra_count) for s in states]
        # Pad the bond lists to the widest one with -1, as merge does.
        width = max(s.bond_id.shape[-1] for s in states)
        states = [
            (
                s
                if s.bond_id.shape[-1] == width
                else dataclasses.replace(
                    s,
                    bond_id=jnp.pad(
                        s.bond_id,
                        ((0, 0),) * (s.bond_id.ndim - 1)
                        + ((0, width - s.bond_id.shape[-1]),),
                        constant_values=-1,
                    ),
                )
            )
            for s in states
        ]
        if len({s.only_spheres for s in states}) > 1:
            states = [dataclasses.replace(s, only_spheres=False) for s in states]
        stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *states)

        if not stacked.is_valid:
            raise ValueError(
                "stacked State is not valid: " + stacked._shape_report()
            )

        return stacked

    @staticmethod
    @partial(jax.named_call, name="State.unstack")
    def unstack(state: State) -> list[State]:
        """Split a stacked/batched :class:`State` along the leading axis into a Python list.

        This method is the inverse of :meth:`State.stack`:

        - If `stacked = State.stack([s0, s1, ...])`, then `State.unstack(stacked)` returns `[s0, s1, ...]`.

        Notes
        -----
        - The method splits along axis 0 (the leading axis).
        - This method cannot split a single snapshot `State` (e.g. `pos.shape == (N, dim)`),
          because axis 0 would refer to particles, not snapshots.

        """
        if state.pos_c.ndim < 3:
            raise ValueError(
                "State.unstack() expects a stacked/batched State with a leading axis "
                f"(pos_c.ndim >= 3). Got pos_c.shape={state.pos_c.shape}."
            )

        n = int(state.pos_c.shape[0])
        return [jax.tree.map(lambda x, i=i: x[i], state) for i in range(n)]

    @staticmethod
    @partial(jax.named_call, name="State.add_clump")
    def add_clump(
        state: State,
        pos: ArrayLike,
        *,
        pos_p: ArrayLike | None = None,
        vel: ArrayLike | None = None,
        force: ArrayLike | None = None,
        q: Quaternion | None | ArrayLike | None = None,
        ang_vel: ArrayLike | None = None,
        torque: ArrayLike | None = None,
        rad: ArrayLike | None = None,
        volume: ArrayLike | None = None,
        mass: ArrayLike | None = None,
        inertia: ArrayLike | None = None,
        bond_id: ArrayLike | None = None,
        mat_id: ArrayLike | None = None,
        species_id: ArrayLike | None = None,
        fixed: ArrayLike | None = None,
    ) -> State:
        """Add a new clump of multiple spheres to an existing State.
        All spheres in the new clump share the rigid body properties (center of mass position pos_c,
        velocity, mass, orientation q, angular velocity, force, torque, inertia, fixed, and clump_id).
        Only pos_p (offsets in the body reference frame), rad, and the ID fields (mat_id, species_id,
        and bond_id) can vary within a rigid clump.

        The method does not compute the properties of the body. A single `mass`, `volume` or
        `inertia` that you pass goes to every sphere (an array with one entry for each sphere is
        taken as given). The defaults are placeholders: each sphere gets a mass of one and the
        volume and inertia of its own disk or sphere. They are equal for all spheres only when
        the radii are equal, and they are not those of the union of the spheres. With unequal
        radii and the default `inertia`, the spheres turn at different rates, so the clump is
        not a rigid body, and :meth:`validate` refuses the state.
        Before a run, call :func:`jaxdem.utils.compute_clump_properties` on the result: it gives
        every sphere the mass, volume, center of mass, orientation and principal inertia of the
        union. Or pass one `mass`, `volume` and `inertia` for the body.

        Parameters
        ----------
        state : State
            The existing `State` to which the method adds particles.
        pos : jax.typing.ArrayLike
            If `pos_p` is `None`, `pos` gives the absolute coordinates of the spheres in the clump.
            If `pos_p` is not `None`, `pos` gives the center of mass (COM) position of the clump.
            Expected shape: `(..., N, dim)`.
        pos_p : jax.typing.ArrayLike or None, optional
            Vector relative to the center of mass (pos_p = pos - pos_c) in the
            principal reference frame. This field should be constant. Shape is `(..., N, dim)`.
            If `None`, the method computes it from the absolute coordinates in `pos`
            and computes the center of mass with sphere volume weights.
        vel : jax.typing.ArrayLike or None, optional
            Velocities of the new particle(s). Defaults to zeros.
        force : jax.typing.ArrayLike or None, optional
            Forces of the new particle(s). Defaults to zeros.
        q : Quaternion or array-like, optional
            Initial orientations of the new particle(s). Defaults to identity quaternions.
        ang_vel : jax.typing.ArrayLike or None, optional
            Angular velocities of the new particle(s). Defaults to zeros.
        torque : jax.typing.ArrayLike or None, optional
            Torques of the new particle(s). Defaults to zeros.
        rad : jax.typing.ArrayLike or None, optional
            Radii of the new particle(s). Defaults to ones.
        volume : jax.typing.ArrayLike or None, optional
            Volume of the body (or area in 2D), stored on every sphere. If `None`, each
            sphere gets the hypersphere volume of its own radius (a placeholder).
        mass : jax.typing.ArrayLike or None, optional
            Mass of the body, stored on every sphere. Defaults to ones.
        inertia : jax.typing.ArrayLike or None, optional
            Principal moments of inertia of the body, stored on every sphere. If `None`,
            each sphere gets the inertia of a solid disk (2D) or sphere (3D) of its own
            radius (a placeholder).
        bond_id : jax.typing.ArrayLike or None, optional
            List of connected index values for each particle, storing the indices of
            the particles it is connected to. Pass a nested list
            (possibly with uneven lengths), or a 2D array.
            The method symmetrizes the connections and pads them with -1.
            If `None`, defaults to no connections.
        mat_id : jax.typing.ArrayLike or None, optional
            Material IDs of the new particle(s). Defaults to zeros.
        species_id : jax.typing.ArrayLike or None, optional
            Species IDs of the new particle(s). Defaults to zeros.
        fixed : jax.typing.ArrayLike or None, optional
            Fixed status of the new particle(s). Defaults to all `False`.

        Returns
        -------
        State
            A new `State` instance containing all particles from the original
            `state` plus the newly added particles.

        """
        pos = jnp.asarray(pos)
        dim = pos.shape[-1]
        ang_dim = 1 if dim == 2 else 3

        if pos_p is None:
            # Case 1: pos represents absolute positions of the spheres.
            # We compute the COM using sphere volumes as weights.
            N_new = pos.shape[-2]
            if rad is None:
                rad_arr = jnp.ones(pos.shape[:-1])
            else:
                rad_arr = jnp.asarray(rad)

            # Compute sphere volumes for center of mass weighting
            vol_arr = _hypersphere_volume(rad_arr, dim)

            vol_sum = jnp.sum(vol_arr, axis=-1, keepdims=True)
            com = jnp.sum(pos * vol_arr[..., None], axis=-2) / jnp.where(
                vol_sum == 0, 1.0, vol_sum
            )

            pos_c = jnp.broadcast_to(com[..., None, :], pos.shape)
            raw_pos_p = pos - pos_c

            if q is not None:
                if isinstance(q, Quaternion):
                    q_obj = q
                else:
                    q_arr = jnp.asarray(q)
                    q_obj = Quaternion(w=q_arr[..., 0:1], xyz=q_arr[..., 1:])
                pos_p = Quaternion.rotate_back(q_obj, raw_pos_p)
            else:
                pos_p = raw_pos_p
        else:
            # Case 2: pos is already the COM (broadcast it to pos_c of shape (..., N_new, dim))
            pos_p = jnp.asarray(pos_p)
            N_new = pos_p.shape[-2]

            if pos.ndim == 1:
                com = pos
            else:
                com = pos[..., 0, :]

            pos_c = jnp.broadcast_to(com[..., None, :], (*pos_p.shape[:-2], N_new, dim))

        def broadcast_field(
            val: ArrayLike | None, shape: tuple[int, ...], dtype: Any
        ) -> None | jax.Array:
            return (
                jnp.broadcast_to(jnp.asarray(val, dtype=dtype), shape)
                if val is not None
                else None
            )

        rad = jnp.asarray(rad) if rad is not None else None

        vel = broadcast_field(vel, pos_c.shape, float)
        force = broadcast_field(force, pos_c.shape, float)

        ang_vel = broadcast_field(ang_vel, (*pos_c.shape[:-1], ang_dim), float)
        torque = broadcast_field(torque, (*pos_c.shape[:-1], ang_dim), float)
        inertia = broadcast_field(inertia, (*pos_c.shape[:-1], ang_dim), float)

        if q is not None:
            if isinstance(q, Quaternion):
                w = jnp.broadcast_to(
                    jnp.asarray(q.w, dtype=float), (*pos_c.shape[:-1], 1)
                )
                xyz = jnp.broadcast_to(
                    jnp.asarray(q.xyz, dtype=float), (*pos_c.shape[:-1], 3)
                )
                q = Quaternion(w=w, xyz=xyz)
            else:
                # If passed as ArrayLike (w, x, y, z), broadcast to (..., N, 4)
                q = broadcast_field(q, (*pos_c.shape[:-1], 4), float)

        mass = broadcast_field(mass, pos_c.shape[:-1], float)
        volume = broadcast_field(volume, pos_c.shape[:-1], float)

        clump_id = broadcast_field(0, pos_c.shape[:-1], int)
        mat_id = broadcast_field(mat_id, pos_c.shape[:-1], int)
        species_id = broadcast_field(species_id, pos_c.shape[:-1], int)
        fixed = broadcast_field(fixed, pos_c.shape[:-1], bool)

        state2 = State.create(
            pos=pos_c,
            pos_p=pos_p,
            vel=vel,
            force=force,
            q=q,
            ang_vel=ang_vel,
            torque=torque,
            rad=rad,
            volume=volume,
            mass=mass,
            inertia=inertia,
            clump_id=clump_id,
            bond_id=bond_id,
            mat_id=mat_id,
            species_id=species_id,
            fixed=fixed,
        )
        return State.merge(state, state2)

    @staticmethod
    def add_facet(
        state: State,
        vertices: ArrayLike,
        *,
        vel: ArrayLike | None = None,
        force: ArrayLike | None = None,
        q: Quaternion | None | ArrayLike | None = None,
        ang_vel: ArrayLike | None = None,
        torque: ArrayLike | None = None,
        thickness: float = 0.0,
        mass: ArrayLike | None = None,
        mat_id: ArrayLike | None = None,
        species_id: ArrayLike | None = None,
        fixed: ArrayLike | None = None,
        rigid: bool = True,
        safety_factor: float = 1.0,
    ) -> State:
        """Add a new facet clump (2D line segment or 3D triangle) of vertex spheres to an existing State.

        Note: Facets that this method adds do not share vertices. Each facet has its own copy of the vertex particles.

        Parameters
        ----------
        state : State
            The existing state.
        vertices : ArrayLike
            Vertices of one facet, shape (V, dim). Leading batch axes are unsupported.
        vel : ArrayLike or None, optional
            Initial linear velocity.
        force : ArrayLike or None, optional
            Initial force.
        q : Quaternion or ArrayLike or None, optional
            Initial orientations for flexible vertices. Rigid construction
            derives its orientation from the supplied vertices.
        ang_vel : ArrayLike or None, optional
            Initial angular velocities.
        torque : ArrayLike or None, optional
            Initial torques.
        thickness : float, optional
            Physical thickness/radius of the facet vertex spheres. A rigid
            facet is the solid at this distance from the segment or triangle:
            its volume, center of mass and inertia are those of that solid.
            With no thickness, the mass stays on the facet.
        mass : ArrayLike or None, optional
            Mass of the facets.
        mat_id : ArrayLike or None, optional
            Material IDs.
        species_id : ArrayLike or None, optional
            Species IDs.
        fixed : ArrayLike or None, optional
            Whether the facet vertices are fixed in space.
        rigid : bool, default True
            If True, the facet is rigid: all vertices share one clump ID, and the method
            computes the clump inertia and orientation. If False, the facet is flexible:
            its vertices behave like individual spheres with sphere moments of
            inertia, the supplied orientations, and unique clump IDs.
        safety_factor : float, default 1.0
            Factor that scales `_rad` to enlarge the broad-phase detection box.
        """
        vertices = jnp.asarray(vertices, dtype=float)
        dim = vertices.shape[-1]
        V = vertices.shape[-2]
        if V not in (2, 3):
            raise ValueError(
                "Facets must be 2D segments (2 vertices) or 3D triangles "
                f"(3 vertices). Got {V} vertices."
            )
        if V != dim:
            raise ValueError(
                f"Number of vertices ({V}) must match spatial dimension ({dim})."
            )

        if vertices.shape[:-2]:
            raise NotImplementedError(
                "State.add_facet supports a single facet per call: `vertices` must "
                f"have shape (V, dim). Got shape {vertices.shape}. "
                "Call add_facet once per facet instead."
            )
        ang_dim = 1 if dim == 2 else 3
        vel_arr: Any
        force_arr: Any
        ang_vel_arr: Any
        torque_arr: Any
        mass_arr: Any
        mat_id_arr: Any
        species_id_arr: Any
        fixed_arr: Any

        if rigid:

            def check_single(
                val: Any, name: str, suffix_shape: tuple[int, ...] = ()
            ) -> None:
                if val is None:
                    return
                arr = jnp.asarray(val)
                if arr.shape == (V, *suffix_shape) and V != 1:
                    raise ValueError(
                        f"For rigid facets, `{name}` must be a single value per facet, not per-vertex. "
                        f"Got shape {arr.shape}."
                    )

            check_single(vel, "vel", (dim,))
            check_single(force, "force", (dim,))
            check_single(ang_vel, "ang_vel", (ang_dim,))
            check_single(torque, "torque", (ang_dim,))
            check_single(thickness, "thickness", ())
            check_single(mass, "mass", ())
            check_single(mat_id, "mat_id", ())
            check_single(species_id, "species_id", ())
            check_single(fixed, "fixed", ())

            com = jnp.mean(vertices, axis=-2)
            rad_scalar = jnp.asarray(thickness)
            while rad_scalar.ndim > 0:
                rad_scalar = jnp.squeeze(rad_scalar, axis=-1)
            rad_scalar = jnp.broadcast_to(rad_scalar, ())
            rad = jnp.broadcast_to(rad_scalar[..., None], (V,))

            # Broad-phase radius: facet contacts are keyed on the facet's
            # primary vertex, so each vertex's search ball must reach the
            # farthest contact point of its own facet — the farthest vertex
            # of the (convex) facet, plus the surface thickness.
            vertex_sep = linalg.norm(
                vertices[..., :, None, :] - vertices[..., None, :, :]
            )
            max_vertex_sep = jnp.max(vertex_sep, axis=-1)
            _rad = (max_vertex_sep + rad) * safety_factor

            if dim == 3:
                v10 = vertices[..., 1, :] - vertices[..., 0, :]
                v20 = vertices[..., 2, :] - vertices[..., 0, :]
                volume_scalar = 0.5 * linalg.norm(linalg.cross(v10, v20))
            else:
                v10 = vertices[..., 1, :] - vertices[..., 0, :]
                volume_scalar = linalg.norm(v10)

            if mass is None:
                mass_scalar = jnp.ones((), dtype=float)
            else:
                mass_scalar = jnp.asarray(mass, dtype=float)
                while mass_scalar.ndim > 0:
                    mass_scalar = jnp.squeeze(mass_scalar, axis=-1)
                mass_scalar = jnp.broadcast_to(mass_scalar, ())

            # The solid is the facet grown by its thickness: a flat closed mesh
            # with one face on each side. With no thickness (or no area), the
            # mass stays on the facet.
            layer = _mesh_offset_moments(
                vertices - com,
                jnp.stack([jnp.arange(V), jnp.arange(V)[::-1]]),
                rad_scalar.astype(vertices.dtype),
            )
            solid = (rad_scalar > 0.0) & (volume_scalar > 0.0)
            size = jnp.where(solid, layer[0], 1.0)
            shift = jnp.where(solid, layer[1] / size, 0.0)
            spread = layer[2] / size - shift[:, None] * shift[None, :]

            if dim == 3:
                midpoints = 0.5 * (vertices + jnp.roll(vertices, -1, axis=0)) - com
                C = (mass_scalar / 3.0) * jnp.einsum("ki,kj->ij", midpoints, midpoints)
                C = jnp.where(solid, mass_scalar * spread, C)
                com = com + shift
                trace_C = jnp.trace(C, axis1=-2, axis2=-1)[..., None, None]
                I_tensor = trace_C * jnp.eye(3) - C

                w, v_rot = jnp.linalg.eigh(I_tensor)
                inertia_scalar = w + (mass_scalar * INERTIA_REGULARIZATION)[..., None]

                det = jnp.linalg.det(v_rot)
                v_rot = jnp.where(
                    det[..., None, None] < 0, v_rot.at[..., :, 2].multiply(-1.0), v_rot
                )

                q_obj = Quaternion.from_rotation_matrix(v_rot)
                pos_p = Quaternion.rotate_back(q_obj, vertices - com[..., None, :])
                inertia = inertia_scalar
            else:
                half_len = volume_scalar / 2.0
                inertia_scalar = (1.0 / 12.0) * mass_scalar * volume_scalar**2
                inertia_scalar = jnp.where(
                    solid, mass_scalar * jnp.trace(spread), inertia_scalar
                )
                inertia = (inertia_scalar + mass_scalar * INERTIA_REGULARIZATION)[
                    ..., None
                ]

                diff = vertices[..., 1, :] - vertices[..., 0, :]
                theta = jnp.atan2(diff[..., 1], diff[..., 0])
                q_w = jnp.cos(theta / 2.0)[..., None]
                q_xyz = jnp.zeros((*theta.shape, 3))
                q_xyz = q_xyz.at[..., 2].set(jnp.sin(theta / 2.0))
                q_obj = Quaternion.create(w=q_w, xyz=q_xyz)

                v0 = jnp.stack([-half_len, jnp.zeros_like(half_len)], axis=-1)
                v1 = jnp.stack([half_len, jnp.zeros_like(half_len)], axis=-1)
                pos_p = jnp.stack([v0, v1], axis=-2)

            volume_scalar = jnp.where(solid, layer[0], volume_scalar)
            volume_arr = jnp.broadcast_to(volume_scalar[..., None], (V,))
            mass_arr = jnp.broadcast_to(mass_scalar[..., None], (V,))
            inertia_arr = jnp.broadcast_to(inertia[..., None, :], (V, ang_dim))

            mat_id_arr = _broadcast_param(
                mat_id if mat_id is not None else 0, (), V, (), int
            )
            species_id_arr = _broadcast_param(
                species_id if species_id is not None else 0, (), V, (), int
            )
            fixed_arr = _broadcast_param(
                fixed if fixed is not None else False, (), V, (), bool
            )

            state2 = State.add_clump(
                state=state,
                pos=jnp.broadcast_to(com[..., None, :], (V, dim)),
                pos_p=pos_p,
                vel=vel,
                force=force,
                q=q_obj,
                ang_vel=ang_vel,
                torque=torque,
                rad=rad,
                volume=volume_arr,
                mass=mass_arr,
                inertia=inertia_arr,
                mat_id=mat_id_arr,
                species_id=species_id_arr,
                fixed=fixed_arr,
            )

            N_old = state.N
            f_offset = state._next_facet_id()

            new_facet_vertices_local = jnp.broadcast_to(
                jnp.arange(
                    V,
                ),
                (V, V),
            )

            facet_id_to_set = jnp.full((V,), f_offset, dtype=int)
            facet_vertices_to_set = new_facet_vertices_local + N_old

            updated_facet_id = state2.facet_id.at[..., N_old:].set(
                facet_id_to_set.ravel()
            )
            updated_facet_vertices = state2.facet_vertices.at[..., N_old:, :].set(
                facet_vertices_to_set.reshape((V, dim))
            )
            updated_rad_search = state2._rad.at[..., N_old:].set(_rad.ravel())

            state2.facet_id = updated_facet_id
            state2.facet_vertices = updated_facet_vertices
            state2._rad = updated_rad_search

            return state2

        else:
            rad = jnp.broadcast_to(jnp.asarray(thickness), (V,))

            # Broad-phase radius keyed on the primary vertex: see the rigid
            # branch above.
            vertex_sep = linalg.norm(
                vertices[..., :, None, :] - vertices[..., None, :, :]
            )
            max_vertex_sep = jnp.max(vertex_sep, axis=-1)
            _rad = (max_vertex_sep + rad) * safety_factor

            vel_arr = _broadcast_param(vel, (), V, (dim,), float)
            force_arr = _broadcast_param(force, (), V, (dim,), float)
            ang_vel_arr = _broadcast_param(ang_vel, (), V, (ang_dim,), float)
            torque_arr = _broadcast_param(torque, (), V, (ang_dim,), float)
            mass_arr = _broadcast_param(mass, (), V, (), float)
            mat_id_arr = _broadcast_param(mat_id, (), V, (), int)
            species_id_arr = _broadcast_param(species_id, (), V, (), int)
            fixed_arr = _broadcast_param(fixed, (), V, (), bool)

            if q is not None:
                if not isinstance(q, Quaternion):
                    q_arr = jnp.asarray(q)
                    q_obj = Quaternion.create(w=q_arr[..., 0:1], xyz=q_arr[..., 1:])
                else:
                    q_obj = q

                if q_obj.w.shape == (V, 1):
                    q_broadcasted = q_obj
                else:
                    qw = q_obj.w
                    qxyz = q_obj.xyz
                    if qw.shape == (1,):
                        qw = jnp.expand_dims(qw, -2)
                        qxyz = jnp.expand_dims(qxyz, -2)
                    qw_broadcasted = jnp.broadcast_to(qw, (V, 1))
                    qxyz_broadcasted = jnp.broadcast_to(qxyz, (V, 3))
                    q_broadcasted = Quaternion.create(
                        w=qw_broadcasted, xyz=qxyz_broadcasted
                    )
            else:
                q_broadcasted = None

            new_facet_vertices_local = jnp.broadcast_to(
                jnp.arange(
                    V,
                ),
                (V, V),
            )

            facet_id_arr = jnp.zeros((V,), dtype=int)
            clump_id = jnp.arange(V, dtype=int).reshape((V,))

            state2 = State.create(
                pos=vertices,
                pos_p=jnp.zeros_like(vertices),
                vel=vel_arr,
                force=force_arr,
                q=q_broadcasted,
                ang_vel=ang_vel_arr,
                torque=torque_arr,
                rad=rad,
                _rad=_rad,
                mass=mass_arr,
                clump_id=clump_id,
                facet_id=facet_id_arr,
                facet_vertices=new_facet_vertices_local,
                mat_id=mat_id_arr,
                species_id=species_id_arr,
                fixed=fixed_arr,
            )
            return State.merge(state, state2)

    @staticmethod
    def add_mesh(
        state: State,
        vertices: ArrayLike,
        faces: ArrayLike,
        *,
        vel: ArrayLike | None = None,
        force: ArrayLike | None = None,
        q: Quaternion | None | ArrayLike | None = None,
        ang_vel: ArrayLike | None = None,
        torque: ArrayLike | None = None,
        thickness: float = 0.0,
        mass: ArrayLike | None = None,
        mat_id: ArrayLike | None = None,
        species_id: ArrayLike | None = None,
        fixed: ArrayLike | None = None,
        rigid: bool = True,
        filled: bool = True,
        safety_factor: float = 1.0,
    ) -> State:
        """Add a new mesh (a collection of facets) of vertex spheres to an existing State.

        Parameters
        ----------
        state : State
            The existing state.
        vertices : ArrayLike
            Vertices of one mesh, shape (V_mesh, dim). Leading batch axes are unsupported.
        faces : ArrayLike
            Faces of the mesh (indices into vertices), shape (F, dim). The
            indices are integers and start at 0. An index in ``[-V_mesh, 0)``
            counts from the last vertex. Any other index outside
            ``[0, V_mesh)`` raises ``ValueError``: JAX would read the nearest
            vertex in its place, with no message. A traced ``faces`` (inside
            ``jax.jit``) has no such check.
        vel : ArrayLike or None, optional
            Initial linear velocity.
        force : ArrayLike or None, optional
            Initial force.
        q : Quaternion or ArrayLike or None, optional
            Initial orientations for flexible vertices. Rigid construction
            derives its orientation from the supplied vertices.
        ang_vel : ArrayLike or None, optional
            Initial angular velocities.
        torque : ArrayLike or None, optional
            Initial torques.
        thickness : float, optional
            Physical thickness/radius of the facet vertex spheres. The contact
            surface is at this distance from the mesh, so a filled rigid mesh
            is the solid grown by ``thickness``: its volume, center of mass
            and inertia are those of the grown solid (exact for a convex
            mesh, to first order in ``thickness`` for a concave one).
        mass : ArrayLike or None, optional
            Total mass of a rigid mesh, or per-particle mass for duplicated
            face vertices when ``rigid=False``.
        mat_id : ArrayLike or None, optional
            Material IDs.
        species_id : ArrayLike or None, optional
            Species IDs.
        fixed : ArrayLike or None, optional
            Whether the facet vertices are fixed in space.
        rigid : bool, default True
            If True, the mesh is rigid: all vertices share one clump ID, and the method
            computes the clump inertia and orientation. If False, the mesh is flexible.
        filled : bool, default True
            If True, the mesh represents a filled solid polyhedron/polygon: a closed mesh
            whose faces all point outward (in 2D, the segments of a polygon in
            counter-clockwise order). Faces that point inward give a negative volume.
            If False, it represents a hollow boundary shell with its mass on the mesh,
            whatever the thickness.
        safety_factor : float, default 1.0
            Factor that scales `_rad` to enlarge the broad-phase detection box.
        """
        import numpy as np

        vertices = jnp.asarray(vertices, dtype=float)
        faces = jnp.asarray(faces, dtype=int)
        dim = vertices.shape[-1]
        V_face = faces.shape[-1]
        if V_face != dim:
            raise ValueError(
                f"Each face must have {dim} vertices. Got shape {faces.shape}."
            )

        if vertices.shape[:-2]:
            raise NotImplementedError(
                "State.add_mesh supports a single mesh per call: `vertices` must "
                f"have shape (V_mesh, dim). Got shape {vertices.shape}. "
                "Call add_mesh once per mesh instead."
            )
        if not isinstance(faces, jax.core.Tracer):
            # JAX clamps an index outside the array with no message: the mesh
            # would take another vertex.
            index = np.asarray(faces)
            n_vertices = vertices.shape[-2]
            outside = index[(index < -n_vertices) | (index >= n_vertices)]
            if outside.size:
                raise ValueError(
                    f"`faces` holds the vertex index {outside[0].item()}, and "
                    f"`vertices` has {n_vertices} vertices. Vertex indices "
                    f"start at 0: each one must lie in [0, {n_vertices}), or in "
                    f"[{-n_vertices}, 0) to count from the last vertex."
                )
        ang_dim = 1 if dim == 2 else 3
        vel_arr: Any
        force_arr: Any
        ang_vel_arr: Any
        torque_arr: Any
        mass_arr: Any
        mat_id_arr: Any
        species_id_arr: Any
        fixed_arr: Any

        face_vertices = vertices[faces]

        F = faces.shape[-2]
        V = dim

        if rigid:

            def check_single(
                val: Any, name: str, suffix_shape: tuple[int, ...] = ()
            ) -> None:
                if val is None:
                    return
                arr = jnp.asarray(val)
                if arr.shape == (vertices.shape[-2], *suffix_shape):
                    raise ValueError(
                        f"For rigid meshes, `{name}` must be a single value per mesh, not per-vertex. "
                        f"Got shape {arr.shape}."
                    )

            check_single(vel, "vel", (dim,))
            check_single(force, "force", (dim,))
            check_single(ang_vel, "ang_vel", (ang_dim,))
            check_single(torque, "torque", (ang_dim,))
            check_single(thickness, "thickness", ())
            check_single(mass, "mass", ())
            check_single(mat_id, "mat_id", ())
            check_single(species_id, "species_id", ())
            check_single(fixed, "fixed", ())

            com, I_val, vol_or_area = _compute_single_mesh_properties(
                vertices, faces, dim, filled, jnp.mean(jnp.asarray(thickness))
            )

            if mass is None:
                mass_scalar = jnp.ones((), dtype=float)
            else:
                mass_scalar = jnp.asarray(mass, dtype=float)

            density = mass_scalar / jnp.where(vol_or_area == 0.0, 1.0, vol_or_area)
            if dim == 3:
                scaled_I_val = I_val * density[..., None, None]
                w, v_rot = jnp.linalg.eigh(scaled_I_val)
                inertia_scalar = w + (mass_scalar * INERTIA_REGULARIZATION)[..., None]

                det = jnp.linalg.det(v_rot)
                v_rot = jnp.where(
                    det[..., None, None] < 0, v_rot.at[..., :, 2].multiply(-1.0), v_rot
                )

                q_obj = Quaternion.from_rotation_matrix(v_rot)
                raw_pos_p = face_vertices - com[..., None, None, :]
                raw_pos_p_flat = raw_pos_p.reshape((F * V, dim))
                pos_p_flat = Quaternion.rotate_back(q_obj, raw_pos_p_flat)
                pos_p = pos_p_flat.reshape((F, V, dim))
                inertia = inertia_scalar
            else:
                scaled_I_val = I_val * density
                inertia_scalar = scaled_I_val + mass_scalar * INERTIA_REGULARIZATION
                inertia = inertia_scalar[..., None]

                q_obj = Quaternion.create(jnp.ones((1,)), jnp.zeros((3,)))
                raw_pos_p = face_vertices - com[..., None, None, :]
                pos_p = raw_pos_p

            rad = jnp.broadcast_to(jnp.asarray(thickness)[..., None, None], (F, V))

            # Broad-phase radius: per-vertex within each face — facet contacts
            # are keyed on each face's primary vertex (see State.add_facet).
            vertex_sep = linalg.norm(
                face_vertices[..., :, None, :] - face_vertices[..., None, :, :]
            )
            max_vertex_sep = jnp.max(vertex_sep, axis=-1)
            _rad = (max_vertex_sep + rad) * safety_factor

            volume_arr = jnp.broadcast_to(vol_or_area[..., None, None], (F, V))
            # Clump convention: every clump member stores the total clump mass.
            mass_arr = jnp.broadcast_to(mass_scalar[..., None, None], (F, V))
            inertia_arr = jnp.broadcast_to(inertia[..., None, None, :], (F, V, ang_dim))

            mat_id_arr = _broadcast_mesh_param(
                mat_id if mat_id is not None else 0, (), F, V, (), int
            )
            species_id_arr = _broadcast_mesh_param(
                species_id if species_id is not None else 0, (), F, V, (), int
            )
            fixed_arr = _broadcast_mesh_param(
                fixed if fixed is not None else False, (), F, V, (), bool
            )

            state2 = State.add_clump(
                state=state,
                pos=jnp.broadcast_to(com[..., None, None, :], (F, V, dim)).reshape(
                    (F * V, dim)
                ),
                pos_p=pos_p.reshape((F * V, dim)),
                vel=vel,
                force=force,
                q=q_obj,
                ang_vel=ang_vel,
                torque=torque,
                rad=rad.reshape((F * V,)),
                volume=volume_arr.reshape((F * V,)),
                mass=mass_arr.reshape((F * V,)),
                inertia=inertia_arr.reshape((F * V, ang_dim)),
                mat_id=mat_id_arr.reshape((F * V,)),
                species_id=species_id_arr.reshape((F * V,)),
                fixed=fixed_arr.reshape((F * V,)),
            )

            N_old = state.N
            f_offset = state._next_facet_id()

            vertices_of_faces = jnp.arange(
                F * V,
            ).reshape(F, V)
            new_facet_vertices = jnp.broadcast_to(
                vertices_of_faces[:, None, :], (F, V, V)
            )

            facet_id_to_set = (
                jnp.broadcast_to(
                    jnp.arange(F, dtype=int).reshape((F, 1)),
                    (F, V),
                )
                + f_offset
            )
            facet_vertices_to_set = new_facet_vertices + N_old

            updated_facet_id = state2.facet_id.at[..., N_old:].set(
                facet_id_to_set.ravel()
            )
            updated_facet_vertices = state2.facet_vertices.at[..., N_old:, :].set(
                facet_vertices_to_set.reshape((F * V, dim))
            )
            updated_rad_search = state2._rad.at[..., N_old:].set(
                _rad.reshape((F * V,)).ravel()
            )

            state2.facet_id = updated_facet_id
            state2.facet_vertices = updated_facet_vertices
            state2._rad = updated_rad_search

            return state2

        else:
            # Flexible mesh
            # Compute _rad: per-vertex within each face — facet contacts are
            # keyed on each face's primary vertex (see State.add_facet).
            rad = jnp.broadcast_to(jnp.asarray(thickness)[..., None, None], (F, V))
            vertex_sep = linalg.norm(
                face_vertices[..., :, None, :] - face_vertices[..., None, :, :]
            )
            max_vertex_sep = jnp.max(vertex_sep, axis=-1)
            _rad = (max_vertex_sep + rad) * safety_factor

            pos = face_vertices.reshape((F * V, dim))
            pos_p = jnp.zeros_like(pos)

            vel_arr = _broadcast_mesh_param(vel, (), F, V, (dim,), float)
            if vel_arr is not None:
                vel_arr = vel_arr.reshape((F * V, dim))

            force_arr = _broadcast_mesh_param(force, (), F, V, (dim,), float)
            if force_arr is not None:
                force_arr = force_arr.reshape((F * V, dim))

            ang_vel_arr = _broadcast_mesh_param(ang_vel, (), F, V, (ang_dim,), float)
            if ang_vel_arr is not None:
                ang_vel_arr = ang_vel_arr.reshape((F * V, ang_dim))

            torque_arr = _broadcast_mesh_param(torque, (), F, V, (ang_dim,), float)
            if torque_arr is not None:
                torque_arr = torque_arr.reshape((F * V, ang_dim))

            mass_arr = _broadcast_mesh_param(mass, (), F, V, (), float)
            if mass_arr is not None:
                mass_arr = mass_arr.reshape((F * V,))

            mat_id_arr = _broadcast_mesh_param(
                mat_id if mat_id is not None else 0, (), F, V, (), int
            )
            if mat_id_arr is not None:
                mat_id_arr = mat_id_arr.reshape((F * V,))

            species_id_arr = _broadcast_mesh_param(
                species_id if species_id is not None else 0, (), F, V, (), int
            )
            if species_id_arr is not None:
                species_id_arr = species_id_arr.reshape((F * V,))

            fixed_arr = _broadcast_mesh_param(
                fixed if fixed is not None else False, (), F, V, (), bool
            )
            if fixed_arr is not None:
                fixed_arr = fixed_arr.reshape((F * V,))

            if q is not None:
                if not isinstance(q, Quaternion):
                    q_arr = jnp.asarray(q)
                    q_obj = Quaternion.create(w=q_arr[..., 0:1], xyz=q_arr[..., 1:])
                else:
                    q_obj = q
                qw = jnp.broadcast_to(q_obj.w, (F, V, 1))
                qxyz = jnp.broadcast_to(q_obj.xyz, (F, V, 3))
                q_broadcasted = Quaternion.create(
                    w=qw.reshape((F * V, 1)),
                    xyz=qxyz.reshape((F * V, 3)),
                )
            else:
                q_broadcasted = None

            vertices_of_faces = jnp.arange(
                F * V,
            ).reshape(F, V)
            new_facet_vertices = jnp.broadcast_to(
                vertices_of_faces[:, None, :], (F, V, V)
            )

            facet_id_to_set = jnp.broadcast_to(
                jnp.arange(F, dtype=int).reshape((F, 1)),
                (F, V),
            )
            clump_id = jnp.arange(F * V, dtype=int).reshape((F * V,))

            state2 = State.create(
                pos=pos,
                pos_p=pos_p,
                vel=vel_arr,
                force=force_arr,
                q=q_broadcasted,
                ang_vel=ang_vel_arr,
                torque=torque_arr,
                rad=rad.reshape((F * V,)),
                _rad=_rad.reshape((F * V,)),
                mass=mass_arr,
                clump_id=clump_id,
                facet_id=facet_id_to_set.reshape((F * V,)),
                facet_vertices=new_facet_vertices.reshape((F * V, dim)),
                mat_id=mat_id_arr,
                species_id=species_id_arr,
                fixed=fixed_arr,
            )
            return State.merge(state, state2)

    @staticmethod
    def add_contact_facets(state: State, elements: ArrayLike) -> State:
        """Attach contact segments or triangles to existing physical nodes.

        ``elements`` has shape ``(F, dim)`` and contains state array indices.
        Faces may share nodes; contact forces from every incident face add to
        the same nodal dynamics. This method preserves particle properties,
        including masses, radii, species, clumps and bonded-neighbor exclusions.
        The existing nodal radii define the contact thickness.

        Construct topology on a single snapshot outside JIT, then use
        :meth:`stack` or ``jax.vmap`` for batched simulations. Each face must
        connect independent nodes or vertices belonging to one rigid clump,
        and its vertices must share a species. Elasticity requires a separate
        bonded force model; attaching contact faces creates no bonds.
        """
        import numpy as np

        if state.pos_c.ndim != 2:
            raise ValueError("State.add_contact_facets requires an unbatched state.")
        if not state.is_valid:
            raise ValueError(
                "Contact facets require a valid 2D or 3D state. "
                + state._shape_report()
            )
        if state.dim not in (2, 3):
            raise ValueError(
                "Contact facets require a valid 2D or 3D state. "
                f"`pos_c` has shape {state.pos_c.shape}."
            )
        faces = np.asarray(elements)
        if faces.size == 0 and faces.shape == (0,):
            faces = np.empty((0, state.dim), dtype=int)
        if faces.ndim != 2 or faces.shape[1] != state.dim:
            raise ValueError("`elements` must have shape (F, dim).")
        if not np.issubdtype(faces.dtype, np.integer):
            raise ValueError("Contact facet vertex indices must be integers.")
        if np.any(faces < 0) or np.any(faces >= state.N):
            raise ValueError("Contact facet vertex indices must lie in [0, N).")
        if any(len(set(face)) != state.dim for face in faces):
            raise ValueError("Contact facets require distinct vertex indices.")
        state._validate_contact_topology()
        if len(faces) == 0:
            return state

        first_ids = np.array(state.facet_id, copy=True)
        first_vertices = np.array(state.facet_vertices, copy=True)
        old_extra_ids = np.asarray(state.facet_ids_extra)
        old_extra_vertices = np.asarray(state.facet_vertices_extra)
        known_faces = {
            tuple(sorted(int(v) for v in face))
            for face in first_vertices[first_ids >= 0]
        }
        known_faces.update(
            tuple(sorted(int(v) for v in face))
            for face in old_extra_vertices[old_extra_ids >= 0]
        )
        clumps = np.asarray(state.clump_id)
        species = np.asarray(state.species_id)
        _, clump_sizes = np.unique(clumps, return_counts=True)
        # Clump IDs need not be dense after selection or manual construction.
        clump_size = dict(zip(np.unique(clumps), clump_sizes, strict=True))
        for face in faces:
            key = tuple(sorted(int(v) for v in face))
            if key in known_faces:
                raise ValueError("Duplicate contact facets are not supported.")
            known_faces.add(key)
            if np.any(species[face] != species[face[0]]):
                raise ValueError(
                    "All vertices of a contact facet must share the same species_id."
                )
            ids = clumps[face]
            independent = all(clump_size[c] == 1 for c in ids)
            if not independent and not np.all(ids == ids[0]):
                raise ValueError(
                    "A contact facet must connect independent nodes "
                    "or vertices of one rigid clump."
                )

        extra_ids = [list(row[row >= 0]) for row in old_extra_ids]
        extra_vertices = [
            [np.array(face, copy=True) for face in row[mask >= 0]]
            for row, mask in zip(old_extra_vertices, old_extra_ids, strict=True)
        ]
        next_id = int(state._next_facet_id())
        for offset, face in enumerate(faces):
            facet_id = next_id + offset
            for node in face:
                if first_ids[node] < 0:
                    first_ids[node] = facet_id
                    first_vertices[node] = face
                else:
                    extra_ids[node].append(facet_id)
                    extra_vertices[node].append(face)
        capacity = max((len(row) for row in extra_ids), default=0)
        padded_ids = np.full((state.N, capacity), -1, dtype=first_ids.dtype)
        padded_vertices = np.full(
            (state.N, capacity, state.dim), -1, dtype=first_vertices.dtype
        )
        for node, (ids, vertices) in enumerate(
            zip(extra_ids, extra_vertices, strict=True)
        ):
            padded_ids[node, : len(ids)] = ids
            if vertices:
                padded_vertices[node, : len(vertices)] = vertices
        return dataclasses.replace(
            state,
            only_spheres=False,
            facet_id=jnp.asarray(first_ids),
            facet_vertices=jnp.asarray(first_vertices),
            facet_ids_extra=jnp.asarray(padded_ids),
            facet_vertices_extra=jnp.asarray(padded_vertices),
        )

    @staticmethod
    def add_connected_facet(
        state: State,
        vertex_specs: list[int | ArrayLike],
        *,
        vel: ArrayLike | None = None,
        force: ArrayLike | None = None,
        q: Quaternion | None | ArrayLike | None = None,
        ang_vel: ArrayLike | None = None,
        torque: ArrayLike | None = None,
        thickness: float = 0.0,
        mass: ArrayLike | None = None,
        mat_id: ArrayLike | None = None,
        species_id: ArrayLike | None = None,
        fixed: ArrayLike | None = None,
        rigid: bool = True,
        safety_factor: float = 1.0,
    ) -> State:
        """Add a new facet that connects existing vertices, new vertices, or both, to the State.

        Parameters
        ----------
        state : State
            The existing state.
        vertex_specs : list of int or ArrayLike
            Each spec is one vertex of the new facet.
            A scalar integer (or scalar array) spec is the index of an existing vertex.
            Any other spec is a position array of shape (dim,) for a new vertex.
        vel, force, ang_vel, torque : ArrayLike or None, optional
            Initial values of each new vertex. Default zero. A rigid body
            gives its own values to its new vertices (see Notes).
        q : Quaternion or ArrayLike or None, optional
            Used only when each vertex is new, as in :meth:`add_facet`.
        thickness : float, optional
            Radius of each new vertex sphere.
        mass : ArrayLike or None, optional
            Mass of each new vertex. The first value is used for all of
            them. Default 1.
        mat_id : ArrayLike or None, optional
            Material ID of the new vertices. Default 0.
        species_id : ArrayLike or None, optional
            Species ID of the new vertices. It must equal the species ID of
            the existing vertices, and ``None`` takes theirs.
        fixed : ArrayLike or None, optional
            Whether the new vertices are fixed in space. Default False.
        rigid : bool, default True
            Whether the new vertices join the rigid body of the existing
            vertices. It must equal the rigidity of the existing vertices.
        safety_factor : float, default 1.0
            Factor that scales `_rad` to enlarge the broad-phase detection box.

        Notes
        -----
        With no existing vertex in ``vertex_specs``, the call is
        :meth:`add_facet` with the same options.

        With ``rigid=True``, each new vertex joins the rigid body of the
        existing vertices. The body keeps its mass, center of mass and inertia.
        Each new vertex adds a solid sphere of mass ``mass`` and radius
        ``thickness`` at its position, and the parallel axis theorem joins
        them. The new vertices take the velocity, angular velocity, force,
        torque and ``fixed`` of the body. A facet between existing vertices
        adds contact geometry only.
        """
        import numpy as np

        if state.pos_c.ndim != 2:
            raise ValueError("State.add_connected_facet requires an unbatched state.")
        dim = state.dim
        V = len(vertex_specs)
        if V not in (2, 3):
            raise ValueError(
                "Facet must be a 2D segment (2 vertices) or 3D triangle "
                f"(3 vertices). Got {V} vertices."
            )
        if V != dim:
            raise ValueError(
                f"Number of vertices ({V}) must match spatial dimension ({dim})."
            )

        existing_uids = []
        new_positions = []
        spec_is_existing = []

        for spec in vertex_specs:
            spec_arr = jnp.asarray(spec)
            if spec_arr.ndim == 0 and jnp.issubdtype(spec_arr.dtype, jnp.integer):
                uid = int(spec_arr)
                if uid < 0 or uid >= state.N:
                    raise ValueError(f"Existing vertex index {uid} is out of bounds.")
                existing_uids.append(uid)
                spec_is_existing.append(True)
            else:
                new_positions.append(spec_arr)
                spec_is_existing.append(False)

        if len(set(existing_uids)) != len(existing_uids):
            raise ValueError("Contact facets require distinct vertex indices.")

        # 1. Check species_id condition
        if species_id is None:
            if existing_uids:
                target_species_id = int(cast(Any, state.species_id[existing_uids[0]]))
                for uid in existing_uids:
                    if int(cast(Any, state.species_id[uid])) != target_species_id:
                        raise ValueError(
                            "All connected existing vertices must share the same species_id."
                        )
            else:
                target_species_id = 0
        else:
            target_species_id = int(cast(Any, jnp.asarray(species_id).ravel()[0]))
            for uid in existing_uids:
                if int(cast(Any, state.species_id[uid])) != target_species_id:
                    raise ValueError(
                        f"Existing vertex {uid} species_id ({state.species_id[uid]}) "
                        f"does not match target species_id ({target_species_id})."
                    )

        # 2. Check hybrid facets (rigid vs flexible)
        if existing_uids:
            is_rigid_vertex = []
            for uid in existing_uids:
                clump_id_val = int(state.clump_id[uid])
                clump_size = int(np.sum(np.asarray(state.clump_id) == clump_id_val))
                is_rigid_vertex.append(clump_size > 1)
            if any(is_rigid_vertex) != all(is_rigid_vertex):
                raise ValueError(
                    "Cannot mix rigid and flexible existing vertices in the same facet."
                )

            clump_rigid = is_rigid_vertex[0]
            if rigid != clump_rigid:
                raise ValueError(
                    f"Requested rigid={rigid} does not match the rigidity of the existing connected vertices "
                    f"(rigid={clump_rigid}). Hybrid facets are not supported."
                )

            if clump_rigid:
                target_clump_id = int(state.clump_id[existing_uids[0]])
                for uid in existing_uids:
                    if int(state.clump_id[uid]) != target_clump_id:
                        raise ValueError(
                            "All connected existing rigid vertices must belong to the same clump."
                        )
            else:
                target_clump_id = None
        else:
            clump_rigid = rigid
            target_clump_id = None

        # If all vertices are new, defer to add_facet directly
        if len(existing_uids) == 0:
            return State.add_facet(
                state,
                jnp.stack(new_positions, axis=0),
                vel=vel,
                force=force,
                q=q,
                ang_vel=ang_vel,
                torque=torque,
                thickness=thickness,
                mass=mass,
                mat_id=mat_id,
                species_id=species_id,
                fixed=fixed,
                rigid=rigid,
                safety_factor=safety_factor,
            )

        ang_dim = 1 if dim == 2 else 3

        # Create new particles if any
        new_N = len(new_positions)
        if new_N > 0:
            new_pos = jnp.stack(new_positions, axis=0)

            if mass is None:
                new_mass = jnp.ones(new_N, dtype=float)
            else:
                mass_val = jnp.asarray(mass).ravel()[0]
                new_mass = jnp.full(new_N, mass_val, dtype=float)

            new_vel = jnp.broadcast_to(
                jnp.asarray(vel) if vel is not None else jnp.zeros(dim), (new_N, dim)
            )
            new_force = jnp.broadcast_to(
                jnp.asarray(force) if force is not None else jnp.zeros(dim),
                (new_N, dim),
            )
            new_ang_vel = jnp.broadcast_to(
                jnp.asarray(ang_vel) if ang_vel is not None else jnp.zeros(ang_dim),
                (new_N, ang_dim),
            )
            new_torque = jnp.broadcast_to(
                jnp.asarray(torque) if torque is not None else jnp.zeros(ang_dim),
                (new_N, ang_dim),
            )
            new_mat_id = jnp.broadcast_to(
                jnp.asarray(mat_id) if mat_id is not None else jnp.zeros((), dtype=int),
                (new_N,),
            )
            new_fixed = jnp.broadcast_to(
                jnp.asarray(fixed) if fixed is not None else jnp.zeros((), dtype=bool),
                (new_N,),
            )
            new_species_id = jnp.full(new_N, target_species_id, dtype=int)

            state_new = State.create(
                pos=new_pos,
                vel=new_vel,
                force=new_force,
                q=None,
                ang_vel=new_ang_vel,
                torque=new_torque,
                rad=jnp.full(new_N, thickness, dtype=float),
                mass=new_mass,
                mat_id=new_mat_id,
                species_id=new_species_id,
                fixed=new_fixed,
            )

            N_old = state.N
            state2 = State.merge(state, state_new)
            new_uids = [N_old + i for i in range(new_N)]
        else:
            state2 = state
            N_old = state.N
            new_uids = []

        # Map specs to the unique IDs in the merged state2
        facet_uids = []
        new_idx = 0
        for i, is_existing in enumerate(spec_is_existing):
            if is_existing:
                facet_uids.append(int(cast(Any, vertex_specs[i])))
            else:
                facet_uids.append(new_uids[new_idx])
                new_idx += 1

        # Join new rigid members before validating the complete face topology.
        if rigid and target_clump_id is not None and new_uids:
            state2 = dataclasses.replace(
                state2,
                clump_id=state2.clump_id.at[jnp.array(new_uids)].set(target_clump_id),
            )
        state2 = State.add_contact_facets(state2, jnp.array([facet_uids]))

        # 4. Update search radius _rad
        facet_uid_arr = jnp.array(facet_uids)
        com_facet = jnp.mean(state2.pos[facet_uid_arr], axis=0)
        dist = linalg.norm(state2.pos[facet_uid_arr] - com_facet)
        rad_val = (dist + state2.rad[facet_uid_arr]) * safety_factor
        state2._rad = state2._rad.at[facet_uid_arr].max(rad_val)

        # Existing-only attachments change contact topology, not the body's
        # mass distribution, principal frame or inertia.
        if rigid and new_uids and target_clump_id is not None:
            clump_idxs = jnp.where(state2.clump_id == target_clump_id)[0]
            new_ids = jnp.asarray(new_uids, dtype=int)
            old = existing_uids[0]

            # The body keeps its own mass, center and inertia. Each new vertex
            # adds a solid sphere with its own mass and radius. The parallel
            # axis theorem joins them: `d` holds the center of the body and of
            # each sphere, from the new center of mass.
            M_old = state2.mass[old]
            m_new = state2.mass[new_ids]
            M_sum = M_old + jnp.sum(m_new)
            P_new = state2.pos[new_ids]
            com = (
                M_old * state2.pos_c[old] + jnp.sum(m_new[:, None] * P_new, axis=0)
            ) / jnp.where(M_sum == 0.0, 1.0, M_sum)
            relative_pos = state2.pos[clump_idxs] - com[None, :]
            d = jnp.concatenate((state2.pos_c[old][None, :], P_new)) - com[None, :]
            m = jnp.concatenate((M_old[None], m_new))
            shift = jnp.sum(m * jnp.sum(d * d, axis=-1))
            ball = jnp.sum(m_new * state2.rad[new_ids] ** 2)
            floor = jnp.sum(m_new) * INERTIA_REGULARIZATION
            if dim == 3:
                # Rows: the principal axes of the body in the lab frame.
                axes = Quaternion.rotate(
                    Quaternion.create(w=state2.q.w[old], xyz=state2.q.xyz[old]),
                    jnp.eye(3),
                )
                I_tensor = (
                    jnp.einsum("k,ki,kj->ij", state2.inertia[old], axes, axes)
                    + (shift + 0.4 * ball) * jnp.eye(3)
                    - jnp.einsum("k,ki,kj->ij", m, d, d)
                )
                w, v_rot = jnp.linalg.eigh(I_tensor)
                inertia_val = w + floor
                det = jnp.linalg.det(v_rot)
                v_rot = jnp.where(det < 0, v_rot.at[:, 2].multiply(-1.0), v_rot)
                q_clump_full = Quaternion.from_rotation_matrix(v_rot[None, :, :])
                q_clump = Quaternion.create(
                    w=q_clump_full.w[0], xyz=q_clump_full.xyz[0]
                )
                pos_p_clump = Quaternion.rotate_back(q_clump, relative_pos)
            else:
                inertia_val = state2.inertia[old] + shift + 0.5 * ball + floor
                q_clump = Quaternion.create(jnp.ones(1), jnp.zeros(3))
                pos_p_clump = relative_pos

            state2.pos_c = state2.pos_c.at[clump_idxs].set(com)
            state2.inertia = state2.inertia.at[clump_idxs].set(inertia_val)
            # Clump convention: each member stores the values of the body.
            state2.mass = state2.mass.at[clump_idxs].set(M_sum)
            state2.volume = state2.volume.at[clump_idxs].set(
                state2.volume[old] + jnp.sum(state2.volume[new_ids])
            )
            for name in ("vel", "force", "ang_vel", "torque", "fixed"):
                values = getattr(state2, name)
                setattr(state2, name, values.at[new_ids].set(values[old]))
            # Assigning `pos_p` and `q` also refreshes the `_pos_p_rot`
            # cache (consumed by `state.pos`).
            state2.pos_p = state2.pos_p.at[clump_idxs].set(pos_p_clump)
            state2.q = Quaternion.create(
                w=state2.q.w.at[clump_idxs].set(q_clump.w),
                xyz=state2.q.xyz.at[clump_idxs].set(q_clump.xyz),
            )

        return state2


_STATE_META_FIELDS: tuple[str, ...] = ("only_spheres",)
_STATE_DATA_FIELDS: tuple[str, ...] = tuple(
    f.name for f in dataclasses.fields(State) if f.name not in _STATE_META_FIELDS
)
_STATE_DATA_KEYS: tuple[jax.tree_util.GetAttrKey, ...] = tuple(
    jax.tree_util.GetAttrKey(name) for name in _STATE_DATA_FIELDS
)


def _state_flatten(state: State) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    return (
        tuple(getattr(state, name) for name in _STATE_DATA_FIELDS),
        tuple(getattr(state, name) for name in _STATE_META_FIELDS),
    )


def _state_flatten_with_keys(
    state: State,
) -> tuple[tuple[tuple[jax.tree_util.GetAttrKey, Any], ...], tuple[Any, ...]]:
    children, aux = _state_flatten(state)
    return tuple(zip(_STATE_DATA_KEYS, children, strict=True)), aux


def _state_unflatten(aux: tuple[Any, ...], children: Iterable[Any]) -> State:
    kwargs: dict[str, Any] = dict(zip(_STATE_DATA_FIELDS, children, strict=True))
    kwargs.update(zip(_STATE_META_FIELDS, aux, strict=True))
    # Preserve `_pos_p_rot` across JAX pytree unflattens without re-rotating `pos_p`.
    with _suspend_rotation_cache_refresh():
        return State(**kwargs)


jax.tree_util.register_pytree_with_keys(
    State, _state_flatten_with_keys, _state_unflatten, flatten_func=_state_flatten
)


def _broadcast_param(
    val: Any,
    batch_shape: tuple[int, ...],
    V: int,
    suffix_shape: tuple[int, ...],
    dtype: Any,
) -> jax.Array | None:
    if val is None:
        return None
    arr = jnp.asarray(val, dtype=dtype)
    target_shape_per_vertex = (*batch_shape, V, *suffix_shape)
    target_shape_single = (*batch_shape, *suffix_shape)
    if arr.shape == target_shape_per_vertex:
        return arr
    if arr.shape == target_shape_single:
        axis_idx = len(batch_shape)
        arr_expanded = jnp.expand_dims(arr, axis_idx)
        return jnp.broadcast_to(arr_expanded, target_shape_per_vertex)
    return jnp.broadcast_to(arr, target_shape_per_vertex)


def _broadcast_mesh_param(
    val: Any,
    batch_shape: tuple[int, ...],
    F: int,
    V: int,
    suffix_shape: tuple[int, ...],
    dtype: Any,
) -> jax.Array | None:
    if val is None:
        return None
    arr = jnp.asarray(val, dtype=dtype)
    target_shape_per_vertex = (*batch_shape, F, V, *suffix_shape)
    target_shape_single = (*batch_shape, *suffix_shape)
    if arr.shape == target_shape_per_vertex:
        return arr
    if arr.shape == target_shape_single:
        axis_idx = len(batch_shape)
        arr_expanded = jnp.expand_dims(arr, axis_idx)
        arr_expanded = jnp.expand_dims(arr_expanded, axis_idx)
        return jnp.broadcast_to(arr_expanded, target_shape_per_vertex)
    return jnp.broadcast_to(arr, target_shape_per_vertex)


def _mesh_offset_moments(
    points: jax.Array, faces: jax.Array, thickness: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Moments of the layer between a closed mesh and its offset surface.

    Return the measure, the first moment and the second moment about the
    origin of ``points`` for the points outside the mesh that are closer to
    it than ``thickness``. Faces must point outward. The layer is a prism on
    each face, a wedge of a cylinder on each edge and a sector of a sphere on
    each corner (2D: a rectangle on each segment and a sector of a disc on
    each corner). This is exact for a convex mesh. At a concave edge the
    layer overlaps itself; that edge counts as a negative wedge, so the result
    is then exact only to first order in ``thickness``.
    """
    dim = points.shape[-1]
    t = thickness
    # Same position, same index: faces that repeat a vertex (an STL triangle
    # soup) still share their edges.
    points, ids = jnp.unique(points, axis=0, return_inverse=True, size=points.shape[0])
    ids = ids.reshape(-1)[faces]
    corners = points[ids]

    def outer(u: jax.Array, v: jax.Array) -> jax.Array:
        return u[..., :, None] * v[..., None, :]

    def sym(u: jax.Array, v: jax.Array) -> jax.Array:
        return outer(u, v) + outer(v, u)

    def mean_outer(simplex: jax.Array) -> jax.Array:
        """Mean of r r^T over a segment or a triangle."""
        k = simplex.shape[-2]
        total = jnp.sum(simplex, axis=-2)
        vertex_sum = jnp.einsum("...ki,...kj->...ij", simplex, simplex)
        return (vertex_sum + outer(total, total)) / (k * (k + 1))

    # A prism (2D: a rectangle) of height t on each face.
    if dim == 3:
        normal, size = linalg.unit_and_norm(
            linalg.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        )
        size = 0.5 * size
    else:
        along, size = linalg.unit_and_norm(corners[:, 1] - corners[:, 0])
        normal = jnp.stack([along[:, 1], -along[:, 0]], axis=-1)
    center = jnp.mean(corners, axis=1)
    measure = t * jnp.sum(size)
    first = jnp.sum(size[:, None] * (t * center + t**2 / 2 * normal), axis=0)
    second = jnp.sum(
        size[:, None, None]
        * (
            t * mean_outer(corners)
            + t**2 / 2 * sym(center, normal)
            + t**3 / 3 * outer(normal, normal)
        ),
        axis=0,
    )

    # A wedge of a cylinder on each edge (2D: a sector of a disc on each
    # corner). The normal turns by ``angle`` from this face to the next one.
    if dim == 3:
        tail, head = ids.ravel(), jnp.roll(ids, -1, axis=1).ravel()  # half-edges
        low, high = jnp.minimum(tail, head), jnp.maximum(tail, head)
        # The sort puts the two half-edges of each edge next to each other.
        order = jnp.lexsort((high, low))
        index = jnp.arange(order.size)
        twin = (
            jnp.zeros_like(order)
            .at[order]
            .set(order[jnp.minimum(index ^ 1, order.size - 1)])
        )
        found = (low[twin] == low) & (high[twin] == high) & (twin != index)
        ends = jnp.stack([points[tail], points[head]], axis=1)
        along, weight = linalg.unit_and_norm(ends[:, 1] - ends[:, 0])
        weight = 0.5 * weight  # Each edge has two half-edges.
        own, other = jnp.repeat(normal, 3, axis=0), normal[twin // 3]
        side = linalg.cross(along, own)
    else:
        tail, head = ids[:, 0], ids[:, 1]
        order = jnp.argsort(tail)
        after = order[jnp.minimum(jnp.searchsorted(tail[order], head), order.size - 1)]
        found = tail[after] == head
        ends = points[head][:, None, :]
        weight = jnp.ones_like(size)
        own, other, side = normal, normal[after], along
    angle = jnp.where(
        found, jnp.arctan2(linalg.dot(other, side), linalg.dot(other, own)), 0.0
    )
    # A lone facet has a face on each side: the normal turns by pi around its
    # rim. Rounding must not make that -pi.
    angle = jnp.where(angle < 1e-6 - jnp.pi, jnp.pi, angle)
    sin, cos = jnp.sin(angle), jnp.cos(angle)
    # Integrals of n and of n n^T over the arc of the normal.
    arc = sin[:, None] * own + (1.0 - cos)[:, None] * side
    arc_outer = 0.5 * (
        (angle + sin * cos)[:, None, None] * outer(own, own)
        + (angle - sin * cos)[:, None, None] * outer(side, side)
        + (sin**2)[:, None, None] * sym(own, side)
    )
    middle = jnp.mean(ends, axis=1)
    measure += t**2 / 2 * jnp.sum(weight * angle)
    first += jnp.sum(
        weight[:, None] * (t**2 / 2 * angle[:, None] * middle + t**3 / 3 * arc),
        axis=0,
    )
    second += jnp.sum(
        weight[:, None, None]
        * (
            t**2 / 2 * angle[:, None, None] * mean_outer(ends)
            + t**3 / 3 * sym(middle, arc)
            + t**4 / 4 * arc_outer
        ),
        axis=0,
    )

    # A sector of a sphere on each corner. Its solid angle is 2 pi minus the
    # angles of the faces at the corner.
    if dim == 3:
        spoke = linalg.unit(jnp.roll(corners, -1, axis=1) - corners)
        back = linalg.unit(jnp.roll(corners, 1, axis=1) - corners)
        face_angle = jnp.arccos(jnp.clip(linalg.dot(spoke, back), -1.0, 1.0))
        zero = jnp.zeros(points.shape[0], dtype=points.dtype)
        solid = 2.0 * jnp.pi * zero.at[ids.ravel()].set(1.0) - zero.at[ids.ravel()].add(
            face_angle.ravel()
        )
        # Each half-edge gives a part of the integral of n over the sector at
        # its tail.
        pull = -0.5 * angle[:, None] * along
        measure += t**3 / 3 * jnp.sum(solid)
        first += t**3 / 3 * jnp.sum(solid[:, None] * points, axis=0)
        first += t**4 / 4 * jnp.sum(pull, axis=0)
        second += jnp.sum(
            solid[:, None, None]
            * (t**3 / 3 * outer(points, points) + t**5 / 15 * jnp.eye(3)),
            axis=0,
        )
        second += jnp.sum(
            t**4 / 4 * sym(ends[:, 0], pull) - t**5 / 30 * sym(arc, along), axis=0
        )
    return measure, first, second


@jax.jit(static_argnames=["dim", "filled"])
def _compute_single_mesh_properties(
    vertices: jax.Array,
    faces: jax.Array,
    dim: int,
    filled: bool,
    thickness: jax.Array | float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Integrate mesh mass moments in local coordinates to avoid cancellation.

    A filled mesh is the solid grown by ``thickness``: the moments include the
    layer between the mesh and its contact surface.
    """
    origin = vertices[0] if vertices.shape[0] else jnp.zeros(dim, dtype=vertices.dtype)
    local = vertices - origin
    A, B = local[faces[:, 0]], local[faces[:, 1]]
    if dim == 3:
        C = local[faces[:, 2]]
        if filled:
            measure = (1.0 / 6.0) * linalg.dot(linalg.cross(A, B), C)
            centroid_denominator, moment_denominator = 4.0, 20.0
        else:
            measure = 0.5 * linalg.norm(linalg.cross(B - A, C - A))
            centroid_denominator, moment_denominator = 3.0, 12.0
    elif filled:
        measure = 0.5 * linalg.cross(A, B)[..., 0]
        centroid_denominator, moment_denominator = 3.0, 12.0
    else:
        measure = linalg.norm(B - A)
        centroid_denominator, moment_denominator = 2.0, 6.0

    vertex_sum = A + B
    if dim == 3:
        vertex_sum = vertex_sum + C
    centroid = vertex_sum / centroid_denominator
    # Integral r r^T = measure/(d+1)/(d+2) * (sum v v^T + S S^T).
    numerator = A[:, :, None] * A[:, None, :] + B[:, :, None] * B[:, None, :]
    if dim == 3:
        numerator = numerator + C[:, :, None] * C[:, None, :]
    numerator = numerator + vertex_sum[:, :, None] * vertex_sum[:, None, :]
    second_moment = (measure[:, None, None] / moment_denominator) * numerator
    total_measure = jnp.sum(measure)
    first_moment = jnp.sum(measure[:, None] * centroid, axis=0)
    total_covariance = jnp.sum(second_moment, axis=0)
    if filled:
        # Inward faces give negative moments: keep that sign for the layer.
        inward = total_measure < 0.0
        sign = jnp.where(inward, -1.0, 1.0)
        layer = _mesh_offset_moments(
            local,
            jnp.where(inward, faces[:, ::-1], faces),
            jnp.asarray(thickness, dtype=local.dtype),
        )
        total_measure = total_measure + sign * layer[0]
        first_moment = first_moment + sign * layer[1]
        total_covariance = total_covariance + sign * layer[2]
    safe_measure = jnp.where(total_measure == 0.0, 1.0, total_measure)
    com = first_moment / safe_measure
    cov_com = total_covariance - total_measure * (com[:, None] * com[None, :])
    inertia = (
        jnp.trace(cov_com) * jnp.eye(3) - cov_com if dim == 3 else jnp.trace(cov_com)
    )
    return com + origin, inertia, total_measure
