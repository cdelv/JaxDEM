# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Force-law interfaces."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ..factory import Factory

if TYPE_CHECKING:  # pragma: no cover
    from ..state import State
    from ..system import System


def _safe_sqrt(value: jax.Array) -> jax.Array:
    """Square root with zero derivative convention at zero."""
    pos = value > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, value, 1.0)), 0.0)


def _damping_ratio(restitution: jax.Array) -> jax.Array:
    """Viscoelastic damping ratio ``beta`` from restitution coefficient ``e``."""
    positive = restitution > 0.0
    ln_e = jnp.log(jnp.where(positive, restitution, 1.0))
    return jnp.where(positive, -ln_e / jnp.sqrt(jnp.pi * jnp.pi + ln_e * ln_e), 1.0)


@jax.tree_util.register_dataclass
@dataclass(slots=True)
class ForceModel(Factory, ABC):
    """Abstract base class for inter-particle force laws and their potential energies.

    Concrete subclasses implement specific force and energy models, such as
    linear springs and Hertzian contacts.

    Every law has the same :meth:`force <jaxdem.forces.ForceModel.force>` and :meth:`energy <jaxdem.forces.ForceModel.energy>` signatures. A law
    without pair memory returns its ``history`` argument unchanged and ignores
    ``advance_history``; a law without velocity-dependent terms ignores
    ``quasistatic``.

    Notes
    ------
    - The :meth:`force <jaxdem.forces.ForceModel.force>` and :meth:`energy <jaxdem.forces.ForceModel.energy>` methods must handle the case where
      `i` and `j` refer to the same particle (`i == j`). Self-interaction
      calls can occur.

    Example
    --------
    To define a custom force model, inherit from :class:`ForceModel <jaxdem.forces.ForceModel>` and implement
    its abstract methods:

    >>> @ForceModel.register("myCustomForce")
    ... @jax.tree_util.register_dataclass
    ... @dataclass(slots=True)
    ... class MyCustomForce(ForceModel):
    ...     ...

    """

    laws: tuple[ForceModel, ...] = ()
    """
    Tuple of other :class:`ForceModel <jaxdem.forces.ForceModel>` instances that compose this force model.

    Only :class:`LawCombiner <jaxdem.forces.law_combiner.LawCombiner>` sums
    these laws, for example a spring force plus a damping force. Each other
    law ignores the field.
    """

    @property
    def supports_analytical_energy_gradient(self) -> bool:
        """Whether force is the negative analytical gradient of ``energy``.

        Translational components use body-center positions and rotational
        components use world angular increments. Force laws are assumed to
        satisfy this contract by default. Laws that do not must override this
        property with ``False``; value-based minimizers then differentiate
        ``energy`` directly, with stored pair history held fixed.
        """
        return True

    @property
    def has_pair_torque(self) -> bool:
        """Whether ``force`` can return nonzero pair torque about a sphere's center.

        Central force laws set this to ``False`` so colliders can skip
        accumulating and scattering identically zero pair torques while still
        adding clump lever-arm moments ``r_p x F``.
        """
        return True

    @property
    def supports_sorted_order(self) -> bool:
        """Whether ``force`` and ``energy`` are invariant to permuting particle indices.

        Built-in sphere laws that read only per-particle fields indexed by
        ``i`` and ``j`` set this to ``True``, allowing spatial colliders to
        evaluate pairs directly in cell-sorted order for coalesced memory
        access. Laws whose state arrays store raw particle indices (such as
        facet vertex tables) keep this ``False``.
        """
        return False

    @property
    def species_capacity(self) -> int | None:
        """Smallest species-table capacity reachable through this law.

        Ordinary laws do not constrain species identifiers. Composite laws
        override this capability so callers need not inspect concrete types.
        """
        return None

    @staticmethod
    @abstractmethod
    @jax.jit(static_argnames=("advance_history", "quasistatic"))
    def force(
        i: int,
        j: int,
        pos: jax.Array,
        state: State,
        system: System,
        history: jax.Array,
        *,
        advance_history: bool = True,
        quasistatic: bool = False,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Compute the force and torque on particle :math:`i` from particle :math:`j`.

        Parameters
        ----------
        i : int
            Index of the first particle (on which the interaction acts).
        j : int
            Index of the second particle (which exerts the interaction).
        pos : jax.Array
            Particle positions.
        state : State
            Current state of the simulation.
        system : System
            Simulation system configuration.
        history : jax.Array
            Stored pair memory with trailing shape ``history_shape(dim)``.
            Laws without memory return it unchanged.
        advance_history : bool, optional
            Advance the stored memory over this step. When false, the law
            evaluates with the stored memory and returns it exactly.
        quasistatic : bool, optional
            No time passes during this evaluation. ``state.vel``,
            ``state.ang_vel``, and the domain's image rates then encode a
            finite displacement divided by ``system.dt`` (see
            :func:`jaxdem.colliders.advance_history`). The law must switch
            off every velocity-dependent force, and its memory update must
            depend on velocity only through ``velocity * system.dt``, so the
            result is independent of ``dt``.

        Returns
        -------
        Tuple[jax.Array, jax.Array, jax.Array]
            ``(force, torque, history)``.

        """
        raise NotImplementedError

    @staticmethod
    @jax.jit
    def energy(
        i: int,
        j: int,
        pos: jax.Array,
        state: State,
        system: System,
        history: jax.Array,
    ) -> jax.Array:
        """Compute the pair potential energy.

        Parameters
        ----------
        i : int
            Index of the first particle.
        j : int
            Index of the second particle.
        pos : jax.Array
            Particle positions.
        state : State
            Current state of the simulation.
        system : System
            Simulation system configuration.
        history : jax.Array
            Stored pair memory. Laws without memory ignore it.

        Returns
        -------
        jax.Array
            Scalar potential energy of the interaction between particles
            :math:`i` and :math:`j`.

        """
        raise NotImplementedError(
            f"{type(system.force_model).__name__} does not implement pair energy."
        )

    def search_radii(self, state: State, system: System) -> jax.Array:
        """Return conservative radii for a single search snapshot.

        A nonzero pair interaction must fit within the sum of the two bounds.
        Custom finite-range laws must override this method to use accelerated
        colliders; the naive all-pairs collider does not require a bound.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must declare search_radii for spatial search."
        )

    def search_aabbs(
        self, state: State, system: System
    ) -> tuple[jax.Array, jax.Array] | None:
        """Return optional per-primitive axis-aligned bounding boxes ``(center, half_extent)``.

        Returns ``None`` when spherical ``search_radii`` bounds suffice. Models
        with strongly anisotropic primitives (such as large facets) can return
        tighter ``(N, dim)`` centers and half-extents so spatial pair builders
        reject pairs whose skin-padded AABBs do not overlap. Negative
        half-extents mark inactive keys that cannot interact under this law.
        """
        return None

    def history_shape(self, dim: int) -> tuple[int, ...]:
        """Trailing shape of one pair's history; stateless laws use ``(0,)``.

        Composite laws flatten child histories internally and restore this
        shape before invoking the child law.
        """
        return (0,)

    def init_history(self, pair_shape: tuple[int, ...], dim: int) -> jax.Array:
        """Initialize the history variables for this force model.

        Parameters
        ----------
        pair_shape : tuple[int, ...]
            Collider-specific pair axes, such as a flat contact pool or
            a dense ``(N, N)`` pair array.
        dim : int
            Spatial dimension used by dimension-dependent history layouts.

        Returns
        -------
        jax.Array
            A zero-filled array with shape
            ``pair_shape + history_shape(dim)``.
        """
        return jnp.zeros(pair_shape + self.history_shape(dim))

    @property
    def required_material_properties(self) -> tuple[str, ...]:
        """Names of the material properties this force model needs.

        Each name (for example 'young_eff' or 'restitution') must be present
        in :attr:`System.mat_table <jaxdem.system.System.mat_table>`. Used for validation.
        """
        return ()


def _union_search_aabbs(
    state: State,
    system: System,
    entries: Sequence[tuple[ForceModel, jax.Array | None]],
) -> tuple[jax.Array, jax.Array] | None:
    """Union per-primitive search AABBs across ``(law, active_mask)`` entries."""
    if not entries:
        return None
    aabbs = [
        law.search_aabbs(state, replace(system, force_model=law)) for law, _ in entries
    ]
    if all(a is None for a in aabbs):
        return None
    pos = state.pos
    n, dim = pos.shape[0], pos.shape[-1]
    dtype = pos.dtype
    lo = jnp.full((n, dim), jnp.inf, dtype=dtype)
    hi = jnp.full((n, dim), -jnp.inf, dtype=dtype)
    any_active = jnp.zeros((n,), dtype=bool)
    for (law, mask), aabb in zip(entries, aabbs, strict=True):
        if aabb is not None:
            c_law, h_law = aabb
            law_act = jnp.all(h_law >= 0.0, axis=-1)
            if mask is not None:
                law_act = law_act & mask
            off_c = c_law - pos
            l_lo = off_c - h_law
            l_hi = off_c + h_law
        else:
            r_law = law.search_radii(state, replace(system, force_model=law))[:, None]
            law_act = jnp.ones((n,), dtype=bool) if mask is None else mask
            l_lo = -r_law
            l_hi = r_law
        lo = jnp.where(law_act[:, None], jnp.minimum(lo, l_lo), lo)
        hi = jnp.where(law_act[:, None], jnp.maximum(hi, l_hi), hi)
        any_active = any_active | law_act
    center = jnp.where(any_active[:, None], pos + 0.5 * (lo + hi), pos)
    half = jnp.where(
        any_active[:, None],
        0.5 * (hi - lo),
        jnp.full((n, dim), -jnp.inf, dtype=dtype),
    )
    return center, half


from .cundall_strack import (
    CundallStrackContactData,
    CundallStrackForce,
    arithmetic_mean_friction,
    geometric_mean_friction,
    get_cundall_strack_contacts,
    maximum_friction,
    minimum_friction,
)
from .force_manager import ForceManager
from .hertz import HertzianForce
from .law_combiner import LawCombiner
from .lennardjones import LennardJones
from .router import ForceRouter
from .spring import (
    DampedSpringForce,
    FacetFacetSpringForce,
    SphereFacetSpringForce,
    SpringForce,
)
from .wca import WCA
from .wca_shifted import WCAShifted

__all__ = [
    "WCA",
    "CundallStrackContactData",
    "CundallStrackForce",
    "DampedSpringForce",
    "ForceManager",
    "ForceModel",
    "ForceRouter",
    "HertzianForce",
    "LawCombiner",
    "LennardJones",
    "SpringForce",
    "WCAShifted",
    "SphereFacetSpringForce",
    "FacetFacetSpringForce",
    "arithmetic_mean_friction",
    "geometric_mean_friction",
    "get_cundall_strack_contacts",
    "maximum_friction",
    "minimum_friction",
]
