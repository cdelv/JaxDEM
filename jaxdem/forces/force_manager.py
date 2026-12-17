# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""External and custom force contributions that do not depend on the collider."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from ..utils.linalg import cross, dot

if TYPE_CHECKING:  # pragma: no cover
    from ..state import State
    from ..system import System


ForceFunction = Callable[[jax.Array, "State", "System"], tuple[jax.Array, jax.Array]]
EnergyFunction = Callable[[jax.Array, "State", "System"], jax.Array]


@jax.jit
def default_energy_func(pos: jax.Array, state: State, system: System) -> jax.Array:
    return jnp.array(0.0, dtype=float)


def _check_broadcast(name: str, value: jax.Array, target: tuple[int, ...]) -> None:
    """Raise unless ``value`` broadcasts to ``target``, the shape of the buffer.

    A value that broadcasts to a larger shape would change the shape of the
    buffer with no message. Shapes are static, so the check also runs under
    ``jax.jit`` and ``jax.vmap``.
    """
    try:
        fits = jnp.broadcast_shapes(value.shape, target) == target
    except ValueError:
        fits = False
    if fits:
        return
    hint = (
        " In 2D a torque has one component: pass shape (N, 1), "
        "for example torque[:, None]."
        if name == "torque" and target[-1] == 1 and value.ndim == 1
        else ""
    )
    raise ValueError(
        f"{name} has shape {value.shape}, which does not broadcast to the "
        f"shape {target} of the {name} buffer.{hint}"
    )


def _particle_index(idx: Any, buffer: jax.Array) -> jax.Array:
    """Return ``idx`` as an integer array, after a check of its range.

    ``.at[...].add`` drops an index outside the array with no message. A
    traced ``idx`` is not checked.
    """
    idx = jnp.asarray(idx, dtype=int)
    n = buffer.shape[-2]
    if not isinstance(idx, jax.core.Tracer):
        concrete = np.asarray(idx)
        if concrete.size and (concrete.min() < -n or concrete.max() >= n):
            raise ValueError(
                f"idx holds an index outside [-{n}, {n}) for a state of "
                f"{n} particles: min {concrete.min()}, max {concrete.max()}."
            )
    return idx


@jax.tree_util.register_dataclass
@dataclass(slots=True)
class ForceManager:
    """Manage custom force contributions outside the collider.

    After the collider runs, :meth:`apply` adds these contributions to the
    state forces and aggregates them over rigid bodies.
    """

    gravity: jax.Array
    """
    Constant acceleration applied to all particles. Shape ``(dim,)``.
    """

    external_force: jax.Array
    """
    Accumulated external force applied to all particles (at particle position).
    :meth:`apply` clears this buffer.
    """

    external_force_com: jax.Array
    """
    Accumulated external force applied to the center of mass (induces no torque).
    :meth:`apply` clears this buffer.
    """

    external_torque: jax.Array
    """
    Accumulated external torque applied to all particles.
    :meth:`apply` clears this buffer.
    """

    is_com_force: tuple[bool, ...] = jax.tree.static(default=())
    """
    Boolean array corresponding to ``force_functions`` with shape ``(n_forces,)``.
    If True, apply the force to the center of mass (no induced torque).
    If False, apply the force at the particle position (induces torque through the lever arm).
    """

    force_functions: tuple[ForceFunction, ...] = jax.tree.static(default=())
    """
    Tuple of callables with signature ``(pos, state, system)`` returning
    per-particle force and torque arrays.
    """

    energy_functions: tuple[EnergyFunction | None, ...] = jax.tree.static(default=())
    """
    Tuple of callables (or None) with signature ``(pos, state, system)`` returning
    per-particle potential energy arrays. Corresponds to ``force_functions``.
    """

    @staticmethod
    @partial(jax.named_call, name="ForceManager.create")
    def create(
        state_shape: tuple[int, ...],
        *,
        gravity: jax.Array | None = None,
        # Allow passing ForceFunc, (ForceFunc, bool), (ForceFunc, EnergyFunc), or (ForceFunc, EnergyFunc, bool)
        force_functions: Sequence[
            ForceFunction
            | tuple[ForceFunction, bool]
            | tuple[ForceFunction, EnergyFunction | None]
            | tuple[ForceFunction, EnergyFunction | None, bool]
        ] = (),
    ) -> ForceManager:
        """Create a :class:`ForceManager` for a state with the given shape.

        Parameters
        ----------
        state_shape:
            Shape of the state position array, typically ``(..., dim)``.
        gravity:
            Optional initial gravitational acceleration, one component for
            each axis: shape ``(dim,)``. Defaults to zeros. Leading axes are
            kept as they are and not checked: they are a batch for
            ``jax.vmap`` (a stacked system has ``(B, dim)``), or one value
            for each particle.
        force_functions:
            Sequence of callables or tuples. Signature of ForceFunc:
            ``(pos, state, system) -> (Force, Torque)``. Signature of
            EnergyFunc: ``(pos, state, system) -> Energy``. Supported formats:

            - ``func``                  -> ``(func, None, False)``
            - ``(func,)``               -> ``(func, None, False)``
            - ``(func, bool)``          -> ``(func, None, bool)``
            - ``(func, energy)``        -> ``(func, energy, False)``
            - ``(func, energy, bool)``  -> ``(func, energy, bool)``
            - ``(func, None, bool)``    -> ``(func, None, bool)``

        Raises
        ------
        ValueError
            If the last axis of ``gravity`` does not have length ``dim``. A
            scalar is refused too.

        """
        if len(state_shape) < 2:
            raise ValueError(
                "`state_shape` must be (..., N, dim), the shape of `state.pos`: "
                f"the number of particles, then the dimension. Got {state_shape!r}."
            )
        dim = state_shape[-1]
        gravity = (
            jnp.zeros(dim, dtype=float)
            if gravity is None
            else jnp.asarray(gravity, dtype=float)
        )
        if gravity.shape[-1:] != (dim,):
            raise ValueError(
                f"gravity must have shape ({dim},), got shape {gravity.shape}."
            )
        external_force = jnp.zeros(state_shape, dtype=float)
        external_force_com = jnp.zeros(state_shape, dtype=float)

        ang_dim = 1 if dim == 2 else 3
        external_torque = jnp.zeros((*state_shape[:-1], ang_dim), dtype=float)

        # Parse force functions
        funcs = []
        energies = []
        is_com = []

        for entry in force_functions:
            f_func: ForceFunction | None = None
            e_func: EnergyFunction | Any = default_energy_func
            com_flag: bool = False

            # Normalize to tuple if not already
            args: Sequence[Any] = (
                entry if isinstance(entry, (tuple, list)) else (entry,)
            )

            # Parse based on structure
            # Case 1: (func,) or func
            if len(args) == 1:
                f_func = args[0]

            # Case 2: (func, bool) or (func, energy)
            elif len(args) == 2:
                f_func = args[0]
                if isinstance(args[1], bool):
                    com_flag = args[1]
                else:
                    e_func = args[1] if args[1] is not None else default_energy_func

            # Case 3: (func, energy, bool)
            elif len(args) == 3:
                f_func, e_func_arg, com_flag = args
                e_func = e_func_arg if e_func_arg is not None else default_energy_func

            else:
                raise ValueError(
                    f"Force function entry has invalid length: {len(args)}. "
                    "Expected (Force,), (Force, Bool), (Force, Energy), or (Force, Energy, Bool)."
                )

            if not callable(f_func):
                raise TypeError(
                    f"First element must be a callable force function, got {type(f_func)}"
                )

            funcs.append(f_func)
            energies.append(e_func)
            is_com.append(com_flag)

        return ForceManager(
            gravity=gravity,
            external_force=external_force,
            external_force_com=external_force_com,
            external_torque=external_torque,
            force_functions=tuple(funcs),
            energy_functions=tuple(energies),
            is_com_force=tuple(is_com),
        )

    @staticmethod
    @partial(jax.named_call, name="ForceManager.add_force")
    def add_force(
        state: State,
        system: System,
        force: jax.Array,
        *,
        is_com: bool = False,
    ) -> System:
        """Buffer an external force on all particles for the next ``apply`` call.

        The method returns only ``system``. The state does not change because
        the force waits in the :class:`ForceManager` buffer until :meth:`apply`
        runs.

        Parameters
        ----------
        state : State
            Current state of the simulation. Used to normalize COM forces by
            the clump member count.
        system : System
            Simulation system configuration.
        force : jax.Array
            External force to add to every particle (in the state's
            current particle order).
        is_com : bool, optional
            If True, apply the force to the center of mass (no induced
            torque). The force goes to every clump member, so each clump
            receives ``force`` in total, not ``force`` per member.
            If False (default), apply the force at the particle position
            (induces torque).

        Raises
        ------
        ValueError
            If ``force`` does not broadcast to the shape of the force buffer,
            ``(..., N, dim)``. The sum would change the shape of the buffer.

        """
        force = jnp.asarray(force, dtype=float)
        buffer = (
            system.force_manager.external_force_com
            if is_com
            else system.force_manager.external_force
        )
        _check_broadcast("force", force, buffer.shape)
        # COM writes are replicated on every clump member: store the
        # per-member share so ``apply`` can segment-sum without dividing.
        if is_com:
            com_force = force
            if not state.only_spheres:
                count = jnp.bincount(state.clump_id, length=state.N)[state.clump_id]
                com_force = com_force / count[..., None]
            system.force_manager.external_force_com += com_force
        else:
            system.force_manager.external_force += force
        return system

    @staticmethod
    @partial(jax.named_call, name="ForceManager.add_force_at")
    def add_force_at(
        state: State,
        system: System,
        force: jax.Array,
        idx: jax.Array,
        *,
        is_com: bool = False,
    ) -> System:
        """Buffer an external force on the particles with array index ``idx``
        for the next ``apply`` call.

        The method returns only ``system``. The state does not change because
        the force waits in the :class:`ForceManager` buffer until :meth:`apply`
        runs.

        Parameters
        ----------
        state : State
            Current state of the simulation.
        system : System
            Simulation system configuration.
        force : jax.Array
            External force to add to the particles with array index ``idx``.
        idx : jax.Array
            Array indices of the particles the external force acts on.
        is_com : bool, optional
            If True, apply the force to the center of mass (no induced torque).
            If False (default), apply the force at the particle position
            (induces torque).

        Raises
        ------
        ValueError
            If ``idx`` holds an index outside ``[-N, N)``. A negative index
            counts from the end. A traced ``idx`` is not checked: an index
            outside the state is dropped.

        """
        buffer = system.force_manager.external_force
        idx = _particle_index(idx, buffer)
        force = jnp.asarray(force, dtype=float)
        force = (
            jnp.zeros_like(system.force_manager.external_force)
            .at[..., idx, :]
            .add(force)
        )
        system.force_manager.external_force_com += force * is_com
        system.force_manager.external_force += force * (1.0 - is_com)
        return system

    @staticmethod
    @partial(jax.named_call, name="ForceManager.add_torque")
    def add_torque(
        state: State,
        system: System,
        torque: jax.Array,
    ) -> System:
        """Buffer an external torque on all particles for the next ``apply`` call.

        The method returns only ``system``. The state does not change because
        the torque waits in the :class:`ForceManager` buffer until :meth:`apply`
        runs.

        Parameters
        ----------
        state : State
            Current state of the simulation. Used to normalize the torque by
            the clump member count.
        system : System
            Simulation system configuration.
        torque : jax.Array
            External torque to add to every particle (in the state's
            current particle order). The torque goes to every clump member,
            so each clump receives ``torque`` in total, not ``torque`` per
            member. Shape ``(N, 1)`` in 2D and ``(N, 3)`` in 3D, or a shape
            that broadcasts to it.

        Raises
        ------
        ValueError
            If ``torque`` does not broadcast to the shape of the torque
            buffer. The sum would change the shape of the buffer: in 2D a
            torque of shape ``(N,)`` would give ``(N, N)``.

        """
        torque = jnp.asarray(torque, dtype=float)
        _check_broadcast("torque", torque, system.force_manager.external_torque.shape)
        # Replicated on every clump member: store the per-member share so
        # ``apply`` can segment-sum without dividing.
        if not state.only_spheres:
            count = jnp.bincount(state.clump_id, length=state.N)[state.clump_id]
            torque = torque / count[..., None]
        system.force_manager.external_torque += torque
        return system

    @staticmethod
    @partial(jax.named_call, name="ForceManager.add_torque_at")
    def add_torque_at(
        state: State,
        system: System,
        torque: jax.Array,
        idx: jax.Array,
    ) -> System:
        """Buffer an external torque on the particles with array index ``idx``
        for the next ``apply`` call.

        The method returns only ``system``. The state does not change because
        the torque waits in the :class:`ForceManager` buffer until :meth:`apply`
        runs.

        Parameters
        ----------
        state : State
            Current state of the simulation.
        system : System
            Simulation system configuration.
        torque : jax.Array
            External torque to add to the particles with array index ``idx``.
        idx : jax.Array
            Array indices of the particles the external torque acts on.

        Raises
        ------
        ValueError
            If ``idx`` holds an index outside ``[-N, N)``. A negative index
            counts from the end. A traced ``idx`` is not checked: an index
            outside the state is dropped.

        """
        buffer = system.force_manager.external_torque
        idx = _particle_index(idx, buffer)
        torque = jnp.asarray(torque, dtype=float)
        torque = (
            jnp.zeros_like(system.force_manager.external_torque)
            .at[..., idx, :]
            .add(torque)
        )
        system.force_manager.external_torque += torque
        return system

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="ForceManager.apply")
    def apply(state: State, system: System) -> tuple[State, System]:
        """Add the managed per-particle contributions to the collider forces,
        then aggregate over clumps and broadcast back to the members.

        Parameters
        ----------
        state : State
            Current state of the simulation.
        system : System
            Simulation system configuration.

        Returns
        -------
        Tuple[State, System]
            The updated state and system.

        """
        # 0. Start from collider/contact contributions (computed earlier in the step)
        F_contact = state.force
        T_contact = state.torque
        r_i = state._pos_p_rot

        # 1. Initialize accumulators for managed contributions
        # Particle-frame forces (applied at particle location; induce torque via lever arm)
        F_part = system.force_manager.external_force
        T_part = system.force_manager.external_torque

        # COM-frame forces (applied at clump COM; should not induce torque via lever arm)
        F_com = system.force_manager.external_force_com
        # 2. Sum the managed contributions into the particle / COM accumulators.
        if system.force_manager.force_functions:
            pos = state.pos
            for force_fn, is_com in zip(
                system.force_manager.force_functions,
                system.force_manager.is_com_force,
            ):
                f, t = force_fn(pos, state, system)
                if is_com:
                    F_com = F_com + f
                else:
                    F_part = F_part + f
                T_part = T_part + t

        # 3. All accumulators now hold genuinely per-particle contributions
        # (clump-replicated writes from add_force(is_com=True) and add_torque
        # were already normalized by the clump member count), so the segment_sum
        # below needs no further division.
        # Particle forces induce torque via lever arm (but collider/contact torques already include their own lever arms)
        if not state.only_spheres:
            T_part += cross(r_i, F_part)
        F_total = F_contact + F_part + F_com
        T_total = T_contact + T_part

        # 4. Final rigid-body aggregation and broadcast
        if not state.only_spheres:
            wrench = jax.ops.segment_sum(
                jnp.concatenate((F_total, T_total), axis=-1),
                state.clump_id,
                num_segments=state.N,
            )[state.clump_id]
            state.force = wrench[..., : state.dim]
            state.torque = wrench[..., state.dim :]
        else:
            state.force = F_total
            state.torque = T_total
        # Gravity acts at the COM. Every member already stores the clump's total
        # mass, so add M*g after aggregation instead of counting members and
        # dividing before the segment_sum.
        state.force += system.force_manager.gravity * state.mass[..., None]

        # 5. Clear external buffers (zeros_like, not *= 0, so NaN/Inf do not persist)
        system.force_manager.external_force = jnp.zeros_like(
            system.force_manager.external_force
        )
        system.force_manager.external_force_com = jnp.zeros_like(
            system.force_manager.external_force_com
        )
        system.force_manager.external_torque = jnp.zeros_like(
            system.force_manager.external_torque
        )

        return state, system

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="ForceManager.compute_potential_energy")
    def compute_potential_energy(state: State, system: System) -> jax.Array:
        """Compute the total potential energy of the system.

        Notes
        -----
        - Gravity counts each clump's total mass once. Custom energy callbacks
          return per-member contributions or a total scalar and are summed
          as supplied, without clump normalization.

        Parameters
        ----------
        state : State
            Current state of the simulation.
        system : System
            Simulation system configuration.

        Returns
        -------
        jax.Array
            Scalar total potential energy.

        """
        # 1. Gravitational Potential Energy
        # U = -M (g . r_com) per clump. Gravity is applied as a pure COM
        # force, so use the clump COM ``pos_c`` (identical on all members).
        # Every clump member stores the *total* clump mass, so divide by the
        # member count to avoid overcounting clump contributions.
        gravity_energy = dot(system.force_manager.gravity, state.pos_c) * state.mass
        if not state.only_spheres:
            count = jnp.bincount(state.clump_id, length=state.N)[state.clump_id]
            gravity_energy = gravity_energy / count
        pe = -jnp.sum(gravity_energy)

        # 2. Custom Energy Functions
        if system.force_manager.energy_functions:
            pos = state.pos
            for energy_fn in system.force_manager.energy_functions:
                if energy_fn is not None:
                    pe = pe + jnp.sum(energy_fn(pos, state, system))

        return pe


__all__ = [
    "ForceManager",
]
