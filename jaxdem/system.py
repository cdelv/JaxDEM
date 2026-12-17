# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""The simulation configuration and the tools that drive the simulation."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

import dataclasses
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, cast, final

from .bonded_forces import BondedForceModel
from .colliders import Collider
from .domains import Domain
from .forces import ForceManager, ForceModel
from .integrators import LinearIntegrator, RotationIntegrator
from .materials import Material, MaterialTable

if TYPE_CHECKING:
    from .minimizers import MinimizationResult
    from .state import State


def _check_material_table(table: MaterialTable, required: Sequence[str]) -> None:
    """Check that a MaterialTable contains all properties that a force model requires.

    The :class:`ForceModel <jaxdem.forces.ForceModel>` lists the required properties in
    :attr:`ForceModel.required_material_properties <jaxdem.forces.ForceModel.required_material_properties>`. Each one must be an
    attribute of the given :class:`MaterialTable <jaxdem.materials.material_table.MaterialTable>`.

    Parameters
    ----------
    table : MaterialTable
        The material table instance to check.
    required : Sequence[str]
        A sequence of strings representing the names of material properties that
        are required by a specific force model.

    Raises
    ------
    KeyError
        If the `MaterialTable` instance is missing any of the `required` material properties.

    """
    missing = [k for k in required if not hasattr(table, k)]
    if missing:
        raise KeyError(
            f"MaterialTable lacks fields {missing}, required by the selected force model."
        )


@jax.jit(inline=True)
def _save_state_system(state: State, system: System) -> tuple[State, System]:
    return state, system


def _validate_layout(state: State, system: System, caller: str) -> int:
    """Validate matching unbatched (N, dim) or stacked (B, N, dim) layout."""
    rank = state.pos_c.ndim
    if rank not in (2, 3) or system.dt.ndim != rank - 2:
        raise ValueError(
            f"System.{caller}() requires matching state and system layouts: "
            "(N, dim) with a scalar system, or (B, N, dim) with a stacked system. "
            f"Got state.pos_c.shape={state.pos_c.shape} and "
            f"system.dt.shape={system.dt.shape}."
        )
    return rank


@jax.jit(inline=True)
def _step_once(state: State, system: System) -> tuple[State, System]:
    start_time, tentative_time = system.time, system.time + system.dt
    system = dataclasses.replace(
        system,
        time=tentative_time,
        step_count=system.step_count + 1,
    )
    state, system = system.user_pre_step_actions(state, system)
    system = dataclasses.replace(
        system, time=start_time + system.dt + (system.time - tentative_time)
    )
    state, system = system.domain.apply(state, system)
    system = dataclasses.replace(
        system,
        domain=dataclasses.replace(
            system.domain, inv_box_size=1.0 / system.domain.box_size
        ),
    )
    state, system = system.linear_integrator.step_before_force(state, system)
    state, system = system.rotation_integrator.step_before_force(state, system)
    if system.bonded_force_model is not None:
        bonded_force_model = system.bonded_force_model.update_reference_state(
            state.pos, state, system
        )
        system = dataclasses.replace(system, bonded_force_model=bonded_force_model)
    state, system = system.linear_integrator.compute_force(state, system)
    system = dataclasses.replace(
        system,
        search_overflow=system.search_overflow | system.collider.overflow,
    )
    state, system = system.force_manager.apply(state, system)
    state, system = system.rotation_integrator.step_after_force(state, system)
    state, system = system.linear_integrator.step_after_force(state, system)
    state, system = system.user_post_step_actions(state, system)
    return state, system


@jax.jit(inline=True)
def _steps_fori_loop(
    state: State, system: System, n: int | jax.Array
) -> tuple[State, System]:
    return jax.lax.fori_loop(0, n, lambda i, carry: _step_once(*carry), (state, system))


@jax.jit(inline=True, static_argnames=("n",))
def _steps_fori_loop_unrolled(
    state: State, system: System, n: int
) -> tuple[State, System]:
    if n == 0:
        return state, system
    k = system.collider._step_check_interval
    if k <= 1:
        return jax.lax.fori_loop(
            0, n, lambda i, carry: _step_once(*carry), (state, system), unroll=2
        )

    def with_horizon(sys: System, horizon: int) -> System:
        return dataclasses.replace(
            sys, collider=sys.collider._with_check_horizon(horizon)
        )

    def block(carry: tuple[State, System], m: int) -> tuple[State, System]:
        if m == 1:
            return _step_once(*carry)
        # One checked step (charging m steps of predicted motion), then m - 1
        # deferred steps with a static trip count and no host sync.
        st, sy = carry
        st, sy = _step_once(st, with_horizon(sy, m))
        st, sy = jax.lax.fori_loop(
            0,
            m - 1,
            lambda i, c: _step_once(*c),
            (st, with_horizon(sy, -1)),
            unroll=2,
        )
        return st, with_horizon(sy, 0)

    carry = (state, system)
    n_blocks = n // k
    if n_blocks > 0:
        carry = jax.lax.fori_loop(0, n_blocks, lambda i, c: block(c, k), carry)
    rem = n % k
    if rem > 0:
        carry = block(carry, rem)
    return carry


@jax.jit(static_argnames=("n", "stride", "save_fn", "unroll"))
def _trajectory_rollout(
    state: State,
    system: System,
    strides: jax.Array | None,
    *,
    n: int | None,
    stride: int,
    save_fn: Callable[[State, System], Any],
    unroll: int,
) -> tuple[tuple[State, System], Any]:
    def scan_fn(
        carry: tuple[State, System], xs: jax.Array | None
    ) -> tuple[tuple[State, System], Any]:
        state, system = carry
        if xs is None:
            state, system = System.step(state, system, n=stride)
        else:
            state, system = System.step_dynamic(state, system, n=xs)
        return (state, system), save_fn(state, system)

    return jax.lax.scan(scan_fn, (state, system), length=n, xs=strides, unroll=unroll)


@final
@jax.tree_util.register_dataclass
@dataclass(slots=True, weakref_slot=True)
class System:
    """The full simulation configuration.

    Notes
    ------
    - The `System` object supports JIT compilation for efficient execution.
    - Dynamic numeric leaves are JAX arrays. Callbacks, optimizers, targets,
      and component configuration can carry explicit static metadata.

    Example
    --------
    Creating a basic 2D simulation system:

    >>> import jaxdem as jdem
    >>> import jax.numpy as jnp
    >>>
    >>> # Create a System instance
    >>> sim_system = jdem.System.create(
    ...     state_shape=state.shape,
    ...     dt=0.001,
    ...     linear_integrator_type="euler",
    ...     rotation_integrator_type="spiral",
    ...     collider_type="naive",
    ...     domain_type="free",
    ...     force_model_type="spring",
    ...     # You can pass keyword arguments to component constructors via '_kw' dicts
    ...     domain_kw=dict(box_size=jnp.array([5.0, 5.0]), anchor=jnp.array([0.0, 0.0]))
    ... )
    >>>
    >>> print(f"System integrator: {sim_system.linear_integrator.__class__.__name__}")
    >>> print(f"System force model: {sim_system.force_model.__class__.__name__}")
    >>> print(f"Domain box size: {sim_system.domain.box_size}")

    """

    linear_integrator: LinearIntegrator
    """Instance of :class:`jaxdem.LinearIntegrator <jaxdem.integrators.LinearIntegrator>` that advances the simulation linear state in time."""

    rotation_integrator: RotationIntegrator
    """Instance of :class:`jaxdem.RotationIntegrator <jaxdem.integrators.RotationIntegrator>` that advances the simulation angular state in time."""

    collider: Collider
    """Instance of :class:`jaxdem.Collider <jaxdem.colliders.Collider>` that performs contact detection and computes inter-particle forces and potential energies."""

    domain: Domain
    """Instance of :class:`jaxdem.Domain <jaxdem.domains.Domain>` that defines the simulation boundaries, displacement rules, and boundary conditions."""

    force_manager: ForceManager
    """Instance of :class:`jaxdem.ForceManager <jaxdem.forces.force_manager.ForceManager>` that handles per particle forces like external forces and resets forces."""

    bonded_force_model: BondedForceModel | None
    """
    Optional instance of :class:`jaxdem.BondedForceModel <jaxdem.bonded_forces.BondedForceModel>` that defines bonded interactions
    by passing a force and energy function to the `ForceManager`.
    """

    force_model: ForceModel
    """Instance of :class:`jaxdem.ForceModel <jaxdem.forces.ForceModel>` that defines the physical laws for inter-particle interactions."""

    mat_table: MaterialTable
    """Instance of :class:`jaxdem.MaterialTable <jaxdem.materials.material_table.MaterialTable>` holding material properties and pairwise interaction parameters."""

    dt: jax.Array
    r"""The global simulation time step :math:`\Delta t`."""

    time: jax.Array
    """Elapsed simulation time.

    Each step adds ``dt`` to this value in the float type of the run. In single
    precision (the default of JAX) the sum rounds a part of ``dt`` away: the
    rate of the clock is wrong by about 1% in the first 1e6 steps and by up
    to 30% near 1e7 steps, and the clock stops between 1.7e7 and 3.4e7 steps,
    while ``step_count`` stays exact. For a long run use double precision, or
    ``step_count * dt``.
    """

    dim: jax.Array
    """Spatial dimension of the system."""

    step_count: jax.Array
    """Number of integration steps that have been performed."""

    key: jax.Array
    """PRNG key for stochastic operations. Always update it with split so each use gets new random numbers."""

    interact_same_bond_id: jax.Array
    """
    Boolean scalar controlling interactions between particles connected by ``bond_id`` adjacency.

    If ``False`` (default), colliders mask out directly bonded pairs.
    If ``True``, these pairs interact.
    """

    search_overflow: jax.Array = dataclasses.field(
        default_factory=lambda: jnp.asarray(False)
    )
    """Sticky flag: a force evaluation used an incomplete spatial search.

    Check with :meth:`check_overflow <jaxdem.system.System.check_overflow>` at host chunk boundaries. Retry from the
    last valid state after resizing; clearing this flag cannot repair a trajectory.
    """

    user_pre_step_actions: Callable[[State, System], tuple[State, System]] = (
        jax.tree.static(default=_save_state_system)
    )
    """Function called before every step to perform user-defined actions.

    The callback sees the tentative end time using the entering dt. The
    recorded end time uses the callback's dt; any callback change to time is
    retained as an offset from the tentative end time.
    """

    user_post_step_actions: Callable[[State, System], tuple[State, System]] = (
        jax.tree.static(default=_save_state_system)
    )
    """Function called after every step to perform user-defined actions."""

    minimizer: Any = jax.tree.static(default=None)
    """An optax GradientTransformation wrapped in CustomGradientTransformation, used for target_fn minimization."""

    target_fn: Callable[[State, System], jax.Array] | None = jax.tree.static(
        default=None
    )
    """Optional custom target evaluation function for minimization."""

    @staticmethod
    @partial(jax.named_call, name="System.create")
    def create(
        state_shape: tuple[int, ...] | None = None,
        *,
        state: State | None = None,
        dt: ArrayLike = 0.005,
        time: float = 0.0,
        linear_integrator_type: str | None = "verlet",
        rotation_integrator_type: str | None = "verletspiral",
        collider_type: str | None = "naive",
        domain_type: str = "free",
        bonded_force_model_type: str | None = None,
        bonded_force_model_kw: dict[str, Any] | None = None,
        bonded_force_manager_kw: dict[str, Any] | None = None,
        bonded_force_model: BondedForceModel | None = None,
        force_model_type: str = "spring",
        force_manager_kw: dict[str, Any] | None = None,
        mat_table: MaterialTable | None = None,
        linear_integrator: LinearIntegrator | None = None,
        rotation_integrator: RotationIntegrator | None = None,
        collider: Collider | None = None,
        domain: Domain | None = None,
        force_model: ForceModel | None = None,
        force_manager: ForceManager | None = None,
        linear_integrator_kw: dict[str, Any] | None = None,
        rotation_integrator_kw: dict[str, Any] | None = None,
        collider_kw: dict[str, Any] | None = None,
        domain_kw: dict[str, Any] | None = None,
        force_model_kw: dict[str, Any] | None = None,
        seed: int = 0,
        key: jax.Array | None = None,
        interact_same_bond_id: bool = False,
        user_pre_step_actions: (
            Callable[[State, System], tuple[State, System]] | None
        ) = None,
        user_post_step_actions: (
            Callable[[State, System], tuple[State, System]] | None
        ) = None,
        minimizer: Any = None,
        minimizer_kw: dict[str, Any] | None = None,
        target_fn: Callable[[State, System], jax.Array] | None = None,
    ) -> System:
        """Factory method to create a :class:`System <jaxdem.system.System>` instance with specified components.

        Every component slot accepts either a pre-built instance
        (``linear_integrator``, ``rotation_integrator``, ``collider``,
        ``domain``, ``force_model``, ``force_manager``, ``bonded_force_model``,
        ``mat_table``) or a registered type string plus keyword dict
        (``<component>_type`` / ``<component>_kw``). When you provide an
        instance, the method uses it as-is and ignores the corresponding
        ``*_type``. Do not pass a ``*_kw`` dict with options together with the
        instance: the options would have no effect, so the method raises
        ``ValueError``.

        Parameters
        ----------
        state_shape : Tuple, optional
            Shape of the state tensors handled by the simulation. The penultimate
            dimension corresponds to the number of particles ``N`` and the last
            dimension corresponds to the spatial dimension ``dim``. You can omit
            it when you provide ``state``.
        state : State, optional
            The initial simulation state. When provided, the method infers
            ``state_shape`` from it and forwards the state to colliders whose
            ``Create`` method requires one (e.g. ``"CellList"``,
            ``"NeighborList"``), so ``collider_kw={"state": state}`` is not
            needed. With such a collider and ``state_shape`` alone, the method
            raises ``TypeError``.
        dt : ArrayLike, optional
            The scalar global simulation time step, including a traced JAX scalar.
            The default minimizer takes a copy of ``dt`` as static configuration:
            see ``minimizer_kw`` for a traced ``dt`` and for systems that differ
            in ``dt``.
        time : float, optional
            The simulation time at the start. Default 0.
        linear_integrator_type : str or None, optional
            The registered type string for the :class:`jaxdem.integrators.LinearIntegrator`
            used to evolve translational degrees of freedom. ``None`` (or the
            empty string) disables linear integration (no-op integrator).
        rotation_integrator_type : str or None, optional
            The registered type string for the :class:`jaxdem.integrators.RotationIntegrator`
            used to evolve angular degrees of freedom. ``None`` (or the empty
            string) disables rotational integration (no-op integrator).
        collider_type : str or None, optional
            The registered type string for the :class:`jaxdem.Collider <jaxdem.colliders.Collider>` to use.
            ``None`` (or the empty string) disables non-bonded particle
            interactions by selecting the no-op collider. Bonded forces,
            external forces, and domain boundaries remain active.
        domain_type : str, optional
            The registered type string for the :class:`jaxdem.Domain <jaxdem.domains.Domain>` to use.
        bonded_force_model_type : str or None, optional
            The registered type string for the :class:`jaxdem.BondedForceModel <jaxdem.bonded_forces.BondedForceModel>` to use.
        bonded_force_model_kw : Dict[str, Any] or None, optional
            Keyword arguments forwarded to ``BondedForceModel.create``.
        bonded_force_manager_kw : Dict[str, Any] or None, optional
            Deprecated alias of ``bonded_force_model_kw`` (the dict has always
            been forwarded to the bonded force *model*, not the manager).
        force_model_type : str, optional
            The registered type string for the :class:`jaxdem.ForceModel <jaxdem.forces.ForceModel>` to use.
        force_manager_kw : Dict[str, Any] or None, optional
            Keyword arguments to pass to the constructor of `ForceManager`.
        mat_table : MaterialTable or None, optional
            An optional pre-configured :class:`jaxdem.MaterialTable <jaxdem.materials.material_table.MaterialTable>`. If `None`, the
            method creates a default `jaxdem.MaterialTable` with one generic elastic material and the "harmonic" `jaxdem.MaterialMatchmaker`.
        linear_integrator : LinearIntegrator, optional
            Pre-built linear integrator instance. Overrides
            ``linear_integrator_type``. Cannot be combined with options in
            ``linear_integrator_kw``.
        rotation_integrator : RotationIntegrator, optional
            Pre-built rotation integrator instance. Overrides
            ``rotation_integrator_type``. Cannot be combined with options in
            ``rotation_integrator_kw``.
        collider : Collider, optional
            Pre-built collider instance. Overrides ``collider_type``. Cannot
            be combined with options in ``collider_kw``.
        domain : Domain, optional
            Pre-built domain instance. Overrides ``domain_type``. Cannot be
            combined with options in ``domain_kw``.
        force_model : ForceModel, optional
            Pre-built force model instance. Overrides ``force_model_type``.
            Cannot be combined with options in ``force_model_kw``.
        force_manager : ForceManager, optional
            Pre-built force manager instance. Cannot be combined with options
            in ``force_manager_kw``, nor with a bonded force model (the bonded
            force functions must already be part of the provided manager).
        bonded_force_model : BondedForceModel, optional
            Pre-built bonded force model instance. The method adds its force
            functions to the force manager that it builds. Cannot be combined
            with ``bonded_force_model_type``, with options in
            ``bonded_force_model_kw``, nor with a pre-built ``force_manager``.
        linear_integrator_kw : Dict[str, Any] or None, optional
            Keyword arguments forwarded to the constructor of the selected
            `LinearIntegrator` type.
        rotation_integrator_kw : Dict[str, Any] or None, optional
            Keyword arguments forwarded to the constructor of the selected
            `RotationIntegrator` type.
        collider_kw : Dict[str, Any] or None, optional
            Keyword arguments to pass to the constructor of the selected `Collider` type.
        domain_kw : Dict[str, Any] or None, optional
            Keyword arguments to pass to the constructor of the selected `Domain` type.
        force_model_kw : Dict[str, Any] or None, optional
            Keyword arguments to pass to the constructor of the selected `ForceModel` type.
        seed : int, optional
            Integer seed used for random number generation.  Defaults to 0.
            Used only when ``key`` is not provided.
        key : jax.Array, optional
            Key for JAX random number generation. When you provide ``key``,
            the method ignores ``seed``.
        interact_same_bond_id : bool, optional
            Whether particles with the same bond_id interact. Defaults to False.
        user_pre_step_actions : Callable, optional
            A function called before every time step to perform user-defined actions.
        user_post_step_actions : Callable, optional
            A function called after every time step to perform user-defined actions.
        minimizer : Callable, optional
            Optimizer factory used by :meth:`System.minimize <jaxdem.system.System.minimize>`. Called as
            ``minimizer(**minimizer_kw)`` and must return an optax-style
            ``GradientTransformation``. Defaults to FIRE
            (:func:`jaxdem.minimizers.fire <jaxdem.minimizers.optimizers.fire>`).
        minimizer_kw : Dict[str, Any] or None, optional
            Keyword arguments passed to ``minimizer``. If the minimizer's
            signature accepts a ``dt`` parameter and none is given here, the
            method passes the system ``dt`` automatically. These arguments are
            static configuration of the system and not numeric leaves. So
            :meth:`System.stack <jaxdem.system.System.stack>` refuses two
            systems whose ``dt`` differ, and a system created with a traced
            ``dt`` inside ``jax.jit`` or ``jax.vmap`` cannot run
            :meth:`System.minimize <jaxdem.system.System.minimize>` after it
            leaves that function, unless you pass the same Python number in
            each case, for example ``minimizer_kw={"dt": 1e-3}``. A later change of ``system.dt`` does
            not change the ``dt`` of the minimizer.
        target_fn : Callable, optional
            Custom objective ``(state, system) -> scalar`` minimized by
            :meth:`System.minimize <jaxdem.system.System.minimize>`. When ``None``, :meth:`System.minimize <jaxdem.system.System.minimize>`
            uses the total potential energy.

        Returns
        -------
        System
            A fully configured `System` instance ready for simulation.

        Raises
        ------
        KeyError
            If a specified `*_type` is not registered in its respective factory,
            or if the `mat_table` is missing properties required by the `force_model`.
        TypeError
            If a required constructor argument of a component is missing, or if
            `domain_kw`, `force_manager_kw` or `minimizer_kw` holds a keyword
            that the component does not accept.
        ValueError
            If `state_shape` has fewer than two axes.
            If the `domain_kw` 'box_size' or 'anchor' shapes do not match the `dim`.
            If a pre-built component comes with a `*_kw` dict that is not empty
            (for example `domain` with `domain_kw`), or `bonded_force_model`
            comes with `bonded_force_model_type`.

        Warns
        -----
        UserWarning
            If `collider_kw`, `force_model_kw`, `bonded_force_model_kw`,
            `linear_integrator_kw` or `rotation_integrator_kw` holds a keyword
            that the constructor of the component does not name. The method
            drops that keyword and goes on (see
            :meth:`Factory.create <jaxdem.factory.Factory.create>`), so a
            misspelled option leaves its default in place.

        Example
        -------
        Creating a 3D system with reflective boundaries and a custom `dt`:

        >>> import jaxdem as jdem
        >>> import jax.numpy as jnp
        >>>
        >>> N = 100
        >>> system_reflect = jdem.System.create(
        ...     state_shape=(N, 3),
        ...     dt=0.0005,
        ...     domain_type="reflect",
        ...     domain_kw=dict(box_size=jnp.array([20.0, 20.0, 20.0]), anchor=jnp.array([-10.0, -10.0, -10.0])),
        ...     force_model_type="spring",
        ... )
        >>> print(f"System dt: {system_reflect.dt}")
        >>> print(f"Domain type: {system_reflect.domain.__class__.__name__}")

        Creating a system with a pre-defined MaterialTable:

        >>> custom_mat_kw = dict(density=2.7, young=2.0e5, poisson=0.25)
        >>> custom_material = jdem.Material.create("elastic", **custom_mat_kw)
        >>> custom_mat_table = jdem.MaterialTable.from_materials(
        ...     [custom_material], matcher=jdem.MaterialMatchmaker.create("linear")
        ... )
        >>>
        >>> system_custom_mat = jdem.System.create(
        ...     state_shape=(N, 2),
        ...     mat_table=custom_mat_table,
        ...     force_model_type="spring"
        ... )

        """
        if state is not None:
            if state_shape is not None and tuple(state_shape) != tuple(state.shape):
                raise ValueError(
                    f"state_shape {tuple(state_shape)} does not match the shape "
                    f"of the provided state {tuple(state.shape)}."
                )
            state_shape = tuple(state.shape)
        if state_shape is None:
            raise TypeError("System.create requires either `state_shape` or `state`.")
        if not hasattr(state_shape, "__len__") or len(state_shape) < 2:
            raise ValueError(
                "`state_shape` must be (..., N, dim), the shape of `state.pos`: "
                f"the number of particles, then the dimension. Got {state_shape!r}."
            )

        dim = state_shape[-1]
        # Disabled components use their registered empty-string no-op types.
        if linear_integrator_type is None:
            linear_integrator_type = ""
        if rotation_integrator_type is None:
            rotation_integrator_type = ""
        if collider_type is None:
            collider_type = ""

        if bonded_force_manager_kw is not None:
            import warnings

            from .factory import _LIBRARY_FRAMES

            warnings.warn(
                "`bonded_force_manager_kw` is deprecated (the dict is forwarded "
                "to BondedForceModel.create, not to the manager); use "
                "`bonded_force_model_kw` instead.",
                DeprecationWarning,
                stacklevel=2,
                skip_file_prefixes=_LIBRARY_FRAMES,
            )
            if bonded_force_model_kw is None:
                bonded_force_model_kw = bonded_force_manager_kw

        # A pre-built component is used as it is. Options for it would be lost.
        for name, built, options in (
            ("linear_integrator", linear_integrator, linear_integrator_kw),
            ("rotation_integrator", rotation_integrator, rotation_integrator_kw),
            ("collider", collider, collider_kw),
            ("domain", domain, domain_kw),
            ("force_model", force_model, force_model_kw),
            ("force_manager", force_manager, force_manager_kw),
            ("bonded_force_model", bonded_force_model, bonded_force_model_kw),
        ):
            if built is not None and options:
                raise ValueError(
                    f"Cannot combine a pre-built `{name}` with `{name}_kw`: the "
                    f"method uses the instance as it is, so the options "
                    f"{list(options)} would have no effect. Set them on the "
                    f"instance, or pass `{name}_kw` without `{name}`."
                )
        if bonded_force_model is not None and bonded_force_model_type is not None:
            raise ValueError(
                "Cannot combine a pre-built `bonded_force_model` with "
                f"`bonded_force_model_type` ({bonded_force_model_type!r}): the "
                "method uses the instance as it is. Pass one of the two."
            )

        linear_integrator_kw = (
            {} if linear_integrator_kw is None else dict(linear_integrator_kw)
        )
        rotation_integrator_kw = (
            {} if rotation_integrator_kw is None else dict(rotation_integrator_kw)
        )
        collider_kw = {} if collider_kw is None else dict(collider_kw)
        force_model_kw = {} if force_model_kw is None else dict(force_model_kw)
        domain_kw = {} if domain_kw is None else dict(domain_kw)

        force_manager_kw = (
            {
                "gravity": None,
                "force_functions": (),
            }
            if force_manager_kw is None
            else dict(force_manager_kw)
        )

        if mat_table is None:
            mat_table = MaterialTable.from_materials(
                [Material.create("elastic", density=0.27, young=1.0e4, poisson=0.3)],
            )

        if force_model is None:
            force_model = ForceModel.create(force_model_type, **force_model_kw)
        _check_material_table(mat_table, force_model.required_material_properties)

        if bonded_force_model is None and bonded_force_model_type is not None:
            bonded_force_model_kw = (
                {} if bonded_force_model_kw is None else dict(bonded_force_model_kw)
            )
            bonded_force_model = BondedForceModel.create(
                bonded_force_model_type, **bonded_force_model_kw
            )

        if force_manager is None:
            if bonded_force_model is not None:
                force_manager_kw.setdefault("force_functions", ())
                force_manager_kw["force_functions"] = (
                    *tuple(force_manager_kw["force_functions"]),
                    bonded_force_model.force_and_energy_fns,
                )
            force_manager = ForceManager.create(state_shape, **force_manager_kw)
        elif bonded_force_model is not None:
            raise ValueError(
                "Cannot combine a pre-built `force_manager` with a "
                "`bonded_force_model`: the bonded force functions must already "
                "be registered on the provided manager. Pass `force_manager_kw` "
                "instead, or build the manager with the bonded force functions "
                "included."
            )

        if key is None:
            key = jax.random.PRNGKey(seed)

        if user_pre_step_actions is None:
            user_pre_step_actions = _save_state_system

        if user_post_step_actions is None:
            user_post_step_actions = _save_state_system

        if minimizer is None:
            from .minimizers import fire

            minimizer = fire

        minimizer_kw = {} if minimizer_kw is None else dict(minimizer_kw)
        import inspect

        try:
            sig = inspect.signature(minimizer)
            if "dt" in sig.parameters:
                minimizer_kw.setdefault("dt", dt)
        except (ValueError, TypeError):
            pass
        opt_obj = minimizer(**minimizer_kw)

        from .minimizers.optimizers import CustomGradientTransformation

        if (
            isinstance(opt_obj, CustomGradientTransformation)
            and opt_obj._constructor is minimizer
        ):
            minimizer_wrapped = opt_obj
        else:
            minimizer_wrapped = CustomGradientTransformation(
                opt_obj.init,
                opt_obj.update,
                minimizer,
                minimizer_kw,
                type_name=getattr(minimizer, "__name__", ""),
                requires_value=getattr(opt_obj, "requires_value", None),
            )

        if collider is None:
            if "state" not in collider_kw and Collider.accepts_kwarg(
                collider_type, "state"
            ):
                if state is not None:
                    collider_kw["state"] = state
                elif (
                    inspect.signature(
                        cast(Any, Collider.registered_class(collider_type)).Create
                    )
                    .parameters["state"]
                    .default
                    is inspect.Parameter.empty
                ):
                    raise TypeError(
                        f"collider_type={collider_type!r} sizes its search from "
                        "the particles, so it needs the state and not only its "
                        "shape. Pass `state=state` to System.create (with or in "
                        "place of `state_shape`)."
                    )
            collider = Collider.create(collider_type, **collider_kw)

        history_shape = force_model.history_shape(state_shape[-1])
        pair_shape = collider.history_pair_shape(tuple(state_shape))
        if pair_shape is None:
            if history_shape != (0,):
                force_name = type(force_model).__name__
                collider_name = type(collider).__name__
                raise ValueError(
                    f"Force model '{force_name}' has nonempty pair history "
                    f"{history_shape}, but collider '{collider_name}' cannot persist it."
                )
        else:
            expected_shape = pair_shape + history_shape
            history = cast(Any, collider).history
            if history.shape != expected_shape:
                # A zero-width buffer for this pair shape, or an all-zero
                # placeholder, is unallocated; anything else is a mismatch.
                placeholder = history.size == 0 and (
                    history.shape[: len(pair_shape)] == pair_shape
                    or all(d == 0 for d in history.shape)
                )
                if not placeholder:
                    raise ValueError(
                        f"{type(collider).__name__} history has shape {history.shape}, "
                        f"expected {expected_shape} for force model "
                        f"'{type(force_model).__name__}'."
                    )
                history = force_model.init_history(pair_shape, state_shape[-1])
                collider = dataclasses.replace(cast(Any, collider), history=history)

        if domain is None:
            domain = Domain.create(domain_type, dim=dim, **domain_kw)
        collider.validate_domain(domain)

        system = System(
            linear_integrator=(
                LinearIntegrator.create(linear_integrator_type, **linear_integrator_kw)
                if linear_integrator is None
                else linear_integrator
            ),
            rotation_integrator=(
                RotationIntegrator.create(
                    rotation_integrator_type, **rotation_integrator_kw
                )
                if rotation_integrator is None
                else rotation_integrator
            ),
            collider=collider,
            domain=domain,
            force_manager=force_manager,
            bonded_force_model=bonded_force_model,
            force_model=force_model,
            mat_table=mat_table,
            dim=jnp.asarray(dim, dtype=int),
            dt=jnp.asarray(dt, dtype=float),
            time=jnp.asarray(time, dtype=float),
            step_count=jnp.asarray(0, dtype=int),
            key=key,
            interact_same_bond_id=jnp.asarray(interact_same_bond_id, dtype=bool),
            user_pre_step_actions=user_pre_step_actions,
            user_post_step_actions=user_post_step_actions,
            minimizer=minimizer_wrapped,
            target_fn=target_fn,
        )
        if state is not None:
            from .colliders._cell_options import configure_cell_capacity

            system = configure_cell_capacity(state, system)
        return system

    @staticmethod
    @jax.jit
    @partial(jax.named_call, name="System.initialize")
    def initialize(state: State, system: System) -> tuple[State, System]:
        """Compute initial forces and initialize both configured integrators.

        Call explicitly after constructing the state and system, before the
        first integration step. This method supports one snapshot or matching
        stacked states and systems, like :meth:`step <jaxdem.system.System.step>`.

        Bounds and collider caches are updated, pair and managed forces are
        evaluated, then the linear and rotational ``initialize`` hooks run.
        An integrator can use its hook to stagger velocities, for example by
        a backward half-kick. The default integrator hook leaves state unchanged.

        Initialization does not advance time, step count, contact/plastic
        history, or timestep callbacks. Managed force buffers follow their
        ordinary apply-and-clear semantics. No initialized flag is stored:
        callers must initialize new trajectories themselves and must not repeat
        integrator setup when continuing an initialized checkpoint.

        Example
        -------
        >>> state, system = System.initialize(state, system)
        >>> state, system = System.step(state, system, n=100)
        """
        state_rank = _validate_layout(state, system, "initialize")

        def initialize_snapshot(st: State, sys: System) -> tuple[State, System]:
            sys = sys.domain.update_bounds(st.pos, sys, padding=st.rad)
            st, sys = sys.collider.evaluate_force(st, sys)
            st, sys = sys.force_manager.apply(st, sys)
            sys = dataclasses.replace(
                sys, search_overflow=sys.search_overflow | sys.collider.overflow
            )
            st, sys = sys.linear_integrator.initialize(st, sys)
            return sys.rotation_integrator.initialize(st, sys)

        if state_rank == 3:
            return jax.vmap(initialize_snapshot)(state, system)
        return initialize_snapshot(state, system)

    @staticmethod
    @jax.jit
    def evaluate_forces(state: State, system: System) -> tuple[State, System]:
        """Inspect instantaneous forces without advancing physical state.

        Return updated forces and search caches while preserving contact and
        plastic history, queued loads, time, and integrator state. Queued loads
        contribute to the returned forces but remain available for the next
        physical step. This is an observation, not integrator initialization.
        Custom force callbacks must themselves be pure evaluations.
        """
        rank = _validate_layout(state, system, "evaluate_forces")

        def evaluate_snapshot(st: State, sys: System) -> tuple[State, System]:
            sys = sys.domain.update_bounds(st.pos, sys, padding=st.rad)
            manager = sys.force_manager
            sys = dataclasses.replace(sys, force_manager=dataclasses.replace(manager))
            st, sys = sys.collider.evaluate_force(st, sys)
            st, sys = sys.force_manager.apply(st, sys)
            return st, dataclasses.replace(
                sys,
                force_manager=manager,
                search_overflow=sys.search_overflow | sys.collider.overflow,
            )

        if rank == 3:
            return jax.vmap(evaluate_snapshot)(state, system)
        return evaluate_snapshot(state, system)

    def check_overflow(self) -> None:
        """Raise at a host boundary if this trajectory used truncated searches.

        This synchronizes the status flag, so call once per completed chunk,
        outside compiled loops. A successful later query does not clear it.
        """
        if bool(jnp.any(self.search_overflow | self.collider.overflow)):
            raise RuntimeError(
                "Spatial search overflow: resize the collider and retry from "
                "a valid pre-overflow state."
            )

    def validate(self, state: State, *, strict_clumps: bool = True) -> None:
        """Run opt-in host validation for a state against this system.

        Raises ``ValueError`` if the system was made for another number of
        particles or another dimension than ``state``, if a system value is
        not finite (``dt``, ``time``, the domain box, the gravity, the queued
        loads), or if :meth:`State.validate <jaxdem.state.State.validate>`
        refuses the state. Leading batch axes are not compared. A traced
        gravity or load has no value check.
        """
        self.collider.validate_domain(self.domain)
        # The load buffers have the shape of the state that the system was
        # made for. With another state, the first step stops in a broadcast.
        manager = self.force_manager
        for name, width in (
            ("external_force", state.dim),
            ("external_force_com", state.dim),
            ("external_torque", 1 if state.dim == 2 else 3),
            ("gravity", None),
        ):
            value = getattr(manager, name)
            if width is not None:
                same_dim = value.shape[-1:] == (width,)
                # A buffer for one particle broadcasts in the force pass.
                if not same_dim or value.shape[-2:-1] not in ((state.N,), (1,)):
                    what = "number of particles" if same_dim else "dimension"
                    raise ValueError(
                        f"System and state do not match in the {what}: "
                        f"`force_manager.{name}` has shape {value.shape}, and "
                        f"the state has shape {state.pos_c.shape} "
                        f"(N = {state.N}, dim = {state.dim}). Make the system "
                        "for this state: System.create(state=state)."
                    )
            if not isinstance(value, jax.core.Tracer) and not bool(
                jnp.all(jnp.isfinite(value))
            ):
                raise ValueError(f"System.force_manager.{name} must be finite.")
        if not bool(jnp.all(jnp.isfinite(self.dt))) or bool(jnp.any(self.dt <= 0)):
            raise ValueError("System.dt must be finite and positive.")
        if not bool(jnp.all(jnp.isfinite(self.time))):
            raise ValueError("System.time must be finite.")
        if not bool(jnp.all(jnp.isfinite(self.domain.box_size))) or bool(
            jnp.any(self.domain.box_size <= 0)
        ):
            raise ValueError("Domain box_size must be finite and positive.")
        if not bool(jnp.all(jnp.isfinite(self.domain.anchor))):
            raise ValueError("Domain anchor must be finite.")
        if not bool(jnp.allclose(self.domain.inv_box_size, 1.0 / self.domain.box_size)):
            raise ValueError("Domain inv_box_size is inconsistent with box_size.")
        state.validate(
            num_materials=len(self.mat_table),
            num_species=self.force_model.species_capacity,
            strict_clumps=strict_clumps,
        )

    @staticmethod
    def trajectory_rollout(
        state: State,
        system: System,
        *,
        n: int | None = None,
        stride: int = 1,
        strides: jax.Array | None = None,
        save_fn: Callable[[State, System], Any] = _save_state_system,
        unroll: int = 2,
    ) -> tuple[State, System, Any]:
        """Roll the system forward while collecting saved outputs at each frame.

        The rollout always stores one output per frame via `save_fn(state, system)`.
        The output of save_fn must be a pytree. Frame spacing can be either:
        - constant (`stride`), or
        - variable (`strides` jax.Array).

        The rollout saves each frame *after* its integration steps, so it does
        not store the initial (step-0) state. To record it, save it before
        the rollout, or pass a leading ``0`` entry in `strides`.

        Parameters
        ----------
        state : State
            Initial state.
        system : System
            Initial system configuration.
        n : int, optional
            Number of saved frames.
            Required when `strides` is `None`.
            The method ignores `n` when you provide `strides`.
        stride : int, optional
            Constant number of integration steps between consecutive saves.
            Used only when `strides` is `None`. Defaults to 1.
        strides : jax.Array, optional
            Integer 1D array of per-frame integration strides. When provided,
            this overrides `stride`, and the method infers `n` from `len(strides)`.
        save_fn : Callable[[State, System], Any], optional
            Function called after each saved frame. The rollout stacks its
            return pytree along axis 0 across frames. Defaults to returning `(state, system)`.
        unroll : int, optional
            Unroll factor passed to the outer `jax.lax.scan`. Defaults to 2.

        Returns
        -------
        Tuple[State, System, Any]
            `(final_state, final_system, trajectory_like)` where
            `trajectory_like` is the stacked output of `save_fn`.

        Raises
        ------
        ValueError
            If `n` is missing while `strides is None`, or if `strides` is not 1D.

        Example
        -------
        >>> import jaxdem as jdem
        >>> import jax.numpy as jnp
        >>>
        >>> state = jdem.utils.grid_state(n_per_axis=(1, 1), spacing=1.0, radius=0.1)
        >>> system = jdem.System.create(state_shape=state.shape, dt=0.01)
        >>>
        >>> # Constant stride: n is required
        >>> final_state, final_system, traj = jdem.System.trajectory_rollout(
        ...     state, system, n=10, stride=5
        ... )
        >>>
        >>> # Variable strides: n inferred from len(strides)
        >>> deltas = jnp.array([1, 2, 4, 8])
        >>> final_state, final_system, traj = jdem.System.trajectory_rollout(
        ...     state, system, strides=deltas
        ... )

        """
        if isinstance(stride, bool) or not isinstance(stride, int) or stride < 0:
            raise ValueError("`stride` must be a nonnegative Python integer.")
        if isinstance(unroll, bool) or not isinstance(unroll, int) or unroll < 1:
            raise ValueError("`unroll` must be a positive Python integer.")
        if strides is not None:
            strides = jnp.asarray(strides)
            if strides.ndim != 1 or not jnp.issubdtype(strides.dtype, jnp.integer):
                raise ValueError("`strides` must be a 1D integer array.")
            if bool(jnp.any(strides < 0)):
                raise ValueError("`strides` entries must be nonnegative.")
            n = None
        else:
            if n is None:
                raise ValueError("`n` must be provided when `strides` is None.")
            if isinstance(n, bool) or not isinstance(n, int) or n < 0:
                raise ValueError("`n` must be a nonnegative Python integer.")

        (state, system), traj = _trajectory_rollout(
            state,
            system,
            strides,
            n=n,
            stride=stride,
            save_fn=save_fn,
            unroll=unroll,
        )

        return state, system, traj

    @staticmethod
    @partial(jax.named_call, name="System.step")
    def step(
        state: State,
        system: System,
        *,
        n: int = 1,
    ) -> tuple[State, System]:
        """Advance the simulation by `n` integration steps.

        Parameters
        ----------
        state : State
            Current state.
        system : System
            Current system configuration.
        n : int, optional
            Static number of integration steps. Defaults to 1. Use
            :meth:`step_dynamic <jaxdem.system.System.step_dynamic>` for a traced scalar count.

        Returns
        -------
        Tuple[State, System]
            `(final_state, final_system)` after `n` steps.

        Example
        -------
        >>> # Advance by 10 steps
        >>> state_after_10_steps, system_after_10_steps = jdem.System.step(state, system, n=10)

        Notes
        -----
        Call :meth:`initialize <jaxdem.system.System.initialize>` explicitly before stepping a new trajectory.
        This method performs no automatic force or integrator initialization.
        Checkpoint continuation uses its saved forces and integrator state
        without repeating initialization.

        This method does not check collider overflow, to avoid a host
        synchronization per step.

        """
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError("System.step() requires a nonnegative Python integer `n`.")
        state_rank = _validate_layout(state, system, "step")
        body = _steps_fori_loop_unrolled
        if state_rank == 3:
            body = jax.vmap(body, in_axes=(0, 0, None))
        return body(state, system, n)

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="System.step_dynamic")
    def step_dynamic(
        state: State, system: System, *, n: int | jax.Array
    ) -> tuple[State, System]:
        """Advance by a scalar integer count that may be traced at run time.

        This path uses ``lax.fori_loop`` with dynamic bounds. It is intended
        for compiled control flow such as variable trajectory strides. Reverse
        mode differentiation through dynamic loop bounds is not supported by
        JAX; use :meth:`step <jaxdem.system.System.step>` with a Python integer for differentiable rollouts.
        """
        n_array = jnp.asarray(n)
        if n_array.ndim != 0 or not jnp.issubdtype(n_array.dtype, jnp.integer):
            raise ValueError("System.step_dynamic() requires a scalar integer `n`.")
        state_rank = _validate_layout(state, system, "step_dynamic")
        body = _steps_fori_loop
        if state_rank == 3:
            body = jax.vmap(body, in_axes=(0, 0, None))
        return body(state, system, n_array)

    @staticmethod
    @partial(jax.named_call, name="System.stack")
    def stack(systems: Sequence[System]) -> System:
        """Concatenate a sequence of :class:`System <jaxdem.system.System>` snapshots into a trajectory or batch along axis 0.

        Use this method to collect simulation snapshots over time into a single
        `System` object where the leading dimension represents time, or to
        prepare a batched system.

        Parameters
        ----------
        systems : Sequence[System]
            A sequence (e.g., list, tuple) of :class:`System <jaxdem.system.System>` instances to be stacked.

        Returns
        -------
        System
            A new :class:`System <jaxdem.system.System>` instance where each attribute is a JAX array with an
            additional leading dimension representing the stacked trajectory.
            For example, if input `dt` was a scalar, output `dt` will have shape `(T,)`.

        """
        systems = list(systems)
        if not systems:
            raise ValueError("System.stack() received an empty list")
        from .colliders._cell_options import align_cell_capacities

        systems = align_cell_capacities(systems)
        return jax.tree.map(lambda *xs: jnp.stack(xs), *systems)

    @staticmethod
    @partial(jax.named_call, name="System.unstack")
    def unstack(system: System) -> list[System]:
        """Split a stacked/batched :class:`System <jaxdem.system.System>` along the leading axis into a Python list.

        This method is the inverse of :meth:`System.stack <jaxdem.system.System.stack>`:

        - If `stacked = System.stack([sys0, sys1, ...])`, then `System.unstack(stacked)` returns
          `[sys0, sys1, ...]`.

        Notes
        -----
        - The method splits along axis 0 (the leading axis).
        - This method cannot split a single snapshot `System`.

        """
        if system.dt.ndim < 1:
            raise ValueError(
                "System.unstack() expects a stacked/batched System with a leading axis "
                f"(dt.ndim >= 1). Got dt.shape={system.dt.shape}."
            )

        n = int(system.dt.shape[0])
        return [jax.tree.map(lambda x, i=i: x[i], system) for i in range(n)]

    @staticmethod
    @partial(jax.named_call, name="System.minimize")
    def minimize(
        state: State,
        system: System,
        *,
        max_steps: int = 10000,
        force_tol: float = 1e-12,
        torque_tol: float | None = None,
        target_pressure: float | None = None,
        pressure_tol: float | None = None,
        box_mass: float | None = None,
    ) -> MinimizationResult:
        """Relax until both free-body residual norms meet tolerance.

        Returns an iterable four-value result with ``reason`` and ``info``
        diagnostics. Energy is the total potential energy for the physical
        objective. History-dependent force laws require a force-based
        optimizer, and their pair history advances along the optimizer path.
        Residuals are mechanical forces and torques for force-based relaxation,
        or objective gradients for energies and targets differentiated by AD.
        ``target_pressure`` also relaxes the box volume to that contact pressure.
        See :func:`jaxdem.minimizers.minimize <jaxdem.minimizers.routines.minimize>` for convergence and optimizer
        behavior.
        """
        from .minimizers import minimize

        return minimize(
            state,
            system,
            max_steps=max_steps,
            force_tol=force_tol,
            torque_tol=torque_tol,
            target_pressure=target_pressure,
            pressure_tol=pressure_tol,
            box_mass=box_mass,
        )

    def _serialize_force_functions(self) -> list[dict[str, Any]] | None:
        """Serialize user-supplied custom force functions to JSON."""
        from .forces.force_manager import default_energy_func
        from .utils import encode_callable

        fm = self.force_manager
        if not fm.force_functions:
            return None

        n_total = len(fm.force_functions)
        n_bonded = 1 if self.bonded_force_model is not None else 0
        n_user = n_total - n_bonded

        if n_user <= 0:
            return None

        entries: list[dict[str, Any]] = []
        for i in range(n_user):
            force_fn = fm.force_functions[i]
            energy_fn = fm.energy_functions[i]
            is_default_energy = energy_fn is default_energy_func

            entry: dict[str, Any] = {
                "force": encode_callable(force_fn),
                "energy": (
                    None
                    if is_default_energy or energy_fn is None
                    else encode_callable(energy_fn)
                ),
                "is_com": bool(fm.is_com_force[i]),
            }
            entries.append(entry)
        return entries

    @property
    def metadata(self) -> dict[str, Any]:
        """System configuration parameters for serialization and restoration."""
        from .utils import encode_callable

        return {
            "checkpoint_metadata_version": 2,
            "linear_integrator_type": self.linear_integrator.type_name,
            "linear_integrator_kw": self.linear_integrator.metadata or None,
            "rotation_integrator_type": self.rotation_integrator.type_name,
            "rotation_integrator_kw": self.rotation_integrator.metadata or None,
            "collider_type": self.collider.type_name,
            "domain_type": self.domain.type_name,
            "domain_kw": self.domain.metadata or None,
            "force_model_type": self.force_model.type_name,
            "bonded_force_model_type": (
                None
                if self.bonded_force_model is None
                else self.bonded_force_model.type_name
            ),
            "bonded_force_model_kw": (
                self.bonded_force_model.metadata
                if self.bonded_force_model is not None
                else None
            ),
            "mat_table_metadata": self.mat_table.metadata,
            "force_model_metadata": {
                "type": self.force_model.type_name,
                "kw": self.force_model.metadata,
            },
            "force_function_metadata": self._serialize_force_functions(),
            "collider_kw_metadata": self.collider.metadata or None,
            "minimizer": (
                self.minimizer.metadata
                if self.minimizer is not None and hasattr(self.minimizer, "metadata")
                else None
            ),
            "target_fn": (
                encode_callable(self.target_fn) if self.target_fn is not None else None
            ),
            "user_pre_step_actions": encode_callable(self.user_pre_step_actions),
            "user_post_step_actions": encode_callable(self.user_post_step_actions),
        }
