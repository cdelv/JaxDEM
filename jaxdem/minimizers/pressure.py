# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Enthalpy minimization: relaxation at a target pressure with a variable box."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from ..forces.force_manager import default_energy_func
from ..utils.quaternion import Quaternion
from .routines import (
    COLLIDER_OVERFLOW,
    CONVERGED,
    MAX_STEPS,
    NONFINITE,
    MinimizationResult,
    MinimizeInfo,
    _conservative_manager_forces,
    _delta_params_to_state,
    _evaluate_energy,
    _evaluate_readonly_forces,
    _rotation_inverse_inertia,
    _rotation_pullback,
    _rotation_residual,
    _state_to_delta_params,
    convergence_info,
)

if TYPE_CHECKING:  # pragma: no cover
    from ..state import State
    from ..system import System


def minimize_at_pressure(
    state: State,
    system: System,
    *,
    max_steps: int,
    force_tol: float | jax.Array,
    torque_tol: float | jax.Array | None,
    target_pressure: float | jax.Array,
    pressure_tol: float | jax.Array | None,
    box_mass: float | jax.Array | None,
) -> MinimizationResult:
    r"""Minimize the enthalpy over body coordinates and an isotropic box strain.

    The optimizer coordinates are reference body positions :math:`q`,
    rotations, and one scaled strain :math:`\eta = \sqrt{W}\,\epsilon`. They
    map to the physical configuration by

    .. math::

        L = L_0 e^{\epsilon}, \qquad
        r_k = q_k + (e^{\epsilon} - 1)(Q_{g(k)} - a),

    where :math:`a` is the domain anchor and :math:`Q_g` the reference point
    of the body holding sphere :math:`k`: the sphere center, the clump COM, or
    the mean ``pos_c`` of a bonded body. Bodies translate with the box and keep
    their shape. The objective is the enthalpy

    .. math::

        H(q, \epsilon) = U + P_\mathrm{target} V, \qquad
        \frac{\partial H}{\partial \epsilon} = -d\,V\,(P - P_\mathrm{target}),

    with :math:`P` the contact pressure using body lever arms. Because
    :math:`H` is an ordinary function of fixed coordinates, every optimizer
    that :func:`jaxdem.minimizers.minimize <jaxdem.minimizers.routines.minimize>`
    supports can minimize it, including line-search methods.
    """
    import optax  # type: ignore[import-untyped]

    from ..colliders import advance_history
    from ..utils.contacts import (
        _body_labels,
        _pair_forces_and_virial,
        _to_body_virial,
    )

    if system.minimizer is None:
        raise ValueError(
            "No minimizer configured in System. Please configure `minimizer` in System.create."
        )
    if system.target_fn is not None:
        raise ValueError("A target pressure cannot be combined with a target_fn.")
    if not system.domain.periodic:
        raise ValueError("Relaxation at a target pressure needs a periodic domain.")
    if any(
        energy_fn is default_energy_func
        for energy_fn in system.force_manager.energy_functions
    ):
        raise ValueError(
            "Every custom force used by default minimization must provide a "
            "matching energy function, or the system must provide target_fn."
        )
    force_only = not getattr(system.minimizer, "requires_value", True)
    analytical = system.force_model.supports_analytical_energy_gradient
    mechanical = force_only or analytical
    dim = state.dim
    history_dependent = system.force_model.history_shape(dim) != (0,)
    if history_dependent and not force_only:
        raise ValueError(
            "History-dependent force laws have no energy to minimize. Relax "
            "them with a force-based optimizer such as fire or damped_newtonian."
        )

    dtype = state.pos_c.dtype
    torque_tol = force_tol if torque_tol is None else torque_tol
    pressure_tol = force_tol if pressure_tol is None else pressure_tol
    target = jnp.asarray(target_pressure, dtype=dtype)

    topology = state.body_topology()
    fixed = ~topology.valid | topology.fixed
    mask = ~fixed[..., None]
    body_mass = jnp.where(
        mask, topology.gather_representatives(state.mass)[..., None], 1.0
    )
    body_inertia = jnp.where(mask, topology.gather_representatives(state.inertia), 1.0)
    n_free = jnp.maximum(jnp.sum(~fixed), 1)
    mean_mass = jnp.sum(jnp.where(mask, body_mass, 0.0)) / n_free
    reference_q = state.q
    box0 = system.domain.box_size
    anchor = system.domain.anchor

    # Spheres that translate together under a box change. Clump members share
    # ``pos_c``; bonded bodies need their labels, computed once on the host.
    group_id = None
    if state.N and state.bond_id.shape[-1] != 0:
        group_id = jax.pure_callback(
            _body_labels,
            jax.ShapeDtypeStruct((state.N,), jnp.int32),  # type: ignore[no-untyped-call]
            state.clump_id,
            state.bond_id,
            vmap_method="sequential",
        )
        group_count = jnp.maximum(jnp.bincount(group_id, length=state.N), 1)
        body_group = topology.gather_representatives(group_id)
        # Share of its group's reference point that each body's position carries.
        body_share = jnp.where(
            topology.valid, topology.member_count / group_count[body_group], 0.0
        )[..., None]

    # The strain coordinate is scaled so its curvature matches a contact's:
    # squared body spacing per body. ``box_mass`` rescales it for dynamics.
    spacing2 = (jnp.prod(box0) / n_free) ** (2.0 / dim)
    if box_mass is None:
        root = jnp.sqrt(dim**2 * n_free * spacing2)
    else:
        root = jnp.sqrt(jnp.asarray(box_mass, dtype=dtype) / mean_mass)
    root = root.astype(dtype)

    def to_trial(
        anchor_state: State, current: System, params: dict[str, jax.Array]
    ) -> tuple[State, System]:
        """Map optimizer coordinates to a physical state and box."""
        scale = jnp.exp(params["strain"] / root)
        trial = _delta_params_to_state(
            replace(anchor_state, q=reference_q),
            {"pos_c": params["pos_c"], "rotation": params["rotation"]},
            topology,
        )
        reference = trial.pos_c
        if group_id is not None:
            total = jax.ops.segment_sum(reference, group_id, num_segments=state.N)
            reference = (total / group_count[:, None])[group_id]
        trial = replace(trial, pos_c=trial.pos_c + (reference - anchor) * (scale - 1.0))
        box = box0 * scale
        domain = replace(current.domain, box_size=box, inv_box_size=1.0 / box)
        matrix, contraction = current.domain.frame_map(box / current.domain.box_size)
        collider = current.collider.carry_frame(
            current.domain.search_geometry_snapshot(),
            domain.search_geometry_snapshot(),
            matrix,
            anchor,
            contraction,
        )
        return trial, replace(current, domain=domain, collider=collider)

    def forces_and_pressure(
        trial: State, trial_system: System, *, keep_forces: bool = False
    ) -> tuple[State, System, jax.Array]:
        """Forces, torques and pressure from one pass over the contacts.

        The collider accumulates the contact virial in the same loop as the
        forces. ``keep_forces`` leaves the forces already on ``trial`` in place
        and returns only the pressure.
        """
        pair_state, evaluated, virial = _pair_forces_and_virial(
            trial,
            trial_system,
            trace_only=True,
            advance_history=False,
            quasistatic=True,
        )
        # Offsets from the reference points that ``to_trial`` moves with the box.
        offsets = trial._pos_p_rot
        if group_id is not None:
            total = jax.ops.segment_sum(trial.pos_c, group_id, num_segments=state.N)
            offsets = offsets + trial.pos_c - (total / group_count[:, None])[group_id]
        virial = _to_body_virial(virial, offsets, pair_state.force)
        pressure = virial / (dim * jnp.prod(evaluated.domain.box_size))
        if keep_forces:
            return trial, trial_system, pressure
        pair_state, evaluated = _conservative_manager_forces(pair_state, evaluated)
        trial = replace(trial, force=pair_state.force, torque=pair_state.torque)
        overflow = evaluated.search_overflow | evaluated.collider.overflow
        return trial, replace(evaluated, search_overflow=overflow), pressure

    def pull_back(
        params: dict[str, jax.Array],
        trial: State,
        evaluated: System,
        pressure: jax.Array,
    ) -> dict[str, jax.Array]:
        """Enthalpy gradient in optimizer coordinates from forces and pressure."""
        scale = jnp.exp(params["strain"] / root)
        force = topology.gather_representatives(trial.force)
        if group_id is None:
            grad_pos = -scale * force
        else:
            valid_force = jnp.where(topology.valid[..., None], force, 0.0)
            group_force = jax.ops.segment_sum(
                valid_force, body_group, num_segments=state.N
            )
            grad_pos = -force - (scale - 1.0) * body_share * group_force[body_group]
        volume = jnp.prod(evaluated.domain.box_size)
        return {
            "pos_c": grad_pos,
            "rotation": _rotation_pullback(
                params["rotation"], -topology.gather_representatives(trial.torque)
            ),
            "strain": -dim * volume * (pressure - target) / root,
        }

    @jax.custom_vjp
    def enthalpy(
        params: dict[str, jax.Array], anchor_state: State, current: System
    ) -> tuple[jax.Array, tuple[State, System, jax.Array]]:
        trial, trial_system = to_trial(anchor_state, current, params)
        trial, evaluated, energy = _evaluate_energy(trial, trial_system)
        value = energy + target * jnp.prod(evaluated.domain.box_size)
        return value, (trial, evaluated, jnp.zeros((), dtype=dtype))

    def enthalpy_fwd(
        params: dict[str, jax.Array], anchor_state: State, current: System
    ) -> Any:
        value, (trial, evaluated, _) = enthalpy(params, anchor_state, current)
        trial, evaluated, pressure = forces_and_pressure(trial, evaluated)
        grads = pull_back(params, trial, evaluated, pressure)
        return (value, (trial, evaluated, pressure)), grads

    def enthalpy_bwd(grads: dict[str, jax.Array], cotangent: Any) -> Any:
        scale, _ = cotangent
        return jax.tree.map(lambda g: g * scale, grads), None, None

    enthalpy.defvjp(enthalpy_fwd, enthalpy_bwd)

    def make_value_fn(anchor_state: State, current: System) -> Any:
        def value_fn(params: dict[str, jax.Array]) -> Any:
            if analytical:
                return enthalpy(params, anchor_state, current)
            trial, trial_system = to_trial(anchor_state, current, params)
            trial, evaluated, energy = _evaluate_energy(trial, trial_system)
            value = energy + target * jnp.prod(evaluated.domain.box_size)
            return value, (trial, evaluated, jnp.zeros((), dtype=dtype))

        return value_fn

    def eval_step(
        anchor_state: State,
        current: System,
        params: dict[str, jax.Array],
        *,
        advance: bool,
    ) -> tuple[Any, dict[str, jax.Array], State, System, jax.Array]:
        if force_only:
            trial, trial_system = to_trial(anchor_state, current, params)
            if history_dependent and advance:
                # The previous iterate and box anchor this update's history
                # advance, which needs its own pass before the pressure.
                moved, evaluated = advance_history(
                    anchor_state, current, trial, trial_system
                )
                moved, evaluated = _conservative_manager_forces(moved, evaluated)
                trial = replace(trial, force=moved.force, torque=moved.torque)
                trial, evaluated, pressure = forces_and_pressure(
                    trial, evaluated, keep_forces=True
                )
            else:
                trial, evaluated, pressure = forces_and_pressure(trial, trial_system)
            grads = pull_back(params, trial, evaluated, pressure)
            return None, grads, trial, evaluated, pressure
        (value, (trial, evaluated, pressure)), grads = jax.value_and_grad(
            make_value_fn(anchor_state, current), has_aux=True
        )(params)
        if not analytical:
            # The strain gradient of an AD objective is itself the pressure residual.
            volume = jnp.prod(evaluated.domain.box_size)
            pressure = target - grads["strain"] * root / (dim * volume)
        return value, grads, trial, evaluated, pressure

    def diagnostics(
        current: State,
        evaluated: System,
        params: dict[str, jax.Array],
        grads: dict[str, jax.Array],
        value: Any,
        pressure: jax.Array,
    ) -> MinimizeInfo:
        if mechanical:
            force = topology.gather_representatives(current.force)
            torque = topology.gather_representatives(current.torque)
        else:
            force = grads["pos_c"]
            torque = _rotation_residual(params["rotation"], grads["rotation"])
        info = convergence_info(force, torque, fixed, force_tol, torque_tol)
        finite = (
            info.finite
            & jnp.isfinite(pressure)
            & jnp.all(
                jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(grads)])
            )
        )
        if value is not None:
            finite = finite & jnp.isfinite(value)
        overflow = evaluated.search_overflow | evaluated.collider.overflow
        converged = (
            info.converged
            & finite
            & ~overflow
            & (jnp.abs(pressure - target) <= pressure_tol)
        )
        return info._replace(
            finite=finite,
            converged=converged,
            status=jnp.where(
                overflow,
                COLLIDER_OVERFLOW,
                jnp.where(
                    ~finite, NONFINITE, jnp.where(converged, CONVERGED, MAX_STEPS)
                ),
            ),
        )

    def free_only(tree: dict[str, jax.Array]) -> dict[str, jax.Array]:
        return {
            "pos_c": jnp.where(mask, tree["pos_c"], 0.0),
            "rotation": jnp.where(mask, tree["rotation"], 0.0),
            "strain": tree["strain"],
        }

    def make_inverse_mass(current: State, params: dict[str, jax.Array]) -> Any:
        q = Quaternion.create(
            topology.gather_representatives(current.q.w),
            topology.gather_representatives(current.q.xyz),
        )

        def inverse_mass(tree: dict[str, jax.Array]) -> dict[str, jax.Array]:
            rotation = _rotation_inverse_inertia(
                params["rotation"], tree["rotation"], q, body_inertia
            )
            return {
                "pos_c": jnp.where(mask, tree["pos_c"] / body_mass, 0.0),
                "rotation": jnp.where(mask, rotation, 0.0),
                "strain": tree["strain"] / mean_mass,
            }

        return inverse_mass

    params = {
        **_state_to_delta_params(state, topology),
        "strain": jnp.zeros((), dtype=dtype),
    }
    opt_state = system.minimizer.init(params)
    value, grads, state, system, pressure = eval_step(
        state, system, params, advance=False
    )
    carry = (state, system, 0, value, params, opt_state, grads, pressure)

    def condition(c: tuple[Any, ...]) -> jax.Array:
        current, evaluated, steps, value, params, _, grads, pressure = c
        info = diagnostics(current, evaluated, params, grads, value, pressure)
        return (steps < max_steps) & (info.status == MAX_STEPS)

    def step(c: tuple[Any, ...]) -> tuple[Any, ...]:
        current, evaluated, steps, value, params, opt_state, grads, _ = c
        free_grads = free_only(grads)
        inverse_mass = make_inverse_mass(current, params)
        if force_only:
            updates, opt_state = evaluated.minimizer.update(
                free_grads, opt_state, params, inverse_mass=inverse_mass
            )
        else:
            value_fn = make_value_fn(current, evaluated)
            updates, opt_state = evaluated.minimizer.update(
                free_grads,
                opt_state,
                params,
                value=value,
                grad=free_grads,
                # An optax line search rejects an extra argument that value_fn
                # does not name.
                value_fn=lambda p, *args, inverse_mass=None, **kw: value_fn(p)[0],
                inverse_mass=inverse_mass,
            )
        next_params = optax.apply_updates(params, free_only(updates))
        value, grads, current, evaluated, pressure = eval_step(
            current, evaluated, next_params, advance=True
        )
        return (
            current,
            evaluated,
            steps + 1,
            value,
            next_params,
            opt_state,
            grads,
            pressure,
        )

    state, system, steps, value, params, _, grads, pressure = jax.lax.while_loop(
        condition, step, carry
    )
    if force_only:
        state, system, energy = _evaluate_energy(state, system)
    else:
        energy = value - target * jnp.prod(system.domain.box_size)
        if not mechanical:
            # AD objectives need not have evaluated physical forces.
            state, system = _evaluate_readonly_forces(state, system)
    info = diagnostics(state, system, params, grads, value, pressure)
    return MinimizationResult(
        state, system, steps, energy / max(state.N, 1), info.reason, info
    )
