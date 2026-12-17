# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Search for equilibrated packings at a jamming threshold.

The drivers change the box size and minimize each trial configuration before
classifying it by its total potential energy, contact pressure, or total or
mean fractional overlap. They return particle states, packing fraction, the value
of that criterion, and optional convergence diagnostics.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from enum import IntEnum
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, get_args, overload

from ..minimizers.routines import (
    COLLIDER_OVERFLOW,
    MAX_STEPS,
    NONFINITE,
    MinimizeInfo,
)
from .contacts import compute_forces_and_virial, compute_fractional_overlap
from .thermal import _host_value
from .packing_utils import (
    _host_body_grouping,
    _scale_to_packing_fraction_grouped,
    compute_packing_fraction,
)

if TYPE_CHECKING:
    from ..state import State
    from ..system import System


Criterion = Literal["energy", "pressure", "total_overlap", "mean_overlap"]


class JamReason(IntEnum):
    """Why a jamming search stopped; bracket exhaustion is not acceptance."""

    MAX_STEPS = 0
    TARGET_REACHED = 1
    BRACKET_CONVERGED = 2
    INITIAL_OVERCOMPRESSED = 3
    MINIMIZATION_FAILED = 4
    NONFINITE = 5
    SEARCH_OVERFLOW = 6
    INVALID_MEASUREMENT = 7
    BRACKET_EXHAUSTED = 8


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class JamResult:
    """Particle states and measured scalars from a jamming search.

    Attributes
    ----------
    unjammed_state : State
        Most recent equilibrated state at or below the driver's
        threshold. Defaults to the input state if no such trial was found.
    unjammed_system : System
        System associated with ``unjammed_state``.
    jammed_state : State
        Accepted state on success. On failure, contains a state retained by
        the driver for inspection; see its Returns section.
    jammed_system : System
        System associated with ``jammed_state``, including its collider state.
    packing_fraction : jax.Array
        Particle volume divided by box volume for the accepted state.
        NaN if the search failed.
    value : jax.Array
        Value of the search criterion for the accepted state: total potential
        energy, contact pressure, or fractional overlap. NaN if the
        search failed.

    Notes
    -----
    Iteration yields six values in the order shown above. ``reason`` and
    ``minimizer_reason`` identify the termination conditions; ``info``
    holds the residuals, trial count and maximum inner iteration count.
    ``steps`` counts trial minimizations, not cumulative inner iterations.
    Check ``converged`` before using its contents as a jammed packing.
    """

    unjammed_state: State
    unjammed_system: System
    jammed_state: State
    jammed_system: System
    packing_fraction: jax.Array
    value: jax.Array
    reason: jax.Array
    info: JammingInfo

    @property
    def converged(self) -> jax.Array:
        return self.info.converged

    @property
    def minimizer_reason(self) -> jax.Array:
        return self.info.minimization.reason

    @property
    def steps(self) -> jax.Array:
        """Number of attempted trial minimizations, including failed attempts."""
        return self.info.steps

    @property
    def max_minimization_steps(self) -> jax.Array:
        return self.info.max_minimization_steps

    def __iter__(self) -> Iterator[Any]:
        yield self.unjammed_state
        yield self.unjammed_system
        yield self.jammed_state
        yield self.jammed_system
        yield self.packing_fraction
        yield self.value

    def __len__(self) -> int:
        return 6

    def __getitem__(self, index: int | slice) -> Any:
        return tuple(self)[index]


class JammingInfo(NamedTuple):
    """Convergence diagnostics for a jamming search.

    Attributes
    ----------
    converged : jax.Array
        Whether the driver met its acceptance criterion.
    status : jax.Array
        Integer search status:

        * 0: accepted a mechanically equilibrated packing.
        * 1: the initial trial exceeded the threshold.
        * 2: minimization failed, or the criterion was nonfinite or negative.
        * 3: reached the maximum number of jamming steps.
        * 4: refinement stopped outside the target band because the next
          trial coordinate was numerically unchanged.
    steps : jax.Array
        Number of attempted minimizations, including the initial trial and
        any failed attempt.
    minimization : MinimizeInfo
        Force and torque residuals, finiteness, convergence flag, and
        minimizer status for the accepted state on success or the last
        attempted trial on failure. Before any trial, convergence and
        finiteness are false, residuals are infinite, and the minimizer
        status is ``MAX_STEPS``.
    max_minimization_steps : jax.Array
        Largest number of minimizer steps taken by any trial, including
        failed attempts. Zero if no minimization was attempted.
    """

    converged: jax.Array
    status: jax.Array
    steps: jax.Array
    minimization: MinimizeInfo
    max_minimization_steps: jax.Array


def _jam_reason(
    info: JammingInfo,
    success_reason: JamReason,
    *,
    measurement_finite: bool | jax.Array = True,
) -> jax.Array:
    """Map search and minimizer diagnostics to a jamming termination code."""
    return jnp.select(
        [
            info.status == 0,
            info.status == 1,
            info.status == 3,
            info.status == 4,
            info.minimization.status == COLLIDER_OVERFLOW,
            (info.minimization.status == NONFINITE)
            | (info.minimization.converged & ~jnp.asarray(measurement_finite)),
            info.minimization.converged,
        ],
        [
            int(success_reason),
            int(JamReason.INITIAL_OVERCOMPRESSED),
            int(JamReason.MAX_STEPS),
            int(JamReason.BRACKET_EXHAUSTED),
            int(JamReason.SEARCH_OVERFLOW),
            int(JamReason.NONFINITE),
            int(JamReason.INVALID_MEASUREMENT),
        ],
        default=int(JamReason.MINIMIZATION_FAILED),
    )


def _measure(
    criterion: Criterion,
    state: State,
    system: System,
    energy: jax.Array,
    group_id: jax.Array,
) -> jax.Array:
    """Value of the search criterion for a minimized trial of given energy."""
    if criterion == "pressure":
        _, _, virial = compute_forces_and_virial(
            state,
            system,
            group_id=group_id,
            trace_only=True,
            advance_history=False,
            quasistatic=True,
        )
        # Round-off can leave an unjammed packing slightly below zero.
        return jnp.maximum(virial / (state.dim * jnp.prod(system.domain.box_size)), 0.0)
    if criterion == "energy":
        return energy
    mean = criterion == "mean_overlap"
    return compute_fractional_overlap(state, system, mean=mean)[2]


def _check_criterion(criterion: str, band_factor: float) -> None:
    if criterion not in get_args(Criterion):
        raise ValueError(f"criterion must be one of {get_args(Criterion)}")
    # A traced value has no check (its host value is None), so that jax.jit
    # and jax.vmap work over the option.
    factor = _host_value(band_factor)
    if factor is not None and (not math.isfinite(factor) or factor <= 1.0):
        raise ValueError("band_factor must be finite and greater than one")


def _bisect_jamming(
    state: State,
    system: System,
    relax: Callable[..., tuple[Any, ...]],
    scale: Callable[..., tuple[State, System]],
    *,
    tol: float,
    band_factor: float,
    criterion: Criterion,
    n_jamming_steps: int,
    packing_fraction_tolerance: float,
    packing_fraction_increment: float,
    verbose: bool,
) -> tuple[tuple[Any, ...], tuple[Any, ...], jax.Array, jax.Array, JammingInfo]:
    """Bisect a threshold while retaining each equilibrated bound.

    Each trial is relaxed and classified only if its minimization converged
    and its criterion value is finite and nonnegative. Values at or below
    ``tol`` update the lower bound on packing fraction; higher values
    update the upper bound. Before an upper bound exists, increase packing fraction
    by ``packing_fraction_increment``. Once both bounds exist, use their
    midpoint. Each trial is scaled from the stored state at the lower bound.

    Parameters
    ----------
    state, system
        Initial particle state and simulation system.
    relax : callable
        ``relax(state, system)`` returns
        ``(state, system, steps, value, MinimizeInfo)``, with ``value`` the
        search criterion of the relaxed trial.
    scale : callable
        ``scale(state, system, packing_fraction)`` returns the state and
        system rescaled to the requested packing fraction.
    tol : float
        Threshold separating the lower and upper bounds.
    band_factor : float
        Maximum accepted upper-bound value as a multiple of ``tol``.
    criterion : str
        Name of the criterion, for printing.
    n_jamming_steps : int
        Maximum number of calls to ``relax``.
    packing_fraction_tolerance : float
        Accept the upper bound when ``phi_hi / phi_lo - 1`` is at most
        this value and both bounds have been established.
    packing_fraction_increment : float
        Additive step in packing fraction before establishing an upper bound.
    verbose : bool
        Print the packing fraction, value, and minimizer steps for each trial.

    Returns
    -------
    low, high : tuple
        Stored ``(state, system)`` for each bound. An unset bound
        contains the input values.
    packing_fraction, value : jax.Array
        Packing fraction and criterion value of the accepted upper bound, or NaN
        if the search failed.
    info : JammingInfo
        Search status, minimizer diagnostics, and iteration counts.

    Notes
    -----
    The search uses ``jax.lax.while_loop``. The callbacks must support
    JAX tracing.
    """
    phi = compute_packing_fraction(state, system)
    empty = MinimizeInfo(
        jnp.asarray(False),
        jnp.asarray(False),
        jnp.asarray(jnp.inf),
        jnp.asarray(jnp.inf),
        jnp.asarray(MAX_STEPS),
    )
    trial = (state, system)
    # status -1 means running. Unknown bounds have phi=-1.
    carry = (
        0,
        jnp.asarray(-1),
        trial,
        trial,
        trial,
        phi,
        jnp.asarray(-1.0),
        jnp.asarray(-1.0),
        jnp.asarray(jnp.nan),
        empty,
        empty,
        jnp.asarray(0, dtype=int),
    )

    def condition(c: tuple[Any, ...]) -> jax.Array:
        return (c[0] < n_jamming_steps) & (c[1] == -1)

    def step(c: tuple[Any, ...]) -> tuple[Any, ...]:
        (
            it,
            _,
            trial,
            low,
            high,
            phi,
            lo,
            hi,
            high_value,
            high_info,
            _,
            max_minimization_steps,
        ) = c
        st, sy, n, value, info = relax(*trial)
        max_minimization_steps = jnp.maximum(max_minimization_steps, n)
        evaluated = (st, sy)
        valid = info.converged & jnp.isfinite(value) & (value >= 0.0)
        below = valid & (value <= tol)
        above = valid & (value > tol)
        initial_high = above & (lo < 0)
        low = jax.lax.cond(below, lambda: evaluated, lambda: low)
        high = jax.lax.cond(above, lambda: evaluated, lambda: high)
        lo = jnp.where(below, phi, lo)
        hi = jnp.where(above, phi, hi)
        high_value = jnp.where(above, value, high_value)
        high_info = jax.lax.cond(above, lambda: info, lambda: high_info)
        bracketed = (lo > 0) & (hi > 0)
        next_phi = jnp.where(hi > 0, 0.5 * (lo + hi), lo + packing_fraction_increment)
        exhausted = bracketed & ((next_phi == lo) | (next_phi == hi))
        # No number is left between the two bounds: the bracket is as narrow
        # as the precision allows, which single precision reaches before 1e-10.
        phi_converged = ((hi / lo - 1.0) <= packing_fraction_tolerance) | exhausted
        in_band = high_value <= band_factor * tol
        done = valid & bracketed & phi_converged & in_band
        status = jnp.where(
            ~valid,
            2,
            jnp.where(
                initial_high,
                1,
                jnp.where(done, 0, jnp.where(exhausted, 4, -1)),
            ),
        )
        trial = jax.lax.cond(
            status == -1,
            lambda: scale(low[0], low[1], next_phi),
            lambda: evaluated,
        )
        if verbose:
            jax.debug.print(
                "Step {i}: phi={phi}, " + criterion + "={value}, steps={n}",
                i=it + 1,
                phi=phi,
                value=value,
                n=n,
            )
        return (
            it + 1,
            status,
            trial,
            low,
            high,
            next_phi,
            lo,
            hi,
            high_value,
            high_info,
            info,
            max_minimization_steps,
        )

    c = jax.lax.while_loop(condition, step, carry)
    (
        it,
        status,
        _trial,
        low,
        high,
        _,
        _lo,
        hi,
        high_value,
        high_info,
        last_info,
        max_minimization_steps,
    ) = c
    status = jnp.where(status == -1, 3, status)
    success = status == 0
    info = JammingInfo(
        success,
        status,
        jnp.asarray(it),
        jax.lax.cond(success, lambda: high_info, lambda: last_info),
        max_minimization_steps,
    )
    # Invalid scalars prevent exhausted/unresolved searches masquerading as a jam.
    return (
        low,
        high,
        jnp.where(success, hi, jnp.nan),
        jnp.where(success, high_value, jnp.nan),
        info,
    )


_MINIMIZER_KEYS = ("max_steps", "force_tol", "torque_tol")


def _minimizer_kwargs(minimizer_kwargs: Mapping[str, Any] | None) -> dict[str, Any]:
    """Merge user arguments for ``System.minimize`` with the jamming defaults."""
    provided = {} if minimizer_kwargs is None else dict(minimizer_kwargs)
    unknown = set(provided).difference(_MINIMIZER_KEYS)
    if unknown:
        names = ", ".join(sorted(unknown))
        allowed = ", ".join(_MINIMIZER_KEYS)
        raise TypeError(
            f"unknown minimizer_kwargs {names}; expected a subset of {allowed}"
        )
    resolved = {
        "max_steps": 100_000_000,
        "force_tol": 1e-14,
        "torque_tol": 1e-14,
    }
    resolved.update(provided)
    return resolved


@overload
def jam_bisection(
    state: State,
    system: System,
    tol: float,
    n_jamming_steps: int = 10000,
    packing_fraction_tolerance: float = 1e-10,
    packing_fraction_increment: float = 1e-3,
    verbose: bool = True,
    *,
    criterion: Criterion = "energy",
    band_factor: float = 2.0,
    minimizer_kwargs: Mapping[str, object] | None = None,
    return_info: Literal[False] = False,
) -> JamResult: ...


@overload
def jam_bisection(
    state: State,
    system: System,
    tol: float,
    n_jamming_steps: int = 10000,
    packing_fraction_tolerance: float = 1e-10,
    packing_fraction_increment: float = 1e-3,
    verbose: bool = True,
    *,
    criterion: Criterion = "energy",
    band_factor: float = 2.0,
    minimizer_kwargs: Mapping[str, object] | None = None,
    return_info: Literal[True],
) -> tuple[JamResult, JammingInfo]: ...


@overload
def jam_bisection(
    state: State,
    system: System,
    tol: float,
    n_jamming_steps: int = 10000,
    packing_fraction_tolerance: float = 1e-10,
    packing_fraction_increment: float = 1e-3,
    verbose: bool = True,
    *,
    criterion: Criterion = "energy",
    band_factor: float = 2.0,
    minimizer_kwargs: Mapping[str, object] | None = None,
    return_info: bool,
) -> JamResult | tuple[JamResult, JammingInfo]: ...


def jam_bisection(
    state: State,
    system: System,
    tol: float,
    n_jamming_steps: int = 10000,
    packing_fraction_tolerance: float = 1e-10,
    packing_fraction_increment: float = 1e-3,
    verbose: bool = True,
    *,
    criterion: Criterion = "energy",
    band_factor: float = 2.0,
    minimizer_kwargs: Mapping[str, Any] | None = None,
    return_info: bool = False,
) -> JamResult | tuple[JamResult, JammingInfo]:
    """Locate a jamming threshold by bisecting packing fraction.

    Minimize each trial with the system's configured minimizer. A trial can
    update a bound only after its maximum net force and torque norms satisfy
    their tolerances and its ``criterion`` value ``x`` is finite and
    nonnegative. Trials with ``x <= tol`` set the lower bound; trials with
    ``x > tol`` set the upper bound. The accepted upper bound must
    additionally satisfy ``x <= band_factor * tol``.

    Until an upper bound is found, increase packing fraction by
    ``packing_fraction_increment``. Then choose each trial packing fraction
    as the midpoint of the two bounds. Rescale the stored state at the lower
    bound to create each trial, preserving body sizes and box aspect ratio.
    Accept the stored state at the upper bound when
    ``phi_hi / phi_lo - 1 <= packing_fraction_tolerance``, or no number of the
    precision lies between the two bounds, and its value is at most
    ``band_factor * tol``.

    Parameters
    ----------
    state : State
        Initial particle configuration. Its minimized value must be at or
        below ``tol`` to establish the first lower bound.
    system : System
        Domain, interactions, collider, and configured minimizer. The search
        requires a repulsive physical energy and ``system.target_fn=None``.
    tol : float
        Threshold on the criterion, applied after mechanical equilibration.
        This classifies an equilibrated trial; it is not a minimizer
        tolerance.
    n_jamming_steps : int, optional
        Maximum number of trial minimizations, including the initial trial.
    packing_fraction_tolerance : float, optional
        Maximum relative separation of the two bounds on packing fraction
        required for acceptance.
    packing_fraction_increment : float, optional
        Additive step in packing fraction used before finding an upper bound.
        It must be finite and positive.
    verbose : bool, optional
        Print packing fraction, value, and minimizer steps for each trial.
    criterion : {"energy", "pressure", "total_overlap", "mean_overlap"}, optional
        Quantity compared with ``tol``: the total potential energy, the
        contact pressure of
        :func:`compute_contact_pressure <jaxdem.utils.contacts.compute_contact_pressure>`,
        or the total or mean fractional overlap of
        :func:`compute_fractional_overlap <jaxdem.utils.contacts.compute_fractional_overlap>`.
        Energy and total overlap are sums over contacts and grow with system
        size.
    band_factor : float, optional
        Multiplier greater than one defining the maximum accepted upper-bound
        value. Defaults to 2.
    minimizer_kwargs : mapping, optional
        Arguments forwarded to :meth:`System.minimize <jaxdem.system.System.minimize>` for every trial.
        Recognized keys are ``max_steps``, ``force_tol``, and ``torque_tol``.
        Omitted keys use ``max_steps=100_000_000``, ``force_tol=1e-14``, and
        ``torque_tol=1e-14``. ``torque_tol=None`` uses the numerical value of
        ``force_tol``. Every value must be a concrete Python object. These
        defaults need double precision. In single precision a jammed trial
        cannot reach them and uses all of ``max_steps``: give tolerances
        that the precision can reach.
    return_info : bool, optional
        Return ``(result, info)`` when true; otherwise return ``result``.

    Returns
    -------
    result : JamResult
        The stored lower and upper states and their systems, with the upper
        bound's packing fraction and value on success. State and collider
        history are retained together. On failure, the stored bounds are
        returned for inspection, with NaN packing fraction and value.
        An unset bound contains the input state and system.
    info : JammingInfo, optional
        Returned when ``return_info=True``. Includes search status, force
        and torque diagnostics, trial count, and maximum minimizer steps.

    Raises
    ------
    ValueError
        If ``system.target_fn`` is set, ``criterion`` is unknown,
        ``band_factor`` is not finite and greater than one, or
        ``packing_fraction_increment`` is not finite and positive. A traced
        ``packing_fraction_increment`` is not checked: with zero, a negative
        value or NaN the search then finds no upper bound and returns NaN.
        A traced ``band_factor`` is not checked either.

    Notes
    -----
    Failed minimization, an initial value above the threshold, exhaustion of
    the packing-fraction bracket before the band is reached, or
    exhaustion of the jamming step budget ends the search with
    ``result.converged=False``. The search supports ``jax.jit`` and
    ``jax.vmap``.
    """
    _check_criterion(criterion, band_factor)
    increment = _host_value(packing_fraction_increment)
    if increment is not None and (not math.isfinite(increment) or increment <= 0.0):
        raise ValueError("packing_fraction_increment must be finite and positive")
    options = _minimizer_kwargs(minimizer_kwargs)
    return _jam_bisection(
        state,
        system,
        tol,
        band_factor,
        criterion,
        n_jamming_steps,
        packing_fraction_tolerance,
        packing_fraction_increment,
        verbose,
        options["max_steps"],
        options["force_tol"],
        options["torque_tol"],
        return_info,
    )


@partial(
    jax.jit,
    static_argnames=[
        "criterion",
        "n_jamming_steps",
        "verbose",
        "return_info",
        "max_steps",
        "force_tol",
        "torque_tol",
    ],
)
def _jam_bisection(
    state: State,
    system: System,
    tol: float,
    band_factor: float,
    criterion: Criterion,
    n_jamming_steps: int,
    packing_fraction_tolerance: float,
    packing_fraction_increment: float,
    verbose: bool,
    max_steps: int,
    force_tol: float,
    torque_tol: float | None,
    return_info: bool,
) -> JamResult | tuple[JamResult, JammingInfo]:
    if system.target_fn is not None:
        raise ValueError("jam_bisection requires a repulsive physical energy objective")
    group_id = jax.pure_callback(
        _host_body_grouping,
        jax.ShapeDtypeStruct((state.N,), jnp.int32),  # type: ignore[no-untyped-call]
        state.clump_id,
        state.bond_id,
        vmap_method="sequential",
    )

    def relax(st: State, sy: System) -> tuple[Any, ...]:
        result = sy.minimize(
            st,
            sy,
            max_steps=max_steps,
            force_tol=force_tol,
            torque_tol=torque_tol,
        )
        st, sy, n, energy = result
        return st, sy, n, _measure(criterion, st, sy, energy, group_id), result.info

    def scale(st: State, sy: System, phi: float) -> tuple[State, System]:
        return _scale_to_packing_fraction_grouped(st, sy, phi, group_id)

    low, high, phi, value, info = _bisect_jamming(
        state,
        system,
        relax,
        scale,
        tol=tol,
        band_factor=band_factor,
        criterion=criterion,
        n_jamming_steps=n_jamming_steps,
        packing_fraction_tolerance=packing_fraction_tolerance,
        packing_fraction_increment=packing_fraction_increment,
        verbose=verbose,
    )
    result = JamResult(
        low[0],
        low[1],
        high[0],
        high[1],
        phi,
        value,
        _jam_reason(info, JamReason.BRACKET_CONVERGED),
        info,
    )
    return (result, info) if return_info else result


jam_bisection.clear_cache = _jam_bisection.clear_cache  # type: ignore[attr-defined]


@overload
def jam_band(
    state: State,
    system: System,
    tol: float,
    band_factor: float = 2.0,
    packing_fraction_increment: float = 1e-3,
    increment_growth_factor: float = 1.0,
    n_jamming_steps: int = 10_000,
    verbose: bool = True,
    *,
    criterion: Criterion = "energy",
    minimizer_kwargs: Mapping[str, object] | None = None,
    return_info: Literal[False] = False,
) -> JamResult: ...


@overload
def jam_band(
    state: State,
    system: System,
    tol: float,
    band_factor: float = 2.0,
    packing_fraction_increment: float = 1e-3,
    increment_growth_factor: float = 1.0,
    n_jamming_steps: int = 10_000,
    verbose: bool = True,
    *,
    criterion: Criterion = "energy",
    minimizer_kwargs: Mapping[str, object] | None = None,
    return_info: Literal[True],
) -> tuple[JamResult, JammingInfo]: ...


@overload
def jam_band(
    state: State,
    system: System,
    tol: float,
    band_factor: float = 2.0,
    packing_fraction_increment: float = 1e-3,
    increment_growth_factor: float = 1.0,
    n_jamming_steps: int = 10_000,
    verbose: bool = True,
    *,
    criterion: Criterion = "energy",
    minimizer_kwargs: Mapping[str, object] | None = None,
    return_info: bool,
) -> JamResult | tuple[JamResult, JammingInfo]: ...


def jam_band(
    state: State,
    system: System,
    tol: float,
    band_factor: float = 2.0,
    packing_fraction_increment: float = 1e-3,
    increment_growth_factor: float = 1.0,
    n_jamming_steps: int = 10_000,
    verbose: bool = True,
    *,
    criterion: Criterion = "energy",
    minimizer_kwargs: Mapping[str, Any] | None = None,
    return_info: bool = False,
) -> JamResult | tuple[JamResult, JammingInfo]:
    """Compress from the last sub-threshold state with rollback on overshoot.

    The target is ``tol < x <= band_factor * tol`` for the ``criterion``
    value ``x``. Every trial starts from the most recently accepted state
    with ``x <= tol``.
    A sub-threshold trial is committed as the new lower state, preserving its
    updated contact history. A trial above the band is discarded, the packing
    fraction increment is halved, and the next trial is regenerated from the
    unchanged lower state. A trial inside the band is accepted immediately.
    After a lower state has been established, a finite trial whose minimization
    exhausts ``max_steps`` is also discarded and retried with half the
    packing-fraction increment. Nonfinite evaluations and search overflows
    remain fatal.

    After a sub-threshold trial, multiply the current increment by
    ``increment_growth_factor`` up to the original
    ``packing_fraction_increment``. Regrowth is disabled by default; set
    ``increment_growth_factor`` greater than 1 to enable it.

    Parameters
    ----------
    state : State
        Initial particle configuration. Its minimized value must be at or
        below ``tol`` to establish the first lower state.
    system : System
        Domain, interactions, collider, and configured minimizer. The search
        requires a repulsive physical energy and ``system.target_fn=None``.
    tol : float
        Lower edge of the accepted band.
    band_factor : float, optional
        Multiplier greater than one defining the upper edge of the band.
    packing_fraction_increment : float, optional
        Initial and maximum additive compression step in packing fraction.
    increment_growth_factor : float, optional
        Factor at least one applied to the step after each committed
        sub-threshold trial, capped by ``packing_fraction_increment``.
        Defaults to 1, which disables regrowth.
    n_jamming_steps : int, optional
        Maximum number of trial minimizations, including the initial trial.
    verbose : bool, optional
        Print packing fraction, step size, value, and minimizer steps for
        each trial.
    criterion : {"energy", "pressure", "total_overlap", "mean_overlap"}, optional
        Quantity compared with ``tol``: the total potential energy, the
        contact pressure of
        :func:`compute_contact_pressure <jaxdem.utils.contacts.compute_contact_pressure>`,
        or the total or mean fractional overlap of
        :func:`compute_fractional_overlap <jaxdem.utils.contacts.compute_fractional_overlap>`.
        Energy and total overlap are sums over contacts and grow with system
        size.
    minimizer_kwargs : mapping, optional
        Arguments forwarded to :meth:`System.minimize <jaxdem.system.System.minimize>` for every trial.
        Recognized keys are ``max_steps``, ``force_tol``, and ``torque_tol``.
        Omitted keys use ``max_steps=100_000_000``, ``force_tol=1e-14``, and
        ``torque_tol=1e-14``. These defaults need double precision. In single
        precision a jammed trial cannot reach them and uses all of
        ``max_steps``: give tolerances that the precision can reach.
    return_info : bool, optional
        Return ``(result, info)`` when true; otherwise return ``result``.

    Returns
    -------
    result : JamResult
        The final committed sub-threshold state and accepted in-band state,
        each with its system. On failure, the jammed fields contain the last
        evaluated trial, while packing fraction and value are NaN.
    info : JammingInfo, optional
        Returned when ``return_info=True``.

    Raises
    ------
    ValueError
        If an option is outside its documented range. A traced
        ``band_factor``, ``packing_fraction_increment`` or
        ``increment_growth_factor`` is not checked.

    Notes
    -----
    This is a one-sided continuation rather than a density bisection. It never
    continues from an above-band state. Once a converged lower state exists,
    finite minimizer step exhaustion is treated like an overlarge continuation
    increment: the trial is discarded and the increment is halved. An initial
    minimization failure, a nonfinite evaluation, search overflow, numerical
    step exhaustion, or exhaustion of the outer step budget returns
    ``result.converged=False``. The search supports ``jax.jit`` and ``jax.vmap``.
    """
    _check_criterion(criterion, band_factor)
    increment = _host_value(packing_fraction_increment)
    if increment is not None and (not math.isfinite(increment) or increment <= 0.0):
        raise ValueError("packing_fraction_increment must be finite and positive")
    growth = _host_value(increment_growth_factor)
    if growth is not None and (not math.isfinite(growth) or growth < 1.0):
        raise ValueError("increment_growth_factor must be finite and at least one")
    options = _minimizer_kwargs(minimizer_kwargs)
    return _jam_band(
        state,
        system,
        tol,
        band_factor,
        criterion,
        packing_fraction_increment,
        increment_growth_factor,
        n_jamming_steps,
        verbose,
        options["max_steps"],
        options["force_tol"],
        options["torque_tol"],
        return_info,
    )


@partial(
    jax.jit,
    static_argnames=[
        "criterion",
        "n_jamming_steps",
        "verbose",
        "return_info",
        "max_steps",
        "force_tol",
        "torque_tol",
    ],
)
def _jam_band(
    state: State,
    system: System,
    tol: float,
    band_factor: float,
    criterion: Criterion,
    packing_fraction_increment: float,
    increment_growth_factor: float,
    n_jamming_steps: int,
    verbose: bool,
    max_steps: int,
    force_tol: float,
    torque_tol: float | None,
    return_info: bool,
) -> JamResult | tuple[JamResult, JammingInfo]:
    if system.target_fn is not None:
        raise ValueError("jam_band requires a repulsive physical energy objective")
    tol_hi = band_factor * tol
    initial_packing_fraction = compute_packing_fraction(state, system)
    initial_increment = jnp.asarray(packing_fraction_increment, float)

    group_id = jax.pure_callback(
        _host_body_grouping,
        jax.ShapeDtypeStruct((state.N,), jnp.int32),  # type: ignore[no-untyped-call]
        state.clump_id,
        state.bond_id,
        vmap_method="sequential",
    )
    empty_info = MinimizeInfo(
        jnp.asarray(False),
        jnp.asarray(False),
        jnp.asarray(jnp.inf),
        jnp.asarray(jnp.inf),
        jnp.asarray(MAX_STEPS),
    )
    init_carry = (
        0,
        jnp.asarray(-1),  # running
        state,
        system,  # current trial
        state,
        system,  # last committed sub-threshold state
        initial_packing_fraction,  # current trial packing fraction
        initial_packing_fraction,  # lower-state packing fraction
        initial_increment,
        jnp.asarray(jnp.inf),  # last evaluated value
        empty_info,
        jnp.asarray(0, dtype=int),
    )

    def condition(carry: tuple[Any, ...]) -> jax.Array:
        iteration, status, *_ = carry
        return (iteration < n_jamming_steps) & (status == -1)

    def step(carry: tuple[Any, ...]) -> tuple[Any, ...]:
        (
            iteration,
            _,
            trial_state,
            trial_system,
            low_state,
            low_system,
            trial_phi,
            low_phi,
            increment,
            _,
            _,
            max_minimization_steps,
        ) = carry

        relaxation = trial_system.minimize(
            trial_state,
            trial_system,
            max_steps=max_steps,
            force_tol=force_tol,
            torque_tol=torque_tol,
        )
        evaluated_state, evaluated_system, n_steps, energy = relaxation
        value = _measure(criterion, evaluated_state, evaluated_system, energy, group_id)
        min_info = relaxation.info
        max_minimization_steps = jnp.maximum(max_minimization_steps, n_steps)

        valid = min_info.converged & jnp.isfinite(value) & (value >= 0.0)
        retryable_exhaustion = (
            (min_info.status == MAX_STEPS)
            & min_info.finite
            & jnp.isfinite(value)
            & (value >= 0.0)
            & (iteration > 0)
            & (trial_phi > low_phi)
        )
        below = valid & (value <= tol)
        accepted = valid & (value > tol) & (value <= tol_hi)
        overcompressed = valid & (value > tol_hi)
        initial_overcompressed = valid & (iteration == 0) & ~below
        status = jnp.select(
            [retryable_exhaustion, ~valid, initial_overcompressed, accepted],
            [-1, 2, 1, 0],
            default=-1,
        )

        new_low_state, new_low_system = jax.lax.cond(
            below,
            lambda: (evaluated_state, evaluated_system),
            lambda: (low_state, low_system),
        )
        new_low_phi = jnp.where(below, trial_phi, low_phi)
        grown_increment = jnp.minimum(
            initial_increment, increment * increment_growth_factor
        )
        new_increment = jnp.where(
            retryable_exhaustion | overcompressed,
            0.5 * increment,
            jnp.where(below, grown_increment, increment),
        )
        next_phi = new_low_phi + new_increment
        exhausted = (status == -1) & (next_phi == new_low_phi)
        status = jnp.where(
            exhausted,
            jnp.where(retryable_exhaustion, 2, 4),
            status,
        )
        done = (status != -1) | (iteration + 1 == n_jamming_steps)

        next_state, next_system = jax.lax.cond(
            done,
            lambda: (evaluated_state, evaluated_system),
            lambda: _scale_to_packing_fraction_grouped(
                new_low_state, new_low_system, next_phi, group_id
            ),
        )
        carry_phi = jnp.where(done, trial_phi, next_phi)

        if verbose:
            jax.debug.print(
                "Step {i}: phi={phi}, increment={inc}, "
                + criterion
                + "={value}, steps={n}",
                i=iteration + 1,
                phi=trial_phi,
                inc=increment,
                value=value,
                n=n_steps,
            )

        return (
            iteration + 1,
            status,
            next_state,
            next_system,
            new_low_state,
            new_low_system,
            carry_phi,
            new_low_phi,
            new_increment,
            value,
            min_info,
            max_minimization_steps,
        )

    final_carry = jax.lax.while_loop(condition, step, init_carry)
    (
        iterations,
        status,
        final_state,
        final_system,
        low_state,
        low_system,
        _,
        _,
        _,
        final_value,
        min_info,
        max_minimization_steps,
    ) = final_carry
    status = jnp.where(status == -1, 3, status)
    success = status == 0
    info = JammingInfo(
        success,
        status,
        jnp.asarray(iterations),
        min_info,
        max_minimization_steps,
    )
    result = JamResult(
        unjammed_state=low_state,
        unjammed_system=low_system,
        jammed_state=final_state,
        jammed_system=final_system,
        packing_fraction=jnp.where(
            success, compute_packing_fraction(final_state, final_system), jnp.nan
        ),
        value=jnp.where(success, final_value, jnp.nan),
        reason=_jam_reason(
            info,
            JamReason.TARGET_REACHED,
            measurement_finite=jnp.isfinite(final_value),
        ),
        info=info,
    )
    return (result, info) if return_info else result


jam_band.clear_cache = _jam_band.clear_cache  # type: ignore[attr-defined]
