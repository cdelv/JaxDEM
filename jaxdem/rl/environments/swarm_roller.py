# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Environment where multiple rolling agents cooperatively cover a set of objectives."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from dataclasses import dataclass
from functools import partial
from math import exp, isfinite

from ...material_matchmakers import MaterialMatchmaker
from ...materials import Material, MaterialTable
from ...state import State
from ...system import System
from ...utils import cross_lidar_2d, lidar_2d
from . import Environment
from ._swarm import (
    CAPTURE_PROFILES,
    DEFAULT_CAPTURE_PROFILE,
    coverage_shaping_reward,
    exact_any_target_potential,
    filter_objectives,
    shared_potential,
)
from .single_roller import frictional_wall_force


@jax.jit(static_argnames=("N",))
@partial(jax.named_call, name="swarm_roller._sample_objectives_3d")
def _sample_objectives_3d(
    key: ArrayLike, N: int, box: jax.Array, gap: float, rad: float
) -> jax.Array:
    r"""Sample *N* positions on a jittered X-Y grid at floor level (``z = rad``).

    Parameters
    ----------
    key : ArrayLike
        JAX random number generator key.
    N : int
        Number of points, static under JIT. Zero returns an empty array.
    box : jax.Array
        Horizontal side lengths, shape ``(2,)``.
    gap : float
        Requested minimum center separation in the horizontal plane.
    rad : float
        Particle radius and height assigned to every point.

    Returns
    -------
    jax.Array
        Positions of shape ``(N, 3)`` relative to the horizontal box origin.

    Notes
    -----
    Jitter leaves a margin of ``gap / 2`` inside sufficiently large cells.
    When a cell dimension is smaller than ``gap``, jitter is zero in that
    direction and the requested separation cannot be guaranteed.
    """
    if N == 0:
        return jnp.zeros((0, 3))
    i = jax.lax.iota(int, N)
    Lx, Ly = box[0], box[1]
    nx = jnp.ceil(jnp.sqrt(N * Lx / Ly)).astype(int)
    ny = jnp.ceil(N / nx).astype(int)
    ix, iy = jnp.mod(i, nx), i // nx
    dx, dy = Lx / nx, Ly / ny
    base = jnp.stack([(ix + 0.5) * dx, (iy + 0.5) * dy, jnp.full((N,), rad)], axis=1)
    # Jitter capped so each centre stays >= gap/2 inside its X-Y cell.
    noise = jax.random.uniform(key, (N, 3), minval=-1.0, maxval=1.0) * jnp.asarray(
        [jnp.maximum(0.0, dx / 2 - gap / 2), jnp.maximum(0.0, dy / 2 - gap / 2), 0.0]
    )
    return base + noise


def _sample_padding_ring_3d(
    key: ArrayLike, N: int, box: float, pad: float, gap: float, rad: float
) -> jax.Array:
    r"""Sample *N* points on jittered grids filling the padding ring around ``box``.

    Parameters
    ----------
    key : ArrayLike
        JAX random number generator key, split for the four strips.
    N : int
        Number of points. Zero returns an empty array.
    box : float
        Side length of the inner square containing objectives.
    pad : float
        Total additional horizontal side length. Each strip extends
        ``pad / 2`` beyond the inner square.
    gap : float
        Requested center separation passed to :func:`_sample_objectives_3d`.
    rad : float
        Particle radius and height assigned to each point.

    Returns
    -------
    jax.Array
        Positions of shape ``(N, 3)``, outside the inner square and inside
        its padded boundary, all with ``z = rad``.

    Notes
    -----
    Top and bottom strips include the corners; left and right strips cover
    only the inner square's height. Each strip receives ``N // 4`` points,
    with the remainder assigned to the right strip. Cell size limits the
    achievable separation as described in :func:`_sample_objectives_3d`.
    """
    if N == 0:
        return jnp.zeros((0, 3))
    t = pad / 2.0
    L = box + pad
    k1, k2, k3, k4 = jax.random.split(key, 4)
    n = N // 4
    n4 = N - 3 * n
    bottom = _sample_objectives_3d(k1, n, jnp.asarray([L, t]), gap, rad) + jnp.asarray(
        [-t, -t, 0.0]
    )
    top = _sample_objectives_3d(k2, n, jnp.asarray([L, t]), gap, rad) + jnp.asarray(
        [-t, box, 0.0]
    )
    left = _sample_objectives_3d(k3, n, jnp.asarray([t, box]), gap, rad) + jnp.asarray(
        [-t, 0.0, 0.0]
    )
    right = _sample_objectives_3d(
        k4, n4, jnp.asarray([t, box]), gap, rad
    ) + jnp.asarray([box, 0.0, 0.0])
    return jnp.concatenate([bottom, top, left, right], axis=0)


@Environment.register("swarmRoller")
@jax.tree_util.register_dataclass
@dataclass(slots=True)
class SwarmRoller(Environment):
    r"""Multi-agent coverage with torque-controlled rolling spheres.

    The default potential uses exact agent and target coordinates during training.
    Local observations keep their existing sensor filters.
    Each peer uses its own radius for a quartic claim.
    Each observer excludes its own claim.
    The largest peer claim sets the target vacancy.
    The observer takes the largest vacancy-weighted capture and search score across all targets.
    The domain supplies every displacement, including periodic images.
    The search has no sensor cutoff.
    The capture profile sets the radial capture function.
    The local kernel retains the historical LiDAR approximation.

    Rolling dynamics retain gravity, frictional floor contact, and torque smoothing.

    Notes
    -----
    The observation vector per agent is:

    ============================  =================
    Feature                       Size
    ============================  =================
    Planar velocity               ``2``
    Angular velocity              ``3``
    Normalized objective LiDAR     ``n_lidar_rays``
    Normalized agent/wall LiDAR    ``n_lidar_rays``
    ============================  =================

    With the default 12 angular bins, each observation has 29 entries.
    Velocities are not normalized. As in :class:`MultiRoller <jaxdem.rl.environments.multi_roller.MultiRoller>`, the 2-D LiDAR
    utility bins by azimuth but uses full center distances in three dimensions.
    All centers initially lie at the same height, so these are planar ranges.
    If particles lift off the floor, the bin-center occupancy estimate ignores
    relative elevation and becomes less accurate.

    With ``dt=0.002`` and ``skip_frames=49``, a policy action spans 50 physics
    steps (0.1 seconds). :func:`jaxdem.utils.advance_action <jaxdem.utils.environment.advance_action>` checkpoints once
    before these steps; reward is read before the next checkpoint or reset.
    Reset and unchanged states give zero default reward. Methods describe one
    environment; use ``jax.vmap`` for independent batches.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from jaxdem.rl import Environment
    >>> from jaxdem.utils import advance_action
    >>> env = Environment.create("swarmRoller")
    >>> env = env.reset(env, jax.random.key(0))
    >>> action = jnp.zeros((env.max_num_agents, env.action_space_size))
    >>> env, terminated, truncated = advance_action(env, action, skip_frames=49)
    >>> reward = env.reward(env)
    >>> observation = env.observation(env)
    """

    n_lidar_rays: int = jax.tree.static()
    """Number of angular bins for each LiDAR sensor."""

    num_objectives: int = jax.tree.static()
    """Number of objectives sampled per environment."""

    potential_kernel: str = jax.tree.static(default="exact")
    """Select exact geometry or the historical local LiDAR potential."""

    capture_profile: str = jax.tree.static(default=DEFAULT_CAPTURE_PROFILE)
    """Select the radial capture profile for the exact potential."""

    reward_mode: str = jax.tree.static(default="potential_difference")
    """Select a potential difference or the explicit coverage-shaping reward."""

    @classmethod
    @partial(jax.named_call, name="SwarmRoller.Create")
    def Create(
        cls,
        N: int = 64,
        num_objectives: int = 64,
        box_size: float = 20.0,
        box_padding: float = 10.0,
        max_steps: int = 10000,
        friction: float = 0.2,
        action_alpha: float = 0.22,
        lidar_range: float = 16.0,
        n_lidar_rays: int = 12,
        attraction_coeff: float = 0.1,
        attraction_constant: float = 0.01,
        attraction_quadratic: float = 0.02,
        attraction_decay: float = 1 / 3,
        sharing_range: float = 1.5,
        hide_occupied_objectives: bool = True,
        *,
        potential_kernel: str = "exact",
        capture_profile: str = DEFAULT_CAPTURE_PROFILE,
        reward_mode: str = "potential_difference",
        reward_gamma: float = exp(-0.001),
        shaping_scale: float = 0.1,
        team_weight: float = 0.5,
    ) -> SwarmRoller:
        r"""Create a swarm roller with shared objective value and filtered LiDAR.

        Parameters
        ----------
        N : int
            Number of agents.
        num_objectives : int
            Number of objectives sampled per environment.
        box_size : float
            Side length of the square domain that holds the objectives.
        box_padding : float
            Total extra domain side length in particle radii. The spawn ring
            extends by half this amount on each side of the objective box.
        max_steps : int
            Episode length in physics steps.
        friction : float
            Translational drag and angular damping coefficient, applied as
            ``-friction * vel`` and ``-friction * ang_vel``.
        action_alpha : float
            Fraction of the requested torque applied by the smoothing update
            each physics step, in ``[0, 1]``. Defaults to 0.22, as in
            :class:`MultiRoller <jaxdem.rl.environments.multi_roller.MultiRoller>`. One disables smoothing.
        lidar_range : float
            Maximum detection range :math:`L` for the LiDAR sensors.
        n_lidar_rays : int
            Number of angular LiDAR bins spanning :math:`[-\pi, \pi)`.
        attraction_coeff : float
            Nonnegative search weight, default 0.1. The local kernel sums approach values.
            Peer claims reduce both approach and settling values. Zero
            disables only the approach term.
        attraction_constant, attraction_quadratic : float
            Nonnegative coefficients :math:`c,b` of the attraction strength
            :math:`(c+b x^2)e^{-\lambda x}`, with :math:`x=d/\mathrm{rad}_i`.
        attraction_decay : float
            Positive exponential decay :math:`\lambda` in radius units.
        sharing_range : float
            Positive quartic claim scale in observing-agent radii. The default
            matches the settling scale, 1.5.
        hide_occupied_objectives : bool
            Enabled by default. Hide readings strictly below half the LiDAR
            range when a detected peer appears within one observing-agent
            radius of the objective. Preserve goals within the observer's radius.
            A hidden reading becomes zero; farther goals behind it are not
            revealed. Applies only to observations, never reward or checkpoints.
            Set to False to recover the unfiltered observation.

        potential_kernel : {"exact", "local"}
            The default exact potential uses all target coordinates during training.
            The local option retains the historical LiDAR potential.
        capture_profile : str
            Radial capture for the exact kernel. See ``CAPTURE_PROFILES``.
            The search uses ``lidar_range`` as a length without a cutoff.
            The exact kernel ignores legacy attraction-shape and sharing controls.
        reward_mode : {"potential_difference", "coverage_shaping"}
            Keep the default potential difference or select the study reward.
        reward_gamma, shaping_scale, team_weight : float
            Discount, shaping scale, and task mixing weight for coverage shaping.
            Defaults are exp(-0.001), 0.1, and 0.5.

        Returns
        -------
        SwarmRoller
            The constructed environment. Call :meth:`reset` before use.

        Raises
        ------
        ValueError
            If an attraction coefficient is nonfinite or negative, or
            ``attraction_decay`` or ``sharing_range`` is nonfinite or nonpositive;
            or ``action_alpha`` is outside ``[0, 1]``.

        Notes
        -----
        Construction allocates placeholder agent and objective arrays. Reset
        samples the geometry and initializes the physical system and reward
        baseline. ``N``, ``num_objectives``, and ``n_lidar_rays`` determine
        array shapes. The remaining controls are stored in ``env_params``
        as JAX arrays.
        """
        if not 0.0 <= action_alpha <= 1.0:
            raise ValueError("action_alpha must be in [0, 1]")
        if potential_kernel not in ("exact", "local"):
            raise ValueError("potential_kernel must be 'exact' or 'local'")
        if capture_profile not in CAPTURE_PROFILES:
            raise ValueError(f"Unknown capture_profile: {capture_profile}")
        if reward_mode not in ("potential_difference", "coverage_shaping"):
            raise ValueError("Unknown reward_mode")
        if not isfinite(reward_gamma) or not 0 < reward_gamma <= 1:
            raise ValueError("reward_gamma must be finite and in (0, 1]")
        if not isfinite(shaping_scale) or shaping_scale < 0:
            raise ValueError("shaping_scale must be finite and nonnegative")
        if not isfinite(team_weight) or not 0 <= team_weight <= 1:
            raise ValueError("team_weight must be finite and in [0, 1]")
        if not isfinite(attraction_coeff) or attraction_coeff < 0:
            raise ValueError("attraction_coeff must be finite and nonnegative")
        for name, value in (
            ("attraction_constant", attraction_constant),
            ("attraction_quadratic", attraction_quadratic),
        ):
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name, value in (
            ("attraction_decay", attraction_decay),
            ("sharing_range", sharing_range),
        ):
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        dim = 3
        n_obj = int(num_objectives)
        state = State.create(pos=jnp.zeros((int(N), dim)), only_spheres=True)
        env_params = {
            "objective": jnp.zeros((n_obj, dim)),
            "box_size": jnp.asarray(box_size, dtype=float),
            "box_padding": jnp.asarray(box_padding, dtype=float),
            "max_steps": jnp.asarray(max_steps, dtype=int),
            "friction": jnp.asarray(friction, dtype=float),
            "action_alpha": jnp.asarray(action_alpha, dtype=float),
            "applied_action": jnp.zeros_like(state.torque),
            "lidar_range": jnp.asarray(lidar_range, dtype=float),
            "attraction_coeff": jnp.asarray(attraction_coeff, dtype=float),
            "attraction_constant": jnp.asarray(attraction_constant, dtype=float),
            "attraction_quadratic": jnp.asarray(attraction_quadratic, dtype=float),
            "attraction_decay": jnp.asarray(attraction_decay, dtype=float),
            "sharing_range": jnp.asarray(sharing_range, dtype=float),
            "hide_occupied_objectives": jnp.asarray(
                hide_occupied_objectives, dtype=bool
            ),
            "prev_potential": jnp.zeros(int(N)),
        }
        if reward_mode == "coverage_shaping":
            env_params.update(
                reward_gamma=jnp.asarray(reward_gamma),
                shaping_scale=jnp.asarray(shaping_scale),
                team_weight=jnp.asarray(team_weight),
                reward_step_count=jnp.asarray(0, jnp.int32),
            )
        return cls(
            state=state,
            system=System.create(state.shape),
            env_params=env_params,
            n_lidar_rays=int(n_lidar_rays),
            num_objectives=n_obj,
            potential_kernel=potential_kernel,
            capture_profile=capture_profile,
            reward_mode=reward_mode,
        )

    @staticmethod
    @jax.jit
    @partial(jax.named_call, name="SwarmRoller.reset")
    def reset(env: SwarmRoller, key: ArrayLike) -> Environment:
        """Sample floor-level agents and objectives and initialize rolling physics.

        Parameters
        ----------
        env : SwarmRoller
            Environment retaining its configured geometry, sensor, actuator,
            and shared-reward parameters.
        key : ArrayLike
            JAX random number generator key, split for agents and objectives.

        Returns
        -------
        Environment
            Initialized environment with zero velocities and applied torque,
            restarted step count, and the initial potential checkpointed.
            Reward is initially zero.

        Notes
        -----
        Agents have unit radius and mass. Objectives and agents start at
        ``z=1``. The jittered grid requests center spacing 2.05; undersized
        cells cannot guarantee that separation. The domain's horizontal side
        length is ``box_size + box_padding``; its lower vertical boundary is
        ``-1``, allowing floor contact before boundary reflection.
        Reset installs gravity ``(0, 0, -1)``, the same frictional floor force
        as MultiRoller, elastic spring particle contacts, and a naive collider.
        The physics time step is 0.002. Objective coordinates of shape
        ``(num_objectives, 3)`` are stored in ``env_params["objective"]``.
        """
        key_pos, key_obj = jax.random.split(key)
        N, rad = env.max_num_agents, 1.0
        gap = 2.05 * rad
        box_s = env.env_params["box_size"]
        box = box_s * jnp.ones(2)
        box3 = box_s * jnp.ones(env.state.dim)
        padding = env.env_params["box_padding"] * rad

        env.env_params["objective"] = _sample_objectives_3d(
            key_obj, env.num_objectives, box, gap, rad
        )
        pos = _sample_padding_ring_3d(key_pos, int(N), box_s, padding, gap, rad)
        env.state = State.create(
            pos=pos, rad=rad * jnp.ones(N), mass=jnp.ones(N), only_spheres=True
        )

        matcher = MaterialMatchmaker.create("harmonic")
        mat_table = MaterialTable.from_materials(
            [
                Material.create(
                    "elastic",
                    density=1.0 / (4.0 / 3.0 * jnp.pi),
                    young=2e5,
                    poisson=0.3,
                )
            ],
            matcher=matcher,
        )
        env.system = System.create(
            env.state.shape,
            dt=2e-3,
            domain_type="reflectsphere",
            domain_kw={
                "box_size": box3 + padding,
                "anchor": jnp.array([-padding / 2, -padding / 2, -rad]),
            },
            force_manager_kw={
                "gravity": [0.0, 0.0, -1.0],
                "force_functions": (frictional_wall_force,),
            },
            mat_table=mat_table,
            force_model_type="spring",
            collider_type="naive",
        )
        env.state, env.system = System.initialize(env.state, env.system)

        env.env_params["applied_action"] = jnp.zeros_like(env.state.torque)
        return SwarmRoller.checkpoint(
            env, jnp.zeros((N, env.action_space_size), dtype=env.state.pos.dtype)
        )

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="SwarmRoller._sense")
    def _sense(env: SwarmRoller) -> tuple[jax.Array, jax.Array, jax.Array]:
        r"""Read raw agent/wall and objective LiDAR from the live state.

        Parameters
        ----------
        env : SwarmRoller
            Environment supplying positions, objectives, domain, and sensor
            configuration. No sensor cache or checkpoint is modified.

        Returns
        -------
        lidar : jax.Array
            Agent/wall proximity, shape ``(N, n_lidar_rays)``. Each bin keeps
            its nearest return; walls can hide peers in the same bin.
        lidar_obj : jax.Array
            Objective proximity, shape ``(N, n_lidar_rays)``. These readings
            are unfiltered, including objectives covered by other agents.
        ids : jax.Array
            Agent/wall return IDs, shape ``(N, n_lidar_rays)``. Valid peer
            returns use indices into the current particle array. Walls use
            ``-1``; empty bins use the observer's own index. Occupancy tests
            exclude self, negative IDs, and zero-proximity readings.

        Notes
        -----
        Proximity is :math:`\ell=\max(0,L-d)`, where :math:`L` is the sensor
        range and :math:`d` is center distance for agents and objectives.
        Empty bins return zero. Recover distance as :math:`d=L-\ell` only
        for a valid detection; a zero reading does not prove a target exists
        at distance :math:`L`. Observation normalization is applied later.
        """
        objective = env.env_params["objective"]
        lr = env.env_params["lidar_range"]

        _, _, lidar, ids, _ = lidar_2d(
            env.state, env.system, lr, env.n_lidar_rays, sense_edges=True
        )
        lidar_obj, _, _ = cross_lidar_2d(
            env.state.pos, objective, env.system, lr, env.n_lidar_rays
        )
        return lidar, lidar_obj, ids

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="SwarmRoller._potential")
    def _potential(env: SwarmRoller) -> jax.Array:
        r"""Read the configured potential without changing its checkpoint.

        The exact kernel uses full domain geometry and each peer's radius.
        The local kernel uses raw LiDAR before the observation filter.
        No objectives gives a zero vector with one entry per agent.
        """
        if env.num_objectives == 0:
            return jnp.zeros_like(env.state.rad)
        if env.potential_kernel == "exact":
            return exact_any_target_potential(env)
        peers, objectives, peer_ids = SwarmRoller._sense(env)
        return shared_potential(objectives, peers, peer_ids, env)

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="SwarmRoller.checkpoint")
    def checkpoint(env: SwarmRoller, action: jax.Array) -> Environment:
        r"""Save the configured potential at the start of a policy action.

        Physics steps preserve this potential through all skipped frames.
        The baseline is independent of ``action``. Read reward before the
        next checkpoint or reset replaces it. Unchanged states give zero default reward.

        Parameters
        ----------
        env : SwarmRoller
            Environment immediately before the next policy action.
        action : jax.Array
            Per-agent torque requests, normally shape ``(N, 3)``. Accepted
            for the environment checkpoint interface; its value is unused.

        Returns
        -------
        Environment
            Environment with ``env_params["prev_potential"]`` replaced by
            the current per-agent potential of shape ``(N,)``. Physical state
            and observations are not advanced. The immediately preceding
            applied torque is preserved independently.
        """
        env.env_params["prev_potential"] = SwarmRoller._potential(env)
        if env.reward_mode == "coverage_shaping":
            env.env_params["reward_step_count"] = env.system.step_count
        return env

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="SwarmRoller.step")
    def step(env: SwarmRoller, action: jax.Array) -> Environment:
        """Smooth the requested torque, then advance physics with damping.

        ``applied_action`` follows each accepted physics step. ``prev_potential``
        remains fixed until the next checkpoint or reset.

        Parameters
        ----------
        env : Environment
            The current environment.
        action : jax.Array
            The per-agent torque vectors.

        Returns
        -------
        Environment
            The updated environment state.

        """
        reshaped_action = action.reshape(env.max_num_agents, *env.action_space_shape)
        alpha = env.env_params["action_alpha"]
        applied_action = (
            alpha * reshaped_action + (1 - alpha) * env.env_params["applied_action"]
        )
        env.env_params["applied_action"] = applied_action
        torque = applied_action - env.env_params["friction"] * env.state.ang_vel
        force = -env.env_params["friction"] * env.state.vel
        env.system = env.system.force_manager.add_force(env.state, env.system, force)
        env.system = env.system.force_manager.add_torque(env.state, env.system, torque)

        env.state, env.system = env.system.step(env.state, env.system)
        return env

    @staticmethod
    @jax.jit
    @partial(jax.named_call, name="SwarmRoller.observation")
    def observation(env: SwarmRoller) -> jax.Array:
        r"""Return planar velocity, angular velocity, and filtered local LiDAR.

        Parameters
        ----------
        env : SwarmRoller
            Environment whose current state is observed. Checkpointed
            potentials are not used to construct the observation.

        Returns
        -------
        jax.Array
            Shape ``(N, 5 + 2 * n_lidar_rays)``. Each row concatenates planar
            velocity (two components), angular velocity (three components),
            normalized objective bins, then normalized agent/wall bins.
            Velocities are in simulation units; LiDAR channels lie in ``[0, 1]``.
            This matches :class:`SwarmNavigator <jaxdem.rl.environments.swarm_navigator.SwarmNavigator>` sensor semantics and
            :class:`MultiRoller <jaxdem.rl.environments.multi_roller.MultiRoller>` velocity channels.

        Notes
        -----
        A valid raw LiDAR return is normalized as
        :math:`p_k=\max(0,1-d_k/L)`. Empty and masked bins are zero.
        ``hide_occupied_objectives=False`` returns unfiltered goal readings.
        Only LiDAR channels are normalized. With filtering enabled, hide
        objective bin :math:`k` when

        .. math::

           a_i < d_{ik} < L/2,\qquad
           \min_{q\in Q_i}\widehat\delta_{ikq}\le a_i,

        where :math:`a_i` is the observing radius, :math:`L` the LiDAR range,
        and :math:`Q_i` the valid detected peers, excluding walls and self.
        Bin-center directions give the approximate separation

        .. math::

           \widehat\delta_{ikq}^2=\max\!\left(
           d_{ik}^2+d_{iq}^2-2d_{ik}d_{iq}\cos(\theta_k-\theta_q),0\right).

        Every objective bin is compared with every peer bin. Own goals within
        one radius and readings at or beyond half range remain visible.
        Hidden readings become zero without revealing occluded goals.
        Observation filters do not change the exact training coordinates.
        The local potential option reads raw scans.
        Angular quantization and hidden peers can cause occupancy errors;
        this observation filter is not an exact global coverage test.

        The half-range mask and own-goal exception are local observation rules.
        Their effect on a policy needs separate evaluation.
        """
        lidar, lidar_obj, peer_ids = SwarmRoller._sense(env)
        lr = env.env_params["lidar_range"]
        lidar_obj = filter_objectives(lidar_obj, lidar, peer_ids, env)
        return jnp.concatenate(
            [
                env.state.vel[..., :2],
                env.state.ang_vel,
                lidar_obj / lr,
                lidar / lr,
            ],
            axis=-1,
        )

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="SwarmRoller.reward")
    def reward(env: SwarmRoller) -> jax.Array:
        r"""Read the configured reward at the action endpoint.

        The default reward is the endpoint potential minus the action-start potential.
        The explicit coverage-shaping mode adds a task reward and discounted potential shaping.
        The task combines distinct matching coverage and local capture credit with equal default weights.
        True termination sets the endpoint potential to zero.
        Time-limit truncation retains the endpoint potential for bootstrapping.
        No accepted physics step gives zero reward in coverage-shaping mode.
        Read reward before the next checkpoint or reset.
        The default reward and the study reward are different contracts.

        The coverage-shaping defaults are gamma=exp(-0.001), shaping_scale=0.1,
        and team_weight=0.5. Its task term uses maximum matching across targets.
        Local credit divides each covered edge by its row and column degrees.
        These training values do not change the local policy observations.
        """
        potential = SwarmRoller._potential(env)
        if env.reward_mode == "coverage_shaping":
            return coverage_shaping_reward(env, potential)
        return potential - env.env_params["prev_potential"]

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="SwarmRoller.truncated")
    def truncated(env: SwarmRoller) -> jax.Array:
        """Return whether the environment has reached its physics-step limit.

        Parameters
        ----------
        env : SwarmRoller
            Current environment supplying ``system.step_count`` and
            ``env_params["max_steps"]``.

        Returns
        -------
        jax.Array
            Scalar boolean, true when ``step_count >= max_steps``. The limit
            counts physics steps, including skipped frames, not policy actions.
            This method does not test coverage or reset the environment.
        """
        return jnp.asarray(env.system.step_count >= env.env_params["max_steps"])

    @property
    def action_space_size(self) -> int:
        """Flattened action size per agent.

        Returns
        -------
        int
            Three torque components. :meth:`step` normally receives shape
            ``(max_num_agents, 3)``.
        """
        return 3

    @property
    def action_space_shape(self) -> tuple[int]:
        """Unflattened shape of one agent's torque request.

        Returns
        -------
        tuple[int]
            ``(3,)``, used to reshape per-agent torque vectors in :meth:`step`.
        """
        return (3,)

    @property
    def observation_space_size(self) -> int:
        """Flattened observation size per agent.

        Returns
        -------
        int
            ``5 + 2 * n_lidar_rays`` (29 by default). :meth:`observation`
            returns shape ``(max_num_agents, observation_space_size)``.
            Filtering does not change sensor sizes or channel order.
        """
        return 5 + 2 * self.n_lidar_rays


__all__ = ["SwarmRoller"]
