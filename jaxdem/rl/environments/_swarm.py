# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Shared coverage potentials and local observation filters for swarm tasks."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from functools import partial
from typing import Any

from ...utils.environment import _bin_azimuth, _bin_min_dist_and_idx, _bin_spherical
from ...utils.linalg import norm, norm2


CAPTURE_PROFILES = ("gaussian", "octic", "min8", "smooth", "min4", "long_tail", "quartic")
DEFAULT_CAPTURE_PROFILE = "smooth"


def capture_value(squared_radius: jax.Array, profile: str) -> jax.Array:
    """Evaluate a radial capture profile with squared distance in radius units."""
    s = squared_radius
    if profile == "gaussian":
        exponent = s
    elif profile == "quartic":
        exponent = s**2
    elif profile == "octic":
        exponent = s**4
    elif profile == "min8":
        exponent = jnp.minimum(s**4, s)
    elif profile == "smooth":
        exponent = s**4 / (1 - s + s**3)
    elif profile == "min4":
        exponent = jnp.minimum(s**2, s)
    elif profile == "long_tail":
        exponent = jnp.minimum(s**4, s / 2)
    else:
        raise ValueError(f"Unknown capture_profile: {profile}")
    return jnp.exp(-exponent)


@partial(jax.jit, static_argnames=("capture_profile",))
def exact_any_target_score(
    distance: jax.Array,
    radii: jax.Array,
    *,
    capture_profile: str = DEFAULT_CAPTURE_PROFILE,
    search_range: float | jax.Array = 16.0,
    search_weight: float | jax.Array = 0.1,
) -> jax.Array:
    r"""Return exact leave-one-out target scores, without a sensor cutoff.

    ``distance`` has shape ``(agents, objectives)``. Each peer claims a target
    with ``exp(-(distance / its_radius)**4)``. A robot excludes its own claim.
    Its score is the best vacancy times capture-plus-search value. Policy
    observations do not enter this privileged training potential.
    """
    if distance.shape[1] == 0:
        return jnp.zeros_like(radii)
    s = (distance / radii[:, None]) ** 2
    claims = jnp.exp(-(s**2))
    if distance.shape[0] > 1:
        # Top-2 via two reductions avoids a full segmented radix sort on GPU.
        top1_idx = jnp.argmax(claims, axis=0)
        top1_val = jnp.take_along_axis(claims, top1_idx[None, :], axis=0)[0]
        is_top1 = jnp.arange(distance.shape[0])[:, None] == top1_idx[None, :]
        top2_val = jnp.max(jnp.where(is_top1, -jnp.inf, claims), axis=0)
        other = jnp.where(is_top1, top2_val[None, :], top1_val[None, :])
    else:
        other = jnp.zeros_like(claims)
    return jnp.max(
        (1 - other)
        * (capture_value(s, capture_profile)
           + search_weight * jnp.exp(-distance / search_range)),
        axis=1,
    )


def exact_objective_distances(env: Any) -> jax.Array:
    """Use the domain geometry for every agent-to-objective displacement."""
    delta = env.system.domain.displacement(
        env.env_params["objective"][None, :, :],
        env.state.pos[:, None, :],
        env.system,
    )
    return norm(delta)


def exact_any_target_potential(env: Any) -> jax.Array:
    """Read the complete potential independently of the local sensor filter."""
    return exact_any_target_score(
        exact_objective_distances(env),
        env.state.rad,
        capture_profile=env.capture_profile,
        search_range=env.env_params["lidar_range"],
        search_weight=env.env_params["attraction_coeff"],
    )


@jax.jit
def distinct_matching_count(edges: jax.Array) -> jax.Array:
    """Count a maximum bipartite matching with bounded augmenting searches."""
    nr, nt = edges.shape
    if nr == 0 or nt == 0:
        return jnp.asarray(0, jnp.int32)
    owners = jnp.full((nt,), -1, jnp.int32)
    assigned = jnp.full((nr,), -1, jnp.int32)

    def add(
        root: jax.Array, matching: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        owner, assigned = matching
        frontier = jnp.arange(nr) == root
        initial = (frontier, frontier, jnp.zeros(nt, bool),
                   jnp.full(nt, -1, jnp.int32), jnp.asarray(-1, jnp.int32),
                   jnp.asarray(0, jnp.int32))

        def search(
            state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            front, seen_r, seen_t, parent, _, depth = state
            links = edges & front[:, None] & ~seen_t[None, :]
            reached = links.any(0)
            parent = jnp.where(reached, jnp.argmax(links, axis=0).astype(jnp.int32), parent)
            free = reached & (owner < 0)
            found = jnp.where(free.any(), jnp.argmax(free), -1).astype(jnp.int32)
            next_r = (reached[:, None]
                      & (owner[:, None] == jnp.arange(nr)[None, :])).any(0)
            front = next_r & ~seen_r
            return front, seen_r | front, seen_t | reached, parent, found, depth + 1

        _, _, _, parent, found, _ = jax.lax.while_loop(
            lambda state: (state[4] < 0) & state[0].any() & (state[5] < nr),
            search, initial,
        )

        def augment(
            state: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            site, owner, assigned, count = state
            robot = parent[site]
            previous = assigned[robot]
            return previous, owner.at[site].set(robot), assigned.at[robot].set(site), count + 1

        _, owner, assigned, _ = jax.lax.while_loop(
            lambda state: (state[0] >= 0) & (state[3] < nr), augment,
            (found, owner, assigned, jnp.asarray(0, jnp.int32)),
        )
        return owner, assigned

    owners, _ = jax.lax.fori_loop(0, nr, add, (owners, assigned))
    return (owners >= 0).sum()


def coverage_shaping_reward(
    env: Any, potential: jax.Array, *, terminated: jax.Array | bool | None = None
) -> jax.Array:
    r"""Add the study task reward and discount-correct potential shaping.

    True termination sets endpoint potential to zero. Time-limit truncation
    retains it for bootstrapping. No accepted physics step gives zero reward.
    This option differs from the native default potential-difference reward.
    """
    distances = exact_objective_distances(env)
    if distances.shape[1] == 0:
        return jnp.zeros_like(env.state.rad)
    edges = distances <= env.state.rad[:, None]
    coverage = distinct_matching_count(edges) / distances.shape[1]
    row_degree = jnp.maximum(1, edges.sum(axis=1))
    column_degree = jnp.maximum(1, edges.sum(axis=0))
    credit = (edges / (row_degree[:, None] * column_degree[None, :])).sum(axis=1)
    gamma = env.env_params["reward_gamma"]
    weight = env.env_params["team_weight"]
    task = weight * coverage + (1 - weight) * credit
    if terminated is None:
        base_cls = getattr(env.__class__, "_base_env_cls", env.__class__)
        terminated = base_cls.terminated(env)
    endpoint = jnp.where(terminated, 0.0, potential)
    value = ((1 - gamma) * task + env.env_params["shaping_scale"]
             * (gamma * endpoint - env.env_params["prev_potential"]))
    started = env.system.step_count > env.env_params["reward_step_count"]
    return jnp.where(started, value, 0.0)


def bin_directions(n_azimuth: int, n_elevation: int | None = None) -> jax.Array:
    """Return LiDAR bin-center directions, flattened azimuth then elevation."""
    azimuth = -jnp.pi + (jnp.arange(n_azimuth) + 0.5) * (2 * jnp.pi / n_azimuth)
    if n_elevation is None:
        return jnp.stack([jnp.cos(azimuth), jnp.sin(azimuth)], axis=-1)
    elevation = -jnp.pi / 2 + (jnp.arange(n_elevation) + 0.5) * (jnp.pi / n_elevation)
    azimuth, elevation = jnp.meshgrid(azimuth, elevation, indexing="ij")
    return jnp.stack(
        [
            jnp.cos(elevation) * jnp.cos(azimuth),
            jnp.cos(elevation) * jnp.sin(azimuth),
            jnp.sin(elevation),
        ],
        axis=-1,
    ).reshape(-1, 3)


def _peer_geometry(
    lidar_obj: jax.Array,
    lidar: jax.Array,
    peer_ids: jax.Array,
    env: Any,
    n_elevation: int | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    if n_elevation is None:
        # A common bin-center offset cancels in 2-D. Keep the original
        # angular-difference calculation for existing swarm environments.
        angle = jnp.arange(env.n_lidar_rays) * (2 * jnp.pi / env.n_lidar_rays)
        cosine = jnp.cos(angle[:, None] - angle[None, :])
    else:
        directions = bin_directions(env.n_lidar_rays, n_elevation)
        cosine = jnp.clip(directions @ directions.T, -1.0, 1.0)
        cosine = jnp.where(jnp.eye(cosine.shape[0], dtype=bool), 1.0, cosine)
    distance = env.env_params["lidar_range"] - lidar_obj
    peer_distance = env.env_params["lidar_range"] - lidar
    separation_sq = jnp.maximum(
        distance[:, :, None] ** 2
        + peer_distance[:, None, :] ** 2
        - 2 * distance[:, :, None] * peer_distance[:, None, :] * cosine,
        0.0,
    )
    valid_peer = (
        (lidar > 0)
        & (peer_ids >= 0)
        & (peer_ids < env.max_num_agents)
        & (peer_ids != jnp.arange(env.max_num_agents)[:, None])
    )
    return distance, separation_sq, valid_peer


def shared_potential(
    lidar_obj: jax.Array,
    lidar: jax.Array,
    peer_ids: jax.Array,
    env: Any,
    *,
    n_elevation: int | None = None,
    approach_kernel: str = "legacy",
) -> jax.Array:
    """Evaluate shared settling and approach value from unfiltered live scans.

    Only valid peer returns can claim objectives; walls, self and empty bins
    contribute nothing. The environment is read without changing its history.
    ``cosine`` changes only the broad approach term to a raised cosine at the
    sensor range; ``legacy`` retains the original attraction arithmetic.
    """
    distance, separation_sq, valid_peer = _peer_geometry(
        lidar_obj, lidar, peer_ids, env, n_elevation
    )
    valid_objective = lidar_obj > 0
    radii = env.state.rad[:, None]
    scale = env.env_params["sharing_range"] * radii[:, :, None]
    claims = jnp.where(
        valid_peer[:, None, :],
        jnp.exp(-((separation_sq / scale**2) ** 2)),
        0.0,
    ).sum(axis=-1)
    weight = 1 / (1 + claims)
    settling = jnp.exp(-((distance / (1.5 * radii)) ** 4))
    local = jnp.where(valid_objective, weight * settling, 0.0).max(axis=-1)
    if approach_kernel == "cosine":
        attraction = 0.5 * (
            1 + jnp.cos(jnp.pi * distance / env.env_params["lidar_range"])
        )
    elif approach_kernel == "legacy":
        x = distance / radii
        decay = env.env_params["attraction_decay"]
        attraction = jnp.exp(-decay * x) * (
            env.env_params["attraction_constant"] / decay
            + env.env_params["attraction_quadratic"]
            * (x**2 / decay + 2 * x / decay**2 + 2 / decay**3)
        )
    else:
        raise ValueError("approach_kernel must be 'legacy' or 'cosine'")
    return local + env.env_params["attraction_coeff"] * jnp.where(
        valid_objective, weight * attraction, 0.0
    ).sum(axis=-1)


def filter_objectives(
    lidar_obj: jax.Array,
    lidar: jax.Array,
    peer_ids: jax.Array,
    env: Any,
    *,
    n_elevation: int | None = None,
) -> jax.Array:
    """Hide locally occupied goals below half range, preserving own goals.

    ``occupancy_radius_scale`` widens the peer-to-goal tolerance only; it
    defaults to one radius for environments without that parameter.
    """
    distance, separation_sq, valid_peer = _peer_geometry(
        lidar_obj, lidar, peer_ids, env, n_elevation
    )
    radii = env.state.rad[:, None]
    occupancy_radii = env.env_params.get("occupancy_radius_scale", 1.0) * radii
    occupied = jnp.any(
        valid_peer[:, None, :] & (separation_sq <= occupancy_radii[:, :, None] ** 2),
        axis=-1,
    )
    hide = (
        env.env_params["hide_occupied_objectives"]
        & (lidar_obj > 0)
        & (distance < env.env_params["lidar_range"] / 2)
        & (distance > radii)
        & occupied
    )
    return jnp.where(hide, 0.0, lidar_obj)


def vacant_objective_lidar(env: Any) -> jax.Array:
    """Read local vacant goals, removing occupied goals before bin reduction.

    For each observer, only goals and peers strictly inside its sensor range
    participate. A visible peer occupies a goal when its center is within its
    own radius; goals already covered by the observer are always preserved.
    This requires all local goal/peer detections before angular-bin reduction,
    so an occupied near goal can reveal a farther vacant goal in the same bin.
    The output is proximity in the original objective LiDAR bins, in 2-D/3-D.
    Domain geometry selects the images for visibility and goal occupancy.
    """
    bins = env.n_lidar_rays * (env.n_lidar_elevation if env.state.dim == 3 else 1)
    if env.num_objectives == 0:
        return jnp.zeros((env.max_num_agents, bins))
    displacement = env.system.domain.displacement(
        env.env_params["objective"][None, :, :],
        env.state.pos[:, None, :],
        env.system,
    )
    distance_sq = norm2(displacement)
    lr = env.env_params["lidar_range"]
    peer_distance_sq = norm2(
        env.system.domain.displacement(
            env.state.pos[:, None, :], env.state.pos[None, :, :], env.system
        )
    )
    visible_peers = (peer_distance_sq < lr**2) & ~jnp.eye(
        env.max_num_agents, dtype=bool
    )
    peer_occupies_goal = distance_sq <= env.state.rad[:, None] ** 2
    occupied = (
        visible_peers.astype(jnp.int32) @ peer_occupies_goal.astype(jnp.int32)
    ) > 0
    keep = (distance_sq < lr**2) & (peer_occupies_goal | ~occupied)
    if env.state.dim == 3:
        bin_indices = _bin_spherical(
            displacement, env.n_lidar_rays, env.n_lidar_elevation
        )
    else:
        bin_indices = _bin_azimuth(displacement, env.n_lidar_rays)
    nearest_sq, _ = _bin_min_dist_and_idx(
        jnp.where(keep, distance_sq, jnp.inf), bin_indices, bins
    )
    return jnp.maximum(0, lr - jnp.sqrt(nearest_sq))
