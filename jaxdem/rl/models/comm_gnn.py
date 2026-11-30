# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Temporal recurrent + spatial graph-attention communication RL model."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
import math
from typing import Any

import distrax  # type: ignore[import-untyped]
from flax import nnx

from ..action_spaces import ActionSpace
from . import Model
from .mingru import _g, _highway, _linear_recurrence, _mingru_seq_layer


@jax.tree_util.register_dataclass
@dataclass(slots=True)
class CommGraph:
    """Sparse top-k spatial communication graph for one step or trajectory.

    Attributes
    ----------
    neighbor_idx : jax.Array
        Integer sender indices in ``[0, A)``, shape ``(..., A, K)``.
    edge_rel : jax.Array
        Relative displacement vector ``pos[sender] - pos[receiver]`` respecting
        domain boundary conditions, shape ``(..., A, K, dim)``. Invalid slots
        are zeroed.
    neighbor_mask : jax.Array
        Boolean validity mask, shape ``(..., A, K)``. ``True`` only for active
        non-self neighbors within ``comm_range``.
    """

    neighbor_idx: jax.Array
    edge_rel: jax.Array
    neighbor_mask: jax.Array


def _empty_comm_graph(
    leading_shape: tuple[int, ...], spatial_dim: int, dtype: Any
) -> CommGraph:
    """Return an empty ``K=0`` communication graph (no neighbors in sight)."""
    return CommGraph(
        neighbor_idx=jnp.zeros((*leading_shape, 0), dtype=jnp.int32),
        edge_rel=jnp.zeros((*leading_shape, 0, spatial_dim), dtype=dtype),
        neighbor_mask=jnp.zeros((*leading_shape, 0), dtype=bool),
    )


def _single_comm_graph(
    pos: jax.Array,
    agent_mask: jax.Array | None,
    *,
    top_k: int,
    comm_range: float,
    displacement_fn: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
) -> CommGraph:
    """Build a top-k nearest-neighbor graph for one environment ``(A, dim)``."""
    num_agents, spatial_dim = pos.shape
    k_eff = min(int(top_k), max(num_agents - 1, 0))
    if k_eff == 0:
        return _empty_comm_graph((num_agents,), spatial_dim, pos.dtype)

    if displacement_fn is None:
        rel = pos[None, :, :] - pos[:, None, :]
    else:
        rel = displacement_fn(pos[None, :, :], pos[:, None, :])

    dist2 = jnp.sum(rel * rel, axis=-1)
    valid = ~jnp.eye(num_agents, dtype=bool)
    if agent_mask is not None:
        valid = valid & agent_mask[:, None] & agent_mask[None, :]
    if math.isfinite(comm_range):
        r2 = jnp.asarray(comm_range * comm_range, dtype=dist2.dtype)
        valid = valid & (dist2 <= r2)

    if k_eff <= 16:
        # Iterative argmin avoids XLA's slow segmented radix sort in lax.top_k
        # on GPU (~50x faster for small k).
        cur = jnp.where(valid, dist2, jnp.inf)
        rows = jnp.arange(num_agents)
        idxs: list[jax.Array] = []
        masks: list[jax.Array] = []
        for _ in range(k_eff):
            idx = jnp.argmin(cur, axis=-1)
            val = cur[rows, idx]
            idxs.append(idx)
            masks.append(jnp.isfinite(val))
            cur = cur.at[rows, idx].set(jnp.inf)
        nbr_idx = jnp.stack(idxs, axis=-1).astype(jnp.int32)
        nbr_mask = jnp.stack(masks, axis=-1)
    else:
        neg_dist2 = jnp.where(valid, -dist2, -jnp.inf)
        top_neg_dist2, top_idx = jax.lax.top_k(neg_dist2, k_eff)
        nbr_idx = top_idx.astype(jnp.int32)
        nbr_mask = jnp.isfinite(top_neg_dist2)

    edge_rel = jnp.take_along_axis(rel, nbr_idx[..., None], axis=1)
    edge_rel = jnp.where(nbr_mask[..., None], edge_rel, 0.0)
    return CommGraph(
        neighbor_idx=nbr_idx,
        edge_rel=edge_rel,
        neighbor_mask=nbr_mask,
    )


def build_comm_graph(
    pos: jax.Array,
    agent_mask: jax.Array | None = None,
    *,
    top_k: int = 8,
    comm_range: float = 10.0,
) -> CommGraph:
    """Build top-k nearest-neighbor communication graphs from Euclidean positions.

    Supports unbatched ``(A, dim)`` or arbitrarily batched ``(..., A, dim)``
    positions. Works for any number of agents ``A >= 1`` and handles agents
    with zero neighbors inside ``comm_range``.
    """
    if pos.ndim < 2:
        raise ValueError(f"Expected pos with shape (..., A, dim), got {pos.shape}")
    lead = pos.shape[:-2]
    num_agents, spatial_dim = pos.shape[-2], pos.shape[-1]
    if not lead:
        return _single_comm_graph(pos, agent_mask, top_k=top_k, comm_range=comm_range)

    flat_n = math.prod(lead)
    flat_pos = pos.reshape(flat_n, num_agents, spatial_dim)
    flat_mask = None if agent_mask is None else agent_mask.reshape(flat_n, num_agents)
    fn = partial(
        _single_comm_graph, top_k=top_k, comm_range=comm_range, displacement_fn=None
    )
    if flat_mask is None:
        flat_graph = jax.vmap(lambda p: fn(p, None))(flat_pos)
    else:
        flat_graph = jax.vmap(fn)(flat_pos, flat_mask)
    return jax.tree.map(lambda x: x.reshape((*lead, *x.shape[1:])), flat_graph)


def build_env_comm_graph(
    env: Any,
    agent_mask: jax.Array | None,
    *,
    top_k: int,
    comm_range: float,
) -> CommGraph:
    """Build domain-aware top-k communication graphs directly from an environment.

    Uses ``env.system.domain.displacement`` so periodic, Lees-Edwards, and
    reflective boundaries produce exact shortest-image edge vectors.
    """
    num_agents = int(env.max_num_agents)
    if hasattr(env, "agent_positions"):
        pos = env.agent_positions(env)
    else:
        pos = env.state.pos[..., :num_agents, :]

    def _for_one_env(
        env_pos: jax.Array, env_system: Any, env_mask: jax.Array | None
    ) -> CommGraph:
        return _single_comm_graph(
            env_pos,
            env_mask,
            top_k=top_k,
            comm_range=comm_range,
            displacement_fn=lambda ri, rj: env_system.domain.displacement(
                ri, rj, env_system
            ),
        )

    if pos.ndim == 2:
        return _for_one_env(pos, env.system, agent_mask)
    if pos.ndim == 3:
        if agent_mask is None:
            return jax.vmap(lambda p, s: _for_one_env(p, s, None))(pos, env.system)
        return jax.vmap(_for_one_env)(pos, env.system, agent_mask)
    raise ValueError(f"Unsupported agent position shape {pos.shape}")


def _edge_geometry_features(
    graph: CommGraph, *, spatial_dim: int, comm_range: float
) -> jax.Array:
    """Compute normalized relative-geometry features ``[unit_dir, rel/R, dist/R, 1/(1+dist)]``."""
    if graph.edge_rel.shape[-1] != spatial_dim:
        raise ValueError(
            f"Expected edge_rel last dim {spatial_dim}, got "
            f"{graph.edge_rel.shape[-1]}. Set spatial_dim={graph.edge_rel.shape[-1]} "
            "when constructing CommGNNActorCritic."
        )
    edge_rel = graph.edge_rel
    nbr_mask = graph.neighbor_mask
    dist = jnp.linalg.norm(edge_rel, axis=-1, keepdims=True)
    unit_dir = jnp.where(nbr_mask[..., None], edge_rel / jnp.maximum(dist, 1e-6), 0.0)
    inv_dist = jnp.where(nbr_mask[..., None], 1.0 / (1.0 + dist), 0.0)
    if math.isfinite(comm_range) and comm_range > 0.0:
        inv_r = jnp.asarray(1.0 / comm_range, dtype=edge_rel.dtype)
        rel_norm = edge_rel * inv_r
        dist_norm = dist * inv_r
    else:
        rel_norm = edge_rel * inv_dist
        dist_norm = dist * inv_dist
    return jnp.concatenate((unit_dir, rel_norm, dist_norm, inv_dist), axis=-1)


class _EdgeCommAttention(nnx.Module):  # type: ignore[misc]
    """FiLM edge-conditioned multi-head graph attention with a learned silence slot.

    Operates on nonlinear recurrent hidden states ``h``: compresses each agent
    into a ``comm_features`` message bottleneck, applies multiplicative FiLM +
    additive edge-sender modulation (allowing directional interactions such as
    neighbor velocity/goal relative to edge displacement), and emits an exact
    zero residual when no neighbors are in range (``use_bias=False`` on
    ``out_proj`` plus a learnable ``softmax1`` silence logit).
    """

    def __init__(
        self,
        hidden_features: int,
        comm_features: int,
        spatial_dim: int,
        num_heads: int,
        key: nnx.Rngs,
    ):
        if num_heads < 1:
            raise ValueError(f"num_heads must be >= 1, got {num_heads}")
        self.hidden_features = int(hidden_features)
        self.comm_features = int(comm_features)
        self.spatial_dim = int(spatial_dim)
        self.num_heads = int(num_heads)
        self.head_dim = max(1, math.ceil(self.comm_features / self.num_heads))
        self.attn_dim = self.num_heads * self.head_dim
        edge_hidden = max(self.comm_features, 32)

        # Parameter-free LayerNorms keep hidden states and messages on a stable
        # unit scale without adding redundant 1D gain/bias parameters ahead of
        # Muon-orthogonalized linear projections.
        self.in_norm = nnx.LayerNorm(
            self.hidden_features, use_scale=False, use_bias=False, rngs=key
        )
        self.q_msg_proj = nnx.Linear(
            self.hidden_features,
            self.attn_dim + self.comm_features,
            kernel_init=nnx.initializers.orthogonal(jnp.sqrt(2.0)),
            bias_init=nnx.initializers.constant(0.0),
            rngs=key,
        )
        self.msg_norm = nnx.LayerNorm(
            self.comm_features, use_scale=False, use_bias=False, rngs=key
        )

        # Fused key + value projection from the message bottleneck (one gather).
        self.kv_proj = nnx.Linear(
            self.comm_features,
            2 * self.attn_dim,
            kernel_init=nnx.initializers.orthogonal(1.0),
            bias_init=nnx.initializers.constant(0.0),
            rngs=key,
        )

        # Hoistable edge encoder: [unit_dir, rel/R, dist/R, 1/(1+dist)] ->
        # [kv_scale (2*attn_dim), kv_shift (2*attn_dim), edge_bias (num_heads)].
        self.edge_in = nnx.Linear(
            2 * self.spatial_dim + 2,
            edge_hidden,
            kernel_init=nnx.initializers.orthogonal(jnp.sqrt(2.0)),
            bias_init=nnx.initializers.constant(0.0),
            rngs=key,
        )
        self.edge_out = nnx.Linear(
            edge_hidden,
            4 * self.attn_dim + self.num_heads,
            kernel_init=nnx.initializers.orthogonal(0.5),
            bias_init=nnx.initializers.constant(0.0),
            rngs=key,
        )

        # Bias-free output projection ensures exact 0 delta when no neighbors
        # are in sight, eliminating any discontinuity between A=1 and isolated A>1.
        self.out_proj = nnx.Linear(
            self.attn_dim,
            self.hidden_features,
            use_bias=False,
            kernel_init=nnx.initializers.orthogonal(1.0),
            rngs=key,
        )
        self.silence_logit = nnx.Param(jnp.zeros((self.num_heads,), dtype=float))
        # Bounded residual scale: 2 * tanh(0.2554) ~= 0.5 at init, capped at +-2.
        self.res_gate = nnx.Param(
            jnp.full((self.hidden_features,), math.atanh(0.25), dtype=float)
        )

    def precompute_edges(self, edge_feat: jax.Array) -> jax.Array:
        """Project relative edge geometry once (hoistable across time ``T``)."""
        return self.edge_out(nnx.silu(self.edge_in(edge_feat)))

    def apply_with_edges(
        self,
        h: jax.Array,
        neighbor_idx: jax.Array,
        neighbor_mask: jax.Array,
        packed_edges: jax.Array,
        *,
        agent_mask: jax.Array | None = None,
    ) -> jax.Array:
        """Return communication delta ``(..., A, hidden_features)``."""
        k_slots = neighbor_idx.shape[-1]
        if k_slots == 0 or h.ndim < 2:
            return jnp.zeros_like(h)

        lead = h.shape[:-2]
        num_agents = h.shape[-2]
        H = self.num_heads
        d_h = self.head_dim

        u = self.in_norm(h)
        q_msg = self.q_msg_proj(u)
        q = q_msg[..., : self.attn_dim].reshape(*lead, num_agents, H, d_h)
        msg = self.msg_norm(nnx.silu(q_msg[..., self.attn_dim :]))
        if agent_mask is not None:
            msg = jnp.where(agent_mask[..., None], msg, 0.0)

        # Project K/V once per agent O(A), then gather both in one take_along_axis.
        kv_node = self.kv_proj(msg)
        flat_idx = neighbor_idx.reshape(*lead, num_agents * k_slots, 1)
        kv_nbr = jnp.take_along_axis(kv_node, flat_idx, axis=-2).reshape(
            *lead, num_agents, k_slots, 2 * self.attn_dim
        )

        # FiLM multiplicative + additive edge-sender modulation.
        e_scale = jnp.tanh(packed_edges[..., : 2 * self.attn_dim])
        e_shift = packed_edges[..., 2 * self.attn_dim : 4 * self.attn_dim]
        edge_bias = jnp.swapaxes(packed_edges[..., 4 * self.attn_dim :], -1, -2)

        kv = (kv_nbr * (1.0 + e_scale) + e_shift).reshape(
            *lead, num_agents, k_slots, 2, H, d_h
        )
        k_all = kv[..., 0, :, :]
        v_all = kv[..., 1, :, :]

        scale = d_h**-0.5
        logits = jnp.einsum("...ahd,...akhd->...ahk", q, k_all) * scale + edge_bias

        # NaN-free softmax with learnable silence anchor (value = 0):
        # if no neighbors are valid, attn == 0 with exact finite gradients.
        mask_h = neighbor_mask[..., None, :]
        silence = self.silence_logit[...].reshape((1,) * (len(lead) + 1) + (H, 1))
        safe_logits = jnp.where(mask_h, logits, -1e9)
        max_logit = jnp.maximum(
            jnp.max(safe_logits, axis=-1, keepdims=True),
            silence,
        )
        exp_nbr = jnp.where(mask_h, jnp.exp(safe_logits - max_logit), 0.0)
        exp_silence = jnp.exp(silence - max_logit)
        attn = exp_nbr / (jnp.sum(exp_nbr, axis=-1, keepdims=True) + exp_silence)

        agg = jnp.einsum("...ahk,...akhd->...ahd", attn, v_all).reshape(
            *lead, num_agents, self.attn_dim
        )
        delta = self.out_proj(nnx.silu(agg)) * (2.0 * jnp.tanh(self.res_gate[...]))
        if agent_mask is not None:
            delta = jnp.where(agent_mask[..., None], delta, 0.0)
        return delta


@Model.register("CommGNNActorCritic")
class CommGNNActorCritic(Model):
    r"""Store-and-forward temporal recurrent GNN actor-critic for multi-agent RL.

    Interleaves fused pure-JAX ``MinGRU`` layers with FiLM edge-conditioned
    multi-head graph attention blocks:

    - For ``num_layers >= 2``: every ``MinGRU`` layer runs via the fused
      ``_mingru_seq_layer`` scan, and two FiLM communication blocks run in
      parallel across all ``T`` timesteps (after layer ``0`` and after layer
      ``num_layers - 2``, or after layers ``0`` and ``1`` when ``num_layers == 2``).
      This provides 2-hop spatial communication per step, ``B -> A -> C``
      store-and-forward temporal relay through intermediate recurrent carries,
      and ~1.5x ``MinGRU`` runtime.
    - For ``num_layers == 1``: couples the single ``MinGRU`` layer with the
      FiLM communication block inside a checkpointed scan and feeds the
      communication residual into the carry so 1-layer models still support
      ``B -> A -> C`` store-and-forward relay.

    Key properties:

    - **Agent-count independent**: zero weights depend on ``num_agents`` or
      ``top_k``; works seamlessly for ``A = 1``, ``A < top_k``, padded masks,
      or large swarms.
    - **Zero-neighbor safe**: a learnable silence attention slot and bias-free
      output projection guarantee exact zero comm delta and finite gradients
      when no neighbors are in sight.
    - **CAPS compatible**: exact clean-history ``policy_with_perturbation``.

    Parameters
    ----------
    observation_space_size : int
        Flattened observation size per agent (``obs_dim``).
    action_space_size : int
        Number of action dimensions (continuous) or discrete actions.
    key : nnx.Rngs
        PRNG key(s) for initialization.
    hidden_features : int
        Shared width for the encoder, GNN node state, MinGRU layers, and heads.
    comm_features : int
        Dimensionality of the transmitted communication embedding per agent.
    top_k : int
        Maximum number of nearest active neighbors within ``comm_range``.
    comm_range : float
        Spatial communication cutoff radius (``float("inf")`` for unlimited).
    num_heads : int
        Number of attention heads.
    num_layers : int
        Total number of MinGRU layers.
    spatial_dim : int
        Dimensionality of agent positions / relative edge vectors (2 or 3).
    activation : Callable
        Activation applied inside the per-agent observation encoder.
    action_space : distrax.Bijector | ActionSpace | None
        Action bijector for continuous policies.
    actor_sigma_head : bool
        If ``True``, learn a state-dependent policy standard deviation head.
    carry_leading_shape : tuple[int, ...]
        Leading dimensions for persistent rollout carry ``h``.
    discrete : bool
        If ``True``, output a categorical distribution for discrete actions.
    """

    __slots__ = ()

    preserve_agent_axis: bool = True
    requires_comm_graph: bool = True

    def __init__(
        self,
        observation_space_size: int,
        action_space_size: int,
        key: nnx.Rngs,
        hidden_features: int = 128,
        comm_features: int = 32,
        top_k: int = 8,
        comm_range: float = 10.0,
        num_heads: int = 4,
        num_layers: int = 4,
        spatial_dim: int = 2,
        activation: Callable[..., Any] = nnx.identity,
        action_space: distrax.Bijector | ActionSpace | None = None,
        actor_sigma_head: bool = False,
        carry_leading_shape: tuple[int, ...] = (),
        discrete: bool = False,
    ):
        super().__init__()
        self.obs_dim = int(observation_space_size)
        self.action_space_size = int(action_space_size)
        self.hidden_features = int(hidden_features)
        self.comm_features = int(comm_features)
        self.top_k = int(top_k)
        self.comm_range = float(comm_range)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.spatial_dim = int(spatial_dim)
        self.activation = activation
        self.actor_sigma_head = actor_sigma_head
        self.discrete = discrete

        if self.spatial_dim < 1:
            raise ValueError(f"spatial_dim must be >= 1, got {self.spatial_dim}")
        if self.hidden_features < 1:
            raise ValueError(
                f"hidden_features must be >= 1, got {self.hidden_features}"
            )
        if self.comm_features < 1:
            raise ValueError(f"comm_features must be >= 1, got {self.comm_features}")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")
        if self.comm_range < 0.0 or math.isnan(self.comm_range):
            raise ValueError(f"comm_range must be >= 0, got {self.comm_range}")
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")

        self.encoder = nnx.Sequential(
            nnx.Linear(
                self.obs_dim,
                self.hidden_features,
                kernel_init=nnx.initializers.orthogonal(jnp.sqrt(2.0)),
                bias_init=nnx.initializers.constant(0.0),
                rngs=key,
            ),
            self.activation,
        )

        if self.num_layers == 1:
            self.comm_after: tuple[int, ...] = (0,)
        elif self.num_layers == 2:
            self.comm_after = (0, 1)
        else:
            self.comm_after = (0, self.num_layers - 2)

        self.comm_blocks = nnx.List(
            [
                _EdgeCommAttention(
                    hidden_features=self.hidden_features,
                    comm_features=self.comm_features,
                    spatial_dim=self.spatial_dim,
                    num_heads=self.num_heads,
                    key=key,
                )
                for _ in self.comm_after
            ]
        )
        # Used only in the num_layers == 1 recurrent comm path to relay
        # received messages across timesteps inside the single carry.
        self.carry_gate: nnx.Param[jax.Array] | None = (
            nnx.Param(jnp.full((self.hidden_features,), 0.25, dtype=float))
            if self.num_layers == 1
            else None
        )

        def init_kernel(rng: jax.Array) -> jax.Array:
            k = jax.random.split(rng, self.num_layers)
            return jax.vmap(
                lambda r: nnx.initializers.orthogonal(1.0)(
                    r,
                    shape=(self.hidden_features, 3 * self.hidden_features),
                    dtype=jnp.result_type(float),
                )
            )(k)

        # Named ``mingru_kernel`` so PPOTrainer's Muon dimension routing
        # automatically orthogonalizes each stacked layer independently.
        self.mingru_kernel = nnx.Param(init_kernel(key()))

        self._init_policy_head(
            in_features=self.hidden_features,
            action_space_size=self.action_space_size,
            key=key,
            actor_sigma_head=self.actor_sigma_head,
            action_space=action_space,
            discrete=discrete,
            create_actor_head=False,
        )

        def fused_init(rng: jax.Array, shape: tuple[int, ...], dtype: Any) -> jax.Array:
            k1, k2 = jax.random.split(rng)
            w1 = nnx.initializers.orthogonal(0.01)(k1, (shape[0], shape[1] - 1), dtype)
            w2 = nnx.initializers.orthogonal(1.0)(k2, (shape[0], 1), dtype)
            return jnp.concatenate([w1, w2], axis=-1)

        self.fused_head = nnx.Linear(
            in_features=self.hidden_features,
            out_features=self.action_space_size + 1,
            kernel_init=fused_init,
            bias_init=nnx.initializers.constant(0.0),
            rngs=key,
        )

        H = int(self.hidden_features)
        L = int(self.num_layers)
        lead = tuple(carry_leading_shape)
        self.h = nnx.Variable(jnp.zeros((*lead, L, H), dtype=float))

    @property
    def observation_space_size(self) -> int:
        return self.obs_dim

    @property
    def carry_leading_shape(self) -> tuple[int, ...]:
        return self.h[...].shape[:-2]

    @property
    def carry(self) -> Any:
        return self.h[...]

    @partial(jax.named_call, name="CommGNNActorCritic.reset")
    def reset(self, shape: tuple[int, ...], mask: jax.Array | None = None) -> None:
        target_shape = (*shape[:-1], self.num_layers, self.hidden_features)
        if self.h[...].shape != target_shape:
            self.h.set_value(jnp.zeros(target_shape, dtype=float))
            return
        if mask is None:
            self.h.set_value(jnp.zeros_like(self.h[...]))
            return
        mask = mask.reshape(mask.shape + (1,) * (self.h[...].ndim - mask.ndim))
        self.h.set_value(jnp.where(mask, 0.0, self.h[...]))

    def _resolve_graph(
        self,
        x: jax.Array,
        graph: CommGraph | None,
        pos: jax.Array | None,
        agent_mask: jax.Array | None,
    ) -> CommGraph:
        if graph is not None:
            return graph
        if pos is not None:
            return build_comm_graph(
                pos, agent_mask, top_k=self.top_k, comm_range=self.comm_range
            )
        return _empty_comm_graph(x.shape[:-1], self.spatial_dim, x.dtype)

    @staticmethod
    def _mingru_one_layer_step(
        x_in: jax.Array, kernel: jax.Array, carry: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        hidden, gate, proj = jnp.split(x_in @ kernel, 3, axis=-1)
        w = jax.nn.sigmoid(gate)
        out = (1.0 - w) * carry + w * _g(hidden)
        return _highway(x_in, out, proj), out

    @staticmethod
    def _mingru_one_layer_seq(
        h_seq: jax.Array,
        p_seq: jax.Array | None,
        kernel: jax.Array,
        layer_carry: jax.Array,
        d_shifted: jax.Array,
        has_done: bool,
    ) -> tuple[jax.Array, jax.Array | None]:
        layer_out = h_seq @ kernel
        if p_seq is None:
            return (
                _mingru_seq_layer(h_seq, layer_out, layer_carry, d_shifted, has_done),
                None,
            )

        hidden, gate, proj = jnp.split(layer_out, 3, axis=-1)
        w = jax.nn.sigmoid(gate)
        a = 1.0 - w
        if has_done:
            a = jnp.where(d_shifted[..., None], 0.0, a)
        out = _linear_recurrence(a, w * _g(hidden), layer_carry)
        clean_out = _highway(h_seq, out, proj)

        previous = jnp.concatenate([layer_carry[None], out[:-1]], axis=0)
        if has_done:
            previous = jnp.where(d_shifted[..., None], 0.0, previous)
        noisy_hidden, noisy_gate, noisy_proj = jnp.split(p_seq @ kernel, 3, axis=-1)
        weight = jax.nn.sigmoid(noisy_gate)
        noisy_out = (1.0 - weight) * previous + weight * _g(noisy_hidden)
        return clean_out, _highway(p_seq, noisy_out, noisy_proj)

    def _run_sequence(
        self,
        feats: jax.Array,
        perturbed_feats: jax.Array | None,
        graph: CommGraph,
        agent_mask: jax.Array | None,
        initial_carry: jax.Array | None,
        done: jax.Array | None,
    ) -> tuple[jax.Array, jax.Array | None]:
        kernels = self.mingru_kernel[...]
        if initial_carry is not None:
            carry_in_t = jnp.moveaxis(initial_carry, -2, 0)
        else:
            carry_in_t = jnp.zeros(
                (self.num_layers, *feats.shape[1:-1], self.hidden_features),
                dtype=feats.dtype,
            )

        has_done = done is not None
        d_shifted: jax.Array = (
            jnp.concatenate([jnp.zeros_like(done[:1]), done[:-1]], axis=0)
            if done is not None
            else jnp.zeros((1,), dtype=bool)
        )

        has_neighbors = graph.neighbor_idx.shape[-1] > 0 and feats.ndim >= 3
        edge_feat = (
            _edge_geometry_features(
                graph, spatial_dim=self.spatial_dim, comm_range=self.comm_range
            )
            if has_neighbors
            else None
        )

        # Single-layer recurrent comm path: feeds received comms back into the
        # single carry inside a checkpointed scan for B -> A -> C relay.
        if self.num_layers == 1 and edge_feat is not None:
            assert self.carry_gate is not None
            gnn0 = self.comm_blocks[0]
            packed_edges = gnn0.precompute_edges(edge_feat)
            kernel0 = kernels[0]
            c_gate = jnp.tanh(self.carry_gate[...])

            def comm_step(carry0: jax.Array, xs: Any) -> tuple[jax.Array, Any]:
                enc_t, p_enc_t, idx_t, nmask_t, edges_t, amask_t, d_t = xs
                if d_t is not None:
                    carry0 = jnp.where(d_t[..., None], 0.0, carry0)

                h_self, c_self = self._mingru_one_layer_step(enc_t, kernel0, carry0)
                delta = gnn0.apply_with_edges(
                    h_self, idx_t, nmask_t, edges_t, agent_mask=amask_t
                )
                h0_out = h_self + delta
                next_carry0 = c_self + c_gate * delta
                if p_enc_t is not None:
                    p_self, _ = self._mingru_one_layer_step(p_enc_t, kernel0, carry0)
                    p_delta = gnn0.apply_with_edges(
                        p_self, idx_t, nmask_t, edges_t, agent_mask=amask_t
                    )
                    return next_carry0, (h0_out, p_self + p_delta)
                return next_carry0, h0_out

            xs_in = (
                feats,
                perturbed_feats,
                graph.neighbor_idx,
                graph.neighbor_mask,
                packed_edges,
                agent_mask,
                d_shifted if has_done else None,
            )
            _, layer0_out = jax.lax.scan(
                jax.checkpoint(comm_step), carry_in_t[0], xs_in
            )
            if perturbed_feats is not None:
                h0_seq, p0_seq = layer0_out
                return h0_seq, p0_seq
            return layer0_out, None

        # Multi-layer (or zero-neighbor) path: every MinGRU layer uses the fused
        # pure-JAX scan, and FiLM comm blocks run in parallel across all T steps.
        comm_map = {
            layer_idx: blk_idx for blk_idx, layer_idx in enumerate(self.comm_after)
        }
        h_cur = feats
        p_cur = perturbed_feats
        for i in range(self.num_layers):
            h_cur, p_cur = self._mingru_one_layer_seq(
                h_cur, p_cur, kernels[i], carry_in_t[i], d_shifted, has_done
            )
            if edge_feat is not None and i in comm_map:
                blk = self.comm_blocks[comm_map[i]]
                packed = blk.precompute_edges(edge_feat)
                h_cur = h_cur + blk.apply_with_edges(
                    h_cur,
                    graph.neighbor_idx,
                    graph.neighbor_mask,
                    packed,
                    agent_mask=agent_mask,
                )
                if p_cur is not None:
                    p_cur = p_cur + blk.apply_with_edges(
                        p_cur,
                        graph.neighbor_idx,
                        graph.neighbor_mask,
                        packed,
                        agent_mask=agent_mask,
                    )
        return h_cur, p_cur

    def _run_step(
        self,
        feats: jax.Array,
        graph: CommGraph,
        agent_mask: jax.Array | None,
    ) -> jax.Array:
        batch = feats.shape[:-1]
        target = (*batch, self.num_layers, self.hidden_features)
        if self.h[...].shape != target:
            self.h.set_value(jnp.zeros(target, dtype=float))

        kernels = self.mingru_kernel[...]
        carry_in_t = jnp.moveaxis(self.h[...], -2, 0)
        has_neighbors = graph.neighbor_idx.shape[-1] > 0 and feats.ndim >= 2
        edge_feat = (
            _edge_geometry_features(
                graph, spatial_dim=self.spatial_dim, comm_range=self.comm_range
            )
            if has_neighbors
            else None
        )

        if self.num_layers == 1:
            h_cur, c_self = self._mingru_one_layer_step(
                feats, kernels[0], carry_in_t[0]
            )
            if edge_feat is not None:
                assert self.carry_gate is not None
                blk = self.comm_blocks[0]
                packed = blk.precompute_edges(edge_feat)
                delta = blk.apply_with_edges(
                    h_cur,
                    graph.neighbor_idx,
                    graph.neighbor_mask,
                    packed,
                    agent_mask=agent_mask,
                )
                h_cur = h_cur + delta
                c_out = c_self + jnp.tanh(self.carry_gate[...]) * delta
            else:
                c_out = c_self
            self.h.set_value(jnp.moveaxis(c_out[None], 0, -2))
            return h_cur

        comm_map = {
            layer_idx: blk_idx for blk_idx, layer_idx in enumerate(self.comm_after)
        }
        h_cur = feats
        carries: list[jax.Array] = []
        for i in range(self.num_layers):
            h_cur, c_i = self._mingru_one_layer_step(h_cur, kernels[i], carry_in_t[i])
            carries.append(c_i)
            if edge_feat is not None and i in comm_map:
                blk = self.comm_blocks[comm_map[i]]
                packed = blk.precompute_edges(edge_feat)
                h_cur = h_cur + blk.apply_with_edges(
                    h_cur,
                    graph.neighbor_idx,
                    graph.neighbor_mask,
                    packed,
                    agent_mask=agent_mask,
                )
        self.h.set_value(jnp.moveaxis(jnp.stack(carries, axis=0), 0, -2))
        return h_cur

    @partial(jax.named_call, name="CommGNNActorCritic.__call__")
    def __call__(
        self,
        x: jax.Array,
        sequence: bool = False,
        **kwargs: Any,
    ) -> tuple[distrax.Distribution, jax.Array]:
        pi, value, _ = self._forward(x, sequence=sequence, **kwargs)
        return pi, value

    def policy_with_perturbation(
        self, x: jax.Array, perturbed_x: jax.Array, **kwargs: Any
    ) -> tuple[distrax.Distribution, jax.Array, jax.Array]:
        """Evaluate spatial CAPS with the same clean incoming recurrent state."""
        pi, value, perturbed_output = self._forward(
            x, sequence=True, perturbed_x=perturbed_x, **kwargs
        )
        assert perturbed_output is not None
        return pi, value, perturbed_output

    def _forward(
        self,
        x: jax.Array,
        sequence: bool = False,
        perturbed_x: jax.Array | None = None,
        **kwargs: Any,
    ) -> tuple[distrax.Distribution, jax.Array, jax.Array | None]:
        if x.shape[-1] != self.obs_dim:
            raise ValueError(f"Expected last dim {self.obs_dim}, got {x.shape}")

        graph: CommGraph | None = kwargs.get("graph", None)
        pos: jax.Array | None = kwargs.get("pos", None)
        agent_mask: jax.Array | None = kwargs.get("agent_mask", None)
        resolved_graph = self._resolve_graph(x, graph, pos, agent_mask)

        feats = self.encoder(x)
        perturbed_feats = None if perturbed_x is None else self.encoder(perturbed_x)

        if sequence:
            h_out, perturbed_out = self._run_sequence(
                feats,
                perturbed_feats,
                resolved_graph,
                agent_mask,
                initial_carry=kwargs.get("initial_carry", None),
                done=kwargs.get("done", None),
            )
        else:
            h_out = self._run_step(feats, resolved_graph, agent_mask)
            perturbed_out = None

        fused = self.fused_head(h_out)

        perturbed_output = None
        if perturbed_out is not None:
            perturbed_logits = self.fused_head(perturbed_out)[..., :-1]
            if self.discrete:
                perturbed_output = jax.nn.softmax(perturbed_logits, axis=-1)
            else:
                assert self.bij is not None
                perturbed_output = self.bij.forward(perturbed_logits)

        from ..action_spaces import Transformed

        if self.discrete:
            pi = distrax.Categorical(logits=fused[..., :-1])
            return pi, fused[..., -1:], perturbed_output
        pi = distrax.MultivariateNormalDiag(fused[..., :-1], self.actor_sigma(h_out))
        return Transformed(pi, self.bij), fused[..., -1:], perturbed_output


__all__ = [
    "CommGNNActorCritic",
    "CommGraph",
    "build_comm_graph",
    "build_env_comm_graph",
]
