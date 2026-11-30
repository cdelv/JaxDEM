# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Interface for defining reinforcement learning models."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from abc import ABC, abstractmethod
from typing import Any, cast

import distrax  # type: ignore[import-untyped]
from flax import nnx

from ...factory import Factory


class SigmaParam(nnx.Module):  # type: ignore[misc]
    """Learn a state-independent positive standard deviation for each action."""

    def __init__(self, out_dim: int):
        self.log_std = nnx.Param(jnp.zeros((1, out_dim)))

    def __call__(self, _: jax.Array) -> jax.Array:
        return jnp.exp(self.log_std[...])


class SigmaHead(nnx.Module):  # type: ignore[misc]
    """Predict positive action standard deviations from learned features."""

    def __init__(
        self, in_features: int, out_dim: int, sigma_scale: float, key: nnx.Rngs
    ):
        self.net = nnx.Sequential(
            nnx.Linear(
                in_features=in_features,
                out_features=out_dim,
                kernel_init=nnx.initializers.orthogonal(sigma_scale),
                bias_init=nnx.initializers.constant(-1.0),
                rngs=key,
            ),
            jax.nn.softplus,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.net(x)


class Model(Factory, nnx.Module, ABC):  # type: ignore[misc]
    """Base interface for reinforcement learning models. Acts as a namespace.

    Models map observations to an action distribution and a value estimate.

    Example
    --------
    To define a custom model, inherit from :class:`Model` and implement its abstract methods:

    >>> @Model.register("myCustomModel")
    ... class MyCustomModel(Model):
    ...     ...

    """

    __slots__ = ()

    #: Whether the model emits a categorical (discrete) action distribution.
    #: Subclasses set this in ``__init__`` before calling
    #: :meth:`_init_policy_head`.
    discrete: bool

    #: Continuous-policy scale, either a feature-dependent head or a learned
    #: state-independent parameter. Both accept the same feature tensor.
    actor_sigma: SigmaHead | SigmaParam

    #: When ``True``, trainers preserve the ``(num_envs, num_agents)`` axes
    #: during minibatching instead of flattening agents across environments.
    preserve_agent_axis: bool = False

    #: When ``True``, trainers build and pass a spatial :class:`CommGraph`
    #: together with ``agent_mask`` into the model during rollout and replay.
    requires_comm_graph: bool = False

    @property
    def action_space(self) -> Any:
        if hasattr(self, "bij") and self.bij is not None:
            inner = getattr(self.bij, "_bijector", self.bij)
            from ..action_spaces import ActionSpace

            if isinstance(inner, ActionSpace):
                return inner
        return None

    @property
    def carry(self) -> Any:
        return None

    @staticmethod
    def act(
        obs: jax.Array,
        key: jax.Array,
        graphstate: Any,
        graphdef: nnx.GraphDef[Any],
        *,
        env: Any = None,
        deterministic: bool | jax.Array = True,
    ) -> tuple[jax.Array, Any]:
        """Policy driver compatible with :func:`jaxdem.utils.env_step` and :func:`jaxdem.utils.env_trajectory_rollout`.

        Automatically builds and passes a spatial :class:`CommGraph` and
        ``agent_mask`` when driving a model with ``requires_comm_graph=True``.
        """
        m = nnx.merge(graphdef, graphstate)
        if env is not None and getattr(m, "requires_comm_graph", False):
            from .comm_gnn import build_env_comm_graph

            agent_mask = env.agent_mask(env)
            graph = build_env_comm_graph(
                env, agent_mask, top_k=m.top_k, comm_range=m.comm_range
            )
            pi, _ = m(obs, sequence=False, agent_mask=agent_mask, graph=graph)
        else:
            pi, _ = m(obs, sequence=False)

        if isinstance(deterministic, bool):
            if deterministic:
                if getattr(m, "discrete", False):
                    action = jnp.argmax(pi.logits, axis=-1)
                else:
                    action = Model.policy_output(pi)
            else:
                action = pi.sample(seed=key)
        else:
            det_action = (
                jnp.argmax(pi.logits, axis=-1)
                if getattr(m, "discrete", False)
                else Model.policy_output(pi)
            )
            action = jax.lax.cond(
                deterministic,
                lambda _: det_action,
                lambda k: pi.sample(seed=k),
                key,
            )
        _, new_graphstate = nnx.split(m)
        return action, new_graphstate

    @staticmethod
    def policy_output(pi: distrax.Distribution) -> jax.Array:
        """Return differentiable policy outputs for smoothness regularization.

        Continuous policies use the base mean passed through the action
        bijector, rather than the mean of the transformed distribution.
        Categorical policies use probabilities, avoiding an ordering of
        category labels and the zero gradients of argmax actions.
        """
        if isinstance(pi, distrax.Transformed):
            return pi.bijector.forward(Model.policy_output(pi.distribution))
        if isinstance(pi, distrax.Categorical):
            return pi.probs
        return pi.mean()

    def policy_with_perturbation(
        self, x: jax.Array, perturbed_x: jax.Array, **kwargs: Any
    ) -> tuple[distrax.Distribution, jax.Array, jax.Array]:
        """Evaluate a clean sequence and locally perturbed policy outputs.

        Returns the clean policy, clean values, and perturbed outputs as
        defined by :meth:`policy_output`. Recurrent implementations must
        compare both observations with the same clean incoming carry at each
        timestep, without changing persistent rollout state. This default
        implementation supports feedforward models.

        Used for spatial CAPS: Mysore et al., *Regularizing Action Policies
        for Smooth Control with Reinforcement Learning*, ICRA 2021,
        https://arxiv.org/abs/2012.06644.
        """
        if self.carry is not None:
            raise NotImplementedError(
                "Recurrent models must implement policy_with_perturbation"
            )
        pi, value = self(x, sequence=True, **kwargs)
        perturbed_pi, _ = self(perturbed_x, sequence=True, **kwargs)
        return pi, value, self.policy_output(perturbed_pi)

    def reset(self, shape: tuple[int, ...], mask: jax.Array | None = None) -> None:
        """Reset the persistent recurrent carry.

        Parameters
        ----------
        shape : tuple[int, ...]
            Observation-shaped tuple, e.g. ``(num_envs, num_agents, obs_dim)``.
            Recurrent models use ``shape[:-1]`` as the carry leading shape;
            the final feature dimension may be a placeholder.
        mask : optional bool array
            True where to reset entries, e.g. ``(num_envs,)`` or
            ``(num_envs, num_agents)``. Trailing singleton axes are added
            to broadcast over carry features. ``None`` resets all entries.

        """
        return

    def _init_policy_head(
        self,
        *,
        in_features: int,
        action_space_size: int,
        key: nnx.Rngs,
        actor_scale: float = 0.01,
        sigma_scale: float = 0.01,
        actor_sigma_head: bool = False,
        action_space: Any = None,
        discrete: bool = False,
        create_actor_head: bool = True,
    ) -> None:
        """Build the policy head shared by every actor-critic model.

        Configures the policy distribution and normally creates:

        - ``actor_mu``: mean head for continuous actions, logits head for
          discrete ones.
        - ``actor_sigma``: for continuous policies, a learned per-action
          parameter or a dense head when ``actor_sigma_head=True``.
        - ``bij``: the action-space bijector. ``None`` for discrete actions.

        Parameters
        ----------
        in_features : int
            Feature size of the torso output feeding the heads.
        action_space_size : int
            Number of action dimensions (continuous) or discrete actions.
        key : nnx.Rngs
            RNG used for parameter initialization.
        actor_scale : float
            Orthogonal-initialization scale of the mean/logits head.
        sigma_scale : float
            Orthogonal-initialization scale of the sigma head.
        actor_sigma_head : bool
            If True, predict sigma from the features with a dense head;
            otherwise use a state-independent learned parameter.
        action_space : ActionSpace | distrax.Bijector | None
            Bijector constraining the action distribution (continuous only).
        discrete : bool
            Whether the model emits a categorical distribution.
        create_actor_head : bool
            Build ``actor_mu``. Recurrent models use a fused actor/value head
            and disable this separate unused projection.
        """
        from ..action_spaces import ActionSpace

        out_dim = int(action_space_size)
        # For discrete: logits head, for continuous: mean head
        if create_actor_head:
            self.actor_mu = nnx.Linear(
                in_features=in_features,
                out_features=out_dim,
                kernel_init=nnx.initializers.orthogonal(actor_scale),
                bias_init=nnx.initializers.constant(0.0),
                rngs=key,
            )

        # Bijector only used for continuous actions
        self.bij: distrax.Bijector | None = None
        if not discrete:
            if actor_sigma_head:
                self.actor_sigma = SigmaHead(in_features, out_dim, sigma_scale, key)
            else:
                self.actor_sigma = SigmaParam(out_dim)
            if action_space is None:
                action_space = ActionSpace.create("Free")

            # Check if bijector is scalar
            bij = cast(distrax.Bijector, action_space)
            if getattr(bij, "event_ndims_in", 0) == 0:
                bij = distrax.Block(bij, ndims=1)
            self.bij = nnx.data(bij)

    @staticmethod
    def _critic_head(in_features: int, key: nnx.Rngs, scale: float = 1.0) -> nnx.Linear:
        """Build the scalar value head shared by every actor-critic model."""
        return nnx.Linear(
            in_features=in_features,
            out_features=1,
            kernel_init=nnx.initializers.orthogonal(scale),
            bias_init=nnx.initializers.constant(0.0),
            rngs=key,
        )

    def _policy_distribution(self, features: jax.Array) -> distrax.Distribution:
        """Map torso features to the action distribution through the policy head."""
        from ..action_spaces import Transformed

        if self.discrete:
            return distrax.Categorical(logits=self.actor_mu(features))
        pi = distrax.MultivariateNormalDiag(
            self.actor_mu(features), self.actor_sigma(features)
        )
        return Transformed(pi, self.bij)

    @abstractmethod
    def __call__(
        self, x: jax.Array, sequence: bool = False, **kwargs: Any
    ) -> tuple[distrax.Distribution, jax.Array]:
        """Forward pass of the model.

        Parameters
        ----------
        x : jax.Array
            Batch of observations.

        Returns
        -------
        tuple[Distribution, jax.Array]
            - The action distribution.
            - A value estimate tensor of shape ``(batch, 1)``.

        """
        raise NotImplementedError


from .comm_gnn import (
    CommGNNActorCritic,
    CommGraph,
    build_comm_graph,
    build_env_comm_graph,
)
from .lstm import LSTMActorCritic
from .mlp import ActorCritic, SharedActorCritic
from .mingru import MinGRUActorCritic

__all__ = [
    "ActorCritic",
    "CommGNNActorCritic",
    "CommGraph",
    "LSTMActorCritic",
    "MinGRUActorCritic",
    "Model",
    "SharedActorCritic",
    "SigmaHead",
    "SigmaParam",
    "build_comm_graph",
    "build_env_comm_graph",
]
