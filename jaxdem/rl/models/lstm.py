# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Reinforcement learning model based on a single-layer LSTM."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from collections.abc import Callable
from functools import partial
import math
from typing import Any

from flax import nnx
import flax.nnx.nn.recurrent as rnn
import distrax  # type: ignore[import-untyped]

from . import Model
from ..action_spaces import ActionSpace


@jax.custom_vjp
def _lstm_gate_step(
    gates: jax.Array, prev_c: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Apply fused LSTM gate nonlinearities with analytical VJP."""
    i, f, g, o = jnp.split(gates, 4, axis=-1)
    new_c = jax.nn.sigmoid(f) * prev_c + jax.nn.sigmoid(i) * jnp.tanh(g)
    new_h = jax.nn.sigmoid(o) * jnp.tanh(new_c)
    return new_c, new_h


def _lstm_gate_step_fwd(
    gates: jax.Array, prev_c: jax.Array
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]]:
    i, f, g, o = jnp.split(gates, 4, axis=-1)
    new_c = jax.nn.sigmoid(f) * prev_c + jax.nn.sigmoid(i) * jnp.tanh(g)
    tc = jnp.tanh(new_c)
    new_h = jax.nn.sigmoid(o) * tc
    return (new_c, new_h), (gates, prev_c, tc)


def _lstm_gate_step_bwd(
    res: tuple[jax.Array, jax.Array, jax.Array],
    tangents: tuple[jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
    gates, prev_c, tc = res
    d_new_c_in, d_new_h = tangents
    i, f, g, o = jnp.split(gates, 4, axis=-1)
    si = jax.nn.sigmoid(i)
    sf = jax.nn.sigmoid(f)
    tg = jnp.tanh(g)
    so = jax.nn.sigmoid(o)

    d_o = d_new_h * tc * so * (1.0 - so)
    d_new_c = d_new_c_in + d_new_h * so * (1.0 - tc * tc)
    d_prev_c = d_new_c * sf
    d_f = d_new_c * prev_c * sf * (1.0 - sf)
    d_i = d_new_c * tg * si * (1.0 - si)
    d_g = d_new_c * si * (1.0 - tg * tg)
    return jnp.concatenate((d_i, d_f, d_g, d_o), axis=-1), d_prev_c


_lstm_gate_step.defvjp(_lstm_gate_step_fwd, _lstm_gate_step_bwd)


@Model.register("LSTMActorCritic")
class LSTMActorCritic(Model):
    """A recurrent actor–critic with an MLP encoder and an LSTM torso.

    This model encodes observations with a small feed-forward network and
    passes the features through a single-layer LSTM. Linear policy and value
    heads decode the LSTM hidden state.

    **Calling modes**

    - **Sequence mode (training)**: time-major input ``x`` with shape
      ``(T, B, obs_dim)`` produces a distribution and value for **every**
      step: policy outputs ``(T, B, action_space_size)`` and values
      ``(T, B, 1)``. The carry starts from ``initial_carry`` when supplied,
      otherwise zeros. ``done[t]`` clears carry after step ``t``. Sequence
      evaluation does not overwrite the persistent rollout carry.

    - **Single-step mode (evaluation/rollout)**: input ``x`` with shape
      ``(..., obs_dim)`` uses and updates a persistent LSTM carry stored
      on the module (``self.h``, ``self.c``); outputs have shape
      ``(..., action_space_size)`` and ``(..., 1)``.  Use :meth:`reset <jaxdem.rl.models.lstm.LSTMActorCritic.reset>`
      to clear state between episodes.

    Parameters
    ----------
    observation_space_size : int
        Flattened observation size (``obs_dim``).
    action_space_size : int
        Number of action dimensions (for continuous) or number of discrete actions.
    key : nnx.Rngs
        Random number generator(s) for parameter initialization.
    hidden_features : int
        Width of the encoder output (and LSTM input).
    lstm_features : int
        LSTM hidden/state size.  Also the feature size consumed by the
        policy and value heads.
    activation : Callable
        Activation function applied inside the encoder.
    action_space : distrax.Bijector | ActionSpace | None
        Bijector to constrain the policy probability distribution (continuous only).
    cell_type : type[rnn.OptimizedLSTMCell]
        LSTM cell class used for the recurrent layer.
    remat : bool
        If ``True``, wrap the LSTM scan body with
        ``jax.checkpoint`` to reduce memory in sequence mode.
    actor_sigma_head : bool
        If ``True``, a learned head on the LSTM output produces the standard
        deviation. Otherwise the model uses an independent log-std
        parameter. Only used for continuous actions.
    carry_leading_shape : tuple[int, ...]
        Leading dimensions for the persistent carry tensors ``h`` and
        ``c``.  Typically ``()`` at construction; the model resizes them
        lazily at runtime to match the batch shape.
    discrete : bool
        If True, use a categorical distribution for discrete actions.
        If False (default), use a Gaussian distribution for continuous actions.

    Attributes
    ----------
    obs_dim : int
        Observation dimensionality expected on the last axis of ``x``.
    lstm_features : int
        LSTM hidden/state size.
    encoder : nnx.Sequential
        MLP that maps ``obs_dim → hidden_features``.
    cell : rnn.OptimizedLSTMCell
        LSTM cell with ``in_features = hidden_features`` and
        ``hidden_features = lstm_features``.
    fused_head : nnx.Linear
        Linear layer whose first ``action_space_size`` outputs are policy
        means (continuous) or logits (discrete), and whose last output is value.
    actor_sigma : Callable[[jax.Array], jax.Array]
        Maps LSTM features to the policy standard deviations (learned
        head when ``actor_sigma_head=True``, else independent
        parameter). Only used for continuous actions.
    bij : distrax.Bijector
        Action-space bijector. Scalar bijectors are automatically
        lifted with ``Block(ndims=1)`` for vector actions (continuous only).
    h, c : nnx.Variable
        Persistent LSTM carry used by single-step evaluation.  Shapes
        are ``(..., lstm_features)``. The model resizes them lazily to
        match the leading batch/agent dimensions.
    discrete : bool
        Whether this model uses discrete actions.

    """

    __slots__ = ()

    def __init__(
        self,
        observation_space_size: int,
        action_space_size: int,
        key: nnx.Rngs,
        hidden_features: int = 128,
        lstm_features: int = 128,
        activation: Callable[..., Any] = nnx.gelu,
        action_space: distrax.Bijector | ActionSpace | None = None,
        cell_type: type[rnn.OptimizedLSTMCell] = rnn.OptimizedLSTMCell,
        remat: bool = False,
        actor_sigma_head: bool = False,
        carry_leading_shape: tuple[int, ...] = (),
        discrete: bool = False,
    ):
        super().__init__()
        self.obs_dim = int(observation_space_size)
        self.action_space_size = int(action_space_size)
        self.hidden_features = int(hidden_features)
        self.lstm_features = int(lstm_features)
        self.activation = activation
        self.remat = remat
        self.cell_type = cell_type
        self.actor_sigma_head = actor_sigma_head
        self.discrete = discrete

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

        self.cell = self.cell_type(
            in_features=self.hidden_features,
            hidden_features=self.lstm_features,
            rngs=key,
        )

        self._init_policy_head(
            in_features=self.lstm_features,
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
            in_features=self.lstm_features,
            out_features=self.action_space_size + 1,
            kernel_init=fused_init,
            bias_init=nnx.initializers.constant(0.0),
            rngs=key,
        )

        # Persistent carry for SINGLE-STEP usage (lives in nnx.State)
        # shape will be lazily set to x.shape[:-1] + (lstm_features,)
        H = int(self.lstm_features)
        lead = tuple(carry_leading_shape)
        self.h = nnx.Variable(jnp.zeros((*lead, H), dtype=float))
        self.c = nnx.Variable(jnp.zeros((*lead, H), dtype=float))

    @property
    def observation_space_size(self) -> int:
        return self.obs_dim

    @property
    def carry_leading_shape(self) -> tuple[int, ...]:
        return self.h[...].shape[:-1]

    @property
    def carry(self) -> Any:
        return (self.c[...], self.h[...])

    @partial(jax.named_call, name="LSTMActorCritic.reset")
    def reset(self, shape: tuple[int, ...], mask: jax.Array | None = None) -> None:
        """Reset the persistent LSTM carry.

        - If ``self.h[...].shape != (*lead_shape, H)``, allocate fresh zeros once.

        - Otherwise, zero in-place:
            * if `mask is None`: zero everything
            * if `mask` is provided: zero selected environment/agent entries

        Parameters
        ----------
        shape : tuple[int, ...]
            Shape of the observation (input) tensor.
        mask : optional bool array
            Boolean mask over leading environment/agent axes, broadcast over
            the remaining carry axes.

        """
        H = self.lstm_features
        target_shape = (*shape[:-1], H)

        # If shape changed, allocate once and return
        if self.h[...].shape != target_shape:
            self.h.set_value(jnp.zeros(target_shape, dtype=float))
            self.c.set_value(jnp.zeros(target_shape, dtype=float))
            return

        # If shape matches and everything needs resetting
        if mask is None:
            self.h.set_value(jnp.zeros_like(self.h[...]))
            self.c.set_value(jnp.zeros_like(self.c[...]))
            return

        # If shapes matches and masked reset
        mask = mask.reshape(mask.shape + (1,) * (self.h[...].ndim - mask.ndim))
        self.h.set_value(jnp.where(mask, 0.0, self.h[...]))
        self.c.set_value(jnp.where(mask, 0.0, self.c[...]))

    @partial(jax.named_call, name="LSTMActorCritic.__call__")
    def __call__(
        self,
        x: jax.Array,
        sequence: bool = False,
        **kwargs: Any,
    ) -> tuple[distrax.Distribution, jax.Array]:
        """Forward pass through encoder → LSTM → policy/value heads.

        Parameters
        ----------
        x : jax.Array
            Observations.  Shape ``(..., obs_dim)`` for single-step mode
            or ``(T, B, obs_dim)`` for sequence mode.
        sequence : bool
            If ``True``, run in sequence (training) mode. The carry starts
            from ``initial_carry`` if provided (typically the rollout-initial
            snapshot), otherwise zeros. ``done[t]`` resets carry after step
            ``t``; the sequence call leaves the persistent carry unchanged.
            If ``False``, use and update the persistent carry stored on the
            module.  Remember to call :meth:`reset <jaxdem.rl.models.lstm.LSTMActorCritic.reset>` when starting a new
            trajectory in single-step mode.


        Returns
        -------
        tuple[Distribution, jax.Array]
            - A ``distrax.Transformed`` Gaussian distribution over
              actions (continuous) or ``distrax.Categorical`` (discrete).
            - A value estimate tensor with trailing dimension 1.

        """
        pi, value, _ = self._forward(x, sequence=sequence, **kwargs)
        return pi, value

    def policy_with_perturbation(
        self, x: jax.Array, perturbed_x: jax.Array, **kwargs: Any
    ) -> tuple[distrax.Distribution, jax.Array, jax.Array]:
        """Evaluate spatial CAPS with the same clean incoming recurrent state.

        See :meth:`Model.policy_with_perturbation <jaxdem.rl.models.Model.policy_with_perturbation>` for the contract and
        the CAPS paper citation. Perturbations never advance the clean carry.
        """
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

        feats = self.encoder(x)  # (..., hidden)
        perturbed_feats = None if perturbed_x is None else self.encoder(perturbed_x)
        perturbed_features = None
        if sequence:
            initial_carry = kwargs.get("initial_carry", None)
            if initial_carry is not None:
                carry = initial_carry
            else:
                carry = (
                    jnp.zeros(
                        (*feats.shape[1:-1], self.lstm_features), dtype=feats.dtype
                    ),
                    jnp.zeros(
                        (*feats.shape[1:-1], self.lstm_features), dtype=feats.dtype
                    ),
                )
            cell_fn = jax.checkpoint(self.cell) if self.remat else self.cell
            done = kwargs.get("done", None)
            use_fast_optimized = (
                not self.remat
                and perturbed_feats is None
                and isinstance(self.cell, rnn.OptimizedLSTMCell)
                and self.cell.gate_fn is nnx.sigmoid
                and self.cell.activation_fn is nnx.tanh
            )

            if use_fast_optimized:
                # Hoist the input-to-hidden projection into one batched GEMM
                # outside the sequential scan over time.
                gates_x = self.cell.dense_i(feats)
                T = feats.shape[0]
                batch_size = math.prod(feats.shape[1:-1]) if feats.ndim > 2 else 1
                scan_unroll = 1 if batch_size >= 512 else min(T, 8)

                def fast_scan_body(
                    c: tuple[jax.Array, jax.Array], xs: Any
                ) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
                    if done is not None:
                        gx_t, d = xs
                    else:
                        gx_t, d = xs, None
                    cell_c, cell_h = c
                    gates = gx_t + self.cell.dense_h(cell_h)
                    new_c, new_h = _lstm_gate_step(gates, cell_c)
                    if d is not None:
                        d_m = jnp.expand_dims(d, -1)
                        c_out = (
                            jnp.where(d_m, 0.0, new_c),
                            jnp.where(d_m, 0.0, new_h),
                        )
                    else:
                        c_out = (new_c, new_h)
                    return c_out, new_h

                fast_inputs = (gates_x, done) if done is not None else gates_x
                carry, y = jax.lax.scan(
                    fast_scan_body, carry, fast_inputs, unroll=scan_unroll
                )
            else:

                def scan_body(
                    c: tuple[jax.Array, jax.Array], x_in: Any
                ) -> tuple[tuple[jax.Array, jax.Array], Any]:
                    if perturbed_feats is not None:
                        x_in, perturbed_feat = x_in
                    if done is not None:
                        feat, d = x_in
                    else:
                        feat = x_in
                        d = None

                    c_out, y_out = cell_fn(c, feat)
                    if perturbed_feats is not None:
                        _, perturbed_y = cell_fn(c, perturbed_feat)
                        y_out = (y_out, perturbed_y)

                    if d is not None:
                        d = jnp.expand_dims(d, -1)
                        c_out = (
                            jnp.where(d, 0.0, c_out[0]),
                            jnp.where(d, 0.0, c_out[1]),
                        )
                    return c_out, y_out

                inputs = (feats, done) if done is not None else feats
                if perturbed_feats is not None:
                    inputs = (inputs, perturbed_feats)
                carry, y = jax.lax.scan(scan_body, carry, inputs)
                if perturbed_feats is not None:
                    y, perturbed_features = y
        else:
            batch = feats.shape[:-1]
            target = (*batch, self.lstm_features)

            # Lazily allocate carry via the cell API when shape mismatches
            if self.h[...].shape != target:
                c0, h0 = self.cell.initialize_carry(
                    input_shape=feats.shape, rngs=nnx.Rngs(0)
                )
                self.c.set_value(c0)
                self.h.set_value(h0)  # carry order = (c, h)

            (c1, h1), y = self.cell((self.c[...], self.h[...]), feats)  # (..., H)
            self.c.set_value(c1)
            self.h.set_value(h1)

        h = y
        fused = self.fused_head(h)

        perturbed_output = None
        if perturbed_features is not None:
            perturbed_logits = self.fused_head(perturbed_features)[..., :-1]
            if self.discrete:
                perturbed_output = jax.nn.softmax(perturbed_logits, axis=-1)
            else:
                assert self.bij is not None
                perturbed_output = self.bij.forward(perturbed_logits)

        from ..action_spaces import Transformed

        if self.discrete:
            pi = distrax.Categorical(logits=fused[..., :-1])
            return pi, fused[..., -1:], perturbed_output
        else:
            pi = distrax.MultivariateNormalDiag(fused[..., :-1], self.actor_sigma(h))
            return Transformed(pi, self.bij), fused[..., -1:], perturbed_output


__all__ = ["LSTMActorCritic"]
