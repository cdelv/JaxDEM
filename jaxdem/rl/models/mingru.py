# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Reinforcement learning model based on MinGRU."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from collections.abc import Callable
from functools import partial
import math
from typing import Any

import distrax  # type: ignore[import-untyped]
from flax import nnx

from ..action_spaces import ActionSpace
from . import Model


def _mingru_scan_unroll(x: jax.Array) -> int:
    """Choose a time-scan unroll factor that balances launch overhead and compile time."""
    T = x.shape[0]
    batch_size = math.prod(x.shape[1:-1]) if x.ndim > 2 else 1
    return 1 if batch_size >= 512 else min(T, 16)


def _g(x_val: jax.Array) -> jax.Array:
    return jnp.where(x_val >= 0, x_val + 0.5, jax.nn.sigmoid(x_val))


def _highway(
    x_val: jax.Array, out_val: jax.Array, proj_val: jax.Array
) -> jax.Array:
    g_val = jax.nn.sigmoid(proj_val)
    return g_val * out_val + (1.0 - g_val) * x_val


def _linear_assoc_scan(a: jax.Array, b: jax.Array) -> jax.Array:
    def op(
        s1: tuple[jax.Array, jax.Array], s2: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        return s1[0] * s2[0], s2[0] * s1[1] + s2[1]

    _, out = jax.lax.associative_scan(op, (a, b), axis=0)
    return out


@jax.custom_vjp
def _linear_recurrence(a: jax.Array, b: jax.Array, h0: jax.Array) -> jax.Array:
    """Compute ``h[t] = a[t] * h[t-1] + b[t]`` (``h[-1] = h0``) in linear space."""
    return _linear_assoc_scan(a, b.at[0].add(a[0] * h0))


def _linear_recurrence_fwd(
    a: jax.Array, b: jax.Array, h0: jax.Array
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
    out = _linear_assoc_scan(a, b.at[0].add(a[0] * h0))
    return out, (a, out, h0)


def _linear_recurrence_bwd(
    res: tuple[jax.Array, jax.Array, jax.Array], dout: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    a, out, h0 = res
    a_next = jnp.concatenate([a[1:], jnp.zeros_like(a[:1])], axis=0)
    dh = _linear_assoc_scan(a_next[::-1], dout[::-1])[::-1]
    h_prev = jnp.concatenate([h0[None], out[:-1]], axis=0)
    return dh * h_prev, dh, a[0] * dh[0]


_linear_recurrence.defvjp(_linear_recurrence_fwd, _linear_recurrence_bwd)


def _mingru_step_fwd_ops(
    x_t: jax.Array,
    hid: jax.Array,
    gate: jax.Array,
    proj: jax.Array,
    carry: jax.Array,
    d_t: jax.Array | None,
) -> tuple[jax.Array, jax.Array]:
    prev = jnp.where(d_t[..., None], 0.0, carry) if d_t is not None else carry
    w = jax.nn.sigmoid(gate)
    out_t = (1.0 - w) * prev + w * _g(hid)
    p = jax.nn.sigmoid(proj)
    y_t = p * out_t + (1.0 - p) * x_t
    return out_t, y_t


def _mingru_step_bwd_ops(
    dy_t: jax.Array,
    x_t: jax.Array,
    hid: jax.Array,
    gate: jax.Array,
    proj: jax.Array,
    out_t: jax.Array,
    prev_raw: jax.Array,
    carry_grad: jax.Array,
    d_t: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    d_m = d_t[..., None] if d_t is not None else None
    prev = jnp.where(d_m, 0.0, prev_raw) if d_m is not None else prev_raw

    p = jax.nn.sigmoid(proj)
    dx_t = dy_t * (1.0 - p)
    dproj_t = dy_t * (out_t - x_t) * p * (1.0 - p)
    dout_t = dy_t * p + carry_grad

    w = jax.nn.sigmoid(gate)
    one_minus_w = 1.0 - w
    sig_hid = jax.nn.sigmoid(hid)
    g_h = jnp.where(hid >= 0.0, hid + 0.5, sig_hid)
    dg_h = jnp.where(hid >= 0.0, 1.0, sig_hid * (1.0 - sig_hid))

    dhid_t = dout_t * w * dg_h
    dgate_t = dout_t * (g_h - prev) * w * one_minus_w
    next_grad = dout_t * one_minus_w
    if d_m is not None:
        next_grad = jnp.where(d_m, 0.0, next_grad)
    dlo_t = jnp.stack((dhid_t, dgate_t, dproj_t), axis=-2)
    return next_grad, dx_t, dlo_t


@partial(jax.custom_vjp, nondiff_argnums=(4,))
def _mingru_seq_layer(
    x: jax.Array,
    layer_out: jax.Array,
    h0: jax.Array,
    done_shifted: jax.Array,
    has_done: bool,
) -> jax.Array:
    """Pure-JAX fused-step MinGRU layer with analytical reverse recurrence.

    Keeps gate activations, candidate ``_g``, recurrence, and highway inside
    the time loop so no intermediate ``[T, B, H]`` gate/coefficient buffers are
    materialized, and saves ``h_prev`` directly so backward avoids copying
    ``concatenate([h0, out[:-1]])``.
    """
    T = x.shape[0]
    H = x.shape[-1]
    lo = layer_out.reshape(T, *x.shape[1:-1], 3, H)

    def fwd_step(
        carry: jax.Array, xs: tuple[jax.Array, jax.Array, jax.Array | None]
    ) -> tuple[jax.Array, jax.Array]:
        x_t, lo_t, d_t = xs
        return _mingru_step_fwd_ops(
            x_t, lo_t[..., 0, :], lo_t[..., 1, :], lo_t[..., 2, :], carry, d_t
        )

    xs_in: tuple[jax.Array, jax.Array, jax.Array | None] = (
        x,
        lo,
        done_shifted if has_done else None,
    )
    _, y = jax.lax.scan(fwd_step, h0, xs_in, unroll=_mingru_scan_unroll(x))
    return y


def _mingru_seq_layer_fwd(
    x: jax.Array,
    layer_out: jax.Array,
    h0: jax.Array,
    done_shifted: jax.Array,
    has_done: bool,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]:
    T = x.shape[0]
    H = x.shape[-1]
    lo = layer_out.reshape(T, *x.shape[1:-1], 3, H)

    def fwd_step(
        carry: jax.Array, xs: tuple[jax.Array, jax.Array, jax.Array | None]
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        x_t, lo_t, d_t = xs
        next_carry, y_t = _mingru_step_fwd_ops(
            x_t, lo_t[..., 0, :], lo_t[..., 1, :], lo_t[..., 2, :], carry, d_t
        )
        return next_carry, (y_t, carry)

    xs_in: tuple[jax.Array, jax.Array, jax.Array | None] = (
        x,
        lo,
        done_shifted if has_done else None,
    )
    last_out, (y, h_prev) = jax.lax.scan(
        fwd_step, h0, xs_in, unroll=_mingru_scan_unroll(x)
    )
    return y, (x, layer_out, h_prev, last_out, done_shifted)


def _mingru_seq_layer_bwd(
    has_done: bool,
    res: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    dy: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, None]:
    x, layer_out, h_prev, last_out, done_shifted = res
    T = x.shape[0]
    H = x.shape[-1]
    lo = layer_out.reshape(T, *x.shape[1:-1], 3, H)

    def bwd_step(
        state: tuple[jax.Array, jax.Array],
        xs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array | None],
    ) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
        carry_grad, out_t = state
        dy_t, x_t, lo_t, prev_raw, d_t = xs
        next_grad, dx_t, dlo_t = _mingru_step_bwd_ops(
            dy_t,
            x_t,
            lo_t[..., 0, :],
            lo_t[..., 1, :],
            lo_t[..., 2, :],
            out_t,
            prev_raw,
            carry_grad,
            d_t,
        )
        return (next_grad, prev_raw), (dx_t, dlo_t)

    xs_bwd: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array | None] = (
        dy,
        x,
        lo,
        h_prev,
        done_shifted if has_done else None,
    )
    (dh0, _), (dx, dlo) = jax.lax.scan(
        bwd_step,
        (jnp.zeros_like(last_out), last_out),
        xs_bwd,
        reverse=True,
        unroll=_mingru_scan_unroll(x),
    )
    return dx, dlo.reshape(layer_out.shape), dh0, None


_mingru_seq_layer.defvjp(_mingru_seq_layer_fwd, _mingru_seq_layer_bwd)


@Model.register("MinGRUActorCritic")
class MinGRUActorCritic(Model):
    """A recurrent actor-critic with an MLP encoder and a MinGRU torso.

    This model uses the MinGRU architecture (https://arxiv.org/abs/2410.01201)
    with a pure-JAX fused-step sequence recurrence and analytical reverse-mode
    VJP. Sequence mode uses ``initial_carry`` when provided, otherwise zeros.
    ``done[t]`` cuts the carry connection into step ``t+1``; the mask is
    shifted internally. Sequence evaluation leaves the persistent rollout carry
    unchanged.

    Parameters
    ----------
    observation_space_size : int
        Flattened observation size (``obs_dim``).
    action_space_size : int
        Number of action dimensions (for continuous) or number of discrete actions.
    key : nnx.Rngs
        Random number generator(s) for parameter initialization.
    hidden_features : int
        Width of the encoder output.
    gru_features : int
        MinGRU hidden size. Also the feature size consumed by the policy and value heads.
    num_layers : int
        Number of MinGRU layers.
    activation : Callable
        Activation function applied inside the encoder.
    action_space : distrax.Bijector | ActionSpace | None
        Bijector to constrain the policy probability distribution (continuous only).
    remat : bool
        Accepted for interface compatibility. Unused.
    actor_sigma_head : bool
        If ``True``, a learned head on the MinGRU output produces the
        standard deviation. Otherwise the model uses an independent log-std
        parameter. Only used for continuous actions.
    carry_leading_shape : tuple[int, ...]
        Leading dimensions for the persistent carry tensor ``h``.
    discrete : bool
        If True, use a categorical distribution for discrete actions.
    """

    __slots__ = ()

    def __init__(
        self,
        observation_space_size: int,
        action_space_size: int,
        key: nnx.Rngs,
        hidden_features: int = 128,
        gru_features: int = 128,
        num_layers: int = 4,
        activation: Callable[..., Any] = nnx.identity,
        action_space: distrax.Bijector | ActionSpace | None = None,
        remat: bool = False,
        actor_sigma_head: bool = False,
        carry_leading_shape: tuple[int, ...] = (),
        discrete: bool = False,
    ):
        super().__init__()
        self.obs_dim = int(observation_space_size)
        self.action_space_size = int(action_space_size)
        self.hidden_features = int(hidden_features)
        self.gru_features = int(gru_features)
        self.num_layers = int(num_layers)
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        self.activation = activation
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

        self.proj_in: nnx.Linear | None
        if self.hidden_features != self.gru_features:
            self.proj_in = nnx.Linear(
                self.hidden_features,
                self.gru_features,
                kernel_init=nnx.initializers.orthogonal(jnp.sqrt(2.0)),
                bias_init=nnx.initializers.constant(0.0),
                rngs=key,
            )
        else:
            self.proj_in = None

        def init_kernel(rng: jax.Array) -> jax.Array:
            k = jax.random.split(rng, self.num_layers)
            return jax.vmap(
                lambda r: nnx.initializers.orthogonal(1.0)(
                    r,
                    shape=(self.gru_features, 3 * self.gru_features),
                    dtype=jnp.result_type(float),
                )
            )(k)

        self.mingru_kernel = nnx.Param(init_kernel(key()))

        self._init_policy_head(
            in_features=self.gru_features,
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
            in_features=self.gru_features,
            out_features=self.action_space_size + 1,
            kernel_init=fused_init,
            bias_init=nnx.initializers.constant(0.0),
            rngs=key,
        )

        H = int(self.gru_features)
        L = int(self.num_layers)
        lead = tuple(carry_leading_shape)
        self.h = nnx.Variable(jnp.zeros((*lead, L, H), dtype=float))

    @property
    def observation_space_size(self) -> int:
        return self.obs_dim

    @property
    def carry_leading_shape(self) -> tuple[int, ...]:
        return self.h[...].shape[:-2]

    @partial(jax.named_call, name="MinGRUActorCritic.reset")
    def reset(self, shape: tuple[int, ...], mask: jax.Array | None = None) -> None:
        target_shape = (*shape[:-1], self.num_layers, self.gru_features)

        if self.h[...].shape != target_shape:
            self.h.set_value(jnp.zeros(target_shape, dtype=float))
            return

        if mask is None:
            self.h.set_value(jnp.zeros_like(self.h[...]))
            return

        mask = mask.reshape(mask.shape + (1,) * (self.h[...].ndim - mask.ndim))
        self.h.set_value(jnp.where(mask, 0.0, self.h[...]))

    @property
    def carry(self) -> Any:
        return self.h[...]

    @partial(jax.named_call, name="MinGRUActorCritic.__call__")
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

        feats = self.encoder(x)
        if self.proj_in is not None:
            feats = self.proj_in(feats)

        h = feats
        perturbed_features = None
        if perturbed_x is not None:
            perturbed_features = self.encoder(perturbed_x)
            if self.proj_in is not None:
                perturbed_features = self.proj_in(perturbed_features)

        h_out: Any
        if sequence:
            initial_carry = kwargs.get("initial_carry", None)
            done = kwargs.get("done", None)
            has_done = done is not None
            d_shifted: jax.Array = (
                jnp.concatenate([jnp.zeros_like(done[:1]), done[:-1]], axis=0)
                if done is not None
                else jnp.zeros((1,), dtype=bool)
            )

            def scan_layer_seq(
                out_h_seq: Any, xs: tuple[jax.Array, jax.Array]
            ) -> tuple[Any, None]:
                if perturbed_x is not None:
                    out_h_seq, perturbed_h_seq = out_h_seq
                layer_kernel, layer_carry = xs
                layer_out = out_h_seq @ layer_kernel

                if perturbed_x is None:
                    out_h_seq = _mingru_seq_layer(
                        out_h_seq, layer_out, layer_carry, d_shifted, has_done
                    )
                    return out_h_seq, None

                hidden, gate, proj = jnp.split(layer_out, 3, axis=-1)
                w = jax.nn.sigmoid(gate)
                a = 1.0 - w
                if has_done:
                    a = jnp.where(d_shifted[..., None], 0.0, a)
                out = _linear_recurrence(a, w * _g(hidden), layer_carry)
                out_h_seq = _highway(out_h_seq, out, proj)

                # Each perturbation sees only clean history.
                previous = jnp.concatenate([layer_carry[None], out[:-1]], axis=0)
                if has_done:
                    previous = jnp.where(d_shifted[..., None], 0.0, previous)
                noisy_hidden, noisy_gate, noisy_proj = jnp.split(
                    perturbed_h_seq @ layer_kernel, 3, axis=-1
                )
                weight = jax.nn.sigmoid(noisy_gate)
                noisy_out = (1.0 - weight) * previous + weight * _g(noisy_hidden)
                perturbed_h_seq = _highway(perturbed_h_seq, noisy_out, noisy_proj)
                return (out_h_seq, perturbed_h_seq), None

            if initial_carry is not None:
                carry_in_t = jnp.moveaxis(initial_carry, -2, 0)
            else:
                carry_in_t = jnp.zeros(
                    (self.num_layers, *h.shape[1:-1], self.gru_features)
                )

            h_out, _ = jax.lax.scan(
                scan_layer_seq,
                h if perturbed_x is None else (h, perturbed_features),
                (self.mingru_kernel[...], carry_in_t),
                unroll=self.num_layers,
            )
            if perturbed_x is not None:
                h_out, perturbed_features = h_out

        else:
            batch = h.shape[:-1]
            target = (*batch, self.num_layers, self.gru_features)

            if self.h[...].shape != target:
                self.h.set_value(jnp.zeros(target, dtype=float))

            def scan_layer_step(
                out_h: jax.Array, xs: tuple[jax.Array, jax.Array]
            ) -> tuple[jax.Array, jax.Array]:
                layer_kernel, layer_carry = xs
                layer_out = out_h @ layer_kernel
                hidden, gate, proj = jnp.split(layer_out, 3, axis=-1)

                w = jax.nn.sigmoid(gate)
                out = (1.0 - w) * layer_carry + w * _g(hidden)

                out_h = _highway(out_h, out, proj)
                return out_h, out

            # carry_in has shape [*batch, num_layers, gru_features]
            # we need to iterate over num_layers, so move num_layers to axis 0
            carry_in_t = jnp.moveaxis(self.h[...], -2, 0)

            h_out, carry_out_t = jax.lax.scan(
                scan_layer_step,
                h,
                (self.mingru_kernel[...], carry_in_t),
                unroll=self.num_layers,
            )
            self.h.set_value(jnp.moveaxis(carry_out_t, 0, -2))

        fused = self.fused_head(h_out)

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
            pi = distrax.MultivariateNormalDiag(
                fused[..., :-1], self.actor_sigma(h_out)
            )
            return Transformed(pi, self.bij), fused[..., -1:], perturbed_output


__all__ = ["MinGRUActorCritic"]
