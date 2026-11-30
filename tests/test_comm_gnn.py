# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Tests for CommGNNActorCritic spatial attention, relay, CAPS, and PPO."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

import jaxdem.rl as rl
from jaxdem.rl.models import CommGNNActorCritic, build_comm_graph
from jaxdem.rl.trainers.ppo_trainer import PPOTrainer


def _make_comm_model(**overrides):
    defaults = dict(
        observation_space_size=6,
        action_space_size=2,
        key=nnx.Rngs(7),
        hidden_features=16,
        comm_features=8,
        top_k=3,
        comm_range=4.0,
        num_heads=4,
        num_layers=2,
        spatial_dim=2,
        action_space=rl.ActionSpace.create("MaxNorm", max_norm=2.0),
    )
    defaults.update(overrides)
    return CommGNNActorCritic(**defaults)


def test_agent_count_independence_zero_neighbors_and_inactive_mask():
    model = _make_comm_model(top_k=4, comm_range=2.0)
    graph_def, state = nnx.split(model)

    def loss_fn(st, obs, pos, agent_mask):
        cur = nnx.merge(graph_def, st, copy=True)
        pi, val = cur(obs, sequence=True, pos=pos, agent_mask=agent_mask)
        return jnp.mean(cur.policy_output(pi) ** 2) + jnp.mean(val**2)

    # Single agent (A=1), fewer agents than top_k (A=3), and A=5 all out of range.
    obs_alone = jax.random.normal(jax.random.key(0), (4, 1, 6))
    obs_5 = jnp.broadcast_to(obs_alone, (4, 5, 6))
    pos_5_far = jnp.broadcast_to(
        jnp.arange(5, dtype=jnp.float32)[:, None] * jnp.array([[10.0, 0.0]]),
        (4, 5, 2),
    )
    cases = [
        (obs_alone, jnp.zeros((4, 1, 2)), jnp.ones((4, 1), dtype=bool)),
        (
            jax.random.normal(jax.random.key(1), (4, 3, 6)),
            jnp.broadcast_to(
                jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.5]]), (4, 3, 2)
            ),
            jnp.ones((4, 3), dtype=bool),
        ),
        (obs_5, pos_5_far, jnp.ones((4, 5), dtype=bool)),
    ]
    for obs, pos, mask in cases:
        loss, grads = jax.value_and_grad(loss_fn)(state, obs, pos, mask)
        assert jnp.isfinite(loss)
        for leaf in jax.tree.leaves(grads):
            assert np.isfinite(leaf).all()

    # Exact consistency: an isolated agent in A=5 must match A=1 identically
    # (no ghost bias when zero neighbors are in range).
    pi_1, val_1 = model(obs_alone, sequence=True, pos=jnp.zeros((4, 1, 2)))
    pi_5, val_5 = model(obs_5, sequence=True, pos=pos_5_far)
    np.testing.assert_allclose(
        model.policy_output(pi_5)[:, 0], model.policy_output(pi_1)[:, 0], atol=1e-6
    )
    np.testing.assert_allclose(val_5[:, 0], val_1[:, 0], atol=1e-6)

    # An inactive neighbor sitting on top of agent 0 must have zero influence.
    obs_a = jax.random.normal(jax.random.key(3), (3, 4, 6))
    obs_b = obs_a.at[:, 1, :].set(obs_a[:, 1, :] + 50.0)
    pos = jnp.broadcast_to(
        jnp.array([[0.0, 0.0], [0.1, 0.0], [1.0, 0.0], [10.0, 0.0]]), (3, 4, 2)
    )
    mask = jnp.broadcast_to(jnp.array([True, False, True, True]), (3, 4))
    pi_a, val_a = model(obs_a, sequence=True, pos=pos, agent_mask=mask)
    pi_b, val_b = model(obs_b, sequence=True, pos=pos, agent_mask=mask)
    np.testing.assert_allclose(
        model.policy_output(pi_a)[:, 0], model.policy_output(pi_b)[:, 0], atol=1e-6
    )
    np.testing.assert_allclose(val_a[:, 0], val_b[:, 0], atol=1e-6)


def test_topk_range_who_where_sensitivity_and_permutation_equivariance():
    model = _make_comm_model(top_k=2, comm_range=3.0)
    obs = jax.random.normal(jax.random.key(10), (1, 5, 6))
    # Agent 0 at origin:
    # - agent 1 at dist 1.0 (in top-2 & range)
    # - agent 2 at dist 2.0 (in top-2 & range)
    # - agent 3 at dist 2.5 (in range, outside top-2)
    # - agent 4 at dist 5.0 (outside range)
    pos = jnp.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [-2.5, 0.0], [5.0, 0.0]]])
    mask = jnp.ones((1, 5), dtype=bool)

    pi0, val0 = model(obs, sequence=True, pos=pos, agent_mask=mask)
    out0 = model.policy_output(pi0)[0, 0]

    # Agents outside top-k (3) or outside comm_range (4) cannot affect agent 0.
    obs_far = obs.at[:, 3:, :].set(obs[:, 3:, :] + 25.0)
    pi_far, val_far = model(obs_far, sequence=True, pos=pos, agent_mask=mask)
    np.testing.assert_allclose(model.policy_output(pi_far)[0, 0], out0, atol=1e-6)
    np.testing.assert_allclose(val_far[0, 0], val0[0, 0], atol=1e-6)

    # Changing a top-k in-range neighbor's content ("who") changes agent 0.
    obs_who = obs.at[:, 1, :].set(obs[:, 1, :] + 3.0)
    pi_who, _ = model(obs_who, sequence=True, pos=pos, agent_mask=mask)
    assert not np.allclose(model.policy_output(pi_who)[0, 0], out0, atol=1e-5)

    # Moving a top-k in-range neighbor's position ("where") changes agent 0.
    pos_where = pos.at[:, 1, :].set(jnp.array([0.0, -1.0]))
    pi_where, _ = model(obs, sequence=True, pos=pos_where, agent_mask=mask)
    assert not np.allclose(model.policy_output(pi_where)[0, 0], out0, atol=1e-5)

    # Permutation equivariance over agent ordering.
    perm = jnp.array([3, 0, 4, 2, 1])
    pi_p, val_p = model(
        obs[:, perm], sequence=True, pos=pos[:, perm], agent_mask=mask[:, perm]
    )
    np.testing.assert_allclose(
        model.policy_output(pi_p),
        model.policy_output(pi0)[:, perm],
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_allclose(val_p, val0[:, perm], rtol=1e-5, atol=1e-6)


def test_store_and_forward_relay_across_space_and_time():
    """Agent B talks to A at t=0; A moves to C at t=1 (B and C never meet)."""
    model = _make_comm_model(top_k=2, comm_range=2.0, num_layers=2)
    obs = jax.random.normal(jax.random.key(40), (2, 3, 6))
    obs_b_changed = obs.at[0, 1, :].set(obs[0, 1, :] + 10.0)
    # t=0: A(0) & B(1) within range 1.0, C(2) far away at x=20.
    # t=1: A(0) moved to x=19 (within 1.0 of C), far from B at x=0.
    pos = jnp.array(
        [
            [[0.0, 0.0], [1.0, 0.0], [20.0, 0.0]],
            [[19.0, 0.0], [0.0, 0.0], [20.0, 0.0]],
        ]
    )
    mask = jnp.ones((2, 3), dtype=bool)
    done_none = jnp.zeros((2, 3), dtype=bool)

    _, val0 = model(obs, sequence=True, pos=pos, agent_mask=mask, done=done_none)
    _, val1 = model(
        obs_b_changed, sequence=True, pos=pos, agent_mask=mask, done=done_none
    )
    # C (agent 2) at t=0 has no neighbors, so it cannot be affected at t=0.
    np.testing.assert_allclose(val1[0, 2], val0[0, 2], atol=1e-6)
    # At t=1, A relays B's t=0 information via its recurrent memory to C.
    assert not np.allclose(val1[1, 2], val0[1, 2], atol=1e-4)

    # Resetting A after t=0 wipes its stored message before A meets C.
    done_reset_a = jnp.array([[True, False, False], [False, False, False]])
    _, val0_r = model(obs, sequence=True, pos=pos, agent_mask=mask, done=done_reset_a)
    _, val1_r = model(
        obs_b_changed, sequence=True, pos=pos, agent_mask=mask, done=done_reset_a
    )
    np.testing.assert_allclose(val1_r[1, 2], val0_r[1, 2], atol=1e-6)


@pytest.mark.parametrize("num_layers", [1, 2])
def test_sequence_and_spatial_caps_match_single_step_rollout_gradients(num_layers):
    model = _make_comm_model(top_k=2, comm_range=4.0, num_layers=num_layers)
    T, E, A = 5, 2, 4
    obs = jax.random.normal(jax.random.key(20), (T, E, A, 6))
    perturbed = obs + 0.1 * jax.random.normal(jax.random.key(21), obs.shape)
    pos = jax.random.uniform(jax.random.key(22), (T, E, A, 2), minval=0.0, maxval=5.0)
    done = jax.random.bernoulli(jax.random.key(23), 0.2, (T, E, A))
    agent_mask = jnp.ones((T, E, A), dtype=bool)
    comm_graph = build_comm_graph(pos, agent_mask, top_k=2, comm_range=4.0)

    model.reset(obs[0].shape)
    model.h[...] = jnp.full_like(model.h[...], 0.25)
    graph_def, state = nnx.split(model)

    def eval_caps(st, paired):
        cur = nnx.merge(graph_def, st, copy=True)
        if paired:
            pi, val, noisy = cur.policy_with_perturbation(
                obs,
                perturbed,
                initial_carry=cur.carry,
                done=done,
                graph=comm_graph,
                agent_mask=agent_mask,
            )
            clean = cur.policy_output(pi)
        else:
            cleans, vals, noisys = [], [], []
            for t in range(T):
                g_t = jax.tree.map(lambda x: x[t], comm_graph)
                probe = nnx.merge(graph_def, nnx.state(cur), copy=True)
                n_pi, _ = probe(
                    perturbed[t], sequence=False, graph=g_t, agent_mask=agent_mask[t]
                )
                noisys.append(probe.policy_output(n_pi))
                pi_t, val_t = cur(
                    obs[t], sequence=False, graph=g_t, agent_mask=agent_mask[t]
                )
                cleans.append(cur.policy_output(pi_t))
                vals.append(val_t)
                cur.reset(obs[t].shape, mask=done[t])
            clean, val, noisy = map(jnp.stack, (cleans, vals, noisys))
        loss = jnp.sum((noisy - clean) ** 2) + 0.2 * jnp.sum(val**2)
        return loss, (clean, val, noisy)

    with jax.default_matmul_precision("highest"):
        actual = jax.jit(jax.value_and_grad(eval_caps, has_aux=True), static_argnums=1)(
            state, True
        )
        expected = jax.value_and_grad(eval_caps, has_aux=True)(state, False)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert np.isfinite(a).all()
        np.testing.assert_allclose(a, b, rtol=3e-5, atol=1e-6)


def test_ppo_trainer_end_to_end_multi_and_single_agent_with_caps():
    env_m = rl.Environment.create("multiNavigator", N=6)
    model_m = CommGNNActorCritic(
        observation_space_size=env_m.observation_space_size,
        action_space_size=env_m.action_space_size,
        key=nnx.Rngs(30),
        hidden_features=32,
        comm_features=12,
        top_k=3,
        comm_range=8.0,
        num_heads=4,
        num_layers=2,
        spatial_dim=2,
        action_space=rl.ActionSpace.create("MaxNorm", max_norm=3.0),
    )
    # Non-divisible num_minibatches (3 over num_envs=4) exercises env-grouped masking.
    tr_m = PPOTrainer.Create(
        env=env_m,
        model=model_m,
        num_envs=4,
        num_steps_epoch=4,
        num_minibatches=3,
        minibatch_size=24,
        caps_temporal_coeff=0.05,
        caps_spatial_coeff=0.05,
    )
    before = jax.tree.leaves(nnx.state(tr_m.model, nnx.Param))
    tr_m, td_m, metrics_m = tr_m.epoch(tr_m, jnp.asarray(0))
    assert td_m.value.shape == (4, 24)
    assert all(jnp.all(jnp.isfinite(v)) for v in metrics_m.values())
    after = jax.tree.leaves(nnx.state(tr_m.model, nnx.Param))
    assert any(not np.array_equal(a, b) for a, b in zip(before, after, strict=True))

    # Same class on single-agent env (A=1, zero neighbors in sight).
    env_s = rl.Environment.create("singleNavigator")
    model_s = CommGNNActorCritic(
        observation_space_size=env_s.observation_space_size,
        action_space_size=env_s.action_space_size,
        key=nnx.Rngs(31),
        hidden_features=32,
        comm_features=12,
        top_k=4,
        comm_range=8.0,
        num_heads=4,
        num_layers=1,
        spatial_dim=2,
        action_space=rl.ActionSpace.create("MaxNorm", max_norm=3.0),
    )
    tr_s = PPOTrainer.Create(
        env=env_s,
        model=model_s,
        num_envs=4,
        num_steps_epoch=4,
        num_minibatches=2,
        caps_spatial_coeff=0.05,
    )
    tr_s, _, metrics_s = tr_s.epoch(tr_s, jnp.asarray(0))
    assert all(jnp.all(jnp.isfinite(v)) for v in metrics_s.values())


def test_env_step_and_trajectory_rollout_drive_comm_gnn_with_live_graph():
    from jaxdem import utils
    from jaxdem.rl.env_wrappers import vectorise_env

    env = rl.Environment.create("multiNavigator", N=4)
    env = vectorise_env(env, n=2)
    env0 = env.reset(env, jax.random.split(jax.random.key(50), 2))

    # Build two identical-weight models differing only in comm_range (active vs 0).
    m_comm = CommGNNActorCritic(
        observation_space_size=env.observation_space_size,
        action_space_size=env.action_space_size,
        key=nnx.Rngs(51),
        hidden_features=16,
        comm_features=8,
        top_k=3,
        comm_range=100.0,
        num_heads=4,
        num_layers=1,
        spatial_dim=2,
        action_space=rl.ActionSpace.create("MaxNorm", max_norm=3.0),
    )
    m_comm.eval()
    m_comm.reset((2, 4, 1))
    gd_comm, gs_comm = nnx.split(m_comm)

    m_nocomm = CommGNNActorCritic(
        observation_space_size=env.observation_space_size,
        action_space_size=env.action_space_size,
        key=nnx.Rngs(51),
        hidden_features=16,
        comm_features=8,
        top_k=3,
        comm_range=0.0,
        num_heads=4,
        num_layers=1,
        spatial_dim=2,
        action_space=rl.ActionSpace.create("MaxNorm", max_norm=3.0),
    )
    m_nocomm.eval()
    m_nocomm.reset((2, 4, 1))
    gd_nocomm, gs_nocomm = nnx.split(m_nocomm)

    env_comm, _, _ = utils.env_step(
        env0,
        rl.Model.act,
        jax.random.key(52),
        gs_comm,
        graphdef=gd_comm,
        n=3,
        skip_frames=2,
    )
    env_nocomm, _, _ = utils.env_step(
        env0,
        rl.Model.act,
        jax.random.key(52),
        gs_nocomm,
        graphdef=gd_nocomm,
        n=3,
        skip_frames=2,
    )
    # If env_step forwarded the live environment and built CommGraph, active
    # communication must change the applied actions relative to range=0.
    assert not np.allclose(
        env_comm.env_params["applied_action"],
        env_nocomm.env_params["applied_action"],
        atol=1e-5,
    )

    env_traj_final, _, _, traj = utils.env_trajectory_rollout(
        env0,
        rl.Model.act,
        jax.random.key(52),
        gs_comm,
        graphdef=gd_comm,
        n=3,
        stride=1,
        skip_frames=2,
    )
    np.testing.assert_allclose(
        env_traj_final.state.pos_c, env_comm.state.pos_c, atol=1e-6
    )
    assert traj.state.pos_c.shape == (3, 2, 4, 2)
