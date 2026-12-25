# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""PufferTrainer and ProteinSweep on PufferLib 4; skipped without it."""

import jax
import pytest

import jaxdem.rl as rl
from jaxdem.rl.env_wrappers import _wrap_env
from jaxdem.rl.trainers.protein_sweep import ProteinOptimizer
from jaxdem.rl.trainers.puffer_trainer import _sample_logits

pytest.importorskip("pufferlib")
torch = pytest.importorskip("torch")

LR = rl.SweepParam("train.learning_rate", "log_normal", 1e-3, 1e-1, 1e-2)


def test_training_pass_reproduces_the_rollout_across_time_limits() -> None:
    env = rl.Environment.create("singleNavigator", max_steps=5)
    # With no reward, what a step holds is the bootstrap of its time limit.
    with rl.PufferTrainer.create(
        env,
        num_envs=4,
        num_steps_epoch=16,
        num_epochs=1,
        hidden_size=16,
        gamma=0.9,
        reward_scale=0.0,
    ) as trainer:
        run = trainer._trainer
        run.evaluate()
        actions = run.actions.transpose(0, 1).reshape(-1, run.actions.shape[-1])
        with torch.no_grad():
            logits, values = run.policy(run.observations.transpose(0, 1).contiguous())
            _, logprobs, _ = _sample_logits(logits, actions)

        assert run.dones.sum() > 0
        torch.testing.assert_close(run.rewards, 0.9 * run.values * run.dones)
        torch.testing.assert_close(values, run.values.T, atol=1e-5, rtol=0)
        torch.testing.assert_close(
            logprobs.reshape(4, 16), run.logprobs.T, atol=1e-5, rtol=0
        )


def test_sweep_goes_on_when_the_first_trials_fail() -> None:
    stops = []

    def evaluate(params, should_stop):
        stops.append(should_stop(-1.0, 100.0))
        if len(stops) <= 3:
            raise RuntimeError("diverged")
        return {"score": 0.5, "cost": 1.0}

    result = rl.ProteinSweep(
        rl.Environment.create("singleNavigator"),
        [LR],
        evaluate_fn=evaluate,
        cost_param=None,
        max_runs=5,
        num_random_samples=1,
        early_stop=False,
        use_gpu=False,
    ).run(verbose=False)

    assert [t.is_failure for t in result.trials] == [True, True, True, False, False]
    assert not any(stops)


def test_logit_scores_come_back_as_probabilities() -> None:
    with ProteinOptimizer(
        [LR], cost_param=None, metric_distribution="logit", use_gpu=False
    ) as opt:
        opt.observe(opt.default_point()[0], 0.9, 1.0)
        assert opt.pareto_frontier()[0].score == pytest.approx(0.9)


def _without_last_agent(env):
    def transform(name, fn):
        if name != "agent_mask":
            return fn
        return jax.jit(lambda e: fn(e).at[-1].set(False))

    return _wrap_env(env, transform, prefix="Masked")


def test_inactive_agents_take_no_part_in_the_update() -> None:
    env = _without_last_agent(rl.Environment.create("multiNavigator", max_steps=8))

    def update(garbage):
        torch.manual_seed(0)
        with rl.PufferTrainer.create(
            env, num_envs=4, num_steps_epoch=16, num_epochs=1, hidden_size=16
        ) as trainer:
            run = trainer._trainer
            run.evaluate()
            off = run.masks == 0
            assert off.any() and not off.all()
            if garbage:
                run.observations[off] = 10.0
                run.rewards[off] = 10.0
                run.values[off] = -10.0
            torch.manual_seed(1)
            run.train()
            return [p.detach().clone() for p in run.policy.parameters()], run.losses

    torch.testing.assert_close(update(True), update(False))


def test_ini_files_layer_as_pufferlib_reads_them(tmp_path) -> None:
    (tmp_path / "default.ini").write_text(
        "[train]\nlearning_rate = 0.015\n"
        "[sweep.train.learning_rate]\ndistribution = log_normal\nmin = 1e-5\nmax = 0.1\n"
        "[sweep.vec.num_buffers]\ndistribution = uniform\nmin = 1\nmax = 8\n"
    )
    (tmp_path / "env.ini").write_text(
        "[train]\nlearning_rate = 0.02\n[sweep.metric]\nname = score\n"
    )
    (param,) = rl.SweepParam.from_puffer_ini(
        [tmp_path / "default.ini", tmp_path / "env.ini"]
    )
    assert (param.name, param.default) == ("train.learning_rate", 0.02)
