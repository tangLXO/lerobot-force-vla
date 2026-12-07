"""Causal and reward regressions for the independent simulator and SAC study."""

import importlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def stage(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples/force_student"))
    return importlib.import_module("stage9r_env")


def test_forked_same_contact_has_no_effect_before_the_delayed_command(stage):
    evidence = stage.validation_evidence()
    assert evidence["decision_period_ms"] == 20
    assert evidence["raw_period_ms"] == 2.5
    assert evidence["receipt_after_anchor_ms"] == pytest.approx(0.3)
    assert evidence["first_detectable_force_difference_ms_after_anchor"] == pytest.approx(12)
    assert evidence["max_pre_effect_difference_N"] == 0
    assert min(evidence["close_minus_hold_at_100ms_N"]) > 0.24
    assert max(evidence["open_minus_hold_at_100ms_N"]) < -0.24


def test_transition_switch_uses_old_reward_and_new_goal_at_same_boundary(stage):
    case = stage.Case(stage.SINGLE[0], 0.22, 3, 5, 0, 19)
    env = stage.ContactEnv([case], settings=replace(stage.PLANT, ticks=3), switch_tick=1)
    obs = env.batch
    original = stage.encode(obs).copy()
    first = env.step([9.0])
    assert first.proposed_deg[0] == 9
    assert first.submitted_deg[0] == pytest.approx(2.4)
    assert first.projected[0] and not first.terminated[0]
    assert first.target_n[0] == obs.target_n[0] == 3
    assert first.next_batch.target_n[0] == 5
    assert first.next_batch.prev_feedback_delta_deg[0] == pytest.approx(first.submitted_deg[0])
    assert first.end_ns[0] == first.next_batch.anchor_ns[0]
    assert first.start_ns[0] < first.receipt_ns[0] < first.raw_ns[0, 0]
    assert np.all(first.raw_ns > first.start_ns[:, None])
    assert np.all(first.raw_arrival_ns <= first.end_ns[:, None])
    assert np.all(first.next_batch.command_time_ns <= first.end_ns[:, None])
    # Advancing the plant must not retroactively change a decision or its goal.
    np.testing.assert_array_equal(stage.encode(obs), original)
    expected = stage.score_reward(
        first.raw_force,
        np.array([3.0]),
        first.submitted_deg,
        obs.prev_feedback_delta_deg,
        first.terminated,
    )
    assert first.reward[0] == pytest.approx(expected[0])
    second = env.step([0.0])
    assert second.start_ns[0] == first.end_ns[0]
    assert second.target_n[0] == 5
    last = env.step([0.0])
    assert last.truncated[0] and last.bootstrap[0] and not last.terminated[0]
    reset = stage.ContactEnv([case])
    np.testing.assert_array_equal(stage.encode(reset.batch), original)


def test_terminal_reward_stops_at_first_native_crossing_and_cannot_bootstrap(stage):
    case = stage.Case(stage.SINGLE[0], 1.60, 5, 3, 0, 507)
    env = stage.ContactEnv([case])
    for _ in range(env.settings.ticks):
        terminal = env.step([2.4])
        if terminal.terminated[0]:
            break
    assert terminal.terminated[0] and not terminal.truncated[0] and not terminal.bootstrap[0]
    assert terminal.reward[0] == stage.REWARD.failure < 0
    assert terminal.raw_force[terminal.raw_mask][-1].max() > stage.PLANT.finger_limit_n
    assert terminal.raw_arrival_ns[terminal.raw_mask][-1] == terminal.end_ns[0]
    next_move = env.step([2.4])
    assert not (next_move.submitted_mask[0] or next_move.bootstrap[0] or next_move.raw_mask.any())
    assert next_move.reward[0] == 0


def test_reward_favors_tracking_over_idle_overgrip_and_action_chatter(stage):
    bench = importlib.import_module("stage9r_protocol")
    case = stage.Case(stage.SINGLE[0], 0.22, 3, 5, 1, 66)
    tuned = bench.evaluate([case], lambda n: bench.classic(n, [1.25, 36]))[0]
    idle = bench.evaluate([case], lambda n: lambda _: np.zeros(n))[0]
    crush = bench.evaluate([case], lambda n: lambda _: np.full(n, 2.4))[0]
    assert tuned["reward_sum"] > idle["reward_sum"] > crush["reward_sum"]
    assert not tuned["failed"] and idle["failed"] and crush["protection"]
    raw = np.full((1, 8, 2), 3.0)

    def scorer(submitted, previous):
        return stage.score_reward(
            raw,
            np.array([3.0]),
            np.array([submitted]),
            np.array([previous]),
            np.array([False]),
        )[0]

    assert scorer(0.0, 0.0) > scorer(0.2, 0.2) > scorer(0.2, -0.2)


def test_same_submitted_action_has_same_reward_despite_projection(stage):
    case = stage.Case(stage.SINGLE[0], 0.22, 3, 5, 0, 19)
    step = stage.ContactEnv([case] * 3).step([2.4, 2.5, np.float32(2.4)])
    np.testing.assert_array_equal(step.submitted_deg, np.repeat(step.submitted_deg[0], 3))
    np.testing.assert_array_equal(step.raw_force, np.repeat(step.raw_force[:1], 3, axis=0))
    np.testing.assert_array_equal(step.reward, np.repeat(step.reward[0], 3))
    np.testing.assert_array_equal(step.projected, [False, True, False])


def test_switch_report_distinguishes_first_confirmation_and_late_relapse(stage):
    bench = importlib.import_module("stage9r_protocol")
    case = stage.Case(stage.SINGLE[0], 0.22, 3, 5, 0, 19)
    env = stage.ContactEnv([case])
    target = np.where(np.arange(stage.PLANT.ticks) < stage.SWITCH_TICK, 3.0, 5.0)
    raw = np.broadcast_to(target[:, None, None], (stage.PLANT.ticks, 8, 2)).copy()
    raw[235:275] += 0.6
    row = bench.score(
        case,
        env,
        target,
        raw,
        np.ones_like(raw[:, :, 0], dtype=bool),
        np.zeros(len(raw)),
        np.zeros(len(raw), dtype=bool),
        np.zeros(len(raw)),
        False,
    )
    assert row["switch_s"] == pytest.approx(0.22)
    assert row["switch_final_entry_s"] == pytest.approx(1.32)
    assert row["switch_final_confirm_s"] == pytest.approx(1.52)
    assert row["switch_relapsed"]
    assert row["switch_out_of_band_fraction"] == pytest.approx(40 / 90)


def test_common_bc_bounded_residual_and_critic_use_the_physical_action(stage):
    rl = importlib.import_module("stage9r_sac")
    case = stage.Case(stage.SINGLE[0], 1.60, 5, 3, 0, 507)
    env = stage.ContactEnv([case])
    state = torch.from_numpy(stage.encode(env.batch))
    dim = state.shape[1]
    bc = rl.Actor(dim)
    full = rl.Actor(dim, bc=bc)
    residual = rl.Actor(dim, bc=bc, residual=True)
    torch.testing.assert_close(bc(state), full(state), atol=1e-7, rtol=0)
    torch.testing.assert_close(bc(state), residual(state), atol=1e-7, rtol=0)
    rng = torch.Generator().manual_seed(91)
    with torch.no_grad():
        samples, logp = residual.sample(state.repeat(128, 1), rng)
        assert ((samples - bc(state)).abs() <= rl.OPTIM.residual_deg / stage.PLANT.max_increment_deg).all()
        assert torch.isfinite(logp).all()
    replay = rl.Replay(300, dim)
    while True:
        move = env.step([9.0])
        successor = torch.from_numpy(stage.encode(move.next_batch))
        replay.append(state, move, successor, 0, env.tick - 1)
        state = successor
        if move.terminated[0]:
            break
    assert torch.all(replay.action[: replay.size] == 1)
    assert np.all(replay.proposed[: replay.size] == 9.0)
    assert replay.continue_[replay.size - 1].item() == 0
    assert replay.next_state[replay.size - 1].count_nonzero().item() == 0
    learner = rl.SAC(residual, dim, 7, replace(rl.OPTIM, batch=16))
    before = {k: v.clone() for k, v in residual.base.state_dict().items()}
    losses = learner.update(replay, actor_enabled=True)
    assert np.isfinite(losses).all() and learner.actor_updates == learner.critic_updates == 1
    for key, value in residual.base.state_dict().items():
        torch.testing.assert_close(before[key], value, atol=0, rtol=0)
