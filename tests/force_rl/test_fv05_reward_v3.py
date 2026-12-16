"""Counterexamples and timing tests for FV05 v3a. No hardware."""

import numpy as np
import pytest

from lerobot.force_rl.fv05_reward_v3 import (
    MS,
    SEC,
    confirm_time,
    reward,
    score,
    score_grasp,
    steady_loss,
    terminate,
)

T = np.arange(2_500_000, 5 * SEC, 2_500_000)
A = np.arange(0, 5 * SEC, 20 * MS)


def stage(values, goal=3.0, initial=2.0, delay=0):
    return score(T, T + delay, np.broadcast_to(values, T.shape), goal, 0, 5 * SEC, A, initial)


def test_speed_dwell_and_peak_are_separate():
    early = stage(2 + np.minimum(1, T / (250 * MS)))
    late = stage(2 + np.minimum(1, T / (800 * MS)))
    assert early.score > late.score and early.confirm_ms < late.confirm_ms
    flash = stage(np.where(T < 180 * MS, 3, 2.8))
    perfect = stage(3)
    assert np.isnan(flash.confirm_ms) and flash.score < perfect.score
    overshoot = stage(3 + 0.2 * (T < 50 * MS))
    undershoot = stage(2 - 0.2 * (T < 50 * MS), 2, 3)
    assert overshoot.parts["P_overshoot"] < perfect.parts["P_overshoot"]
    assert overshoot.score == pytest.approx(undershoot.score)
    assert undershoot.directional_peak_N == pytest.approx(0.2)
    assert stage(2.8, initial=3).directional_peak_N == pytest.approx(0.2)


def test_steady_counterexample_and_quietness():
    assert steady_loss(0.02) < 0.2 * steady_loss(0.20)
    a = stage(3.04)
    b = stage(3 + 0.04 * np.where(np.sin(2 * np.pi * T / SEC * 6) > 0, 1, -1))
    assert a.parts["V_quiet"] > b.parts["V_quiet"] and a.score > b.score
    assert stage(3 + T / SEC / 20).parts["V_quiet"] == pytest.approx(a.parts["V_quiet"])


def test_arrival_anchor_inclusive_and_no_extrapolated_tail():
    f = np.full_like(T, 3)
    u = stage(f, delay=2 * MS)
    assert (u.increments >= 0).all()
    assert u.increments.sum() == pytest.approx(u.score) and u.score <= 1
    assert u.coverage == pytest.approx((T[-1] - T[0]) / (5 * SEC))
    assert u.parts["V_quiet"] == pytest.approx(180 / 181)
    # First two samples settle at 20 ms. A 1 ns delay pushes the credit to the next interval.
    a = T.copy()
    a[:10] = np.maximum(a[:10], 20 * MS)
    before = reward(T, a, f, 3, 0, 5 * SEC, A, 2)
    a[0] += 1
    after = reward(T, a, f, 3, 0, 5 * SEC, A, 2)
    assert before[0] > 0 and after[0] == 0 and before.sum() == pytest.approx(after.sum())


def test_gap_unsorted_bad_clock_and_missing_observations():
    t = np.r_[T[:60], T[70:170]]
    assert confirm_time(t, np.full_like(t, 3), 3) is None
    for invalid in (T[::-1], np.delete(T, slice(20, 28)), T.astype(float), np.r_[T[0], T]):
        with pytest.raises(ValueError):
            score(invalid, invalid, np.full_like(invalid, 3), 3, 0, 5 * SEC, A, 2)
    with pytest.raises(ValueError):
        stage(3, delay=15 * MS)
    with pytest.raises(ValueError):
        stage(3, delay=-1)
    with pytest.raises(ValueError):
        reward(T, T, np.full_like(T, 3), 3, 0, 5 * SEC, A[2:], 2)


def test_attribution_ignores_unmatched_pre_and_post_history():
    changed = stage(np.where((T > 300 * MS) & (T <= 3 * SEC), 3, 3.6))
    perfect = stage(3)
    assert changed.score < perfect.score
    assert changed.window(300 * MS, 3 * SEC) == pytest.approx(perfect.window(300 * MS, 3 * SEC))
    assert changed.window(0, 5 * SEC) == pytest.approx(changed.score)
    assert changed.window(2 * SEC, 2 * SEC + 100 * MS) > 0
    with pytest.raises(ValueError):
        changed.window(4 * SEC, 6 * SEC)


@pytest.mark.parametrize("reason", ["lost_contact", "physical_protection"])
def test_physical_failure_once_with_a_causal_action_only(reason):
    result = terminate(A[:3], A[:3] + MS, 50 * MS, reason)
    assert result.failure and result.episode_end and not result.stage_end and not result.timeout
    assert np.array_equal(result.reward, [0, 0, -1]) and result.usable.sum() == 1
    assert np.all(result.successor_ns == -1)
    assert not terminate([], [], 0, reason).usable.any()
    assert not terminate([0], [MS], 41 * MS, reason).usable.any()
    with pytest.raises(ValueError):
        terminate([0], [MS], MS, reason)


@pytest.mark.parametrize(
    "reason", ["decision_expired", "timeout", "manual_abort", "communication", "missing"]
)
def test_interruption_not_failure(reason):
    result = terminate(A[:3], A[:3] + MS, 50 * MS, reason)
    assert result.episode_end and not result.failure and not result.usable.any()
    assert result.timeout == (reason in ("timeout", "decision_expired"))
    assert not result.reward.any()


def grasp(goals=(2, 3, 2), duration=(5, 5, 8)):
    anchors = np.arange(22 * MS, 18 * SEC, 20 * MS)
    writes = anchors + MS
    boundaries = np.cumsum(duration) * SEC
    edges = np.r_[0, anchors[np.searchsorted(anchors, boundaries[:-1])], 18 * SEC]
    t = np.arange(-100 * MS, 18 * SEC + 50 * MS, 2_500_000)
    force = np.asarray(goals)[np.searchsorted(edges[1:-1], t, side="right")]
    x = np.zeros((len(anchors), 79))
    x[:, 8] = np.asarray(goals)[np.searchsorted(edges[1:-1], anchors, side="right")]
    x[:, :2] = x[:, 8, None]
    return [t, t + MS, force, edges, anchors, writes, x]


@pytest.mark.parametrize(
    "goals,duration",
    [
        ((2,), (18,)),
        ((2, 3, 2), (5, 5, 8)),
        ((3, 2.5, 2, 3), (4, 5, 5, 4)),
        ((2, 2.5, 3, 2), (4, 4, 4, 6)),
    ],
)
def test_complete_grasps_cut_bootstrap_and_keep_unit_returns(goals, duration):
    data = grasp(goals, duration)
    results = score_grasp(*data)
    assert len(results) == len(goals)
    assert sum(len(r.increments) for r in results) == len(data[4])
    for i, r in enumerate(results):
        assert 0.9 < r.score <= 1
        assert r.increments.sum() == pytest.approx(r.score)
        clock = r.clock(episode_end=i == len(goals) - 1)
        assert clock.stage_end and clock.episode_end == (i == len(goals) - 1)
        assert np.array_equal(clock.reward_end_ns[:-1], clock.successor_ns[:-1])
        assert clock.successor_ns[-1] == -1 and clock.reward_end_ns[-1] == data[3][i + 1]


@pytest.mark.parametrize("kind", ["length", "missing", "late", "goal", "repeat", "write", "width"])
def test_grasp_integrity(kind):
    data = grasp()
    _, _, _, edges, anchors, writes, x = data
    cut = np.searchsorted(anchors, edges[1])
    if kind == "length":
        edges[-1] -= 1
    elif kind == "missing":
        edges[1] += 1
    elif kind == "late":
        edges[1] += 20 * MS
        x[cut, 8] = 2
    elif kind == "goal":
        x[cut, 8] = 10
    elif kind == "repeat":
        x[:, 8] = 2
    elif kind == "write":
        writes[1] = anchors[2]
    else:
        data[-1] = x[:, :-1]
    with pytest.raises(ValueError):
        score_grasp(*data)
