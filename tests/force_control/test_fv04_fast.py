"""Time-origin, pairing, submission and abstention rules on an open-start synthetic fixture."""

from __future__ import annotations

import importlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from lerobot.force_student.fv04_scoring import Window, _integrate


@pytest.fixture
def exp(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    return importlib.import_module("fv04_fast")


def test_station_cases_and_input_invariance(exp):
    for part, n in [("train", 216), ("dev", 48), ("check", 720), ("tune", 72)]:
        assert len(exp.design(part)) == n
    c = exp.design("dev")[0]
    d = replace(c, trial=replace(c.trial, target_n=5.75, pulse_sign=1))
    env = exp.Station((c, d))
    b = env.observation()
    x = exp.features(b)
    columns = [j for j in range(79) if j not in (8, 9)]
    np.testing.assert_array_equal(x[0, columns], x[1, columns])
    assert x[0, 8] != x[1, 8]
    assert b.position_mask[0].sum() < 10 and b.command_mask[0].sum() < 10
    np.testing.assert_array_equal(env.reset_residual, 0)
    np.testing.assert_array_equal(env.reset_force, env._force_hist[:, exp.WARM - 8].astype(float).mean(1))
    assert np.all(env.reset_force >= 0.1)
    assert np.all(env.onset <= -8)
    assert np.all(b.position_time_ns[:, -1] == b.anchor_ns - env.age)
    env._force_hist[:, exp.WARM + 1 :] = 7777.0
    env._q_hist[:, exp.WARM + 1 :] = 7777.0
    env._cmd[:, exp.WARM_TICKS :] = 7777.0
    np.testing.assert_array_equal(exp.features(env.observation()), x)


def test_seed_p_from_reset_and_equal_denominators(exp):
    cases = exp.design("dev")[:12]
    t, a = exp.baseline(cases, "fixed", (2.5, 12.0), collect=True)
    g, b = exp.baseline(cases, "adaptive", (1.25, 36.0), 0.7, collect=True)
    initial = exp.cached_start(cases)
    np.testing.assert_array_equal(a["x"][0], b["x"][0])
    np.testing.assert_array_equal(t.first_decision_ms, g.first_decision_ms)
    force = a["measured"][0]
    err = t.goal_N.to_numpy() - force
    expected = 12.0 * 0.02 * np.where(abs(err) > 0.03, err, 0) - 2.5 * (force - initial.reset_force)
    np.testing.assert_allclose(a["proposed"][0], expected)
    assert not np.array_equal(a["raw"], b["raw"])
    for j, row in enumerate(t.itertuples()):
        win = Window(row.goal_N, 3 * exp.NS, 400_000_000, 0.25, 10_000_000, 0.1, 40_000_000)
        samples = [
            (i, (i + 1) * 2_500_000 - 200_000, (i + 1) * 2_500_000, float(left), float(right))
            for i, (left, right) in enumerate(a["raw"][j])
        ]
        direct = _integrate(samples, 0, 3 * exp.NS, 3 * exp.NS, win)
        assert direct["coverage"] == pytest.approx(row.coverage)
        assert direct["observed_mae_N"] == pytest.approx(row.observed_N)
        assert direct["in_band"] == pytest.approx(row.band)
        assert direct["settled_ns"] * 1e-9 == pytest.approx(row.built_s)
        assert np.max(np.flatnonzero(a["active"][:, j])) * 20 + row.first_decision_ms <= 2995
        assert np.all(a["delta"][~a["active"][:, j], j] == 0)


def test_failed_endpoint_and_dwell(exp):
    cases = exp.design("tune")[:6]
    t, a = exp.run(cases, lambda b: np.full(len(cases), 40.0))
    assert t.stops.all() and not t.passed.any()
    assert (t.mae_N > t.observed_N).all()
    assert not (a["delta"][~a["active"]] != 0).any()
    m = np.zeros((3, 1200), dtype=bool)
    m[0, :160] = True
    m[1, :161] = True
    m[2, 2:163] = True
    np.testing.assert_array_equal(exp.first_dwell(m), [-1, 160, 162])


def test_first_position_from_owner_is_retained(exp):
    c = exp.design("dev")[0]
    env = exp.Station((c,))
    b = env.observation()
    assert b.position_mask.sum() == env.approach_steps[0] + 2
    old = exp.Station((replace(c, original_clock=True),))
    assert old.observation().position_mask.sum() == b.position_mask.sum() - 1
    i = np.flatnonzero(b.position_mask[0])[0]
    assert b.position_time_ns[0, i] < b.anchor_ns[0] - int(env.approach_steps[0] + 1) * exp.CONTROL_NS
    assert np.all(b.position_time_ns[0, b.position_mask[0]] <= b.anchor_ns[0])
    # The fractional sample may not consult a future state or target.
    original = env.measured(b.position_time_ns - env.clock_offset_ns)
    env._q_hist[:, exp.WARM + 1 :] = 1e6
    env._ref_hist[:, exp.WARM + 1 :] = -1e6
    np.testing.assert_array_equal(original, env.measured(b.position_time_ns - env.clock_offset_ns))
    with pytest.raises(ValueError):
        env.measured(np.array([[(exp.WARM + 1) * exp.RAW_NS]]))


def test_control_continues_but_low_pair_ends_scoring(exp):
    c = exp.design("dev")[0]
    cases = (c,)
    pre = exp.cached_start(cases)
    policy = exp.controls("fixed", 1, (2.5, 12.0), None, pre)
    index = 0

    def injected(b):
        nonlocal index
        index += 1
        d = policy(b)
        return d - (15.0 if index == 24 else 0.0)

    table, tape = exp.run(cases, injected)
    r = table.iloc[0]
    assert r.low_pair and not r.complete and not r.passed
    assert not r.built and r.coverage < 0.3 and r.band < r.observed_band
    valid = tape["valid"][0]
    end = np.flatnonzero(valid)[-1]
    assert valid[: end + 1].all() and not valid[end + 1 :].any()
    assert tape["recorded"].sum() > valid.sum() and tape["active"].sum() > 24
    t_stop = (end + 1) * 2_500_000
    win = Window(r.goal_N, 3 * exp.NS, 400_000_000, 0.25, 10_000_000, 0.1, 40_000_000)
    native = [
        (i, (i + 1) * 2_500_000 - 200_000, (i + 1) * 2_500_000, float(a), float(b))
        for i, (a, b) in enumerate(tape["raw"][0])
    ]
    direct = _integrate(native, 0, 3 * exp.NS, t_stop, win)
    assert direct["coverage"] == pytest.approx(r.coverage)
    assert direct["observed_mae_N"] == pytest.approx(r.observed_N)
    assert direct["in_band"] == pytest.approx(r.band)


def test_feedback_age_only_does_not_change_reset(exp):
    c = exp.design("dev")[0]
    twins = tuple(replace(c, age_ns=t, approach_age_ns=c.age_ns) for t in (50_000, 14_950_000))
    env = exp.Station(twins)
    b = env.observation()
    assert env.reset_delta[0] == env.reset_delta[1]
    np.testing.assert_array_equal(b.force[0], b.force[1])
    np.testing.assert_array_equal(b.position_time_ns[0, :-1], b.position_time_ns[1, :-1])
    np.testing.assert_array_equal(b.position[0, :-1], b.position[1, :-1])
    assert b.position_time_ns[0, -1] != b.position_time_ns[1, -1]
    assert np.all(np.diff(b.position_time_ns, axis=1) > 0)
