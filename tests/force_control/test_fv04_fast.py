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
