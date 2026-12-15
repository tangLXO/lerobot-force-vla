"""A change of simulated contact depends on load. Never let it alter the locked evaluator."""

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    return importlib.import_module("fv04_response")


def test_identification_budget_and_mask(study):
    assert len(study.cases("grid")) == 72
    assert len(study.cases("evaluation")) == 432
    assert not {c.trial.seed for c in study.cases("grid")} & {c.trial.seed for c in study.cases("evaluation")}
    assert len(set(study.design())) == 58
    assert len(set(study.GAINS)) == 64


def test_load_change_and_negative_controls(study):
    base = study.fast.cached_start
    grid = study.cases("grid")
    sample = tuple(grid[i] for i in (0, 6, 24, 30, 48, 54))
    first, a = study.rollout(sample, "fixed", [2.0, 25.0], 1.0)
    assert not first.iloc[:4].triggered.any()
    assert first.iloc[5].triggered
    assert first.iloc[5].max_fall_N > 1
    assert not first.iloc[4].triggered
    assert study.fast.cached_start is base
    paired, b = study.rollout(sample, "adaptive", [2.0, 25.0], 0.55)
    np.testing.assert_array_equal(a["measured"][0], b["measured"][0])
    np.testing.assert_array_equal(a["delta"][0], b["delta"][0])
    assert not np.array_equal(a["raw"], b["raw"])
    assert (paired.changed > 0).any()
    ordinary, trace = study.fast.baseline(sample[:4], "fixed", (2.0, 25.0), trace=True)
    np.testing.assert_allclose(a["raw"][:4], trace["raw"])
    np.testing.assert_allclose(ordinary.band, first.band.iloc[:4])


def test_joint_comparisons_retain_speed_variants(study):
    panel = importlib.import_module("fv04_response_guard")
    left, right = panel.quicker(), panel.quicker(True)
    assert len(left) == len(right) == 320
    for a, b in zip(left, right, strict=True):
        assert a.trial.profile.max_speed_deg_s == 54 and b.trial.profile.max_speed_deg_s == 78
        assert a.trial.target_n == b.trial.target_n and a.trial.seed != b.trial.seed
        assert a.trial.pulse_sign == b.trial.pulse_sign == 0
        assert a.trial.profile.name == b.trial.profile.name and a.surface == b.surface


def test_guard_grid_roundtrips_native_scalars(study):
    import json

    panel = importlib.import_module("fv04_response_guard")
    r = panel.run_grid(("fixed", 11, (0.5, 18.0), 0.5874566063284874))
    assert json.loads(json.dumps(r, allow_nan=False)) == r
    assert r["quick_n"] == 320 and r["loading_n"] == 72
