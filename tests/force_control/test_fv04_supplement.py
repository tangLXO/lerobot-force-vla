"""Mandatory offline regression fixtures. No simulator state may be shared across arms."""

from __future__ import annotations

import importlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sim(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    return importlib.import_module("fv04_supplement")


def test_original_is_assigned_before_triggering(sim):
    ids, items = sim.original()
    assert len(set(ids)) == 96
    assert len({s.trial.profile.name for s in items}) == 8
    assert sum(s.age_ns == 50000 for s in items) == 22
    assert set(range(70331, 70337)) == {s.trial.seed for s in items}


def test_registered_conditions_and_independent_seeds(sim):
    layout = sim.spec(sim.inputs("main", 0))
    assert len(layout) == 1920
    assert len(layout.groupby(["name", "noise_seed", "goal_N", "age_ns"])) == 240
    assert layout.groupby(["name", "noise_seed", "goal_N", "age_ns"]).event.nunique().eq(8).all()
    assert layout.groupby(["name", "noise_seed"]).gap.nunique().eq(1).all()
    assert len({s[0] for s in sim.contacts()}) == 48
    assert not set(layout.noise_seed) & set(sim.spec(sim.inputs("anchor", 0)).noise_seed)


def test_no_change_matches_existing_station_and_forcing_has_effect(sim):
    plant = importlib.import_module("fv04_disturbances")
    plain = sim.scenes([0])[0]
    items = tuple(
        replace(plain, event=k, trial=replace(plain.trial, pulse_sign=p))
        for k, p in (
            ("none", 0),
            ("out", 1),
            ("in", -1),
            ("build_shift", 0),
            ("build_change", 0),
            ("build_sag", 0),
        )
    )
    table, a = sim.run(items, "T", 0)
    old, b = plant.fast.baseline((plain,), "fixed", (2, 25), trace=True)
    np.testing.assert_array_equal(a["raw"][0], b["raw"][0])
    assert table.passed.iloc[0] == old.passed.iloc[0]
    j = sim.ON - a["onset"][0] - 1
    np.testing.assert_array_equal(a["raw"][0, :j], a["raw"][1, :j])
    assert a["raw"][1, j].mean() < a["raw"][0, j].mean() < a["raw"][2, j].mean()
    for i in (3, 4, 5):
        start = a["dynamic_transition"][i] - a["onset"][i] - 1
        assert 0 < start < j
        np.testing.assert_array_equal(a["raw"][0, :start], a["raw"][i, :start])
        assert a["raw"][i, start + 8].mean() < a["raw"][0, start + 8].mean()
    assert not np.array_equal(a["reference"][0], a["reference"][3])
    assert not np.array_equal(a["q"][0], a["q"][3])


def test_strict_denominators_and_interrupted_scoring(sim):
    n = 6
    raw = np.full((n, 1200, 2), 3.0, dtype="f4")
    raw[1:, 730:750] = 2.0
    raw[2, 1180] = 2.6
    raw[3, 710] = 2.6
    raw[4, 745] = 0.05
    raw[5, 750:1100] = 2.0
    valid = np.ones((n, 1200), bool)
    valid[4, 746:] = False
    known = valid[:, 1:]
    good = (abs(raw[:, :-1, 0] - 3) <= 0.25) & known
    mae = np.where(known, abs(raw[:, :-1, 0].astype(float) - 3), 14.709975)
    t = pd.DataFrame(
        {
            "goal_N": 3.0,
            "first_decision_ms": 20.3,
            "stops": False,
            "low_pair": ~valid[:, -1],
            "band": good.sum(1) / 1200,
            "mae_N": mae.mean(1),
            "complete": valid[:, -1],
            "passed": good.sum(1) >= 960,
            "field_band_pass": good.sum(1) >= 960,
        }
    )
    tape = {
        "raw": raw,
        "active": np.ones((150, n), bool),
        "delta": np.zeros((150, n)),
        "q": np.zeros((n, 150)),
        "valid": valid,
        "recorded": np.ones_like(valid),
        "onset": np.full(n, -8),
        "dynamic_transition": np.full(n, 720),
    }
    a = sim.score(t, tape, ["out"] * n, 8, 2_600_000)
    assert list(a.eligible) == [False, True, True, False, True, True]
    assert list(a.recovered) == [False, True, False, False, False, False]
    assert a.relapsed.sum() == 1 and a.no_exit.sum() == 1 and a.post_not_stable.sum() == 1
    assert a.recovery_ms.dropna().tolist() == [400.0]
    assert not a.window_pass.iloc[4] and a.missing_ms.iloc[4] == 1137.5
    assert pd.isna(a.terminal_mae_N.iloc[4]) and not a.steady_end.iloc[4]
    assert a.confirm_ms.iloc[0] == 402.3
    # Guard against accidental retroactive credit beyond the first low pair.
    tape["valid"][4, 1100] = True
    with pytest.raises(ValueError, match="cutoff"):
        sim.score(t, tape, ["out"] * n, 8, 2_600_000)


def test_placement_first_load_balance(sim):
    module = importlib.import_module("fv04_reposition_plan")
    draft = module.schedule()
    assert draft.independent_placement.nunique() == 48
    assert draft.status.eq("DRAFT_ONLY").all()
    assert draft[draft.first_B3].groupby(["wave", "arm"]).size().eq(1).all()
    assert (
        draft.groupby(["object_family", "target_N", "arm"]).size().groupby(level=[0, 1]).nunique().eq(1).all()
    )


def test_counterfactual_table_keeps_all_starts(sim):
    stats = importlib.import_module("fv04_branch_tables")
    branches = importlib.import_module("fv04_branches")
    z = stats.changes(branches.compare(branches.situations([2])[:16], "T", 0))
    t = stats.totals(z, [])
    assert len(t) == 2 * len(branches.RULES)
    assert t.offered.eq(16).all()
    assert (t.reached == t.changed).all()
    assert (t.net == t.gain - t.harm).all()
    assert t.groupby("rule").reached.nunique().eq(1).all()


def test_untriggered_threshold_is_retained(sim):
    items = tuple(replace(item, threshold=100) for item in sim.scenes([0])[:4])
    t, tape = sim.run(items, "T", 0)
    scores = sim.score(
        t, tape, [s.event for s in items], [s.ramp for s in items], np.array([s.write_ns for s in items])
    )
    assert not scores.triggered.any()
    assert len(scores) == 4 and not scores.reload.any() and scores.reload_ms.isna().all()
    np.testing.assert_array_equal(tape["raw"][0], tape["raw"][3])
