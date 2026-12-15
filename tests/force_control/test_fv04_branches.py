"""Candidate timing must be causal and both directions must share the entire prefix."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np


def test_one_change_and_paired_prefix(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    c = importlib.import_module("fv04_branches")
    items = c.situations([2])[:16]
    df = c.compare(items, "T", 0)
    assert len(df) == 16 * len(c.VARIANTS)
    first = df[df.rule == "first"]
    assert first.reached.all() and first.tick.eq(0).all()
    np.testing.assert_allclose(first.step, first.effect_deg)
    assert df.loc[df.rule == "baseline", "changed"].sum() == 0
    assert df.loc[df.rule == "baseline", "band"].equals(df.loc[df.rule == "baseline", "b_band"])
    assert df.loc[df.rule == "fall", "reached"].any()
    assert df.loc[df.rule == "fall", "diff"].dropna().le(-0.45).all()
    # A drop during the reset transient can occur with no injected shock.
    assert df.loc[(df.event == "none") & (df.rule == "fall"), "reached"].any()
    assert not df.loc[(df.event == "none") & (df.rule == "held_fall"), "reached"].any()
    assert df.loc[df.rule == "held_fall", "tick"].replace(-1, 21).ge(21).all()
    assert df.loc[df.rule == "quiet", "tick"].replace(-1, 20).ge(20).all()
    assert not {x.trial.seed for x in items} & {x.trial.seed for x in c.situations([26])}


def test_shared_prefix_and_separate_successor(monkeypatch):
    from types import SimpleNamespace

    import pytest

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    c = importlib.import_module("fv04_branches")
    ctrl = c.OneShot(1)
    n = len(c.VARIANTS)
    obs = SimpleNamespace(
        force_now=np.ones((n, 2)),
        target_n=np.full(n, 3.0),
        measured_close_deg=np.zeros(n),
        prev_command_close_deg=np.zeros(n),
        prev_feedback_delta_deg=np.zeros(n),
    )
    eps = 1e-7

    def duplicate(_):
        a = np.full(n, eps)
        a[0] = 0
        return a

    fn = ctrl.wrap(duplicate)
    np.testing.assert_array_equal(fn(obs)[:4], [0.0, -0.4, 0.4, 0.0])
    np.testing.assert_array_equal(fn(obs)[:4], [0.0, eps, eps, 0.0])
    eps = 0.001
    with pytest.raises(ValueError, match="unmatched pre-intervention"):
        fn(obs)
