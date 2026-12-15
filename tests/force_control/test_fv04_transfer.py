"""The transfer study is a disjoint, balanced comparison. Never execute an evaluation here."""

from __future__ import annotations

import importlib
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pytest


@pytest.fixture
def plan(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    return importlib.import_module("fv04_transfer_check")


def test_transfer_panel(plan):
    trials = plan.suite("followup")
    assert len(trials) == len(set(trials)) == 864
    assert len(plan.PROFILES) == len(set(plan.PROFILES)) == 12
    assert Counter(t.trial.target_n for t in trials) == {2.5: 288, 4.5: 288, 5.0: 288}
    assert set(
        Counter((t.trial.profile, t.gap, t.trial.target_n, t.trial.pulse_sign) for t in trials).values()
    ) == {4}
    assert (
        plan.sha([asdict(t) for t in trials])
        == "874d6243d62d497ec19bc601795c03b2659a8704a5effba3ce6ff60881f910d7"
    )
    earlier = [k for part in ("tune", "train", "dev", "check") for k in plan.design(part)]
    earlier.extend(plan.suite("stress"))
    assert not {k.trial.seed for k in earlier} & {k.trial.seed for k in trials}
    assert all(k.phase_ns + k.write_ns < k.trial.profile.delay_samples * plan.RAW_NS for k in trials)
    assert not any(k.original_clock for k in trials)
    assert all((plan.ROOT / f).is_file() for f in plan.FILES)


def test_transfer_roster(plan):
    for panel, n, policies in [("stress", 480, 50), ("check", 720, 25), ("followup", 864, 80)]:
        assert len(plan.suite(panel)) == n
        arms = plan.choices(panel)
        assert len(arms) == len(set(arms)) == policies
        assert (plan.B, "MLP-Summary", 42) in arms
        assert sum(group == plan.B for group, _, _ in arms) == 25
    with pytest.raises(ValueError):
        plan.suite("unregistered")
    assert plan.sha({"x": 1, "y": 2}) == plan.sha({"y": 2, "x": 1})
    assert plan.sha([1, 2]) != plan.sha([2, 1])


def test_collector_interval_binding(plan):
    probe = importlib.import_module("fv04_host_latency")
    starts = [(17, "start", 0), (29, "stop", 0), (32, "start", 2), (79, "stop", 2)]
    assert probe.gc_intervals(starts) == [[17, 29, 0], [32, 79, 2]]
    for corrupted in (
        starts[:-1],
        starts[1:],
        [(2, "start", 0), (1, "stop", 0)],
        [(2, "start", 0), (3, "stop", 2)],
    ):
        with pytest.raises(ValueError):
            probe.gc_intervals(corrupted)
