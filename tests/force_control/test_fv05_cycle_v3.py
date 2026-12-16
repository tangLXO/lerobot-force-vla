"""Design and offline replay checks. No hardware configuration is loaded."""

import csv
import hashlib
from collections import Counter
from dataclasses import asdict, replace
from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.force_rl.fv05_data import MS, Exposure
from lerobot.force_rl.fv05_pilot import PILOT, pilot_plan
from lerobot.force_student.fv04 import features
from lerobot.force_student.fv04_ds42 import DS_ID
from lerobot.force_student.fv05_cycle import HOLD_NS, NS, VERSION, Cycle as LegacyCycle, cycle_for
from lerobot.force_student.fv05_cycle_v3 import Cycle, Event, export_schedule, schedule
from lerobot.force_student.fv05_online import LearningWindow, PilotWindow, replay_features
from lerobot.force_student.fv05_online_v3 import Member, Replay, Sequence, actor_input, pair_window
from lerobot.force_student.multiscale_feedback import FeedbackBatch


def test_original_design_and_first_batch(tmp_path):
    all_rows, first = export_schedule(tmp_path)
    assert (
        hashlib.sha256(all_rows.read_bytes()).hexdigest()
        == "3210116b1073774d3b462ad9973423cb884fef3b8d762e80c40f97fc1d2ead55"
    )
    with first.open(encoding="utf-8-sig") as f:
        initial = list(csv.DictReader(f))
    assert len(initial) == 8
    for row, slot in zip(initial, pilot_plan(), strict=True):
        assert slot.number == int(row["order"])
        assert slot.method == slot.learn == {"SAC": "A", "RWR": "R"}[row["policy"]]
        assert slot.block == f"{row['pair_or_test']}-{slot.method}"
        assert slot.sign == {"positive": "+", "negative": "-"}[row["assignment"]]
        assert row["goals_N"] == {"X": "2.0|3.0|2.0", "Y": "3.0|2.0|3.0"}[slot.condition]
        assert row["program"] == "legacy" and slot.version == "S0"
    with pytest.raises(FileExistsError):
        export_schedule(tmp_path)


@pytest.mark.parametrize("seed", [20261216, 1, 42])
def test_mixed_pairs_are_balanced(seed):
    rows = schedule(seed)
    assert len(rows) == 232
    for policy in ("SAC", "RWR"):
        train = [s for s in rows if s.policy == policy and s.cycle.events]
        assert Counter(s.cycle.events[0].kind for s in train) == {
            "build": 20,
            "up": 20,
            "down": 20,
            "steady": 20,
        }
        for block in range(1, 5):
            cycles = [s.cycle for s in train if s.block == block]
            assert Counter(len(c.goals) for c in cycles) == {1: 4, 3: 4, 4: 12}
            for a, b in zip(cycles[::2], cycles[1::2], strict=True):
                assert a.opposite() == b
            mixed = [c.goals for c in cycles[::2] if len(c.goals) == 4]
            assert Counter(g[0] for g in mixed) == {2: 2, 2.5: 2, 3: 2}
            assert len({step for g in mixed for step in pairwise(g)}) == 6
    assert Counter(s.block for s in rows if not s.cycle.events) == {1: 24, 2: 24, 4: 24}


@pytest.mark.parametrize(
    "goals,durations,events",
    [
        ((2.5,), (18,), ()),
        ((2.0, 2.5, 2.0), (5, 5, 8), ()),
        ((2.0, 3.0, 2.0), (5, 5, 7), ()),
        ((2.0, 2.0, 2.5, 3.0), (4, 4, 5, 5), ()),
        ((2.0, 2.5, 3.0, 2.0), (4, 4, 4, 6), (Event(0, "build", 1),)),
        ((2.0, 3.0, 2.0), (5, 5, 8), (Event(1, "down", 1),)),
        ((2.0, 3.0, 2.0), (5, 5, 8), (Event(0, "build", 1), Event(1, "up", -1))),
        ((2.0,), (18,), (Event(0, "build", 1, 0.5), Event(0, "steady", -1, 0.5))),
    ],
)
def test_unregistered_and_excessive_programs(goals, durations, events):
    with pytest.raises(ValueError):
        Cycle(goals, durations, events)


def pilot(n):
    row = pilot_plan()[n - 1]
    return PilotWindow(
        HOLD_NS,
        0.1,
        3000,
        "a" * 64,
        approach_ns=6 * NS,
        last_slot_min_ns=10 * MS,
        number=n,
        actual_version="S0",
        parent_sha256=DS_ID["sha256"],
        evidence="mock",
        cycle=cycle_for(row, 2.0 if row.condition == "X" else 3.0),
        exposure=Exposure(0.4, 5, 650, 0.04, 0.85),
    )


def test_distinct_pilot_only_replays_original_policy_and_limits():
    for n in range(1, 9):
        w = pilot(n)
        assert w.study == PILOT and w.cycle.protocol == VERSION and w.cycle.probe == "build"
        assert LearningWindow.from_record(asdict(w)) == w
    for changes in (
        {"number": 9},
        {"number": 1},
        {"study": "wrong"},
        {"parent_sha256": "b" * 64},
        {"cycle": LegacyCycle(3, "hold")},
        {"actual_version": "A6"},
        {"exposure": Exposure(0.41, 5, 650, 0.04, 0.85)},
        {"exposure": None},
    ):
        with pytest.raises(ValueError):
            replace(w, **changes)
    with pytest.raises(ValueError):
        cycle_for(replace(w.slot, sign="+"), 3)
    with pytest.raises(ValueError):
        LegacyCycle(2.5, "build")


def _trace(cycle):
    anchors = np.arange(11 * MS, HOLD_NS, 20 * MS)
    x = np.zeros((len(anchors), 79))
    stages = np.array([cycle.stage(t) for t in anchors])
    x[:, 8] = np.array(cycle.goals)[stages]
    x[:, 9] = np.choose(stages, [0.3, 0.3, 0.3, -0.3])
    x[:, :2] = (x[:, 8] - x[:, 9])[:, None]
    x[:, 2] = np.arange(len(x)) / 10
    raw = Replay(cycle, 0, anchors, anchors + MS, x, np.zeros(len(x)), np.zeros(len(x)))
    return replace(raw, sent=raw.audit()["probe"])


@pytest.mark.parametrize(
    "cycle",
    [
        Cycle((3,), (18,)),
        Cycle((2, 3, 2), (5, 5, 8)),
        Cycle((2, 2.5, 3, 2), (5, 4, 4, 5)),
    ],
)
def test_reconstructed_switches_and_clean_frozen_trajectories(cycle):
    t = _trace(cycle)
    audit = t.audit()
    assert audit["edges"] == (0, *(v + 11 * MS for v in cycle.deadlines_ns[:-1]), HOLD_NS)
    assert audit["reward_edges"][0] == t.writes[0]
    assert not audit["probe"].any()
    for stamp in (-1, HOLD_NS):
        with pytest.raises(ValueError):
            cycle.stage(stamp)
    if len(cycle.goals) > 1:
        i = int(t.anchors.searchsorted(cycle.deadlines_ns[0]))
        x = t.x.copy()
        x[i] = x[i - 1]
        with pytest.raises(ValueError):
            replace(t, x=x).audit()
    for change in (
        {"anchors": t.anchors[::-1]},
        {"writes": t.anchors + 20 * MS},
        {"anchors": t.anchors + np.where(t.anchors < NS, 0, 50 * MS)},
    ):
        with pytest.raises(ValueError):
            replace(t, **change).audit()


def test_pair_credit_stops_before_second_intervention():
    c = Cycle((2, 2.5, 3, 2), (5, 4, 4, 5), (Event(1, "up", 1, 0.5), Event(3, "down", 1, 0.5)))
    a = Member(_trace(c), "a", "p", "R", "s0", "B", "same")
    b = replace(a, grasp="b", trace=_trace(c.opposite()))
    audit = a.trace.audit()
    assert abs(audit["probe"]).sum() == pytest.approx(1.2)
    assert len(audit["events"]) == 2
    assert audit["events"][0]["responses"][100]["delay_ns"] == 119 * MS
    assert audit["events"][1]["submitted_as_proposed"]
    options = {"tolerance_n": 0.01, "tolerance_deg": 0.1, "tolerance_ns": MS}
    assert pair_window(a, b, **options) == (1, MS, 4 * NS)
    bad = replace(c.opposite(), events=(Event(1, "up", -1, 0.5), Event(3, "down", -1, 0.5)))
    for other in (
        a,
        replace(b, parent="a6"),
        replace(b, trace=_trace(bad)),
        replace(b, trace=replace(b.trace, sent=b.trace.sent * 0.5)),
    ):
        with pytest.raises(ValueError):
            pair_window(a, other, **options)


def test_steady_trigger_requires_observed_dwell_and_remaining_time():
    c = Cycle((2,), (18,), (Event(0, "steady", -1, 0.25),))
    for stable_at, n in ((1200, 5), (16_200, 0)):
        seq = Sequence(c, 0)
        x = np.zeros(79)
        x[8] = 2
        pulses = []
        for ms in range(0, 18_000, 20):
            x[0:2] = 2 if ms >= stable_at else 1.5
            x[9] = 2 - x[0]
            if seq.step(ms * MS, x, 0.0)["perturb_deg"]:
                pulses.append(ms)
        assert len(pulses) == n
        if pulses:
            assert pulses[0] == stable_at + 400


def test_unchanged_79_inputs_and_zero_age_digest():
    q = np.array([[10.0, 11.0]])
    times = np.array([[NS - 20 * MS, NS]])
    now = np.array([NS])
    ok = np.ones_like(q, dtype=bool)
    f = np.array([[[1.0, 1.5], [2.0, 2.5]]])
    batch = FeedbackBatch(
        now,
        np.array([0.02]),
        np.array([2.0]),
        np.ones(1),
        q[:, -1],
        q[:, -1],
        np.zeros(1),
        f[:, -1],
        f,
        times,
        times,
        ok,
        q,
        times,
        ok,
        q,
        q,
        times,
        ok,
        ok,
        now - 20 * MS,
    )
    x = actor_input(batch, 2.0)
    assert x.shape == (79,) and not np.signbit(x[6])
    assert np.array_equal(features(batch)[0], x)
    assert replay_features(SimpleNamespace(window=pilot(1)), batch).tobytes() == x.tobytes()
    changed = actor_input(replace(batch, target_n=np.array([2.5])), 2.5)
    assert list(np.flatnonzero(changed != x)) == [8, 9]
    with pytest.raises(ValueError):
        actor_input(replace(batch, force_arrival_ns=times + 1), 2.0)
