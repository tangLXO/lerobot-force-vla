"""No devices. Tight bands, reference edges, independent event credit and fresh preflight."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from lerobot.force_rl.fv05_data import Band, Episode, Exposure, matched, partition
from lerobot.force_rl.fv05_learning import Config, pair_weights
from lerobot.force_rl.fv05_plan import plan
from lerobot.force_rl.fv05_reward import MS, Utility, recovery
from lerobot.force_student.fv04_ds42 import DS_ID
from lerobot.force_student.fv04_online import History
from lerobot.force_student.fv04_scoring import CycleScore, Window, bind_evidence, read_window
from lerobot.force_student.fv05_cycle import HOLD_NS, NS, Cycle, cycle_for
from lerobot.force_student.fv05_online import LearningWindow, Sequence


def example(*, sign=1, bias=0.0, amplitude=0.0, offset=0, stage=0):
    t = np.arange(1_000_000, HOLD_NS, 2_500_000, dtype=np.int64)
    edges = np.array([0, 5 * NS + offset, 10 * NS + offset, HOLD_NS])
    target = np.where((t >= edges[1]) & (t < edges[2]), 3.0, 2.0)
    extra = np.where((t >= edges[1] + 100 * MS) & (t < edges[1] + 300 * MS), amplitude, 0)
    u = Utility(edges, 2.0, stage, 22 * MS, t, t + 50000, target + bias + extra)
    anchors = np.r_[np.arange(20 * MS, 5 * NS, 20 * MS), np.arange(edges[1], HOLD_NS, 20 * MS)]
    perturb = np.zeros(len(anchors))
    perturb[np.searchsorted(anchors, edges[stage] + 200 * MS)] = sign * 0.1
    band = Band(np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.empty((0, 2)))
    clock = partition(anchors, HOLD_NS, band, known_end=True, utility=u)
    x = np.zeros((len(anchors), 79), dtype=np.float32)
    x[:, 8] = np.where((anchors >= edges[1]) & (anchors < edges[2]), 3.0, 2.0)
    return Episode(
        str(sign),
        "mock",
        "AR",
        "B",
        "C1",
        sign,
        "parent",
        0,
        0,
        HOLD_NS,
        "timed",
        x,
        anchors,
        anchors + 2 * MS,
        np.r_[0, np.cumsum(perturb[:-1])],
        np.zeros_like(anchors),
        perturb,
        perturb,
        perturb,
        band,
        clock,
        u,
    )


def test_precision_is_dense_and_has_a_tight_band():
    traces = [example(bias=v) for v in (0, 0.01, 0.029, 0.031, 0.18)]
    scores = [e.utility.metrics()[2] for e in traces]
    assert all(a["steady"] > b["steady"] for a, b in zip(scores, scores[1:], strict=False))
    assert scores[2]["late"]["within_003"] == 1 and scores[3]["late"]["within_003"] == 0
    assert scores[2]["steady"] - scores[3]["steady"] > 0.25
    for e in traces:
        assert np.mean([x["utility"] for x in e.utility.metrics()]) == pytest.approx(e.clock.reward.sum())
        assert np.all(e.clock.reward >= 0)
        assert len(e.slices) == 3
        assert (e.clock.successor_ns[e.clock.terminal] == -1).all()
        restored = Episode.restore(e.state())
        assert np.array_equal(restored.clock.reward, e.clock.reward)


def test_pair_has_no_future_goal_credit_and_distinct_time_units():
    a = example()
    b = example(sign=-1, amplitude=0.6, offset=4 * MS)
    start, values = matched(a, b)
    assert start == 202 * MS
    assert values[0] == pytest.approx(values[1])
    assert a.utility.metrics()[1]["quality"] > b.utility.metrics()[1]["quality"]
    start, values = matched(example(stage=1), example(sign=-1, stage=1, amplitude=0.5, offset=4 * MS))
    assert start == 202 * MS and values[0] > values[1]
    w = pair_weights(values, Config("R", 0.4, utility=True))
    assert w[0] > 0.5
    with pytest.raises(ValueError, match="Different reward"):
        matched(a, example(sign=-1, stage=1))
    with pytest.raises(ValueError):
        Config("A", 0.4, utility=True, horizon_prior=True)


def test_continuous_gap_boundary_reward_and_replay():
    from lerobot.force_rl.fv05_data import band_intervals
    from lerobot.force_rl.fv05_learning_v3 import stages
    from lerobot.force_rl.fv05_reward_v3 import confirm_time

    e = example()
    old = e.state()
    old["utility"].pop("max_gap_ns")
    assert Episode.restore(old).utility.max_gap_ns == 10 * MS
    u = e.utility
    keep = np.ones(len(u.source), dtype=bool)
    keep[101:106] = False
    t, a, f = u.source[keep], u.arrival[keep], u.force[keep]
    assert np.diff(t).max() == 15 * MS
    with pytest.raises(ValueError, match="Unobserved"):
        replace(u, source=t, arrival=a, force=f)
    updated = replace(u, source=t, arrival=a, force=f, max_gap_ns=15 * MS)
    band = band_intervals(t, a, np.column_stack([f, f]), 2, 0, 3 * NS, max_gap_ns=15 * MS)
    assert not len(band.gaps)
    clock = partition(e.anchor, HOLD_NS, band, known_end=True, utility=updated)
    replay = Episode.restore(replace(e, utility=updated, band=band, clock=clock).state())
    assert replay.utility.max_gap_ns == 15 * MS and len(stages(replay)) == 3
    assert confirm_time(t, f, 2, max_gap_ns=15 * MS) == t[0] + 400 * MS
    over = t.copy()
    over[101] += 1
    with pytest.raises(ValueError, match="Unobserved"):
        replace(updated, source=over)


def test_missing_data_never_bootstrap_or_fake_recovery():
    u = example().utility
    mask = (u.source < 7 * NS) | (u.source > 7 * NS + 30 * MS)
    with pytest.raises(ValueError, match="Unobserved"):
        replace(u, source=u.source[mask], arrival=u.arrival[mask], force=u.force[mask])
    with pytest.raises(ValueError, match="Incomplete"):
        recovery(u.source, u.arrival, u.force, 2, 16 * NS, 17 * NS, source="external")
    with pytest.raises(ValueError, match="markers"):
        recovery(u.source, u.arrival, u.force, 2, 12 * NS, 13 * NS, source="goal_change")
    k = (u.source >= 12 * NS) & (u.source <= 13 * NS + 250 * MS)
    v = recovery(u.source, u.arrival, u.force + k * 0.6, 2.0, 12 * NS, 13 * NS, source="external")
    assert not v["resisted"] and v["recovered"] and 250 <= v["delay_ms"] < 253
    f = recovery(u.source, u.arrival, u.force + 0.6, 2.0, 12 * NS, 13 * NS, source="action_probe")
    assert not f["recovered"] and f["delay_ms"] is None
    assert v["score"] > f["score"]


def test_window_requires_authorized_edges_and_exploration():
    one = Window(2, 3 * NS, 400 * MS, 0.25, 10 * MS, 0.1, 40 * MS)
    c = CycleScore(**asdict(replace(one, duration_ns=HOLD_NS)))
    assert type(read_window(asdict(one))) is Window and read_window(asdict(c)) == c
    assert bind_evidence([], [], one) != bind_evidence([], [], c)
    target = Cycle(3.0, "step")
    assert [target.at(target.stage(x)) for x in (0, 5 * NS - 1, 5 * NS, 10 * NS, HOLD_NS - 1)] == [
        3.0,
        3.0,
        2.0,
        3.0,
        3.0,
    ]
    with pytest.raises(ValueError):
        target.stage(HOLD_NS)
    with pytest.raises(ValueError):
        Cycle(4.0, "step")
    w = LearningWindow(
        HOLD_NS,
        0.1,
        3000.0,
        "e" * 64,
        approach_ns=6 * NS,
        last_slot_min_ns=10 * MS,
        number=5,
        actual_version="S0",
        parent_sha256=DS_ID["sha256"],
        evidence="mock",
        exposure=Exposure(0.4, 5, 650, 0.04, 0.85),
        cycle=target,
    )
    assert LearningWindow.from_record(asdict(w)) == w and target == cycle_for(plan()[4], 3.0)
    with pytest.raises(ValueError):
        replace(w, cycle=Cycle(3.0, "hold"))
    seq = Sequence(w)

    def tick(t, version, force):
        return seq.step(
            {
                "decision_anchor_ns": t,
                "target_version": version,
                "fv04": {"supported_end_ns": HOLD_NS, "target_effective_ns": version * 5 * NS},
                "force_target_effective_N": target.at(version),
                "force_mean_N": force,
            },
            0.8,
        )

    assert tick(20 * MS, 0, 2.5)["perturb_deg"] == 0
    values = [tick(5 * NS + i * 20 * MS, 1, 2.5)["perturb_deg"] for i in range(7)]
    np.testing.assert_allclose(values, [0.1, 0.3, 0.4, 0.3, 0.1, 0, 0])
    assert tick(10 * NS, 2, 2.5)["perturb_deg"] == 0
    with pytest.raises(ValueError):
        tick(10 * NS + 10 * MS, 1, 2.5)
    hist = History()
    hist.identity = ("a", 0, "g", 0)
    hist.target_edge(1)
    assert hist.identity == ("a", 0, "g", 1)
    with pytest.raises(ValueError):
        hist.target_edge(1)


def test_no_single_target_or_average_pass_for_staircase():
    from lerobot.force_student.fv04_scoring import force_passed

    good = {"in_band": 0.95, "settled_ns": 100}
    assert force_passed(good, 0.8)
    assert force_passed({**good, "segments": [good] * 3}, 0.8)
    for bad in [{**good, "in_band": 0.72}, {**good, "settled_ns": None}]:
        assert not force_passed({**good, "segments": [good, bad, good]}, 0.8)
    assert not force_passed({**good, "segments": [good]}, 0.8)
