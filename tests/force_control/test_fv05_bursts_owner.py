"""No device access. Verify nominal probe times, successful submissions and missing pulses."""

from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.force_rl.fv05_continuous import Program
from lerobot.force_rl.fv05_data import MS, Exposure
from lerobot.force_student.fv04_ds42 import DS_ID
from lerobot.force_student.fv05_cycle import HOLD_NS, NS, cycle_for
from lerobot.force_student.fv05_online import ContinuousWindow, LearningFeedback, LearningWindow, Sequence

CONTACT = 29 * NS


def window(number, dwell=None):
    count = len(dwell) if dwell else 3
    spec = {
        "counts": [2] * count,
        "amplitudes": [0.04 - 0.005 * i for i in range(count)],
        "ticks": [i + 2 for i in range(count)],
        "seed": 42,
    }
    randomized = None
    if dwell:
        randomized = {
            "min_n": 2.2,
            "max_n": 2.7,
            "step_n": 0.5,
            "max_jump_n": 0.5,
            "seed": 42,
            "dwell_s": dwell,
        }
    program = Program(4, random=randomized, bursts=spec)
    cycle = program.cycle(number) if dwell else cycle_for(program.slot(number), 2.0)
    return ContinuousWindow(
        cycle.duration_ns if dwell else HOLD_NS,
        0.1,
        3000.0,
        "a" * 64,
        approach_ns=6 * NS,
        last_slot_min_ns=10 * MS,
        number=number,
        actual_version="S0",
        parent_sha256=DS_ID["sha256"],
        evidence="mock",
        exposure=program.exposure(),
        cycle=cycle,
        program=asdict(program),
    )


def attempt(w, *, delay=0, missing=()):
    seq = Sequence(w)
    rows = []
    stage = -1
    for elapsed in range((20 + delay) * MS, w.duration_ns, 20 * MS):
        if elapsed in missing:
            continue
        if stage != w.cycle.stage(elapsed):
            stage = w.cycle.stage(elapsed)
            edge = CONTACT + elapsed if stage else CONTACT
        row = {
            "decision_anchor_ns": CONTACT + elapsed,
            "target_version": stage,
            "fv04": {"supported_end_ns": CONTACT + w.duration_ns, "target_effective_ns": edge},
            "force_target_effective_N": w.cycle.at(stage),
            "force_mean_N": w.cycle.at(stage),
        }
        row["student_prediction"] = {"fv05": seq.step(row, 0.01)}
        rows.append(row)
    return rows


@pytest.mark.parametrize("dwell", [None, [3], [3.317, 3.127, 3.765, 3.123, 3]])
def test_same_nominal_schedule_with_independent_decision_times(dwell):
    windows = [window(1, dwell), window(2, dwell)]
    assert windows[0].bursts[0].sign == -windows[1].bursts[0].sign
    assert windows[0].bursts[1:] == windows[1].bursts[1:]
    for w, delay in zip(windows, (0, 11), strict=True):
        restored = LearningWindow.from_record(asdict(w))
        assert w == restored
        check = LearningFeedback.verifier(SimpleNamespace(window=restored))
        starts = (0, *w.burst_deadlines_ns)
        emitted = [[] for _ in w.bursts]
        for row in attempt(w, delay=delay):
            label = row["student_prediction"]["fv05"]
            noise = check(row, 0.01)
            i = label["event_index"]
            if i < 0:
                assert (label["step"], label["sign"], noise, label["triggered"]) == (-1, 0, 0.0, False)
                continue
            event = w.bursts[i]
            assert label["step"] == len(emitted[i])
            assert label["plateau"] == event.stage
            assert label["triggered"] and label["sign"] == event.sign
            assert label["template"] == ("+" if event.sign > 0 else "-")
            assert label["proposal_deg"] == 0.01 + noise
            if not emitted[i]:
                due = starts[event.stage] + event.offset_ms * MS
                assert 0 <= label["elapsed_ns"] - due < 20 * MS
            emitted[i].append(noise)
        for event, curve in zip(w.bursts, emitted, strict=True):
            assert tuple(curve) == event.waveform()


def test_wrong_envelope_or_rewritten_sign_cannot_replay():
    w = window(1)
    with pytest.raises(ValueError):
        replace(w, exposure=Exposure(0.4, 5, 650, 0.04, 0.85))
    check = LearningFeedback.verifier(SimpleNamespace(window=w))
    for row in attempt(w):
        label = row["student_prediction"]["fv05"]
        if label["triggered"]:
            label["sign"] *= -1
            with pytest.raises(ValueError, match="did not replay"):
                check(row, 0.01)
            return
        check(row, 0.01)
    pytest.fail("No scheduled event")


def test_missing_and_incomplete_events_are_never_retried(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    import fv05_owner

    w = window(1)
    due = w.bursts[0].offset_ms * MS
    second = w.bursts[1].offset_ms * MS
    rows = attempt(w, missing={due, due + 20 * MS, due + 40 * MS, second + 20 * MS, second + 40 * MS})
    monkeypatch.setattr(fv05_owner, "successful_write", lambda row: row["decision_anchor_ns"] + MS)
    report = fv05_owner._burst_audit(w, rows, CONTACT, None)
    assert len(report) == len(w.bursts)
    assert not report[0]["triggered"] and report[0]["actual_ms"] is None
    assert report[1]["triggered"] and not report[1]["complete"] and report[1]["submitted_ticks"] == 1
    assert report[1]["actual_ms"] == report[1]["planned_ms"] == second / MS
    assert report[1]["write_ms"] == second / MS + 1
    assert all(x["complete"] and x["attributed_ticks"] is None for x in report[2:])
    assert not any(x["success"] for x in report)
    assert not any(x["triggered"] for x in fv05_owner._burst_audit(w, [], None, None))
    rows = attempt(w)
    episode = SimpleNamespace(
        anchor=np.array([r["decision_anchor_ns"] for r in rows]),
        attributed=np.array([r["decision_anchor_ns"] != CONTACT + due for r in rows]),
    )
    complete = fv05_owner._burst_audit(w, rows, CONTACT, episode)
    assert all(x["complete"] for x in complete)
    assert not complete[0]["success"] and complete[0]["attributed_ticks"] == w.bursts[0].ticks - 1
    assert all(x["success"] for x in complete[1:])


def test_previous_single_probe_record_preserves_original_schema():
    w = window(1)
    program = asdict(Program(4))
    del program["bursts"]
    single = replace(w, program=program, exposure=Exposure(0.4, 5, 650, 0.04, 0.85))
    original = asdict(single)
    assert asdict(LearningWindow.from_record(original)) == original
    assert "event_index" not in attempt(single)[0]["student_prediction"]["fv05"]


def test_coverage_separates_budget_nominal_submissions_and_attribution(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    import fv05_owner

    original = window(1, [3])
    spec = {"counts": [4], "amplitudes": [0.2], "ticks": [5], "seed": 12, "budget_deg": 3.0}
    program = replace(Program(**original.program), bursts=spec)
    w = replace(original, program=asdict(program), exposure=program.exposure())
    assert w.burst_budget_deg == LearningWindow.from_record(asdict(w)).burst_budget_deg == 3.0
    rows = attempt(w)
    monkeypatch.setattr(fv05_owner, "successful_write", lambda row: row["decision_anchor_ns"] + MS)
    labels = [r["student_prediction"]["fv05"] for r in rows]
    ids = np.asarray([p["event_index"] for p in labels])
    noise = np.asarray([p["perturb_deg"] for p in labels])
    credited = ids >= 0
    clipped = np.flatnonzero(credited)[0]
    credited[clipped] = False
    submitted = noise + 0.01
    submitted[clipped] = 0.01
    episode = SimpleNamespace(
        anchor=np.array([r["decision_anchor_ns"] for r in rows]),
        attributed=credited,
        mean=np.full(len(rows), 0.01),
        sent=submitted,
        event_ids=ids,
    )
    audit = fv05_owner._burst_audit(w, rows, CONTACT, episode)
    stats = fv05_owner._probe_coverage(w, audit, len(rows), episode)
    assert stats["complete"] and stats["budget_deg"] == 3.0
    assert stats["planned_feedback_ticks"] == 150
    assert stats["feedback_ticks"] == 149
    assert stats["planned_ticks"] == stats["submitted_ticks"] == 20
    assert stats["attributed_ticks"] == 19
    assert stats["planned_pct"] == pytest.approx(100 * 20 / 150)
    assert stats["submitted_pct"] == pytest.approx(100 * 20 / 149)
    assert stats["attributed_pct"] == pytest.approx(100 * 19 / 149)
    assert stats["planned_deg"] == pytest.approx(2.4)
    assert stats["submitted_deg"] == pytest.approx(2.4)
    assert stats["attributed_deg"] == pytest.approx(2.4 - abs(noise[clipped]))
    with pytest.raises(ValueError):
        fv05_owner._probe_coverage(w, audit, 150, episode)


def test_partial_coverage_counts_only_successful_writes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    import fv05_owner

    w = window(1)
    first = w.bursts[0]
    rows = attempt(w)[: first.offset_ms // 20 + 1]
    monkeypatch.setattr(
        fv05_owner,
        "successful_write",
        lambda row: None if row is rows[-1] else row["decision_anchor_ns"] + MS,
    )
    audit = fv05_owner._burst_audit(w, rows, CONTACT, None)
    stats = fv05_owner._probe_coverage(w, audit, len(rows) - 1, None)
    assert not stats["complete"] and stats["budget_deg"] == 1.2
    assert stats["submitted_ticks"] == 1
    assert stats["submitted_deg"] == abs(first.waveform()[0])
    assert stats["submitted_pct"] == pytest.approx(100 / (len(rows) - 1))
    assert stats["attributed_ticks"] is stats["attributed_pct"] is stats["attributed_deg"] is None
    aborted = fv05_owner._burst_audit(w, [], None, None)
    empty = fv05_owner._probe_coverage(w, aborted, 0, None)
    assert empty["feedback_ticks"] == empty["submitted_ticks"] == 0
    assert empty["submitted_pct"] is None


def test_half_coverage_uses_scheduled_events_at_feedback_resolution():
    base = window(1)
    spec = {
        "counts": [25, 25, 40],
        "amplitudes": [0.04] * 3,
        "ticks": [5] * 3,
        "seed": 42,
        "budget_deg": 12.0,
        "coverage_pct": 50.0,
    }
    program = Program(4, bursts=spec)
    w = replace(base, program=asdict(program), exposure=program.exposure())
    check = LearningFeedback.verifier(SimpleNamespace(window=LearningWindow.from_record(asdict(w))))
    rows = attempt(w, delay=11)
    offsets = [check(row, 0.01) for row in rows]
    assert len(rows) == 899
    assert np.count_nonzero(offsets) == 450
    assert sum(map(abs, offsets)) == pytest.approx(10.8)
    with pytest.raises(ValueError):
        replace(w, program={**w.program, "bursts": {**spec, "budget_deg": 10.7}})
