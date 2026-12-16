"""Configurable exposure, contact-window denominators and dense paired schedules."""

from dataclasses import asdict

import pytest

from lerobot.force_rl.fv05_bursts import MS, Burst, Cursor, coverage_counts, nominal_ticks
from lerobot.force_rl.fv05_continuous import Program
from lerobot.force_rl.fv05_data import Episode
from lerobot.force_rl.fv05_learning_v3 import Options, match, stages
from tests.force_rl.test_fv05_bursts import pulse_episode
from tests.force_rl.test_fv05_learning_v3 import pair


def dense(**changes):
    return {
        "counts": [25, 25, 40],
        "ticks": [5] * 3,
        "amplitudes": [0.04] * 3,
        "seed": 2026,
        "budget_deg": 10.8,
        "coverage_pct": 50,
        **changes,
    }


def test_whole_contact_window_cover_and_no_budget_based_amplitude_scaling():
    assert nominal_ticks([4, 4, 5, 5]) == 900
    assert coverage_counts([4, 4, 5, 5], [5] * 4, 50) == [20, 20, 25, 25]
    assert coverage_counts([5, 5, 8], [5] * 3, 50) == [25, 25, 40]
    assert coverage_counts([3], [5], 50) == [15]
    a = Program(6, bursts=dense())
    b = Program(6, bursts=dense(budget_deg=21))
    assert a.events(1) == b.events(1)
    assert len(a.events(1)) == 90
    assert a.burst_total_deg() == pytest.approx(10.8)
    assert b.burst_total_deg() == pytest.approx(a.burst_total_deg())
    assert a.events(1)[1:] == b.events(2)[1:]
    assert a.events(1)[1].offset_ms - a.events(1)[0].offset_ms >= 480
    assert a.events(1) != a.events(3)
    for k in range(3):
        assert abs(sum(e.sign for e in a.events(1)[1:] if e.stage == k)) <= 1
    with pytest.raises(ValueError, match="10.8"):
        Program(6, bursts=dense(budget_deg=1.2))
    with pytest.raises(ValueError, match="budget"):
        Cursor(a.events(1), [5000 * MS, 10000 * MS, 18000 * MS], budget_deg=10.79)


def test_dense_episode_restore_preserves_approval_and_primary_window():
    p = Program(2, bursts=dense())
    a, b = [pulse_episode(e, p.events(i), budget=10.8) for i, e in enumerate(pair(), 1)]
    state = a.state()
    e = Episode.restore(state)
    assert e.burst_budget_deg == 10.8 and e.primary.sum() == 5 and e.attributed.sum() == 450
    assert e.bursts == a.bursts
    scores = {z.uid: stages(z) for z in (a, b)}
    info = match([a, b], scores, Options("R"))
    assert info["end_ns"] == p.events(1)[1].offset_ms * MS
    state["burst_budget_deg"] = 1.2
    with pytest.raises(ValueError, match="budget"):
        Episode.restore(state)
    del state["burst_budget_deg"]
    with pytest.raises(ValueError):
        Episode.restore(state)


def test_dense_delays_cannot_shift_remaining_events_or_overrun_a_stage():
    events = (Burst(0, 100, 0.1, 5, 1), Burst(0, 220, 0.1, 5, -1))
    c = Cursor(events, [3000 * MS], budget_deg=2)
    times = [115, 155, 195, 205, 225, 245, 265, 285, 305]
    assert [c.step(t * MS, 0)[0] for t in times] == [0, 0, 0, -1, 1, 1, 1, 1, 1]
    with pytest.raises(ValueError):
        Cursor((events[0], Burst(0, 200, 0.1, 5, -1)), [3000 * MS], budget_deg=2)


def test_manual_counts_use_same_explicit_budget_without_changing_old_records():
    spec = dense()
    del spec["coverage_pct"]
    program = Program(4, bursts=spec)
    assert Program(**asdict(program)) == program
    del spec["budget_deg"]
    with pytest.raises(ValueError):
        Program(4, bursts=spec)
    old = Program(4, bursts={**spec, "counts": [2, 2, 2]})
    assert "budget_deg" not in asdict(old)["bursts"]
    assert old.burst_total_deg() == pytest.approx(0.72)


@pytest.mark.parametrize("bad", [0, -1, True, "1", float("nan"), float("inf"), None])
def test_invalid_budget_fails_closed(bad):
    with pytest.raises(ValueError):
        Program(4, bursts=dense(budget_deg=bad))


@pytest.mark.parametrize("bad", [100, 99, 0, -1, True, "1", float("nan"), float("inf"), None])
def test_invalid_or_unreachable_coverage_is_reported(bad):
    with pytest.raises(ValueError):
        coverage_counts([4, 4, 5, 5], [5] * 4, bad)
    with pytest.raises(ValueError):
        Program(4, bursts=dense(coverage_pct=bad))


def test_tampering_or_mixed_stage_rounding():
    with pytest.raises(ValueError, match="占比"):
        Program(4, bursts=dense(counts=[24, 25, 40]))
    lengths = [3, 3.25, 3.5, 3.317, 4.6]
    ticks = [2, 7, 4, 9, 5]
    counts = coverage_counts(lengths, ticks, 50)
    real = sum(n * t for n, t in zip(counts, ticks, strict=True))
    assert abs(real - nominal_ticks(lengths) * 0.5) <= 1
