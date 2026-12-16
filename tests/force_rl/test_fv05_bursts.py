"""Random paired timings, independent replay checks and credit boundaries without devices."""

from dataclasses import asdict, replace
from itertools import pairwise

import numpy as np
import pytest

from lerobot.force_rl.fv05_bursts import Burst, Cursor, shape, spacing_ms
from lerobot.force_rl.fv05_continuous import Program
from lerobot.force_rl.fv05_data import MS, Episode, matched
from lerobot.force_rl.fv05_learning_v3 import Options, match, replay_masks, stages
from tests.force_rl.test_fv05_learning_v3 import pair


def spec(**changes):
    return {"counts": [3, 2, 2], "amplitudes": [0.045, 0.04, 0.05], "ticks": [4, 5, 1], "seed": 17, **changes}


def test_paired_bursts_have_common_times_and_differ_only_in_first_sign():
    p = Program(41, bursts=spec())
    other = Program(41, "R", bursts=spec())
    assert len({p.events(i)[0].offset_ms for i in range(1, 40, 2)}) > 8
    for i in reversed(range(1, 41, 2)):
        a, b = p.events(i), other.events(i + 1)
        assert (replace(a[0], sign=-a[0].sign), *a[1:]) == b
        assert len(a) == 7
        assert sum(sum(map(abs, e.waveform())) for e in a) == pytest.approx(p.burst_total_deg())
        assert p.burst_total_deg() <= 1.2
        for k, count in enumerate([3, 2, 2]):
            events = [e for e in a if e.stage == k]
            assert len(events) == count
            for x, y in pairwise(events):
                assert x.offset_ms + spacing_ms(x.ticks) <= y.offset_ms
            assert events[-1].offset_ms + spacing_ms(events[-1].ticks) <= 1000 * p.dwell_s[k]
            for event in events:
                assert len(event.waveform()) == event.ticks
                assert max(map(abs, event.waveform())) == event.amplitude
    copied = Program(**asdict(p))
    assert copied.events(41) == p.events(41)
    assert copied.events(1) != Program(41, bursts=spec(seed=23)).events(1)


@pytest.mark.parametrize(
    "change",
    [
        {"counts": [-1, 2, 3]},
        {"counts": [2, 0, 2]},
        {"counts": [2, 2]},
        {"counts": [30, 1, 1]},
        {"counts": [True, 2, 2]},
        {"amplitudes": [0.5, 0.1, 0.1]},
        {"amplitudes": [0.2] * 3},
        {"amplitudes": [0.1, 0.01, float("nan")]},
        {"ticks": [1, 5, 0]},
        {"ticks": [2, 4, 2.5]},
        {"amplitudes": [0.0001, 0.01, 0.05]},
        {"seed": 2**32},
    ],
)
def test_invalid_or_unobservable_probe_config_fails_before_drawing(change):
    with pytest.raises(ValueError):
        Program(10, bursts=spec(**change))


def test_single_tick_even_peak_and_missed_pulse_cannot_spill_or_retry():
    assert shape(1) == (1.0,) and max(shape(4)) == 1
    events = (Burst(0, 100, 0.05, 4, -1), Burst(0, 800, 0.1, 1, 1), Burst(1, 300, 0.12, 3, 1))
    cursor = Cursor(events, (3000 * MS, 6000 * MS))
    assert cursor.step(99 * MS, 0) == (-1, -1, 0.0)
    assert cursor.step(120 * MS, 0)[:2] == (0, 0)
    assert cursor.step(162 * MS, 0) == (-1, -1, 0.0)
    assert cursor.step(841 * MS, 0) == (-1, -1, 0.0)
    assert cursor.step(3300 * MS, 1)[:2] == (2, 0)
    with pytest.raises(ValueError):
        cursor.step(3310 * MS, 0)
    with pytest.raises(ValueError):
        Cursor((events[0], replace(events[1], offset_ms=120), events[2]), (3000 * MS, 6000 * MS))
    with pytest.raises(ValueError):
        Cursor((events[0], replace(events[1], offset_ms=2900), events[2]), (3000 * MS, 6000 * MS))


def pulse_episode(e, events, *, budget=None):
    perturb = np.zeros_like(e.perturb)
    for event in events:
        start = np.searchsorted(e.anchor, e.utility.edges[event.stage] + event.offset_ms * MS)
        perturb[start : start + event.ticks] = event.waveform()
    return replace(
        e,
        bursts=events,
        burst_budget_deg=budget,
        perturb=perturb,
        sent=perturb,
        proposal=perturb,
        before=np.r_[0, np.cumsum(perturb[:-1])],
    )


def test_multi_probe_credit_and_independent_replay():
    program = Program(2, bursts=spec())
    a, b = [pulse_episode(e, program.events(i)) for i, e in enumerate(pair(), 1)]
    restored = Episode.restore(a.state())
    assert restored.bursts == a.bursts and np.array_equal(restored.event_ids, a.event_ids)
    assert a.primary.sum() == 4 and a.attributed.sum() == 24
    scores = {e.uid: stages(e) for e in (a, b)}
    result = match([a, b], scores, Options("R"))
    assert result["end_ns"] == a.bursts[1].offset_ms * MS
    with pytest.raises(ValueError, match="primary-event"):
        matched(a, b)
    # Never treat later probes as more signed paired labels.
    altered = replace(b.bursts[1], sign=-b.bursts[1].sign)
    invalid = pulse_episode(b, (b.bursts[0], altered, *b.bursts[2:]))
    with pytest.raises(ValueError, match="primary event"):
        match([a, invalid], scores, Options("R"))
    state = a.state()
    state["bursts"][0]["sign"] *= -1
    with pytest.raises(ValueError):
        Episode.restore(state)
    state = a.state()
    state["bursts"][1]["offset_ms"] += 20
    with pytest.raises(ValueError):
        Episode.restore(state)
    # A single trace may have both signs, but cannot supply independent support.
    assert not replay_masks([a], "B")["policy"].any()
    masks = replay_masks([a, b], "B")
    assert masks["behavior"].sum() == 48
    assert len(np.unique(masks["event"][masks["behavior"]])) == 14
    assert not (masks["behavior"] & masks["recovery"]).any()
    assert set(masks["event"][masks["recovery"]]) == set(range(14))
    assert masks["policy"].any()
