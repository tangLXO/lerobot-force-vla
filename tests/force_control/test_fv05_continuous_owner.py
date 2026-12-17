"""No device access. Check scheduled versions, intervention timing and replay identity."""

from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lerobot.force_rl.fv05_continuous import CONTINUOUS, Program
from lerobot.force_rl.fv05_data import MS, Exposure
from lerobot.force_student.fv04 import RELATIVE, WIDTH, FeedbackNet, Scales, specification
from lerobot.force_student.fv04_ds42 import DS_ID
from lerobot.force_student.fv04_scoring import (
    RandomCycleScore,
    Window,
    _cycle_integral,
    force_passed,
    read_window,
)
from lerobot.force_student.fv05_cycle import HOLD_NS, NS, Cycle, cycle_for
from lerobot.force_student.fv05_online import ContinuousWindow, LearningFeedback, LearningWindow, Sequence
from lerobot.force_student.pilot_data import sha256_file


def window(program, n, sha="b" * 64):
    slot = program.slot(n)
    cycle = (
        program.cycle(n)
        if program.random is not None
        else cycle_for(slot, 2.0 if slot.condition == "X" else 3.0)
    )
    return ContinuousWindow(
        cycle.duration_ns if program.random is not None else HOLD_NS,
        0.1,
        3000.0,
        "a" * 64,
        approach_ns=6 * NS,
        last_slot_min_ns=10 * MS,
        number=n,
        actual_version=slot.version,
        parent_sha256=DS_ID["sha256"] if slot.version == "S0" else sha,
        evidence="mock",
        exposure=Exposure(0.4, 5, 650, 0.04, 0.85),
        cycle=cycle,
        program=asdict(program),
    )


def random_program(dwell, probe="hold"):
    spec = {"min_n": 2.2, "max_n": 2.7, "step_n": 0.5, "max_jump_n": 0.5, "seed": 8231, "dwell_s": dwell}
    return Program(4, probe1=probe, probe2=probe, random=spec)


@pytest.mark.parametrize("plan", [Program(4), random_program([3.0, 3.0])])
def test_only_continuous_grasps_use_15_ms_force_coverage(monkeypatch, plan):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    from fv05_owner import _scoring_window

    cycle = window(plan, 1).cycle
    base = Window(cycle.initial, 3 * NS, 400 * MS, 0.25, 10 * MS, 0.1, 40 * MS)
    score = _scoring_window(base, cycle, continuous=True)
    assert score.max_gap_ns == 15 * MS
    assert score.max_control_gap_ns == 40 * MS
    assert _scoring_window(base, cycle).max_gap_ns == 10 * MS
    assert read_window(asdict(score)) == score


@pytest.mark.parametrize("dwell", [[3.0], [20.0], [3.0, 3.0], [3.0, 3.1, 3.317, 3.765, 3.345]])
def test_random_cycle_score_uses_all_and_only_registered_segments(dwell):
    program = random_program(dwell)
    w = window(program, 1)
    cycle = w.cycle
    assert window(program, 2).cycle == cycle
    assert LearningWindow.from_record(asdict(w)) == w
    changed = replace(cycle, dwell_s=[*dwell[:-1], dwell[-1] + 1.0])
    with pytest.raises(ValueError):
        replace(w, cycle=changed, duration_ns=changed.duration_ns)
    with pytest.raises(ValueError):
        replace(w, cycle=replace(cycle, goals=[4.9, *cycle.goals[1:]]))
    score = RandomCycleScore(cycle.initial, w.duration_ns, 400 * MS, 0.25, 10 * MS, 0.1, 40 * MS, cycle)
    assert read_window(asdict(score)) == score
    bad = asdict(score)
    del bad["cycle"]["protocol"]
    with pytest.raises(ValueError):
        read_window(bad)
    with pytest.raises(ValueError):
        replace(score, cycle=changed)
    edges = cycle.deadlines_ns[:-1]
    ticks = range(5 * MS, w.duration_ns, 5 * MS)
    samples = [(i, t, t, *([cycle.at(cycle.stage(t))] * 2)) for i, t in enumerate(ticks)]
    primary = _cycle_integral(samples, 0, w.duration_ns, w.duration_ns, score, edges)
    assert [part["target_N"] for part in primary["segments"]] == cycle.goals
    assert force_passed(primary, 0.99)
    assert not force_passed({**primary, "segments": primary["segments"][:-1]}, 0.99)
    assert not force_passed({"segments": primary["segments"][:1]}, 0.99)


@pytest.mark.parametrize("out_of_band_ms,expected", [(None, 1000), (920, 1340), (1080, 1500), (1100, None)])
def test_random_hold_requires_uninterrupted_dwell_and_remaining_time(out_of_band_ms, expected):
    w = window(random_program([3.0, 3.0]), 1)
    seq = Sequence(w)
    edge = w.cycle.deadlines_ns[0]
    goal = w.cycle.goals[-1]
    active = []
    for age in range(0, 3000, 20):
        out = out_of_band_ms is not None and age in (920, out_of_band_ms)
        row = {
            "decision_anchor_ns": edge + age * MS,
            "target_version": 1,
            "fv04": {"supported_end_ns": w.duration_ns, "target_effective_ns": edge},
            "force_target_effective_N": goal,
            "force_mean_N": goal - (0.2 if out else 0.10),
        }
        if seq.step(row, 0.03)["perturb_deg"]:
            active.append(age)
    assert active == ([] if expected is None else list(range(expected, expected + 100, 20)))


def test_assemble_checks_later_force_before_loading_actor(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    import fv05_owner

    program = random_program([3.0, 3.0], "step")
    w = window(program, 1)
    seen = []

    def validate(goal):
        seen.append(goal)
        if goal == w.cycle.goals[-1]:
            raise ValueError("second goal blocked")

    cfg = SimpleNamespace(teacher=SimpleNamespace(validate_target=validate))
    score = Window(2.0, 3 * NS, 400 * MS, 0.25, 10 * MS, 0.1, 40 * MS)
    monkeypatch.setattr(fv05_owner, "profile", lambda *a, **k: (cfg, None, score, None, {}))
    with pytest.raises(ValueError, match="second goal blocked"):
        fv05_owner.assemble(
            None,
            None,
            None,
            w.slot,
            bottle="B",
            target=w.cycle.initial,
            actor_path=Path("not-loaded.pt"),
            version=w.actual_version,
            template=w.exposure,
            evidence=w.evidence,
            cycle=asdict(w.cycle),
            program=w.program,
        )
    assert seen == w.cycle.goals


@pytest.mark.parametrize("route", ["A", "R"])
def test_parent_changes_only_on_group_boundaries_and_never_falls_back(route):
    program = Program(341, route, "Y", "X", "step", "hold")
    for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 337, 341):
        w = window(program, n)
        assert w.actual_version == ("S0" if n <= 4 else f"{route}{(n - 1) // 4 * 4}")
        assert w.slot == program.slot(n)
        assert w.study == CONTINUOUS
        assert LearningWindow.from_record(asdict(w)) == w
        assert w.cycle.initial == (3 if (n - 1) % 4 < 2 else 2)
        assert w.cycle.probe == ("step" if (n - 1) % 4 < 2 else "hold")
    w = window(program, 9)
    for change in (
        {"program": {}},
        {"program": asdict(replace(program, total=8))},
        {"actual_version": "S0", "parent_sha256": DS_ID["sha256"]},
        {"parent_sha256": DS_ID["sha256"]},
        {"actual_version": f"{route}4"},
        {"actual_version": f"{route}12"},
        {"actual_version": "R8" if route == "A" else "A8"},
        {"cycle": Cycle(3, "hold")},
        {"cycle": Cycle(2, "step")},
        {"exposure": None},
        {"exposure": Exposure(0.5, 5, 650, 0.04, 0.85)},
        {"number": 342},
        {"number": 0},
    ):
        with pytest.raises(ValueError):
            replace(w, **change)
    record = asdict(w)
    with pytest.raises(ValueError):
        LearningWindow.from_record({**record, "study": "wrong"})
    with pytest.raises(ValueError):
        cycle_for(replace(w.slot, sign="-"), 3)
    restored = LearningWindow.from_record(record)
    record["program"]["total"] = 3
    assert restored.slot == program.slot(9)


@pytest.mark.parametrize(
    "probe,stage,age", [("build", 0, 200), ("step", 1, 200), ("return_step", 2, 200), ("hold", 2, 3100)]
)
def test_only_one_five_tick_template_at_selected_stage(probe, stage, age):
    program = Program(12, "R", "X", "Y", probe, probe)
    offsets = []
    for n in (5, 6):
        w = window(program, n)
        seq = Sequence(w)
        edge = stage * 5 * NS
        goal = w.cycle.at(stage)
        steps = []
        for j in range(8):
            row = {
                "decision_anchor_ns": edge + (age + j * 20) * MS,
                "target_version": stage,
                "fv04": {"supported_end_ns": HOLD_NS, "target_effective_ns": edge},
                "force_target_effective_N": goal,
                "force_mean_N": goal - w.cycle.direction(stage) * 0.2,
            }
            event = seq.step(row, 0.03)
            assert event["version"] == "R4" and event["plateau"] == stage
            steps.append(event["perturb_deg"])
        offsets.append(np.array(steps))
    np.testing.assert_array_equal(offsets[0], -offsets[1])
    np.testing.assert_allclose(abs(offsets[0]), [0.1, 0.3, 0.4, 0.3, 0.1, 0, 0, 0])


@pytest.fixture
def checkpoint(tmp_path):
    with torch.random.fork_rng():
        torch.manual_seed(42)
        actor = FeedbackNet(
            "MLP-Summary", Scales(torch.zeros(WIDTH), torch.ones(WIDTH), 0.0, 0.1), normalization=RELATIVE
        )
    path = tmp_path / "actor.pt"

    def create(**changes):
        origin = {
            "epoch": 4,
            "seed": 42,
            "source": "fv05_v3a_mock_replay_A",
            "s0": DS_ID["sha256"],
            "evidence": "v3a_mock_replay",
            "config": {"route": "A"},
            "research_only": True,
            "continuous_study": CONTINUOUS,
            "lock_sha256": "d" * 64,
            **changes,
        }
        torch.save(
            {
                "specification": specification(actor.method, actor.normalization),
                "model": actor.state_dict(),
                "provenance": origin,
            },
            path,
        )
        return path, window(Program(8), 5, sha256_file(path))

    return create


def test_only_exact_model_version_route_and_evidence(checkpoint):
    path, w = checkpoint()
    model = LearningFeedback(path, w)
    assert model.identity["sha256"] == w.parent_sha256
    with pytest.raises(ValueError):
        LearningFeedback(path, replace(w, evidence="physical"))
    with pytest.raises(ValueError):
        LearningFeedback(path, replace(w, parent_sha256="f" * 64))
    # A v2 window can refer to an earlier actor, but never to this v3 study.
    raw = asdict(w)
    del raw["study"], raw["program"]
    legacy = LearningWindow.from_record(
        {**raw, "number": 9, "cycle": asdict(Cycle(2.0, "none")), "exposure": None}
    )
    with pytest.raises(ValueError):
        LearningFeedback(path, legacy)
    for bad in (
        {"continuous_study": None},
        {"lock_sha256": ""},
        {"epoch": 8},
        {"s0": "wrong"},
        {"source": "fv05_mock_A"},
        {"research_only": False},
        {"evidence": "v3a_physical_replay"},
        {"config": {"route": "R"}},
        {"frozen_only": True},
    ):
        with pytest.raises(ValueError):
            LearningFeedback(*checkpoint(**bad))


def test_assemble_rejects_altered_program_before_loading_files(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    from fv05_owner import assemble

    program = Program(12)
    slot = program.slot(5)
    opts = {
        "program": asdict(program),
        "bottle": "B",
        "target": 2.0,
        "version": "A4",
        "actor_path": Path("not-loaded.pt"),
        "template": Exposure(0.4, 5, 650, 0.04, 0.85),
        "evidence": "mock",
        "cycle": asdict(cycle_for(slot, 2.0)),
    }
    for changes in (
        {"program": None},
        {"program": {}},
        {"program": {"total": 12}},
        {"program": asdict(replace(program, route="R"))},
        {"bottle": "A"},
        {"target": 3.0},
        {"version": "S0"},
        {"cycle": asdict(Cycle(2.0, "return_step"))},
    ):
        with pytest.raises(ValueError):
            assemble(None, None, None, slot, **{**opts, **changes})
