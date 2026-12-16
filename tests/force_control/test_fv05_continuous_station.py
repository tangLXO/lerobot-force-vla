"""No device access. Exercise the continuous station with temporary, synthetic receipts only."""

import threading
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.force_control.config import SafetyConfig, TeacherConfig
from lerobot.force_rl import fv05_retest as retest
from lerobot.force_rl.fv05_continuous import CONTINUOUS, Program
from lerobot.force_rl.fv05_data import MS, Exposure
from lerobot.force_rl.fv05_pilot import PILOT
from lerobot.force_student import fv05_station as station
from lerobot.force_student.fv04_station import digest
from lerobot.force_student.fv05_cycle import HOLD_NS, Cycle
from lerobot.force_student.fv05_online import ContinuousWindow, LearningFeedback
from lerobot.force_student.pilot_data import sha256_file
from tests.force_control.test_fv05_pilot_station import batch as pilot_fixture, write

batch = pilot_fixture


def continuous(batch, program):
    site, _, lock, grant = batch
    slots = program.slots()
    if program.random is not None:
        lock["conditions"] = {}
        grant["range_confirmed"] = True
    lock.update(
        study=CONTINUOUS,
        program=asdict(program),
        schedule=digest([asdict(s) for s in slots]),
        order=[station.planned(s, lock["conditions"], program=program) for s in slots],
        configs={program.route: {"route": program.route}},
    )
    grant.update(
        study=CONTINUOUS,
        program=asdict(program),
        version_switch=True,
        lock=write(site / "lock.json", lock),
        through=program.total,
        approved_order=lock["order"],
        approved_configs=digest(lock["configs"]),
    )
    return site, lock, grant


def placement(grant, n):
    return {
        "session": grant["session"],
        "unit_id": grant["unit_id"],
        "grasp_point": "body",
        "placement_id": grant["fixed_placement"],
        "bottle": "B",
        "number": n,
        "target_N": grant["approved_order"][n - grant["first"]]["target_N"],
        "repositioned": False,
        "load_history": "fixture",
    }


def test_resume_only_grants_remaining_grasps(batch):
    p = Program(8, starts_deg=[-252] * 4 + [-255] * 4)
    site, lock, grant = continuous(batch, p)
    lock.update(
        continuation={
            "mode": "resume",
            "route": "A",
            "evidence": "physical",
            "version": "A4",
            "through": 4,
            "completed": 4,
            "records": ["old"] * 4,
            "state_sha256": "fixture",
        },
        first_position=station.return_limits(-255),
        return_limits=station.batch_return_limits(p),
    )
    grant.update(
        lock=write(site / "lock.json", lock),
        first=5,
        approved_order=lock["order"][4:],
        first_position=lock["first_position"],
        return_stroke_deg=29.0,
    )
    row = station.check_scope(site, grant, lock, 5)
    assert row["plan"]["version"] == "A4"
    assert station.approved_return(grant, row)["goal_deg"] == -255
    station.verify_placement(site, row, grant, placement(grant, 5))
    with pytest.raises(ValueError):
        station.check_scope(site, grant, lock, 4)
    with pytest.raises(ValueError):
        station.check_scope(site, {**grant, "first": 1, "approved_order": lock["order"]}, lock, 1)


def closed(site, grant, n):
    folder = site / f"F{n:03}"
    folder.mkdir()
    write(folder / "batch.json", grant)
    write(
        folder / "record.json",
        {
            "slot": grant["approved_order"][n - 1]["plan"],
            "evidence": "physical",
            "reason": "timed",
            "opening": "fresh",
            "placement": placement(grant, n),
        },
    )


def test_approval_must_cover_role_schedule_updates_and_full_budget(batch):
    p = Program(7, "R", "Y", "X", "hold", "return_step")
    site, lock, grant = continuous(batch, p)
    assert station.check_scope(site, grant, lock, 1)["cycle"]["probe"] == "hold"
    assert retest.schedule(lock) == p.slots()
    for key, value in (
        ("study", PILOT),
        ("version_switch", False),
        ("training", False),
        ("through", 4),
        ("program", {**grant["program"], "second": "Y"}),
        ("program", None),
        ("exploration", False),
        ("independent_support", False),
        ("separate_return", False),
        ("recovered", station.OBSERVED_OPEN),
    ):
        with pytest.raises(ValueError):
            station.check_scope(site, {**grant, key: value}, lock, 1)
    with pytest.raises(ValueError):
        station.check_scope(site, grant, lock, 8)
    for field, value in (
        ("program", {**lock["program"], "total": 8}),
        ("program", {"total": 7}),
        ("order", lock["order"][:-1]),
        ("configs", {"A": {"route": "A"}}),
        ("program", {**lock["program"], "first": "X"}),
        ("program", {**lock["program"], "probe1": "build"}),
        ("template", {**lock["template"], "half_width": 0.5}),
    ):
        with pytest.raises(ValueError):
            station.validate_lock({**lock, field: value})


@pytest.mark.parametrize("n", [5, 33, 49, 337, 1001])
def test_every_switch_requires_all_four_preceding_openings_not_old_milestones(batch, monkeypatch, n):
    site, lock, grant = continuous(batch, Program(n))
    for prior in range(n - 4, n):
        closed(site, grant, prior)
    monkeypatch.setattr(station, "opening_manifest", lambda path: "fresh")
    item = station.check_scope(site, grant, lock, n)
    assert item["station"] == f"F{n:03}" and item["plan"]["version"] == f"A{n - 1}"
    station.verify_placement(site, item, grant, placement(grant, n))
    (site / f"F{n - 4:03}" / "STOP").touch()
    with pytest.raises(ValueError, match="Prior stop"):
        station.check_scope(site, grant, lock, n)


def test_pair_and_receipt_stay_bound_after_999(batch, monkeypatch):
    site, lock, grant = continuous(batch, Program(1000, "R"))
    closed(site, grant, 999)
    monkeypatch.setattr(station, "opening_manifest", lambda path: "fresh")
    item = station.check_scope(site, grant, lock, 1000)
    assert item["station"] == "F1000" and item["plan"]["version"] == "R996"
    station.verify_placement(site, item, grant, placement(grant, 1000))
    with pytest.raises(ValueError, match="pair changed"):
        station.verify_placement(site, item, grant, {**placement(grant, 1000), "grasp_point": "different"})
    with pytest.raises(ValueError, match="Prior stop"):
        station.check_scope(site, {**grant, "session": "different"}, lock, 1000)


RANDOM_SPEC = {
    "min_n": 1.5,
    "max_n": 3.0,
    "step_n": 0.25,
    "dwell_s": [4.25, 4.0, 5.0, 6.0],
    "seed": 1374,
    "max_jump_n": 0.5,
}


def test_random_lock_includes_paired_targets_durations_and_range_consent(batch):
    p = Program(11, "A", probe1="step", probe2="hold", random=RANDOM_SPEC)
    site, lock, grant = continuous(batch, p)
    station.check_scope(site, grant, lock, 1)
    for i in range(0, 10, 2):
        a, b = lock["order"][i : i + 2]
        assert a["cycle"] == b["cycle"] == asdict(p.cycle(i + 1))
        assert a["target_N"] == b["target_N"] == a["cycle"]["goals"][0]
        assert a["slot"] == b["slot"] == "B"
        assert a["plan"]["condition"] == b["plan"]["condition"] == f"pair{i // 2 + 1}"
    with pytest.raises(ValueError, match="calibrated"):
        station.check_scope(site, {**grant, "range_confirmed": False}, lock, 1)
    with pytest.raises(ValueError):
        station.check_scope(site, {**grant, "program": asdict(Program(11))}, lock, 1)
    with pytest.raises(ValueError):
        station.planned(p.slot(1), {})
    with pytest.raises(ValueError):
        station.planned(p.slot(1), {"X": {"target_N": 2.0, "bottle": "B"}}, program=p)
    for field in ("goals", "dwell_s"):
        changed = deepcopy(lock)
        changed["order"][1]["cycle"][field][2] += 0.1
        with pytest.raises(ValueError, match="Modified protocol"):
            station.validate_lock(changed)


def test_profile_checks_endpoints_even_if_never_drawn(batch):
    p = Program(1, random={**RANDOM_SPEC, "dwell_s": [4.0]})
    _, lock, _ = continuous(batch, p)
    safety = SafetyConfig.fake()
    goal = p.cycle(1).initial
    assert 1.5 < goal < 3
    station._validate_random_profile(lock, TeacherConfig.fake(force_target_N=goal), safety, 1)
    for field in ("target_min_N", "target_max_N"):
        restricted = TeacherConfig.fake(force_target_N=goal, **{field: goal})
        with pytest.raises(ValueError, match="outside"):
            station._validate_random_profile(lock, restricted, safety, 1)
    with pytest.raises(ValueError, match="hard"):
        station._validate_random_profile(
            lock, TeacherConfig.fake(), SafetyConfig.fake(hard_force_limit_left_N=3.0), 1
        )


def test_random_condition_names_record_trajectory_without_legacy_times(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    from fv05_field import _fixed_condition

    p = Program(2, random=RANDOM_SPEC)
    item = station.planned(p.slot(1), {}, program=p)
    name = _fixed_condition(item, p.cycle(1))
    assert name == _fixed_condition(item, p.cycle(2))
    assert "-5-5-8" not in name
    for goal, seconds in zip(p.cycle(1).goals, RANDOM_SPEC["dwell_s"], strict=True):
        assert f"{goal}N_{seconds}s" in name
    assert _fixed_condition({"slot": "B", "target_N": 2.0}, Cycle(2.0, "build")) == "B-2N-fixed-5-5-8"


@pytest.mark.parametrize("spec", [None, RANDOM_SPEC])
def test_preflight_and_owner_require_the_current_candidate_and_approval(batch, monkeypatch, spec):
    _, history, _, _ = batch
    p = Program(9, "R", random=spec)
    site, lock, grant = continuous(batch, p)
    safety = SafetyConfig.fake()
    lock["safety"] = digest(asdict(safety))
    historical = history / "F24-01" / "lock.json"
    monkeypatch.setattr(
        station, "F24_LOCK", write(historical, {**retest.read_json(historical), "safety": lock["safety"]})
    )
    grant["lock"] = write(site / "lock.json", lock)
    for n in range(1, 5):
        closed(site, grant, n)
    monkeypatch.setattr(station, "opening_manifest", lambda path: "fresh")
    monkeypatch.setattr(station, "check_return_read", lambda *_args, **_kwargs: None)
    inputs = history / "F001_live_features.npy"
    values = np.zeros((424, 79))
    values[:, 8] = 2
    values[1, 8] = 3
    np.save(inputs, values)
    monkeypatch.setattr(station, "OBSERVED_INPUTS", sha256_file(inputs))
    path = site / "candidate.pt"
    path.write_bytes(b"synthetic placeholder")
    checksum = sha256_file(path)

    def resolve(folder, source, slot):
        assert folder == site and source == lock and slot == p.slot(5)
        return path, "R4"

    monkeypatch.setattr(retest, "resolve_actor", resolve)
    item = lock["order"][4]
    d = site / item["station"]
    d.mkdir()
    teacher = TeacherConfig.fake(force_target_N=item["target_N"])
    win = ContinuousWindow(
        HOLD_NS if spec is None else p.cycle(5).duration_ns,
        0.1,
        3000.0,
        "b" * 64,
        approach_ns=6_000_000_000,
        last_slot_min_ns=10 * MS,
        number=5,
        actual_version="R4",
        parent_sha256=checksum,
        evidence="physical",
        exposure=Exposure(**lock["template"]),
        cycle=Cycle(**item["cycle"]) if spec is None else p.cycle(5),
        program=asdict(p),
    )
    policy = object.__new__(LearningFeedback)
    policy.identity = {"sha256": checksum}
    policy.window = win
    policy.origin = {"lock_sha256": grant["lock"]}
    policy.ended = False
    policy.aligned = None
    policy.accepted_feedback = 0
    policy.history = SimpleNamespace(last_tick=None)
    policy.context = None
    policy.net = SimpleNamespace(predict=lambda x: x[:, 8])
    info = {
        **item,
        "policy": policy.identity,
        "supported": asdict(win),
        "revision": lock["code"],
        "profile": station.PROFILE,
        "settings_sha256": lock["settings_sha256"],
        "calibration_sha256": lock["calibration_sha256"],
        "safety": asdict(safety),
        "teacher": asdict(teacher),
    }
    assert station.observed_preflight(d, policy, info)["policy"] == checksum
    if spec is not None:
        with pytest.raises(ValueError):
            station.observed_preflight(d, policy, {**info, "calibration_sha256": "other"})
    ready = {
        "item": item,
        "site": site.as_posix(),
        "id": "fixture",
        "decision": station.FIXED,
        "scope": digest(grant),
        "batch": grant["authority_id"],
        "safety_confirmed": True,
        "when": 1,
        "placement": placement(grant, 5),
    }
    approval = {
        "batch_sha256": write(d / "batch.json", grant),
        "number": 5,
        "operator_sha256": write(d / "local-ready.json", ready),
        "authority_id": "fixture",
        "batch": grant["authority_id"],
        "batch_lock": grant["lock"],
        "authorization_source": grant["authorization_source"],
        "fixture": "recorded-inputs.json",
        "grasp_point": "body",
    }
    config = SimpleNamespace(
        student=SimpleNamespace(checkpoint=path, checkpoint_sha256=checksum),
        runtime=SimpleNamespace(object_id="development_bottle_B", joint_names=("gripper",)),
        close_sign=1,
        teacher=teacher,
        safety=safety,
    )
    live = SimpleNamespace(stop=threading.Event(), batch_stop=site / "STOP")
    args = (d, approval, info, config, policy, SimpleNamespace(supported=win), live, None, 2)
    station.verify_learning(*args)
    policy.origin["lock_sha256"] = "another batch"
    with pytest.raises(ValueError):
        station.observed_preflight(d, policy, info)
    with pytest.raises(ValueError):
        station.verify_learning(*args)
    policy.origin["lock_sha256"] = grant["lock"]
    path.write_bytes(b"replaced checkpoint")
    with pytest.raises(ValueError):
        station.verify_learning(*args)
