"""Offline FV05 timing, identity, placement and non-resumption regressions."""

import json
import uuid
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.force_control.config import SafetyConfig, TeacherConfig
from lerobot.force_control.fake_hardware import FakeGripper, FakePlant
from lerobot.force_control.runtime import ForceRuntime
from lerobot.force_control.safety import SafetySupervisor
from lerobot.force_control.teacher import ForceTeacher
from lerobot.force_rl.fv05_data import MS, WINDOW, Exposure
from lerobot.force_rl.fv05_learning import Config
from lerobot.force_rl.fv05_plan import plan
from lerobot.force_student.fv04_ds42 import DS_ID, SOURCE_IP
from lerobot.force_student.fv04_online import TeacherApproachWindow
from lerobot.force_student.fv04_station import RETURN_LIMITS, digest
from lerobot.force_student.fv05_online import LearningWindow, Sequence
from lerobot.force_student.fv05_station import PURPOSE, check_scope, planned, validate_lock, verify_placement
from lerobot.force_student.pilot_data import sha256_file
from tests.force_control.hardware_helpers import ManualSensor, MemoryTrace
from tests.force_control.test_fv04_timing import target
from tests.force_control.test_runtime import Clock, track


def window(number=3):
    s = plan()[number - 1]
    return LearningWindow(
        WINDOW,
        0.1,
        3000.0,
        "b" * 64,
        approach_ns=6_000_000_000,
        last_slot_min_ns=10 * MS,
        number=number,
        actual_version=s.version,
        parent_sha256=DS_ID["sha256"] if s.method == "S" else "f" * 64,
        evidence="mock",
        exposure=Exposure(0.1, 5, 650, 0.04, 0.85) if s.learn else None,
    )


def test_frozen_evaluation_and_causal_mirror():
    result = []
    for n in (3, 4, 9, 11):
        seq = Sequence(LearningWindow.from_record(asdict(window(n))))
        values = []
        for j in range(9):
            row = {
                "decision_anchor_ns": (j + 1) * 20 * MS,
                "fv04": {"supported_end_ns": WINDOW},
                "force_target_effective_N": 2.0,
                "force_mean_N": 1.0 if j < 2 else 1.75,
            }
            event = seq.step(row, 0.51)
            values.append(event["perturb_deg"])
            assert event["proposal_deg"] == 0.51 + event["perturb_deg"]
        with pytest.raises(ValueError, match="out-of-order"):
            seq.step(row, 0.51)
        result.append(np.array(values))
    np.testing.assert_allclose(result[1], [0, 0, 0.025, 0.075, 0.1, 0.075, 0.025, 0, 0])
    np.testing.assert_array_equal(result[0], -result[1])
    assert not np.any(result[2:])
    for kw in (
        {"parent_sha256": "0" * 64},
        {"exposure": None},
        {"evidence": "simulation"},
        {"actual_version": "R6"},
    ):
        with pytest.raises(ValueError):
            replace(window(3), **kw)
    with pytest.raises(ValueError):
        replace(window(9), exposure=window(3).exposure)


def test_q07_and_ordinary_freshness_are_distinct():
    end = 334867456557400
    gate = target(end)
    gate.context.supported = window()
    assert gate.terminal_boundary(end - 5_279_300, end - 5_279_300) == end
    assert gate.terminal_boundary(end - 10 * MS, end - 11 * MS) is None
    gate.guard_live = lambda _now: None
    gate.decision = 167
    row = {"tick_id": 167, "feedback_stage": "force_feedback", "effective_send_deadline_ns": end}
    with pytest.raises(TimeoutError, match="remaining"):
        gate.before_write(row, end - 3_480_300)
    gate.before_write(row, end - 5 * MS)
    # A normal decision deadline inside the window keeps the original checks, not a second tail reserve.
    gate.before_write({**row, "effective_send_deadline_ns": end - 780 * MS}, end - 783 * MS)


@pytest.mark.parametrize("case", ["loss", "limit", "invalid", "withdraw", "normal"])
def test_monitored_tail_and_q05_no_reactivation(monkeypatch, case):
    clock = Clock()
    plant = FakePlant(response_time_s=0)
    sensor = ManualSensor(plant)
    device = FakeGripper(plant, clock=clock)
    trace = MemoryTrace()
    rt = ForceRuntime(
        device,
        sensor,
        ForceTeacher(TeacherConfig.fake(), close_sign=1),
        SafetySupervisor(SafetyConfig.fake(), close_sign=1),
        trace,
        clock=clock,
    )
    rt.open()
    try:
        track((rt, device, sensor, trace, clock))
        end = clock() + 21_496_000
        previous = rt.last_sent
        gate = target(end)
        gate.context.supported = window()
        gate.guard_live = lambda _t: None
        rt._fv04 = gate
        injected = []

        def advance(seconds):
            clock.advance(seconds)
            late = clock() >= end - 5_279_300
            a, b = 1.0, 1.0
            good = True
            if late and not injected:
                injected.append(clock())
                if case == "loss":
                    a, b = 0.04315, 0.05884
                elif case == "limit":
                    a = 1000.0
                elif case == "invalid":
                    good = False
                elif case == "withdraw":
                    gate.ended = True
            sensor._publish_sample(
                {"left.normal_force": a, "right.normal_force": b} if good else {},
                clock(),
                arrival_timestamp_ns=clock(),
                is_valid=good,
                status="ok" if good else "invalid",
                error=None if good else "injected",
            )

        monkeypatch.setattr("lerobot.force_control.runtime.time.sleep", advance)
        stopped = rt.wait_for_next_tick(end - 5_279_300)
        assert (
            stopped["phase"] == "FAULT" and stopped["send_status"] == "none" and stopped["communication_only"]
        )
        assert stopped["q_sent_deg"] is None and rt.last_sent == previous and injected
        if case in ("loss", "invalid", "limit"):
            assert gate.native_fault["arrival_ns"] == injected[0]
            with pytest.raises(ValueError):
                gate.guard_native(SimpleNamespace(is_valid=True), rt)
        if case == "normal":
            assert clock() == end and not gate.native_fault
    finally:
        rt.close()


def test_loss_at_owning_decision_latches_but_does_not_reinterpret_old_q():
    start = 50_000_000_000
    old = target(start + WINDOW)
    old.context.supported = TeacherApproachWindow(WINDOW, 0.1, 3000.0, "1" * 64, 6_000_000_000, 5 * MS)
    new = target(start + WINDOW)
    new.context.supported = window()
    new.accepted_feedback = 21
    owner = SimpleNamespace(
        config=SimpleNamespace(left_feature="L", right_feature="R"),
        safety=SimpleNamespace(config=SafetyConfig.fake()),
        clock=lambda: start + 450 * MS,
    )
    for i in range(9):
        value = {"L": 0.04315, "R": 0.05884} if i < 8 else {"L": 3.0, "R": 3.0}
        t = start + 449_897_600 + i * 2_500_000
        sample = SimpleNamespace(
            is_valid=True, sequence=i + 299, timestamp_ns=t - 50000, arrival_timestamp_ns=t, values=value
        )
        old.guard_native(sample, owner)
        with pytest.raises(ValueError, match="below supported contact"):
            new.guard_native(sample, owner)
    assert new.ended and new.native_fault["accepted_feedback"] == 21 and new.native_fault["sequence"] == 299
    assert not old.ended


def scope(base):
    conditions = {"X": {"bottle": "A", "target_N": 2.0}, "Y": {"bottle": "B", "target_N": 2.0}}
    rows = [planned(s, conditions) for s in plan()[:16]]
    lock = {
        "purpose": PURPOSE,
        "s0": DS_ID["sha256"],
        "teacher": list(SOURCE_IP),
        "configs": {r: asdict(Config(r, 0.1)) for r in "AR"},
        "template": asdict(window().exposure),
        "return_limits": RETURN_LIMITS,
        "schedule": digest([asdict(s) for s in plan()]),
        "code": "a" * 40,
        "order": rows,
        "physical": False,
        "conditions": conditions,
    }
    (base / "lock.json").write_text(json.dumps(lock))
    (base / "opening.json").write_text("test fixture")
    grant = {
        "purpose": PURPOSE,
        "code": lock["code"],
        "path": base.resolve().as_posix(),
        "lock": sha256_file(base / "lock.json"),
        "opening_rehearsal": sha256_file(base / "opening.json"),
        "first": 1,
        "through": 16,
        "mode": "attended_reposition",
        "session": "fixture",
        "units": {"A": ["example"]},
        "approved_order": rows,
        "approved_exposure": lock["template"],
        "approved_configs": digest(lock["configs"]),
        "authority_id": uuid.uuid4().hex,
        "authorization_source": "test",
        "opening_authorization": "test",
        **dict.fromkeys(
            (
                "prior_unloaded",
                "site_ready",
                "independent_support",
                "stationary_arm",
                "hands_clear",
                "stop_ready",
                "version_switch",
                "separate_return",
                "exploration",
            ),
            True,
        ),
    }
    return lock, grant


@pytest.mark.parametrize(
    "key,bad",
    [
        ("purpose", "ds42_vs_source_teacher_regrasp"),
        ("first", 2),
        ("through", 17),
        ("approved_exposure", None),
        ("approved_configs", "changed"),
        ("prior_unloaded", False),
        ("site_ready", False),
        ("stationary_arm", False),
        ("hands_clear", False),
        ("independent_support", False),
        ("exploration", False),
        ("version_switch", False),
        ("separate_return", False),
        ("stop_ready", False),
        ("authorization_source", ""),
        ("opening_authorization", ""),
        ("session", ""),
        ("code", "b" * 40),
        ("approved_order", []),
        ("mode", "fixed_placement_attended"),
    ],
)
def test_no_implicit_permission_or_foreign_envelope(tmp_path, key, bad):
    lock, grant = scope(tmp_path)
    assert check_scope(tmp_path, grant, lock, 1) == lock["order"][0]
    with pytest.raises(ValueError):
        check_scope(tmp_path, {**grant, key: bad}, lock, 1)
    (tmp_path / "STOP").touch()
    with pytest.raises(ValueError):
        check_scope(tmp_path, grant, lock, 1)


def test_no_shuffled_grant_incomplete_confirmation_or_reused_placement(tmp_path):
    lock, grant = scope(tmp_path)
    p = {
        "placement_id": "first",
        "repositioned": True,
        "grasp_point": "body",
        "unit_id": "example",
        "target_N": 2.0,
        "bottle": "A",
        "load_history": "new",
        "session": "fixture",
        "number": 1,
    }
    verify_placement(tmp_path, lock["order"][0], grant, p)
    with pytest.raises(ValueError):
        verify_placement(tmp_path, lock["order"][0], grant, {**p, "repositioned": False})
    lock["configs"]["A"]["shuffle"] = True
    with pytest.raises(ValueError):
        validate_lock(lock)


def test_fixed_scope_is_separate_and_does_not_pretend_to_reposition(tmp_path):
    from lerobot.force_student.fv05_station import FIXED

    lock, grant = scope(tmp_path)
    lock["conditions"]["X"]["bottle"] = "B"
    lock["mode"] = FIXED
    lock["order"] = [planned(s, lock["conditions"]) for s in plan()[:16]]
    (tmp_path / "lock.json").write_text(json.dumps(lock))
    grant.update(
        mode=FIXED,
        unit_id="test",
        units={"B": ["test"]},
        fixed_placement="seat",
        attended_fixed_authorized=True,
        independent_reposition=False,
        approved_order=lock["order"],
        lock=sha256_file(tmp_path / "lock.json"),
    )
    item = check_scope(tmp_path, grant, lock, 1)
    p = {
        "placement_id": "seat",
        "repositioned": False,
        "grasp_point": "body",
        "unit_id": "test",
        "target_N": 2.0,
        "bottle": "B",
        "load_history": "used",
        "session": "fixture",
        "number": 1,
    }
    verify_placement(tmp_path, item, grant, p)
    for key, value in (
        ("unit_id", "other"),
        ("attended_fixed_authorized", False),
        ("independent_reposition", True),
    ):
        with pytest.raises(ValueError):
            check_scope(tmp_path, {**grant, key: value}, lock, 1)
    with pytest.raises(ValueError):
        verify_placement(tmp_path, item, grant, {**p, "repositioned": True})


def test_normal_timed_stop_keeps_external_stops_and_uses_distinct_return_channel(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    from fv04_approach import StopChannel
    from fv05_field import return_channel

    station = tmp_path / "F001"
    station.mkdir()
    earlier = StopChannel(station / "STOP", batch_stop=tmp_path / "STOP")
    earlier.stop.set()
    closed = {
        "reviewed": True,
        "disabled": True,
        "resources_released": True,
        "closed": True,
        "operator_stop": False,
    }
    chan = return_channel(tmp_path, station, earlier, closed)
    assert earlier.stop.is_set() and not chan.stop.is_set()
    for k in closed:
        with pytest.raises(RuntimeError):
            return_channel(tmp_path, station, earlier, {**closed, k: not closed[k]})
    (tmp_path / "STOP").touch()
    with pytest.raises(RuntimeError):
        return_channel(tmp_path, station, earlier, closed)
    earlier.request_local_stop()
    with pytest.raises(RuntimeError):
        return_channel(tmp_path, station, earlier, closed)
