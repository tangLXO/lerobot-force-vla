"""No physical transports. Verify the state and motion contracts for a separate fixed-position unload."""

from __future__ import annotations

import importlib
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from lerobot.force_control.config import SafetyConfig, TeacherConfig
from lerobot.force_control.opening import FirstPosition, OpeningGuard, OpeningPosition
from lerobot.force_control.types import ControlPhase
from lerobot.force_student.fv04_station import RETURN_LIMITS, check_return_read
from lerobot.scripts.lerobot_force_teacher import ForceTeacherRunConfig


@pytest.fixture
def program(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    return importlib.import_module("fv04_unload")


def outward():
    return OpeningPosition(measured_deg=-236.0, **RETURN_LIMITS)


def step(
    guard,
    *,
    q=-252.0,
    previous=-252.0,
    sent=-252.0,
    left=0.0,
    right=0.0,
    seq=1,
    angle=1,
    now=20_000_001,
    dt=0.02,
):
    x = SimpleNamespace(
        now_ns=now,
        dt_control_s=dt,
        q_prev_sent_deg=previous,
        q_measured_deg=q,
        force=SimpleNamespace(left_N=left, right_N=right, sequence=seq),
    )
    p = SimpleNamespace(
        phase=ControlPhase.POSITION_HOLD,
        next_phase=ControlPhase.POSITION_HOLD,
        tracking_tag="position_hold",
        teacher_feedback_active=False,
        q_candidate_deg=sent,
    )
    d = SimpleNamespace(q_after_safety_deg=sent, safety_override=False)
    guard.before_send(x, p, d, angle)


@pytest.mark.parametrize("wrong", [-260.0, -252.0, -251.0, -225.0, float("nan"), float("inf")])
def test_wrong_side_or_outside_guard(wrong):
    with pytest.raises(ValueError):
        replace(outward(), measured_deg=wrong)


def test_01a_return_accepts_recorded_third_tick_but_not_reversal_or_overspeed():
    from lerobot.force_student.fv01a import position_limits

    # Third opening tick of 20261221-110157, including actual elapsed time.
    limits = position_limits(-255, 150)
    move = OpeningPosition(measured_deg=-165.03081682060278, **limits)
    guard = OpeningGuard(move)
    guard.start(move.measured_deg, 1)
    tick = {"previous": -169.37866469861464, "sent": -172.40963969861465, "dt": 0.0202065}
    step(guard, q=-165.42424171998306, **tick)
    with pytest.raises(RuntimeError, match="向内闭合"):
        step(guard, q=-173, **tick)
    with pytest.raises(RuntimeError, match="return_direction_or_scope"):
        step(guard, q=-165.42424171998306, **{**tick, "dt": 0.01})
    initial = OpeningGuard(FirstPosition(measured_deg=move.measured_deg, **limits))
    initial.start(move.measured_deg, 1)
    step(initial, q=-165.42424171998306, **tick)
    with pytest.raises(RuntimeError, match="反向运动"):
        step(initial, q=-173, **tick)
    for kind in (OpeningPosition, FirstPosition):
        original = OpeningGuard(kind(measured_deg=-236, **RETURN_LIMITS))
        original.start(-236, 1)
        with pytest.raises(RuntimeError, match="return_would_close_or_excessive_lag"):
            step(original, q=-236, previous=-240.3, sent=-240.6)


def test_open_guard_endpoint_and_observations():
    guard = OpeningGuard(outward())
    with pytest.raises(RuntimeError):
        guard.start(-250.0, 1)
    guard.start(-236.0, 1)
    with pytest.raises(RuntimeError):
        guard.start(-236.0, 2)
    step(guard, q=-236.0, previous=-236.0, sent=-236.4)
    for kwargs in [
        {"q": -230.0},
        {"q": -254.0},
        {"previous": -236.0, "sent": -235.9},
        {"previous": -236.0, "sent": -236.401},
        {"sent": -252.5},
        {"now": 2_000_000_001},
    ]:
        with pytest.raises(RuntimeError):
            step(guard, **kwargs)
    with pytest.raises(RuntimeError):
        step(guard, q=-247, previous=-245, sent=-245.4)
    with pytest.raises(RuntimeError):
        step(guard, q=-252.6, previous=-252, sent=-252)
    owner = SimpleNamespace(
        config=SimpleNamespace(left_feature="l", right_feature="r"),
        clock=lambda: 100_000,
        safety=SimpleNamespace(config=SafetyConfig.fake()),
    )
    guard.next_seq = 1
    for i in range(1, 26):
        guard.observe(
            SimpleNamespace(
                values={"l": 0.01, "r": 0.2 if i == 20 else 0.0},
                sequence=i,
                timestamp_ns=i,
                arrival_timestamp_ns=i,
                is_valid=True,
            ),
            owner,
        )
    assert guard.confirmed == 5 and not guard.reached
    step(guard, angle=3)
    assert guard.reached
    for wrong in [-251.8, -252.5, float("nan")]:
        with pytest.raises(RuntimeError):
            guard.check_receipt(-252.0, wrong)


def reading(q):
    names = (
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_yaw",
        "wrist_roll",
        "gripper",
    )
    axes = []
    for k, t in enumerate((1, 500_000_000, 1_005_000_000)):
        joints = [
            {
                "name": n,
                "motor_id": i,
                "feedback_id": 16 + i,
                "position_deg": q,
                "receive_timestamp_ns": t + 200,
                "status_code": 0,
            }
            for i, n in enumerate(names, 1)
            if k != 1 or i == 7
        ]
        axes.append(
            {"started_ns": t, "completed_ns": t + 1000, "error": None, "missing": [], "feedback": joints}
        )
    raw = [
        {
            "is_valid": True,
            "values": {"left.normal_force": 0.03, "right.normal_force": -0.02},
            "timestamp_ns": i * 2_500_000,
            "arrival_timestamp_ns": i * 2_500_000 + 500,
            "sequence": i,
        }
        for i in range(1, 402)
    ]
    return {
        "final_disabled_observed": True,
        "motor_commands": 0,
        "cleanup_errors": [],
        "force_overflow": 0,
        "settings_sha256": "fixture",
        "force_resources_released": True,
        "angle_resources_released": True,
        "angle_batches": axes,
        "raw_force": raw,
    }


@pytest.mark.parametrize(
    "fault",
    [
        "changed_settings",
        "remaining",
        "still_enabled",
        "wrong_angle",
        "invalid",
        "cleanup",
        "no_pair",
        "missing",
        "loaded_opposite",
        "nonfinite",
    ],
)
def test_postread_needs_both_pads_and_all_disabled(fault):
    raw = reading(-252.0)
    assert check_return_read(raw, "fixture", ending=True)["observed_seven_disabled"]
    sample = raw["raw_force"][0]
    if fault == "remaining":
        sample["values"]["left.normal_force"] = 0.11
    if fault == "changed_settings":
        raw["settings_sha256"] = "other"
    if fault == "still_enabled":
        raw["angle_batches"][1]["feedback"][0]["status_code"] = 1
    if fault == "wrong_angle":
        raw = reading(-249.0)
    if fault == "invalid":
        sample["is_valid"] = False
    if fault == "cleanup":
        raw["force_resources_released"] = False
    if fault == "no_pair":
        raw["raw_force"] = []
    if fault == "missing":
        raw["angle_batches"][0]["missing"] = ["gripper"]
    if fault == "loaded_opposite":
        sample["values"] = {"left.normal_force": 0.5, "right.normal_force": -0.5}
    if fault == "nonfinite":
        sample["values"]["left.normal_force"] = float("nan")
    with pytest.raises(ValueError):
        check_return_read(raw, "fixture", ending=True)
    with pytest.raises(ValueError):
        check_return_read(reading(-253.0), "fixture")


def mock_run(tmp_path):
    return ForceTeacherRunConfig(
        trace_root=tmp_path / "trace",
        close_sign=1,
        explicit_arm=True,
        initial_mode="position",
        initial_position_deg=-252.0,
        initial_position_speed_deg_s=20.0,
        duration_s=2.0,
        fake_sample_rate_hz=400,
        teacher=TeacherConfig.fake(force_target_N=0.0),
        safety=SafetyConfig.fake(
            q_min_deg=-300.0,
            q_max_deg=0.0,
            max_relative_target_deg=100.0,
            max_command_tracking_error_deg=100.0,
            max_close_speed_deg_s=100.0,
            max_open_speed_deg_s=100.0,
            acceleration_limit_deg_s2=None,
            stall_timeout_s=100.0,
            fault_action="stop",
        ),
    )


@pytest.mark.parametrize(
    "case", ["normal", "stall", "leftover", "stop", "start_pose", "before", "other_position"]
)
def test_position_in_common_owner(program, tmp_path, case):
    cfg = mock_run(tmp_path)
    live = program.StopChannel(tmp_path / "STOP")
    thread = None
    move = outward()
    initial = (-236.0, 2.0, 0.275, 0.05)
    if case == "before":
        live.request_local_stop()
    if case == "start_pose":
        initial = (-240.0, 2.0, 0.275, 0.05)
    if case == "other_position":
        cfg.initial_position_deg = -230.0
    if case == "stall":
        initial = (-236.0, 2.0, 0.275, 1e8)
    if case == "leftover":
        initial = (-236.0, 2.0, 0.05, 0.05)
    if case == "stop":

        def stop():
            start = time.monotonic()
            while time.monotonic() - start < 2:
                if (live.latest or {}).get("phase") == "POSITION_HOLD":
                    break
                time.sleep(0.005)
            live.request_local_stop()

        thread = threading.Thread(target=stop)
        thread.start()
    try:
        v = program.run_motion(cfg, move, live, tmp_path, mock=initial)
    finally:
        if thread:
            thread.join(3)
    assert not v["physical"]
    if case == "normal":
        assert v["valid"] and v["fault_rows"] < 20 and v["submitted"] > 20
        assert v["largest_inward_step_deg"] <= 1e-4
        assert abs(v["last_deg"] - move.goal_deg) < 1
        assert v["last_wire_deg"] == move.goal_deg
    else:
        assert not v["valid"] and not v["reached"]
        if case in {"before", "other_position", "start_pose"}:
            assert not v.get("submitted")
        if case == "stop":
            assert v["interruption"] == "operator_local_stop"
        if case in {"stall", "leftover"}:
            assert v.get("submitted", 0) > 0 and v["released"]


def test_dedicated_session_rejects_missing_guard(program, tmp_path):
    cfg = mock_run(tmp_path)
    cfg.runtime = replace(cfg.runtime, object_id="fv04_attended_unload")
    with pytest.raises(ValueError, match="guard"):
        program.runner.run(cfg, live=program.StopChannel(tmp_path / "STOP"))
    assert not cfg.trace_root.exists()


@pytest.mark.parametrize("kind", ["lost", "duplicate", "invalid", "limit", "late"])
def test_opening_startup_bridge(program, kind):
    guard = OpeningGuard(outward())

    def observation(i):
        return SimpleNamespace(
            is_valid=True, sequence=i, timestamp_ns=i, arrival_timestamp_ns=i + 3, values={"l": 0.1, "r": 0.2}
        )

    samples = [observation(i) for i in range(1, 5)]
    owner = SimpleNamespace(
        config=SimpleNamespace(left_feature="l", right_feature="r"),
        clock=lambda: 100,
        safety=SimpleNamespace(config=SafetyConfig.fake()),
        trace=SimpleNamespace(start_sequence=1, metadata={}),
        sensor=SimpleNamespace(
            config=SimpleNamespace(history_duration_s=1), read_window=lambda a, b: samples
        ),
    )
    if kind == "lost":
        samples.pop(1)
    if kind == "duplicate":
        samples[1].sequence = 1
    if kind == "invalid":
        samples[2].is_valid = False
    if kind == "limit":
        samples[1].values["l"] = 5.0
    if kind == "late":
        samples[1].arrival_timestamp_ns = 101
    with pytest.raises(RuntimeError):
        guard.bind_native(owner, 5)


def extended_read(*, missing_start=0, missing_late=0):
    data = reading(-252.0)
    data["phase_seconds"] = [1.5]
    last = data["angle_batches"][-1]
    for key in ("started_ns", "completed_ns"):
        last[key] += 500_000_000
    for j in last["feedback"]:
        j["receive_timestamp_ns"] += 500_000_000
    template = data["raw_force"][0]
    result = []
    for i in range(1, 601):
        if 15 <= i < 15 + missing_start or 290 <= i < 290 + missing_late:
            continue
        result.append(
            {
                **template,
                "sequence": len(result) + 1,
                "values": dict(template["values"]),
                "timestamp_ns": i * 2_500_000,
                "arrival_timestamp_ns": i * 2_500_000 + 500,
            }
        )
    data["raw_force"] = result
    return data


def test_final_second_independent_of_startup_and_unchanged_bilateral_limits():
    data = extended_read(missing_start=36)
    assert check_return_read(data, "fixture", ending=True)["pairs"] == 564
    data["raw_force"][0]["values"]["left.normal_force"] = 0.1
    with pytest.raises(ValueError, match="bilateral"):
        check_return_read(data, "fixture", ending=True)
    for short in (extended_read(missing_late=36), {**reading(-252.0), "phase_seconds": [1.5]}):
        with pytest.raises(ValueError, match="fixed final second"):
            check_return_read(short, "fixture", ending=True)
    assert check_return_read(extended_read(missing_late=20), "fixture", ending=True)["pairs"] == 580
    with pytest.raises(ValueError, match="fixed final second"):
        check_return_read(extended_read(missing_late=21), "fixture", ending=True)
    old = reading(-252.0)
    del old["raw_force"][10:47]
    for i, x in enumerate(old["raw_force"], 1):
        x["sequence"] = i
    with pytest.raises(ValueError, match="Insufficient distinct"):
        check_return_read(old, "fixture", ending=True)


def test_authorized_one_time_post_manual_start_does_not_affect_return():
    from lerobot.force_student import fv04_station as s

    row = {"number": 15, "station": "V15", "slot": "B", "target_N": 3.0, "method": "fixed"}
    batch = {
        "mode": s.FIXED_PLACEMENT,
        "single_manual_start": s.V15_START,
        "prior_sha256": s.V14_STOP,
        "fixed_slot": "B",
        "order": [row],
        "readback_authorized": True,
        "prior_read_digests": s.V15_READS,
    }

    def sample(q):
        x = extended_read()
        for a in x["angle_batches"]:
            for j in a["feedback"]:
                if j["name"] == "gripper":
                    j["position_deg"] = q
        return x

    x = sample(-250.1635936587258)
    assert s.check_start_read(x, "fixture", batch, row)["pairs"] == 600
    with pytest.raises(ValueError):
        check_return_read(x, "fixture", ending=True)
    for y in (-250.415, -249.913, -252.0):
        with pytest.raises(ValueError):
            s.check_start_read(sample(y), "fixture", batch, row)
    for change in (
        {"prior_sha256": s.V02_STOP},
        {"fixed_slot": "A"},
        {"single_manual_start": None},
        {"order": [{}]},
        {"prior_read_digests": {}},
    ):
        with pytest.raises(ValueError):
            s.check_start_read(x, "fixture", {**batch, **change}, row)
    with pytest.raises(ValueError):
        s.check_start_read(x, "fixture", batch, {**row, "station": "V16"})
    assert s.check_start_read(sample(-252.0), "fixture", batch, {**row, "station": "V16"})["pairs"] == 600
    swap = {"station": "V05", "slot": "A", "number": 5, "target_N": 2.0, "method": "MLP-History"}
    scope = {
        **batch,
        "order": [swap],
        "single_manual_start": s.V05_START,
        "previous_read": s.V05_READ,
        "fixed_slot": "A",
        "prior_sha256": s.B_TOTAL,
    }
    y = sample(-245.8577767043971)
    assert s.check_start_read(y, "fixture", scope, swap)["pairs"] == 600
    for wrong in (sample(-245.607), sample(-246.109), x):
        with pytest.raises(ValueError):
            s.check_start_read(wrong, "fixture", scope, swap)
    with pytest.raises(ValueError):
        s.check_start_read(y, "fixture", scope, {**swap, "station": "V06"})
    with pytest.raises(ValueError):
        s.check_start_read(y, "fixture", {**scope, "prior_sha256": "changed"}, swap)
    with pytest.raises(ValueError):
        check_return_read(y, "fixture", ending=True)
    y["raw_force"][0]["values"]["left.normal_force"] = 0.1001
    with pytest.raises(ValueError, match="bilateral"):
        s.check_start_read(y, "fixture", scope, swap)
    x["raw_force"][0]["values"]["right.normal_force"] = -0.11
    with pytest.raises(ValueError, match="bilateral"):
        s.check_start_read(x, "fixture", batch, row)
