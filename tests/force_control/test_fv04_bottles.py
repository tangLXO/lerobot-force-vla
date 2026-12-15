"""A comparison must use an explicit, fresh, non-mixed grant in the common Owner."""

from __future__ import annotations

import importlib
import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from lerobot.force_control.async_plan import Attempt
from lerobot.force_control.config import TeacherConfig
from lerobot.force_student.fv04_online import ClassicalFeedback, Grasp, Permission, TeacherApproachWindow
from lerobot.force_student.portable_feedback import FORCE_DEFINITION, PortableCondition, SourceStamp
from lerobot.scripts.lerobot_force_teacher import _validate_fv04_comparison


@pytest.fixture
def panel(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    return importlib.import_module("fv04_bottles")


def synthetic():
    cfg = SimpleNamespace(
        student=None,
        teacher=TeacherConfig.fake(),
        backend="fake",
        leader_backend=None,
        runtime=SimpleNamespace(object_id="fixture", joint_names=("gripper",)),
        explicit_arm=True,
    )
    ctrl = ClassicalFeedback(cfg.teacher)
    t = time.perf_counter_ns()
    stamp = SourceStamp(Attempt("test", 1, "a", 0, "fixture"), 1, t, t + 10_000_000_000, "software")
    g = TeacherApproachWindow(3_000_000_000, 0.10, 120, "c" * 64, approach_ns=1_000_000_000)
    target = PortableCondition("C0", "synthetic", cfg.teacher.force_target_N, FORCE_DEFINITION)
    scope = Grasp(target, stamp, t, ctrl.identity["sha256"], "fake", g)
    return cfg, ctrl, scope, Permission(stamp, t, True)


def test_comparison_no_operator_no_inherited_authority():
    cfg, ctrl, ctx, perm = synthetic()
    check = _validate_fv04_comparison
    check(cfg, ctrl, ctx, perm, None)
    for bad in [
        None,
        replace(perm, allowed=False),
        replace(perm, stamp=replace(perm.stamp, valid_until_ns=perm.received_ns)),
    ]:
        with pytest.raises(ValueError):
            check(cfg, ctrl, ctx, bad, None)
    for bad in [None, replace(ctx, supported=None), replace(ctx, checkpoint_sha256="b" * 64)]:
        with pytest.raises(ValueError):
            check(cfg, ctrl, bad, perm, None)
    for attr, value in [
        ("student", object()),
        ("leader_backend", "fake"),
        ("explicit_arm", False),
        ("backend", "b601"),
    ]:
        with pytest.raises(ValueError):
            check(SimpleNamespace(**{**vars(cfg), attr: value}), ctrl, ctx, perm, None)
    ctrl.bind_context(ctx)
    with pytest.raises(ValueError):
        check(cfg, ctrl, ctx, perm, None)


def test_compare_scope_is_separate_and_cannot_fall_back(panel):
    config = {
        "teacher": {"kp_deg_per_N": 2.5, "ki_deg_per_N_s": 12.0},
        "target_N": 3.0,
        "slot": "B",
        "method": "calibration",
        "adaptive": None,
        "runtime": {"joint_names": ("gripper",)},
        "revision": "abc",
        "policy": {"method": "fixed_ip", "sha256": "z" * 64},
    }
    receipt = {
        "controller": json.loads(json.dumps(config)),
        "physical": False,
        "window_pass": True,
        "code": "abc",
        "identity": config["policy"],
    }
    request = dict.fromkeys(
        (
            "independent_support",
            "hands_clear",
            "stop_ready",
            "stationary_arm",
            "single_attempt",
            "teacher_limits",
            "bottle_body",
            "unloaded_start",
            "intact_and_closed",
            "post_readback",
        ),
        True,
    )
    request.update(
        station="test",
        slot="B",
        code="abc",
        contract_sha256=panel.key_digest(config),
        profile="bottles_teacher_supported_v1",
        purpose="independent_response_check",
        authorization_source="test_only",
        grasp_point="test_only",
        method="calibration",
        target_N=3.0,
    )
    panel.scope(request, config, receipt, "B", "test")
    for name in request:
        with pytest.raises(ValueError):
            panel.scope({k: v for k, v in request.items() if name != k}, config, receipt, "B", "test")
    for name, val in (
        ("slot", "A"),
        ("target_N", 5.0),
        ("method", "adaptive"),
        ("station", "other"),
        ("stop_ready", False),
    ):
        with pytest.raises(ValueError):
            panel.scope({**request, name: val}, config, receipt, "B", "test")
    for name, val in (("physical", True), ("controller", {}), ("window_pass", False)):
        with pytest.raises(ValueError):
            panel.scope(request, config, {**receipt, name: val}, "B", "test")


def test_order_and_unconsumed_real_attempts(panel, tmp_path):
    order = panel.allocation()
    assert order.groupby(["method", "target_slot", "object_slot"]).size().eq(3).all()
    assert order.groupby("block").method.nunique().eq(4).all()
    assert order.groupby("stage").size().to_dict() == {"initial_32": 32, "additional_16": 16}
    assert order.groupby(["method", "position"]).size().eq(3).all()
    for p in ("physical-consumed.json", "STOP", "physical-01"):
        place = tmp_path / p.replace(".", "_")
        place.mkdir()
        (place / p).touch()
        with pytest.raises(ValueError, match="already"):
            panel.one_calibration(None, None, place, "B")
    with pytest.raises(ValueError, match="low target"):
        panel.build(None, None, tmp_path, "calibration", "B", 5, 1, physical=False)


def test_stop_works_without_supervisor_take(panel, tmp_path):
    stop = tmp_path / "STOP"
    live = panel.StopChannel(stop)
    seen = []
    live.start_site_monitor(seen.append)
    try:
        stop.touch()
        assert live.stop.wait(1)
        onset = live.observed_stop_ns
        stop.unlink()
        assert live.check_site_stop()
        assert seen == ["operator_stop_file"] and onset == live.observed_stop_ns
    finally:
        live.close_site_monitor()
    assert not live._monitor.is_alive()


@pytest.mark.parametrize(
    "error", ["none", "contact", "unilateral", "missing", "duplicate", "invalid", "overload"]
)
def test_before_arming_covers_the_subscription_gap(error):
    _, ctrl, ctx, perm = synthetic()
    ctrl.bind_context(ctx)
    ctrl.authorize(perm)

    def point(i, lft=0.01, rgt=0.02):
        return SimpleNamespace(
            is_valid=True,
            sequence=i,
            timestamp_ns=i * 10,
            arrival_timestamp_ns=i * 10 + 1,
            values={"l": lft, "r": rgt},
        )

    history = [point(i) for i in range(4, 9)]
    if error == "missing":
        history.pop(2)
    if error == "duplicate":
        history.insert(3, point(6))
    if error == "contact":
        history[2] = point(6, 0.12, 0.13)
    if error == "unilateral":
        history[2] = point(6, 0.15, 0)
    if error == "overload":
        history[2] = point(6, 1, 15.6)
    if error == "invalid":
        history[2].is_valid = False
    owner = SimpleNamespace(
        trace=SimpleNamespace(metadata={"fv04_supported": {}}),
        sensor=SimpleNamespace(
            read_window=lambda *args: history, config=SimpleNamespace(history_duration_s=0.5)
        ),
        config=SimpleNamespace(left_feature="l", right_feature="r"),
        controller=SimpleNamespace(phase="DISABLED"),
        clock=lambda: 1000,
        safety=SimpleNamespace(
            config=SimpleNamespace(hard_force_limit_left_N=14, hard_force_limit_right_N=14)
        ),
    )
    ctrl.native_next = 5
    ctrl.end_ns = 10_000
    if error != "none":
        with pytest.raises(ValueError):
            ctrl.bridge_subscription(owner, 8)
        assert ctrl.ended
        return
    ctrl.bridge_subscription(owner, 8)
    assert ctrl.native_next == 8 and ctrl.first_touch is None
    assert owner.trace.metadata["fv04_supported"]["startup_bridge"]["checked"] == 3
    ctrl.guard_native(history[-1], owner)
    owner.controller.phase = "APPROACH"
    ctrl.guard_native(point(9, 0.25, 0.25), owner)
    assert ctrl.end_ns == ctrl.deadline_ns == 3_000_000_091
    assert ctrl.first_touch == (91, 90, 9)
    ctrl.guard_native(point(10), owner)
    assert ctrl.end_ns == 3_000_000_091


@pytest.mark.parametrize("when", ["during_connect", "before_start", "after_submit"])
def test_station_stops_use_real_runner_queues_without_hardware(panel, monkeypatch, tmp_path, when):
    from lerobot.force_control.config import SafetyConfig
    from lerobot.force_control.runtime import RuntimeConfig
    from lerobot.force_student.fv04_scoring import Window
    from lerobot.scripts import lerobot_force_teacher as runner

    original_start = runner.OwnerService.start
    original_post = runner.OwnerService.post
    stop = tmp_path / "STOP"
    live = panel.StopChannel(stop)

    def start(self, *args, **kwargs):
        r = original_start(self, *args, **kwargs)
        if when == "during_connect":
            stop.touch()
        return r

    def post(self, command, *args, **kwargs):
        r = original_post(self, command, *args, **kwargs)
        if command == "arm" and when == "before_start":
            stop.touch()
        return r

    def take():
        if when == "after_submit" and live.latest.get("feedback_stage") == "force_feedback":
            stop.touch()
            live.check_site_stop()

    monkeypatch.setattr(runner.OwnerService, "start", start)
    monkeypatch.setattr(runner.OwnerService, "post", post)
    live.take = take
    cfg = runner.ForceTeacherRunConfig(
        backend="fake",
        dry_run=True,
        allow_motion=False,
        explicit_arm=True,
        close_sign=1,
        initial_mode="approach",
        duration_s=3,
        trace_root=tmp_path / "trace",
        runtime=RuntimeConfig(object_id="fixture", control_hz=50, feedback_budget_ms=15, tick_deadline_ms=40),
        teacher=TeacherConfig.fake(
            force_target_N=1.0,
            kp_deg_per_N=1,
            ki_deg_per_N_s=10,
            gripper_follow_speed_deg_s=10,
            contact_force_threshold_N=0.1,
        ),
        safety=SafetyConfig.fake(
            max_relative_target_deg=5,
            max_command_tracking_error_deg=5,
            max_close_speed_deg_s=10,
            max_open_speed_deg_s=10,
            soft_q_min_deg=-9,
            soft_q_max_deg=9,
            decision_max_age_ms=20,
        ),
    )
    w = Window(1.0, 1_000_000_000, 200_000_000, 0.25, 10_000_000, 0.1, 40_000_000)
    agent = ClassicalFeedback(cfg.teacher)
    g = TeacherApproachWindow(
        1_000_000_000, 0.1, 10, "c" * 64, approach_ns=1_000_000_000, last_slot_min_ns=5_000_000
    )
    info = {
        "fixture_slope": 1.0,
        "fixture_start": -1,
        "fixture_contact": 0,
        "calibration_sha256": "c" * 64,
        "minimum_coverage": 0.95,
        "required_band": 0.8,
    }
    v = panel.session(cfg, agent, w, g, info, physical=False, live=live)
    assert not v["physical"] and not v["window_pass"] and not v["force_pass"]
    assert live.observed_stop_ns and not live._monitor.is_alive()
    rows = [json.loads(s) for s in (cfg.trace_root / "control.jsonl").read_bytes().splitlines()]
    active = [r for r in rows if r["send_status"] == "submitted"]
    if when == "after_submit":
        assert any(r["gripper_action_source"] == "fixed_ip" for r in active)
        assert all(r["decision_anchor_ns"] < live.observed_stop_ns for r in active)
    else:
        assert not active
