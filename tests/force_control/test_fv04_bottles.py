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
