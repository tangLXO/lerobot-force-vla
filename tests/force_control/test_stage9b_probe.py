"""Contact probe admission, failures and report contracts with fake hardware only."""

import importlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lerobot.force_control.contact_probe import ContactProbe, ProbeRequest
from lerobot.force_control.fake_hardware import FakeGripper, FakePlant
from lerobot.force_control.runtime import ForceRuntime
from lerobot.force_control.safety import SafetySupervisor
from lerobot.force_control.teacher import ForceTeacher
from lerobot.force_control.trace import BenchTrace
from tests.force_control.hardware_helpers import ManualSensor


@pytest.fixture
def stage9b(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    return importlib.import_module("stage9b_probe"), importlib.import_module("stage9b_probe_report")


def test_probe_variation_requires_complete_independent_triplets(stage9b):
    _, report = stage9b
    samples, attempts, audit = [], [], []
    # Third and fourth grasps complement each other but were never a complete triplet.
    designs = (
        ("A", [("hold", 1), ("open", -1), ("open", -1), ("close", 4)]),
        ("B", [("hold", 2), ("open", -2), ("close", 7)]),
        ("C", [("hold", 20)]),
        ("D", [("open", 15), ("close", 45)]),
    )
    for uid, actions in designs:
        for tick, (action, value) in enumerate(actions):
            key = {
                "run_uid": uid,
                "tick_id": tick,
                "split": "dev",
                "condition_id": "object",
                "match_group": "preload",
            }
            attempts.append({**key, "action": action, "request_id": f"{uid}{tick}"})
            labels = np.full((len(report.HORIZONS_MS), len(report.OUTPUTS)), value, dtype=float)
            samples.append((key, None, None, labels))
            audit.extend(
                {**key, "horizon_ms": horizon, "comparison_status": "matched_for_comparison"}
                for horizon in report.HORIZONS_MS
            )
    _, comparisons = report.observed_responses(samples, pd.DataFrame(audit), attempts, resolution=0.1)
    at_100 = comparisons[comparisons.horizon_ms == 100].set_index("contrast")
    assert (at_100.complete_triplet_grasps == 2).all()
    assert at_100.loc["open_minus_hold", "paired_mean_delta_left_N"] == -3
    assert at_100.loc["close_minus_hold", "paired_mean_delta_measured_close_deg"] == 4
    assert at_100.loc["open_minus_hold", "paired_sd_delta_right_N"] == pytest.approx(2**0.5)


class DecisionClock:
    def __init__(self):
        self.now = 10_000_000_000

    def __call__(self):
        # Sub-tick work and receipts have distinct stamps even with a scripted cadence.
        self.now += 100
        return self.now


@pytest.fixture
def unstarted_probe_bench(stage9b, tmp_path):
    probe_cli, report = stage9b
    config, profile = probe_cli.mock_setup(tmp_path)
    clock = DecisionClock()
    plant = FakePlant(position_deg=2, response_time_s=1e12)
    sensor = ManualSensor(plant, sample_rate_hz=400)
    device = FakeGripper(plant, clock=clock)
    trace = BenchTrace(
        tmp_path / "stream",
        sensor,
        {
            "backend": "fake",
            "force_max_age_ms": config.safety.force_max_age_ms,
            "joint_feedback_max_age_ms": config.safety.joint_feedback_max_age_ms,
        },
    )
    trace.start()
    runtime = ForceRuntime(
        device,
        sensor,
        ForceTeacher(config.teacher, 1),
        SafetySupervisor(config.safety, 1),
        trace,
        config.runtime,
        clock=clock,
        contact_probe=ContactProbe(profile),
    )
    runtime.open()
    (tmp_path / "probe_requests.jsonl").touch()
    report.save_json(
        tmp_path / "session.json",
        {
            "schema": "b601.contact_probe.session/1",
            "backend": "fake",
            "session_id": "mock-test",
            "split": "dev",
            "profile": asdict(profile),
        },
    )

    def step(left=0.985, right=1.015):
        clock.now += 20_000_000
        for index in range(8, 0, -1):
            time_ns = clock.now - index * 2_500_000 + 1_000_000
            sensor._publish_sample(
                {"left.normal_force": left, "right.normal_force": right},
                time_ns,
                arrival_timestamp_ns=time_ns,
            )
        return runtime.tick()

    version = 0

    def post(kind, value=None):
        nonlocal version
        version += 1
        runtime.post(kind, version=version, epoch=runtime.epoch, value=value)

    def request(action="close", *, early_ns=0, post_to_owner=True):
        token = f"r-{action}-{clock.now}"
        request = ProbeRequest.issue(
            profile,
            request_id=token,
            action=action,
            now_ns=clock.now - early_ns,
            base_deg=runtime.last_sent,
            close_sign=1,
            match_group="same-supported-fixture",
        )
        with (tmp_path / "probe_requests.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(request)) + "\n")
        if post_to_owner:
            post("contact_probe", request)
        return request

    yield SimpleNamespace(
        clock=clock,
        runtime=runtime,
        sensor=sensor,
        device=device,
        trace=trace,
        root=tmp_path,
        step=step,
        post=post,
        request=request,
        profile=profile,
        report=report,
        plant=plant,
    )
    if runtime._started:
        runtime.close()
    trace.close(str(runtime.controller.phase), complete=runtime.controller.phase != "FAULT")


@pytest.fixture
def supported_bench(unstarted_probe_bench):
    bench = unstarted_probe_bench
    bench.post("arm")
    bench.step()
    bench.post("start")
    bench.step()
    for _ in range(12):
        row = bench.step()
        assert "probe" not in row
    bench.post("probe_lock")
    row = bench.step()
    assert row["phase"] == "POSITION_HOLD", row.get("probe_event") or row.get("failure_reason")
    for _ in range(14):
        row = bench.step()
    assert row["probe"]["ready"] is True
    return bench


@pytest.mark.parametrize("left,right", [(0.8, 1.0), (0.9, 1.1)])
def test_unloading_start_rejects_at_or_below_target_before_enabling(
    unstarted_probe_bench, monkeypatch, left, right
):
    bench = unstarted_probe_bench
    bench.runtime.contact_probe = ContactProbe(replace(bench.profile, start_by_unloading=True))
    bench.runtime.safety.config = replace(bench.runtime.safety.config, soft_q_min_deg=1.5, soft_q_max_deg=2.5)
    starts = []
    monkeypatch.setattr(bench.device, "start_gripper", lambda *args: starts.append(args), raising=False)
    bench.post("arm")
    assert bench.step()["phase"] == "ARMED"
    bench.post("start")
    row = bench.step(left, right)
    assert (
        row["phase"] == "FAULT" and "probe_unloading_start_requires_loaded_contact" in row["failure_reason"]
    )
    assert not starts and not any(call[0] == "send_gripper" for call in bench.device.calls)


def test_unloading_feedback_tolerance_does_not_expand_command_limits(unstarted_probe_bench):
    bench = unstarted_probe_bench
    bench.runtime.contact_probe = ContactProbe(replace(bench.profile, start_by_unloading=True))
    upper = 2.005
    bench.runtime.safety.config = replace(
        bench.runtime.safety.config, soft_q_min_deg=1.5, soft_q_max_deg=upper
    )
    bench.post("arm")
    bench.step()
    bench.post("start")
    bench.step(1.08, 1.12)
    opened = bench.step(1.08, 1.12)
    assert opened["phase"] == "FORCE_TRACK" and opened["q_sent_deg"] < 2
    clipped = bench.step(0.7, 0.7)
    assert "soft_position" in clipped["clip_flags"] and clipped["q_sent_deg"] == pytest.approx(upper)
    sends = sum(call[0] == "send_gripper" for call in bench.device.calls)
    bench.plant.position_deg = upper + 2 * bench.profile.angle_resolution_deg
    row = bench.step(1.08, 1.12)
    assert (
        row["phase"] == "FAULT"
        and "probe_measured_angle_outside_reviewed_working_bounds" in row["failure_reason"]
    )
    assert sum(call[0] == "send_gripper" for call in bench.device.calls) == sends


def test_unloading_accepts_one_feedback_code_at_either_boundary_but_requires_limits(stage9b, tmp_path):
    config, profile = stage9b[0].mock_setup(tmp_path)
    probe = ContactProbe(replace(profile, start_by_unloading=True))
    with pytest.raises(RuntimeError, match="requires_reviewed_working_bounds"):
        probe.guard_unloading_angle(2, config.safety)
    limits = replace(config.safety, soft_q_min_deg=1.5, soft_q_max_deg=2.5)
    for boundary, direction in ((1.5, -1), (2.5, 1)):
        edge = boundary + direction * profile.angle_resolution_deg
        probe.guard_unloading_angle(edge, limits)
        with pytest.raises(RuntimeError, match="outside_reviewed_working_bounds"):
            probe.guard_unloading_angle(np.nextafter(edge, direction * np.inf), limits)


def test_legacy_probe_profile_without_unloading_can_build_preload_from_below(unstarted_probe_bench):
    bench = unstarted_probe_bench
    historical = asdict(bench.profile)
    del historical["start_by_unloading"]
    bench.runtime.contact_probe = ContactProbe(type(bench.profile)(**historical))
    assert bench.runtime.contact_probe.profile.start_by_unloading is False
    assert bench.runtime.safety.config.soft_q_min_deg is None
    bench.post("arm")
    bench.step()
    bench.post("start")
    bench.step(0.8, 0.8)
    row = bench.step(0.8, 0.8)
    assert row["phase"] == "FORCE_TRACK" and row["q_sent_deg"] > 2


@pytest.mark.parametrize("action,sign", [("close", 1), ("open", -1), ("hold", 0)])
def test_fixed_reference_survives_multiple_ticks_and_recovers_without_teacher(supported_bench, action, sign):
    bench = supported_bench
    request = bench.request(action)
    assert request.candidate_delta_deg == sign * bench.profile.step_deg
    origin = bench.step()
    assert request.known_at_ns < origin["decision_anchor_ns"] < request.start_by_ns
    assert origin["probe_registration"] == asdict(request)
    start = origin["probe"]["start_state"].copy()
    assert origin["probe"]["registered_start_state"] == start
    assert origin["q_sent_deg"] == pytest.approx(request.q_target_deg)
    assert origin["effective_send_deadline_ns"] <= request.start_by_ns
    while bench.clock.now < request.hold_until_ns - 21_000_000:
        held = bench.step(0.99, 1.01)
        assert held["probe"]["request_id"] == request.request_id
        assert held["probe"]["registered_start_state"] == start
        assert held["q_sent_deg"] == origin["q_sent_deg"]
        assert held["gripper_action_source"] == "contact_probe"
        assert not held["teacher_active"] and not held["label_valid"]
    for _ in range(18):
        bench.step()
    assert bench.runtime.latest_row["probe"]["ready"]
    idle = bench.step()["probe"]
    assert idle["stage"] == "idle" and idle["registered_start_state"] is None
    assert bench.runtime.last_sent == request.q_base_deg
    assert abs(bench.runtime.latest_row["q_measured_deg"] - origin["q_measured_deg"]) < 1e-7


@pytest.mark.parametrize(
    "failure,reason,expect_write",
    [
        ("abort", "user_stop", False),
        ("raw_invalid", "probe_invalid_native_force", False),
        ("raw_peak", "probe_right_force_ceiling", False),
        ("uncertain_send", "send_failed_or_unknown", True),
        ("rate_clip", "probe_reference_blocked_by_safety", False),
    ],
)
def test_faults_never_revert_to_teacher_and_keep_registrations(
    supported_bench, monkeypatch, failure, reason, expect_write
):
    bench = supported_bench
    request = bench.request()
    if failure in {"abort", "raw_invalid", "raw_peak"}:
        assert bench.step()["probe"]["stage"] == "hold"
    if failure == "abort":
        bench.runtime.request_stop("user_stop")
    if failure in {"raw_invalid", "raw_peak"}:
        at = bench.clock.now + 500_000
        values = {} if failure == "raw_invalid" else {"left.normal_force": 0.5, "right.normal_force": 2.0}
        bench.sensor._publish_sample(
            values,
            at,
            arrival_timestamp_ns=at,
            is_valid=bool(values),
            status="ok" if values else "injected_invalid",
            error=None if values else "injected sensor failure",
        )
    if failure == "uncertain_send":
        bench.device.send_failure = True
    if failure == "rate_clip":
        bench.runtime.safety.config = replace(bench.runtime.safety.config, max_close_speed_deg_s=0.1)
    sends = sum(call[0] == "send_gripper" for call in bench.device.calls)
    row = bench.step()
    assert reason in row["failure_reason"]
    assert row["phase"] == "FAULT" and row["safety_override"]
    assert row["probe_terminal"]["request_id"] == request.request_id
    assert sum(call[0] == "send_gripper" for call in bench.device.calls) == sends + int(expect_write)
    assert bench.device.calls[-1][0] == "emergency_stop"
    bench.runtime.close()
    bench.trace.close("FAULT", complete=False)
    monkeypatch.setattr(bench.report, "plot_time_series", lambda *args, **kwargs: None)
    summary = bench.report.generate_report([bench.root], bench.root / "report")
    assert summary["trace_inputs"][0]["trace_integrity"]
    assert summary["registered_attempts"] == 1 and summary["attempt_counts"] == {"excluded": 1}
    assert summary["evaluation_error"] is None
    assert all(c["registered"] == 1 for c in summary["horizons_ms"].values())


def test_unconsumed_and_late_requests_leave_separate_attempts(supported_bench, monkeypatch):
    bench = supported_bench
    bench.request("hold", post_to_owner=False)
    request = bench.request(early_ns=150_000_000)
    row = bench.step()
    assert row["probe_event"]["reason"] == "stale_or_changed_plan"
    assert row["q_sent_deg"] == request.q_base_deg
    bench.runtime.close()
    bench.trace.close("FAULT", complete=False)
    monkeypatch.setattr(bench.report, "plot_time_series", lambda *args, **kwargs: None)
    summary = bench.report.generate_report([bench.root], bench.root / "report")
    assert summary["exclusion_reasons"] == {"no_owner_decision": 1, "stale_or_changed_plan": 1}
    assert all(c["registered"] == 2 and c["valid"] == 0 for c in summary["horizons_ms"].values())


def test_no_detectable_displacement_from_nonzero_step_retains_valid_labels(supported_bench, monkeypatch):
    bench = supported_bench
    bench.request("close")
    for _ in range(38):
        bench.step()
    bench.runtime.close()
    bench.trace.close("FAULT", complete=False)
    monkeypatch.setattr(bench.report, "plot_time_series", lambda *args, **kwargs: None)
    summary = bench.report.generate_report([bench.root], bench.root / "report")
    assert summary["attempt_counts"] == {"completed": 1}
    assert summary["no_resolved_movement_labels"] == 3
    assert all(c["valid"] == 1 and c["matched"] == 0 for c in summary["horizons_ms"].values())


@pytest.mark.parametrize("missing", [True, False])
def test_bad_first_write_cannot_enter_stage9a_even_with_known_reference(supported_bench, missing):
    bench = supported_bench
    request = bench.request("hold")
    row = bench.step()
    receipt = row["per_joint_results"][0]
    receipt["write_completed_ns"] = None if missing else request.start_by_ns + 1
    if not missing:
        receipt["send_end_ns"] = receipt["write_completed_ns"] + 500
    attempt, spec = bench.report.review_attempt(asdict(request), [row], asdict(bench.profile))
    assert spec is None and attempt["status"] == "excluded"
    assert attempt["reason"] == (
        "missing_or_inconsistent_first_write_clock"
        if missing
        else "initial_write_outside_registered_dispatch_window"
    )
