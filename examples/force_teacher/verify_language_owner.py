"""Offline engineering baseline: explicit language parser -> GRU -> seven-axis Owner.

Only FakeGripper is constructed. The arm policy is scripted, not pi0 inference.
The deterministic clock tests wiring, not deadlines or physical force tracking.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict
from pathlib import Path

import torch

from lerobot.async_inference.helpers import TimedAction
from lerobot.force_control.config import SafetyConfig, TeacherConfig
from lerobot.force_control.fake_hardware import FAKE_B601_JOINT_NAMES, FakeForceSensor, FakeGripper, FakePlant
from lerobot.force_control.owner import OwnerService
from lerobot.force_control.policy_bridge import OwnerPolicyBridge
from lerobot.force_control.runtime import ForceRuntime, RuntimeConfig
from lerobot.force_control.safety import SafetySupervisor
from lerobot.force_control.teacher import ForceTeacher
from lerobot.force_control.trace import BenchTrace, validate_trace
from lerobot.force_student.causal import CONTRACT, OwnerObservationContext
from lerobot.force_student.inference import load_inference


def parse_instruction(text):
    """Accept only the documented two-value template; do not claim general NLP."""
    match = re.fullmatch(r"以 (3|5) N 的目标力抓取并放回瓶子", text)
    if match is None:
        raise ValueError("Expected exactly: 以 3 N 的目标力抓取并放回瓶子 (or 5 N)")
    return float(match[1])


class Clock:
    """Advance one logical 50 Hz tick without a real-time performance claim."""

    now = 1_000_000_000

    def __call__(self):
        return self.now


class ManualFakeSensor(FakeForceSensor):
    """Use the real sensor buffer with explicitly injected offline observations."""

    @property
    def is_connected(self):
        return True

    def disconnect(self):
        pass


def audit_rows(rows, directives):
    """Check logged target acknowledgement, model input, source and full submission."""
    assert len({item["task_id"] for item in directives}) == 1
    assert len({item["task_revision"] for item in directives}) == len(directives)
    assert all(
        row["arm_intent_metadata"].get("task_revision") in {item["task_revision"] for item in directives}
        for row in rows
        if row["submitted_action"]
    )
    counts = {}
    for directive in directives:
        revision = directive["task_revision"]
        target = parse_instruction(directive["language_instruction"])
        acknowledgement = next(
            row for row in rows if row["command_version"] == directive["target_command_version"]
        )
        assert acknowledgement["event"] == "target"
        assert acknowledgement["force_target_effective_N"] == target
        selected = [
            row
            for row in rows
            if row["arm_intent_metadata"].get("task_revision") == revision and row["submitted_action"]
        ]
        assert selected, f"No Student submissions for revision {revision}"
        for row in selected:
            metadata = row["arm_intent_metadata"]
            assert all(metadata[key] == value for key, value in directive.items())
            assert row["tick_id"] >= acknowledgement["tick_id"]
            assert row["force_target_effective_N"] == target
            assert row["student_observation"]["predecision"]["force_target_effective_N"] == target
            assert row["student_prediction"] is not None
            assert row["gripper_action_source"] == "student"
            assert row["send_status"] == "submitted" and not row["safety_override"]
            assert set(row["submitted_action"]) == {f"{name}.pos" for name in FAKE_B601_JOINT_NAMES}
            assert row["action_sources"]["gripper.pos"] == "student"
            assert all(
                row["action_sources"][f"{name}.pos"] == "policy" for name in FAKE_B601_JOINT_NAMES[:-1]
            )
            assert row["delta_i_deg"] == row["delta_p_deg"] == row["delta_setpoint_deg"] == 0
            assert row["q_candidate_deg"] == row["student_prediction"]["candidate_deg"]
            assert row["submitted_action"]["gripper.pos"] == row["q_after_safety_deg"]
            assert row["submitted_action"]["gripper.pos"] == row["q_sent_deg"]
            receipts = row["per_joint_results"]
            assert len(receipts) == 7
            assert {item["name"] for item in receipts} == set(FAKE_B601_JOINT_NAMES)
            assert all(
                item["status"] == "success"
                and item["submitted_deg"] == row["submitted_action"][item["name"] + ".pos"]
                for item in receipts
            )
            assert all(
                row["submitted_action"][f"{name}.pos"] == row["arm_intent"][f"{name}.pos"]
                for name in FAKE_B601_JOINT_NAMES[:-1]
            )
        counts[str(target)] = len(selected)
    return counts


def run(checkpoint, output):
    """Run both directives in one fake Owner session and retain native trace evidence."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    student = load_inference(checkpoint, history_contract=CONTRACT)
    clock = Clock()
    plant = FakePlant(response_time_s=0)
    sensor = ManualFakeSensor(plant)
    device = FakeGripper(plant, clock=clock)
    safety = SafetyConfig.fake(hard_force_limit_left_N=10, hard_force_limit_right_N=10)
    trace = BenchTrace(
        output / "stream",
        sensor,
        {
            "backend": "fake",
            "hardware_status": "hardware_not_tested",
            "force_max_age_ms": safety.force_max_age_ms,
            "joint_feedback_max_age_ms": safety.joint_feedback_max_age_ms,
            "student_checkpoint": student.identity,
            "target_source": "explicit_template_parser_v1_engineering_baseline",
            "arm_source": "scripted_policy_stub_not_pi0",
        },
    )
    context = OwnerObservationContext(trace.run_uid, "fake_language_wiring", 60_000_000)
    trace.metadata["student_observation_context"] = asdict(context)
    runtime = ForceRuntime(
        device,
        sensor,
        ForceTeacher(
            TeacherConfig.fake(
                contact_force_threshold_N=0.1,
                gripper_follow_speed_deg_s=2,
                target_max_N=5,
            ),
            1,
        ),
        SafetySupervisor(safety, 1),
        trace,
        RuntimeConfig(joint_names=FAKE_B601_JOINT_NAMES),
        clock=clock,
        student=student,
        student_mode="student",
        observation_context=context,
    )
    owner = OwnerService(runtime)
    # consume() needs no camera or recorder. No client, network or Owner worker is started.
    bridge = OwnerPolicyBridge(owner, {}, None, checkpoint="scripted_policy_stub_not_pi0")
    trace.metadata.update(
        teacher=asdict(runtime.controller.config),
        safety=asdict(safety),
        clock_semantics="logical_50Hz_not_wall_clock",
    )
    directives = []

    def tick(directive=None):
        clock.now += 20_000_000
        sensor._publish_sample(
            {"left.normal_force": 0.7, "right.normal_force": 0.7},
            clock(),
            arrival_timestamp_ns=clock(),
        )
        if directive is not None:
            bridge.consume(
                TimedAction(
                    timestamp=clock() / 1e9,
                    timestep=clock() // 20_000_000,
                    action=torch.tensor([0.2] * 6 + [0.8], dtype=torch.float64),
                    metadata={**directive, "source_capture_ns": clock(), "owner_epoch": runtime.epoch},
                )
            )
        row = runtime.tick()
        owner._publish(row)
        return row

    trace.start()
    runtime.open()
    complete = False
    try:
        owner.post("arm")
        tick()
        for revision, target in enumerate((3, 5), 1):
            language = f"以 {target} N 的目标力抓取并放回瓶子"
            version = owner.post("target", parse_instruction(language))
            directive = {
                "task_id": trace.run_uid + ":pick_return_bottle",
                "task_revision": revision,
                "language_instruction": language,
                "target_source": "explicit_template_parser_v1_engineering_baseline",
                "target_command_version": version,
                "parsed_target_N": float(target),
            }
            directives.append(directive)
            acknowledgement = tick(directive)
            assert acknowledgement["command_version"] == version
            assert acknowledgement["force_target_effective_N"] == target
            if revision == 1:
                owner.post("start", {"mode": "force", "position_deg": None})
            for _ in range(25):
                row = tick(directive)
                assert row["phase"] != "FAULT", row["failure_reason"]
        runtime.request_stop()
        tick()
        complete = True
    finally:
        runtime.close()
        trace.close(str(runtime.controller.phase), complete=complete)
    rows = [
        json.loads(line)
        for line in (output / "stream/control.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    counts = audit_rows(rows, directives)
    native = validate_trace(output / "stream")
    summary = {
        "engineering_baseline": True,
        "pi0_numeric_understanding_tested": False,
        "hardware_authorized": False,
        "clock": "logical_50Hz_not_timing_benchmark",
        "force_input": "constant_synthetic_0.7N_not_physics_validation",
        "first_contact_tested": False,
        "target_update_scope": "single_thread_fake_ticks_not_atomic_live_handoff",
        "student_checkpoint": student.identity,
        "directives": directives,
        "student_submissions": counts,
        "native_validation": native,
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    assert native["valid"], native["errors"]
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(run(args.checkpoint, args.output), ensure_ascii=False, indent=2))
