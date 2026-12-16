"""Wall-clock FV04 on the stock bench, its real queues and fake devices. No physical backend is accepted."""

from __future__ import annotations

import argparse
import json
import time
import uuid
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from fv04_bench import ROOT, revision, save_json
from fv04_evaluate import checkpoint
from fv04_owner import MS, WINDOW, audit_inputs

from lerobot.force_control.async_plan import Attempt
from lerobot.force_control.config import SafetyConfig, TeacherConfig
from lerobot.force_control.fake_hardware import FakePlant
from lerobot.force_control.runtime import RuntimeConfig
from lerobot.force_control.trace import validate_trace
from lerobot.force_student.fv04 import CONTRACT, METHODS
from lerobot.force_student.fv04_online import Grasp, Permission
from lerobot.force_student.fv04_scoring import bind_evidence, native_limits, score_attempt
from lerobot.force_student.inference import load_inference
from lerobot.force_student.pilot_data import sha256_file
from lerobot.force_student.portable_feedback import FORCE_DEFINITION, PortableCondition, SourceStamp
from lerobot.scripts import lerobot_force_teacher as runner


def simulated_plant(**options):
    """Only replace the arbitrary default fake angle origin and stiffness with the controlled-clock fixture."""
    options.update(position_deg=-241.0, contact_position_deg=-240.0, stiffness_N_deg=0.52)
    return FakePlant(**options)


def config(directory, path, digest):
    return runner.ForceTeacherRunConfig(
        backend="fake",
        dry_run=True,
        explicit_arm=True,
        close_sign=1,
        initial_mode="approach",
        duration_s=2.8,
        fake_response_time_s=0.042,
        fake_sample_rate_hz=400,
        teacher=TeacherConfig.fake(
            force_target_N=WINDOW.target_n,
            target_max_N=8.0,
            kp_deg_per_N=1.25,
            ki_deg_per_N_s=36.0,
            integral_deadband_N=0.03,
            contact_force_threshold_N=0.1,
            gripper_follow_speed_deg_s=10.0,
        ),
        safety=SafetyConfig.fake(
            q_min_deg=-310.0,
            q_max_deg=20.0,
            max_relative_target_deg=10.0,
            max_command_tracking_error_deg=12.0,
            max_close_speed_deg_s=120.0,
            max_open_speed_deg_s=120.0,
            acceleration_limit_deg_s2=12000.0,
            hard_force_limit_left_N=12.0,
            hard_force_limit_right_N=12.0,
            decision_max_age_ms=20.0,
            force_max_age_ms=50.0,
            joint_feedback_max_age_ms=50.0,
        ),
        runtime=RuntimeConfig(
            object_id="synthetic_supported", control_hz=50, feedback_budget_ms=15, tick_deadline_ms=20
        ),
        trace_root=directory,
        student=runner.StudentDeploymentConfig(
            path, "student", CONTRACT, "fake_motor_degree_closure_positive", 60, False, digest
        ),
    )


def trace_evidence(directory, net, window):
    """Join a witnessed real-time run by manifest, immutable stream digests and the Owner's own clock."""
    manifest = json.loads((directory / "manifest.json").read_bytes())
    validation = validate_trace(directory)
    rows = [json.loads(s) for s in (directory / "control.jsonl").read_bytes().splitlines()]
    raw_rows = [json.loads(s) for s in (directory / "raw_force.jsonl").read_bytes().splitlines()]
    if any(r["run_uid"] != manifest["run_uid"] for r in rows + raw_rows):
        raise ValueError("Mixed run identities")
    meta = manifest["metadata"]
    if net.learned:
        if meta.get("student_checkpoint") != net.identity or meta.get("fv04_comparison") is not None:
            raise ValueError("Bench loaded different weights")
    elif meta.get("fv04_comparison") != net.identity or meta.get("student_checkpoint") is not None:
        raise ValueError("Bench loaded a different comparison")
    raw = [
        (
            r["sequence"],
            r["timestamp_ns"],
            r["arrival_timestamp_ns"],
            r["values"][meta["left_feature"]],
            r["values"][meta["right_feature"]],
        )
        for r in raw_rows
        if r["is_valid"]
    ]
    guard = native_limits(meta, raw_rows)
    identity = {**net.identity, "evidence": bind_evidence(rows, raw, window, native_guard=guard)}
    if guard is not None:
        identity["native_guard"] = guard
    score = score_attempt(rows, raw, window, identity)
    checks = audit_inputs(rows, raw, net, cycle=hasattr(window, "program"))
    held = [
        r for r in rows if r.get("gripper_action_source") == net.source and r["send_status"] == "submitted"
    ]
    latencies = [
        (r["commit_check_ns"] - r["decision_anchor_ns"]) / 1e6 for r in held if r.get("commit_check_ns")
    ]
    return {
        "stream_sha256": {
            f: sha256_file(directory / f) for f in ("control.jsonl", "raw_force.jsonl", "manifest.json")
        },
        "validation": validation,
        "identity": identity,
        "score": score,
        "rows": len(rows),
        "native": len(raw),
        "replay_equal": len(checks),
        "last_fault": [r.get("failure_reason") for r in rows if r["phase"] == "FAULT"][-1:],
        "decision_to_commit_ms_p50_p95_p99_max": np.percentile(latencies, [50, 95, 99, 100]).tolist()
        if latencies
        else [],
    }


def execute(root, directory, method):
    group = "main" if method in ("MLP-Current", "MLP-Summary") else "shared"
    path, sha = checkpoint(root / group / "pilot", f"{method}_s42", "best")
    net = load_inference(path, history_contract=CONTRACT)
    cfg = config(directory, path, sha)
    if cfg.backend != "fake" or not cfg.dry_run or cfg.b601 or cfg.sensors or cfg.leader_backend:
        raise ValueError("This example only exercises in-memory devices")
    now = time.perf_counter_ns()
    attempt = Attempt("offline_host_time", 1, uuid.uuid4().hex, 0, cfg.runtime.object_id)
    stamp = SourceStamp(attempt, 1, now, now + 8000 * MS, "synthetic_oracle")
    target = Grasp(
        PortableCondition("C0", "external_correct_goal", WINDOW.target_n, FORCE_DEFINITION),
        stamp,
        now,
        sha,
        cfg.student.coordinate_token,
    )
    permission = Permission(
        replace(stamp, producer="software_test", valid_until_ns=now + 4000 * MS), now, True
    )
    report = {"method": method, "revision": revision(), "software_only": True}
    try:
        # The production runner still constructs FakeGripper, FakeForceSensor, BenchTrace and OwnerService.
        with patch.object(runner, "FakePlant", new=simulated_plant):
            result = runner.run(cfg, fv04_context=target, fv04_permission=permission)
        report["shutdown"] = result["shutdown_evidence"]
    except Exception as exc:
        report["failure"] = repr(exc)
    if (directory / "manifest.json").exists():
        try:
            report.update(trace_evidence(directory, net, WINDOW))
        except Exception as exc:
            report["trace_error"] = repr(exc)
    report["qualified_window"] = bool(
        not report.get("failure")
        and report.get("validation", {}).get("valid")
        and report.get("score", {}).get("complete")
    )
    save_json(directory.parent / (directory.name + ".json"), report)
    print(
        method,
        report.get("failure"),
        report.get("trace_error"),
        report.get("last_fault"),
        report.get("score", {}).get("status"),
        report.get("qualified_window"),
        flush=True,
    )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--repeat", type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    reports = []
    for rep in range(args.repeat):
        for method in args.methods:
            reports.append(execute(args.root, args.output / f"{method}-{rep + 1:02}", method))
            if runner._UNSTOPPED_BENCHES:
                raise RuntimeError("Unconfirmed bench shutdown")
    save_json(args.output / "all.json", reports)
    if not all(v["qualified_window"] for v in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
