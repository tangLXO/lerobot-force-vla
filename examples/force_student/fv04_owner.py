"""Exercise FV04 on ForceRuntime with a controlled clock, actual weights and in-memory devices only."""

from __future__ import annotations

import argparse
import json
import math
import time
import uuid
from bisect import bisect_right
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import ROOT, benchmark_inputs, revision, save_json
from stage7_contact import local_slope

from lerobot.force_control.async_plan import Attempt
from lerobot.force_control.config import SafetyConfig, TeacherConfig
from lerobot.force_control.fake_hardware import FAKE_B601_JOINT_NAMES, FakeForceSensor, FakeGripper, FakePlant
from lerobot.force_control.owner import OwnerService
from lerobot.force_control.runtime import ForceRuntime, RuntimeConfig
from lerobot.force_control.safety import SafetySupervisor
from lerobot.force_control.teacher import ForceTeacher
from lerobot.force_rl.adaptive_ip import AdaptiveIP, AdaptiveIPConfig
from lerobot.force_student.fv04 import CONTRACT
from lerobot.force_student.fv04_online import ClassicalFeedback, Grasp, History, Permission, Release, digest
from lerobot.force_student.fv04_scoring import Window, bind_evidence, score_attempt
from lerobot.force_student.fv05_online import replay_features
from lerobot.force_student.inference import load_inference
from lerobot.force_student.pilot_data import sha256_file
from lerobot.force_student.portable_feedback import (
    FORCE_DEFINITION,
    PortableCondition,
    SourceStamp,
    SupportEvidence,
)
from lerobot.scripts.lerobot_force_teacher import StudentDeploymentConfig

MS = 1_000_000
WINDOW = Window(5.0, 2000 * MS, 200 * MS, 0.35, 8 * MS, 0.005, 40 * MS)
CASES = (
    "normal",
    "no_authorization",
    "invalid_contact",
    "no_contact",
    "late_authorization",
    "revoked",
    "expired_start",
    "reset_unknown",
    "peak_between",
    "shadow",
    "no_submit",
    "expired_before_write",
    "unknown",
    "late_write",
    "late_return",
    "interrupted",
    "seven_axes",
    "missing_support",
    "missing_intent",
    "missing_release_permission",
    "circular_support",
    "driver_reverses_release",
    "partial_arm",
    "wrong_arm_scope",
    "consumed_grant",
    "withdraw_release",
    "loss_of_support",
)


class Clock:
    def __init__(self):
        self.now = 1_000_000_000

    def __call__(self):
        return self.now


class Plant(FakePlant):
    def advance(self):
        """Only explicit substeps advance synthetic time."""

    def substep(self):
        self.position_deg += float((self.target_deg - self.position_deg) * (1 - math.exp(-0.0025 / 0.042)))
        return self.forces()


class Sensor(FakeForceSensor):
    @property
    def is_connected(self):
        return True


class Device(FakeGripper):
    """Inject uncertainty at the transport boundary. Reuse the real in-memory backend otherwise."""

    injection = None
    attempts = 0
    write_deadline = None
    position_sample = None

    def read_joint_snapshot(self, names, *, deadline_ns):
        """Preserve the timestamp and position of the chosen simulated servo substep."""
        snapshot = super().read_joint_snapshot(names, deadline_ns=deadline_ns)
        if self.position_sample is None:
            return snapshot
        at, q = self.position_sample
        return replace(
            snapshot,
            joints=tuple(
                replace(j, receive_timestamp_ns=at, position_deg=q, age_ns=self.clock() - at)
                if j.name == "gripper"
                else j
                for j in snapshot.joints
            ),
        )

    def _check(self, operation):
        super()._check(operation)
        if operation == "send_gripper":
            self.attempts += 1
            if self.injection == "late_write":
                self.clock.now += 24 * MS

    def send_gripper_position(self, position_deg, *, feedback_snapshot, deadline_ns=None):
        self.write_deadline = deadline_ns
        if self.injection == "expired_before_write":
            self.clock.now = deadline_ns
        self.send_failure = self.injection in ("unknown", "reset_unknown")
        result = super().send_gripper_position(
            position_deg, feedback_snapshot=feedback_snapshot, deadline_ns=deadline_ns
        )
        if self.injection == "late_return":
            self.clock.now += 24 * MS
        return result


class MemoryTrace:
    start_sequence = 0

    def __init__(self, run):
        self.run_uid = run
        self.rows = []
        self.metadata = {}

    def check_health(self):
        return None

    def submit(self, row):
        self.rows.append(row.copy())
        return True


def build_policy(path, method, config, root):
    if method not in ("fixed_ip", "adaptive_ip"):
        policy = load_inference(path, history_contract=CONTRACT)
        if policy.identity["method"] != method:
            raise ValueError("Unmatched method and checkpoint")
        return policy
    estimate = None
    if method == "adaptive_ip":
        ref = json.loads((root / "classics.json").read_bytes())["calibration"]["reference_N_per_deg"]
        _, bench_cfg, bench_cal = benchmark_inputs()
        params = AdaptiveIPConfig(
            "simulation",
            "fv04-development",
            ref,
            bench_cal["excitation_deg"],
            bench_cal["contact_proxy_N"],
            *bench_cfg["adaptive_multiplier_bounds"],
            bench_cfg["estimate_expiry_ms"],
        )
        estimate = AdaptiveIP(params, local_slope)
    return ClassicalFeedback(config, estimate)


def startup(method, path, root, case, *, window=WINDOW):
    clock = Clock()
    plant = Plant(position_deg=-241.0, contact_position_deg=-240.0, stiffness_N_deg=0.52)
    sensor = Sensor(plant, sample_rate_hz=400)
    device = Device(plant, clock=clock)
    seven = case in {
        "seven_axes",
        "missing_support",
        "partial_arm",
        "missing_intent",
        "missing_release_permission",
        "circular_support",
        "driver_reverses_release",
        "wrong_arm_scope",
        "consumed_grant",
        "withdraw_release",
        "loss_of_support",
    }
    config = RuntimeConfig(
        object_id="synthetic_supported",
        joint_names=FAKE_B601_JOINT_NAMES if seven else ("gripper",),
        arm_intent_required=seven,
        control_hz=50,
    )
    classic = json.loads((root / "classics.json").read_bytes())
    kp, ki = classic["adaptive" if method == "adaptive_ip" else "fixed"]
    teacher = TeacherConfig.fake(
        force_target_N=window.target_n,
        target_max_N=8.0,
        kp_deg_per_N=kp,
        ki_deg_per_N_s=ki,
        integral_deadband_N=0.03,
        contact_force_threshold_N=0.10,
        gripper_follow_speed_deg_s=10.0,
    )
    # These are simulator parameters. Hardware must keep its existing calibrated configuration.
    safety = SafetyConfig.fake(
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
    )
    policy = build_policy(path, method, teacher, root)
    attempt = Attempt("oracle_force", 1, f"soft-{method}-{case}-{uuid.uuid4().hex}", 0, config.object_id)
    stamp = SourceStamp(attempt, 1, clock(), clock() + 5000 * MS, "oracle")
    ctx = Grasp(
        PortableCondition("C0", "external_correct_goal", window.target_n, FORCE_DEFINITION),
        stamp,
        clock(),
        policy.identity["sha256"],
        "fake_motor_degree_closure_positive",
    )
    trace = MemoryTrace(attempt.grasp)
    mode = "shadow" if case == "shadow" else "student" if policy.learned else "teacher"
    runtime = ForceRuntime(
        device,
        sensor,
        ForceTeacher(teacher, close_sign=1),
        SafetySupervisor(safety, close_sign=1),
        trace,
        config=config,
        clock=clock,
        student_mode=mode,
    )
    grant = Permission(
        replace(
            stamp,
            valid_until_ns=clock() + (205 if case == "consumed_grant" else 500) * MS,
            producer="test_permission",
        ),
        clock(),
        True,
    )
    if policy.learned and case != "no_authorization":
        deployment = StudentDeploymentConfig(
            path, mode, CONTRACT, ctx.coordinate_token, 60, False, ctx.checkpoint_sha256
        )
        deployment.attach(runtime, fv04_context=ctx, fv04_permission=grant)
        policy = runtime.student
    else:
        if policy.learned:
            runtime.set_student(policy, observation_context=ctx)
        else:
            runtime.set_fv04_comparison(policy, context=ctx)
        if case != "no_authorization":
            policy.authorize(grant)
    if case == "consumed_grant":
        snapshot = device.read_joint_snapshot

        def guarded(*args, **kwargs):
            runtime._startup_guard()
            return snapshot(*args, **kwargs)

        device.read_joint_snapshot = guarded
    if case == "expired_start":
        # Startup checks run before simulated enable or ordinary motion.
        def budget(snapshot, guard):
            clock.now = policy.permission.stamp.valid_until_ns
            guard()
            raise AssertionError("Expired permission survived startup")

        device.start_gripper = budget
    if case in ("no_submit", "revoked"):
        safety_filter = runtime.safety.apply

        def after_proposal(inputs, proposal, *, now_ns):
            decision = safety_filter(inputs, proposal, now_ns=now_ns)
            if policy.granted is not None:
                if case == "no_submit":
                    runtime.request_stop("injected_stop_before_submission")
                else:
                    policy.authorize(Permission(replace(stamp, sequence=2, source_ns=now_ns), now_ns, False))
            return decision

        runtime.safety.apply = after_proposal
    return runtime, policy, plant, clock, seven


def audit_inputs(rows, raw, policy, *, cycle=False):
    """Independently replay the decision stream. No policy output, future event or current write is an input."""
    history = History()
    times = [s[1] for s in raw]
    if any(a > b for a, b in zip(times, times[1:], strict=False)):
        raise ValueError("Nonmonotonic native stream")
    check = policy.verifier() if hasattr(policy, "verifier") else None
    checked = []
    for r in rows:
        if "fv04" not in r:
            continue
        if cycle and history.identity and r["target_version"] != history.identity[-1]:
            history.target_edge(r["target_version"])
        history.observe(r)
        p = r.get("student_prediction")
        if p:
            t = r["decision_anchor_ns"]
            prefix = [a for a in raw[bisect_right(times, t - 200 * MS) : bisect_right(times, t)] if a[2] <= t]
            x = replay_features(policy, history.batch(r, prefix))
            mean = float(policy.net.predict(x)[0])
            delta = mean + check(r, mean) if check else mean
            if digest(x) != p["feature_sha256"] or abs(delta - p["delta_close_deg"]) > 1e-7:
                raise AssertionError("Owner and offline policy disagree")
            checked.append(r["tick_id"])
        if r["phase"] != "FAULT":
            history.commit(r)
    return checked


def exercise(root, directory, method, path, case, *, position_age_ms=None, window=WINDOW):
    if position_age_ms is not None and position_age_ms not in [0.5 + 2.5 * i for i in range(8)]:
        raise ValueError("Use an actual simulated feedback substep")
    if case not in CASES:
        raise ValueError("Unknown no-motor case")
    rt, policy, plant, clock, seven = startup(method, path, root, case, window=window)
    service = OwnerService(rt)
    rows = rt.trace.rows
    samples = []
    events = {}
    reset = None
    first_attempt = None
    hazard = None
    durations = []
    base = clock()
    rt.open()
    try:
        for k in range(40 + math.ceil(window.duration_ns / (20 * MS))):
            clock.now = base + (k + 1) * 20 * MS
            for offset in range(7, -1, -1):
                source = clock() - offset * 2_500_000 - 500_000
                left, r = plant.substep()
                if position_age_ms is not None and clock() - source == round(position_age_ms * MS):
                    rt.device.position_sample = (source, plant.position_deg)
                if case == "no_contact":
                    left = r = 0.0
                if case == "invalid_contact" and k >= 4:
                    rt.sensor._publish_sample(
                        {},
                        timestamp_ns=source,
                        arrival_timestamp_ns=source + 150_000,
                        is_valid=False,
                        status="missing",
                        error="injected missing force",
                    )
                    continue
                if case == "peak_between" and k == 12 and offset == 4:
                    left = 12.2
                sample = rt.sensor._publish_sample(
                    {"left.normal_force": left, "right.normal_force": r},
                    timestamp_ns=source,
                    arrival_timestamp_ns=source + 150_000,
                )
                samples.append((sample.sequence, source, source + 150_000, left, r))
            if reset is not None and clock() >= reset + window.duration_ns and not seven:
                # Final native bracket only. No extra ordinary position command at or beyond the boundary.
                rt._check_force_peaks()
                break
            if k == 0:
                service.post("arm")
            if k == 9 and case == "late_authorization":
                prev = policy.permission
                policy.authorize(
                    Permission(replace(prev.stamp, sequence=2, source_ns=clock() - MS), clock() - MS, True)
                )
            if k == 9 and case == "reset_unknown":
                rt.device.injection = case
            if k == 1:
                service.post("start", {"mode": "hybrid" if seven else "approach", "position_deg": None})
            if seven:
                opening = reset is not None and clock() >= reset + window.duration_ns
                if opening and events.get("release_submitted_ns"):
                    old = policy.release

                    def renewed(s, sequence=k):
                        return replace(
                            s, source_ns=clock(), sequence=sequence, valid_until_ns=clock() + 100 * MS
                        )

                    change = Release(
                        renewed(old.intent),
                        Permission(renewed(old.permission.stamp), clock(), case != "withdraw_release"),
                        SupportEvidence(
                            renewed(old.support.stamp),
                            "unknown" if case == "loss_of_support" else "supported",
                        ),
                        clock(),
                    )
                    try:
                        policy.offer_release(change)
                    except ValueError as error:
                        events["withdrawal"] = str(error)
                    events["before_withdrawal_deg"] = rt.last_sent
                elif opening:
                    stamp = SourceStamp(
                        policy.context.stamp.attempt, k, clock(), clock() + 100 * MS, "script"
                    )
                    if case == "driver_reverses_release":
                        rt.device.driver_clip = (rt.last_sent + 0.2, rt.last_sent + 0.2)
                    policy.offer_release(
                        Release(
                            replace(stamp, is_valid=case != "missing_intent"),
                            Permission(
                                replace(stamp, producer="release_permission"),
                                clock(),
                                case != "missing_release_permission",
                            ),
                            SupportEvidence(
                                replace(
                                    stamp,
                                    producer="script" if case == "circular_support" else "support_fixture",
                                ),
                                "unknown" if case == "missing_support" else "supported",
                            ),
                            clock(),
                        )
                    )
                    events["intent_valid"] = policy.release.intent.is_valid
                    events["release_allowed"] = policy.release.permission.allowed
                    events["support_state"] = policy.release.support.state
                    events["support_source"] = policy.release.support.stamp.producer
                    events["release_requested_ns"] = clock()
                action = {
                    f"{name}.pos": math.sin(k / 20.0) * (j + 1)
                    for j, name in enumerate(FAKE_B601_JOINT_NAMES[:-1])
                }
                action["gripper.pos"] = -250.0 if opening else -230.0
                service.submit_arm_intent(
                    action,
                    captured_ns=clock(),
                    metadata={
                        "source": "policy",
                        "policy_sequence": k,
                        "policy_checkpoint": "fixed_script_no_pi0",
                        "attempt": asdict(policy.context.stamp.attempt),
                        "object_id": policy.context.stamp.attempt.object_id,
                        "target_N": 1.0 if case == "wrong_arm_scope" and opening else window.target_n,
                    },
                )
            injected = reset is not None and first_attempt is None
            if injected:
                first_attempt = k
                rt.device.injection = case
                if case == "partial_arm":
                    rt.device.send_failure_joint = "elbow_flex"
                rt.device.write_deadline = None
                before = rt.device.attempts
                previous = rt.last_sent
            if case == "interrupted" and reset is not None and clock() >= reset + 640 * MS:
                rt.request_stop("injected_interrupt")
            start = time.perf_counter_ns()
            row = rt.tick()
            durations.append(time.perf_counter_ns() - start)
            if injected:
                hazard = {
                    "position_calls": rt.device.attempts - before,
                    "deadline_passed": rt.device.write_deadline,
                    "reference_before": previous,
                    "reference_after": rt.last_sent,
                    "submit_status": row["send_status"],
                    "deadline": row.get("effective_send_deadline_ns"),
                    "receipt": row.get("per_joint_results"),
                }
            if row["phase"] == "FAULT":
                if "withdrawal" in events:
                    events["after_withdrawal_deg"] = rt.last_sent
                    events["withdrawal_status"] = row["send_status"]
                break
            if row.get("feedback_stage") == "reset":
                reset = row["fv04"]["joint_start_ns"]
            if case == "no_contact" and k == 14:
                break
            if reset is not None and clock() >= reset + window.duration_ns:
                if row["phase"] == "FOLLOW_WAIT_CLEAR" and row["send_status"] == "submitted":
                    events["release_submitted_ns"] = row["send_end_ns"]
                    if case in ("withdraw_release", "loss_of_support") and "withdrawal" not in events:
                        continue
                break
    finally:
        rt.request_stop("end_of_software_fixture")
        rt.close()
    audited = audit_inputs(rows, samples, policy)
    identity = {**policy.identity, "evidence": bind_evidence(rows, samples, window)}
    score = score_attempt(rows, samples, window, identity, events=events)
    run = directory / method / case
    run.mkdir(parents=True, exist_ok=True)
    with (run / "control.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, allow_nan=False) + "\n")
    raw = run / "raw.csv"
    pd.DataFrame(samples, columns=["sequence", "source_ns", "arrival_ns", "left_N", "right_N"]).to_csv(
        raw, index=False
    )
    result = {
        "revision": revision(),
        "case": case,
        "identity": identity,
        "score": score,
        "injection": hazard,
        "control_sha256": sha256_file(run / "control.jsonl"),
        "raw_sha256": sha256_file(raw),
        "runtime_ms_p50_p95_p99": (np.percentile(durations, [50, 95, 99]) / 1e6).tolist(),
        "software_only": True,
        "position_age_ms": position_age_ms,
        "shutdown": rt.shutdown_evidence,
        "seven_axes": seven,
        "input_agreement": len(audited),
        "ticks": len(rows),
        "sensor_samples": len(samples),
        "controller": asdict(rt.controller.config),
        "safety": asdict(rt.safety.config),
    }
    save_json(run / "result.json", result)
    print(
        method,
        case,
        score["status"],
        score["accepted"],
        score["diagnostic"]["observed_mae_N"],
        score["failures"],
        "verified",
        len(audited),
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment", default="main")
    parser.add_argument(
        "--sweep-ages",
        action="store_true",
        help="Test physical simulated substeps around the last-bin boundary",
    )
    parser.add_argument(
        "--methods", nargs="+", default=["MLP-Summary", "MLP-History", "GRU-Late", "fixed_ip", "adaptive_ip"]
    )
    parser.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for m in args.methods:
        classic = m in ("fixed_ip", "adaptive_ip")
        experiment = args.experiment
        if experiment == "shared" and m in ("MLP-Current", "MLP-Summary"):
            # These two masks omit all changed slots, so their pilot checkpoints are reused explicitly.
            experiment = "main"
        path = args.root / experiment / "pilot" / f"{m}_s42" / "best.pt"
        if not classic:
            verified = json.loads((path.parent / "reload.json").read_bytes())["checkpoints"]["best"]
            if verified["sha256"] != sha256_file(path) or verified["max_abs_deg"] != 0:
                raise ValueError("Wrong new model")
        for case in args.cases:
            if classic and case == "shadow":
                continue
            if args.sweep_ages:
                for age in (0.5, 3.0, 5.5, 13.0, 18.0):
                    results.append(
                        exercise(args.root, args.output / f"age_{age:g}", m, path, case, position_age_ms=age)
                    )
            else:
                results.append(exercise(args.root, args.output, m, path, case))
    save_json(args.output / "all.json", results)


if __name__ == "__main__":
    main()
