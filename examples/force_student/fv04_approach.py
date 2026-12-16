"""Single-target FV04 from a measured open start. File checks and synthetic exercise by default."""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
from fv04_bench import ROOT, revision, save_json
from fv04_station_model import PILOT, SIMULATED, station_model
from fv04_supported import NS, read, session

from lerobot.force_control.tuning import build_config, read_settings
from lerobot.force_student.fv04 import CONTRACT
from lerobot.force_student.fv04_ds42 import DS_SOURCE
from lerobot.force_student.fv04_online import SupportedWindow, TeacherApproachWindow
from lerobot.force_student.fv04_scoring import Window
from lerobot.force_student.pilot_data import sha256_file
from lerobot.robots.rebot_b601_follower.calibration import B601GripperCalibration
from lerobot.scripts.lerobot_force_teacher import StudentDeploymentConfig


def profile(source, root, destination, *, teacher_limits=False, model=PILOT):
    """Bind the verified Teacher profile or reproduce the earlier restricted runs, without editing settings."""
    verified = source / "outputs/student_closed_loop_20261117/05_comparison_force/protocol.json"
    doc = read(verified)
    pins = {Path(p).name: h for p, h in doc["input_sha256"].items()}
    settings = source / "b601_capture_parameters.json"
    vals, enabled, cal = read_settings(settings)
    cal = Path(cal)
    for item in (settings, cal):
        if sha256_file(item) != pins[item.name]:
            raise ValueError("Current file differs from reviewed gripper setup")
    cfg = build_config(
        vals, enabled, B601GripperCalibration.load(cal), destination / "trace", initial_mode="approach"
    )
    if (
        asdict(cfg.safety) != doc["safety"]
        or asdict(cfg.teacher) != doc["teacher"]
        or cfg.runtime.joint_names != ("gripper",)
        or cfg.b601.control.fault_action != "disable_gripper"
        or cfg.b601.startup_mode != "prepare_disabled_gripper"
        or cfg.teacher.force_target_N != 5.0
        or cfg.teacher.contact_force_threshold_N != 0.10
        or cfg.close_sign != 1
        or cfg.runtime.control_hz != 50
        or cfg.sensors[cfg.runtime.force_instance].sample_rate_hz != 400
    ):
        raise ValueError("Not the reviewed stationary 5 N controller and sensor mapping")
    if model in (*SIMULATED, DS_SOURCE, None) and not teacher_limits:
        raise ValueError("Open-start checkpoint requires the matching Teacher profile")
    student = net = None
    if model is not None:
        weights, sha, net = station_model(root, model)
        student = StudentDeploymentConfig(weights, "student", CONTRACT, pins[cal.name], 60, False, sha)
    if teacher_limits:
        if sha256_file(verified) != "e40f91d8484d8a2f60aa458c5c9e358551cf8837dbed113ba0fdee4998f21e3e":
            raise ValueError("Unpinned Teacher protocol")
        # Use the original Safety, Teacher and calibrated B601 command profile verbatim.
        # Only the trial identity, frozen predictor and the existing experiment clock are attached.
        safe = cfg.safety
        if not cfg.b601.preflight_report(safe, cfg.runtime)["configuration_valid"]:
            raise ValueError("Teacher preflight rejected")
    else:
        # These intersections apply only to this field experiment. They never replace the operator profile.
        s = cfg.safety
        safe = replace(
            s,
            max_close_speed_deg_s=min(8.0, s.max_close_speed_deg_s),
            max_open_speed_deg_s=min(8.0, s.max_open_speed_deg_s),
            max_relative_target_deg=min(1.0, s.max_relative_target_deg),
            max_command_tracking_error_deg=min(1.2, s.max_command_tracking_error_deg),
            hard_force_limit_left_N=min(6.0, s.hard_force_limit_left_N),
            hard_force_limit_right_N=min(6.0, s.hard_force_limit_right_N),
            soft_q_min_deg=max(-270.0, s.soft_q_min_deg),
            soft_q_max_deg=min(-226.0, s.soft_q_max_deg),
            max_total_travel_deg=min(45.0, s.max_total_travel_deg or 45.0),
            max_run_time_s=min(10.0, s.max_run_time_s or 10.0),
            stall_timeout_s=min(0.8, s.stall_timeout_s),
            stall_position_tolerance_deg=min(0.03, s.stall_position_tolerance_deg),
        )
        control = cfg.b601.control
        (gripper,) = control.profiles
        narrowed = replace(
            gripper,
            minimum_deg=max(gripper.minimum_deg, safe.soft_q_min_deg),
            maximum_deg=min(gripper.maximum_deg, safe.soft_q_max_deg),
            max_relative_deg=min(gripper.max_relative_deg, safe.max_relative_target_deg),
        )
        cfg = replace(
            cfg,
            b601=replace(cfg.b601, control=replace(control, profiles=(narrowed,))),
            safety=safe,
            teacher=replace(
                cfg.teacher,
                target_min_N=5.0,
                target_max_N=5.0,
                gripper_follow_speed_deg_s=min(8.0, cfg.teacher.gripper_follow_speed_deg_s),
            ),
        )
    cfg = replace(
        cfg,
        student=student,
        duration_s=10.0,
        runtime=replace(cfg.runtime, object_id="bottle", contact_condition_id="soft_pad_supported_bottle"),
    )
    cfg.validate()
    limits = Window(5.0, 3 * NS, 400_000_000, 0.25, 10_000_000, 0.10, 40_000_000)
    digest = hashlib.sha256(json.dumps(asdict(limits), sort_keys=True).encode()).hexdigest()
    window_type = TeacherApproachWindow if teacher_limits else SupportedWindow
    test = window_type(
        limits.duration_ns,
        cfg.teacher.contact_force_threshold_N,
        max(safe.max_open_speed_deg_s, safe.max_close_speed_deg_s),
        digest,
        approach_ns=6 * NS,
    )
    receipt = {
        "revision": revision(),
        "profile": "bottle_body_supported_5N_single_v1",
        "approach": "free start, first available mean at least the contact threshold; no I-P preload or release",
        "original_profile_sha256": sha256_file(verified),
        "settings_sha256": pins[settings.name],
        "calibration_sha256": pins[cal.name],
        "safety": asdict(safe),
        "policy": net.identity if net is not None else None,
        "runtime": asdict(cfg.runtime),
        "supported": asdict(test),
        "score": asdict(limits),
        "minimum_coverage": 0.95,
        "required_band": 0.80,
        "fixture_slope": 0.80,
        "fixture_start": -247.98,
        "fixture_contact": -234.35,
    }
    if teacher_limits:
        receipt.update(
            profile="bottle_body_supported_5N_original_teacher",
            teacher=asdict(cfg.teacher),
            gripper_profile=asdict(cfg.b601.control.profiles[0]),
            approach="Teacher threshold for entry, first native touch for scoring, no release or preload",
            strict_low_pair_scoring=True,
        )
    return cfg, net, limits, test, receipt


def inspect_open(record, contract):
    """Validate the host's measured disabled state and absence of existing contact."""
    s = contract["safety"]
    reasons = []
    if (
        not record.get("final_disabled_observed")
        or record.get("motor_commands") != 0
        or record.get("error")
        or record.get("cleanup_errors")
        or record.get("force_overflow") != 0
        or not record.get("angle_resources_released")
        or not record.get("force_resources_released")
        or record["settings_sha256"] != contract["settings_sha256"]
        or len(record["angle_batches"]) < 3
    ):
        reasons.append("unverified disabled readback")
    batches = record["angle_batches"]
    for batch in batches:
        if batch["error"] or batch["missing"] or any(j["status_code"] != 0 for j in batch["feedback"]):
            reasons.append("unconfirmed disabled drive")
        (grip,) = (j for j in batch["feedback"] if j["name"] == "gripper")
        if not s["soft_q_min_deg"] < grip["position_deg"] < s["soft_q_max_deg"]:
            reasons.append("outside the approved starting range")
    if any(len(batch["feedback"]) != 7 for batch in (batches[0], batches[-1])):
        reasons.append("missing axis status")
    raw = record["raw_force"]
    threshold = contract["supported"]["minimum_contact_n"]
    if not raw or any(
        not p["is_valid"]
        or not all(abs(p["values"][k + ".normal_force"]) < threshold for k in ("left", "right"))
        for p in raw
    ):
        reasons.append("contact present or initial force not verified")
    return sorted(set(reasons))


class StopChannel:
    """No command mailbox. The supervisor may only stop this single already-scoped attempt."""

    def __init__(self, stopfile, *, batch_stop=None):
        self.batch_stop = batch_stop
        self.stop = threading.Event()
        self.stopfile = stopfile
        self.shutdown = None
        self.latest = None
        self.observed_stop_ns = None
        self.observed_reason = None
        self._closing = threading.Event()
        self._once = threading.Lock()
        self._monitor = None
        self._signal = None

    def request_local_stop(self, reason="operator_local_stop"):
        """Latch the first request independently of disk or the polling thread."""
        with self._once:
            if self.observed_stop_ns is None:
                self.observed_stop_ns = time.perf_counter_ns()
                self.observed_reason = reason
                try:
                    if self._signal is not None:
                        self._signal(reason)
                finally:
                    self.stop.set()

    def check_site_stop(self):
        """Probe the sticky files outside the latch. Never make a foreground stop wait for a file call."""
        if self.observed_stop_ns is not None:
            return True
        for flag in (self.stopfile, self.batch_stop):
            if flag is None:
                continue
            reason = "operator_stop_file"
            try:
                flag.lstat()
            except FileNotFoundError:
                if flag.parent.is_dir():
                    continue
                reason = "operator_channel_lost"
            except OSError:
                reason = "operator_channel_error"
            self.request_local_stop(reason)
            return True
        return self.stop.is_set()

    def start_site_monitor(self, request_stop):
        """Relay only to the Owner's existing priority stop path, starting before connection."""
        if self._monitor is not None:
            raise ValueError("Stop channel is single-use")
        self._signal = request_stop
        self.check_site_stop()

        def watch():
            while not self._closing.wait(0.002):
                if self.check_site_stop():
                    break

        self._monitor = threading.Thread(target=watch, name="fv04-stop-file", daemon=True)
        self._monitor.start()

    def close_site_monitor(self):
        self._closing.set()
        if self._monitor is not None and self._monitor.ident is not None:
            self._monitor.join(timeout=1.0)
            if self._monitor.is_alive():
                raise RuntimeError("Unconfirmed stop monitor shutdown")

    def take(self):
        self.check_site_stop()
        return None


def monitored_profile(protection, contract):
    """Use exactly the separately tested admission timing. Safety, target and scoring remain fixed."""
    if protection.last_slot_min_ns or contract["supported"] != asdict(protection):
        raise ValueError("Unexpected incoming supported timing")
    adjusted = replace(protection, last_slot_min_ns=5_000_000)
    return adjusted, {**contract, "supported": asdict(adjusted)}


def verify_scope(approval, contract, *, monitor_tail, teacher_limits):
    """Prevent reuse of an older one-shot authorization with a different profile."""
    if (
        approval.get("monitor_tail", False) is not monitor_tail
        or (monitor_tail and approval.get("onsite_clear_after_unload") is not True)
        or approval.get("teacher_limits", False) is not teacher_limits
        or (contract["profile"] == "bottle_body_supported_5N_original_teacher") != teacher_limits
    ):
        raise ValueError("Approval does not cover this trial version")
    key = contract.get("policy", {}).get("training_source")
    if key not in (None, PILOT, *SIMULATED):
        raise ValueError("Unknown station weights")
    if key in SIMULATED and (
        not teacher_limits
        or approval.get("training_source") != key
        or approval.get("authorize_synthetic_summary") is not True
        or approval.get("sha256") != contract["policy"]["sha256"]
    ):
        raise ValueError("Explicit site approval required for the simulation-trained Summary")
    if key not in SIMULATED and (
        approval.get("training_source", PILOT) != PILOT or approval.get("authorize_synthetic_summary")
    ):
        raise ValueError("Site scope names a different station model")
    if teacher_limits and (
        not monitor_tail
        or approval.get("settings_sha256") != contract["settings_sha256"]
        or approval.get("approved_profile") != contract["profile"]
        or approval.get("teacher_contact_entry") is not True
        or approval.get("single_finger_limit_N") != contract["safety"]["hard_force_limit_left_N"]
        or approval.get("single_finger_limit_N") != contract["safety"]["hard_force_limit_right_N"]
    ):
        raise ValueError("Teacher settings require matching site scope")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    p.add_argument("--output", type=Path, required=True)
    actions = p.add_mutually_exclusive_group()
    actions.add_argument("--mock", action="store_true")
    actions.add_argument("--physical", type=Path, help="Explicit one-use station approval file")
    p.add_argument("--passive", type=Path, help="Fresh disabled baseline")
    p.add_argument(
        "--monitor-tail",
        action="store_true",
        help="Reserve 5 ms before starting the last decision. Requires scoped permission.",
    )
    p.add_argument(
        "--teacher-limits",
        action="store_true",
        help="Use the matched Teacher Safety profile and entry threshold. Separate site scope for live use.",
    )
    p.add_argument(
        "--model", choices=(PILOT, *SIMULATED), default=PILOT, help="Bind exactly one predeclared Summary"
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    cfg, net, window, protection, contract = profile(
        args.source, args.root, args.output, teacher_limits=args.teacher_limits, model=args.model
    )
    if args.monitor_tail:
        protection, contract = monitored_profile(protection, contract)
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / "preflight.json", contract)
    if args.physical is not None:
        approval = read(args.physical)
        verify_scope(approval, contract, monitor_tail=args.monitor_tail, teacher_limits=args.teacher_limits)
        stopfile = args.physical.parent / "STOP"
        mock = read(args.physical.parent / approval["mock_receipt"])
        if (
            mock["physical"]
            or not mock["window_pass"]
            or mock["controller"] != read(args.output / "preflight.json")
            or not all(
                approval.get(k) is True
                for k in (
                    "independent_support",
                    "hands_clear",
                    "stop_ready",
                    "single_attempt",
                    "stationary_arm",
                    "bottle_body",
                    "approve_open_5N",
                )
            )
            or approval["sha256"] != net.identity["sha256"]
            or approval["code"] != revision()
            or not args.passive
            or stopfile.exists()
        ):
            raise ValueError("Require matching site scope, mock, weights and live clearance")
        record = read(args.passive)
        errors = inspect_open(record, contract)
        if (
            errors
            or not 0 < time.perf_counter_ns() - record["raw_force"][-1]["arrival_timestamp_ns"] < 30 * NS
        ):
            raise ValueError(f"Stale or failed physical precheck: {errors}")
        with (args.physical.parent / "physical-consumed.json").open("x", encoding="utf8") as token:
            json.dump(
                {
                    "approval": sha256_file(args.physical),
                    "passive": sha256_file(args.passive),
                    "target": window.target_n,
                    "session": args.output.name,
                },
                token,
            )
        live = StopChannel(stopfile)
        if stopfile.exists():
            raise RuntimeError("Stop requested")
        result = session(cfg, net, window, protection, contract, physical=True, live=live)
    elif args.mock:
        result = session(cfg, net, window, protection, contract)
    else:
        print("Configuration only, no I/O")
        return
    if not result["window_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
