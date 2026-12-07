"""Bounded single-gripper empty-close test using the existing reviewed Owner."""

import argparse
import hashlib
import json
import sys
import threading
from dataclasses import asdict, replace
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "examples/force_teacher"))

import draccus
from b601_full_arm_recovery import query_disabled_arm
from b601_session_support import monitor
from b601_supervised_bench import run

from lerobot.force_control.tuning import build_config, parse_values, read_settings
from lerobot.robots.rebot_b601_follower.arm_calibration import B601ArmCalibration
from lerobot.robots.rebot_b601_follower.calibration import B601GripperCalibration
from lerobot.robots.rebot_b601_follower.readonly_transport import DEFAULT_B601_JOINTS


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Live:
    def __init__(self):
        self.stop = threading.Event()
        self.latest = {}
        self.startup = self.shutdown = None
        self.end_reason = "two_second_limit_or_owner_exit"

    def take(self):
        if (OUT / "STOP").exists():
            self.end_reason = "stop_marker"
            self.stop.set()
        elif self.latest.get("feedback_stage") == "force_feedback" and self.latest.get("send_status") == "submitted":
            self.end_reason = "first_observed_feedback_submission"
            self.stop.set()
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if (OUT / "run").exists() or (OUT / "STOP").exists():
        raise RuntimeError("Prior trial or stop marker present; refuse a new run")
    settings = ROOT / "b601_capture_parameters.json"
    if digest(settings) != "4c38791f940ba4cee01236c9ff8716e6d9ba0b89193142f1d67fbf262a9e67e9":
        raise RuntimeError("Settings differ from the read-only precheck")
    values, enabled, calibration_path = read_settings(settings)
    v = parse_values(values, enabled)
    gripper = B601GripperCalibration.load(calibration_path)
    arm = B601ArmCalibration.load(calibration_path, {j.name: j.motor_id for j in DEFAULT_B601_JOINTS})
    config = replace(build_config(values, enabled, gripper, OUT / "run/stream", initial_mode="approach"),
                     duration_s=2.0)
    config.validate()
    if tuple(config.runtime.joint_names) != ("gripper",) or config.recording is not None or config.student is not None:
        raise RuntimeError("Expected a standalone gripper Teacher trace")
    pinned = [settings, Path(calibration_path), ROOT / "src/lerobot/force_control/teacher.py",
              ROOT / "src/lerobot/force_control/runtime.py", ROOT / "src/lerobot/force_control/safety.py"]
    hashes = {str(p): digest(p) for p in pinned}
    draft = {"config": draccus.encode(config), "calibration": asdict(gripper), "operator_values": values,
             "operator_toggles": enabled, "executable": False, "consumed": False, "input_sha256": hashes,
             "scope": "Single gripper, empty closure with soft pads, end on feedback evidence or 2 s, no release"}
    path = OUT / "reviewed.json"
    save(path.name, draft)
    save("offline_review.json", run(OUT / "run", reviewed_config=path))
    if not args.execute:
        print("Offline profile validated; no hardware accessed.", flush=True)
        return

    def disabled():
        return query_disabled_arm(v["port"], arm, baudrate=v["baudrate"], mapping_budget_s=v["startup_budget_s"],
            feedback_budget_s=v["monitor_feedback_budget_ms"] / 1000,
            max_age_s=v["start_feedback_max_age_ms"] / 1000, stop=threading.Event())

    before = disabled()
    save("pre_disabled.json", before)
    if not before["complete"]:
        raise RuntimeError("Seven-axis precheck incomplete")
    samples, cleanup, stop = [], [], threading.Event()

    def publish(row):
        samples.append(row)
        if len(samples) == 5:
            stop.set()

    timer = threading.Timer(8, stop.set)
    timer.start()
    try:
        monitor(stop, publish, v, gripper, cleanup.append)
    finally:
        timer.cancel()
        save("prestart_monitor.json", {"samples": samples, "cleanup": cleanup})
    if len(samples) != 5 or not cleanup or not cleanup[-1]["transport_closed"] or not cleanup[-1]["sensor_closed"]:
        raise RuntimeError("Read-only start reference or transport closure incomplete")
    for sample in samples:
        if sample["joint_status_code"] != 0 or not sample["force_valid"] or not sample["joint_valid"]:
            raise RuntimeError("Invalid start state")
        if any(abs(sample[key]) >= v["contact_force_threshold_N"] for key in ("force_left_N", "force_right_N")):
            raise RuntimeError("Force above the existing no-contact start criterion")
    if (OUT / "STOP").exists() or any(digest(Path(p)) != h for p, h in hashes.items()):
        raise RuntimeError("Stop requested or inputs changed after precheck")
    draft.update(reference=samples[-1], executable=True, authorization="On-site confirmation, empty closure requested, no object")
    save(path.name, draft)
    live = Live()
    print("Starting one bounded empty-gripper trial.", flush=True)
    try:
        result = run(OUT / "run", execute=True, reviewed_config=path, live=live)
    finally:
        draft.update(executable=False, consumed=True)
        save(path.name, draft)
        save("input_integrity.json", {p: digest(Path(p)) == h for p, h in hashes.items()})
        save("end_reason.json", {"reason": live.end_reason})
    if not result.get("shutdown_evidence", {}).get("transport_closed"):
        raise RuntimeError("Owner transport closure unconfirmed; no new owner opened")
    after = disabled()
    save("post_disabled.json", after)
    print(json.dumps({"valid": result.get("valid"), "errors": result.get("errors"), "post_disabled": after["complete"],
                      "end_reason": live.end_reason}), flush=True)
    if result.get("errors") or not result.get("valid") or not after["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
