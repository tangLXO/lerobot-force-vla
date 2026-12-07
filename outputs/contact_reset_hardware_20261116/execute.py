"""One authorized 20-second I-P contact trial, retaining current limits."""
import hashlib
import json
import threading
from dataclasses import asdict, replace
from pathlib import Path

import prepare
from b601_full_arm_recovery import query_disabled_arm
from b601_session_support import monitor
from lerobot.force_control.tuning import parse_values
from lerobot.robots.rebot_b601_follower.arm_calibration import B601ArmCalibration
from lerobot.robots.rebot_b601_follower.readonly_transport import DEFAULT_B601_JOINTS

ROOT, OUT = prepare.ROOT, prepare.OUT


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


class Live:
    def __init__(self):
        self.stop = threading.Event()
        self.latest = {}
        self.startup = self.shutdown = None

    def take(self):
        if (OUT / "STOP").exists():
            self.stop.set()
        return None


def main():
    if (OUT / "run").exists() or (OUT / "STOP").exists():
        raise RuntimeError("Existing trial or stop marker; no automatic retry")
    old = json.loads((OUT / "reviewed.json").read_text())
    values, enabled, calibration_path = prepare.read_settings(ROOT / "b601_capture_parameters.json")
    v = parse_values(values, enabled)
    calibration = prepare.B601GripperCalibration.load(calibration_path)
    config = prepare.build_config(values, enabled, calibration, OUT / "run/stream", initial_mode="approach")
    config = replace(config, duration_s=20.0)
    encoded = prepare.draccus.encode(config)
    prior_config = dict(old["config"])
    prior_config["duration_s"] = 20.0
    if encoded != prior_config or asdict(calibration) != old["calibration"]:
        raise RuntimeError("Prepared configuration drifted")
    pins = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [
        ROOT / "b601_capture_parameters.json", ROOT / "src/lerobot/force_control/teacher.py",
        ROOT / "src/lerobot/force_control/safety.py", ROOT / "src/lerobot/force_control/runtime.py",
        ROOT / "src/lerobot/scripts/lerobot_force_teacher.py", Path(calibration_path),
    ]}
    arm = B601ArmCalibration.load(calibration_path, {s.name: s.motor_id for s in DEFAULT_B601_JOINTS})

    def disabled():
        return query_disabled_arm(v["port"], arm, baudrate=v["baudrate"], mapping_budget_s=v["startup_budget_s"],
            feedback_budget_s=v["monitor_feedback_budget_ms"] / 1000,
            max_age_s=v["start_feedback_max_age_ms"] / 1000, stop=threading.Event())

    before = disabled()
    write(OUT / "pre_disabled.json", before)
    if not before["complete"]:
        raise RuntimeError("Seven-axis read-only precheck failed")
    stop = threading.Event()
    samples, cleanup = [], []

    def publish(row):
        samples.append(row)
        if len(samples) >= 5:
            stop.set()

    timer = threading.Timer(8, stop.set)
    timer.start()
    try:
        monitor(stop, publish, v, calibration, cleanup.append)
    finally:
        timer.cancel()
    write(OUT / "prestart_monitor.json", {"samples": samples, "cleanup": cleanup})
    if len(samples) < 5 or not cleanup or not cleanup[-1]["transport_closed"] or not cleanup[-1]["sensor_closed"]:
        raise RuntimeError("Fresh read-only reference or closure incomplete")
    if any(s["joint_status_code"] != 0 or not s["force_valid"] or not s["joint_valid"] for s in samples):
        raise RuntimeError("Invalid start state")
    if any(abs(s[k]) >= v["contact_force_threshold_N"] for s in samples for k in ("force_left_N", "force_right_N")):
        raise RuntimeError("No-contact start not established; no automatic opening")
    draft = {**old, "config": encoded, "reference": samples[-1], "executable": True, "consumed": False,
        "authorization": "User confirmed supported object, hands clear, emergency stop available; explicitly requested 20 seconds with current parameters",
        "scope": "Single gripper I-P approach/contact and hold, 20 seconds; no Student, no appended release",
        "input_sha256": pins}
    reviewed = OUT / "reviewed_20s.json"
    write(reviewed, draft)
    live = Live()
    print("Starting one authorized 20-second gripper trial", flush=True)
    try:
        result = prepare.run(OUT / "run", execute=True, reviewed_config=reviewed, live=live)
    finally:
        draft.update(executable=False, consumed=True)
        write(reviewed, draft)
        write(OUT / "input_integrity.json", {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in pins.items()})
    print(json.dumps({"errors": result.get("errors"), "shutdown": result.get("shutdown_evidence")}), flush=True)
    if not result.get("shutdown_evidence", {}).get("transport_closed"):
        raise RuntimeError("Owner transport closure unconfirmed; no subsequent owner")
    post = disabled()
    write(OUT / "post_disabled.json", post)
    print(json.dumps({"post_disabled": post["complete"], "errors": post["errors"]}), flush=True)
    if result.get("errors") or not post["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
