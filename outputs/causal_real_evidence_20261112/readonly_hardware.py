"""One bounded query-only connection; no enable, motion or parameter writes."""
import json
import sys
import threading
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/force_teacher"))
from b601_full_arm_recovery import query_disabled_arm
from b601_session_support import monitor
from lerobot.force_control.tuning import parse_values, read_settings
from lerobot.robots.rebot_b601_follower.arm_calibration import B601ArmCalibration
from lerobot.robots.rebot_b601_follower.calibration import B601GripperCalibration
from lerobot.robots.rebot_b601_follower.readonly_transport import DEFAULT_B601_JOINTS

OUT = Path(__file__).resolve().parent


def main():
    path = OUT / "readonly_hardware.json"
    if path.exists():
        raise FileExistsError(path)
    result = {"complete": False, "motion_attempted": False, "parameter_writes": False}
    def save():
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    values, enabled, calibration_path = read_settings(ROOT / "b601_capture_parameters.json")
    v = parse_values(values, enabled)
    arm = B601ArmCalibration.load(calibration_path, {s.name: s.motor_id for s in DEFAULT_B601_JOINTS})
    gripper = B601GripperCalibration.load(calibration_path)
    save()
    try:
        result["arm"] = query_disabled_arm(v["port"], arm, baudrate=v["baudrate"],
            mapping_budget_s=v["startup_budget_s"], feedback_budget_s=v["monitor_feedback_budget_ms"] / 1000,
            max_age_s=v["start_feedback_max_age_ms"] / 1000, stop=threading.Event())
        save()
        if not result["arm"]["complete"]:
            raise RuntimeError("Read-only seven-joint check incomplete; no control test allowed")
        stop = threading.Event()
        samples = result["samples"] = []
        def publish(row):
            samples.append(row)
            if len(samples) >= 20:
                stop.set()
        def cleanup(row):
            result["cleanup"] = row
        timer = threading.Timer(8, stop.set)
        timer.start()
        try:
            monitor(stop, publish, v, gripper, cleanup)
        finally:
            timer.cancel()
        if len(samples) < 20:
            raise RuntimeError("Read-only sample interval incomplete")
        if any(r["joint_status_code"] != 0 for r in samples):
            raise RuntimeError("Gripper not observed DISABLED")
        result["complete"] = True
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
    save()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
