"""Explicit preparation or direct Student run, using the unchanged supervised owner."""
import argparse
import hashlib
import json
import sys
import threading
from dataclasses import asdict, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = HERE.parent / "causal_real_evidence_20261112"
sys.path.insert(0, str(PREVIOUS))
import hardware_trial as common


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Live:
    def __init__(self):
        self.stop = threading.Event()
        self.latest = {}
        self.startup = self.shutdown = None

    def take(self):
        if (HERE / "STOP").exists():
            self.stop.set()
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare_open", "student"))
    args = parser.parse_args()
    folder = HERE / ("prepare_open_02" if args.stage == "prepare_open" else args.stage)
    folder.mkdir(exist_ok=False)
    common.torch.set_num_threads(1)
    common.torch.set_num_interop_threads(1)
    values, enabled, calibration_path = common.read_settings(ROOT / "b601_capture_parameters.json")
    v = common.parse_values(values, enabled)
    calibration = common.B601GripperCalibration.load(calibration_path)
    stage_is_student = args.stage == "student"
    config = common.build_config(values, enabled, calibration, folder / "run/stream", initial_mode="force")
    config = replace(config, duration_s=8.0 if stage_is_student else 2.0)
    if stage_is_student:
        prior = read(HERE / "prepare_open_02/run/result.json")
        post = read(HERE / "prepare_open_02/post_disabled.json")
        if prior.get("errors") or not post["complete"]:
            raise RuntimeError("Preparation not cleared; do not retry after fault")
        identity = common.CausalRegressionInference(common.CHECKPOINT).identity
        coordinate = {"calibration_sha256": calibration.sha256, "close_sign": v["close_sign"],
                      "sensor_ip": v["sensor_host"], "left_channel": v["left_channel"], "right_channel": v["right_channel"],
                      "force_unit": "N", "software_offset": "none"}
        token = "b601_native_x518:" + hashlib.sha256(json.dumps(coordinate, sort_keys=True).encode()).hexdigest()
        config = replace(config, student=common.StudentDeploymentConfig(checkpoint=common.CHECKPOINT,
            mode="student", history_contract=common.CONTRACT, coordinate_token=token, history_max_gap_ms=v["max_dt_s"] * 1000))
    else:
        # Previously measured unloaded angle, not a new calibration or a learned action.
        previous_empty = read(PREVIOUS / "readonly_hardware.json")["samples"][-1]
        config = replace(config, initial_mode="position", initial_position_deg=previous_empty["q_measured_deg"],
                         initial_position_speed_deg_s=float(values["position_speed_deg_s"]))
        identity = coordinate = None
    config.validate()
    pins = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [ROOT / "b601_capture_parameters.json", common.CHECKPOINT,
                      ROOT / "src/lerobot/force_control/runtime.py", ROOT / "src/lerobot/force_student/causal.py",
                      ROOT / "src/lerobot/force_student/inference.py", ROOT / "src/lerobot/scripts/lerobot_force_teacher.py"]}
    draft = {"config": common.draccus.encode(config), "calibration": asdict(calibration),
             "operator_values": values, "operator_toggles": enabled, "coordinate_identity": coordinate,
             "checkpoint": identity, "input_sha256_before": pins, "torch_threads": [1, 1],
             "executable": False, "consumed": False,
             "authorization": "User requested direct Student cold start from no contact; supported-object/hands-clear/emergency-stop confirmation persists.",
             "scope": "Separate opening preparation" if not stage_is_student else "Direct FORCE_TRACK + Student from no contact, with no APPROACH or Shadow stage; inspect rather than invent alignment events."}
    reviewed = folder / "reviewed.json"
    common.write(reviewed, draft)
    common.write(folder / "disconnected_review.json", common.run(folder / "run", reviewed_config=reviewed))
    initial = read(HERE / "readonly_hardware.json")
    if not initial["complete"] or not initial["cleanup"]["transport_closed"] or not initial["cleanup"]["sensor_closed"]:
        raise RuntimeError("Initial read-only check incomplete")
    if (HERE / "STOP").exists():
        raise RuntimeError("Test stop file exists")
    samples, cleanup = [], []
    stop = threading.Event()
    def publish(row):
        samples.append(row)
        if len(samples) >= 5:
            stop.set()
    common.monitor(stop, publish, v, calibration, cleanup.append)
    common.write(folder / "prestart_monitor.json", {"samples": samples, "cleanup": cleanup})
    if not samples or any(s["joint_status_code"] != 0 for s in samples) or not cleanup[-1]["transport_closed"] or not cleanup[-1]["sensor_closed"]:
        raise RuntimeError("Fresh disabled readings/closed resources required")
    if stage_is_student and any(abs(s[k]) >= v["contact_force_threshold_N"] for s in samples for k in ("force_left_N", "force_right_N")):
        raise RuntimeError("No-contact test start not established; do not run a preloaded cold start")
    if not stage_is_student and config.initial_position_deg >= samples[-1]["q_measured_deg"]:
        raise RuntimeError("Preparation target is not an opening movement")
    draft.update(reference=samples[-1], executable=True)
    common.write(reviewed, draft)
    live = Live()
    try:
        result = common.run(folder / "run", execute=True, reviewed_config=reviewed, live=live)
    finally:
        draft.update(executable=False, consumed=True)
        common.write(reviewed, draft)
        common.write(folder / "input_integrity.json", {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() == digest for p, digest in pins.items()})
    print(json.dumps({"stage": args.stage, "errors": result.get("errors"), "native_valid": result.get("valid"),
                      "shutdown": result.get("shutdown_evidence", {}).get("fault_disposition", {})}), flush=True)
    if not result.get("shutdown_evidence", {}).get("transport_closed"):
        raise RuntimeError("Transport closure not confirmed; no further bus owner")
    arm = common.B601ArmCalibration.load(calibration_path, {s.name: s.motor_id for s in common.DEFAULT_B601_JOINTS})
    post = common.query_disabled_arm(v["port"], arm, baudrate=v["baudrate"], mapping_budget_s=v["startup_budget_s"],
        feedback_budget_s=v["monitor_feedback_budget_ms"] / 1000, max_age_s=v["start_feedback_max_age_ms"] / 1000, stop=threading.Event())
    common.write(folder / "post_disabled.json", post)
    print(json.dumps({"post_disabled": post["complete"], "errors": post["errors"]}), flush=True)
    if result.get("errors") or not post["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
