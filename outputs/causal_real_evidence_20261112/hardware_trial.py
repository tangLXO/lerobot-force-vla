"""Explicit bounded gripper validation through the existing supervised owner."""
import argparse
import hashlib
import json
import sys
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "examples/force_teacher"))

import draccus
import torch
from b601_full_arm_recovery import query_disabled_arm
from b601_session_support import monitor
from b601_supervised_bench import run
from lerobot.force_control.tuning import build_config, parse_values, read_settings
from lerobot.force_student.causal import CONTRACT, CausalRegressionInference
from lerobot.robots.rebot_b601_follower.arm_calibration import B601ArmCalibration
from lerobot.robots.rebot_b601_follower.calibration import B601GripperCalibration
from lerobot.robots.rebot_b601_follower.readonly_transport import DEFAULT_B601_JOINTS
from lerobot.scripts.lerobot_force_teacher import StudentDeploymentConfig

CHECKPOINT = ROOT.parent / "force-vla-cerebellum-offline-20261111/run_006_causal_history/regression_causal_seed42.pt"


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class Live:
    def __init__(self, scenario):
        self.stop = threading.Event()
        self.scenario = scenario
        self.latest = {}
        self.holding_since = None
        self.requested = False
        self.requests = []
        self.startup = self.shutdown = None

    def take(self):
        if (OUT / "STOP").exists():
            self.stop.set()
            return None
        # This schedules the experiment, without changing the owner's policy,
        # history validity, protection thresholds, or candidate selection.
        if self.scenario != "handoff" or self.requested:
            return None
        if self.latest.get("phase") == "FORCE_TRACK":
            now = time.monotonic()
            if self.holding_since is None:
                self.holding_since = now
            if now - self.holding_since >= 3:
                if self.latest.get("student_shadow_error"):
                    self.stop.set()
                    return None
                self.requested = True
                request = {"kind": "student_mode", "value": "student", "observed_tick": self.latest["tick_id"], "requested_ns": time.perf_counter_ns()}
                self.requests.append(request)
                print(json.dumps(request), flush=True)
                return "student_mode", "student"
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", choices=("handoff", "cold"))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    folder = OUT / ("hardware_" + args.scenario)
    folder.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    values, enabled, calibration_path = read_settings(ROOT / "b601_capture_parameters.json")
    v = parse_values(values, enabled)
    calibration = B601GripperCalibration.load(calibration_path)
    identity = CausalRegressionInference(CHECKPOINT).identity
    coordinate = {"calibration_sha256": calibration.sha256, "close_sign": v["close_sign"],
                  "sensor_ip": v["sensor_host"], "left_channel": v["left_channel"], "right_channel": v["right_channel"],
                  "force_unit": "N", "software_offset": "none"}
    token = "b601_native_x518:" + hashlib.sha256(json.dumps(coordinate, sort_keys=True).encode()).hexdigest()
    config = build_config(values, enabled, calibration, folder / "run/stream", initial_mode="approach" if args.scenario == "handoff" else "force")
    config = replace(config, duration_s=8.0 if args.scenario == "handoff" else 4.0,
        student=StudentDeploymentConfig(checkpoint=CHECKPOINT, mode="shadow" if args.scenario == "handoff" else "student",
            history_contract=CONTRACT, coordinate_token=token, history_max_gap_ms=v["max_dt_s"] * 1000))
    config.validate()
    draft = {"config": draccus.encode(config), "calibration": asdict(calibration),
             "operator_values": values, "operator_toggles": enabled, "coordinate_identity": coordinate,
             "checkpoint": identity, "torch_num_threads": torch.get_num_threads(),
             "torch_num_interop_threads": torch.get_num_interop_threads(),
             "executable": False, "consumed": False,
             "authorization": "User authorized hardware tests and confirmed supported object, hands clear and emergency stop; sequence delegated.",
             "end_behavior": "Existing owner teardown disables without appending an opening action; active teardown may record FAULT owner_teardown_while_active."}
    reviewed = folder / "reviewed.json"
    write(reviewed, draft)
    print(json.dumps(run(folder / "run", reviewed_config=reviewed)), flush=True)
    if not args.execute:
        return
    prior = json.loads((OUT / "readonly_hardware.json").read_text())
    if not prior["complete"] or not prior["cleanup"]["transport_closed"] or not prior["cleanup"]["sensor_closed"]:
        raise RuntimeError("Initial read-only closure incomplete")
    if args.scenario == "cold":
        previous = json.loads((OUT / "hardware_handoff/run/result.json").read_text())
        post = json.loads((OUT / "hardware_handoff/post_disabled.json").read_text())
        if previous.get("errors") or not post["complete"]:
            raise RuntimeError("Previous hardware run not cleared; do not automatically retry after fault")
    if (OUT / "STOP").exists():
        raise RuntimeError("Explicit test stop file exists")
    samples, cleanup = [], []
    stop = threading.Event()
    def publish(row):
        samples.append(row)
        stop.set()
    monitor(stop, publish, v, calibration, cleanup.append)
    write(folder / "prestart_monitor.json", {"samples": samples, "cleanup": cleanup})
    if not samples or samples[-1]["joint_status_code"] != 0 or not cleanup[-1]["transport_closed"] or not cleanup[-1]["sensor_closed"]:
        raise RuntimeError("Fresh disabled read-only reference or closure missing")
    draft.update(reference=samples[-1], executable=True)
    write(reviewed, draft)
    live = Live(args.scenario)
    try:
        result = run(folder / "run", execute=True, reviewed_config=reviewed, live=live)
    finally:
        draft.update(executable=False, consumed=True)
        write(reviewed, draft)
        write(folder / "requests.json", live.requests)
    print(json.dumps({"errors": result.get("errors"), "trace_root": result.get("trace_root"),
                      "shutdown_evidence": result.get("shutdown_evidence")}), flush=True)
    # Read-only verification after owner resources have closed is not a restart.
    if not result.get("shutdown_evidence", {}).get("transport_closed"):
        raise RuntimeError("Owner transport closure unconfirmed; no new owner may open")
    arm = B601ArmCalibration.load(calibration_path, {s.name: s.motor_id for s in DEFAULT_B601_JOINTS})
    post = query_disabled_arm(v["port"], arm, baudrate=v["baudrate"],
        mapping_budget_s=v["startup_budget_s"], feedback_budget_s=v["monitor_feedback_budget_ms"] / 1000,
        max_age_s=v["start_feedback_max_age_ms"] / 1000, stop=threading.Event())
    write(folder / "post_disabled.json", post)
    print(json.dumps({"post_disabled_complete": post["complete"], "errors": post["errors"]}), flush=True)
    if result.get("errors") or not post["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
