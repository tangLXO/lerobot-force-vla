"""Two paired empty-gripper trials, with separately logged opening preparation."""

import argparse
import json
import math
import random
import threading
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import run_once as setup
from compare_first_p import PreviousForceTeacher

from lerobot.scripts import lerobot_force_teacher as runner

OUT = setup.OUT / "paired_first_p"
START = -62.019063999531184
TOL = 1.0
WINDOW_NS = 200_000_000
SEED = 20261116


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class Live(setup.Live):
    def __init__(self, positioning, threshold):
        super().__init__()
        self.positioning = positioning
        self.threshold = threshold
        self.window_origin = None

    def take(self):
        if (OUT / "STOP").exists() or (setup.OUT / "STOP").exists():
            self.end_reason = "stop_marker"
            self.stop.set()
            return
        r = self.latest
        if r.get("send_status") != "submitted":
            return
        if self.positioning:
            if (abs(r["q_measured_deg"] - START) <= 0.35
                and abs(r["q_sent_deg"] - START) <= 0.01
                and max(abs(r["force_left_N"]), abs(r["force_right_N"])) < self.threshold):
                self.end_reason = "opening_position_reached"
                self.stop.set()
        elif r.get("feedback_stage") == "force_feedback":
            if self.window_origin is None:
                self.window_origin = r["decision_anchor_ns"]
            if r["decision_anchor_ns"] - self.window_origin >= WINDOW_NS + 20_000_000:
                self.end_reason = "post_feedback_window_recorded"
                self.stop.set()


def physical_checks(root, v, arm, gripper):
    receipt = setup.query_disabled_arm(v["port"], arm, baudrate=v["baudrate"], mapping_budget_s=v["startup_budget_s"],
        feedback_budget_s=v["monitor_feedback_budget_ms"] / 1000,
        max_age_s=v["start_feedback_max_age_ms"] / 1000, stop=threading.Event())
    save(root / "disabled.json", receipt)
    if not receipt["complete"]:
        raise RuntimeError(f"Seven-axis disabled check failed: {receipt['errors']}")
    samples, cleanup, stop = [], [], threading.Event()

    def publish(row):
        samples.append(row)
        if len(samples) == 5:
            stop.set()

    timer = threading.Timer(8, stop.set)
    timer.start()
    try:
        setup.monitor(stop, publish, v, gripper, cleanup.append)
    finally:
        timer.cancel()
        save(root / "monitor.json", {"samples": samples, "cleanup": cleanup})
    if (len(samples) != 5 or not cleanup or not cleanup[-1]["transport_closed"] or not cleanup[-1]["sensor_closed"]
        or any(row["joint_status_code"] != 0 or not row["force_valid"] or not row["joint_valid"] for row in samples)):
        raise RuntimeError("Read-only start reference or closure incomplete")
    return samples


def open_start(samples, threshold):
    return all(abs(row["q_measured_deg"] - START) <= TOL
               and max(abs(row["force_left_N"]), abs(row["force_right_N"])) < threshold for row in samples)


def verify_segment(root, variant, config):
    rows = [json.loads(s) for s in (root / "run/stream/control.jsonl").read_text(encoding="utf-8").splitlines()]
    raw = [json.loads(s) for s in (root / "run/stream/raw_force.jsonl").read_text(encoding="utf-8").splitlines()]
    resets = [r for r in rows if r.get("feedback_stage") == "reset" and r["send_status"] == "submitted"]
    feedback = [r for r in rows if r.get("feedback_stage") == "force_feedback" and r["send_status"] == "submitted"]
    if len(resets) != 1 or not feedback:
        raise RuntimeError("Incomplete reset and subsequent feedback evidence")
    reset, first = resets[0], feedback[0]
    sign = config.close_sign
    expected_reset = -max(0.0, sign * (reset["q_prev_sent_deg"] - reset["q_measured_deg"]))
    error = first["force_target_effective_N"] - first["force_mean_N"]
    expected_i = (config.teacher.ki_deg_per_N_s * first["dt_control_s"] * error
                  if abs(error) > config.teacher.integral_deadband_N else 0.0)
    expected_p = -config.teacher.kp_deg_per_N * (first["force_mean_N"] - reset["force_mean_N"]) if variant == "B" else 0.0
    if not (first["tick_id"] == reset["tick_id"] + 1 and first["q_prev_sent_deg"] == reset["q_sent_deg"]
        and all(reset[key] == 0 for key in ("delta_i_deg", "delta_p_deg", "delta_setpoint_deg", "delta_student_deg"))
        and math.isclose(reset["delta_contact_deg"], expected_reset, abs_tol=1e-8)
        and math.isclose(first["delta_i_deg"], expected_i, abs_tol=1e-8)
        and math.isclose(first["delta_p_deg"], expected_p, abs_tol=1e-8)
        and all(r["delta_contact_deg"] == 0 for r in feedback)):
        raise RuntimeError("Trace does not match the prescribed first-feedback treatment")
    end = first["send_end_ns"] + WINDOW_NS
    if feedback[-1]["decision_anchor_ns"] < end:
        raise RuntimeError("Post-feedback measurement window incomplete")
    samples = [r for r in raw if r["is_valid"] and first["send_end_ns"] < r["timestamp_ns"] <= end]
    forces = [(r["values"]["left.normal_force"] + r["values"]["right.normal_force"]) / 2 for r in samples]
    if not forces:
        raise RuntimeError("No raw force in measurement window")
    fields = ("tick_id", "force_mean_N", "delta_i_deg", "delta_p_deg", "delta_contact_deg", "q_sent_deg", "clip_flags")
    result = {"variant": variant, "start_q_deg": next(r["q_measured_deg"] for r in rows if r.get("feedback_stage") == "pre_contact"),
              "reset": {k: reset[k] for k in fields}, "first_feedback": {k: first[k] for k in fields},
              "mean_abs_error_N": sum(abs(f-config.teacher.force_target_N) for f in forces) / len(forces),
              "peak_mean_force_N": max(forces), "min_mean_force_N": min(forces),
              "peak_each_finger_N": [max(r["values"][k] for r in samples) for k in ("left.normal_force", "right.normal_force")],
              "samples_below_contact_threshold": sum(f < config.teacher.contact_force_threshold_N for f in forces),
              "raw_sample_count": len(forces)}
    save(root / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    settings = setup.ROOT / "b601_capture_parameters.json"
    original = json.loads((setup.OUT / "input_integrity.json").read_text(encoding="utf-8"))
    pins = json.loads((setup.OUT / "reviewed.json").read_text(encoding="utf-8"))["input_sha256"]
    if not all(original.values()) or any(setup.digest(Path(k)) != h for k, h in pins.items()):
        raise RuntimeError("Source or profile drifted from the first empty-gripper trial")
    values, enabled, calibration_path = setup.read_settings(settings)
    v = setup.parse_values(values, enabled)
    gripper = setup.B601GripperCalibration.load(calibration_path)
    arm = setup.B601ArmCalibration.load(calibration_path, {j.name: j.motor_id for j in setup.DEFAULT_B601_JOINTS})
    threshold = v["contact_force_threshold_N"]
    base = setup.build_config(values, enabled, gripper, OUT / "placeholder", initial_mode="approach")
    if tuple(base.runtime.joint_names) != ("gripper",) or base.recording is not None or base.student is not None or base.teacher.p_force_filter_tau_s:
        raise RuntimeError("Expected unfiltered standalone Teacher mode")
    opening = replace(base, initial_mode="position", initial_position_deg=START,
        initial_position_speed_deg_s=float(values["position_speed_deg_s"]), duration_s=2.0)
    motion = replace(base, duration_s=2.0)
    opening.validate()
    motion.validate()
    first_pair = random.Random(SEED).sample(["A", "B"], 2)
    schedule = first_pair + first_pair[::-1]
    if not args.execute:
        print(json.dumps({"review": "offline", "schedule": schedule, "joint_names": base.runtime.joint_names,
                          "start_deg": START, "opening_speed_deg_s": opening.initial_position_speed_deg_s,
                          "teacher": asdict(base.teacher), "safety": asdict(base.safety)}))
        return
    OUT.mkdir(exist_ok=False)
    save(OUT / "protocol.json", {"seed": SEED, "schedule": schedule, "start_deg": START, "start_tolerance_deg": TOL,
         "window_ns": WINDOW_NS, "primary": "mean absolute force error to 5 N over post-send raw samples",
         "A": "first feedback P=0", "B": "first feedback P uses force from successful reset tick",
         "unit": "independently restarted empty-gripper closure; two pairs on one gripper", "input_sha256": pins})

    def execute(root, cfg, reference, variant=None):
        if (OUT / "STOP").exists() or (setup.OUT / "STOP").exists() or any(setup.digest(Path(k)) != h for k, h in pins.items()):
            raise RuntimeError("Stop marker or modified inputs")
        trace = root / "run"
        draft = {"config": setup.draccus.encode(replace(cfg, trace_root=trace / "stream")), "calibration": asdict(gripper),
                 "reference": reference, "executable": True, "consumed": False, "operator_values": values,
                 "operator_toggles": enabled, "variant": variant,
                 "scope": "User authorized direct control for paired single-gripper empty closure, no release tail"}
        reviewed = root / "reviewed.json"
        save(reviewed, draft)
        live = Live(variant is None, threshold)
        try:
            if variant == "B":
                with patch.object(runner, "ForceTeacher", PreviousForceTeacher):
                    result = setup.run(trace, execute=True, reviewed_config=reviewed, live=live)
            else:
                result = setup.run(trace, execute=True, reviewed_config=reviewed, live=live)
        finally:
            save(reviewed, {**draft, "executable": False, "consumed": True})
            save(root / "end_reason.json", {"reason": live.end_reason})
        if not result.get("shutdown_evidence", {}).get("transport_closed"):
            raise RuntimeError("Owner transport close unconfirmed")
        post = root / "post"
        post.mkdir()
        physical_checks(post, v, arm, gripper)
        if not result.get("valid") or result.get("errors"):
            raise RuntimeError(f"Invalid trial trace: {result.get('errors')}")
        expected = "opening_position_reached" if variant is None else "post_feedback_window_recorded"
        if live.end_reason != expected:
            raise RuntimeError(f"Trial ended before expected evidence: {live.end_reason}")

    summaries = []
    for index, variant in enumerate(schedule, 1):
        print(f"Trial {index}/{len(schedule)} {variant}: checking opening start", flush=True)
        prep = OUT / f"{index:02}_opening"
        prep.mkdir()
        samples = physical_checks(prep, v, arm, gripper)
        if not open_start(samples, threshold):
            if samples[-1]["q_measured_deg"] < START:
                raise RuntimeError("Preparation may only open the gripper")
            execute(prep, opening, samples[-1])
        test = OUT / f"{index:02}_{variant}"
        test.mkdir()
        samples = physical_checks(test, v, arm, gripper)
        if not open_start(samples, threshold):
            raise RuntimeError("No comparable open, unloaded start")
        print(f"Trial {index}/{len(schedule)} {variant}: starting empty closure", flush=True)
        execute(test, motion, samples[-1], variant)
        summary = verify_segment(test, variant, motion)
        summaries.append(summary)
        save(OUT / "summary.json", {"complete": len(summaries) == len(schedule), "results": summaries})
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
