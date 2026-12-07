"""Forensic audit of the stopped seven-axis trial; not a passed-run replay."""
import hashlib
import json
import sys
import threading
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RUN = ROOT / "outputs/force_teacher_tuning/d1f8cfeb5c614cd991a49df8dade56eb/run"
sys.path.insert(0, str(ROOT / "examples/force_teacher"))
from b601_full_arm_recovery import query_disabled_arm
from lerobot.force_control.trace import validate_trace
from lerobot.force_control.tuning import read_settings, parse_values
from lerobot.robots.rebot_b601_follower.arm_calibration import B601ArmCalibration
from lerobot.robots.rebot_b601_follower.readonly_transport import DEFAULT_B601_JOINTS


def span(values):
    return None if not values else max(values) - min(values)


def main():
    rows = [json.loads(s) for s in (RUN / "stream/control.jsonl").read_text().splitlines()]
    result = json.loads((RUN / "result.json").read_text())
    manifest = json.loads((RUN / "stream/manifest.json").read_text())
    sent = [r for r in rows if r["send_status"] == "submitted"]
    prediction = [r for r in rows if r.get("student_prediction")]
    student_sent = [r for r in prediction if r["send_status"] == "submitted"]
    resets = [r for r in rows if r.get("feedback_stage") == "reset"]
    fault = next(r for r in rows if r.get("failure_reason") == "B601 write has less than one millisecond remaining")
    start = sent[0]["decision_anchor_ns"]
    motions = []
    for joint in [j.name for j in DEFAULT_B601_JOINTS]:
        intents = [r["arm_intent"][joint + ".pos"] for r in sent if joint + ".pos" in r.get("arm_intent", {})]
        measurements = [j["position_deg"] for r in sent for j in (r.get("joint_snapshot") or {}).get("joints", [])
                        if j["name"] == joint and j["is_valid"]]
        later = [r["arm_intent"][joint + ".pos"] for r in sent if r["decision_anchor_ns"] >= start + 1e9 and joint + ".pos" in r.get("arm_intent", {})]
        motions.append({"joint": joint, "leader_intent_span_deg": span(intents), "leader_span_after_first_second_deg": span(later),
                        "measured_span_deg": span(measurements)})
    f = np.array([r["force_mean_N"] for r in student_sent])
    last_force = np.array([r["force_mean_N"] for r in student_sent if r["decision_anchor_ns"] >= fault["decision_anchor_ns"] - 3e9])
    events = fault["device_io_evidence"]["events"]
    attempts = [{"sequence": e["sequence"], "kind": e["kind"], "ms_after_anchor": (e["timestamp_ns"]-fault["decision_anchor_ns"])/1e6,
                 "packet": e.get("data_hex")} for e in events if e["timestamp_ns"] >= fault["decision_anchor_ns"]]
    values, enabled, calibration = read_settings(ROOT / "b601_capture_parameters.json")
    v = parse_values(values, enabled)
    arm = B601ArmCalibration.load(calibration, {j.name: j.motor_id for j in DEFAULT_B601_JOINTS})
    disabled = query_disabled_arm(v["port"], arm, baudrate=v["baudrate"], mapping_budget_s=v["startup_budget_s"],
        feedback_budget_s=v["monitor_feedback_budget_ms"] / 1000, max_age_s=v["start_feedback_max_age_ms"] / 1000,
        stop=threading.Event())
    (OUT / "post_disabled.json").write_text(json.dumps(disabled, indent=2))
    assert disabled["complete"]
    assert all(r["delta_i_deg"] == r["delta_p_deg"] == r["delta_setpoint_deg"] == 0 for r in prediction)
    preflight = json.loads((OUT / "preflight.json").read_text())
    checkpoint = Path(result["config"]["student"]["checkpoint"])
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == preflight["checkpoint_sha256"]
    assert hashlib.sha256((ROOT / "b601_capture_parameters.json").read_bytes()).hexdigest() == preflight["source_settings_sha256"]
    summary = {"trace": str(RUN), "planned_duration_s": 20, "elapsed_first_send_to_fault_s": (fault["decision_anchor_ns"]-start)/1e9,
        "startup_complete": result["startup_evidence"]["complete"], "joint_names": result["config"]["runtime"]["joint_names"],
        "communication_mode": result["config"]["b601"]["control"]["command_feedback_mode"],
        "cpu_threads": manifest["metadata"].get("student_cpu_threads"), "checkpoint_sha256": preflight["checkpoint_sha256"],
        "submitted_ticks": len(sent), "seven_joint_submitted_ticks": sum(len(r["submitted_action"]) == 7 for r in sent),
        "predictions": len(prediction), "student_submitted_ticks": len(student_sent),
        "reset_ticks": [r["tick_id"] for r in resets], "first_prediction_tick": prediction[0]["tick_id"] if prediction else None,
        "motions": motions, "student_force_mean_N": float(f.mean()) if len(f) else None,
        "student_force_peak_N": float(f.max()) if len(f) else None,
        "last_3s_student_force_mean_N": float(last_force.mean()) if len(last_force) else None,
        "last_3s_student_force_mae_N": float(abs(last_force-5).mean()) if len(last_force) else None,
        "fault": {"tick": fault["tick_id"], "reason": fault["failure_reason"], "send_status": fault["send_status"],
                  "partial_submitted_joints": list(fault["submitted_action"]), "model_ms": fault["student_prediction"]["model_ms"],
                  "send_elapsed_ms": (fault["send_end_ns"]-fault["send_start_ns"])/1e6,
                  "loop_ms": fault["loop_elapsed_s"]*1000, "events": attempts},
        "strict_validation": validate_trace(RUN / "stream"), "manifest_complete": manifest["complete"],
        "all_axes_disabled_after": True, "transport_closed": result["shutdown_evidence"]["transport_closed"],
        "passed_full_trial": False, "limits_and_weights_unchanged": True,
        "note": "Descriptive measurements before protective stop. Incomplete run is not accepted as a completed trial or zero-difference replay."}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    compact = {k: v for k, v in summary.items() if k not in ("strict_validation", "fault")}
    compact["fault"] = {k:v for k,v in summary["fault"].items() if k != "events"}
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
