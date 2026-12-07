"""Audit GUI-created traces and perform the final read-only seven-axis check."""
import hashlib
import json
import sys
import threading
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "examples/force_teacher"))
from b601_full_arm_recovery import query_disabled_arm
from lerobot.force_control.trace import validate_trace
from lerobot.force_control.tuning import read_settings, parse_values
from lerobot.robots.rebot_b601_follower.arm_calibration import B601ArmCalibration
from lerobot.robots.rebot_b601_follower.readonly_transport import DEFAULT_B601_JOINTS

FINAL = ROOT / "outputs/force_teacher_tuning/b721fee502b04512bab53e7da03630fb/run"
FAILED = ROOT / "outputs/force_teacher_tuning/ef5bf601d618475da9d56d787702e22f/run"


def main():
    validation = validate_trace(FINAL / "stream")
    assert validation["valid"], validation["errors"]
    result = json.loads((FINAL / "result.json").read_text())
    manifest = json.loads((FINAL / "stream/manifest.json").read_text())
    replay = json.loads((OUT / "desktop_run_replay/report.json").read_text())
    assert replay["matched"] and replay["max_abs_rate_difference_deg_s"] == replay["max_abs_candidate_difference_deg"] == 0
    assert result["valid"] and not result["errors"]
    assert result["shutdown_evidence"]["transport_closed"]
    assert manifest["metadata"]["student_cpu_threads"] == 1
    rows = [json.loads(s) for s in (FINAL / "stream/control.jsonl").read_text().splitlines()]
    reset = [r for r in rows if r.get("feedback_stage") == "reset"]
    assert len(reset) == 1 and not reset[0].get("student_prediction")
    assert all(reset[0][k] == 0 for k in ("delta_i_deg", "delta_p_deg", "delta_setpoint_deg"))
    predictions = [r for r in rows if r.get("student_prediction")]
    assert predictions[0]["tick_id"] == reset[0]["tick_id"] + 1
    assert all(r["delta_i_deg"] == r["delta_p_deg"] == r["delta_setpoint_deg"] == 0 for r in predictions)
    assert not any(r.get("student_error") or r.get("clip_flags") for r in rows)
    assert all(tuple(r["submitted_action"]) == ("gripper.pos",) for r in rows if r["send_status"] == "submitted")
    assert {r["failure_reason"] for r in rows if r["phase"] == "FAULT"} <= {"user_stop", "user_stop_before_send"}
    t0 = reset[0]["send_end_ns"]
    raw = [json.loads(s) for s in (FINAL / "stream/raw_force.jsonl").read_text().splitlines()]
    samples = [(r["timestamp_ns"], sum(r["values"].values()) / 2) for r in raw if r["is_valid"]]
    hold = np.array([f for t, f in samples if t0 + 2e9 <= t <= t0 + 5e9])
    all_force = [f for t, f in samples if t >= t0]
    failure_rows = [json.loads(s) for s in (FAILED / "stream/control.jsonl").read_text().splitlines()]
    timeout = next(r for r in failure_rows if r.get("failure_reason") == "decision_expired" and r.get("student_prediction"))
    values, enabled, calibration = read_settings(ROOT / "b601_capture_parameters.json")
    v = parse_values(values, enabled)
    arm = B601ArmCalibration.load(calibration, {j.name: j.motor_id for j in DEFAULT_B601_JOINTS})
    disabled = query_disabled_arm(v["port"], arm, baudrate=v["baudrate"], mapping_budget_s=v["startup_budget_s"],
        feedback_budget_s=v["monitor_feedback_budget_ms"] / 1000, max_age_s=v["start_feedback_max_age_ms"] / 1000,
        stop=threading.Event())
    (OUT / "post_seven_axis_disabled.json").write_text(json.dumps(disabled, indent=2))
    assert disabled["complete"], disabled
    assert hashlib.sha256((ROOT / "b601_capture_parameters.json").read_bytes()).hexdigest() == (OUT / "source_settings_sha256.txt").read_text()
    summary = {"final_trace": str(FINAL), "failed_trace_retained": str(FAILED), "validation": validation,
        "duration_s": result["config"]["duration_s"], "deployment": result["config"]["student"],
        "cpu_threads": 1, "reset_tick": reset[0]["tick_id"], "first_student_tick": predictions[0]["tick_id"],
        "predictions": len(predictions), "replay_matched": True,
        "max_inference_ms": max(r["student_prediction"]["inference_ms"] for r in predictions),
        "hold_mean_N": float(hold.mean()), "hold_mae_N": float(abs(hold - 5).mean()), "hold_samples": len(hold),
        "peak_mean_N": max(all_force), "all_axes_disabled": True, "daily_settings_unchanged": True,
        "failed_attempt": {"tick": timeout["tick_id"], "model_ms": timeout["student_prediction"]["model_ms"],
                           "send_status": timeout["send_status"], "complete": False, "strict_replay_rejected_incomplete": True}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "validation"}, indent=2))


if __name__ == "__main__":
    main()
