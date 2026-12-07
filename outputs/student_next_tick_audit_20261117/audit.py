"""Read-only, Teacher-trajectory action audit; never constructs hardware/Owner."""
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from lerobot.force_control.trace import validate_trace
from lerobot.force_control.config import TeacherConfig, SafetyConfig
from lerobot.force_student import data
from lerobot.force_student.causal import (
    CausalRegressionInference, FEATURES, PREDECISION_FIELDS,
    ObservationHistory, OwnerObservationContext, observation_packet, window_digest,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
CHECKPOINT = Path(r"C:\Users\BEAR\Desktop\force-vla-cerebellum-offline-20261111\run_006_causal_history\regression_causal_seed42.pt")


def fingerprint(path):
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "mtime_ns": path.stat().st_mtime_ns}


def main():
    torch.set_num_threads(1)
    model = CausalRegressionInference(CHECKPOINT)
    paths = sorted(p for name in ("bottle_contact_ip_timing_20261117", "bottle_contact_ip_timing_5s_20261117")
                   for p in (ROOT / "outputs" / name).glob("*_next_tick/run/stream"))
    assert len(paths) == 4
    inputs = [CHECKPOINT] + [p for root in paths for p in root.rglob("*") if p.is_file()]
    inputs += list({root.parents[2] / "protocol.json" for root in paths})
    inputs += [ROOT / "src/lerobot" / name for name in (
        "force_student/causal.py", "force_student/data.py", "force_student/model.py",
        "force_control/runtime.py", "force_control/teacher.py", "force_control/config.py", "force_control/trace.py")]
    before = {str(p): fingerprint(p) for p in inputs}
    report = {"model": model.identity, "scope": "one-step predictions on recorded Teacher trajectories, no closed-loop rollout",
              "context": {"max_gap_ms": 60, "coordinate_token": "offline_same_recorded_coordinates",
                          "note": "Explicit audit context, not a recorded online Student context. 60 ms matches run max_dt_s."},
              "direction_deadband_deg": 0.02, "runs": []}
    for stream in paths:
        validation = validate_trace(stream)
        assert validation["valid"], validation["errors"]
        rows = [json.loads(s) for s in (stream / "control.jsonl").read_text().splitlines()]
        resets = [r for r in rows if r.get("feedback_stage") == "reset"]
        assert len(resets) == 1
        reset = resets[0]
        assert reset["send_status"] == "submitted"
        assert all(reset[k] == 0 for k in ("delta_i_deg", "delta_p_deg", "delta_setpoint_deg"))
        context = OwnerObservationContext(rows[0]["run_uid"], "offline_same_recorded_coordinates", 60_000_000)
        history = ObservationHistory(model.normalization)
        protocol = json.loads((stream.parents[2] / "protocol.json").read_text())
        teacher_config = TeacherConfig(**protocol["teacher"])
        safety_config = SafetyConfig(**protocol["safety"])
        assert safety_config.max_dt_s == .06
        production = CausalRegressionInference(CHECKPOINT)
        production.bind_context(context)
        independent = []
        predictions, observations = [], []
        for row in rows:
            pre = {k: row.get(k) for k in PREDECISION_FIELDS}
            packet = observation_packet(pre, context, model.identity["sha256"])
            window, evidence = history.observe(packet)
            if row["send_status"] == "submitted":
                owner = SimpleNamespace(epoch=row["epoch"], mode=row["mode"], student_mode="shadow",
                    event=row.get("event"), last_tick_start=row.get("control_reference_reset_ns"),
                    controller=SimpleNamespace(config=teacher_config, close_sign=row["close_sign"]),
                    safety=SimpleNamespace(config=safety_config),
                    config=SimpleNamespace(software_calibration_id=row["calibration_id"], force_metric=row["force_metric"]))
                production.observe(row, owner=owner)
                np.testing.assert_array_equal(production.window, window)
            if evidence["reset"] is not None:
                independent.clear()
            if window is not None:
                independent.append(packet.features)
                independent = independent[-20:]
                # Independent padding, valid mask and normalization check.
                n = len(independent)
                manual = np.zeros((20, len(FEATURES) + 1), dtype=np.float32)
                manual[-n:, :-1] = (np.asarray(independent) - model.normalization["feature_mean"]) / model.normalization["feature_scale"]
                manual[-n:, -1] = 1
                np.testing.assert_array_equal(window, manual)
            observations.append({"tick": row["tick_id"], "stage": row.get("feedback_stage"), **evidence,
                                 "window_sha256": window_digest(window)})
            if data.student_decision(row) and row["send_status"] == "submitted":
                assert window is not None
                rate, _ = model._forward(window)
                delta = rate * row["dt_control_s"]
                teacher_delta = row["close_sign"] * (row["q_sent_deg"] - row["q_prev_sent_deg"])
                assert abs(teacher_delta - row["u_label_deg_s"] * row["dt_control_s"]) < 1e-7
                candidate = data.position_candidate(row, rate)
                production_prediction = production.predict(row)
                assert production_prediction["rate_deg_s"] == rate
                assert production_prediction["candidate_deg"] == candidate
                assert abs(candidate - (row["q_prev_sent_deg"] + row["close_sign"] * delta)) < 1e-9
                current_z = window[-1, :-1]
                predictions.append({"tick": row["tick_id"], "time_after_reset_s": (row["decision_anchor_ns"] - reset["send_end_ns"]) / 1e9,
                    "force_N": row["force_mean_N"], "target_N": row["force_target_effective_N"],
                    "history_count": evidence["count"], "history_reset": evidence["reset"],
                    "student_rate_deg_s": rate, "student_delta_deg": delta,
                    "teacher_delta_deg": teacher_delta, "teacher_i_deg": row["delta_i_deg"], "teacher_p_deg": row["delta_p_deg"],
                    "abs_delta_error_deg": abs(delta - teacher_delta),
                    "opposite_direction_above_0p02deg": abs(delta) > .02 and abs(teacher_delta) > .02 and delta * teacher_delta < 0,
                    "q_previous_deg": row["q_prev_sent_deg"], "q_measured_deg": row["q_measured_deg"],
                    "student_candidate_deg": candidate, "reference_lead_deg": row["close_sign"] * (row["q_prev_sent_deg"] - row["q_measured_deg"]),
                    "max_abs_current_feature_z": float(abs(current_z).max()),
                    "largest_z_feature": FEATURES[int(abs(current_z).argmax())], "window_sha256": window_digest(window)})
            history.finish(row)
            production.finish(row)
        assert predictions[0]["tick"] == reset["tick_id"] + 1
        assert predictions[0]["history_count"] > 1
        run = {"source": str(stream), "validation": validation, "reset_tick": reset["tick_id"],
               "reset_force_N": reset["force_mean_N"], "first_feedback": predictions[0], "windows_independently_verified": sum(o["window_sha256"] is not None for o in observations)}
        for name, subset in (("all", predictions), ("first_200ms", [p for p in predictions if p["time_after_reset_s"] <= .2]),
                             ("hold_2to5s", [p for p in predictions if 2 <= p["time_after_reset_s"] <= 5])):
            run[name] = {"n": len(subset)}
            if subset:
                run[name].update(mae_delta_deg=float(np.mean([p["abs_delta_error_deg"] for p in subset])),
                    opposite_direction_count=sum(p["opposite_direction_above_0p02deg"] for p in subset),
                    student_mean_delta_deg=float(np.mean([p["student_delta_deg"] for p in subset])),
                    teacher_mean_delta_deg=float(np.mean([p["teacher_delta_deg"] for p in subset])),
                    student_max_abs_delta_deg=max(abs(p["student_delta_deg"]) for p in subset))
        run["first_10_predictions"] = predictions[:10]
        run["opposite_direction_rows"] = [p for p in predictions if p["opposite_direction_above_0p02deg"]]
        run["production_observe_predict_verified"] = True
        label = stream.parents[2].name + "_" + stream.parents[1].name
        with (OUT / (label + ".csv")).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(predictions[0]))
            writer.writeheader()
            writer.writerows(predictions)
        (OUT / (label + "_windows.json")).write_text(json.dumps(observations, indent=2), encoding="utf-8")
        report["runs"].append(run)
    after = {str(p): fingerprint(p) for p in inputs}
    assert before == after
    report["inputs_unchanged"] = True
    (OUT / "input_integrity.json").write_text(json.dumps(before, indent=2), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps([{k: r[k] for k in ("source", "first_feedback", "all", "first_200ms", "hold_2to5s")} for r in report["runs"]], indent=2))


if __name__ == "__main__":
    main()
