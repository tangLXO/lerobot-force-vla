"""Separate observed contact, lifecycle alignment and prediction reproduction."""
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def summary(row):
    return {key: row.get(key) for key in ("tick_id", "phase", "phase_before", "transition", "contact_alignment_before", "contact_alignment_pending", "delta_contact_deg", "force_left_N", "force_right_N", "q_prev_sent_deg", "q_measured_deg", "q_sent_deg", "student_mode", "gripper_action_source", "teacher_active", "delta_i_deg", "delta_p_deg", "student_prediction")}


def main():
    control = rows(HERE / "student/run/stream/control.jsonl")
    predictions = [r for r in control if r.get("student_prediction")]
    windows = {r["tick_id"]: r["window"] for r in rows(HERE / "replay/windows.jsonl")}
    threshold = load(HERE / "student/reviewed.json")["config"]["teacher"]["contact_force_threshold_N"]
    first = predictions[0]
    contacts = [r for r in predictions if (r["force_left_N"] + r["force_right_N"]) / 2 >= threshold]
    contact = contacts[0] if contacts else None
    counts = [r["student_observation"]["count"] for r in predictions]
    forces = [(r["force_left_N"] + r["force_right_N"]) / 2 for r in predictions]
    last_second = [r for r in predictions if r["decision_anchor_ns"] >= predictions[-1]["decision_anchor_ns"] - 1_000_000_000]
    lead = [r["close_sign"] * (r["q_prev_sent_deg"] - r["q_measured_deg"]) for r in predictions]
    report = {
        "replay": load(HERE / "replay/report.json"),
        "first_prediction": summary(first), "first_contact": None if contact is None else summary(contact),
        "contact_delay_s": None if contact is None else (contact["decision_anchor_ns"] - first["decision_anchor_ns"]) / 1e9,
        "history_first_25": counts[:25], "history_matches_min_n_20": counts == [min(i+1, 20) for i in range(len(counts))],
        "first_19_rows_zero": all(all(v == 0 for v in row) for row in windows[first["tick_id"]][:-1]),
        "all_valid_counts_match": all(sum(row[-1] for row in windows[r["tick_id"]]) == r["student_observation"]["count"] for r in predictions),
        "all_normal_actions_student": all(r.get("gripper_action_source") == "student" for r in control if r.get("send_status") == "submitted" and r.get("q_sent_deg") is not None),
        "teacher_active_predictions": sum(r.get("teacher_active") is True for r in predictions),
        "nonzero_ip_predictions": sum(r.get("delta_i_deg") != 0 or r.get("delta_p_deg") != 0 for r in predictions),
        "action_sources": dict(Counter(r.get("gripper_action_source") for r in control)),
        "phases": dict(Counter(r["phase"] for r in control)),
        "alignment_events": [summary(r) for r in control if r.get("transition") or r.get("contact_alignment_before") or r.get("contact_alignment_pending") or r.get("delta_contact_deg", 0) != 0],
        "force_mean_N": {"initial": forces[0], "min": min(forces), "max": max(forces), "last": forces[-1], "last_second_mean": mean((r["force_left_N"] + r["force_right_N"]) / 2 for r in last_second)},
        "reference_lead_deg": {"max": max(lead), "at_contact": None if contact is None else contact["close_sign"] * (contact["q_prev_sent_deg"] - contact["q_measured_deg"])},
        "fault_rows": [{k:r.get(k) for k in ("tick_id", "failure_reason", "send_status")} for r in control if r["phase"] == "FAULT"],
        "input_integrity": load(HERE / "student/input_integrity.json"),
        "post_disabled": {k:load(HERE / "student/post_disabled.json")[k] for k in ("complete", "all_joints_disabled_observed", "transport_closed", "hardware_ack", "hardware_stop_confirmed", "errors")},
    }
    if contact:
        idx = predictions.index(contact)
        report["contact_neighborhood"] = [{"tick_id":r["tick_id"], "count":r["student_observation"]["count"], "reset":r["student_observation"]["reset"], "force_N": (r["force_left_N"]+r["force_right_N"])/2, "reference_lead_deg":r["q_prev_sent_deg"]-r["q_measured_deg"], "rate":r["student_prediction"]["rate_deg_s"], "contact_feature":windows[r["tick_id"]][-1][-2]} for r in predictions[max(0,idx-2):idx+3]]
    (HERE / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k not in ("replay", "input_integrity")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
