"""Summarize the two original physical traces and exact replay artifacts."""
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def distribution(values):
    values = sorted(values)
    return {"n": len(values), "min": values[0], "mean": mean(values),
            "p95": values[math.ceil(0.95 * len(values)) - 1], "max": values[-1]} if values else None


def main():
    report = {}
    for scenario in ("handoff", "cold"):
        folder = OUT / ("hardware_" + scenario)
        control = rows(folder / "run/stream/control.jsonl")
        result = load(folder / "run/result.json")
        windows = {r["tick_id"]: r for r in rows(OUT / (scenario + "_replay/windows.jsonl"))}
        predictions = [r for r in control if r.get("student_prediction") is not None]
        first = predictions[0]
        observed = [r for r in control if (r.get("student_observation") or {}).get("count", 0) > 0]
        first_window = windows[first["tick_id"]]["window"]
        entry = {
            "run_uid": first["run_uid"], "replay": load(OUT / (scenario + "_replay/report.json")),
            "runner_errors": result.get("errors"), "native_trace_valid": result.get("valid"),
            "phases": dict(Counter(r["phase"] for r in control)),
            "action_sources": dict(Counter(r.get("gripper_action_source") for r in control)),
            "faults": [{k: r.get(k) for k in ("tick_id", "phase", "failure_reason", "send_status")} for r in control if r["phase"] == "FAULT"],
            "first_prediction": {k: first.get(k) for k in ("tick_id", "student_mode", "force_left_N", "force_right_N", "q_measured_deg", "student_prediction", "gripper_action_source")},
            "first_window_valid_bits": [r[-1] for r in first_window],
            "alignment": [{k: r.get(k) for k in ("tick_id", "phase_before", "transition", "delta_contact_deg", "student_prediction", "student_observation")} for r in control if r.get("transition")],
            "handoffs": [{"tick_id": r["tick_id"], "before": r.get("student_mode_before"), "after": r.get("student_mode"),
                          "previous_count": control[i-1].get("student_observation", {}).get("count"),
                          "count": r["student_observation"]["count"], "reset": r["student_observation"]["reset"],
                          "external_reset": r["student_observation"]["external_reset"], "window_sha256": r["student_observation"]["window_sha256"]}
                         for i, r in enumerate(control) if r.get("event") == "student_mode"],
            "inference_ms": distribution([r["student_prediction"]["inference_ms"] for r in predictions]),
            "observed_control_dt_ms": distribution([r["dt_control_s"] * 1000 for r in observed]),
            "observed_force_left_N": distribution([r["force_left_N"] for r in observed]),
            "observed_force_right_N": distribution([r["force_right_N"] for r in observed]),
            "by_mode": {},
            "shutdown": {k: result["shutdown_evidence"].get(k) for k in ("transport_closed", "fault_disposition")},
            "post_disabled": {k: load(folder / "post_disabled.json").get(k) for k in ("complete", "all_joints_disabled_observed", "transport_closed", "errors", "hardware_ack", "hardware_stop_confirmed")},
        }
        for mode in ("shadow", "student"):
            part = [r for r in observed if r["student_mode"] == mode]
            forces = [(r["force_left_N"] + r["force_right_N"]) / 2 for r in part]
            entry["by_mode"][mode] = {"mean_force_N": distribution(forces), "absolute_error_N": distribution([abs(f - 5.0) for f in forces])}
        report[scenario] = entry
    (OUT / "hardware_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, entry in report.items():
        print(json.dumps({"scenario": name, **{k: entry[k] for k in ("phases", "action_sources", "faults", "handoffs", "first_prediction", "inference_ms", "observed_control_dt_ms", "by_mode", "post_disabled")}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
