"""Independent reconstruction from physical observations, without history helpers."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    replay = json.loads((HERE / "replay/report.json").read_text())
    norm = replay["checkpoint"]["normalization"]
    control = [json.loads(s) for s in (HERE / "student/run/stream/control.jsonl").read_text().splitlines()]
    windows = {r["tick_id"]: r["window"] for r in map(json.loads, (HERE / "replay/windows.jsonl").read_text().splitlines())}
    past = []
    checked = 0
    for row in control:
        if not row.get("student_prediction"):
            continue
        p = row["student_observation"]["predecision"]
        left, right = p["force_left_N"], p["force_right_N"]
        force = (left + right) / 2
        raw = [left, right, force, p["force_target_effective_N"], p["force_target_effective_N"] - force,
               p["close_sign"] * (p["q_prev_sent_deg"] - p["q_measured_deg"]), p["dt_control_s"],
               (p["decision_anchor_ns"] - p["force_timestamp_ns"]) / 1e9,
               float(force >= p["contact_force_threshold_N"])]
        past.append(raw)
        tail = past[-20:]
        expected = np.zeros((20, 10), dtype=np.float32)
        expected[-len(tail):, :9] = (np.asarray(tail) - norm["feature_mean"]) / norm["feature_scale"]
        expected[-len(tail):, 9] = 1
        assert np.array_equal(expected, np.asarray(windows[row["tick_id"]], dtype=np.float32)), row["tick_id"]
        assert row["student_observation"]["count"] == len(tail)
        assert row["gripper_action_source"] == "student" and row["teacher_active"] is False
        assert row["delta_i_deg"] == row["delta_p_deg"] == 0
        assert row["student_prediction"]["candidate_deg"] == p["q_prev_sent_deg"] + p["close_sign"] * row["student_prediction"]["rate_deg_s"] * p["dt_control_s"]
        checked += 1
    report = {"passed": True, "independent_windows_checked": checked, "feature_and_validity_exact": True,
              "alignment_verified": False, "alignment_note": "No alignment event exists on the direct FORCE_TRACK path; this check does not mark alignment accepted."}
    (HERE / "window_oracle.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
