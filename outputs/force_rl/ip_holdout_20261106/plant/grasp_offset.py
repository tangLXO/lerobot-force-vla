"""One-angle calibration per grasp, from the first plateau only; replay subsequent targets unchanged."""

import json

import numpy as np

from replay_plant import IDS, MODEL, MODEL_FILE, OUT, REPO, run, sha


def first_plateau(uid):
    stream = REPO / "outputs/force_teacher_tuning" / uid / "run/stream"
    times, angles = [], []
    initial_target = None
    with (stream / "control.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("send_status") != "submitted":
                continue
            if initial_target is None:
                initial_target = row["force_target_effective_N"]
            if row["force_target_effective_N"] != initial_target:
                first_switch_ns = row["decision_anchor_ns"]
                break
            times.append(row["feedback_received_ns"])
            angles.append(row["q_measured_deg"])
    cutoff = times[-1]
    assert cutoff < first_switch_ns
    raw_t, raw_f = [], []
    with (stream / "raw_force.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["timestamp_ns"] >= cutoff:
                break
            if (
                row["is_valid"]
                and row["timestamp_ns"] >= cutoff - 1_000_000_000
                and row["arrival_timestamp_ns"] <= cutoff
            ):
                raw_t.append(row["timestamp_ns"])
                raw_f.append((row["values"]["left.normal_force"] + row["values"]["right.normal_force"]) / 2)
    assert raw_t[-1] < cutoff and len(raw_f) > 0
    q = np.interp(np.asarray(raw_t) - times[0], np.asarray(times) - times[0], angles)
    coefficients = np.array(MODEL["force_polynomial"])
    coefficients[0] -= np.mean(raw_f)
    roots = np.roots(coefficients[::-1])
    real = [root.real for root in roots if abs(root.imag) < 1e-9]
    assert len(real) == 1
    curve_q = MODEL["reference_q_deg"] + real[0]
    return {
        "plateau_target_N": initial_target,
        "cutoff_feedback_ns": cutoff,
        "first_target_change_ns": first_switch_ns,
        "first_raw_ns": raw_t[0],
        "last_raw_ns": raw_t[-1],
        "num_raw": len(raw_f),
        "mean_force_N": float(np.mean(raw_f)),
        "force_sd_N": float(np.std(raw_f)),
        "mean_measured_q_deg": float(q.mean()),
        "q_sd_deg": float(q.std()),
        "curve_q_deg": float(curve_q),
        "angle_offset_deg": float(curve_q - q.mean()),
    }


if __name__ == "__main__":
    # Fit both offsets with a prefix-only reader before replaying subsequent commands.
    fits = {uid: first_plateau(uid) for uid in IDS}
    sessions = {}
    for uid, fit in fits.items():
        replay = run(uid, angle_offset_deg=fit["angle_offset_deg"])
        declines = {
            name: segment
            for name, segment in replay["force_target_changes"].items()
            if float(name.split("to")[0]) > float(name.split("to")[1])
        }
        sessions[uid] = {
            "calibration": fit,
            "declines": declines,
            "raw_sha256": replay["raw_sha256"],
            "control_sha256": replay["control_sha256"],
        }
    report = {
        "method": "For each grasp, use only the 1.0 s up to the last encoder feedback of its initial target before the first target change. Use valid native force samples already arrived by that time and interpolate only initial-platform encoder feedback. Solve P(q_curve) = mean(actual force); freeze offset=q_curve-mean(actual q). In validation translate only the static curve's argument q by this constant; all dynamics, commands and curve coefficients unchanged.",
        "model_sha256": sha(MODEL_FILE),
        "curve_q_training_range_deg": MODEL["q_range_train"],
        "sessions": sessions,
    }
    (OUT / "grasp_offset_holdout.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
