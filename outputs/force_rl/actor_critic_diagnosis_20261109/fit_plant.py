"""Identify the local bottle response from the recent training trace and audit command replay."""
import json
from dataclasses import asdict

import numpy as np

from observed_windows import OUT, RUN, verified
from compare_closed_loop import Plant, check_real_replay

def identify():
    relevant = {}
    keys = ("q_measured_deg", "q_sent_deg", "q_prev_sent_deg", "decision_anchor_ns",
            "send_start_ns", "send_end_ns", "force_mean_N", "force_target_effective_N", "u_label_deg_s")
    train_anchors = {}
    for row in verified(RUN / "stream/control.jsonl"):
        stage = row.get("rl", {}).get("stage")
        if stage not in ("train", "evaluate_sac", "evaluate_ip") or row["send_status"] != "submitted" or not row["force_valid"]:
            continue
        r = {key: row[key] for key in keys}
        relevant.setdefault(stage, []).append(r)
        if stage == "train":
            train_anchors[r["send_start_ns"]] = row["rl"]["target_direction"]
    training = relevant["train"]
    q, f, ref, stamp = (np.array([r[k] for r in training]) for k in
                        ("q_measured_deg", "force_mean_N", "q_sent_deg", "decision_anchor_ns"))
    lead = ref[:-1] - q[:-1]
    regular = (np.diff(stamp) < 30_000_000) & (abs(lead) > .015)
    alpha = float(lead[regular] @ np.diff(q)[regular] / (lead[regular] @ lead[regular]))
    q0 = float(q.mean())
    coefficients = np.polynomial.polynomial.polyfit(q - q0, f, 3)
    plant = Plant(alpha, q0, coefficients.tolist(), [float(q.min()), float(q.max())])
    comparison = {"plant": asdict(plant), "train_rows": len(q), "force_from_measured_q_mae_N": float(abs(plant.force(q)-f).mean()),
                  "one_tick_encoder_mae_deg": float(abs(np.diff(q)[regular] - alpha * lead[regular]).mean()),
                  "heldout": {}}
    for stage in ("evaluate_sac", "evaluate_ip"):
        rows = relevant[stage]
        goal = [r["force_target_effective_N"] for r in rows]
        for old, new in ((5.,3.),(10.,1.)):
            k = next(i for i in range(50, len(rows)) if goal[i-1:i+1] == [old,new])
            view = rows[k:k+250]
            comparison["heldout"][f"{stage}/{old:g}to{new:g}"] = check_real_replay(plant, rows[k-25:k], view)
            measured_q = np.array([r["q_measured_deg"] for r in view])
            measured_f = np.array([r["force_mean_N"] for r in view])
            q_prefix = float(np.mean([r["q_measured_deg"] for r in rows[k-25:k]]))
            f_prefix = float(np.mean([r["force_mean_N"] for r in rows[k-25:k]]))
            drift = plant.position_for_force(f_prefix) - q_prefix
            comparison["heldout"][f"{stage}/{old:g}to{new:g}"]["force_from_measured_q_mae_N"] = float(
                abs(plant.force(measured_q+drift)-measured_f).mean())
    (OUT / "plant.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    (OUT / "train_directions.json").write_text(json.dumps(train_anchors), encoding="utf-8")
    print(json.dumps(comparison, allow_nan=False), flush=True)
    return plant, train_anchors

if __name__ == "__main__":
    identify()
