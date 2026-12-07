"""Reconstruct the 3 N force burst and isolate the contribution of the tick interval."""

import json
from pathlib import Path

import numpy as np
import torch

from diagnose import EARLY, LATE, OUT, windows
from lerobot.force_rl.learner import load_policy
from lerobot.force_rl.observations import Observation


if __name__ == "__main__":
    torch.set_num_threads(1)
    folders = (EARLY, LATE)
    policy = [load_policy(Path(json.loads((p / "hardware_training_metrics.json").read_bytes())["training"]["deployment"]))
              for p in folders]
    [windows.RUN] = (LATE / "recovery/trained_B").glob("*/run")
    records = [(obs, row) for obs, row, _, _ in windows.load_windows()
               if obs.state[0] == 3 and row["rl"]["stage"] == "evaluate_sac"]
    t0 = records[0][1]["rl"]["target_segment_ns"]
    selected = [(obs, row, (row["decision_anchor_ns"] - t0) * 1e-9) for obs, row in records
                if 48.35 <= (row["decision_anchor_ns"] - t0) * 1e-9 <= 48.95]
    obs = [o for o, _, _ in selected]
    old, new = (windows.infer(obs, p) for p in policy)
    normal_dt = np.median([o.state[4] for o, _ in records])
    corrected_obs = []
    for o in obs:
        state = o.state.copy()
        state[4] = normal_dt
        corrected_obs.append(Observation(o.history, state))
    old_dt, new_dt = (windows.infer(corrected_obs, p) for p in policy)
    output = []
    for i, (o, row, t) in enumerate(selected):
        assert abs(new[i] - row["rl_prediction"]["speed_deg_s"]) < .002
        output.append({
            "t_s": t, "tick": row["tick_id"], "dt_ms": float(o.state[4]) * 1000,
            "force_N": row["force_mean_N"], "force_age_ms": row["force_age_ns"] * 1e-6,
            "before_deg_s": old[i], "after_deg_s": new[i], "sent_deg_s": row["u_label_deg_s"],
            "before_at_median_dt_deg_s": old_dt[i], "after_at_median_dt_deg_s": new_dt[i],
            "action_clips": row["clip_flags"],
        })
    (OUT / "burst.json").write_text(json.dumps({"median_dt_ms": float(normal_dt)*1000, "rows": output}, indent=2),
                                   encoding="utf-8")
    print(json.dumps(max(output, key=lambda row: row["after_deg_s"])), flush=True)
