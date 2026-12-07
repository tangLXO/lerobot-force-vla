"""Summarize physical timing and original reward in selected portions of the real trace."""
import json

import numpy as np

from observed_windows import OUT, RUN, verified

def main():
    fields = ("force_mean_N", "u_label_deg_s", "q_prev_sent_deg", "q_sent_deg", "q_measured_deg",
              "decision_anchor_ns", "force_target_effective_N", "send_start_ns", "clip_flags")
    collected = {}
    rewards = {}
    for row in verified(RUN / "stream/control.jsonl"):
        rl = row.get("rl", {})
        idx = rl.get("evaluation_index")
        if rl.get("stage") not in {"evaluate_ip", "evaluate_sac"} or idx not in {2,5,8,9} or row["send_status"] != "submitted":
            continue
        key = rl["stage"], idx
        collected.setdefault(key, []).append({k: row[k] for k in fields} | {"segment_ns": rl["target_segment_ns"]})
        for rec in row.get("rl_reward", []):
            if rec["reward"] is not None and rec["terms"] and rec["target_n"] == row["force_target_effective_N"]:
                rewards[rec["start_ns"]] = rec
    result = {}
    for (stage, idx), rows in collected.items():
        t = (np.array([r["decision_anchor_ns"] for r in rows]) - rows[0]["segment_ns"]) * 1e-9
        f, u = (np.array([r[k] for r in rows]) for k in ("force_mean_N","u_label_deg_s"))
        lead = np.array([r["q_prev_sent_deg"] - r["q_measured_deg"] for r in rows])
        target = rows[0]["force_target_effective_N"]
        sub = {}
        record = lambda i: {"t":float(t[i]),"f":float(f[i]),"u":float(u[i]),"lead":float(lead[i])}
        if idx == 5:
            tmin = int(np.argmin(f))
            sub["early_and_rebound"] = [record(i) for i in range(len(t)) if t[i] < 2.4 and i % 5 == 0]
            sub["minimum_and_prior_200ms"] = [record(i) for i in range(tmin - 10,tmin+1)]
        if idx == 9:
            ii = (t > 10.) & (abs(f-target)<.25)
            sub["lead_to_force_after_100ms_corr"] = float(np.corrcoef(lead[:-5][ii[:-5]], (f[5:]-f[:-5])[ii[:-5]])[0,1])
            sub["late_speed_abs_p95"] = float(np.quantile(abs(u[t>25.]), .95))
            sub["sampled_oscillation_24p5_to_25p5s"] = [record(i) for i in range(len(t)) if 24.5 < t[i] < 25.5 and i%2==0]
        if idx in (2,8,9,5):
            r = [rewards[row["send_start_ns"]]["terms"] for i,row in enumerate(rows)
                 if t[i]>=25 and row["send_start_ns"] in rewards]
            sub["tail5_force_sd"] = float(np.std(f[t>=25]))
            if r:
                sub["late_reward_terms"] = {k: float(np.mean([v[k] for v in r]))
                                            for k in ("band","error","overshoot","late","action","smoothness","hold")}
        result[f"{stage}/{idx}"] = sub
    (OUT / "real_dynamics.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")

if __name__ == "__main__":
    main()
