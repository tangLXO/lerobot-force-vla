"""Counterfactual action-only comparison on verified, unchanged real force windows."""
import json
from collections import Counter
from dataclasses import replace

import numpy as np
import torch

from trace_audit import OUT, RUN, verified
from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.learner import load_policy
from lerobot.force_rl.model import collate
from lerobot.force_rl.observations import Observation


def load_windows():
    source = RUN / "stream"
    wanted = []
    previous = None
    by_tick = {}
    for row in verified(source / "control.jsonl"):
        by_tick[row["tick_id"]] = row.get("u_label_deg_s")
        info = row.get("rl", {})
        if info.get("model") != "sac:25600" or row.get("send_status") != "submitted":
            continue
        if previous is None or previous["rl"]["evaluation_index"] != info["evaluation_index"]:
            preceding_target = previous["force_target_effective_N"] if previous else None
            step_start = row["decision_anchor_ns"]
        target = row["force_target_effective_N"]
        age = (row["decision_anchor_ns"] - step_start) * 1e-9
        if target in (3., 5.) or (preceding_target, target) == (10., 1.):
            wanted.append((row, by_tick[row["prev_successful_tick_id"]], preceding_target, age))
        previous = row
    raw = [(r["timestamp_ns"], r["arrival_timestamp_ns"], r["sequence"],
            r["values"].get("left.normal_force", 0.), r["values"].get("right.normal_force", 0.), r["is_valid"])
           for r in verified(source / "raw_force.jsonl")]
    timestamps = np.array([r[0] for r in raw], dtype=np.int64)
    assert np.all(np.diff(timestamps) >= 0)
    windows = []
    for row, previous_speed, from_target, age in wanted:
        w = row["rl_window"]
        now = row["decision_anchor_ns"]
        lo, hi = np.searchsorted(timestamps, [w["start_ns"], now], side="left")
        while hi < len(raw) and timestamps[hi] == now:
            hi += 1
        samples = [r for r in raw[lo:hi] if r[1] <= now]
        seq = [r[2] for r in samples]
        assert (len(seq), min(seq), max(seq)) == (w["count"], w["first_seq"], w["last_seq"]), row["tick_id"]
        data = np.zeros((len(samples), 5), dtype=np.float32)
        data[:, :2] = [(l, r) if valid else (0., 0.) for _, _, _, l, r, valid in samples]
        data[1:, 2] = np.diff([s[0] for s in samples]) * 1e-9
        data[:, 3] = np.array([now - s[0] for s in samples]) * 1e-9
        data[:, 4] = [s[-1] for s in samples]
        last = next(r for r in reversed(samples) if r[-1])
        force = (last[3] + last[4]) / 2
        assert abs(force - row["force_mean_N"]) < 1e-9
        assert abs((now - last[0]) * 1e-9 - w["latest_age_s"]) < 1e-12
        target = row["force_target_effective_N"]
        features = np.array([target, target - force, row["q_prev_sent_deg"] - row["q_measured_deg"],
                             previous_speed, row["dt_control_s"], (now - row["rl"]["target_segment_ns"]) * 1e-9,
                             1., w["covered_s"], w["valid_fraction"], 0.], dtype=np.float32)
        windows.append((Observation(data, features), row, from_target, age))
    return windows


@torch.inference_mode()
def infer(observations, model):
    actor, normalization, scale, _ = model
    values = []
    for i in range(0, len(observations), 128):
        batch = collate(observations[i:i + 128], normalization, "cpu")
        values.extend(scale.denormalize(v) for v in actor(batch).tolist())
    return np.array(values)


def describe(original, candidate, mask):
    a, b = original[mask], candidate[mask]
    return {"n": len(a), "baseline_mean": float(np.mean(a)), "candidate_mean": float(np.mean(b)),
            "baseline_abs_p95": float(np.quantile(abs(a), .95)), "candidate_abs_p95": float(np.quantile(abs(b), .95)),
            "delta_abs_p95": float(np.quantile(abs(a - b), .95)),
            "delta_mean": float(np.mean(b - a))}


def main():
    torch.set_num_threads(1)
    windows = load_windows()
    obs = [x[0] for x in windows]
    logged = np.array([r["rl_prediction"]["speed_deg_s"] for _, r, _, _ in windows])
    cfg = RLConfig.load(RUN / "rl/config.json")
    names = {"sac:25600": RUN / "rl/actor_00025600.pt",
             "continued_original": OUT / "continued_original_policy.pt",
             "continued_error2": OUT / "continued_error2_policy.pt"}
    models = {k: load_policy(v) for k, v in names.items()}
    assert all(m[2] == cfg.action for m in models.values())
    predicted = {name: infer(obs, model) for name, model in models.items()}
    max_delta = float(np.max(abs(predicted["sac:25600"] - logged)))
    assert max_delta < .001, max_delta
    state = np.array([o.state for o in obs])
    from_target = np.array([a if a is not None else -1. for _, _, a, _ in windows])
    age = np.array([t for _, _, _, t in windows])
    q_lead = state[:, 2]
    error = state[:, 1]
    # 100 ms is the observed interval with strong association between lead and force.
    # These are counterfactual output sensitivities; the force traces stay fixed.
    report = {"windows": len(windows), "frozen_logged_max_abs_delta_deg_s": max_delta, "groups": {}}
    for a, b in [(5., 3.), (1., 3.), (3., 5.), (7., 5.), (10., 1.)]:
        step = (from_target == a) & (state[:, 0] == b)
        groups = {"first_0p5s": step & (age < .5),
                  "after_0p5_within_0p25": step & (age >= .5) & (abs(error) <= .25),
                  "after_0p5_within_0p10": step & (age >= .5) & (abs(error) <= .1),
                  "tail5": step & (age >= 10.)}
        detail = {}
        for part, mask in groups.items():
            if not mask.any():
                continue
            base = predicted["continued_original"]
            changed = predicted["continued_error2"]
            detail[part] = {
                "frozen_to_candidate": describe(predicted["sac:25600"], changed, mask),
                "continued_original_to_candidate": describe(base, changed, mask),
                "q_lead_abs_p95_deg": float(np.quantile(abs(q_lead[mask]), .95)),
                "still_adding_lead_despite_moving_toward_target_fraction": {
                    name: float(((u[mask] * q_lead[mask] > 0) & (abs(u[mask]) >= 2.)
                                 & (q_lead[mask] * error[mask] > 0) & (abs(q_lead[mask]) >= .1)).mean())
                    for name, u in predicted.items()},
            }
        report["groups"][f"{a:g}to{b:g}"] = detail
    (OUT / "replay_actions.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("reproduced", len(windows), "real actions, max delta", max_delta, flush=True)


if __name__ == "__main__":
    main()
