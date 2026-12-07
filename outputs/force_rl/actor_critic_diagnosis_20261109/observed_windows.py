"""Counterfactual action-only comparison on verified, unchanged real force windows."""
import json
from collections import Counter
from dataclasses import replace

import numpy as np
import torch

from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "reward_stability_20261109"))
from trace_audit import RUN as PRIOR, verified

RUN = OUT.parent / "hardware_full_steps_20261109_114700/f88e171229a3473c88ceafb5d1cda95b/run"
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
        if info.get("stage") not in {"evaluate_sac", "evaluate_ip"} or row.get("send_status") != "submitted":
            continue
        if previous is None or (previous["rl"]["stage"], previous["rl"]["evaluation_index"]) != (info["stage"], info["evaluation_index"]):
            preceding_target = previous["force_target_effective_N"] if previous and previous["rl"]["stage"] == info["stage"] else 5.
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



