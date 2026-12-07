"""Fit the same two I-P terms with only one causal model observation at inference."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from evaluate import BASE, FOLDERS, OUT, load_holdout
from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.data import _encode, _raw_samples
from lerobot.force_student.prepare import _episode_inputs
from teacher_identifiability import feedback_features


def native_features(obs):
    if obs is None:
        return None
    h = obs.history
    dt = float(obs.state[4])
    valid = h[:, 4] == 1
    old = np.flatnonzero(valid & (h[:, 3] >= dt))
    if not len(old):
        return None
    latest = np.flatnonzero(valid)[-1]
    current = h[latest, :2].mean(dtype=np.float64)
    previous = h[old[-1], :2].mean(dtype=np.float64)
    return (float(obs.state[1]), float((current - previous) / dt))


def train():
    cfg = RLConfig.load(BASE / "config.json")
    with (BASE / "predictions.csv").open(encoding="utf-8", newline="") as source:
        y_by_key = {
            (r["episode_uid"], int(r["tick_id"])): float(r["submitted_speed_deg_s"])
            for r in csv.DictReader(source)
            if r["split"] == "train" and r["supervised"] == "1"
        }
    native, exact, labels = [], [], []
    counts = Counter()
    per_episode = {}
    for ep in json.loads((BASE / "data_report.json").read_bytes())["episodes"]:
        root, uid = Path(ep["root"]), ep["episode_uid"]
        _, rows, frames = _episode_inputs(root, uid)
        lookup = {r["tick_id"]: r for r in rows}
        ticks, _ = _encode(rows, frames, _raw_samples(root, uid), cfg.observation, cfg.action)
        n_used = n_missing = 0
        for tick in ticks:
            key = uid, tick.tick_id
            if key not in y_by_key:
                continue
            counts["requested"] += 1
            features = native_features(tick.observation)
            if features is None:
                n_missing += 1
                continue
            r = lookup[tick.tick_id]
            assert np.isclose(tick.submitted_speed_deg_s, y_by_key[key])
            native.append(features)
            # Logged previous row is used only for a separate, fair, same-label exact reference.
            exact.append(feedback_features(r, lookup[r["prev_successful_tick_id"]]))
            labels.append(y_by_key[key])
            n_used += 1
        counts["missing_history"] += n_missing
        per_episode[uid] = {"used": n_used, "missing_history": n_missing}
    X, E, y = np.array(native), np.array(exact), np.array(labels)
    assert counts["requested"] == len(y_by_key) == 9584 and len(y) + counts["missing_history"] == len(
        y_by_key
    )
    cn, _, rank_n, _ = np.linalg.lstsq(X, y, rcond=None)
    ce, _, rank_e, _ = np.linalg.lstsq(E, y, rcond=None)
    assert rank_e == rank_n == 2
    return cn, {
        "labels": dict(counts),
        "usable": len(y),
        "per_episode": per_episode,
        "gains_native": cn.tolist(),
        "gains_exact_matched_labels": ce.tolist(),
        "native_train_mae_deg_s": float(abs(X @ cn - y).mean()),
        "exact_train_matched_mae_deg_s": float(abs(E @ ce - y).mean()),
        "native_vs_logged_force_rate_abs_delta_N_s": {
            "mean": float(np.abs(X[:, 1] - E[:, 1]).mean()),
            "p95": float(np.quantile(np.abs(X[:, 1] - E[:, 1]), 0.95)),
        },
    }


def validate(folder, change, gains, exact):
    meta, ticks = load_holdout(folder, change=change)
    times = np.array([(tick.anchor_ns - meta["switch_anchor_ns"]) * 1e-9 for tick in ticks])
    predictions = np.array(
        [np.nan if (f := native_features(tick.observation)) is None else np.dot(f, gains) for tick in ticks]
    )
    speeds = np.array([tick.submitted_speed_deg_s for tick in ticks])
    error = predictions - speeds
    good = np.isfinite(predictions)
    intervals = {}
    for name, mask in [("first_second", times < 1), ("last_second", times > times[-1] - 1)]:
        use = mask & good
        intervals[name] = {
            "requested": int(mask.sum()),
            "missing_history": int((mask & ~good).sum()),
            "mae_deg_s": float(np.abs(error[use]).mean()) if np.any(use) else None,
        }
    return {
        "ticks": len(ticks),
        "missing_history": int((~good).sum()),
        "encoder_excluded": meta["excluded_ticks"],
        "switch_ip_deg_s": float(speeds[0]),
        "switch_native_deg_s": float(predictions[0]) if good[0] else None,
        "native": intervals,
        "exact_logged_reference": exact["runs"][meta["run_uid"]][f"{change[0]:g}->{change[1]:g}"],
        "controller_raw_latest_sequence_delta_range": meta["encoder_raw_minus_ip_latest_sequence_range"],
    }


if __name__ == "__main__":
    gains, training = train()
    exact = json.loads((OUT / "teacher_identifiability.json").read_bytes())
    report = {
        "scope": "Fit using six original training episodes only. Inference reads only one causal native history (valid left/right forces and ages), state.error and state.dt: use the latest valid sample now and the latest valid sample with age >= dt. No interpolation, fallback, clipping or previous decision needed for native inference. Exact comparator alone uses the previous successful decision.",
        "train": training,
        "events": {},
    }
    for folder, change in [
        (FOLDERS[0], (5, 3)),
        (FOLDERS[1], (3, 7)),
        (FOLDERS[1], (7, 10)),
        (FOLDERS[1], (10, 1)),
    ]:
        report["events"][f"{change[0]}->{change[1]}"] = validate(folder, change, gains, exact)
    (OUT / "native_identifiability.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
