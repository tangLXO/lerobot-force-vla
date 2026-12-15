"""Counterfactual feature diagnostic at fixed recorded inputs. No command path or controller re-fit."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import ROOT, revision, save_json
from fv04_data import load_cache
from fv04_evaluate import checkpoint
from fv04_limits import replay_inputs
from fv04_observed import read
from fv04_station_study import teacher_proposal
from fv04_transfer import events

from lerobot.force_student.fv04 import COLUMNS, load_policy
from lerobot.force_student.pilot_data import sha256_file


def probe(root, out):
    torch.set_num_threads(1)
    x, _, meta, m = load_cache(root / "data/pilot")
    mask = meta.split.eq("train") & meta.target_N.eq(5) & meta.object_id.eq("bottle")
    train = x[mask.to_numpy()]
    reference = np.median(train, axis=0)
    path, weight = checkpoint(root / "main/pilot", "MLP-Summary_s42", "best")
    net, _, origin = load_policy(path)
    if origin["fingerprint"] != m["fingerprint"]:
        raise ValueError("Not the recorded policy data")
    p = root / "field/20261215-bottle-body-04/physical-01"
    e = read(p / "execution.json")
    rows, raw, _ = events(p / "trace")
    if (
        not e["window_pass"]
        or weight != e["identity"]["sha256"]
        or any(sha256_file(p / "trace" / k) != h for k, h in e["stream_sha256"].items())
    ):
        raise ValueError("Missing full scored handover")
    first = e["score"]["primary"]["start_ns"]
    fb = [r for r in rows if r.get("feedback_stage") == "force_feedback" and r["send_status"] == "submitted"]
    reset = next(r for r in rows if r.get("feedback_stage") == "reset")
    ip = teacher_proposal(fb, reset)
    f = np.array([v["force_mean_N"] for v in fb])
    ts = np.array([v["decision_anchor_ns"] - first for v in fb])
    z = replay_inputs(rows, raw)
    pred = net.predict(z)
    np.testing.assert_allclose(pred, [v["delta_student_deg"] for v in fb], atol=4e-6, rtol=0)
    idx = COLUMNS.index("position_age_s")
    header = {
        "revision": revision(),
        "reference_rows": len(train),
        "train_restriction": "pilot train, bottle 5N",
        "n": len(pred),
        "observed_receipt_sha256": sha256_file(p / "execution.json"),
        "weight": weight,
        "meaning": "One feature intervention at a time, with the physical inputs fixed. Never a corrected timestamp.",
        "origin_position_age_ms": float(1000 * np.median(train[:, idx].astype(float))),
        "current_position_age_ms": float(1000 * np.median(z[:, idx].astype(float))),
        "lower_than_train_min": int((z[:, idx] < train[:, idx].min()).sum()),
        "additional_robot_commands": 0,
    }
    records = []
    for key, cols, age in [
        ("observed", [], None),
        ("dt", [4], None),
        ("force_age", [5], None),
        ("position_age", [6], None),
        ("command_age", [7], None),
        ("all_time", [4, 5, 6, 7], None),
        *[("age_grid", [6], v) for v in (0.05, 0.5, 1.0, 3.0, 5.0, 7.5, 10.0, 12.5, 14.95, 16.0, 18.0)],
    ]:
        data = z.copy()
        if cols:
            data[:, cols] = reference[cols] if age is None else age * 0.001
        y = net.predict(data)
        for name, take in [
            ("all", ts >= 0),
            ("initial", ts < 600_000_000),
            ("above_target", f > 5.0),
            ("above_band", f > 5.25),
            ("after_settle", ts >= e["score"]["primary"]["settled_ns"] - first),
        ]:
            delta = y[take] - ip[take]
            records.append(
                {
                    "row": key,
                    "phase": name,
                    "n": int(take.sum()),
                    "imposed_position_ms": age,
                    "bias_vs_A_deg": float(delta.mean()),
                    "mae_vs_A_deg": float(abs(delta).mean()),
                    "bias_vs_original_deg": float((y[take] - pred[take]).mean()),
                    "peak_abs_deg": float(abs(y[take]).max()),
                    "positive": int((y[take] > 0).sum()),
                    "negative": int((y[take] < 0).sum()),
                }
            )
    table = pd.DataFrame(records)
    table.to_csv(out / "station_age_sensitivity.csv", index=False, lineterminator="\n")
    save_json(out / "station_age.json", header)
    return header


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    print(probe(args.root, args.out))
