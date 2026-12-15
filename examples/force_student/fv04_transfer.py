"""Use frozen policies on historical physical inputs. Counterfactual suggestions are not real actions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import ROOT, revision, save_json
from fv04_evaluate import checkpoint

from lerobot.force_student.fv04 import METHODS, TARGET, features, load_policy
from lerobot.force_student.fv04_online import History, successful_write, valid_observation
from lerobot.force_student.pilot_data import sha256_file


def events(folder):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    # Preserve verified prefixes of failed attempts. Such a prefix is never marked as complete.
    if manifest["metadata"]["backend"] != "b601":
        raise ValueError("Expected a physical bench log")
    for name in ("control.jsonl", "raw_force.jsonl"):
        if sha256_file(folder / name) != manifest["files"][name]["sha256"]:
            raise ValueError("Corrupt physical source")
    rows = [json.loads(s) for s in (folder / "control.jsonl").read_bytes().splitlines()]
    samples = [json.loads(s) for s in (folder / "raw_force.jsonl").read_bytes().splitlines()]
    if any(r["run_uid"] != manifest["run_uid"] for r in rows + samples):
        raise ValueError("Input run mismatch")
    raw = [
        (
            v["sequence"],
            v["timestamp_ns"],
            v["arrival_timestamp_ns"],
            v["values"]["left.normal_force"],
            v["values"]["right.normal_force"],
        )
        for v in samples
        if v["is_valid"]
    ]
    return rows, raw, manifest


def prepare(folder):
    rows, raw, m = events(folder)
    hist = History()
    xs = []
    metadata = []
    for r in rows:
        if r.get("phase") != "FORCE_TRACK" or successful_write(r) is None or not valid_observation(r):
            hist = History()
            continue
        hist.observe(r)
        if hist.commands:
            t = r["decision_anchor_ns"]
            x = features(hist.batch(r, [a for a in raw if t - 200_000_000 < a[1] <= t and a[2] <= t]))[0]
            xs.append(x)
            metadata.append(
                {
                    "run": folder.parent.name,
                    "complete_log": m["complete"],
                    "tick_id": r["tick_id"],
                    "force_N": r["force_mean_N"],
                    "actual_target_N": r["force_target_effective_N"],
                    "measured_angle_deg": r["q_measured_deg"],
                    "actual_delta_deg": r["close_sign"] * (r["q_sent_deg"] - r["q_prev_sent_deg"]),
                    "source": r["gripper_action_source"],
                    "dt_s": r["dt_control_s"],
                    "lead_deg": x[3],
                    "age_ms": x[6] * 1000,
                    "real_control_sha256": m["files"]["control.jsonl"]["sha256"],
                    "real_raw_sha256": m["files"]["raw_force.jsonl"]["sha256"],
                }
            )
        hist.commit(r)
    return np.stack(xs), pd.DataFrame(metadata)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--field", type=Path, required=True)
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    paths = sorted(args.field.glob("block01/runs/B1-G*/trace")) + sorted(
        args.field.glob("runs/probe_*/stream")
    )
    if len(paths) != 7:
        raise ValueError("Expected all seven prior logs")
    parts = [prepare(folder) for folder in paths]
    x = np.vstack([part[0] for part in parts])
    info = pd.concat([part[1] for part in parts], ignore_index=True)
    tables = []
    for method in METHODS:
        group = "main" if method in ("MLP-Current", "MLP-Summary") else "shared"
        path, sha = checkpoint(args.root / group / "pilot", method + "_s42", "best")
        model, _, _ = load_policy(path)
        for target in (None, 1.83, 2.0, 3.0, 5.0):
            z = x.copy()
            if target is not None:
                z[:, TARGET] = target
                z[:, TARGET + 1] = target - info.force_N.to_numpy()
            prediction = model.predict(z)
            error = z[:, TARGET + 1]
            regime = np.select([error < -0.04, error > 0.04], ["high", "low"], default="in_band")
            tables.append(
                info.assign(
                    method=method,
                    weight=sha,
                    intervention="observed" if target is None else f"offline_{target:.2f}",
                    estimate_N=z[:, TARGET],
                    state=regime,
                    proposal_deg=prediction,
                    close=prediction > 0,
                    above_speed=abs(prediction) > info.dt_s * 0.5,
                )
            )
    d = pd.concat(tables, ignore_index=True)
    d.to_parquet(args.output / "predictions.parquet", index=False, compression="zstd")
    fields = ["intervention", "run", "complete_log", "method", "state"]
    small = d.groupby(fields, as_index=False).agg(
        rows=("tick_id", "size"),
        median_force_N=("force_N", "median"),
        median_observed_delta_deg=("actual_delta_deg", "median"),
        median_proposed_deg=("proposal_deg", "median"),
        mean_proposed_deg=("proposal_deg", "mean"),
        closing=("close", "sum"),
        speed_limited=("above_speed", "sum"),
    )
    small.to_csv(args.output / "summary.csv", index=False)
    observed = d[(d.method == "MLP-Summary") & (d.intervention == "observed")]
    print(
        observed.groupby(["run", "state"])
        .agg(
            n=("close", "size"),
            close=("close", "sum"),
            median=("proposal_deg", "median"),
            limited=("above_speed", "sum"),
        )
        .to_string(),
        flush=True,
    )
    save_json(
        args.output / "receipt.json",
        {
            "revision": revision(),
            "eligible_rows": len(info),
            "groups": len(parts),
            "real_commands_sent": 0,
            "predictions": sha256_file(args.output / "predictions.parquet"),
            "summary": sha256_file(args.output / "summary.csv"),
        },
    )


if __name__ == "__main__":
    main()
