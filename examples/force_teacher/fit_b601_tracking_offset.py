"""Estimate a constant command minus measured position on the eight existing training runs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def estimate(runs):
    per_trial, ids = [], {}
    with (runs / "pi0-b601-history-learning-20261201/annotations.csv").open(encoding="utf-8-sig") as fp:
        annotations = list(csv.DictReader(fp))
    for a in annotations:
        if a["split"] != "train":
            continue
        path = runs.parent / "data/b601_demos" / a["root"] / "teacher" / a["episode_uid"] / "frames.jsonl"
        blob = path.read_bytes()
        frames = [json.loads(line) for line in blob.splitlines()]
        gap = np.array([f["action_deg"][:6] for f in frames]) - np.array([f["state_deg"][:6] for f in frames])
        ids[a["run_uid"]] = {"count": len(gap), "sha256": hashlib.sha256(blob).hexdigest()}
        per_trial.append(gap)
    if len(ids) != 8:
        raise ValueError("Locked B601 training partition must contain eight runs")
    gaps = np.concatenate(per_trial)
    bias = np.median(gaps, axis=0)
    return {
        "train": ids,
        "rows": len(gaps),
        "command_minus_measured_deg": bias.tolist(),
        "training_max_detrended_absolute_error_deg": float(abs(gaps - bias).max()),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=Path.home() / "work/force-vla/runs")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(estimate(args.runs), indent=2), encoding="utf8")
