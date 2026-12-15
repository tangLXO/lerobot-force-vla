"""Matched real checkpoint proposals under the same eight readback ages/receipt rules. Fake devices only."""

from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch
from fv04_bench import ROOT, revision, save_json
from fv04_evaluate import checkpoint
from fv04_owner import exercise

from lerobot.force_student.fv04 import METHODS
from lerobot.force_student.pilot_data import sha256_file

AGES = (0.5, 3.0, 5.5, 8.0, 10.5, 13.0, 15.5, 18.0)


def test_model(spec):
    root, out, group, source, method, seed = spec
    torch.set_num_threads(1)
    path, digest = checkpoint(root / group / source, f"{method}_s{seed}", "best")
    rows = []
    for age in AGES:
        directory = out / group / f"s{seed}" / f"age_{age:g}"
        v = exercise(root, directory, method, path, "normal", position_age_ms=age)
        folder = directory / method / "normal"
        s = v["score"]
        if (
            v["identity"]["sha256"] != digest
            or not v["software_only"]
            or not v["shutdown"]["transport_closed"]
            or s["evidence_errors"]
            or not 0 <= s["accepted"] <= v["input_agreement"]
        ):
            raise ValueError("Owner provenance missing " + str(folder))
        frames = [json.loads(line) for line in (folder / "control.jsonl").read_bytes().splitlines()]
        predictions = [
            c["student_prediction"]["delta_close_deg"] for c in frames if c.get("student_prediction")
        ]
        if len(predictions) != v["input_agreement"]:
            raise ValueError("Unvalidated observation")
        rows.append(
            {
                "group": group,
                "source": source,
                "train_seed": seed,
                "method": method,
                "age_ms": age,
                "revision": v["revision"],
                "weight": digest,
                "run_uid": v["identity"]["evidence"]["run_uid"],
                "status": s["status"],
                "complete": s["complete"],
                "submitted": s["accepted"],
                "checked": len(predictions),
                "max_delta_deg": max(map(abs, predictions), default=None),
                "first_submit_ns": s["first_submit_ns"],
                "build_ms": s["build_ms"],
                "coverage": s["primary"]["coverage"],
                "band": s["primary"]["in_band"],
                "observed_mae_N": s["diagnostic"]["observed_mae_N"],
                "reason": "|".join(map(str, s["failures"])),
                "path": folder.relative_to(root).as_posix(),
                "control_sha256": v["control_sha256"],
                "raw_sha256": v["raw_sha256"],
                "receipt": sha256_file(folder / "result.json"),
            }
        )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    p.add_argument("--source", required=True, choices=["archive", "workspace", "sim"])
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    out = args.root / ("matrix_v2_" + args.source)
    out.mkdir(parents=True, exist_ok=False)
    jobs = itertools.product([args.root], [out], ["shared", "relative"], [args.source], METHODS, [42, 43, 44])
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        df = pd.DataFrame([r for chunk in pool.map(test_model, jobs) for r in chunk])
    if len(df) != 240 or df.run_uid.duplicated().any():
        raise ValueError("Incomplete sweep")
    df.to_csv(out / "measurements.csv", index=False)
    save_json(
        out / "index.json",
        {
            "revision": revision(),
            "sha256": sha256_file(out / "measurements.csv"),
            "attempts": len(df),
            "inputs": int(df.checked.sum()),
            "complete": int(df.complete.sum()),
        },
    )
    print(df.groupby(["group", "method"])[["complete", "band", "coverage"]].mean())


if __name__ == "__main__":
    main()
