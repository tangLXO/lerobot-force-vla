"""Matched MLP ablation at fixed budget, conducted without using D development decisions for fitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import revision, save_json
from fv04_blind_train import run_check, training_material
from fv04_ip_diagnosis import trace_inputs
from fv04_regrasp_report import emit
from fv04_train import action_metrics, flat, tensor_hash

from lerobot.force_student.fv04 import RELATIVE, FeedbackNet, Scales
from lerobot.force_student.pilot_data import sha256_file

FORMS = ("MLP-Current", "MLP-Delta", "MLP-NoDiff", "MLP-Summary", "MLP-HistoryNoDiff", "MLP-History")
SEEDS = (42, 43, 44, 45, 46)


def fit(root, base, blind):
    x, y, t, _ = training_material(root)
    manifest = json.loads((blind / "blind.json").read_bytes())
    hx, hy = tensor_hash(torch.from_numpy(x)), tensor_hash(torch.from_numpy(y))
    if hx != manifest["x"] or hy != manifest["y"]:
        raise ValueError("Different initial source")
    base.mkdir(exist_ok=True)
    for seed in SEEDS:
        dest = base / f"s{seed}"
        dest.mkdir(exist_ok=True)
        records = []
        for name in FORMS:
            if (base / "pause").exists():
                print("Paused after the last complete fixed-budget model")
                return
            entry = dest / (name + ".json")
            file = dest / (name + ".pt")
            if entry.exists():
                info = json.loads(entry.read_bytes())
                if (
                    info["x"] != hx
                    or info["y"] != hy
                    or info["code"] != revision()
                    or sha256_file(file) != info["run"]["sha256"]
                ):
                    raise ValueError("Changed fixed-budget entry")
                r = info["run"]
            else:
                if seed == 42 and name in ("MLP-Current", "MLP-Summary", "MLP-History"):
                    r = next(run for run in manifest["models"] if run["method"] == name)
                    with file.open("xb") as f:
                        f.write((blind / (name + ".pt")).read_bytes())
                    if sha256_file(file) != r["sha256"]:
                        raise ValueError("Unverified original")
                else:
                    r = run_check(x, y, t, name, dest, seed=seed)
                save_json(entry, {"code": revision(), "x": hx, "y": hy, "seed": seed, "run": r})
            records.append(r)
            print(name, seed, r["updates"], r["curve"][-1]["train_mae_deg"], flush=True)
        if (
            len({r["initial"] for r in records}) != 1
            or len({tuple(u["order_sha256"] for u in r["curve"]) for r in records}) != 1
        ):
            raise ValueError("Not a paired ablation")


def review(root, tables, base, out, dev):
    x, t, registry = trace_inputs(root, tables, dev)
    include = t.source.eq("D") & t.split.eq("train") & t.eligible
    xfit = x[include.to_numpy()]
    yfit = t.loc[include, "delta_deg"].to_numpy(dtype="f4")
    fingerprint = [tensor_hash(torch.from_numpy(z)) for z in (xfit, yfit)]
    scales = Scales.fit(xfit, yfit, normalization=RELATIVE)
    catalog = []
    rows = []
    for seed in SEEDS:
        home = base / f"s{seed}"
        for name in FORMS:
            entry = json.loads((home / (name + ".json")).read_bytes())
            r = entry["run"]
            file = home / (name + ".pt")
            if (
                r["method"] != name
                or entry["seed"] != seed
                or [entry["x"], entry["y"]] != fingerprint
                or sha256_file(file) != r["sha256"]
            ):
                raise ValueError("Invalid provenance")
            p = torch.load(file, weights_only=True, map_location="cpu")
            model = FeedbackNet(name, scales, normalization=RELATIVE)
            model.load_state_dict(p["model"])
            model.eval()
            if (
                tensor_hash(flat(model)) != r["tensor_hash"]
                or p["config"]["seed"] != seed
                or not p["fit_only"]
            ):
                raise ValueError("Unverified weights")
            key = {"seed": seed, "model": name}
            pred = model.predict(x)
            np.testing.assert_allclose(
                np.abs(pred[include.to_numpy()] - yfit).mean(),
                r["curve"][-1]["train_mae_deg"],
                atol=1e-6,
                rtol=0,
            )
            catalog.append(
                {
                    **key,
                    "initial": r["initial"],
                    "sha256": r["sha256"],
                    "parameters": sum(z.numel() for z in model.parameters()),
                    "training_mae_deg": r["curve"][-1]["train_mae_deg"],
                    "updates": r["updates"],
                    "seconds": r["seconds"],
                    "code": entry["code"],
                }
            )
            for (source, split, valid, station), idx in t.groupby(
                ["source", "split", "eligible", "station"]
            ).indices.items():
                y = t.delta_deg.to_numpy()[idx] if source == "D" else t.demo.to_numpy()[idx]
                worst = idx[np.argmax(y)]
                rows.append(
                    {
                        **key,
                        "station": station,
                        "family": source,
                        "split": split,
                        "eligible": valid,
                        "slot": t.at[worst, "slot"],
                        "target_N": t.at[worst, "target_N"],
                        "pulse_query_deg": pred[worst],
                        "reference_deg": float(max(y)),
                        "pulse_error_deg": abs(pred[worst] - max(y)),
                        **action_metrics(y, pred[idx]),
                    }
                )
    out.mkdir(parents=True, exist_ok=False)
    r = pd.DataFrame(rows)
    emit(pd.DataFrame(catalog), out / "models.csv")
    emit(r, out / "motions.csv")
    keys = ["family", "split", "eligible", "model"]
    grouped = r.groupby([*keys, "seed"], as_index=False).agg(
        motions=("station", "size"),
        mae=("mae_deg", "mean"),
        nontrivial=("mae_above001_deg", "mean"),
        direction=("sign_above001", "mean"),
    )
    emit(grouped, out / "per_seed.csv")
    emit(
        grouped.groupby(keys, as_index=False).agg(
            mae=("mae", "mean"),
            min_mae=("mae", "min"),
            max_mae=("mae", "max"),
            nontrivial=("nontrivial", "mean"),
            direction=("direction", "mean"),
        ),
        out / "means.csv",
    )
    pulses = r[r.station.isin(["D03", "V13"])]
    emit(
        pulses.groupby(["station", "model"], as_index=False).agg(
            reference=("reference_deg", "first"),
            prediction=("pulse_query_deg", "mean"),
            min_prediction=("pulse_query_deg", "min"),
            max_prediction=("pulse_query_deg", "max"),
            error=("pulse_error_deg", "mean"),
            mae=("mae_deg", "mean"),
        ),
        out / "large_corrections.csv",
    )
    save_json(
        out / "manifest.json",
        {
            "code": revision(),
            "sources": registry,
            "training_sha256": fingerprint,
            "dev": dev,
            "sha256": {f.name: sha256_file(f) for f in out.glob("*.csv")},
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("fit", "review"))
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--tables", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--dev", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.mode == "fit":
        fit(a.root, a.base, a.root / "teacher-blind")
    else:
        if not a.tables or not a.out:
            p.error("Provide source table and output path")
        review(a.root, a.tables, a.base, a.out, a.dev)
