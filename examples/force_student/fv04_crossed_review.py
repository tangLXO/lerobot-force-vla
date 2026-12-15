"""Compare action predictions under prespecified crossed demonstration assignments, offline only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import revision, save_json
from fv04_crossed import BASE, DEV, PROTOCOL, SEEDS, STUDENTS, original, task_dir, tasks, validate_registry
from fv04_regrasp_report import emit
from fv04_train import action_metrics

from lerobot.force_student.fv04 import RELATIVE, Scales, load_policy
from lerobot.force_student.pilot_data import sha256_file

EPOCHS = ("budget", "best", "last")
FIT = "7987317f5a7c4511479d6fd8c3d8637dc11a0474"
KEYS = ["method", "seed", "checkpoint"]
UNIT = ["window_set", "exposure", *KEYS, "phase"]
SCORES = [
    "mae_deg",
    "mae_above001_deg",
    "sign_above001",
    "signed_bias_deg",
    "magnitude_bias_deg",
    "pred_abs_deg",
    "label_abs_deg",
]
CONTRASTS = {
    "history_minus_summary": ("MLP-History", "MLP-Summary"),
    "late_minus_early": ("GRU-Late", "GRU-Early"),
    "current_minus_summary": ("MLP-Current", "MLP-Summary"),
    "delta_minus_summary": ("MLP-Delta", "MLP-Summary"),
}


def load(file):
    return json.loads(file.read_bytes())


def exposure(combo, cell):
    if combo[int(cell[1]) - 2] == cell[0]:
        return "familiar"
    if cell[0] in combo:
        return "crossed"
    return "other_bottle"


def views(key):
    if key == "AB":
        return ("first", "last")
    return ("last",) if key.endswith("-last") else ("first",)


def visit_rows(meta, y, pred, block, name, fit_info):
    rows = []
    for station, idx in meta.groupby("station").indices.items():
        f = meta.iloc[idx]
        cell = f.slot.iat[0] + str(int(f.target_N.iat[0]))
        kind = exposure(fit_info["combo"], cell)
        if (
            station not in DEV[cell]
            or (station in fit_info["validation"]) != (kind == "familiar")
            or (station in fit_info["holdout"]) != (kind != "familiar")
            or station in fit_info["train"]
        ):
            raise ValueError("Exposure mismatch")
        for phase in ("ALL", "loading", "stable_hold"):
            ids = idx if phase == "ALL" else idx[f.phase.eq(phase).to_numpy()]
            scores = action_metrics(y[ids], pred[ids])
            if not len(ids) or not scores["above001"]:
                raise ValueError("Missing test data")
            rows.append(
                {
                    **block,
                    "checkpoint": name,
                    "station": station,
                    "cell": cell,
                    "exposure": kind,
                    "phase": phase,
                    **scores,
                    "max_abs_deg": float(np.max(abs(pred[ids] - y[ids]))),
                    "max_prediction_deg": float(np.max(abs(pred[ids]))),
                }
            )
    return rows


def verify(path, info, meta, method, seed):
    run = load(path / "run.json")
    summary = load(path / "summary.json")
    check = load(path / "reload.json")
    curve = load(path / "curve.json")
    cfg = run["config"]
    roster = info["scope"]
    if (
        summary["fingerprint"] != info["fingerprint"]
        or run["fingerprint"] != info["fingerprint"]
        or run["versions"] != [FIT]
        or check["reload_version"] != FIT
        or check["versions"] != [FIT]
        or (cfg["seed"], cfg["method"], cfg["batch"], cfg["sampling"], cfg["normalization"])
        != (seed, method, 128, "shuffle", RELATIVE)
        or summary["budget"]["updates"] != 700
        or summary["budget"]["epoch"] != 100
        or set(run["training_uids"]) != set(meta.loc[meta.station.isin(roster["train"]), "grasp_uid"])
        or set(run["dev_uids"]) != set(meta.loc[meta.station.isin(roster["validation"]), "grasp_uid"])
        or summary["stop"] != "plateau_after_reduction"
        or summary["last"]["epoch"] < summary["reduced_at"] + 25
        or not all(q["updates"] == 7 * q["epoch"] and q["changed_parameters"] > 0 for q in curve)
        or min(q["dev_grasp_mae_deg"] for q in curve) != summary["best"]["dev_grasp_mae_deg"]
    ):
        raise ValueError(f"Unregistered model {path.name}")
    return run, summary, curve, check


def score_models(data, dest, reg):
    x, y, meta, _ = original(data)
    dev = meta.split.eq("dev")
    test = meta[dev].reset_index(drop=True)
    rows = []
    fits = []
    curves = []
    for key, method, seed in tasks(reg):
        path = task_dir(dest, key, method, seed)
        info = reg["sets"][key]
        run, summary, curve, check = verify(path, info, meta, method, seed)
        block = {"block": key, "method": method, "seed": seed}
        train = meta.station.isin(info["scope"]["train"]).to_numpy()
        scale = Scales.fit(x[train], y[train], normalization=RELATIVE)
        for record in curve:
            curves.append({**block, **{k: v for k, v in record.items() if k != "key"}})
        fit_row = {
            **block,
            **{
                k: run[k]
                for k in (
                    "fingerprint",
                    "initial_sha256",
                    "engine",
                    "parameters",
                    "training_rows",
                    "dev_rows",
                )
            },
            "lr_reduced_at": summary["reduced_at"],
            "seconds": summary["seconds"],
            "stop": summary["stop"],
            "fit": run["versions"][0],
            "reload": check["reload_version"],
            "model_folder": path.relative_to(dest).as_posix(),
            "curve_sha256": sha256_file(path / "curve.json"),
        }
        for name in EPOCHS:
            w = path / (name + ".pt")
            a = summary[name]
            reload_check = check["checkpoints"][name]
            if (
                sha256_file(w) != a["sha256"]
                or a["sha256"] != reload_check["sha256"]
                or reload_check["rows"] != run["dev_rows"]
                or reload_check["max_abs_deg"] != 0.0
            ):
                raise ValueError("Checkpoint identity changed")
            net, contract, origin = load_policy(w)
            # Verify the normalization as a function of this fold's exact training subset.
            if (
                not torch.equal(scale.mean, net.mean)
                or not torch.equal(scale.std, net.std)
                or net.offset.item() != np.float32(scale.offset)
                or net.scale.item() != np.float32(scale.scale)
                or origin["fingerprint"] != run["fingerprint"]
                or net.method != method
                or contract.action_unit != "delta_deg_per_decision"
            ):
                raise ValueError("Unexpected normalization or checkpoint provenance")
            pred = net.predict(x[dev])
            if not np.isfinite(pred).all():
                raise ValueError("Nonfinite response")
            records = visit_rows(test, y[dev], pred, block, name, info["scope"])
            val = [r["mae_deg"] for r in records if r["phase"] == "ALL" and r["exposure"] == "familiar"]
            # The full inspection batch may use a different BLAS reduction order.
            if abs(np.mean(val) - a["dev_grasp_mae_deg"]) > 1e-6:
                raise ValueError("Validation disagrees with model selection")
            rows.extend(records)
            for field in (
                "epoch",
                "updates",
                "train_mae_deg",
                "dev_grasp_mae_deg",
                "change_l2",
                "changed_parameters",
                "sha256",
            ):
                fit_row[f"{name}_{field}"] = a[field]
            fit_row[f"{name}_reload_max_abs_deg"] = reload_check["max_abs_deg"]
        fits.append(fit_row)
    runs = pd.DataFrame(fits)
    learning = pd.DataFrame(curves)
    inputs = pd.DataFrame(rows)
    if (
        len(runs) != 210
        or len(inputs) != 210 * 3 * 5 * 3
        or learning.groupby(["block", "seed", "epoch"]).order_sha256.nunique().max() != 1
        or runs.groupby(["seed", runs.method.str.startswith("GRU")]).initial_sha256.nunique().max() != 1
    ):
        raise ValueError("Incomplete or unpaired run")
    return runs, learning, inputs


def paired_panel(frame):
    """Average repeated visits, then assignments within each cell, then the three held conditions."""
    by_assignment = frame.groupby(["block", "cell", "exposure", *KEYS, "phase"], as_index=False).agg(
        **{s: (s, "mean") for s in SCORES},
        maximum_deg=("max_abs_deg", "max"),
        peak_deg=("max_prediction_deg", "max"),
        visits=("station", "size"),
        rows=("rows", "sum"),
    )
    by_assignment["window_set"] = by_assignment.block.map(views)
    rows = by_assignment.explode("window_set")
    cells = rows.groupby([*UNIT, "cell"], as_index=False).agg(
        **{s: (s, "mean") for s in SCORES},
        maximum_deg=("maximum_deg", "max"),
        peak_deg=("peak_deg", "max"),
        fits=("block", "size"),
    )
    if not (cells.fits == np.where(cells.exposure.eq("familiar"), 2, 1)).all():
        raise ValueError("Incomplete factorial comparison")
    seeds = cells.groupby(UNIT, as_index=False).agg(
        **{s: (s, "mean") for s in SCORES},
        maximum_deg=("maximum_deg", "max"),
        peak_deg=("peak_deg", "max"),
        cells=("cell", "nunique"),
    )
    if not seeds.cells.eq(3).all() or len(seeds) != 2 * 3 * len(STUDENTS) * len(SEEDS) * len(EPOCHS) * 3:
        raise ValueError("Unexpected condition weighting")
    index = [k for k in UNIT if k not in ("seed",)]
    agg = seeds.groupby(index, as_index=False).agg(
        **{s: (s, "mean") for s in SCORES},
        maximum_deg=("maximum_deg", "max"),
        peak_deg=("peak_deg", "max"),
        minimum_seed=("mae_deg", "min"),
        maximum_seed=("mae_deg", "max"),
        seeds=("seed", "size"),
    )
    contrasts = []
    for data, group in ((seeds.assign(cell="equal_cells"), "summary"), (cells, "separate_cells")):
        p = data.pivot(
            index=[k for k in UNIT if k != "method"] + ["cell"], columns="method", values="mae_deg"
        )
        for name, (a, b) in CONTRASTS.items():
            contrasts.append(
                (p[a] - p[b]).rename("difference_deg").reset_index().assign(contrast=name, scope=group)
            )
    diff = pd.concat(contrasts, ignore_index=True)
    result = diff.groupby(
        ["scope", "window_set", "checkpoint", "phase", "cell", "exposure", "contrast"], as_index=False
    ).agg(
        mean_deg=("difference_deg", "mean"),
        min_deg=("difference_deg", "min"),
        max_deg=("difference_deg", "max"),
        negative=("difference_deg", lambda x: int((x < 0).sum())),
        seeds=("seed", "nunique"),
    )
    if not result.seeds.eq(5).all():
        raise ValueError("Missing pair")
    return {
        "assignment": by_assignment,
        "cells": cells,
        "seeds": seeds,
        "levels": agg,
        "differences": diff,
        "paired": result,
    }


def inspect(data, dest, out):
    torch.set_num_threads(1)
    reg = validate_registry(data, dest)
    if reg["code"] != FIT:
        raise ValueError("Changed preparation")
    runs, learning, rows = score_models(data, dest, reg)
    tables = {"runs": runs, "learning": learning, "visits": rows, **paired_panel(rows)}
    out.mkdir(exist_ok=False, parents=True)
    for name, d in tables.items():
        emit(d, out / (name + ".csv"))
    print(
        tables["levels"]
        .query("window_set=='first' and checkpoint=='budget' and phase=='ALL'")
        .pivot(index="method", columns="exposure", values="mae_deg")
        .to_string()
    )
    save_json(
        out / "verification.json",
        {
            "registered": PROTOCOL,
            "fit": FIT,
            "review": revision(),
            "full_ledger": BASE,
            "registry": sha256_file(dest / "registry.json"),
            "sets": len(reg["sets"]),
            "n_fits": int(len(runs)),
            "updates": int(runs.last_updates.sum()),
            "checkpoints": int(len(runs) * 3),
            "max_reload_deg": float(runs.filter(regex="_reload_max_abs_deg").max().max()),
            "absolute_max_fit_epochs": int(runs.last_epoch.max()),
            "min_fit_epochs": int(runs.last_epoch.min()),
            "seconds_summed": float(runs.seconds.sum()),
            "files": {p.name: sha256_file(p) for p in sorted(out.glob("*.csv"))},
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "dest", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    inspect(**vars(p.parse_args()))
