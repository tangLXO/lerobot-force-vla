"""Recheck actual D fits and compare action imitation across otherwise fixed settings."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_action_queries import inputs, perturbations, samples
from fv04_bench import revision, save_json
from fv04_data import load_cache
from fv04_evaluate import checkpoint
from fv04_report import csv, training
from fv04_static_data import SOURCE
from fv04_train import action_metrics

from lerobot.force_student.fv04 import METHODS, RELATIVE, load_policy
from lerobot.force_student.pilot_data import sha256_file

SEEDS = tuple(range(42, 47))
PAIRS = (
    ("MLP-History", "MLP-Summary"),
    ("MLP-Summary", "MLP-Current"),
    ("GRU-Late", "GRU-Early"),
    ("GRU-Late", "MLP-History"),
)
ORIGIN = ("actual", "balanced")


def paired_fits(runs, actions, out):
    best = actions[(actions.predictor == "best") & (actions.uid == "ALL") & (actions.phase == "ALL")]
    key = ["group", "method", "train_seed"]
    frame = runs.merge(best, on=key, validate="one_to_one")
    if len(frame) != len(runs) or not frame.normalization.eq(RELATIVE).all():
        raise ValueError("Missing prediction scores or incompatible scaling")
    v = frame.copy()
    v["experiment"] = v.group.str.split("/").str[0]
    if (
        not v.groupby(["method", "train_seed"]).initial_sha256.nunique().eq(1).all()
        or not (v.sampler == v.experiment.map({"actual": "shuffle", "balanced": "balanced"})).all()
    ):
        raise ValueError("Different initialization or sampler")
    np.testing.assert_allclose(v.mae_deg, v.best_dev_action_mae_deg, atol=1e-7, rtol=0)
    cols = [
        "best_dev_grasp_mae_deg",
        "best_dev_action_mae_deg",
        "budget_dev_grasp_mae_deg",
        "last_dev_grasp_mae_deg",
        "sign_above001",
        "mae_above001_deg",
        "pred_abs_deg",
        "near_zero_pred",
        "best_epoch",
        "last_epoch",
        "last_updates",
    ]
    for n in (3, 5):
        u = v[v.train_seed.isin(SEEDS[:n])]
        moments = u.groupby(["experiment", "method"])[cols].agg(["mean", "min", "max"])
        moments.columns = ["_".join(y) for y in moments.columns]
        csv(moments.reset_index(), out / f"results_{n}.csv")
    pairs = []
    for a, b in PAIRS:
        for exp in ORIGIN:
            pairs.append((exp, a, exp, b))
    for method in METHODS:
        pairs.append(("balanced", method, "actual", method))
    ans = []
    ix = v.set_index(["experiment", "method", "train_seed"])
    for setting, first, control, second in pairs:
        for seed in SEEDS:
            g, h = ix.loc[(setting, first, seed)], ix.loc[(control, second, seed)]
            ans.append(
                {
                    "contrast": f"{setting}/{first} minus {control}/{second}",
                    "seed": seed,
                    **{c: g[c] - h[c] for c in cols},
                }
            )
    frame = pd.DataFrame(ans)
    csv(frame, out / "paired_seeds.csv")
    summary = frame.groupby("contrast").agg(
        delta=("best_dev_grasp_mae_deg", "mean"),
        low=("best_dev_grasp_mae_deg", "min"),
        high=("best_dev_grasp_mae_deg", "max"),
        lower=("best_dev_grasp_mae_deg", lambda t: int(sum(t < 0))),
        at_100=("budget_dev_grasp_mae_deg", "mean"),
        direction=("sign_above001", "mean"),
    )
    csv(summary.reset_index(), out / "paired_mean.csv")
    by_phase = actions[(actions.uid == "ALL") & (actions.predictor.isin(["zero", "mean", "median", "best"]))]
    csv(
        by_phase.groupby(["group", "method", "phase"], as_index=False)[
            [
                "mae_deg",
                "mae_above001_deg",
                "rows",
                "sign_nonzero",
                "sign_above001",
                "near_zero_pred",
                "label_abs_deg",
                "pred_abs_deg",
            ]
        ].mean(),
        out / "by_phase.csv",
    )


def combined_examples(root, table, data):
    x, y, m, info = load_cache(data / "data" / SOURCE)
    v, meta, registry = samples(root, table)
    pieces = [v]
    frames = [meta.assign(corpus="V", status="unlabelled", set_id="comparison")]
    records = pd.read_csv(data / "attempts.csv")
    for r in records.itertuples():
        if r.outcome == "not_started":
            if r.submitted or r.station != "D14":
                raise ValueError("Unmatched no-start")
            continue
        folder = root / r.directory / r.station / "physical-01"
        xi, sub, audit = inputs(folder, r.station, "fixed", r.instance, r.target_N)
        if audit["hash"] != r.source or audit["run"] != r.run_uid or len(sub) != r.submitted:
            raise ValueError("Mismatched D observations")
        status = "qualified" if r.passed else "failed"
        registry.append(audit)
        # A failed D trajectory enters same-state diagnosis but contributes no optimization labels.
        mask = m.station.eq(r.station).to_numpy()
        idx = sub.tick.isin(m.loc[mask, "tick_id"]).to_numpy()
        if mask.sum() != r.labels or sum(idx) != r.labels:
            raise ValueError("Incorrect sample count")
        np.testing.assert_array_equal(xi[idx], x[mask])
        np.testing.assert_allclose(sub.delta_deg.to_numpy()[idx], y[mask], atol=1e-6, rtol=0)
        pieces.append(xi)
        frames.append(sub.assign(corpus="D", status=status, set_id=r.split))
    return np.concatenate(pieces), pd.concat(frames, ignore_index=True), registry, info["fingerprint"]


def transferred(root, data, table, out):
    """Separate a model reacting to the same measured state from a newly executed trajectory."""
    x, frames, reg, fingerprint = combined_examples(root, table, data)
    tests = perturbations(x)
    catalog = []
    records = []
    highlights = []
    sources = {"simulation": root / "aligned_clock/aligned/open_b", **{e: data / e / SOURCE for e in ORIGIN}}
    groups = frames.groupby(["corpus", "status", "set_id", "station"]).indices
    target = frames.demo.to_numpy()
    for source, base in sources.items():
        for seed in SEEDS:
            for method in METHODS:
                file, sig = checkpoint(base, f"{method}_s{seed}", "best")
                net, _, origin = load_policy(file)
                if (
                    origin["seed"] != seed
                    or net.method != method
                    or (source != "simulation" and origin["fingerprint"] != fingerprint)
                ):
                    raise ValueError("Mismatched input source or seed")
                source_info = {"source": source, "seed": seed, "method": method}
                catalog.append({**source_info, "sha256": sig, "epoch": origin["epoch"]})
                pred = net.predict(x)
                diffs = {k: net.predict(v) - pred for k, v in tests.items()}
                if not np.isfinite(pred).all():
                    raise ValueError("Invalid prediction")
                np.testing.assert_array_equal(diffs["coordinate_plus_one"], 0)
                if method in ("MLP-Current", "MLP-Summary"):
                    np.testing.assert_array_equal(diffs["ordered_reversed"], 0)
                for (corpus, status, part, station), idx in groups.items():
                    err = np.abs(pred[idx] - target[idx])
                    worst = idx[err.argmax()]
                    ref = frames.iloc[worst]
                    q = {
                        "corpus": corpus,
                        "subset": part,
                        "status": status,
                        "station": station,
                        "slot": ref.slot,
                        "target_N": ref.target_N,
                        **source_info,
                    }
                    if method in ("MLP-Summary", "MLP-History") and seed == 42:
                        highlights.append(
                            {
                                **q,
                                "tick": ref.tick,
                                "time_ms": ref.time_ms,
                                "force_N": ref.force_N,
                                "ip_deg": ref.demo,
                                "pred_deg": pred[worst],
                                "abs_error_deg": max(err),
                            }
                        )
                    records.append(
                        {
                            **q,
                            **action_metrics(target[idx], pred[idx]),
                            "worst_abs_deg": max(err),
                            "max_prediction_deg": np.abs(pred[idx]).max(),
                            **{k: np.abs(diff[idx]).mean() for k, diff in diffs.items()},
                        }
                    )
            print(source, seed, "queried", flush=True)
    d = pd.DataFrame(records)
    csv(d, out / "cross_actions.csv")
    csv(pd.DataFrame(highlights), out / "extreme_actions.csv")
    keys = ["corpus", "subset", "status", "source", "method"]
    columns = [
        "mae_deg",
        "mae_above001_deg",
        "sign_above001",
        "near_zero_pred",
        "label_abs_deg",
        "pred_abs_deg",
        "ordered_reversed",
        "ordered_hidden",
        "previous_force_hidden",
        "goal_plus_025",
    ]
    summary = d.groupby(keys)[columns].mean()
    summary["windows"] = d.groupby(keys).station.nunique()
    summary["worst_abs_deg"] = d.groupby(keys).worst_abs_deg.max()
    summary["max_prediction_deg"] = d.groupby(keys).max_prediction_deg.max()
    csv(summary.reset_index(), out / "cross_mean.csv")
    save_json(
        out / "cross.json",
        {
            "model_hashes": catalog,
            "sources": reg,
            "code": revision(),
            "label_cache": fingerprint,
            "rows": len(x),
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "tables", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=False)
    extra = [(name, SOURCE, METHODS, SEEDS) for name in ORIGIN]
    _, _, _, cache = load_cache(a.data / "data" / SOURCE)
    runs = training(
        a.data, a.out, {"sources": {SOURCE: cache["fingerprint"]}, "policies": []}, extra, demonstrations=True
    )
    paired_fits(runs, pd.read_csv(a.out / "actions.csv"), a.out)
    transferred(a.root, a.data, a.tables, a.out)
    save_json(
        a.out / "verified.json",
        {
            "code": revision(),
            "updates": int(runs.last_updates.sum()),
            "fits": len(runs),
            "sha256": {path.name: sha256_file(path) for path in sorted(a.out.iterdir()) if path.is_file()},
        },
    )


if __name__ == "__main__":
    main()
