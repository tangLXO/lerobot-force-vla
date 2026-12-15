"""Inspect fixed-budget responses at the two large measured force drops on bottle B."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import revision, save_json
from fv04_evaluate import checkpoint
from fv04_ip_diagnosis import trace_inputs
from fv04_regrasp_report import emit
from fv04_train import action_metrics, flat, tensor_hash

from lerobot.force_student.fv04 import COLUMNS, METHODS, RELATIVE, FeedbackNet, Scales, load_policy
from lerobot.force_student.pilot_data import sha256_file


def blind_models(dest, x, y):
    report = json.loads((dest / "blind.json").read_bytes())
    if (
        tensor_hash(torch.from_numpy(x)) != report["x"]
        or tensor_hash(torch.from_numpy(y)) != report["y"]
        or [r["method"] for r in report["models"]] != list(METHODS)
    ):
        raise ValueError("Incompatible fitted rows")
    for run in report["models"]:
        path = dest / (run["method"] + ".pt")
        if sha256_file(path) != run["sha256"]:
            raise ValueError("Different fixed-budget model")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["fit_only"] is not True or state["config"]["seed"] != 42:
            raise ValueError("Incompatible method/seed")
        net = FeedbackNet(run["method"], Scales.fit(x, y, normalization=RELATIVE), normalization=RELATIVE)
        net.load_state_dict(state["model"])
        net.eval()
        if tensor_hash(flat(net)) != run["tensor_hash"]:
            raise ValueError("Mismatched trainable parameters")
        np.testing.assert_allclose(
            float(np.abs(net.predict(x) - y).mean()), run["curve"][-1]["train_mae_deg"], atol=1e-8, rtol=0
        )
        yield net, "real_train_only_100", run["sha256"]


def simulated_models(root):
    for method in METHODS:
        path, sig = checkpoint(root / "aligned_clock/aligned/open_b", method + "_s42", "best")
        net, _, src = load_policy(path)
        if src["seed"] != 42 or net.method != method:
            raise ValueError("Wrong simulation model")
        yield net, "simulation_dev_best", sig


def evaluate(root, tables, dest, out):
    x, q, registry = trace_inputs(root, tables, False)
    use = (q.source.eq("D") & q.eligible).to_numpy()
    xfit = x[use]
    yfit = q.loc[use, "delta_deg"].to_numpy(dtype="f4")
    focus = ["D03", "V13"]
    q["subset"] = np.where(
        use, "D_success_training", np.where(q.source.eq("D"), "D_failure_excluded", "V_unlabelled_query")
    )
    if set(q.loc[q.subset == "D_failure_excluded", "station"]) != {"D03"}:
        raise ValueError("Unexpected failed training cases")
    events = {station: q.loc[q.station == station, "demo"].idxmax() for station in focus}
    for k in ("prev_diff_L", "prev_diff_R", "lead_deg", "error_N", "dt_s"):
        q[k] = x[:, COLUMNS.index(k)]
    q["change_N"] = (q.prev_diff_L + q.prev_diff_R) / 2
    q["p_term"] = -2 * q.change_N
    q["i_term"] = np.where(q.error_N.abs() > 0.03, 25 * q.dt * q.error_N, 0.0)
    np.testing.assert_allclose(q.p_term + q.i_term, q.demo, atol=1e-6, rtol=0)
    models = [*blind_models(dest, xfit, yfit), *simulated_models(root)]
    collection = []
    highlights = []
    catalog = []
    for net, source, sig in models:
        key = {"model": net.method, "source": source}
        catalog.append({**key, "sha256": sig})
        pred = net.predict(x)
        if not np.isfinite(pred).all():
            raise ValueError("Nonfinite")
        for (subset, station), ii in q.groupby(["subset", "station"]).indices.items():
            truth = q.delta_deg.to_numpy() if subset.startswith("D_") else q.demo.to_numpy()
            collection.append(
                {
                    **key,
                    "station": station,
                    "subset": subset,
                    **action_metrics(truth[ii], pred[ii]),
                    "peak_prediction_deg": float(np.max(np.abs(pred[ii]))),
                    "worst_abs_deg": float(np.max(np.abs(pred[ii] - truth[ii]))),
                }
            )
        for sta, index in events.items():
            highlights.append(
                {
                    **key,
                    "station": sta,
                    "tick": q.at[index, "tick"],
                    "time_ms": q.at[index, "time_ms"],
                    "force_N": q.at[index, "force_N"],
                    "change_N": q.at[index, "change_N"],
                    "teacher_formula_deg": q.at[index, "demo"],
                    "actual_source": q.at[index, "role"],
                    "sent_deg": q.at[index, "delta_deg"],
                    "prediction_deg": pred[index],
                    "prediction_minus_formula_deg": pred[index] - q.at[index, "demo"],
                }
            )
            q.loc[q.station == sta, source + "_" + net.method] = pred[q.station.eq(sta).to_numpy()]
    d = pd.DataFrame(collection)
    out.mkdir(parents=True, exist_ok=False)
    emit(d, out / "per_window.csv")
    emit(pd.DataFrame(highlights), out / "reaction.csv")
    summary = d.groupby(["subset", "source", "model"], as_index=False).agg(
        n=("station", "size"),
        samples=("rows", "sum"),
        mae=("mae_deg", "mean"),
        max_abs=("worst_abs_deg", "max"),
        max_request=("peak_prediction_deg", "max"),
        direction=("sign_above001", "mean"),
    )
    emit(summary, out / "summary.csv")
    ranges = []
    for col in ("force_N", "error_N", "change_N", "lead_deg", "dt_s", "delta_deg"):
        ranges.append(
            {
                "feature": col,
                "lo": q.loc[use, col].min(),
                "hi": q.loc[use, col].max(),
                **{s: q.at[i, col] for s, i in events.items()},
            }
        )
    emit(pd.DataFrame(ranges), out / "support.csv")
    for station, index in events.items():
        emit(
            q.loc[q.station.eq(station) & ((q.time_ms - q.at[index, "time_ms"]).abs() <= 120)],
            out / (station + ".csv"),
        )
    save_json(
        out / "proof.json",
        {
            "code": revision(),
            "records": registry,
            "models": catalog,
            "real_training": sha256_file(dest / "blind.json"),
            "usage": "Offline action inspection only",
        },
    )
    print(pd.DataFrame(highlights).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "tables", "dest", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    evaluate(**vars(a))
