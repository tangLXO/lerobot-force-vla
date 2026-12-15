"""Audit the training-only ledger and causal precision of force differences from the original stream."""

from __future__ import annotations

import argparse
import json
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from fv04_bench import revision, save_json
from fv04_data import load_cache
from fv04_regrasp_report import emit
from fv04_static_data import authorized_series, contract_hash, rejected_start, trajectory
from fv04_teacher_results import measure

from lerobot.force_student.fv04_online import successful_write
from lerobot.force_student.pilot_data import sha256_file


def wire_position(x):
    return np.rad2deg(np.deg2rad(np.array(x, dtype=np.float64)).astype("<f4").astype(np.float64))


def reconstruct(folder):
    path = folder / "physical-01/trace"
    raw = [json.loads(s) for s in (path / "raw_force.jsonl").read_bytes().splitlines()]
    control = [json.loads(s) for s in (path / "control.jsonl").read_bytes().splitlines()]
    times = np.array([s["timestamp_ns"] for s in raw], dtype="i8")
    arrivals = np.array([s["arrival_timestamp_ns"] for s in raw], dtype="i8")
    values = np.array([[s["values"]["left.normal_force"], s["values"]["right.normal_force"]] for s in raw])
    f = values.mean(1)
    if (
        np.any(np.diff(times) <= 0)
        or np.any(np.diff(arrivals) < 0)
        or np.any(times > arrivals)
        or not all(s["is_valid"] for s in raw)
    ):
        raise ValueError("Unordered original evidence")
    rows = []
    prev = None
    for row in control:
        if row.get("feedback_stage") not in ("reset", "force_feedback") or successful_write(row) is None:
            continue
        t = row["decision_anchor_ns"]
        i = arrivals.searchsorted(t, side="right") - 1
        if i < 0 or row["force_sequence"] != raw[i]["sequence"] or abs(f[i] - row["force_mean_N"]) > 1e-9:
            raise ValueError("Mismatched force sequence")
        if row["feedback_stage"] == "force_feedback":
            prior, j = prev
            if (
                prior["tick_id"] != row["prev_successful_tick_id"]
                or prior["q_sent_deg"] != row["q_prev_sent_deg"]
            ):
                raise ValueError("Wrong predecessor")
            dt = (row["tick_start_ns"] - prior["tick_start_ns"]) * 1e-9
            if abs(dt - row["dt_control_s"]) > 1e-10:
                raise ValueError("Unexpected clock")
            err = row["force_target_effective_N"] - f[i]
            action = 25 * dt * (err if abs(err) > 0.03 else 0.0) - 2 * (f[i] - f[j])
            pred = wire_position(prior["q_sent_deg"] + action)
            hypothetical = arrivals.searchsorted(t - 20_000_000, side="right") - 1
            src = times.searchsorted(prior["decision_anchor_ns"], side="right") - 1
            if min(i - 1, hypothetical, src) < 0:
                raise ValueError("Missing previous sample evidence")
            rows.append(
                {
                    "station": folder.name,
                    "hardware_code_error": abs(pred - row["q_sent_deg"]),
                    "delta_raw_error": abs(action - row["delta_raw_deg"]),
                    "wrong_400hz_step": abs(2 * (f[j] - f[i - 1])),
                    "fixed_20ms_index": int(hypothetical != j),
                    "fixed_20ms_error": abs(2 * (f[hypothetical] - f[j])),
                    "without_arrival_index": int(src != j),
                    "without_arrival_error": abs(2 * (f[src] - f[j])),
                    "omitted_at_handoff": abs(2 * (f[i] - f[j]))
                    if prior["feedback_stage"] == "reset"
                    else None,
                    "deadband": int(abs(err) <= 0.03),
                }
            )
        prev = row, i
    return pd.DataFrame(rows)


def inventory(root):
    sources = (
        "data/pilot",
        "data/archive",
        "data/sim",
        "data/family",
        "data/recovery",
        "data/adaptive",
        "data/workspace",
        "aligned_clock/data/open_b",
        "aligned_clock/data/open_fixed",
        "aligned_clock/data/open_adaptive",
    )
    coverage = []
    for k in sources:
        p = root / k
        x, y, meta, m = load_cache(p)
        if m["columns"][13:16] != ["prev_diff_L", "prev_diff_R", "prev_valid"]:
            raise ValueError("Unsupported difference schema")
        train = meta.split.eq("train").to_numpy()
        has_prev = train & (x[:, 15] == 1.0)
        changes = x[has_prev, 13:15].astype(float).mean(1)
        coverage.append(
            {
                "source": k,
                "training": int(train.sum()),
                "with_previous": int(has_prev.sum()),
                "min_delta_force_N": np.min(changes),
                "drops_one_N": int(sum(changes < -1.0)),
                "drops_two_N": int(sum(changes < -2.0)),
                "max_correction_deg": float(y[train].max()),
                "fingerprint": m["fingerprint"],
            }
        )
    return pd.DataFrame(coverage)


def build(root, out):
    table = []
    samples = []
    labels = []
    for site, record, scope in islice(authorized_series(root), 16):
        name = record["station"]
        if record["split"] != "train":
            raise ValueError("Wrong group")
        folder = site / name
        if name == "D14":
            outcome = rejected_start(root, site, scope)
        else:
            outcome, _, accepted_rows = trajectory(root, folder, record, scope)
            outcome.pop("excluded", None)
            if accepted_rows is not None:
                labels.append(accepted_rows)
            commands = reconstruct(folder)
            if len(commands) != outcome["submitted"]:
                raise ValueError("Missing action")
            samples.append(commands.assign(accepted_demo=outcome["passed"]))
        table.append(
            {
                **outcome,
                **measure(root, folder, SimpleNamespace(**outcome), record),
                "contract": contract_hash(folder),
                "open_passive_sha": sha256_file(folder / "open-passive.json"),
                "post_stop_sha": sha256_file(folder / "post-stop.json"),
            }
        )
    lab = pd.concat(labels)
    attempts = pd.DataFrame(table)
    samples = pd.concat(samples)
    if not (
        len(attempts) == 16
        and attempts.session.nunique() == 2
        and len(lab) == 2080
        and len(samples) == 2229
        and samples.accepted_demo.sum() == 2080
    ):
        raise ValueError("Incomplete prefix")
    numeric = samples.groupby(["accepted_demo", "station"], as_index=False).agg(
        rows=("delta_raw_error", "size"),
        peak_error_deg=("delta_raw_error", "max"),
        transmitted_error_deg=("hardware_code_error", "max"),
        deadband=("deadband", "sum"),
        wrong_prev_mae_deg=("wrong_400hz_step", "mean"),
        wrong_prev_max_deg=("wrong_400hz_step", "max"),
        changed_fixed_period=("fixed_20ms_index", "sum"),
        fixed_period_max_deg=("fixed_20ms_error", "max"),
        first_ignoring_reset_deg=("omitted_at_handoff", "mean"),
        missing_arrival_check=("without_arrival_index", "sum"),
        missing_arrival_check_max_deg=("without_arrival_error", "max"),
    )
    if numeric.peak_error_deg.max() > 1e-9 or numeric.transmitted_error_deg.max() > 1e-9:
        raise ValueError("Unresolved feedback law")
    phases = (
        lab.assign(nonzero=lab.delta_deg.ne(0), over001=lab.delta_deg.abs().gt(0.01))
        .groupby(["slot", "target_N", "phase"], as_index=False)
        .agg(
            rows=("tick_id", "size"),
            motions=("station", "nunique"),
            nonzero=("nonzero", "sum"),
            over001=("over001", "sum"),
            min_delta_deg=("delta_deg", "min"),
            max_delta_deg=("delta_deg", "max"),
        )
    )
    previous = inventory(root)
    out.mkdir(exist_ok=False, parents=True)
    emit(attempts, out / "training.csv")
    emit(phases, out / "phases.csv")
    emit(numeric, out / "precision.csv")
    emit(previous, out / "coverage.csv")
    save_json(
        out / "check.json", {"code": revision(), "files": {k.name: sha256_file(k) for k in out.glob("*.csv")}}
    )
    print(numeric.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    build(**vars(p.parse_args()))
