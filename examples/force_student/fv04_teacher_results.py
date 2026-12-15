"""Summarize the real supervised trials, including missing windows, and compare unpaired cell means."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from fv04_bench import revision, save_json
from fv04_data import load_cache
from fv04_observed import read
from fv04_regrasp_report import actual_response, emit
from fv04_static_data import SOURCE, authorized_series

from lerobot.force_student.pilot_data import sha256_file


def measure(root, folder, row, item):
    base = folder / "physical-01"
    v = read(base / "execution.json")
    score = v["score"]
    h = score["primary"]
    if (
        sha256_file(base / "execution.json") != row.source
        or v["code"] != row.version
        or v["force_pass"] != row.passed
        or row.submitted != score["accepted"]
        or v["controller"]["method"] != "fixed"
        or any(sha256_file(base / "trace" / f) != s for f, s in v["stream_sha256"].items())
    ):
        raise ValueError("Unbound execution")
    s = read(base / "trace/manifest.json")
    stamp = s["metadata"]["fv04_comparison_permission"]["stamp"]
    t = json.loads((base / "trace/raw_force.jsonl").read_bytes().splitlines()[0])
    timing = {
        "startup_ms": (t["arrival_timestamp_ns"] - stamp["source_ns"]) * 1e-6,
        "remaining_ms": (stamp["valid_until_ns"] - t["arrival_timestamp_ns"]) * 1e-6,
    }
    closed = read(folder / "closed.json")
    timing.update(before_deg=closed["before_deg"], after_N=closed["after_N"], after_deg=closed["after_deg"])
    if row.station == "D14":
        if timing["remaining_ms"] >= 9000 or score["accepted"] or row.labels:
            raise ValueError("Incorrect grant rejection")
        return {**timing, "complete": False, "opening_verified": False, "opening_commanded": 0}
    raw = [json.loads(k) for k in (base / "trace/raw_force.jsonl").read_bytes().splitlines()]
    start = h["start_ns"]
    live = [
        a
        for a in raw
        if a["is_valid"] and start < a["timestamp_ns"] <= a["arrival_timestamp_ns"] <= start + 3_000_000_000
    ]
    timing.update(
        raw_left_peak_N=max(s["values"]["left.normal_force"] for s in live),
        raw_right_peak_N=max(s["values"]["right.normal_force"] for s in live),
        raw_live_pairs=len(live),
    )
    if row.station == "D20":
        if (
            row.labels
            or v["window_pass"]
            or v["force_pass"]
            or not closed["disabled"]
            or (folder / "opening-01").exists()
            or row.submitted != 149
            or h["in_band"] != 0
        ):
            raise ValueError("Wrong D20 interruption")
        crossing = [r for r in live if sum(r["values"].values()) * 0.5 < 0.1]
        if len(crossing) != 1 or crossing[0]["sequence"] != 237:
            raise ValueError("Non-reproducible low force evidence")
        stats = actual_response(folder, score, item)
        return {
            **timing,
            **stats,
            "complete": False,
            "opening_verified": False,
            "opening_commanded": 0,
            "longest_gap_ms": h["longest_gap_ns"] / 1e6,
            "first_ms": (score["first_submit_ns"] - start) / 1e6,
            "coverage": h["coverage"],
            "overshoot_N": h["overshoot_N"],
            "settled_ms": None,
            "stopped_score_ms": (crossing[0]["arrival_timestamp_ns"] - start) / 1e6,
        }
    post = read(folder / "opening-01/closed.json")["state"]
    opening = read(folder / "opening-01/return.json")
    if not v["window_pass"] or not post["observed_seven_disabled"] or v["force_pass"] != bool(row.labels):
        raise ValueError("Incomplete stationary window")
    stats = actual_response(folder, score, item)
    return {
        **timing,
        **stats,
        "complete": True,
        "opening_verified": True,
        "opening_commanded": opening["submitted"],
        "opening_read_deg": post["deg"],
        "opening_mean_N": post["mean_N"],
        "opening_pairs": post["pairs"],
        "longest_gap_ms": h["longest_gap_ns"] / 1e6,
        "first_ms": (score["first_submit_ns"] - h["start_ns"]) / 1e6,
        "coverage": h["coverage"],
        "overshoot_N": h["overshoot_N"],
        "settled_ms": score["build_ms"],
    }


def summary(d, keys):
    return d.groupby(keys, as_index=False, dropna=False).agg(
        attempts=("station", "size"),
        complete=("complete", "sum"),
        measured=("band", "count"),
        passed=("passed", "sum"),
        accepted=("accepted", "sum"),
        opening_verified=("opening_verified", "sum"),
        band=("band", "mean"),
        mae_N=("mae_N", "mean"),
        settled_ms=("settled_ms", "median"),
        peak_left=("raw_left_peak_N", "max"),
        peak_right=("raw_right_peak_N", "max"),
        early_N=("early_N", "mean"),
        last_N=("last_N", "mean"),
        overshoot_N=("overshoot_N", "mean"),
        mean_drop20_N=("impulse_drop20_N", "mean"),
        largest_drop20_N=("impulse_drop20_N", "max"),
    )


def build(root, data, table, out):
    """Reconcile all physical rows, comparing by object and target without implying matched pairs."""
    _, _, meta, receipt = load_cache(data / "data" / SOURCE)
    samples = pd.read_csv(data / "attempts.csv").set_index("station", drop=False)
    results = []
    partial = read(data / "audit.json")["partial_dev"]
    for site, item, batch in authorized_series(root, training_and_partial_dev=partial):
        name = item["station"]
        r = samples.loc[name]
        folder = site / name
        if (
            r.directory != site.relative_to(root).as_posix()
            or r.session != batch["placement_id"]
            or r.labels != (meta.station == name).sum()
        ):
            raise ValueError("Stale or foreign grouping")
        results.append({**r.to_dict(), **measure(root, folder, r, item)})
    d = (
        pd.DataFrame(results)
        .rename(columns={"instance": "slot", "submitted": "accepted"})
        .assign(group="I-P 2/25")
    )
    d["visit_in_placement"] = d.groupby("placement").cumcount() + 1
    d["visit_at_target"] = d.groupby(["placement", "target_N"]).cumcount() + 1
    v = pd.read_csv(table)
    v["raw_left_peak_N"] = v.peak_left
    v["raw_right_peak_N"] = v.peak_right
    if (
        len(v) != 48
        or len(d) != (22 if partial else 24)
        or set(d.run_uid) & set(v.run_uid)
        or d.session.nunique() != 4
    ):
        raise ValueError("Incomplete or overlapping records")
    out.mkdir(exist_ok=False, parents=True)
    emit(d, out / "teacher_windows.csv")
    emit(
        d[
            [
                "station",
                "split",
                "slot",
                "target_N",
                "visit_in_placement",
                "visit_at_target",
                "before_deg",
                "touch_interpolated_deg",
                "impulse_drop20_N",
                "dip_from_N",
                "dip_to_N",
                "band",
                "mae_N",
                "passed",
            ]
        ],
        out / "loading_order.csv",
    )
    emit(summary(d, ["split", "slot", "target_N"]), out / "teacher_split.csv")
    full = pd.concat([v, d], ignore_index=True)
    emit(summary(full, ["group"]), out / "overall.csv")
    cell = summary(full, ["slot", "target_N", "group"])
    emit(cell, out / "cells.csv")
    metrics = ["band", "mae_N", "early_N", "last_N", "settled_ms", "overshoot_N"]
    emit(cell.groupby("group", as_index=False)[metrics].mean(), out / "cell_standardized.csv")
    differences = []
    for (o, n), frame in cell.groupby(["slot", "target_N"]):
        x = frame.set_index("group")
        for method in ("MLP-Summary", "MLP-History", "fixed", "adaptive"):
            differences.append(
                {
                    "slot": o,
                    "target_N": n,
                    "group": method,
                    **{key: x.loc[method, key] - x.loc["I-P 2/25", key] for key in metrics},
                }
            )
    diff = pd.DataFrame(differences)
    emit(diff, out / "unpaired_differences.csv")
    emit(diff.groupby("group", as_index=False)[metrics].mean(), out / "mean_differences.csv")
    # Repeat comparison retaining complete measurements only and, separately, removing the worst drop per method.
    emit(summary(full[full.complete], ["slot", "target_N", "group"]), out / "complete_cells.csv")
    b = full[(full.slot == "B") & (full.target_N == 3) & full.complete]
    omitted = b.loc[b.groupby("group").impulse_drop20_N.idxmax()]
    emit(omitted[["group", "station", "band", "impulse_drop20_N"]], out / "sensitivity_omitted.csv")
    emit(summary(b.drop(omitted.index), ["group"]), out / "sensitivity_b3.csv")
    save_json(
        out / "audit.json",
        {
            "code": revision(),
            "cache": receipt["fingerprint"],
            "v_table": sha256_file(table),
            "attempts": sha256_file(data / "attempts.csv"),
            "sha256": {p.name: sha256_file(p) for p in sorted(out.glob("*.csv"))},
        },
    )
    print(summary(full, ["group"]).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["root", "data", "table", "out"]:
        p.add_argument("--" + k, type=Path, required=True)
    build(**vars(p.parse_args()))
