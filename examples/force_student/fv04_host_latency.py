"""Isolate pauses in the 36-run comparison. Only the in-memory path is permitted."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from unittest.mock import patch

import fv04_open_host as bench
import pandas as pd
from fv04_bench import ROOT, revision, save_json
from fv04_bench_audit import read_stream

from lerobot.force_student.fv04_online import FrozenFeedback
from lerobot.force_student.pilot_data import sha256_file


def measured(root, desktop, variant):
    work = root / "open" / f"latency_{variant}"
    if work.exists() or variant not in ("normal", "between"):
        raise ValueError("Use a new simulated study")
    unwrapped = FrozenFeedback.predict
    session = bench.session
    prediction = []
    collections = []

    def observe(phase, info):
        collections.append((time.perf_counter_ns(), phase, info["generation"]))

    def predict(model, row):
        begin = time.perf_counter_ns()
        cpu = time.thread_time_ns()
        result = unwrapped(model, row)
        prediction.append(
            (
                row["tick_id"],
                begin,
                time.perf_counter_ns(),
                time.thread_time_ns() - cpu,
                result["feature_sha256"],
            )
        )
        return result

    def fake_only(cfg, net, win, guard, params, *, physical=False):
        if (
            physical
            or cfg.backend != "fake"
            or cfg.allow_motion
            or cfg.sensors
            or cfg.b601 is not None
            or not cfg.dry_run
        ):
            raise ValueError("No real device allowed")
        prediction.clear()
        collections.clear()
        start = time.perf_counter_ns()
        freed = gc.collect(2) if variant == "between" else None
        overhead = time.perf_counter_ns() - start
        gc.callbacks.append(observe)
        try:
            value = session(cfg, net, win, guard, params, physical=False)
        finally:
            gc.callbacks.remove(observe)
        save_json(
            cfg.trace_root.parent / "instrument.json",
            {
                "before_ns": overhead,
                "collected_before": freed,
                "variant": variant,
                "gc": collections,
                "times": prediction,
                "enabled": gc.isenabled(),
                "code": revision(),
                "raw": sha256_file(cfg.trace_root.parent / "execution.json"),
            },
        )
        return value

    if not gc.isenabled():
        raise RuntimeError("Test with ordinary Python collection enabled")
    with patch.object(FrozenFeedback, "predict", predict), patch.object(bench, "session", fake_only):
        bench.host(root, desktop, work, low_gain=True)
    summary, delay = audit(root, variant)
    summary.to_csv(work / "checked.csv", index=False)
    delay.to_csv(work / "predictions.csv", index=False)
    print(summary.groupby("group")[["complete", "passed"]].sum())
    print(delay.nlargest(4, "wall_ms")[["ordinal", "tick", "wall_ms", "overlap_ms", "generation", "status"]])


def gc_intervals(items):
    periods = []
    for event in items:
        at, kind, level = event
        if kind == "start":
            periods.append([at, None, level])
        elif kind == "stop" and periods and periods[-1][1] is None and periods[-1][2] == level:
            periods[-1][1] = at
        else:
            raise ValueError("Unmatched collection stop")
    if any(stop is None or stop < start for start, stop, _ in periods):
        raise ValueError("Unmatched collection start")
    return periods


def audit(root, variant):
    work = root / "open" / f"latency_{variant}"
    summary = bench.verify(work, low_gain=True)
    timings = []
    additional = []
    for item in summary.itertuples():
        directory = work / f"run_{item.ordinal:03}"
        rows, _, _, run = read_stream(directory)
        meta = directory / "instrument.json"
        probe = json.loads(meta.read_bytes())
        if (
            probe["raw"] != item.receipt
            or probe["variant"] != variant
            or probe["code"] != item.code
            or not probe["enabled"]
            or (probe["collected_before"] is None) != (variant == "normal")
        ):
            raise ValueError("Mismatched latency metadata")
        periods = gc_intervals(probe["gc"])
        samples = [r for r in rows if r.get("student_prediction")]
        if len(samples) != len(probe["times"]):
            raise ValueError("Mismatch in prediction entries")
        for row, (tick, t0, t1, cpu, feature) in zip(samples, probe["times"], strict=True):
            p = row["student_prediction"]
            if (
                row["tick_id"] != tick
                or feature != p["feature_sha256"]
                or t1 < t0
                or t0 < row["decision_anchor_ns"]
                or t1 - t0 + 50 < p["inference_ms"] * 1e6
            ):
                raise ValueError("Invalid timing or input")
            touched = [(min(t1, b) - max(t0, a), gen) for a, b, gen in periods if a < t1 and t0 < b]
            timings.append(
                {
                    "variant": variant,
                    "ordinal": item.ordinal,
                    "group": item.group,
                    "seed": item.seed,
                    "tick": tick,
                    "wall_ms": p["inference_ms"],
                    "bracket_ms": (t1 - t0) * 1e-6,
                    "thread_ms": cpu * 1e-6,
                    "overlap_ms": sum(n for n, _ in touched) * 1e-6,
                    "generation": max([g for _, g in touched], default=-1),
                    "status": row["send_status"],
                    "expired": row.get("failure_reason") == "decision_expired",
                    "offset_ms": (t0 - row["decision_anchor_ns"]) * 1e-6,
                }
            )
        between = sum(b - a for a, b, level in periods if level == 2)
        additional.append(
            {
                "ordinal": item.ordinal,
                "variant": variant,
                "before_ms": probe["before_ns"] * 1e-6,
                "full_collections": sum(level == 2 for a, b, level in periods),
                "generation_2_ms": between * 1e-6,
                "n": len(samples),
                "instrument": sha256_file(meta),
                "failure_raw": run.get("failure"),
            }
        )
    return summary.merge(pd.DataFrame(additional), on="ordinal", validate="one_to_one"), pd.DataFrame(timings)


def reconcile(root, out, writer):
    runs, values = [], []
    for variant in ("normal", "between"):
        summary, t = audit(root, variant)
        runs.append(summary)
        values.append(t)
    sessions = pd.concat(runs, ignore_index=True)
    d = pd.concat(values, ignore_index=True)
    if not sessions.groupby("ordinal")[["contact", "slope", "weight", "seed"]].nunique().eq(1).all().all():
        raise ValueError("Unpaired starts")
    writer(sessions, out / "latency_host.csv")
    writer(d.nlargest(100, "wall_ms"), out / "latency_longest.csv")
    stats = []
    for (variant, group), a in d.groupby(["variant", "group"]):
        stats.append(
            {
                "variant": variant,
                "group": group,
                "n": len(a),
                "median_ms": a.wall_ms.median(),
                "p99_ms": a.wall_ms.quantile(0.99),
                "p999_ms": a.wall_ms.quantile(0.999),
                "max_ms": a.wall_ms.max(),
                "over_20_ms": a.wall_ms.ge(20).sum(),
                "over_10_ms": a.wall_ms.ge(10).sum(),
                "gen2_overlap": a.generation.eq(2).sum(),
                "gen2_20_ms": (a.generation.eq(2) & a.wall_ms.ge(20)).sum(),
                "expired": a.expired.sum(),
                "unsubmitted": a.status.ne("submitted").sum(),
            }
        )
    writer(pd.DataFrame(stats), out / "latency_distribution.csv")
    return {
        "simulated_sessions": len(sessions),
        "predictions": len(d),
        "windows": int(sessions.complete.sum()),
        "passed": int(sessions.passed.sum()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("variant", choices=["normal", "between"])
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    p.add_argument("--desktop", type=Path, required=True)
    args = p.parse_args()
    measured(args.root, args.desktop, args.variant)
