"""Reconcile the three real-time synthetic startup sweeps, preserving every failed attempt."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from lerobot.force_student.fv04_scoring import (
    bind_evidence,
    native_limits,
    read_window,
    score_attempt,
)
from lerobot.force_student.pilot_data import sha256_file


def read(path):
    return json.loads(path.read_bytes())


def read_stream(folder):
    data = read(folder / "execution.json")
    trace = folder / "trace"
    meta = read(trace / "manifest.json")
    for name, digest in data["stream_sha256"].items():
        if sha256_file(trace / name) != digest:
            raise ValueError("Changed startup stream")
    if meta["metadata"]["backend"] != "fake" or data["physical"]:
        raise ValueError("Unexpected physical source")
    rows = [json.loads(s) for s in (trace / "control.jsonl").read_bytes().splitlines()]
    samples = [json.loads(s) for s in (trace / "raw_force.jsonl").read_bytes().splitlines()]
    if any(r["run_uid"] != meta["run_uid"] for r in rows + samples):
        raise ValueError("Mixed startup evidence")
    raw = [
        (
            r["sequence"],
            r["timestamp_ns"],
            r["arrival_timestamp_ns"],
            r["values"]["left.normal_force"],
            r["values"]["right.normal_force"],
        )
        for r in samples
        if r["is_valid"]
    ]
    return rows, raw, native_limits(meta["metadata"], samples), data


def rescore(rows, raw, guard, entry):
    window = read_window(entry["score"]["window"])
    identity = entry["identity"]
    if identity["evidence"] != bind_evidence(rows, raw, window, native_guard=identity.get("native_guard")):
        raise ValueError("Unmatched startup samples")
    if "native_guard" in identity and guard != identity["native_guard"]:
        raise ValueError("Different registered protection")
    # A derived, stricter check of the original batch. Leave original scores and bindings intact.
    audited = {
        **identity,
        "native_guard": guard,
        "evidence": bind_evidence(rows, raw, window, native_guard=guard),
    }
    return score_attempt(rows, raw, window, audited)


def controls_039(folder):
    """Alter only an in-memory copy of the last unselected native pair and explicitly rebind the diagnostic."""
    rows, raw, guard, entry = read_stream(folder)
    stop = entry["score"]["primary"]["end_ns"]
    window = read_window(entry["score"]["window"])
    seen = {r.get("force_sequence") for r in rows}
    k = max(i for i, r in enumerate(raw) if r[0] not in seen and r[2] < stop)
    seq, t, a, left, right = raw[k]
    tests = []
    for name, f1, f2 in [
        ("observed", left, right),
        ("dip", 0.01, 0.01),
        ("peak", 6.1, 4.9),
        ("invalid", left, right),
    ]:
        events = raw.copy()
        events[k] = (seq, t, a, f1, f2)
        params = guard
        if name == "invalid":
            params = {**params, "invalid_arrivals": [a]}
            events.pop(k)
        audit = {
            **entry["identity"],
            "native_guard": params,
            "evidence": bind_evidence(rows, events, window, native_guard=params),
        }
        score = score_attempt(rows, events, window, audit)
        if score["complete"] != (name == "observed") or score["evidence_errors"]:
            raise ValueError("Missed an in-window protective event")
        tests.append(
            {
                "fixture": name,
                "sequence": seq,
                "arrival_before_end_ms": (stop - a) * 1e-6,
                "complete": score["complete"],
                "interruption": score["within_window_fault"],
                "status": score["status"],
                "band": score["primary"]["in_band"],
                "commands_issued": 0,
            }
        )
    return pd.DataFrame(tests)


def audit(root, versions=("bench", "watch", "final")):
    frames = []
    expected = None
    for version in versions:
        folder = root / f"start-{version}"
        index = read(folder / "index.json")
        plan = read(folder / "plan.json")
        table = pd.read_csv(folder / "attempts.csv", float_precision="round_trip")
        if (
            sha256_file(folder / "plan.json") != index["plan_sha256"]
            or sha256_file(folder / "attempts.csv") != index["attempts_sha256"]
            or len(table) != 114
            or not table.software_only.all()
            or table.run_uid.duplicated().any()
            or table.ordinal.tolist() != list(range(1, 115))
            or table[["arm", "seed", "slope", "surface"]].to_dict("records") != plan["schedule"]
        ):
            raise ValueError("Different methods, order, or failed denominator")
        if expected is None:
            expected = plan["schedule"]
        if expected != plan["schedule"]:
            raise ValueError("Different order between host sessions")
        for item in table.to_dict("records"):
            d = folder / item["uid_path"]
            rows, raw, guard, data = read_stream(d)
            if (
                item["receipt_sha256"] != sha256_file(d / "execution.json")
                or data["code"] != plan["code"]
                or item["run_uid"] != data["identity"]["evidence"]["run_uid"]
                or data["identity"]["sha256"] != item["weight"]
                or data["score"]["status"] != item["status"]
                or data["controller"]["required_band"] != 0.80
                or data["controller"]["minimum_coverage"] != 0.95
                or data["controller"]["fixture_contact"] != item["surface"]
                or data["controller"]["fixture_slope"] != item["slope"]
                or item["force_pass"] != data["force_pass"]
            ):
                raise ValueError("Mismatched timed session " + str(d))
            score = rescore(rows, raw, guard, data)
            if version != "bench" and score != data["score"]:
                raise ValueError("New startup score failed to reproduce " + str(d))
            wait = next((r.get("fv04_terminal_watch") for r in rows if r.get("fv04_terminal_watch")), None)
            faults = [r for r in rows if r["phase"] == "FAULT"]
            first = faults[0] if faults else None
            if first and any(
                r.get("send_status") == "submitted" or r.get("student_prediction")
                for r in rows
                if r["tick_id"] > first["tick_id"]
            ):
                raise ValueError("Unexpected action after stop")
            end = score["primary"]["end_ns"]
            live = [
                r
                for r in rows
                if r.get("fv04") and end and score["primary"]["start_ns"] <= r["decision_anchor_ns"] < end
            ]
            gaps = np.diff([r["decision_anchor_ns"] for r in live])
            ages = [r[1] for r in raw if end and score["primary"]["start_ns"] <= r[2] < end]
            raw_gaps = np.diff(ages)
            in_window = bool(
                score["complete"]
                and data["validation"]["valid"]
                and score["primary"]["coverage"] >= 0.95
                and not data.get("failure")
            )
            final_pass = bool(
                in_window and score["primary"]["settled_ns"] and score["primary"]["in_band"] >= 0.8
            )
            if final_pass and not item["force_pass"]:
                raise ValueError("Cannot upgrade a failed original")
            gap = score["primary"].get("longest_gap_ns")
            if not end:
                diagnosis = "no_window"
            elif score["evidence_errors"]:
                diagnosis = "invalid_history"
            elif gap is not None and gap > 10_000_000:
                diagnosis = "native_gap"
            elif score["within_window_fault"]:
                diagnosis = "interrupted"
            elif not in_window:
                diagnosis = "other_incomplete"
            elif not item["reachable_by_angle"]:
                diagnosis = "unreachable"
            elif not final_pass:
                diagnosis = "tracking"
            else:
                diagnosis = "passed"
            extra = {
                "version": version,
                "controls": len(rows),
                "native": len(raw),
                "fault_rows": len(faults),
                "fault_before_end_ms": (end - first["decision_anchor_ns"]) * 1e-6 if end and first else None,
                "max_period_ms": gaps.max() * 1e-6 if len(gaps) else None,
                "max_raw_interval_ms": raw_gaps.max() * 1e-6 if len(raw_gaps) else None,
                "monitored": bool(wait),
                "reserved_ns": wait["required_ns"] if wait else None,
                "available_ns": wait["available_ns"] if wait else None,
                "shutdown_closed": (data.get("shutdown") or {}).get("transport_closed"),
                "checked_window": in_window,
                "checked_pass": final_pass,
                "classification": diagnosis,
            }
            frames.append({**item, **extra})
        print(version, "audited", len(table), flush=True)
    df = pd.DataFrame(frames)
    if df.run_uid.duplicated().any() or not df.groupby("ordinal").weight.nunique().eq(1).all():
        raise ValueError("Duplicate run or different benchmark checkpoint")
    return df


def export(root, out, runs, writer):
    df = audit(root)
    if not set(df.weight).issubset(runs.best_sha256):
        raise ValueError("Unexpected startup origin")
    writer(df, out / "startup.csv")
    writer(controls_039(root / "start-bench/run_039"), out / "startup_counterexamples.csv")
    for keys, name in [
        (["version"], "versions"),
        (["version", "surface", "slope"], "conditions"),
        (["version", "arm", "slope"], "sources"),
    ]:
        stats = df.groupby(keys, as_index=False).agg(
            n=("ordinal", "size"),
            windows=("checked_window", "sum"),
            pass_count=("checked_pass", "sum"),
            watched=("monitored", "sum"),
            peak_fault_rows=("fault_rows", "max"),
            worst_period_ms=("max_period_ms", "max"),
            worst_raw_gap_ms=("max_raw_interval_ms", "max"),
            mean_band=("band", "mean"),
            diagnostic_mae_N=("observed_mae_N", "mean"),
            replayed=("replayed", "sum"),
            confirmed=("submitted", "sum"),
        )
        writer(stats, out / f"startup_{name}.csv")
    return (
        df.groupby("version")[["checked_window", "checked_pass", "force_pass", "monitored"]]
        .sum()
        .to_dict("index")
    )
