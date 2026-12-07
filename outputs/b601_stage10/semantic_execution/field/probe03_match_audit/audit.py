"""Check probe_03 start-state spans from raw streams and the original scoring code without modifying the run."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT / "examples/force_student"))

from stage9a_response import MATCH, ProbeTrial, read_manifest  # noqa: E402

from lerobot.force_control.trace import validate_trace  # noqa: E402


def read(path):
    """Open an original JSON artifact without modifying its encoding or contents."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def audit():
    """Compare independent raw reconstruction, online state and the frozen Stage 9A history/decision."""
    root = HERE.parent / "runs/probe_03"
    report = root / "report"
    source = root / "stream"
    manifest_path = report / "probe_manifest.json"
    man = read(manifest_path)
    config = read(report / "response_config.json")["response"]
    session = read(root / "session.json")
    (meta,) = man["trials"]
    assert session["profile"]["match_max_span"] == man["match_max_span"]
    verified = validate_trace(source)
    assert verified["valid"], verified["errors"]
    ctl = [json.loads(line) for line in (source / "control.jsonl").read_text().splitlines()]
    raw = [json.loads(line) for line in (source / "raw_force.jsonl").read_text().splitlines()]
    ticks = pd.read_parquet(report / meta["ticks"])
    native = pd.read_parquet(report / meta["native_force"])
    trial = ProbeTrial.read(ticks, native, max_gap_ms=config["max_control_gap_ms"])
    _, final = read_manifest(manifest_path, config)
    origins = []
    for spec in meta["probes"]:
        row = next(
            r
            for r in ctl
            if r.get("tick_id") == spec["tick_id"]
            and (r.get("probe_registration") or {}).get("request_id") == spec["request_id"]
        )
        anchor = row["decision_anchor_ns"]
        candidates = sorted(
            (
                r
                for r in raw
                if r["is_valid"]
                and anchor - 20_000_000 < r["timestamp_ns"] <= anchor
                and r["arrival_timestamp_ns"] <= anchor
            ),
            key=lambda r: (r["timestamp_ns"], r["sequence"]),
        )
        first, last = candidates[0], candidates[-1]
        assert last["sequence"] == row["force_sequence"]
        dtime = (last["timestamp_ns"] - first["timestamp_ns"]) / 1e9
        forces = [last["values"][k] for k in ("left.normal_force", "right.normal_force")]
        trends = [
            (last["values"][k] - first["values"][k]) / dtime
            for k in ("left.normal_force", "right.normal_force")
        ]
        sign = row["close_sign"]
        raw_state = [
            *forces,
            sign * row["q_measured_deg"],
            *trends,
            sign * (row["q_prev_sent_deg"] - row["q_measured_deg"]),
        ]
        history, _, _, detail = trial.probe(
            {
                **spec,
                "minimum_distinct_command_deg": meta["minimum_distinct_command_deg"],
                "external_intervention_intervals_ns": meta["external_intervention_intervals_ns"],
            },
            config,
        )
        scorer_state = [*history.baseline, *history.force_trend_n_s, history.state[2]]
        live = row["probe"]["start_state"]
        assert np.allclose(raw_state, [live[k] for k in MATCH], atol=1e-10, rtol=0)
        origins.append(
            {
                "action": spec["action"],
                "tick": spec["tick_id"],
                "at_ns": anchor,
                "online_state": live,
                "raw_state": dict(zip(MATCH, raw_state, strict=True)),
                "scorer_state": dict(zip(MATCH, map(float, scorer_state), strict=True)),
                "first_force_20ms": [first["sequence"], first["timestamp_ns"], first["arrival_timestamp_ns"]],
                "last_force_20ms": [last["sequence"], last["timestamp_ns"], last["arrival_timestamp_ns"]],
                "actual_trend_span_ms": dtime * 1000,
                "online_outside_absolute_start_bands": row["probe"]["out_of_band"],
                "before_cross_action_match": [
                    {"horizon_ms": x["horizon_ms"], "status": x["status"]} for x in detail
                ],
            }
        )
    spans = []
    for key in MATCH:
        orig = float(np.ptp([r["online_state"][key] for r in origins]))
        offline = float(np.ptp([r["scorer_state"][key] for r in origins]))
        limit = man["match_max_span"][key]
        spans.append(
            {
                "quantity": key,
                "online_span": orig,
                "scorer_span": offline,
                "registered_limit": limit,
                "exceeds_in_both": orig > limit and offline > limit,
            }
        )
    files = [
        source / "manifest.json",
        source / "control.jsonl",
        source / "raw_force.jsonl",
        root / "session.json",
        root / "probe_requests.jsonl",
        manifest_path,
        report / "response_config.json",
        report / meta["ticks"],
        report / meta["native_force"],
        report / "origin_audit.csv",
    ]
    return {
        "run_uid": meta["run_uid"],
        "trace_verified": True,
        "origins": origins,
        "group_match_spans": spans,
        "original_read_manifest_counts": dict(Counter(x["status"] for x in final)),
        "source_files_sha256": {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files
        },
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
