"""Verify deployed input hashes and limits directly on every B23 feedback trace."""

import bisect
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.force_student.fv04 import features
from lerobot.force_student.fv04_online import History, digest
from lerobot.force_student.fv05_live import live_features


def read(path):
    """Read one existing JSON receipt."""
    return json.loads(path.read_bytes())


torch.set_num_threads(1)
out = Path(__file__).resolve().parent
site = out.parent / "B23-04"
old_ns = []
new_ns = []
limits = None
rows = []

for i in range(1, 33):
    station = site / f"F{i:03}"
    folder = (station if i != 1 else site.parent / "B23-02" / "F001") / "physical-01"
    audit = read(station / "audit.json")
    run = read(folder / "execution.json")
    q = folder / "trace"
    manifest = read(q / "manifest.json")
    cfg = manifest["metadata"]["config"]
    assert cfg["backend"] == "b601" and not cfg["dry_run"] and cfg["allow_motion"] and run["physical"]
    assert manifest["run_uid"] == audit["uid"] and manifest["complete"] == audit["complete"]
    if limits is None:
        limits = cfg["safety"]
    assert cfg["safety"] == limits
    raw = [
        (
            s["sequence"],
            s["timestamp_ns"],
            s["arrival_timestamp_ns"],
            s["values"]["left.normal_force"],
            s["values"]["right.normal_force"],
        )
        for s in map(json.loads, (q / "raw_force.jsonl").open("rb"))
        if s["is_valid"]
    ]
    ts = [z[1] for z in raw]
    h = History()
    old = []
    new = []
    successful = []
    for r in map(json.loads, (q / "control.jsonl").open("rb")):
        if r.get("feedback_stage") == "force_feedback" and r["send_status"] == "submitted":
            assert not r["safety_override"]
            if audit["method"] != "T":
                assert not r["teacher_active"]
            assert abs(r["q_candidate_deg"] - r["q_after_safety_deg"]) < 1e-5
            assert abs(r["u_limited_deg_s"] - r["u_raw_deg_s"]) < 1e-4
            successful.append(abs((r["q_sent_deg"] - r["q_prev_sent_deg"]) - r["delta_raw_deg"]))
        if "fv04" not in r or audit["method"] == "T":
            continue
        if h.identity and h.identity[-1] != r["target_version"]:
            h.target_edge(r["target_version"])
        h.observe(r)
        pred = r.get("student_prediction")
        if pred:
            t = r["decision_anchor_ns"]
            b = h.batch(r, raw[bisect.bisect_right(ts, t - 200_000_000) : bisect.bisect_right(ts, t)])
            t0 = time.perf_counter_ns()
            x = features(b)
            t1 = time.perf_counter_ns()
            y = live_features(b)
            t2 = time.perf_counter_ns()
            old.append(t1 - t0)
            new.append(t2 - t1)
            assert digest(x) == pred["feature_sha256"] == digest(y), (i, r["tick_id"])
        if r["phase"] != "FAULT":
            h.commit(r)
    old_ns += old
    new_ns += new
    assert len(successful) == audit["accepted"]
    rows.append(
        {
            "number": i,
            "version": audit["version"],
            "inputs": len(new),
            "submitted": len(successful),
            "max_encoding_deg": max(successful),
            "safety_changes": 0,
            "orig_p99_ms": np.percentile(old, 99) / 1e6 if old else None,
            "fast_p99_ms": np.percentile(new, 99) / 1e6 if new else None,
        }
    )
    print(i, len(new), len(successful), flush=True)
with (out / "features.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
data = {
    "count": len(new_ns),
    "matched": len(new_ns),
    "submitted": sum(r["submitted"] for r in rows),
    "max_encoding_deg": max(r["max_encoding_deg"] for r in rows),
    "p50_p99_ms": {
        "old": (np.percentile(old_ns, [50, 99]) / 1e6).tolist(),
        "new": (np.percentile(new_ns, [50, 99]) / 1e6).tolist(),
    },
    "settings": limits,
}
(out / "features.json").write_text(json.dumps(data, indent=2), encoding="utf8")
print(data)
