"""Inspect later observations only while each registered absolute reference was still in effect."""

import csv
import json
from pathlib import Path

RUN = Path(__file__).resolve().parent.parent / "runs/probe_04"


def read_late():
    """Choose nearest source samples, restricted to the successful constant-reference exposure."""
    ticks = [json.loads(s) for s in (RUN / "stream/control.jsonl").read_text().splitlines()]
    raw = [json.loads(s) for s in (RUN / "stream/raw_force.jsonl").read_text().splitlines()]
    attempts = list(csv.DictReader((RUN / "report/attempts.csv").read_text().splitlines()))
    results = []
    for a in attempts:
        tag = a["action"]
        at, end = int(a["decision_ns"]), int(a["hold_until_ns"])
        origin = next(t for t in ticks if t["tick_id"] == int(a["tick_id"]))
        state = origin["probe"]["start_state"]
        qs = [
            t
            for t in ticks
            if (t.get("probe") or {}).get("request_id") == a["request_id"]
            and t["probe"]["stage"] == "hold"
            and t["feedback_valid"]
            and t["decision_anchor_ns"] < end
        ]
        fs = [r for r in raw if r["is_valid"] and at < r["timestamp_ns"] < end]
        data = {}
        for h in (100, 200, 280, 320, 340, 360, 380):
            target = at + h * 1_000_000
            if target >= end:
                continue
            q = min(qs, key=lambda r: abs(r["joint_receive_timestamp_ns"] - target))
            f = min(fs, key=lambda r: abs(r["timestamp_ns"] - target))
            qerr = (q["joint_receive_timestamp_ns"] - target) / 1e6
            ferr = (f["timestamp_ns"] - target) / 1e6
            if abs(qerr) > 12 or abs(ferr) > 2.5:
                continue
            data[h] = {
                "delta_angle_deg": q["q_measured_deg"] - origin["q_measured_deg"],
                "delta_left_N": f["values"]["left.normal_force"] - state["left_N"],
                "delta_right_N": f["values"]["right.normal_force"] - state["right_N"],
                "force_source_ns": f["timestamp_ns"],
                "angle_receive_ns": q["joint_receive_timestamp_ns"],
                "force_offset_ms": ferr,
                "angle_offset_ms": qerr,
            }
        results.append(
            {"action": tag, "cutoff_since_anchor_ms": (end - at) / 1e6, "start_state": state, "labels": data}
        )
    return results


if __name__ == "__main__":
    print(json.dumps(read_late(), indent=2))
