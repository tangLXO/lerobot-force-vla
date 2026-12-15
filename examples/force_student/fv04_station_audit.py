"""Audit startup timing before the first Owner attempt. No hardware or inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from fv04_bench import ROOT, revision, save_json
from fv04_observed import passive, read
from fv04_transfer import events

from lerobot.force_student.fv04_scoring import Window, score_attempt
from lerobot.force_student.pilot_data import sha256_file


def timing(folder):
    """Bound remaining time using the first native arrival. Sensor setup itself was not timed."""
    token = read(folder / "physical-consumed.json")
    approve = read(folder / "approval.json")
    d = folder / token["session"]
    v = read(d / "execution.json")
    cfg = v["controller"]
    rows, raw, m = events(d / "trace")
    meta = m["metadata"]
    authority = meta["student_grasp_permission"]["stamp"]
    p = meta["student_observation_context"]
    uid = m["run_uid"]
    mock = read(folder / approve["mock_receipt"])
    if (
        not v["physical"]
        or mock["physical"]
        or not mock["window_pass"]
        or cfg != mock["controller"]
        or cfg != read(d / "preflight.json")
        or cfg["revision"] != v["code"]
        or approve["code"] != v["code"]
        or approve["sha256"] != cfg["policy"]["sha256"]
        or cfg["safety"] != meta["config"]["safety"]
        or cfg["policy"] != meta["student_checkpoint"]
        or p["checkpoint_sha256"] != approve["sha256"]
        or v["identity"]["sha256"] != approve["sha256"]
        or m["run_uid"] != v["validation"]["run_uid"]
        or (rows and v["identity"]["evidence"]["run_uid"] != uid)
        or not raw
        or p["stamp"]["source_ns"] != authority["source_ns"]
        or p["stamp"]["valid_until_ns"] != authority["valid_until_ns"]
        or p["stamp"]["attempt"] != authority["attempt"]
        or token["target"] != cfg["score"]["target_n"]
        or token["approval"] != sha256_file(folder / "approval.json")
        or token["passive"] != sha256_file(folder / "open-passive.json")
        or any(sha256_file(d / "trace" / file) != h for file, h in v["stream_sha256"].items())
        or v["score"] != score_attempt(rows, raw, Window(**cfg["score"]), v["identity"])
    ):
        raise ValueError("Inconsistent evidence, timing or authorization")
    if cfg.get("teacher") and (
        not approve.get("teacher_limits")
        or cfg["teacher"] != meta["config"]["teacher"]
        or [cfg["gripper_profile"]] != meta["config"]["b601"]["control"]["profiles"]
        or cfg["settings_sha256"] != approve["settings_sha256"]
    ):
        raise ValueError("Mismatch with the authorized Teacher station")
    first = min(r[2] for r in raw)
    elapsed = first - authority["source_ns"]
    left = authority["valid_until_ns"] - first
    required = cfg["supported"]["approach_ns"] + cfg["score"]["duration_ns"]
    early = not rows
    if early and (
        v["failure"] != "ValueError('Grant shorter than approach and hold')"
        or v["shutdown"]["owner_start_attempted"] is not False
        or not v["shutdown"]["transport_closed"]
        or v["shutdown"]["fault_disposition"] is not None
        or v["score"]["status"] != "not_started"
        or v["window_pass"]
        or v["force_pass"]
        or v["validation"]["valid"]
        or v["identity"]["evidence"]["run_uid"] is not None
        or m["terminal_state"] != "DISABLED"
        or m["complete"]
        or v["rows"] != 0
        or v["score"]["accepted"]
        or v["replay_equal"]
        or left >= required
        or m["files"]["control.jsonl"]["size_bytes"] != 0
        or meta["shutdown_evidence"] != v["shutdown"]
    ):
        raise ValueError("Unexpected pre-Owner result")
    pre = read(folder / "open-passive.json")
    post = read(folder / "post-stop.json")
    choices = [passive(record) for record in (pre, post)]
    return {
        "attempt": folder.name,
        "revision": v["code"],
        "profile": cfg["profile"],
        "authority_to_first_arrival_ms": elapsed / 1e6,
        "remaining_at_most_ms": left / 1e6,
        "required_ms": required / 1e6,
        "before_grant_ms": (authority["source_ns"] - pre["raw_force"][-1]["arrival_timestamp_ns"]) / 1e6,
        "time_of_control_onset_known": bool(rows),
        "owner_started": bool(rows),
        "physical_start_attempts": 1,
        "movement_trials": int(any(r["send_status"] == "submitted" for r in rows)),
        "contact": bool(v["score"]["contact_ns"]),
        "controls": len(rows),
        "native": len(raw),
        "score": v["score"]["status"],
        "student": v["score"]["accepted"],
        "valid_trace": v["validation"]["valid"],
        "complete_manifest": m["complete"],
        "failure": v.get("failure"),
        "transport_closed": v["shutdown"]["transport_closed"],
        "before_q": choices[0]["gripper_last_deg"],
        "after_q": choices[1]["gripper_last_deg"],
        "pre_and_post_seven_disabled": all(c["observed_seven_disabled"] for c in choices),
        "post_raw": len(post["raw_force"]),
        "post_mean_N": sum(
            (q["values"]["left.normal_force"] + q["values"]["right.normal_force"]) * 0.5
            for q in post["raw_force"]
        )
        / len(post["raw_force"]),
        "token_sha256": sha256_file(folder / "physical-consumed.json"),
        "approval_sha256": token["approval"],
        "pre_sha256": token["passive"],
        "post_sha256": sha256_file(folder / "post-stop.json"),
        "receipt_sha256": sha256_file(d / "execution.json"),
        **v["stream_sha256"],
    }


def loopback(folder):
    """Retain ABBA order and all runs including timeouts."""
    rows = []
    for i, label in enumerate(("station", "old", "old", "station"), 1):
        file = folder / f"{i}-{label}.jsonl"
        raw = [json.loads(s) for s in file.read_bytes().splitlines()]
        if len(raw) != 4 or any(
            q["legacy_imports"] != (label == "old") or q["hardware"] or q["motor_commands"] or not q["clean"]
            for q in raw
        ):
            raise ValueError("Unverified loopback batch")
        for j, q in enumerate(raw, 1):
            if q["ordinal"] != j:
                raise ValueError("Unverified startup ordering")
            rows.append({"block": i, "input_sha256": sha256_file(file), **q})
    frame = pd.DataFrame(rows)
    if frame.code.nunique() != 1:
        raise ValueError("Mixed protocol code")
    return frame


def station_audit(root, out):
    dirs = sorted(d.parent for d in (root / "field").glob("*/physical-consumed.json"))
    df = pd.DataFrame([timing(d) for d in dirs])
    df.to_csv(out / "station_timing.csv", index=False, lineterminator="\n")
    report = {"analysis_revision": revision(), "started": int(df.owner_started.sum()), "consumed": len(df)}
    arm = loopback(root / "spawn-abba")
    arm.to_csv(out / "spawn.csv", index=False, lineterminator="\n")
    report["loopback"] = (
        arm.groupby("legacy_imports").first_arrival_ms.agg(["count", "min", "median", "max"]).to_dict("index")
    )
    save_json(out / "station_timing.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    p.add_argument("--out", type=Path, required=True)
    options = p.parse_args()
    options.out.mkdir(parents=True, exist_ok=False)
    print(station_audit(options.root, options.out))
