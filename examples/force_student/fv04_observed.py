"""Local read-only verification of a granted attempt. Never manipulates a transport, motor or recording."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from fv04_bench import ROOT, revision, save_json
from fv04_owner import audit_inputs
from fv04_station_model import SYNTHETIC, station_model
from fv04_transfer import events

from lerobot.force_control.trace import validate_trace
from lerobot.force_student.fv04_scoring import Window, native_limits, score_attempt
from lerobot.force_student.pilot_data import sha256_file


def read(path):
    return json.loads(path.read_bytes())


def passive(d):
    checked = d["angle_batches"]
    if (
        not d.get("final_disabled_observed")
        or d.get("motor_commands") != 0
        or d.get("error")
        or d.get("cleanup_errors")
        or not d.get("angle_resources_released")
        or not d.get("force_resources_released")
        or d["force_overflow"]
        or any(q["status_code"] != 0 for b in checked for q in b["feedback"])
        or any(len(b["feedback"]) != 7 for b in (checked[0], checked[-1]))
    ):
        raise ValueError("Unverified stopped state")
    six = [v for b in checked for v in b["feedback"] if v["name"] == "gripper"]
    return {
        "batches": len(checked),
        "observed_seven_disabled": True,
        "transport_released": True,
        "passive_commands": 0,
        "gripper_last_deg": six[-1]["position_deg"],
    }


def audit(root, directory):
    torch.set_num_threads(1)
    token = read(directory / "physical-consumed.json")
    session = directory / token["session"]
    trace = session / "trace"
    approval = read(directory / "approval.json")
    pre = read(directory / "open-passive.json")
    post = read(directory / "post-stop.json")
    v = read(session / "execution.json")
    key = v["controller"]["policy"]["training_source"]
    _, digest, net = station_model(root, key)
    if key == SYNTHETIC and (
        approval.get("training_source") != key or approval.get("authorize_synthetic_summary") is not True
    ):
        raise ValueError("Station scope mismatch")
    mock = read(directory / approval["mock_receipt"])
    rows, raw, manifest = events(trace)
    full = [json.loads(line) for line in (trace / "raw_force.jsonl").read_bytes().splitlines()]
    cfg = v["controller"]
    if (
        not v["physical"]
        or token["target"] != 5.0
        or not mock["window_pass"]
        or mock["physical"]
        or cfg != mock["controller"]
        or cfg != read(session / "preflight.json")
        or token["approval"] != sha256_file(directory / "approval.json")
        or token["passive"] != sha256_file(directory / "open-passive.json")
        or any(sha256_file(trace / k) != h for k, h in v["stream_sha256"].items())
        or approval["code"] != v["code"]
        or approval["sha256"] != digest
        or digest != v["identity"]["sha256"]
        or not validate_trace(trace, require_complete=False)["valid"]
        or manifest["metadata"]["student_checkpoint"] != net.identity
        or v["identity"]["evidence"]["run_uid"] != manifest["run_uid"]
    ):
        raise ValueError("Unverified single-use trial or altered evidence")
    win = Window(**cfg["score"])
    policy = v["identity"]
    if "native_guard" in policy and policy["native_guard"] != native_limits(manifest["metadata"], full):
        raise ValueError("Mismatch in native stream safety evidence")
    score = score_attempt(rows, raw, win, policy)
    checked = audit_inputs(rows, raw, net)
    if score != v["score"] or len(checked) != v["replay_equal"]:
        raise ValueError("Changed scoring or replay")
    active = [r for r in rows if r["send_status"] == "submitted"]
    fault = next((r for r in rows if r["phase"] == "FAULT"), None)
    trigger = next((r["fv04_first_native_failure"] for r in rows if "fv04_first_native_failure" in r), None)
    accepted = [r for r in active if r.get("gripper_action_source") == "student"]
    reset = next((r for r in active if r.get("feedback_stage") == "reset"), None)
    if any(r.get("feedback_stage") == "force_feedback" and r.get("teacher_active") for r in rows):
        raise ValueError("Unexpected Teacher control")
    if fault and any(r["tick_id"] > fault["tick_id"] for r in active):
        raise ValueError("Post-stop action")
    shutdown = v.get("shutdown") or {}
    result = {
        "attempt": directory.name,
        "code": v["code"],
        "audit": revision(),
        "target_N": token["target"],
        "weight": digest,
        "method": net.identity["method"],
        "attempts": 1,
        "raw_pairs": len(raw),
        "control_rows": len(rows),
        "manifest_complete": manifest["complete"],
        "max_mean_N": max((x[3] + x[4]) * 0.5 for x in raw),
        "left_peak_N": max(x[3] for x in raw),
        "right_peak_N": max(x[4] for x in raw),
        "precontact": sum(r.get("feedback_stage") == "pre_contact" for r in active),
        "teacher_force": 0,
        "verified_prediction_count": len(checked),
        "student_submitted": len(accepted),
        "scored_submitted": score["accepted"],
        "reset_tick": reset["tick_id"] if reset else None,
        "reset_lead_deg": reset["q_sent_deg"] - reset["q_measured_deg"] if reset else None,
        "first_native_failure": trigger,
        "first_fault": fault["failure_reason"] if fault else None,
        "window_pass": v["window_pass"],
        "force_pass": v["force_pass"],
        "evidence_errors": score["evidence_errors"],
        "status": score["status"],
        "primary_coverage": score["primary"]["coverage"],
        "band": score["primary"]["in_band"],
        "build_ms": score["build_ms"],
        "diagnostic_mae_N": score["diagnostic"]["observed_mae_N"],
        "arm_lifted": False,
        "unsupported_hold": None,
        "before": passive(pre),
        "after": passive(post),
        "owner_closed": shutdown.get("transport_closed"),
        "disabled_status": (shutdown.get("fault_disposition") or {}).get("disabled_feedback_observed"),
        "hardware_ack": "unknown",
        "stream_sha256": v["stream_sha256"],
        "execution_sha256": sha256_file(session / "execution.json"),
        "precheck_sha256": token["passive"],
        "postcheck_sha256": sha256_file(directory / "post-stop.json"),
    }
    if score["contact_ns"]:
        result["relative_ms"] = {
            k: (score[k] - score["contact_ns"]) * 1e-6 if score.get(k) else None
            for k in (
                "contact_available_ns",
                "reset_decision_ns",
                "reset_ns",
                "control_granted_ns",
                "first_submit_ns",
                "first_angle_ns",
            )
        }
        for name, stamp in [
            ("first_force_ns", score["diagnostic"]["first_force_ns"]),
            ("fault", fault["decision_anchor_ns"] if fault else None),
        ]:
            result["relative_ms"][name] = (stamp - score["contact_ns"]) * 1e-6 if stamp else None
        if accepted:
            after = [
                (t - score["contact_ns"], (lft + rgt) * 0.5)
                for _, t, arr, lft, rgt in raw
                if t >= score["contact_ns"] and arr < score["primary"]["end_ns"]
            ]
            result["last_mean_N"] = after[-1][1] if after else None
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    p.add_argument("--attempt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = audit(args.root, args.attempt)
    save_json(args.out, report)
    print(report["status"], report["scored_submitted"], report["after"])
