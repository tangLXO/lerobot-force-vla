"""Read-only handover forensics on the one physical FV04 attempt and older supported 5 N traces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from fv04_bench import ROOT, revision, save_json
from fv04_evaluate import checkpoint
from fv04_transfer import events

from lerobot.force_control.trace import validate_trace
from lerobot.force_student.fv04 import features, load_policy
from lerobot.force_student.fv04_online import History, SingleTarget, SupportedWindow, valid_observation
from lerobot.force_student.fv04_scoring import Window, score_attempt
from lerobot.force_student.pilot_data import sha256_file


def read(path):
    return json.loads(path.read_bytes())


def readback(directory, out):
    attempt = directory / "physical-01"
    trace = attempt / "trace"
    document = read(attempt / "execution.json")
    policy = document["identity"]
    controls, samples, m = events(trace)
    if (
        not document["physical"]
        or m["complete"]
        or not validate_trace(trace, require_complete=False)["valid"]
    ):
        raise ValueError("Unexpected trial identity or failed forensic verification")
    before, after = (read(directory / name) for name in ("open-passive.json", "post-stop.json"))
    if any(
        not a.get("final_disabled_observed")
        or not a["angle_resources_released"]
        or not a["force_resources_released"]
        or a["motor_commands"] != 0
        or len(a["angle_batches"][-1]["feedback"]) != 7
        or any(j["status_code"] != 0 for j in a["angle_batches"][-1]["feedback"])
        for a in (before, after)
    ):
        raise ValueError("Unverified pre/post state")
    token = read(directory / "physical-consumed.json")
    if (
        token["approval"] != sha256_file(directory / "approval.json")
        or token["passive"] != sha256_file(directory / "open-passive.json")
        or any(sha256_file(trace / name) != h for name, h in document["stream_sha256"].items())
    ):
        raise ValueError("Changed attempt evidence")
    window = Window(**document["controller"]["score"])
    score = score_attempt(controls, samples, window, policy)
    if score != document["score"] or score["evidence_errors"] or score["first_submit_ns"] is not None:
        raise ValueError("Incorrect or unbound handover")
    (reset,) = (q for q in controls if q.get("feedback_stage") == "reset")
    if any(q.get("student_prediction") is not None for q in controls):
        raise ValueError("Recheck candidate exposure")
    edge = score["contact_ns"]
    onset = score["contact_available_ns"]
    each = SupportedWindow(**document["controller"]["supported"])
    controller = SingleTarget()
    controller.context = SimpleNamespace(supported=each)
    controller.end_ns = controls[0]["decision_anchor_ns"] + each.approach_ns
    owner = SimpleNamespace(
        config=SimpleNamespace(left_feature="left", right_feature="right"),
        safety=SimpleNamespace(config=SimpleNamespace(**document["controller"]["safety"])),
    )
    first_fault = None
    df = pd.DataFrame(samples, columns=["sequence", "source_ns", "arrival_ns", "left_N", "right_N"])
    df["t_ms"] = (df.source_ns - edge) / 1e6
    df["mean_N"] = df[["left_N", "right_N"]].mean(axis=1)
    for i, t, a, lft, rgt in samples:
        if a >= score["reset_ns"]:
            controller.aligned = score["reset_ns"]
        try:
            controller.guard_native(
                SimpleNamespace(
                    is_valid=True,
                    sequence=i,
                    timestamp_ns=t,
                    arrival_timestamp_ns=a,
                    values={"left": lft, "right": rgt},
                ),
                owner,
            )
        except ValueError as e:
            first_fault = (i, t, a, (lft + rgt) / 2, str(e))
            break
    if not first_fault:
        raise ValueError("Failed to reproduce the native stop")
    i, t, a, force, reason = first_fault
    faults = [q for q in controls if q["phase"] == "FAULT"]
    if (
        controller.first_touch[:2] != (onset, edge)
        or reason
        not in ("Contact lost during supported feedback", "Native force below supported contact criterion")
        or "Contact lost during supported feedback" not in faults[0]["failure_reason"]
        or not score["reset_ns"] < a <= faults[0]["decision_anchor_ns"]
    ):
        raise ValueError("Trigger order mismatch")
    submitted = [q for q in controls if q["send_status"] == "submitted"]
    shutdown = document["shutdown"]
    disposition = shutdown["fault_disposition"]
    if not (
        shutdown["transport_closed"]
        and disposition["disabled_feedback_observed"]
        and disposition["action"] == "disable_gripper"
        and disposition["per_joint_results"][0]["feedback"]["status_code"] == 0
    ):
        raise ValueError("Unconfirmed stop")
    witness = {
        "code": document["code"],
        "audit_revision": revision(),
        "method": policy["method"],
        "weight": policy["sha256"],
        "target_N": window.target_n,
        "outcome": score["status"],
        "attempts": 1,
        "completed_windows": 0,
        "count_as_failure": True,
        "controller_submissions": score["accepted"],
        "actuator_ack": "unknown",
        "scoring": document["controller"]["score"],
        "rows": len(controls),
        "valid_native": len(samples),
        "ordinary_submissions": len(submitted),
        "precontact_submissions": sum(q.get("feedback_stage") == "pre_contact" for q in submitted),
        "force_feedback_by_teacher": sum(bool(q.get("teacher_active")) for q in submitted),
        "reset_tick": reset["tick_id"],
        "last_success": submitted[-1]["tick_id"],
        "fault_rows": [q["tick_id"] for q in faults],
        "fault_message": faults[0]["failure_reason"],
        "decisions_with_prediction": sum(q.get("student_prediction") is not None for q in controls),
        "whole_attempt_band": score["primary"]["in_band"],
        "diagnostic_mae_N": score["diagnostic"]["observed_mae_N"],
        "coverage": score["primary"]["coverage"],
        "max_left_N": float(df.left_N.max()),
        "max_right_N": float(df.right_N.max()),
        "max_mean_N": float(df.mean_N.max()),
        "first_contact": int(reset["fv04"]["contact_sequence"]),
        "first_low_reconstructed": i,
        "low_mean_N": force,
        "next_mean_N": float(df.loc[df.sequence == i + 1, "mean_N"].item()),
        "timeline_ms_from_contact_source": {
            "contact_available": (onset - edge) / 1e6,
            "alignment_decision": (reset["decision_anchor_ns"] - edge) / 1e6,
            "reset_write_complete": (reset["per_joint_results"][0]["write_completed_ns"] - edge) / 1e6,
            "reset_submit": (score["reset_ns"] - edge) / 1e6,
            "low_source": (t - edge) / 1e6,
            "low_available": (a - edge) / 1e6,
            "fault": (faults[0]["decision_anchor_ns"] - edge) / 1e6,
            "disable_requested": (disposition["send_start_ns"] - edge) / 1e6,
            "disabled_feedback": (
                disposition["per_joint_results"][0]["feedback"]["receive_timestamp_ns"] - edge
            )
            / 1e6,
        },
        "reset": {
            k: reset[k]
            for k in (
                "q_prev_sent_deg",
                "q_measured_deg",
                "q_candidate_deg",
                "q_after_safety_deg",
                "q_sent_deg",
                "clip_flags",
                "force_left_N",
                "force_right_N",
            )
        },
        "reset_lead_deg": reset["q_sent_deg"] - reset["q_measured_deg"],
        "hardware_feedback_status_code": 0,
        "transport_closed": shutdown["transport_closed"],
        "stop_readback_all_seven_disabled": True,
        "before": before["analysis"]["phase_results"]["baseline"]["terminal_half_median"],
        "after": after["analysis"]["phase_results"]["baseline"]["terminal_half_median"],
        "originals": {
            p.relative_to(directory).as_posix(): sha256_file(p)
            for p in (
                *sorted(directory.glob("passive-*.json")),
                directory / "open-passive.json",
                directory / "post-stop.json",
                attempt / "execution.json",
                attempt / "preflight.json",
                trace / "raw_force.jsonl",
                trace / "control.jsonl",
                trace / "manifest.json",
                directory / "physical-consumed.json",
            )
        },
    }
    save_json(out / "field_receipt.json", witness)
    return witness


def legacy_inputs(folder):
    """Explicitly bracket the unavailable write time. Never promote either proxy clock to a wire receipt."""
    rows, raw, m = events(folder)
    data = []
    for clock in ("send_start_ns", "send_end_ns"):
        hist = History()
        xx = []
        meta = []
        for q in rows:
            if not valid_observation(q) or q.get("send_status") != "submitted" or q["phase"] == "FAULT":
                hist = History()
                continue
            (j,) = q["per_joint_results"]
            if (
                j["status"] != "success"
                or j["submitted_deg"] != q["q_sent_deg"]
                or j["send_end_ns"] > q["send_end_ns"]
                or q["safety_override"]
            ):
                raise ValueError("Unknown legacy command")
            hist.observe(q)
            if q.get("feedback_stage") == "force_feedback" and hist.commands:
                t = q["decision_anchor_ns"]
                visible = [v for v in raw if t - 200_000_000 < v[1] <= t and v[2] <= t]
                xx.append(features(hist.batch(q, visible))[0])
                meta.append([q["tick_id"], q["force_mean_N"], q["q_sent_deg"] - q["q_prev_sent_deg"]])
            hist.commands.append((q[clock], q["tick_id"], q["q_sent_deg"]))
        data.append(np.stack(xx))
    return data, np.array(meta), m


def history5(root, recordings, out):
    net, _, _ = load_policy(checkpoint(root / "main/pilot", "MLP-Summary_s42", "best")[0])
    contrasts = []
    for folder in sorted(recordings.glob("0*/run/stream")):
        data, meta, manifest = legacy_inputs(folder)
        early, late = (net.predict(x) for x in data)
        f = meta[:, 1]
        high = f > 5.35
        low = f < 4.65
        contrasts.append(
            {
                "run": folder.parents[1].name,
                "n": len(f),
                "high": high.sum(),
                "under": low.sum(),
                "high_open": (high & (late < 0)).sum(),
                "under_close": (low & (late > 0)).sum(),
                "high_open_both": (high & (early < 0) & (late < 0)).sum(),
                "in_band_median_delta_deg": np.median(late[~(high | low)]),
                "observed_action_difference_mae_deg": abs(late - meta[:, 2]).mean(),
                "max_clock_sensitivity_deg": abs(early - late).max(),
                "sign_disagreement": (np.sign(late) != np.sign(early)).sum(),
                "command_sha": manifest["files"]["control.jsonl"]["sha256"],
                "raw_sha": manifest["files"]["raw_force.jsonl"]["sha256"],
            }
        )
    table = pd.DataFrame(contrasts)
    if len(table) != 8:
        raise ValueError("Missing original 5 N sessions")
    table.to_csv(out / "approach_replay.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    result = readback(args.root / "field/20261215-bottle-body-01", args.output)
    history5(args.root, args.source / "outputs/student_closed_loop_20261117", args.output)
    print(result["outcome"], result["timeline_ms_from_contact_source"])


if __name__ == "__main__":
    main()
