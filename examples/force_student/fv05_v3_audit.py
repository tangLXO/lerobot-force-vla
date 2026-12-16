"""FV05 v3a read-only action audit of the two local FV05 archives (no hardware imports).

Pass --source <previous-checkout>/outputs/fv05. Files are bound to the v2 receipts in
research/tasks/FV-05-SAC-RWR. An unsubmitted feedback tick remains in the denominator.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parents[2] / "research/tasks/FV-05-SAC-RWR"
MS = 1_000_000
EPS_DEG = 1e-4


def checked(path: Path, expected: str, *, text=False) -> bytes:
    data = path.read_bytes()
    if text:
        data = data.replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return data


def sources(root: Path, batch: str):
    hashes = json.loads((EVIDENCE / "review/checksums.json").read_bytes())
    name = f"{batch}/evidence.json"
    evidence = json.loads(checked(EVIDENCE / name, hashes[name], text=True))

    def local(relative):
        path = (root / Path(relative).relative_to("outputs/fv05")).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Trace outside archive")
        return path

    for item in evidence["records"]:
        # The F001 trial's physical trace belongs to B23-02, while its audited result lives in B23-04.
        attempt = local(evidence["site"]) / f"F{item['n']:03d}"
        trace = local(item["directory"]) / "trace"
        result = json.loads(checked(attempt / "record.json", item["record"]))
        audit = json.loads(checked(attempt / "audit.json", result["audit"]))
        if not (
            result["evidence"] == "physical"
            and audit["backend"] == "b601"
            and audit["number"] == item["n"]
            and audit["uid"] == item["run"]
            and audit["parent"] == item["policy"]
        ):
            raise ValueError(f"Trial mismatch: {attempt}")
        yield audit, trace, item["evidence"]


def action(r: dict) -> dict:
    """Use only actual per-joint receipts. Absence of a post-Safety or driver value stays missing."""
    joint = next((j for j in r.get("per_joint_results", ()) if j["name"] == "gripper"), {})
    pred = (r.get("student_prediction") or {}).get("fv05", {})
    submitted = r["send_status"] == "submitted"
    if submitted and not (
        joint.get("status") == "success"
        and r.get("q_sent_deg") is not None
        and r["q_sent_deg"] == joint.get("submitted_deg")
        and joint.get("write_completed_ns") is not None
    ):
        raise ValueError("Submitted gripper lacks a matching successful write")
    reason = r.get("failure_reason") or joint.get("error") or ""
    timeout = bool(
        r.get("deadline_miss")
        or r.get("submission_deadline_miss")
        or any(key in reason.lower() for key in ("deadline", "expired", "timeout"))
    )
    prev = r.get("q_prev_sent_deg")

    def delta(q):
        return None if q is None or prev is None else (q - prev) * r["close_sign"]

    return {
        "tick": r["tick_id"],
        "scope": r.get("feedback_stage"),
        "phase": r.get("phase_before"),
        "source": r.get("gripper_action_source"),
        "stage": r.get("target_version"),
        "target_N": r.get("force_target_effective_N"),
        "t_ns": r.get("decision_anchor_ns"),
        "force_t_ns": r.get("force_timestamp_ns"),
        "arrival_ns": r.get("force_arrival_timestamp_ns"),
        "joint_rx_ns": r.get("joint_receive_timestamp_ns"),
        "write_ns": joint.get("write_completed_ns"),
        "send_end_ns": r.get("send_end_ns"),
        "deadline_ns": r.get("effective_send_deadline_ns"),
        "net_deg": pred.get("mean_deg"),
        "probe_deg": pred.get("perturb_deg"),
        "proposal_deg": r.get("delta_raw_deg"),
        "after_safety_deg": delta(r.get("q_after_safety_deg")),
        "after_driver_deg": delta(joint.get("clipped_deg")),
        "sent_deg": delta(r.get("q_sent_deg")) if submitted else None,
        "q_prev_sent_deg": prev,
        "q_candidate_deg": r.get("q_candidate_deg"),
        "q_after_safety_deg": r.get("q_after_safety_deg"),
        "q_driver_clipped_deg": joint.get("clipped_deg"),
        "q_sent_deg": r.get("q_sent_deg"),
        "measured_deg": r.get("q_measured_deg"),
        "left_N": r.get("force_left_N"),
        "right_N": r.get("force_right_N"),
        "force_valid": r.get("force_valid"),
        "feedback_valid": r.get("feedback_valid"),
        "reused": (r.get("feedback_reused") or {}).get("gripper"),
        "clip_flags": json.dumps(r.get("clip_flags"), separators=(",", ":")),
        "status": r["send_status"],
        "joint_status": joint.get("status"),
        "hardware_ack": r.get("hardware_ack"),
        "timeout": timeout,
        "override": r.get("safety_override"),
        "reason": reason,
        "next_read_delta_deg": None,
        "next_read_lag_ms": None,
    }


def annotate_readback(rows: list[dict]) -> None:
    """Compare adjacent distinct gripper reads across a write. Never cross a stage or fill a gap."""
    for a, b in zip(rows, rows[1:], strict=False):
        if (
            a["scope"] == b["scope"] == "force_feedback"
            and a["stage"] == b["stage"]
            and b["tick"] == a["tick"] + 1
            and a["status"] == "submitted"
            and a["feedback_valid"]
            and b["feedback_valid"]
            and a["reused"] is False
            and b["reused"] is False
            and a["measured_deg"] is not None
            and b["measured_deg"] is not None
            and a["joint_rx_ns"] is not None
            and b["joint_rx_ns"] is not None
            and a["joint_rx_ns"] < a["write_ns"] < b["joint_rx_ns"] <= b["t_ns"]
            and 0 < b["t_ns"] - a["t_ns"] <= 40 * MS
        ):
            a["next_read_delta_deg"] = b["measured_deg"] - a["measured_deg"]
            a["next_read_lag_ms"] = (b["joint_rx_ns"] - a["write_ns"]) / MS


def active(row: dict) -> bool:
    return row["status"] == "submitted" and abs(row["probe_deg"] or 0) > EPS_DEG


def counts(rows: list[dict]) -> Counter:
    """Diagnostics overlap. A decision timeout may itself have been blocked by Safety."""
    sent = [r for r in rows if r["status"] == "submitted"]
    return Counter(
        feedback_decisions=len(rows),
        writes=len(sent),
        unsubmitted=len(rows) - len(sent),
        timeout=sum(r["timeout"] for r in rows),
        blocked=sum(r["override"] is True and r["status"] != "submitted" for r in rows),
        blocked_without_timeout=sum(
            r["override"] is True and not r["timeout"] and r["status"] != "submitted" for r in rows
        ),
        clipped=sum(r["clip_flags"] not in ("[]", "null") for r in rows),
        safety_changed=sum(
            abs(r["proposal_deg"] - r["after_safety_deg"]) > EPS_DEG
            for r in sent
            if r["after_safety_deg"] is not None
        ),
        driver_changed=sum(
            abs(r["after_safety_deg"] - r["after_driver_deg"]) > EPS_DEG
            for r in sent
            if r["after_safety_deg"] is not None and r["after_driver_deg"] is not None
        ),
        missing_limits=sum(r["after_safety_deg"] is None or r["after_driver_deg"] is None for r in sent),
        comparable_next_read=sum(r["next_read_delta_deg"] is not None for r in sent),
        unchanged_next_read=sum(r["next_read_delta_deg"] == 0 for r in sent),
        comparable_nonzero=sum(
            r["next_read_delta_deg"] is not None and abs(r["sent_deg"]) > EPS_DEG for r in sent
        ),
        unchanged_after_nonzero=sum(
            r["next_read_delta_deg"] == 0 and abs(r["sent_deg"]) > EPS_DEG for r in sent
        ),
        probe_ticks=sum(active(r) for r in sent),
        over_1e_4=sum(abs(r["proposal_deg"] - r["sent_deg"]) > EPS_DEG for r in sent),
    )


def recovered_ms(samples: list[dict], start: int, end: int, goal: float) -> float | None:
    """Earliest observed 400 ms inside ±0.10 N after the final probe write, without bridging gaps."""
    first = last = None
    for r in samples:
        t = r["timestamp_ns"]
        if not start <= t < end:
            continue
        if not r["is_valid"] or not t <= r["arrival_timestamp_ns"] < end:
            first = None
            continue
        obs = r["values"]
        mean = (obs["left.normal_force"] + obs["right.normal_force"]) / 2
        if not abs(mean - goal) <= 0.1:
            first = None
            continue
        if first is None or not 0 < t - last <= 10 * MS:
            first = t
        last = t
        if t - first >= 400 * MS:
            return (t - start) / MS
    return None


def responses(rows: list[dict], segments: list[dict], samples: list[dict]):
    """Report closed-loop changes relative to the first probe's decision-visible observation."""
    for stage, group in groupby(rows, key=lambda r: r["stage"]):
        part = list(group)
        indices = [i for i, r in enumerate(part) if active(r)]
        if not indices:
            continue
        if indices != list(range(indices[0], indices[-1] + 1)):
            raise ValueError("Ambiguous probe attribution within a stage")
        probe = [part[i] for i in indices]
        a = probe[0]
        goal = a["target_N"]
        end = segments[stage]["end_ns"]
        if any(r["target_N"] != segments[stage]["target_N"] or r["t_ns"] >= end for r in part):
            raise ValueError("Inconsistent stage")
        total = sum(r["probe_deg"] for r in probe)
        transition = "build" if stage == 0 else ("rise" if goal > segments[stage - 1]["target_N"] else "fall")
        info = {
            "stage": stage,
            "transition": transition,
            "target_N": goal,
            "direction": "close" if total > 0 else "open",
            "peak_deg": max(abs(r["probe_deg"]) for r in probe),
            "added_deg": total,
            "n_probe": len(probe),
            "total_sent_deg": sum(r["sent_deg"] for r in probe),
            "first_write_ns": a["write_ns"],
            "last_write_ns": probe[-1]["write_ns"],
            "recovered_after_last_ms": recovered_ms(samples, probe[-1]["write_ns"], end, goal),
        }
        for lag in (100, 200, 400, 1000, "stage_end"):
            b = (
                part[-1]
                if lag == "stage_end"
                else next((r for r in part if r["t_ns"] >= a["write_ns"] + lag * MS), None)
            )
            result = dict.fromkeys(
                ("observed_ms", "d_angle_deg", "d_left_N", "d_right_N", "d_mean_N", "mean_N")
            )
            if (
                b
                and b["t_ns"] > a["write_ns"]
                and all(
                    r["force_valid"]
                    and r["feedback_valid"]
                    and r["force_t_ns"] <= r["arrival_ns"] <= r["t_ns"]
                    and r["joint_rx_ns"] <= r["t_ns"]
                    for r in (a, b)
                )
            ):
                left = b["left_N"] - a["left_N"]
                right = b["right_N"] - a["right_N"]
                result.update(
                    observed_ms=(b["t_ns"] - a["write_ns"]) / MS,
                    d_angle_deg=b["measured_deg"] - a["measured_deg"],
                    d_left_N=left,
                    d_right_N=right,
                    d_mean_N=(left + right) / 2,
                    mean_N=(b["left_N"] + b["right_N"]) / 2,
                )
            yield {**info, "horizon_ms": lag, **result}


def write_csv(path: Path, rows: list[dict]):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def export(root: Path, out: Path) -> dict:
    root, out = root.resolve(), out.resolve()
    if out.is_relative_to(root):
        raise ValueError("Output must be outside the source archive")
    out.mkdir(parents=True, exist_ok=True)
    trials, events, templates = [], [], []
    summary = {}
    with (out / "ticks.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = None
        for batch in ("field", "frozen24"):
            total = Counter()
            gap = 0.0
            for audit, trace, digests in sources(root, batch):
                info = {
                    "batch": batch,
                    "n": audit["number"],
                    "version": audit["version"],
                    "visible": audit["visible"],
                }
                rows = []
                for line in checked(trace / "control.jsonl", digests["control.jsonl"]).splitlines():
                    r = json.loads(line)
                    if r["run_uid"] != audit["uid"]:
                        raise ValueError("Mixed runs in control trace")
                    rows.append(action(r))
                annotate_readback(rows)
                for row in rows:
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=[*info, *row])
                        writer.writeheader()
                    writer.writerow({**info, **row})
                actions = [r for r in rows if r["scope"] == "force_feedback"]
                metrics = counts(actions)
                if metrics["writes"] != audit["accepted"]:
                    raise ValueError("Write count disagrees with physical receipt")
                errors = [
                    abs(r["proposal_deg"] - r["sent_deg"]) for r in actions if r["status"] == "submitted"
                ]
                gap = max(gap, max(errors, default=0))
                total.update(metrics)
                trials.append(
                    {
                        **info,
                        "uid": audit["uid"],
                        "parent": audit["parent"],
                        "complete": audit["complete"],
                        "actual_end": audit["actual_end"],
                        **metrics,
                        "max_err_deg": max(errors, default=None),
                    }
                )
                if metrics["probe_ticks"]:
                    raw = [
                        json.loads(line)
                        for line in checked(
                            trace / "raw_force.jsonl", digests["raw_force.jsonl"]
                        ).splitlines()
                    ]
                    if any(z["run_uid"] != audit["uid"] for z in raw):
                        raise ValueError("Mixed runs in raw trace")
                    for event in responses(actions, audit["segments"], raw):
                        events.append({**info, "probe": audit["probe"], **event})
                    for scale in (0.25, 0.5, 1.0):
                        for r in actions:
                            if active(r):
                                # Static counterfactual only. No driver acceptance, angle or force is simulated.
                                templates.append(
                                    {
                                        **info,
                                        "tick": r["tick"],
                                        "probe": audit["probe"],
                                        "scale": scale,
                                        "scaled_probe_deg": scale * r["probe_deg"],
                                        "hypothetical_proposal_deg": r["net_deg"] + scale * r["probe_deg"],
                                    }
                                )
            summary[batch] = {**total, "max_err_deg": gap, "trials": sum(t["batch"] == batch for t in trials)}
    write_csv(out / "trials.csv", trials)
    write_csv(out / "responses.csv", events)
    write_csv(out / "counterfactual_proposals.csv", templates)
    summary["notes"] = [
        "Only force_feedback decisions enter counts. All control ticks are in ticks.csv. Empty cells are unavailable.",
        "Timeout, blocked and unsubmitted overlap. A timed stage end or a repeated fault row is not another rejected decision.",
        "The driver column uses per_joint_results.gripper.clipped_deg. Sent denotes a software write. Hardware acknowledgement is a separate field. Change and nonzero diagnostics use >0.0001 degree.",
        "Unchanged means two equal adjacent fresh reads in the same stage spanning a write. It does not establish saturation or lack of motion.",
        "Responses include feedback. Times start at first probe write except recovery, which starts at final probe write. Stage end uses the last in-stage observation.",
        "Counterfactual proposals hold historical inputs fixed. No new physical trials or device checks. Current driver limits, saturation, motor current and calibration unverified.",
    ]
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/fv05_v3/audit"))
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.out), indent=2, ensure_ascii=False))
