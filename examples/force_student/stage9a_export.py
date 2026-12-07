"""Export committed Teacher evidence to response input tables; keep failed submissions in the control ledger."""

import argparse
import json
from pathlib import Path

import pandas as pd

from lerobot.datasets.sensor_verification import resolve_artifact
from lerobot.datasets.sensor_window import SensorStreamReader
from lerobot.force_control.demonstration_validation import validate_demonstration
from lerobot.force_student.pilot_data import sha256_file


def read_recording(root, episode_uid):
    root = Path(root).resolve()
    verified = validate_demonstration(root, episode_uid, verify_video=False)
    if not verified["valid"]:
        raise ValueError(f"Invalid committed Teacher evidence: {verified['errors']}")
    manifest = json.loads(
        (root / "meta/teacher_episodes" / f"{episode_uid}.json").read_text(encoding="utf-8")
    )
    instance = manifest["force_instance"]
    reader = SensorStreamReader(root, instance=instance, episode_uid=episode_uid, verify="full")
    if reader.manifest["sidecar_schema_version"] != 2:
        raise ValueError("A new probe requires a v2 tactile/robot-state recording")
    path = resolve_artifact(root, manifest["files"]["control"]["path"])
    ticks = []
    context, history_context = 0, 0
    previous_loss = False
    prev_epoch, prev_contact, previous_exit = None, False, False
    with path.open(encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            now = c["decision_anchor_ns"]
            if previous_exit or c["epoch"] != prev_epoch:
                context += 1
            if previous_exit or previous_loss or c["epoch"] != prev_epoch:
                history_context += 1
            q = next(
                (s for s in (c.get("joint_snapshot") or {}).get("joints", []) if s["name"] == "gripper"), {}
            )
            u = next((s for s in (c.get("per_joint_results") or []) if s["name"] == "gripper"), {})
            io = (
                ((c.get("device_io_evidence") or {}).get("command_feedback_group") or {})
                .get("commands", {})
                .get("gripper", {})
            )
            sent = (
                c.get("send_status") == "submitted"
                and u.get("status") == "success"
                and io.get("submission") == "complete"
            )
            if sent and u["submitted_deg"] != c["q_sent_deg"]:
                raise ValueError("Per-axis gripper submission disagrees with the Owner")
            if sent and (
                type(c.get("safety_override")) is not bool or not isinstance(c.get("clip_flags"), list)
            ):
                raise ValueError("Missing Safety evidence for a submitted action")
            fresh_q = (
                q.get("is_valid") is True
                and c.get("feedback_valid") is True
                and 0 <= now - q["receive_timestamp_ns"] <= c["joint_feedback_max_age_ms"] * 1e6
            )
            fresh_f = (
                c.get("force_valid") is True
                and c["force_arrival_timestamp_ns"] <= now
                and 0 <= now - c["force_timestamp_ns"] <= c["force_max_age_ms"] * 1e6
            )
            contact = (
                fresh_f and c.get("contact_estimate_valid") is True and c.get("contact_estimate") == "contact"
            )
            ticks.append(
                {
                    "run_uid": c["run_uid"],
                    "tick_id": c["tick_id"],
                    "decision_anchor_ns": now,
                    "physical_context": context,
                    "history_context": history_context,
                    "grip_rx_ns": q.get("receive_timestamp_ns"),
                    "grip_rx_seq": q.get("receive_sequence"),
                    "q_measured_deg": q.get("position_deg"),
                    "feedback_valid": fresh_q,
                    "force_valid": fresh_f,
                    "contact": contact,
                    "close_sign": c["close_sign"],
                    "send_status": c.get("send_status"),
                    "submission_complete": sent,
                    "grip_send_start_ns": u.get("send_start_ns"),
                    "grip_send_end_ns": u.get("send_end_ns"),
                    "q_sent_deg": u.get("submitted_deg"),
                    "safety_override": c.get("safety_override") is True,
                    "clip_flags": "|".join(c.get("clip_flags") or []),
                }
            )
            previous_loss = prev_contact and not contact
            previous_exit = (
                c.get("phase_before") == "FORCE_TRACK"
                and c.get("phase_after") != "FORCE_TRACK"
                or c.get("phase_after") == "FAULT"
            )
            prev_epoch, prev_contact = c["epoch"], contact
    t = pd.DataFrame(ticks)
    if t.run_uid.nunique() != 1 or t.run_uid.isna().any() or len(t) != manifest["files"]["control"]["rows"]:
        raise ValueError("Control ledger identity or length mismatch")
    raw = pd.DataFrame(reader.read_raw())
    for side in ("left", "right"):
        raw[f"force_{side}_N"] = [v.get(f"{side}.normal_force") if v else None for v in raw["values"]]
    raw["run_uid"] = t.run_uid.iat[0]
    columns = [
        "run_uid",
        "episode_uid",
        "sequence",
        "timestamp_ns",
        "arrival_timestamp_ns",
        "is_valid",
        "force_left_N",
        "force_right_N",
    ]
    if sha256_file(path) != manifest["files"]["control"]["sha256"]:
        raise ValueError("Teacher ledger changed during export")
    return (
        t,
        raw[columns],
        {
            "run_uid": t.run_uid.iat[0],
            "episode_uid": episode_uid,
            "control_sha256": manifest["files"]["control"]["sha256"],
            "control_rows": len(t),
            "native_rows": len(raw),
            "successful": int(t.submission_complete.sum()),
            "video_decoding_requested": False,
        },
    )


def write_response_tables(output, ticks, raw, receipt):
    """Save the canonical response table names and their provenance outside the source recording."""
    output.mkdir(parents=True, exist_ok=False)
    receipt = dict(receipt)
    for name, frame in (("ticks", ticks), ("native_force", raw)):
        path = output / f"{name}.parquet"
        frame.to_parquet(path, index=False)
        receipt[f"{name}_sha256"] = sha256_file(path)
    (output / "export.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--episode-uid", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.resolve().is_relative_to(args.root.resolve()):
        raise ValueError("Export tables outside the immutable dataset root")
    ticks, raw, receipt = read_recording(args.root, args.episode_uid)
    print(json.dumps(write_response_tables(args.output, ticks, raw, receipt)))


if __name__ == "__main__":
    main()
