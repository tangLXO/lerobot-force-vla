"""Build or independently verify the v1.0.0 pilot ledger from the original run files."""

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from lerobot.force_student.pilot_data import CONTRACT_PATH, CONTRACT_VERSION, sha256_file

OUT = ROOT / CONTRACT_PATH.parent
DATA = OUT / "data"
DYNAMICS = ROOT / "outputs/b601_contact_dynamics_pilot"
INDEX = ROOT / "outputs/model_development_20261126/teacher_pilot_index.json"
SPLIT = ROOT / "outputs/b601_stage5_paired500/protocol.json"


def read_json(path):
    return json.loads(path.read_bytes())


def file_record(path):
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def freeze_bytes(path, payload, verify):
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Frozen file differs: {path}. A changed contract requires a separate version.")
    elif verify:
        raise FileNotFoundError(path)
    else:
        path.write_bytes(payload)


def command_evidence(folder, manifest, meta, aligned):
    uid = meta["run_uid"]
    frame_by_tick = aligned.set_index("tick_id")
    kept, excluded = [], []
    previous_id, previous_command = None, None
    with (folder / manifest["files"]["control"]["path"]).open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            tick = row["tick_id"]
            if row["run_uid"] != uid:
                raise ValueError(f"Foreign control row in {uid}")
            if tick in frame_by_tick.index:
                saved = frame_by_tick.loc[tick]
                if row["decision_anchor_ns"] != saved.decision_anchor_ns:
                    raise ValueError(f"Decision anchor mismatch at {uid}/{tick}")
                gripper = next(j for j in row["per_joint_results"] if j["name"] == "gripper")
                receipt = row["device_io_evidence"]["command_feedback_group"]["commands"]["gripper"]
                complete = gripper["status"] == "success" and receipt["submission"] == "complete"
                if not complete or gripper["submitted_deg"] != saved.q_sent_deg:
                    raise ValueError(
                        f"Successful gripper receipt does not match aligned command at {uid}/{tick}"
                    )
                if receipt["write_completed_ns"] != saved.grip_write_end_ns:
                    raise ValueError(f"Gripper write timestamp disagrees at {uid}/{tick}")
                if (
                    row["q_measured_deg"] != saved.q_measured_deg
                    or row["q_prev_sent_deg"] != saved.q_prev_sent_deg
                ):
                    raise ValueError(f"Measurement or previous-command reference mismatch at {uid}/{tick}")
                if previous_id is not None and row["prev_successful_tick_id"] == previous_id:
                    if abs(row["q_prev_sent_deg"] - previous_command) > 1e-8:
                        raise ValueError(f"Previous successful command mismatch at {uid}/{tick}")
                if row["label_valid"]:
                    delta = row["close_sign"] * (row["q_sent_deg"] - row["q_prev_sent_deg"])
                    if abs(delta - row["u_label_deg_s"] * row["dt_control_s"]) > 1e-4:
                        raise ValueError(
                            f"Rate label and actual submitted increment disagree at {uid}/{tick}"
                        )
                    if (
                        abs(row["q_prev_sent_deg"] + row["close_sign"] * delta - gripper["submitted_deg"])
                        > 1e-8
                    ):
                        raise ValueError(f"Round-trip differs at {uid}/{tick}")
                fields = (
                    "tick_id",
                    "run_uid",
                    "epoch",
                    "segment_id",
                    "target_version",
                    "dt_control_s",
                    "prev_successful_tick_id",
                    "label_valid",
                    "action_label_valid",
                    "u_label_deg_s",
                    "force_max_age_ms",
                    "joint_feedback_max_age_ms",
                )
                kept.append({**{name: row[name] for name in fields}, "submission_complete": complete})
            else:
                excluded.append({"tick_id": tick, "send_status": row["send_status"]})
            if row["send_status"] == "submitted":
                previous_id, previous_command = tick, row["q_sent_deg"]
    if len(kept) != len(aligned):
        raise ValueError(f"Incomplete control-to-frame join in {uid}")
    return kept, excluded


def freeze(verify):
    index, split = read_json(INDEX), read_json(SPLIT)
    dyn = read_json(DYNAMICS / "extraction.json")
    previous_hashes = read_json(DYNAMICS / "verification.json")["source_sha256"]
    by_uid = {e["run_uid"]: e for e in dyn["episodes"]}
    aligned = pd.read_parquet(DYNAMICS / "aligned_ticks.parquet")
    segments = pd.read_csv(DYNAMICS / "contact_segments.csv")
    all_evidence, episodes = [], []
    for meta in index["episodes"]:
        eid, uid = meta["episode_uid"], meta["run_uid"]
        local, prior = ROOT / meta["root"], by_uid[uid]
        manifest = read_json(local / meta["manifest"])
        group = "dev" if uid in split["held_out_run_uids"] else "train"
        if (
            prior["split"] != group
            or split["runs"][uid]["episode_uid"] != eid
            or manifest["episode_uid"] != eid
        ):
            raise ValueError(f"Identity/split mismatch in {uid}")
        if not manifest["complete"] or manifest["task_result"] != "success":
            raise ValueError(f"Pilot source is incomplete: {uid}")
        files = {
            "teacher_manifest": local / meta["manifest"],
            "control": local / manifest["files"]["control"]["path"],
            "frames": local / manifest["files"]["frames"]["path"],
            "sensor_schema": local / "meta/sensor_streams.json",
            "sensor_episode": local / f"meta/sensor_episodes/{eid}.json",
            "sync": local / f"raw/sync/{eid}.parquet",
            "raw_force_parquet": local / f"raw/sensors/gripper_force/{eid}.parquet",
            "main_table": next((local / "data").glob("*/*.parquet")),
            **{f"video_{role}": local / paths[0] for role, paths in meta["videos"].items()},
        }
        files = {name: file_record(path) for name, path in files.items()}
        for name, expected in previous_hashes[uid].items():
            if files[name]["sha256"] != expected:
                raise ValueError(f"Prior independent hash differs: {uid}/{name}")
        for name in ("control", "frames"):
            if (
                files[name]["sha256"] != meta[f"{name}_sha256"]
                or files[name]["sha256"] != manifest["files"][name]["sha256"]
            ):
                raise ValueError(f"Capture/Teacher index hash differs: {uid}/{name}")
        local_ticks = aligned[aligned.run_uid == uid]
        evidence, excluded = command_evidence(local, manifest, meta, local_ticks)
        all_evidence.extend(evidence)
        teacher = manifest["provenance"]["run_config"]["teacher"]
        gain = {(2.5, 12.0): "A", (2.0, 25.0): "B"}[(teacher["kp_deg_per_N"], teacher["ki_deg_per_N_s"])]
        current = {
            "run_uid": uid,
            "episode_uid": eid,
            "root": meta["root"],
            "split": group,
            "object_id": prior["object_id"],
            "source_object_id": meta["object_id"],
            "task": meta["task"],
            "target_N": meta["target_N"],
            "gain_id": gain,
            "teacher": teacher,
            "frames": meta["frames"],
            "raw_samples": prior["raw_samples"],
            "native_hz": prior["raw_hz"],
            "unique_position_packets": prior["feedback_distinct_rx"],
            "position_hz": prior["feedback_distinct_rx_hz"],
            "decision_hz": prior["anchor_hz"],
            "feedback_labels": int(sum(r["label_valid"] for r in evidence)),
            "mode_sources": meta["gripper_frame_counts"],
            "excluded_control_rows": excluded,
            "files": files,
        }
        episodes.append(current)

    buf = io.BytesIO()
    pd.DataFrame(all_evidence).to_parquet(buf, engine="pyarrow", compression="zstd", index=False)
    evidence_path = DATA / "control_evidence.parquet"
    freeze_bytes(evidence_path, buf.getvalue(), verify)
    paths = {
        "aligned_ticks": DYNAMICS / "aligned_ticks.parquet",
        "native_force": DYNAMICS / "native_force.parquet",
        "segments": DYNAMICS / "contact_segments.csv",
        "control_evidence": evidence_path,
    }
    qualified = segments.groupby(["split", "stage"])["stage_evidence_supported"].sum()
    contract = {
        "version": CONTRACT_VERSION,
        "contract_id": "b601.stage7.pilot",
        "frozen_on": "2026-12-02",
        "purpose": "Ten pilot demonstrations for algorithm development. Both withheld recordings are development runs.",
        "paths_relative_to": "lerobot-force-vla repository root",
        "reader": "lerobot.force_student.pilot_data.load_pilot_data(repo_root)",
        "histories": "lerobot.force_student.pilot_data.causal_inputs(episode, window_ms)",
        "reader_inputs": {name: file_record(path) for name, path in paths.items()},
        "audit_sources": {
            name: file_record(path)
            for name, path in {
                "teacher_index": INDEX,
                "stage5_split": SPLIT,
                "dynamic_extraction": DYNAMICS / "extraction.json",
                "dynamic_verification": DYNAMICS / "verification.json",
                "event_landmarks": DYNAMICS / "contact_events.csv",
                "stage6_contact": ROOT / "outputs/b601_stage6/contact/provenance.json",
            }.items()
        },
        "splits": {s: [e["run_uid"] for e in episodes if e["split"] == s] for s in ("train", "dev")},
        "normalization": "Fit feature and supervised action mean/scale only on valid training entries. Use training-fold statistics for fold selection. Never include dev or padded/masked observations. Persist ordered channels, means/scales, run UIDs and hash with each weight.",
        "frame_identity": ["run_uid", "episode_uid", "frame_index", "tick_id", "decision_anchor_ns"],
        "clock": "Host monotonic nanoseconds per recording; never compare absolute timestamps between runs.",
        "history_windows_ms": [20, 50, 100, 200, 500, 1500],
        "history": {
            "layout": "chronological, right-aligned, left-padded; M/K/J are per-run window maxima (minimum 1)",
            "clock_interval": "(decision_anchor_ns - duration_ns, decision_anchor_ns]",
            "force": "Actual native [left,right] N. Both measurement and arrival at or before anchor; require valid and finite. Each source sequence appears at most once per window.",
            "position": "Actual motor-side angle in degrees indexed by host receive time; deduplicate by epoch, receive sequence and receive timestamp. A receipt first observed in a future frame is ineligible.",
            "command": "Actual previous successful absolute gripper submission indexed by write completion. Birth frame strictly precedes decision frame. Hardware ACK is unknown.",
            "command_delta": "close_sign*(successful absolute command - its recorded previous successful command), including the real reset movement. command_is_reset marks reset submissions.",
            "boundaries": "Run/segment/epoch/target revision changes, discontinuous ticks or >60 ms between decisions start a context. The release decision retains its past; subsequent decisions start a fresh context. A pure contact reset is observed within the current grasp.",
            "masked": "Values 0, time/sequence/frame -1. Current state remains separately available at its original anchor under independent age/validity checks.",
        },
        "action": {
            "domain": "valid_feedback_label: saved valid Teacher force-feedback action, successful gripper submission and no safety override",
            "unit": "motor-side degrees per decision, positive closes",
            "delta": "close_sign*(q_sent_deg-q_prev_sent_deg)",
            "inverse": "q_prev_sent_deg+close_sign*delta_close_deg",
            "rate_crosscheck": "u_label_deg_s*dt_control_s",
            "previous_feedback_delta": "Last labelled feedback increment in the current feedback period; zero and invalid at the first feedback after reset.",
            "other_frames": "Keep follow, pure reset, feedback without current contact and release distinct. Follow and reset events have no small-brain correction supervision.",
        },
        "annotation_only": [
            "stage",
            "event_id",
            "event_supported",
            "event_returned_to_band",
            "gain_id",
            "source_object_id",
            "delta_i_deg",
            "delta_p_deg",
            "q_sent_deg",
            "delta_close_deg",
            "u_label_deg_s",
        ],
        "force_metric": "arithmetic mean of left/right normal force in N; per-finger peaks separately",
        "working_band_N": dyn["hold_band_N"],
        "strong_deviation_N": 0.5,
        "qualified_events": {
            s: {stage: int(n) for stage, n in qualified.loc[s].items()} for s in ("train", "dev")
        },
        "episodes": episodes,
    }
    payload = (json.dumps(contract, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    freeze_bytes(ROOT / CONTRACT_PATH, payload, verify)
    print(
        f"{'Verified' if verify else 'Frozen'} {len(episodes)} recordings, {len(all_evidence)} frames; contract SHA256 {sha256_file(ROOT / CONTRACT_PATH)}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Reconstruct and compare, strictly read-only.")
    freeze(parser.parse_args().verify)
