"""Compare the algorithm-owned pilot contract and example to the acquisition evidence."""

import math
from collections import Counter
from pathlib import Path

import numpy as np

from lerobot.datasets.sensor_window import SensorStreamReader
from lerobot.force_student.pilot_data import (
    CONTRACT_PATH,
    CONTRACT_VERSION,
    causal_inputs,
    load_pilot_data,
    sha256_file,
)
from lerobot.force_student.task_condition import INTERFACE_VERSION, FeedbackAction, TaskIntent

from .collection_plan import read, require
from .collection_qc import recording

PILOT_1_0_0_SHA256 = "b0b5de870f402c9a48ef3221282fc4f9e8147aefaf60a061a27cd0a6a87e8bf8"


def compare_example(sample, manifest, frame, control):
    intent = TaskIntent.from_payload(sample["intent"])
    require(
        intent.condition is not None and intent.condition.kind == "C0",
        "the published Teacher sample needs C0",
    )
    require(
        intent.attempt.grasp == manifest["episode_uid"]
        and intent.attempt.object_id == manifest["config"]["object_id"],
        "sample is assigned to another grasp or object",
    )
    require(intent.sequence == frame["frame_index"] == sample["frame_index"], "sample source frame differs")
    require(
        sample["run_uid"] == control["run_uid"]
        and sample["tick_id"] == frame["control_tick_id"] == control["tick_id"],
        "sample run or control tick differs",
    )
    require(
        intent.source_ns == frame["decision_anchor_ns"] == control["decision_anchor_ns"],
        "sample source clock differs",
    )
    require(
        intent.grasp_probability is None and intent.release_probability is None,
        "the historical Teacher observation cannot supply independent permission",
    )
    require(
        intent.mode == "force_feedback"
        and control["feedback_stage"] == "force_feedback"
        and control["gripper_action_source"] == "teacher"
        and control["send_status"] == "submitted"
        and control["label_valid"]
        and control["action_label_valid"],
        "no matching successful Teacher feedback",
    )
    require(sample["close_sign"] == control["close_sign"], "close direction differs")
    expected = [
        (intent.condition.target_force_N, control["force_target_effective_N"]),
        (sample["previous_submitted_deg"], control["q_prev_sent_deg"]),
        (sample["current_measured_deg"], control["q_measured_deg"]),
        (sample["submitted_deg"], control["q_sent_deg"]),
    ]
    tactile = sample["current_tactile_N"]
    require(len(tactile) == 2, "expected left/right tactile pair")
    expected.extend(zip(tactile, frame["tactile_N"], strict=True))
    require(
        all(math.isclose(x, y, abs_tol=1e-6, rel_tol=0) for x, y in expected),
        "sample observed or submitted value differs",
    )
    rebuilt = FeedbackAction(sample["delta_close_deg"]).absolute_target(
        control["q_prev_sent_deg"], control["close_sign"]
    )
    require(
        math.isclose(rebuilt, control["q_sent_deg"], abs_tol=1e-8, rel_tol=0),
        "published feedback increment does not reconstruct the submission",
    )
    return {
        "interface_version": intent.interface_version,
        "run_uid": sample["run_uid"],
        "episode_uid": intent.attempt.grasp,
        "frame_index": sample["frame_index"],
        "tick_id": sample["tick_id"],
        "source_ns": intent.source_ns,
        "target_N": intent.condition.target_force_N,
        "producer": intent.producer,
        "mode": intent.mode,
        "grasp_probability": intent.grasp_probability,
        "release_probability": intent.release_probability,
        "delta_close_deg": sample["delta_close_deg"],
        "submission_reconstruction_error_deg": rebuilt - control["q_sent_deg"],
    }


def handoff(root, acquisition_report, sample_path):
    audit = read(acquisition_report)
    require(audit["report"] == "stage7_legacy_collection_audit", "expected independent real-acquisition QC")
    source = {r["run_uid"]: r for r in audit["trials"]}
    require(len(source) == len(audit["trials"]), "duplicate acquisition identity")
    sample = read(sample_path)
    acquired = source[sample["run_uid"]]
    dataset = Path(acquired["root"])
    manifest, controls, frames, identity = recording(dataset, acquired["episode_uid"])
    for name in ("frames", "control"):
        path = dataset / "teacher" / acquired["episode_uid"] / f"{name}.jsonl"
        require(
            sha256_file(path) == identity[f"{name}_sha256"] == acquired[f"{name}_sha256"],
            "sample acquisition source fingerprint differs",
        )
    frame = frames[sample["frame_index"]]
    control = next((r for r in controls if r["tick_id"] == frame["control_tick_id"]), None)
    require(control is not None, "no saved control for the published example")
    checked = compare_example(sample, manifest, frame, control)
    require(checked["interface_version"] == INTERFACE_VERSION, "unknown task interface")
    contract_path = root.resolve() / CONTRACT_PATH
    result = {
        "shared_interface": checked,
        "sample_path": str(sample_path.resolve()),
        "sample_sha256": sha256_file(sample_path),
        "acquisition_report_sha256": sha256_file(acquisition_report),
        "data_contract": {
            "path": str(contract_path),
            "expected_version": CONTRACT_VERSION,
            "status": "pending_file",
        },
    }
    if not contract_path.is_file():
        return result
    contract_sha = sha256_file(contract_path)
    require(contract_sha == PILOT_1_0_0_SHA256, "frozen contract content changed")
    contract = read(contract_path)
    sources = {e["run_uid"]: e for e in contract["episodes"]}
    # Use the algorithm's public loader, including its own file-hash and stage checks.
    episodes = load_pilot_data(root)
    require(
        len(episodes) == len(source) and {e.run_uid for e in episodes} == source.keys(),
        "contract run set differs",
    )
    comparisons = []
    for episode in episodes:
        recorded = source[episode.run_uid]
        count = int(episode.ticks.valid_feedback_label.sum())
        files = sources[episode.run_uid]["files"]
        require(
            all(files[k]["sha256"] == recorded[f"{k}_sha256"] for k in ("control", "frames")),
            "frozen original frames/control fingerprints differ from acquisition QC",
        )
        require(
            episode.episode_uid == recorded["episode_uid"]
            and len(episode.ticks) == recorded["frames"]
            and len(episode.native) == recorded["native_pairs"] + recorded["invalid_native_attempts"]
            and count == recorded["feedback_actions"],
            "pilot contract count or recording identity differs",
        )
        comparisons.append(
            {
                "run_uid": episode.run_uid,
                "algorithm_split": episode.split,
                "formal_role": "development",
                "frames": len(episode.ticks),
                "native_samples": len(episode.native),
                "valid_feedback_labels": count,
            }
        )
        if episode.run_uid == sample["run_uid"]:
            source_tick = episode.ticks.iloc[sample["frame_index"]]
            require(
                source_tick.tick_id == sample["tick_id"]
                and source_tick.decision_anchor_ns == checked["source_ns"]
                and source_tick.valid_feedback_label
                and math.isclose(
                    source_tick.delta_close_deg, sample["delta_close_deg"], abs_tol=1e-8, rel_tol=0
                ),
                "published C0 sample and frozen algorithm reader disagree",
            )
            i, window_ms = sample["frame_index"], 100
            history = causal_inputs(episode, window_ms)
            actual = SensorStreamReader(dataset, episode_uid=episode.episode_uid).get_window(
                checked["source_ns"], window_ms, instance=manifest["force_instance"]
            )
            valid = actual.valid_mask.copy()
            start = int(source_tick.history_start_frame)
            if start:
                valid &= actual.source_timestamp_ns >= episode.ticks.decision_anchor_ns.iloc[start]
            order = np.lexsort((actual.sequence[valid], actual.source_timestamp_ns[valid]))
            eligible = history["force_mask"][i]
            require(
                np.array_equal(actual.sequence[valid][order], history["force_sequence"][i, eligible])
                and np.array_equal(
                    actual.source_timestamp_ns[valid][order], history["force_time_ns"][i, eligible]
                )
                and np.allclose(
                    actual.values[valid][order], history["force"][i, eligible], rtol=0, atol=1e-6
                ),
                "native sidecar and official causal history differ",
            )
            command, position = history["command_mask"][i], history["position_mask"][i]
            require(
                command.any()
                and position.any()
                and (history["command_source_frame"][i, command] < i).all()
                and np.isclose(
                    history["command"][i, command][-1], sample["previous_submitted_deg"], rtol=0, atol=1e-6
                )
                and np.isclose(
                    history["position"][i, position][-1], sample["current_measured_deg"], rtol=0, atol=1e-6
                ),
                "official position or prior successful command history differs from acquisition sample",
            )
            result["official_history_at_sample"] = {
                "window_ms": window_ms,
                "eligible_native_pairs": int(eligible.sum()),
                "unique_position_packets": int(position.sum()),
                "prior_successful_submissions": int(command.sum()),
                "last_command_source_frame": int(history["command_source_frame"][i, command][-1]),
                "native_sequences_timestamps_and_values_match": True,
            }
    result["data_contract"].update(
        status="verified",
        version=CONTRACT_VERSION,
        sha256=contract_sha,
        development_split=dict(Counter(e.split for e in episodes)),
        episodes=comparisons,
        formal_admissions=0,
        algorithm_qualified_stage_counts=contract["qualified_events"],
        algorithm_working_band_N=contract["working_band_N"],
    )
    return result
