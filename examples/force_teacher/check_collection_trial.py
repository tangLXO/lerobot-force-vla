"""Accept one sealed B601 disk recording and its external labels, without opening hardware."""

import argparse
import json
import uuid
from collections import Counter
from pathlib import Path

import numpy as np
from collection_labels import assess_labels, isolation, read, require, template

from lerobot.datasets.sensor_window import SensorStreamReader
from lerobot.force_control.demonstration_validation import validate_demonstration

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll", "gripper")
EXPECTED_VIEWS = {"front", "wrist"}


def jsonl(path):
    with path.open("rb") as stream:
        return list(map(json.loads, stream))


def recording(root, uid):
    parsed = uuid.UUID(uid)
    require(str(parsed) == uid and parsed.version == 4, "Expected canonical episode UUID")
    manifest = read(root / "meta/teacher_episodes" / (uid + ".json"))
    require(manifest["episode_uid"] == uid, "Manifest belongs to another episode")
    directory = root / "teacher" / uid
    controls = jsonl(directory / "control.jsonl")
    uids = {row["run_uid"] for row in controls}
    require(len(uids) == 1, "No unique acquisition run for this episode")
    return manifest, controls, jsonl(directory / "frames.jsonl"), template(manifest, uids.pop())


def history_summary(root, manifest, frames):
    """Count actual measured samples available at each source, including the initial partial histories."""
    reader = SensorStreamReader(root, episode_uid=manifest["episode_uid"])
    stream = manifest["force_instance"]
    raw = reader.read_raw(instance=stream)
    lengths = []
    samples = sorted((s for s in raw if s["is_valid"]), key=lambda r: r["timestamp_ns"])
    require(samples, "No valid native tactile samples")
    measured = np.array([s["timestamp_ns"] for s in samples], dtype=np.int64)
    arrived = np.array([s["arrival_timestamp_ns"] for s in samples], dtype=np.int64)
    seq = np.array([s["sequence"] for s in samples], dtype=np.int64)
    require(len(np.unique(seq)) == len(seq), "Duplicate native tactile source sequence")
    values = np.array(
        [[s["values"]["left.normal_force"], s["values"]["right.normal_force"]] for s in samples]
    )
    require(values.shape == (len(seq), 2) and np.isfinite(values).all(), "Invalid bilateral native samples")
    anchors = np.array([f["decision_anchor_ns"] for f in frames], dtype=np.int64)
    start, stop = (
        measured.searchsorted(anchors - 1_500_000_000, "right"),
        measured.searchsorted(anchors, "right"),
    )
    for anchor, lo, hi in zip(anchors, start, stop, strict=True):
        lengths.append(int((arrived[lo:hi] <= anchor).sum()))
    for f in sorted({0, len(frames) // 2, len(frames) - 1}):
        native = reader.get_window(int(anchors[f]), 1500, instance=stream)
        require(
            int(native.valid_mask.sum()) == lengths[f],
            "Direct Raw history disagrees with public Sidecar reader",
        )
    mature = anchors - measured[0] >= 1_500_000_000
    summary = {
        "window_s": 1.5,
        "raw_valid_pairs": len(samples),
        "n_frames": len(frames),
        "frames_after_full_history_duration": int(mature.sum()),
        "min_pairs_after_full_duration": int(np.min(np.asarray(lengths)[mature])) if mature.any() else None,
        "median_pairs_after_full_duration": float(np.median(np.asarray(lengths)[mature]))
        if mature.any()
        else None,
        "frames_with_no_eligible_force": lengths.count(0),
        "first_frame_pairs": lengths[0],
        "native_pairs_outside_frame_current_views": len(set(seq) - {r["force_sequence"] for r in frames}),
        "observed_raw_hz": manifest["rates"]["measured_force_hz"],
    }
    return summary


def feedback_summary(frames, controls, labels):
    by_tick = {r["tick_id"]: r for r in controls}
    frame_rows = [by_tick[f["control_tick_id"]] for f in frames]
    supervised = {}
    for i, r in enumerate(frame_rows):
        if (
            r.get("gripper_action_source") == "teacher"
            and r.get("label_valid")
            and r.get("action_label_valid")
        ):
            required = (
                "delta_i_deg",
                "delta_p_deg",
                "force_target_effective_N",
                "force_mean_N",
                "q_prev_sent_deg",
                "q_measured_deg",
                "q_sent_deg",
                "u_label_deg_s",
                "dt_control_s",
            )
            require(
                all(type(r[k]) in (int, float) and np.isfinite(r[k]) for k in required),
                "Missing supervised correction fields",
            )
            delta = r["close_sign"] * (r["q_sent_deg"] - r["q_prev_sent_deg"])
            require(
                r["send_status"] == "submitted"
                and r["prev_successful_tick_id"] == r["tick_id"] - 1
                and abs(delta - r["dt_control_s"] * r["u_label_deg_s"]) < 1e-4,
                "Correction differs from consecutive successful command",
            )
            supervised[i] = (
                r["force_target_effective_N"] - r["force_mean_N"],
                r["close_sign"] * (r["q_prev_sent_deg"] - r["q_measured_deg"]),
            )
    errors = np.asarray([v[0] for v in supervised.values()])
    missing = []
    counted = []
    if "recovery" in labels["purposes"] and not supervised:
        missing.append("no valid successfully submitted feedback actions")
    for event in labels["recovery"]:
        if event["value"] == "unknown":
            continue
        evidence = [supervised[i] for i in range(event["start"], event["stop"]) if i in supervised]
        if event["value"] == "under":
            evidence = [v for v in evidence if v[0] > 0.5]
        if event["value"] == "over":
            evidence = [v for v in evidence if v[0] < -0.5]
        if not evidence:
            missing.append(f"no matched submitted correction for recovery event {event['event_id']}")
        counted.append(
            {"event_id": event["event_id"], "type": event["value"], "matched_feedback_actions": len(evidence)}
        )
    return {
        "n_supervised": len(supervised),
        "under_by_more_than_half_N": int((errors > 0.5).sum()),
        "over_by_more_than_half_N": int((errors < -0.5).sum()),
        "annotated_events": counted,
        "max_closing_lead_deg": max((v[1] for v in supervised.values()), default=None),
    }, missing


def trial_check(root, uid, labels, registry_path, historical):
    report = {
        "decision": "NO_GO",
        "recording": "unchecked",
        "coverage_gaps": [],
        "errors": [],
        "isolation_gaps": [],
    }
    try:
        verified = validate_demonstration(root, uid, verify_video=True)
        if not verified["valid"]:
            report["recording"] = "invalid"
            report["errors"] = verified["errors"]
            return report
        report["recording"] = "valid"
        manifest, controls, frames, context = recording(root, uid)
        require(
            tuple(manifest["joint_names"]) == JOINTS
            and all(set(f["cameras"]) == EXPECTED_VIEWS for f in frames),
            "Need the six named arm axes and both expected views",
        )
        state = np.asarray([f["state_deg"][:6] for f in frames])
        actions = np.asarray([f["action_deg"][:6] for f in frames])
        require(
            state.shape == actions.shape == (len(frames), 6)
            and np.isfinite(state).all()
            and np.isfinite(actions).all(),
            "Source or commanded arm trajectory invalid",
        )
        require(
            all(
                all(
                    j["is_valid"] and j["receive_timestamp_ns"] <= f["decision_anchor_ns"]
                    for j in f["joint_feedback"]
                )
                for f in frames
            ),
            "A source joint snapshot is invalid or late",
        )
        report.update(
            recording="valid",
            episode_uid=uid,
            run_uid=context["run_uid"],
            frames=len(frames),
            source_joint_order=JOINTS[:6],
            source_anchor_span_ns=[frames[0]["decision_anchor_ns"], frames[-1]["decision_anchor_ns"]],
            submitted_axis_ranges_deg=np.ptp(actions, axis=0).tolist(),
            observed_axis_ranges_deg=np.ptp(state, axis=0).tolist(),
            decoded_videos=sorted(EXPECTED_VIEWS),
            task_outcome=manifest["task_result"],
            native_history=history_summary(root, manifest, frames),
            control_stage_counts=dict(Counter(r.get("feedback_stage", "unknown") for r in controls)),
        )
        if (
            report["native_history"]["frames_with_no_eligible_force"]
            or not report["native_history"]["native_pairs_outside_frame_current_views"]
        ):
            report["coverage_gaps"].append("missing native decision-time tactile history")
        report["coverage_gaps"].extend(assess_labels(labels, context, [r["control_tick_id"] for r in frames]))
        if (
            "arm_transfer" in labels["purposes"]
            and not report["native_history"]["frames_after_full_history_duration"]
        ):
            report["coverage_gaps"].append("arm trajectory does not reach one full history duration")
        report["annotation_frames"] = {
            channel: {
                value: sum(r["stop"] - r["start"] for r in labels[channel] if r["value"] == value)
                for value in sorted({r["value"] for r in labels[channel]})
            }
            for channel in ("stages", "authorization", "release")
        }
        report["stage_motion"] = [
            {
                "stage": r["value"],
                "start": r["start"],
                "stop": r["stop"],
                "source_anchor_ns": frames[r["start"]]["decision_anchor_ns"],
                "source_observed_deg": state[r["start"]].tolist(),
                "submitted_axis_ranges_deg": np.ptp(actions[r["start"] : r["stop"]], axis=0).tolist(),
                "end_command_from_source_deg": (actions[r["stop"] - 1] - state[r["start"]]).tolist(),
            }
            for r in labels["stages"]
            if r["value"] != "unknown"
        ]
        report["binding_observations"] = [
            {
                "start": r["start"],
                "stop": r["stop"],
                "active_object": r["active_object"],
                "labeled_N": r["object_targets_N"][r["active_object"]],
                "recorded_effective_N": sorted({f["force_target_N"] for f in frames[r["start"] : r["stop"]]}),
                "matches": sum(
                    f["force_target_N"] == r["object_targets_N"][r["active_object"]]
                    for f in frames[r["start"] : r["stop"]]
                ),
            }
            for r in labels["bindings"]
        ]
        if labels.get("force_claim") == "strict_unseen_setpoint" and registry_path:
            held = read(registry_path).get("strict_unseen_N")
            if not any(row["labeled_N"] == held and row["matches"] for row in report["binding_observations"]):
                report["coverage_gaps"].append(
                    "no observed effective setpoint equal to the assigned held-out target"
                )
        fb, gaps = feedback_summary(frames, controls, labels)
        report["feedback"] = fb
        report["coverage_gaps"].extend(gaps)
        if labels["role"] == "sealed":
            old = read(historical)
            if context["run_uid"] in {r["run_uid"] for r in old["development_trials"]}:
                report["isolation_gaps"].append(
                    "historical B601 training/development recording cannot be resealed"
                )
        if registry_path:
            registry = read(registry_path)
            isolation_gaps, exposure = isolation(labels, registry, registry_path.parent)
            report["isolation_gaps"].extend(isolation_gaps)
            report["registered_target_exposure_N"] = exposure
        else:
            report["isolation_gaps"].append("missing whole-trial split registry")
        if not report["coverage_gaps"] and not report["isolation_gaps"]:
            report["decision"] = "GO"
    except (ValueError, KeyError, IndexError, TypeError, RuntimeError, OSError) as exc:
        report["errors"].append(str(exc))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("template", "check"))
    p.add_argument("root", type=Path)
    p.add_argument("--episode-uid", required=True)
    p.add_argument("--labels", type=Path)
    p.add_argument("--registry", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.resolve().is_relative_to(args.root.resolve()):
        p.error("Write the companion or report outside the source Dataset root")
    if args.operation == "template":
        if args.output.exists():
            p.error("Existing annotations will not be overwritten by template generation")
        result = recording(args.root, args.episode_uid)[-1]
    else:
        if not args.labels:
            p.error("--labels is required for check")
        if args.output.resolve() in {v.resolve() for v in (args.labels, args.registry) if v}:
            p.error("Choose a separate report output file")
        historical = Path(__file__).resolve().parents[2] / "outputs/b601_algorithm_stage3/force_exposure.json"
        result = trial_check(args.root, args.episode_uid, read(args.labels), args.registry, historical)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )
    return int(result.get("decision") == "NO_GO")


if __name__ == "__main__":
    raise SystemExit(main())
