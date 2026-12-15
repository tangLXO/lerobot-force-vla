"""Verify and pack whole Teacher episodes using the deployment clock. Never open a device or modify a dataset."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from fv04_bench import ROOT, TASK, revision, save_json
from fv04_data import checked_cache, load_cache
from stage9a_export import read_recording

from lerobot.datasets.sensor_verification import resolve_artifact
from lerobot.force_student.fv04 import COLUMNS, features
from lerobot.force_student.fv04_online import WINDOW_NS, History, successful_write
from lerobot.force_student.pilot_data import CONTRACT_PATH, sha256_file

SCHEMA = "fv04.teacher_manifest/1"


def historical_ids():
    old = pd.read_csv(TASK / "development/grasps.csv")
    return set(old.run_uid) | set(old.episode_uid)


def validate_plan(document):
    """Prevent cross-grasp, duplicate-run and sealed-instance contamination."""
    if document["schema"] != SCHEMA:
        raise ValueError("Wrong manifest format")
    planned = document["episodes"]
    for key in ("episode_uid", "grasp_uid", "control_sha256"):
        if len({e[key] for e in planned}) != len(planned):
            raise ValueError("Duplicate " + key)
    if {e["split"] for e in planned} != {"train", "dev"}:
        raise ValueError("Use only full training and development grasps")
    protected = set(document["excluded_instances"])
    old = historical_ids()
    by_run = {}
    for e in planned:
        if (
            e["run_uid"] in old
            or e["episode_uid"] in old
            or e["instance"] in protected
            or e["purpose"] != "teacher_demonstration"
        ):
            raise ValueError("Exclude historical pilots, calibration and evaluation trials")
        if not all(
            isinstance(e[k], str) and e[k].strip()
            for k in (
                "session",
                "grasp_uid",
                "instance",
                "grasp_point",
                "gain_source",
                "object_id",
                "run_uid",
                "episode_uid",
            )
        ):
            raise ValueError("Missing grasp identity")
        if by_run.setdefault(e["run_uid"], e["split"]) != e["split"]:
            raise ValueError("Keep a shared Owner run within one split")
        if e["grasp_uid"] == "ALL":
            raise ValueError("Reserved aggregate name")
        if e["intervention"] is not False or e["dropped"] is not False or e["held"] is not True:
            raise ValueError("Retain failed attempts in the registry, never imitate their unverified actions")
        if not all(
            type(e[k]) is int for k in ("lift_tick", "transport_tick", "supported_tick", "release_tick")
        ) or not (0 <= e["lift_tick"] < e["transport_tick"] < e["supported_tick"] < e["release_tick"]):
            raise ValueError("Record independent ordered outcome events")
        if not all(math.isfinite(e[k]) and e[k] > 0 for k in ("target_N", "band_N", "dwell_s", "width_mm")):
            raise ValueError("Each recording needs site-confirmed physical quantities")
    return planned


def recording_identity(manifest, record):
    """A committed folder and a successful, real Teacher grasp are separate facts."""
    run = manifest["provenance"]["run_config"]
    config = manifest["config"]
    if (
        run.get("backend") != "b601"
        or run.get("dry_run") is not False
        or run.get("initial_mode") != "hybrid"
        or run.get("student") is not None
        or run.get("rl") is not None
        or run.get("pilot_preload")
        or manifest["episode_uid"] != record["episode_uid"]
        or run["runtime"]["control_hz"] != 50
        or config.get("object_id") != record["object_id"]
        or record["object_id"] in ("unspecified", "unknown")
    ):
        raise ValueError("Not a matching physical, recorded Teacher demonstration")
    result = manifest["task_result"]
    if result != "success" and not (
        result == "unknown"
        and record.get("verified_outcome") == "success"
        and isinstance(record.get("outcome_source"), str)
        and record["outcome_source"].strip()
    ):
        raise ValueError("Recorded failure or unverified outcome")
    gains = {
        k: run["teacher"].get(k)
        for k in (
            "controller_type",
            "kp_deg_per_N",
            "ki_deg_per_N_s",
            "integral_deadband_N",
            "p_force_filter_tau_s",
        )
    }
    return {
        "recorded_outcome": result,
        "recorded_object": config["object_id"],
        "initial_gains": gains,
        "startup_target_N": run["teacher"]["force_target_N"],
    }


def read_episode(root, record, *, pilot=False):
    """Reconcile the committed ledger, Raw and per-axis evidence, without reinterpreting v1 states."""
    root = root.resolve()
    uid = record["episode_uid"]
    manifest = json.loads((root / "meta/teacher_episodes" / f"{uid}.json").read_bytes())
    source = {} if pilot else recording_identity(manifest, record)
    frame_path = resolve_artifact(root, manifest["files"]["frames"]["path"])
    control_path = resolve_artifact(root, manifest["files"]["control"]["path"])
    table, native, verification = read_recording(root, uid)
    if (
        verification["control_sha256"] != record["control_sha256"]
        or verification["run_uid"] != record["run_uid"]
        or manifest["files"]["frames"]["sha256"] != sha256_file(frame_path)
    ):
        raise ValueError("Recording identity or digest mismatch")
    ids = [json.loads(line)["control_tick_id"] for line in frame_path.open(encoding="utf8")]
    if len(set(ids)) != len(ids) or ids != sorted(ids) or table.tick_id.duplicated().any():
        raise ValueError("Invalid frame index")
    good = set(ids)
    controls = []
    for line in control_path.open(encoding="utf8"):
        row = json.loads(line)
        if row["tick_id"] in good:
            controls.append(row)
        elif row.get("label_valid") and row.get("gripper_action_source") == "teacher":
            raise ValueError("Unaccounted valid Teacher action")
    if [r["tick_id"] for r in controls] != ids or sha256_file(control_path) != record["control_sha256"]:
        raise ValueError("Recording changed during read")
    native = native[native.is_valid].sort_values(["timestamp_ns", "sequence"])
    if native.sequence.duplicated().any():
        raise ValueError("Nonunique native identity")
    events = list(
        native[
            ["sequence", "timestamp_ns", "arrival_timestamp_ns", "force_left_N", "force_right_N"]
        ].itertuples(index=False, name=None)
    )
    verification.update(frames=len(ids), raw_valid=len(events), **source)
    return controls, events, verification


def eligible(r):
    """Keep label exclusions distinct from valid earlier actions that still affect physics."""
    if r.get("feedback_stage") != "force_feedback":
        return r.get("feedback_stage") or "other"
    if r.get("gripper_action_source") != "teacher" or not r.get("teacher_active"):
        return "non_teacher"
    if not r.get("label_valid") or not r.get("action_label_valid"):
        return "invalid_label"
    if r.get("clip_flags") or r.get("safety_override"):
        return "modified_action"
    if successful_write(r) is None:
        return "no_write"
    return "ok"


def linked_boundary(controls, index, transition):
    """The prior reference must be the adjacent successful submission in this contact episode."""
    if index <= 0 or index >= len(controls):
        return False
    row = controls[index]
    prev = controls[index - 1]
    start, end = transition.split("->")
    written = successful_write(prev)
    return (
        row.get("phase_at_tick_start") == row.get("phase_before") == prev.get("phase") == start
        and row.get("phase") == row.get("phase_after") == end
        and row.get("transition") == row.get("hybrid_transition") == transition
        and row.get("prev_successful_tick_id") == prev.get("tick_id") == row["tick_id"] - 1
        and row.get("q_prev_sent_deg") == prev.get("q_sent_deg")
        and row.get("epoch") == prev.get("epoch")
        and row.get("segment_id") == prev.get("segment_id")
        and row.get("close_sign") == prev.get("close_sign")
        and written is not None
        and written <= prev["send_end_ns"] <= row["decision_anchor_ns"]
    )


def check_stages(controls, record, pilot):
    """Bind manual event ticks to the actual transition, held segment and first submitted opening."""
    target = record["target_N"]
    if len({(r["target_source"], r["target_version"]) for r in controls}) != 1 or any(
        r["force_target_effective_N"] != target
        or r["force_target_requested_N"] != target
        or r.get("pilot_preload")
        for r in controls
    ):
        raise ValueError("Target change, ramp or wrong preload")
    starts = [i for i, r in enumerate(controls) if r["feedback_stage"] == "reset"]
    if len(starts) != 1:
        raise ValueError("Require one reset per Teacher grasp")
    start = starts[0]
    reset = controls[start]
    if (
        not linked_boundary(controls, start, "FOLLOW->FORCE_TRACK")
        or reset["phase"] != "FORCE_TRACK"
        or reset.get("delta_i_deg") != 0.0
        or reset.get("delta_p_deg") != 0.0
        or not (
            0 < reset["contact_force_threshold_N"] <= (reset["force_left_N"] + reset["force_right_N"]) * 0.5
        )
        or not math.isclose(
            reset["close_sign"] * (reset["q_sent_deg"] - reset["q_prev_sent_deg"]),
            reset["delta_contact_deg"],
            abs_tol=2e-5,
            rel_tol=0,
        )
        or reset["gripper_action_source"] != "transition"
        or reset.get("teacher_active")
        or not reset.get("contact_estimate_valid")
        or reset["contact_estimate"] != "contact"
        or reset["clip_flags"]
        or reset["delta_contact_deg"] != reset["delta_raw_deg"]
        or reset["delta_contact_deg"] > 0
        or reset.get("label_valid")
        or successful_write(reset) is None
    ):
        raise ValueError("Expected a pure reset from a valid contact")
    if any(r["feedback_stage"] == "force_feedback" or r.get("teacher_active") for r in controls[:start]):
        raise ValueError("Feedback or preload before reset")
    if pilot:
        return
    ending = next(
        (i for i, r in enumerate(controls) if i > start and r["feedback_stage"] != "force_feedback"), None
    )
    if ending is None or ending == start + 1:
        raise ValueError("Missing verified exit from a hold")
    release = controls[ending]
    hold = controls[start + 1 : ending]
    if (
        not linked_boundary(controls, ending, "FORCE_TRACK->FOLLOW_WAIT_CLEAR")
        or release["tick_id"] != record["release_tick"]
        or release["phase_before"] != "FORCE_TRACK"
        or release["phase"] != "FOLLOW_WAIT_CLEAR"
        or release["gripper_action_source"] != "teleop"
        or successful_write(release) is None
        or release["close_sign"] * (release["q_sent_deg"] - release["q_prev_sent_deg"]) >= 0
        or any(r["feedback_stage"] == "force_feedback" for r in controls[ending:])
    ):
        raise ValueError("Release is not an observed opening at the end of the same hold")
    if any(
        r["phase"] != "FORCE_TRACK"
        or r["gripper_action_source"] != "teacher"
        or not r["teacher_active"]
        or r["epoch"] != reset["epoch"]
        or r["segment_id"] != reset["segment_id"]
        for r in hold
    ):
        raise ValueError("Unexpected feedback source or discontinuity")
    eligible_ticks = {r["tick_id"] for r in hold if successful_write(r) is not None}
    if not all(record[k] in eligible_ticks for k in ("lift_tick", "transport_tick", "supported_tick")):
        raise ValueError("Action events do not belong to the same feedback hold")


def encode_episode(controls, events, record, *, pilot=False):
    """Rebuild each decision incrementally, including the reset and previous-grasp barrier."""
    tforce = np.array([a[1] for a in events], dtype=np.int64)
    hist = History()
    features_out = []
    labels = []
    labels_excluded = Counter()
    target = record["target_N"]
    since = None
    settled = False
    aligned = False
    trial_id = record["run_uid"]
    valid_ticks = {r["tick_id"] for r in controls}
    if not pilot and any(
        record[k] not in valid_ticks
        for k in ("lift_tick", "transport_tick", "supported_tick", "release_tick")
    ):
        raise ValueError("Outcome events are not part of this recording")
    resets = [r["tick_id"] for r in controls if r["feedback_stage"] == "reset"]
    if len(resets) != 1:
        raise ValueError("Use one contact reset per independent trial")
    check_stages(controls, record, pilot)
    if not pilot and resets[0] >= record["lift_tick"]:
        raise ValueError("Require a completed alignment before lift")
    if len({r["close_sign"] for r in controls}) != 1:
        raise ValueError("Changed coordinate sign")
    committed = None
    for row in controls:
        t = row["decision_anchor_ns"]
        if committed is not None and committed > t:
            raise ValueError("The current decision precedes the previous receipt")
        committed = row.get("send_end_ns")
        status = eligible(row)
        if row["run_uid"] != trial_id or row["close_sign"] not in (-1, 1):
            raise ValueError("Changed run or orientation")
        if row["feedback_stage"] in ("reset", "force_feedback") and (
            row["force_target_effective_N"] != target or row["force_target_requested_N"] != target
        ):
            raise ValueError("Target change, ramp or wrong preload")
        if row.get("rl") or row.get("student_prediction") is not None:
            raise ValueError("Unexpected shadow, learner, or preload")
        if status != "ok":
            labels_excluded[status] += 1
        if aligned and row["feedback_stage"] != "force_feedback":
            aligned = False
            hist = History()
        if successful_write(row) is None or not row["force_valid"] or not row["feedback_valid"]:
            hist = History()
            aligned = False
            if status == "ok":
                raise ValueError("Supposed label lacks usable evidence")
            continue
        hist.observe(row)
        if row["feedback_stage"] == "reset":
            aligned = True
        if status == "ok":
            if not aligned:
                raise ValueError("Feedback has no preceding successful contact reset")
            if not pilot and row["tick_id"] >= record["release_tick"]:
                raise ValueError("Cannot use post-release feedback as a label")
            bounds = tforce.searchsorted([t - WINDOW_NS, t], side="right")
            visible = [s for s in events[bounds[0] : bounds[1]] if s[2] <= t]
            batch = hist.batch(row, visible)
            x = features(batch)[0]
            delta = row["close_sign"] * (row["q_sent_deg"] - row["q_prev_sent_deg"])
            if not math.isclose(delta, row["u_label_deg_s"] * row["dt_control_s"], abs_tol=1e-8):
                raise ValueError("Velocity/increment mismatch")
            features_out.append(x)
            phase = "pilot_review"
            if not pilot:
                error = 0.5 * (row["force_left_N"] + row["force_right_N"]) - target
                if abs(error) <= record["band_N"]:
                    since = t if since is None else since
                    settled |= t - since >= round(record["dwell_s"] * 1e9)
                else:
                    since = None
                phase = (
                    "loading"
                    if not settled
                    else (
                        "stable_hold"
                        if since is not None
                        else "underforce_recovery"
                        if error < 0
                        else "overforce_correction"
                    )
                )
            labels.append(
                {
                    "run_uid": trial_id,
                    "tick_id": row["tick_id"],
                    "split": record["split"],
                    "phase": phase,
                    "target_N": target,
                    "delta_deg": delta,
                    "q_raw_deg": row["q_measured_deg"],
                    "q_sent_raw_deg": row["q_sent_deg"],
                    "q_prev_raw_deg": row["q_prev_sent_deg"],
                    "close_sign": row["close_sign"],
                    "anchor_ns": t,
                    "write_ns": successful_write(row),
                }
            )
        hist.commit(row)
    if not labels:
        raise ValueError("No eligible feedback")
    return np.stack(features_out), pd.DataFrame(labels), dict(labels_excluded)


def integrity_examples(controls, record, manifest):
    """Negative controls on recorded receipts. Synthetic event ticks here are never exported as outcomes."""
    feedback = [r for r in controls if r["feedback_stage"] == "force_feedback"]
    reset = next(r for r in controls if r["feedback_stage"] == "reset")
    exit_row = next(r for r in controls if r["phase"] == "FOLLOW_WAIT_CLEAR")
    fixture = {
        **record,
        "object_id": manifest["config"]["object_id"],
        "lift_tick": feedback[0]["tick_id"],
        "transport_tick": feedback[len(feedback) // 2]["tick_id"],
        "supported_tick": feedback[-1]["tick_id"],
        "release_tick": exit_row["tick_id"],
    }
    recording_identity(manifest, fixture)
    check_stages(controls, fixture, False)
    failures = {}

    def reject(name, func, *args):
        try:
            func(*args)
        except ValueError as e:
            failures[name] = str(e)
        else:
            raise ValueError("Invalid fixture accepted: " + name)

    reject("wrong_object", recording_identity, manifest, {**fixture, "object_id": "__mismatched__"})
    reject("known_failure", recording_identity, {**manifest, "task_result": "failure"}, fixture)
    reject(
        "late_events",
        check_stages,
        controls,
        {
            **fixture,
            "lift_tick": exit_row["tick_id"] + 1,
            "transport_tick": exit_row["tick_id"] + 2,
            "supported_tick": exit_row["tick_id"] + 3,
            "release_tick": exit_row["tick_id"] + 4,
        },
        False,
    )
    for name, src, mod in (
        ("wrong_preload", controls[0], {"force_target_requested_N": 1.8}),
        ("impure_reset", reset, {"teacher_active": True}),
        ("hidden_p", reset, {"delta_p_deg": 0.001}),
        ("hidden_i", reset, {"delta_i_deg": 0.001}),
        ("wrong_edge", reset, {"phase_before": "FORCE_TRACK"}),
        ("missing_transition", reset, {"transition": None}),
        ("false_contact", reset, {"contact_force_threshold_N": reset["force_mean_N"] + 1.0}),
        ("stale_reset", reset, {"q_prev_sent_deg": reset["q_prev_sent_deg"] + 0.1}),
        ("stale_exit", exit_row, {"q_prev_sent_deg": exit_row["q_prev_sent_deg"] + 0.1}),
        ("nonadjacent_reset", reset, {"prev_successful_tick_id": reset["tick_id"] - 2}),
        ("nonadjacent_exit", exit_row, {"prev_successful_tick_id": exit_row["tick_id"] - 2}),
        ("wrong_direction", exit_row, {"q_sent_deg": exit_row["q_prev_sent_deg"]}),
    ):
        changed = [{**r, **mod} if r is src else r for r in controls]
        reject(name, check_stages, changed, fixture, False)
    from lerobot.force_student.fv04_online import valid_observation

    for name, mod in (
        ("wrong_angle", {"q_measured_deg": 99.0}),
        ("wrong_time", {"feedback_received_ns": feedback[0]["feedback_received_ns"] + 1}),
        ("wrong_force", {"force_mean_N": 99.0}),
    ):
        if valid_observation({**feedback[0], **mod}):
            raise ValueError("Inconsistent measurement accepted")
        failures[name] = "conflicts with physical record"
    return failures


def audit_pilot(root, cache, out):
    """Cross-check independent incremental replay against the Stage 7 batch encoder, slot for slot."""
    frozen = json.loads((root / CONTRACT_PATH).read_bytes())
    x, y, meta, receipt = load_cache(cache)
    if receipt["contract_sha256"] != sha256_file(root / CONTRACT_PATH):
        raise ValueError("Changed pilot source")
    results = []
    for item in frozen["episodes"]:
        record = {**item, "control_sha256": item["files"]["control"]["sha256"]}
        rows, raw, info = read_episode(root / item["root"], record, pilot=True)
        original = json.loads(
            (root / item["root"] / "meta/teacher_episodes" / f"{item['episode_uid']}.json").read_bytes()
        )
        info["negative_schema_checks"] = integrity_examples(rows, record, original)
        online, table, counts = encode_episode(rows, raw, record, pilot=True)
        use = meta.run_uid.eq(item["run_uid"])
        np.testing.assert_array_equal(table.tick_id.to_numpy(), meta[use].tick_id.to_numpy())
        np.testing.assert_array_equal(table.delta_deg.to_numpy(dtype="f4"), y[use])
        delta = abs(online - x[use])
        j = delta.max(0).argmax()
        info.update(
            excluded=counts,
            n=len(online),
            equal=int((delta == 0).all(1).sum()),
            max_error=float(delta.max()),
            column=COLUMNS[j] if delta.max() > 0 else None,
        )
        print(item["run_uid"], len(online), counts, info["max_error"], info["column"], flush=True)
        results.append(info)
    save_json(out, {"code": revision(), "fingerprint": receipt["fingerprint"], "runs": results})
    if any(r["max_error"] > 1e-6 for r in results):
        raise ValueError("Frame and online input mismatch")


def prepare_manifest(manifest, out):
    document = json.loads(manifest.read_bytes())
    records = validate_plan(document)
    arrays, tables, runs = [], [], []
    intervals = {}
    for record in records:
        root = (manifest.parent / record["root"]).resolve()
        controls, raw, receipt = read_episode(root, record)
        occupied = intervals.setdefault(record["run_uid"], [])
        first, last = controls[0]["tick_id"], controls[-1]["tick_id"]
        if any(first <= hi and lo <= last for lo, hi in occupied):
            raise ValueError("Overlapping segments within an Owner run")
        occupied.append((first, last))
        x, labels, counts = encode_episode(controls, raw, record)
        for field in (
            "grasp_uid",
            "session",
            "episode_uid",
            "instance",
            "grasp_point",
            "object_id",
            "gain_source",
        ):
            labels[field] = record[field]
        runs.append({**{k: v for k, v in record.items() if k != "root"}, **receipt, "excluded": counts})
        arrays.append(x)
        tables.append(labels)
    checked_cache(
        out,
        np.vstack(arrays),
        pd.concat(tables),
        {"source": "new", "runs": runs, "source_sha256": sha256_file(manifest)},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--manifest", type=Path)
    group.add_argument("--check-pilot", type=Path)
    parser.add_argument("--cache", type=Path, default=ROOT / "outputs/fv04/data/pilot")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.manifest:
        prepare_manifest(args.manifest, args.output)
    else:
        audit_pilot(args.check_pilot, args.cache, args.output)
