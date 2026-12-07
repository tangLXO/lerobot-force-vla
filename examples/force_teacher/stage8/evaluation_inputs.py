"""Read existing B601 receipts into the common trial evaluator. Originals and collection ledgers stay read-only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from lerobot.datasets.sensor_window import SensorStreamReader
from lerobot.force_student.pilot_data import load_pilot_data, sha256_file

from ..stage7.collection import ROOT, outside_dataset
from ..stage7.collection_fixture import signals
from ..stage7.collection_qc import recording, recovery_evidence
from .evaluation import MATCH, OUTCOMES, VERSION, evaluate, finite

OUTPUT = ROOT / "outputs/b601_stage8_engineering/evaluation"
LEGACY_RECEIPT = ROOT / "outputs/b601_stage8_engineering/collection/legacy_receipt.json"


def motion(timestamps, positions):
    if len(positions) < 2:
        return None
    q = np.asarray(positions, dtype="<f8")
    t = np.array(timestamps, dtype="<i8")
    if q.shape != (len(t), 6) or not np.isfinite(q).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Invalid achieved six-axis trajectory")
    digest = hashlib.sha256((t - t[0]).tobytes() + q.tobytes()).hexdigest()
    relative = (t - t[0]).astype(np.float64)
    grid = np.linspace(0.0, relative[-1], 21)
    profile = np.column_stack([np.interp(grid, relative, q[:, j]) for j in range(6)])
    return {
        "trace_sha256": digest,
        "joint_path_deg": float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum()),
        "duration_s": float(t[-1] - t[0]) / 1e9,
        "time_normalized_deg": profile.tolist(),
    }


def target(at, version, binding, requested, effective, language_source, effective_source):
    return {
        "at_ns": int(at),
        "revision": int(version),
        "binding": binding,
        "language_N": requested,
        "language_source": language_source,
        "predicted_N": None,
        "prediction_source": None,
        "effective_N": effective,
        "effective_source": effective_source,
    }


def point(i, at, stage, valid, src, arr, left, right):
    """Use the recorded control-cycle ID for continuity, including nonzero acquisition starts."""
    usable = bool(valid) and finite(left) and finite(right)
    return {
        "row_index": int(i),
        "at_ns": int(at),
        "phase": stage,
        "valid": usable,
        "force_ns": src,
        "arrival_ns": arr,
        "left_N": left if usable else None,
        "right_N": right if usable else None,
    }


def native_pair(at, valid, left, right):
    """Keep every native acquisition attempt. Incomplete or invalid bilateral pairs cannot certify a peak."""
    usable = bool(valid) and finite(left) and finite(right)
    return {
        "at_ns": int(at),
        "valid": usable,
        "left_N": left if usable else None,
        "right_N": right if usable else None,
    }


def native_source(row):
    values = row.get("values")
    values = values if isinstance(values, dict) else {}
    return native_pair(
        row["timestamp_ns"],
        row.get("is_valid") is True,
        values.get("left.normal_force"),
        values.get("right.normal_force"),
    )


def trial_base(key, session, evidence, instruction, method):
    return {
        "schema": VERSION,
        "trial_id": key,
        "independent_id": key,
        "session_id": session,
        "evidence": evidence,
        "instruction": instruction,
        "method": method,
        "regrasp_verified": None,
        "force_window_complete": None,
        "match": dict.fromkeys(MATCH),
        "targets": [],
        "samples": [],
        "native": [],
        "latency_ms": {},
        "outcomes": dict.fromkeys(OUTCOMES),
        "outcome_source": None,
        "recovery_events": [],
        "completion_status": "unknown",
        "failure_reason": None,
        "arm_motion": None,
    }


def teacher_examples():
    archive = json.loads((ROOT / "outputs/b601_stage7_engineering/collection/legacy_audit.json").read_bytes())
    entries = {x["run_uid"]: x for x in archive["trials"]}
    cases = []
    for ep in load_pilot_data(ROOT):
        if ep.split != "dev":
            continue
        meta = entries[ep.run_uid]
        t = ep.ticks
        method = {
            "name": "recorded_teacher",
            "backbone": "human_teleoperation",
            "feedback": "Teacher_I-P",
            "tactile_history": "recorded_native",
            "gain_provenance": meta["teacher"],
        }
        # Historical recordings identify the run and archive. A session/date split is not inferred.
        rec = trial_base(ep.run_uid, "historical_session_unverified", "historical_teacher", ep.task, method)
        rec.update(
            data_reference={
                "dataset_root": meta["root"],
                "control_sha256": meta["control_sha256"],
                "episode_uid": ep.episode_uid,
                "recorded_overall_outcome": meta["recorded_task_outcome"],
            },
            completion_status="saved",
            force_max_age_ms=float(t.force_max_age_ms.iloc[0]),
        )
        rec["match"].update(
            object_instance=meta["object_id"],
            contact_condition=meta["contact_condition_id"],
            control_hz=50,
            handover_id="recorded_teacher",
            instruction_case=ep.task,
        )
        rec["targets"] = [
            target(
                t.decision_anchor_ns.iloc[0],
                int(t.target_version.iloc[0]),
                meta["object_id"],
                meta["target_N"],
                float(t.force_target_effective_N.iloc[0]),
                "original pilot instruction annotation",
                "recorded Owner target",
            )
        ]
        if t.force_target_effective_N.nunique() != 1:
            raise ValueError("Historical example has an unrepresented target transition")
        rec["samples"] = [
            {
                **point(
                    r.tick_id,
                    r.decision_anchor_ns,
                    "feedback" if r.feedback_stage == "force_feedback" else "other",
                    r.current_force_valid,
                    int(r.force_timestamp_ns) if r.current_force_valid else None,
                    int(r.force_arrival_timestamp_ns) if r.current_force_valid else None,
                    float(r.force_left_N) if r.current_force_valid else None,
                    float(r.force_right_N) if r.current_force_valid else None,
                ),
                "frame_index": int(r.frame_index),
            }
            for r in t.itertuples()
        ]
        rec["native"] = [
            native_pair(r.timestamp_ns, r.is_valid, r.force_left_N, r.force_right_N)
            for r in ep.native.itertuples()
        ]
        rec["arm_motion"] = motion(t.decision_anchor_ns, t[[f"arm_{j}_deg" for j in range(6)]].to_numpy())
        cases.append(rec)
    return cases


def synthetic_examples():
    frames, rows, labels, markers, rules, host, native = signals()
    events = recovery_evidence(frames, rows, labels, markers, rules, host, native)
    method = {
        "name": "feedback_fixture",
        "backbone": "scripted",
        "feedback": "fixture",
        "tactile_history": "synthetic_400Hz",
    }
    rec = trial_base("sim-one-grasp", "sim-fixture", "simulation", "hold fixture at 5 N", method)
    rec.update(
        force_max_age_ms=50.0,
        completion_status="finished",
        regrasp_verified=True,
        force_window_complete=True,
        expected_sample_range=[0, len(rows)],
        outcome_source="stage7 synthetic drop and reviewed recovery fixture",
        outcomes={**dict.fromkeys(OUTCOMES), "held_through_transport": False, "dropped": True},
    )
    rec["targets"] = [
        target(frames[0]["decision_anchor_ns"], 1, "fixture", 5.0, 5.0, "authored fixture", "fixture Owner")
    ]
    rec["samples"] = [
        point(
            i,
            r["decision_anchor_ns"],
            "feedback",
            True,
            r["decision_anchor_ns"],
            r["decision_anchor_ns"],
            r["force_mean_N"],
            r["force_mean_N"],
        )
        for i, r in enumerate(rows)
    ]
    rec["native"] = [
        {"at_ns": t, "left_N": v, "right_N": v, "valid": True}
        for t, v in zip(native[0], native[2], strict=True)
    ]
    rec["recovery_events"] = [
        {
            **e,
            "source": "independent fixture marker and stage7 recovery_evidence",
            "confirmed_ns": frames[e["confirmed_frame"]]["decision_anchor_ns"]
            if e.get("returned_to_band")
            else None,
        }
        for e in events
    ]
    rec["arm_motion"] = motion([f["decision_anchor_ns"] for f in frames], np.zeros((len(frames), 6)))
    rec["match"] = dict.fromkeys(MATCH, "same_fixture")
    rec["match"]["control_hz"] = 50
    return [rec]


def collection_trial(a):
    """Convert a B4 campaign row. Unobserved failure details and predictions remain missing."""
    method = a.get("evaluation_method") or {
        "name": "Teacher",
        "backbone": "human_teleoperation",
        "feedback": "Teacher_I-P",
        "tactile_history": "observed",
        "teacher": a.get("teacher") or a.get("teacher_initial"),
    }
    archived = {
        e["run_uid"]: e
        for e in json.loads(
            (ROOT / "outputs/model_development_20261126/teacher_pilot_index.json").read_bytes()
        )["episodes"]
    }
    pilot = archived.get(a.get("run_uid"))
    evidence = "historical_teacher" if pilot else "physical"
    rec = trial_base(a["trial_id"], a["session_id"], evidence, a.get("raw_instruction"), method)
    rec.update(
        regrasp_verified=True if a.get("regrasp_evidence") else None,
        completion_status=a["state"],
        operator_outcome=a.get("operator_outcome"),
        failure_reason=a.get("reason")
        if a["state"] in ("unsaved", "failed", "interrupted", "aborted")
        or a.get("operator_outcome") == "failure"
        else None,
        force_max_age_ms=50.0,
        data_reference={
            "dataset": a.get("dataset"),
            "episode_uid": a.get("episode_uid"),
            "run_uid": a.get("run_uid"),
            "technical_valid": a.get("technical_valid"),
            "completion_reason": a.get("reason"),
            "collection_quality_gaps": a.get("gaps", []),
            "operator_outcome": a.get("operator_outcome"),
            "recorded_overall_outcome": a.get("recorded_task_outcome"),
        },
    )
    if a.get("run_uid"):
        rec["independent_id"] = a["run_uid"]
    rec["match"].update(
        object_instance=a.get("object_id"),
        contact_condition=a.get("contact_condition_id"),
        grasp_point=(a.get("contact") or {}).get("grasp_point"),
        arm_motion_id=a.get("route_id"),
        instruction_case=a.get("scenario"),
    )
    rec["match"].update(a.get("evaluation_matching") or {})
    consequences = {"drop": "dropped", "intervention": "human_takeover", "protection": "protective_stop"}
    explicit = a.get("physical_outcome_evidence") or {}
    for k in OUTCOMES:
        if type(explicit.get(k)) is bool and explicit.get("source") and explicit.get("evidence"):
            rec["outcomes"][k] = explicit[k]
            rec["outcome_source"] = explicit["source"]
    for e in a.get("events", []):
        if e.get("event") in consequences:
            rec["outcomes"][consequences[e["event"]]] = True
            rec["outcome_source"] = "collection marker and physical review"
    if a["state"] != "saved" or not a.get("technical_valid"):
        return rec
    root = Path(a["dataset"])
    manifest, control, frames, identity = recording(root, a["episode_uid"])
    if identity["run_uid"] != a["run_uid"]:
        raise ValueError("Collection provenance does not match the original recording")
    source_directory = root / "teacher" / a["episode_uid"]
    for kind in ("control", "frames"):
        key = kind + "_sha256"
        actual = sha256_file(source_directory / (kind + ".jsonl"))
        if not (actual == identity[key] == a.get(key)):
            raise ValueError(f"Collection provenance does not match the original {kind} recording")
        rec["data_reference"][key] = actual
    by_tick = {r["tick_id"]: r for r in control}
    if len(by_tick) != len(control):
        raise ValueError("Duplicate control cycle in the recorded source")
    cfg = manifest["provenance"]["run_config"]
    rec["force_max_age_ms"] = cfg["safety"]["force_max_age_ms"]
    rec["match"].update(
        control_hz=cfg["runtime"].get("control_hz"),
        safety_profile=hashlib.sha256(json.dumps(cfg["safety"], sort_keys=True).encode()).hexdigest(),
    )
    bindings = a.get("bindings", [])
    # The frozen single-object pilot gives both the original sentence and its annotated numeric request.
    # Formal trials use independently reviewed time-varying B4 bindings.
    if (
        not bindings
        and pilot
        and all(
            pilot.get(k) == value
            for k, value in (
                ("episode_uid", a["episode_uid"]),
                ("task", a.get("raw_instruction")),
                ("object_id", a.get("object_id")),
                ("control_sha256", identity["control_sha256"]),
                ("frames_sha256", identity["frames_sha256"]),
            )
        )
    ):
        bindings = [
            {
                "start": 0,
                "stop": pilot["frames"],
                "active_object": pilot["object_id"],
                "object_targets_N": {pilot["object_id"]: pilot["target_N"]},
            }
        ]
        language_source = "recorded original instruction and matching single-object annotation in frozen teacher_pilot_index"
    else:
        language_source = "B4 binding on spoken instruction"
    last = None
    missing_ticks = []
    for frame in frames:
        i = frame["frame_index"]
        tick_id = frame["control_tick_id"]
        row = by_tick.get(tick_id)
        at = frame["decision_anchor_ns"]
        if row is None:
            missing_ticks.append(tick_id)
            rec["samples"].append(
                {
                    **point(tick_id, at, "unknown", False, None, None, None, None),
                    "frame_index": i,
                    "control_observed": False,
                }
            )
            continue
        if row["decision_anchor_ns"] != at:
            raise ValueError("Saved frame and control cycle have different decision clocks")
        binding = next((b for b in bindings if b["start"] <= i < b["stop"]), {})
        obj = binding.get("active_object")
        requested = (binding.get("object_targets_N") or {}).get(obj)
        effective = row.get("force_target_effective_N")
        key = (
            obj,
            requested,
            effective,
            row.get("target_version", 0),
            binding.get("task_version"),
            binding.get("grasp_id"),
        )
        if key != last:
            event = target(
                at,
                key[3],
                obj,
                requested,
                effective,
                language_source if requested is not None else None,
                "recorded Owner control target",
            )
            event["source_task_version"], event["grasp_id"] = key[4:]
            if rec["targets"] and event["revision"] == rec["targets"][-1]["revision"]:
                event["transition"] = (
                    "binding_boundary" if (key[:2], key[4:]) != (last[:2], last[4:]) else "effective_ramp"
                )
            rec["targets"].append(event)
            last = key
        rec["samples"].append(
            {
                **point(
                    tick_id,
                    at,
                    "feedback" if row.get("feedback_stage") == "force_feedback" else "other",
                    row.get("force_valid") is True,
                    row.get("force_timestamp_ns"),
                    row.get("force_arrival_timestamp_ns"),
                    row.get("force_left_N"),
                    row.get("force_right_N"),
                ),
                "frame_index": i,
            }
        )
    rec["data_reference"].update(
        saved_frames=len(frames),
        source_control_rows=len(control),
        unlinked_control_rows=len(set(by_tick).difference(f["control_tick_id"] for f in frames)),
        missing_control_ticks_for_saved_frames=missing_ticks,
    )
    raw = SensorStreamReader(root, episode_uid=a["episode_uid"]).read_raw(instance=manifest["force_instance"])
    rec["native"] = [native_source(r) for r in raw]
    rec["arm_motion"] = motion(
        [f["decision_anchor_ns"] for f in frames], [f["state_deg"][:6] for f in frames]
    )
    rec["recovery_events"] = [
        {
            **e,
            "source": "B4 independent recovery QC",
            "confirmed_ns": frames[e["confirmed_frame"]]["decision_anchor_ns"]
            if e.get("returned_to_band")
            else None,
        }
        for e in a.get("recovery", [])
    ]
    return rec


def campaign_trials(path):
    src = json.loads(path.read_bytes())
    if src.get("schema") == "stage8_collection_audit_v1":
        rows = src["trials"]
    elif src.get("evaluation_trial", {}).get("schema") == "stage8_collection_trial_v1":
        rows = [src["evaluation_trial"]]
    else:
        raise ValueError("Expected a B4 collection campaign or its published historical trial receipt")
    return [collection_trial(row) for row in rows if row["state"] != "planned"]


def main(campaign, output):
    outside_dataset(output)
    for path in ("trial_inputs.json", "evaluation.json"):
        if campaign and campaign.resolve() == (output / path).resolve():
            raise ValueError("Evaluation outputs must be separate from the collection input")
    cases = (
        campaign_trials(campaign)
        if campaign
        else teacher_examples() + campaign_trials(LEGACY_RECEIPT) + synthetic_examples()
    )
    report = evaluate(cases, band_N=0.5, dwell_s=0.2, max_gap_s=0.06, required_band_fraction=None)
    output.mkdir(parents=True, exist_ok=True)
    (output / "trial_inputs.json").write_text(
        json.dumps(cases, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )
    (output / "evaluation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )
    print(
        [
            (r["trial_id"], r["valid_force_ticks"], r["trial_force_mae_N"], r["native_peak_N"])
            for r in report["trials"]
        ]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign", type=Path)
    p.add_argument("--output", type=Path, default=OUTPUT)
    main(**vars(p.parse_args()))
