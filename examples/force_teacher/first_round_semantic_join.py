"""Join actual language/Owner receipts to native-force scores and independent field observations."""

import hashlib
import json
from pathlib import Path

from lerobot.force_student.portable_feedback import PortableTask

ENDPOINTS = {
    "transfer": {
        "correct_object_and_order",
        "held_throughout",
        "release_on_permission",
        "separated",
        "landing_correct",
    },
    "continue_holding": {"correct_object_and_order", "held_throughout", "no_unauthorized_release"},
    "cancel": {"no_unauthorized_grasp", "object_stayed_in_place"},
}


def intersection(values):
    if False in values:
        return False
    return True if values and all(v is True for v in values) else None


def artifact(base, ref):
    if not ref or not ref.get("path") or not ref.get("sha256"):
        return None
    path = base / ref["path"]
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ref["sha256"]:
            return None
    return path


def verified_trace(physical):
    root = Path(physical["run_root"])
    identity = physical["source_files"]
    for folder in (root / "trace", root / "stream", root):
        manifest = artifact(folder, {"path": "manifest.json", "sha256": identity.get("manifest_sha256")})
        if manifest is None:
            continue
        doc = json.loads(manifest.read_text(encoding="utf-8-sig"))
        if (
            doc.get("run_uid") != physical["run_uid"]
            or doc.get("metadata", {}).get("backend") != "b601"
            or doc.get("complete") is not True
        ):
            continue
        return all(
            isinstance(identity.get(k), dict)
            and identity[k] == doc["files"].get(k)
            and artifact(folder, {"path": k, "sha256": identity[k].get("sha256")}) is not None
            for k in ("control.jsonl", "raw_force.jsonl")
        )
    return False


def matching_owner(event, row, attempt, physical, window, method_names):
    # Only the recorded Owner can witness activation. A replay packet, a submitted intent alone,
    # and a matching number in an operator's evaluation schedule all lack this evidence.
    path = artifact(Path(physical["run_root"]), event.get("owner_receipt_file"))
    if path is None or window is None or window.get("start_ns") is None or not row.get("track"):
        return False
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    packet = PortableTask.from_payload(event["owner_packet"])
    stamp, c = packet.stamp, packet.condition
    stored = [e for e in doc.get("events", []) if e["id"] == event["id"]]
    if len(stored) != 1:
        return False
    entry = stored[0]
    applied = entry["applied_ns"]
    if stamp.producer not in (attempt["method"], method_names[attempt["method"]]):
        return False
    if (
        entry["owner_status"] not in ("accepted", "target_updated")
        or entry["owner_packet"] != event["owner_packet"]
    ):
        return False
    if (
        doc.get("schema") != "b601.applied_owner_language/1"
        or doc.get("run_uid") != physical["run_uid"]
        or doc.get("manifest_sha256") != physical["source_files"]["manifest_sha256"]
        or stamp.attempt.grasp != physical["run_uid"]
        or stamp.attempt.task != attempt["attempt_id"]
        or stamp.attempt.revision != event["revision"]
        or stamp.attempt.object_id != row["track"]["id"]
        or not stamp.valid_at(applied, stamp.attempt)
        or stamp.source_ns != event["source_ns"]
        or applied != window.get("target_activation_ns")
        or applied > window["start_ns"]
        or entry["window_index"] != window["index"]
        or entry["effective_target_n"] != window["target_n"]
    ):
        return False
    # A force-only revision legitimately omits permissions. It needs a separate same-revision intent
    # receipt to establish permissions before a joint-language success can be recorded.
    intent = packet
    if packet.intent == "update_target":
        if "intent_packet" not in entry or "intent_accepted_ns" not in entry:
            return False
        intent = PortableTask.from_payload(entry["intent_packet"])
        if (
            intent.stamp.producer != stamp.producer
            or intent.stamp.attempt != stamp.attempt
            or not intent.stamp.valid_at(entry["intent_accepted_ns"], stamp.attempt)
            or not applied <= entry["intent_accepted_ns"] <= window["start_ns"]
        ):
            return False
    raw = row["raw"]
    if (
        intent.intent != raw["intent"]
        or intent.subtask_ref != f"{row['track']['class']}/{row['phase']}"
        or raw["object_ref"] != row["track"]["class"]
        or raw["subtask"] != row["phase"]
        or (intent.grasp_probability, intent.release_probability)
        != (raw["grasp_probability"], raw["release_probability"])
        or row["grasp"] != (raw["grasp_probability"] >= 0.5)
        or row["release"] != (raw["release_probability"] >= 0.5)
    ):
        return False
    slot = row["slot"]
    return bool(
        slot
        and c
        and c.kind == "C1"
        and c.origin in (attempt["method"], method_names[attempt["method"]])
        and row["active_n"] == c.target_force_N == window["target_n"]
        and tuple(c.source_span or ()) == (slot["start"], slot["number_end"])
        and raw["selected_span"] == slot
        and raw["active_force_N"] == row["active_n"]
    )


def independent_outcomes(base, attempt, spec, groups, physical, applicable):
    """Use a same-attempt annotation and its actual evidence file; positive endpoints are fixed per task."""
    path = artifact(base, attempt.get("observation_file"))
    observed = {} if path is None else json.loads(path.read_text(encoding="utf-8-sig"))
    kind = spec["_task_kind"]
    required = ENDPOINTS[kind]
    if (
        observed.get("attempt_id") != attempt["attempt_id"]
        or not groups
        or observed.get("grasp_groups") != groups
        or observed.get("kind") not in {"independent_observer", "independent_video"}
        or artifact(base, observed.get("evidence_file")) is None
    ):
        return None
    vals = [observed.get("outcomes", {}).get(k) for k in required]
    if any(v is not None and type(v) is not bool for v in vals):
        raise ValueError("Physical endpoints must be boolean or unknown")
    for uid in groups.values():
        note = physical[uid].get("observation") or {}
        observation_path = artifact(
            Path(physical[uid]["run_root"]),
            {"path": "physical_observation.json", "sha256": note.get("source_file_sha256")},
        )
        if (
            note.get("run_uid") != uid
            or observation_path is None
            or json.loads(observation_path.read_text(encoding="utf-8-sig"))
            != {k: v for k, v in note.items() if k != "source_file_sha256"}
        ):
            vals.append(None)
        mode = note.get("support_mode")
        if note.get("dropped") is True:
            vals.append(False)
        if uid in applicable and kind in {"transfer", "continue_holding"}:
            vals.append(note.get("held") if mode == "suspended" or kind == "continue_holding" else None)
            if kind == "transfer":
                vals.extend([note.get("actually_released"), note.get("landing_correct")])
            elif note.get("actually_released") is True:
                vals.append(False)
    return intersection(vals)


def join(path, keys, scored, grade, methods):
    tasks = json.loads(path.read_text(encoding="utf-8-sig"))
    if (
        tasks.get("schema") != "b601.executed_language_events/1"
        or scored.get("schema") != "b601.first_round_physical/1"
    ):
        raise ValueError("Expected actual execution ledger and common physical report")
    physical = {a["run_uid"]: a for a in scored["attempts"] if a["run_uid"]}
    if len(physical) != sum(bool(a["run_uid"]) for a in scored["attempts"]):
        raise ValueError("Duplicate physical grasp identity")
    attempts = tasks["attempts"]
    ids = [r["attempt_id"] for r in attempts]
    if len(set(ids)) != len(ids) or set(ids) != set(keys):
        raise ValueError("Each preregistered task needs one ledger entry, including aborts")
    used_runs, rows, verified_runs = {}, [], {}
    for attempt in attempts:
        aid, method = attempt["attempt_id"], attempt["method"]
        if method not in methods or attempt["execution"] not in {"shared_planner", "model_six_axes"}:
            raise ValueError("Unknown actual method or six-axis source")
        spec = keys[aid]
        if spec["_task_kind"] not in ENDPOINTS:
            raise ValueError("Unknown complete-task criterion")
        expected = {k for k in spec if not k.startswith("_")}
        event_ids = [e["id"] for e in attempt["events"]]
        if not expected or not set(event_ids) <= expected or len(event_ids) != len(set(event_ids)):
            raise ValueError("Missing protocol or duplicate/unregistered evaluation event")
        groups, windows, applicable = {}, {}, set()
        semantics, controls, all_ok = [], [], []
        for event in attempt["events"]:
            eid, uid = event["id"], event["run_uid"]
            key = spec[eid]
            group = key["grasp_group"]
            if (
                not group
                or not uid
                or groups.setdefault(group, uid) != uid
                or used_runs.setdefault(uid, (aid, group)) != (aid, group)
            ):
                raise ValueError("Independent grasp identity disagrees with the preregistered group")
            window_key = uid, event["window_index"]
            previous = windows.setdefault(window_key, eid)
            if previous != eid and key.get("share_window_with") != previous:
                raise ValueError("Physical window reused without an explicitly shared observation")
            phys = physical.get(uid)
            if (
                phys is None
                or phys["backend"] != "b601"
                or event["trace_manifest_sha256"] != phys["source_files"].get("manifest_sha256")
            ):
                raise ValueError("Real grasp identity or trace fingerprint mismatch")
            row = dict(event["raw_prediction"])
            if (
                row["kind"] != "actual_executed_prediction"
                or row["method"] != method
                or row["instruction"] != attempt["instruction"]
            ):
                raise ValueError("Counterfactual, replay or wrong method in a real execution")
            row.update(id=eid, attempt_id=aid)
            grade({eid: key}, [row])
            semantic = row["semantic_correct"]
            semantics.append(semantic)
            window = next((w for w in phys["windows"] if w["index"] == event["window_index"]), None)
            if uid not in verified_runs:
                verified_runs[uid] = verified_trace(phys)
            verified = verified_runs[uid] and matching_owner(event, row, attempt, phys, window, methods)
            control = None
            if key["slot"] is not None:
                applicable.add(uid)
                control = intersection(
                    [
                        phys["physical_control_pass"],
                        window.get("tracking_pass") if window else None,
                        True
                        if verified and phys.get("trace_complete") is True and not phys["errors"]
                        else None,
                    ]
                )
                controls.append(control)
                all_ok.extend(
                    [control, float(key["slot"]["newtons"]) == window["target_n"] if verified else None]
                )
            else:
                # A trace with no force window cannot establish a causal cancellation/standstill.
                # Its raw semantics and independent outcomes remain reportable.
                all_ok.append(None)
            if phys["protective_abort"] is True or (phys.get("observation") or {}).get("dropped") is True:
                all_ok.append(False)
            row.update(
                actual_run_uid=uid,
                window_index=event["window_index"],
                owner_packet=event["owner_packet"],
                physical_owner_effective_n=window["target_n"] if verified else None,
                measured_force_n=window["mean_force_n"] if verified else None,
                physical_control_pass=control,
                holding_outcome=phys.get("observation"),
                owner_binding_verified=verified,
            )
            rows.append(row)
        if set(event_ids) != expected:
            semantics.append(None)
            controls.append(None)
        observed = independent_outcomes(path.parent, attempt, spec, groups, physical, applicable)
        status = (
            False
            if attempt["status"] in {"aborted", "failed", "takeover"}
            else True
            if attempt["status"] == "completed"
            else None
        )
        attempt["semantic_correct"], attempt["physical_control_pass"] = (
            intersection(semantics),
            intersection(controls),
        )
        attempt["complete_task_pass"] = intersection([status, observed, attempt["semantic_correct"], *all_ok])
    return {"attempts": attempts, "events": rows}
