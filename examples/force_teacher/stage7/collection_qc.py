"""Read-only coverage and recovery checks for the external acquisition ledger."""

import bisect
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from .collection_plan import PHASES, named, number, read, require

# The original standalone acceptance and marker scripts import their sibling modules.
TEACHER_EXAMPLES = Path(__file__).resolve().parents[1]
if str(TEACHER_EXAMPLES) not in sys.path:
    sys.path.append(str(TEACHER_EXAMPLES))

from check_collection_trial import feedback_summary, history_summary, recording  # noqa: E402
from collection_labels import assess_labels, isolation  # noqa: E402
from collection_markers import align  # noqa: E402

from lerobot.datasets.sensor_window import SensorStreamReader  # noqa: E402
from lerobot.force_control.demonstration_validation import validate_demonstration  # noqa: E402


def capture(root, uid):
    valid = validate_demonstration(root, uid, verify_video=True)
    require(valid["valid"], " | ".join(valid["errors"]))
    manifest, controls, frames, identity = recording(root, uid)
    by_tick = {r["tick_id"]: r for r in controls}
    rows = [by_tick[f["control_tick_id"]] for f in frames]
    run = manifest["provenance"]["run_config"]
    require(all(set(f["cameras"]) == {"front", "wrist"} for f in frames), "missing one of the two views")
    tactile = history_summary(root, manifest, frames)
    require(tactile["frames_with_no_eligible_force"] == 0, "frame without a causal tactile observation")
    require(tactile["native_pairs_outside_frame_current_views"] > 0, "native history unavailable")
    for f in frames:
        require(
            len(f["joint_feedback"]) == 7
            and all(
                j["is_valid"] and j["receive_timestamp_ns"] <= f["decision_anchor_ns"]
                for j in f["joint_feedback"]
            ),
            "invalid source joint snapshot",
        )
    feedback, _ = feedback_summary(frames, controls, {"purposes": [], "recovery": []})
    raw = SensorStreamReader(root, episode_uid=uid).read_raw(instance=manifest["force_instance"])
    raw.sort(key=lambda sample: sample["timestamp_ns"])
    times, arrived, means, fingers = [], [], [], [[], []]
    for sample in raw:
        times.append(sample["timestamp_ns"])
        arrived.append(sample["arrival_timestamp_ns"])
        if sample["is_valid"]:
            left, right = (sample["values"][key] for key in ("left.normal_force", "right.normal_force"))
            fingers[0].append(left)
            fingers[1].append(right)
            means.append((left + right) / 2)
        else:
            means.append(None)
    limits = {p["name"]: (p["minimum_deg"], p["maximum_deg"]) for p in run["b601"]["control"]["profiles"]}
    violations = []
    for axis, name in enumerate(manifest["joint_names"]):
        lower, upper = limits[name]
        if any(not lower <= f["action_deg"][axis] <= upper for f in frames):
            violations.append(name)
    info = {
        "technical_valid": True,
        "episode_uid": uid,
        "run_uid": identity["run_uid"],
        "frames_sha256": identity["frames_sha256"],
        "control_sha256": identity["control_sha256"],
        "frames": len(frames),
        "decoded_views": ["front", "wrist"],
        "native_pairs": tactile["raw_valid_pairs"],
        "observed_raw_hz": tactile["observed_raw_hz"],
        "minimum_pairs_after_1_5s": tactile["min_pairs_after_full_duration"],
        "feedback_actions": feedback["n_supervised"],
        "control_phases": dict(Counter(r["feedback_stage"] for r in rows)),
        "recorded_task_outcome": manifest["task_result"],
        "object_id": manifest["config"]["object_id"],
        "contact_condition_id": manifest["config"]["contact_condition_id"],
        "teacher": {key: run["teacher"][key] for key in ("kp_deg_per_N", "ki_deg_per_N_s")},
        "target_N": run["teacher"]["force_target_N"],
        "observed_effective_targets_N": sorted({f["force_target_N"] for f in frames}),
        "native_peak_left_right_N": [max(side) for side in fingers],
        "invalid_native_attempts": means.count(None),
        "largest_native_interval_ms": max((b - a for a, b in zip(times, times[1:], strict=False)), default=0)
        / 1e6,
        "submitted_axes_outside_recorded_limits": violations,
    }
    return info, frames, rows, identity, run, (times, arrived, means)


def fresh_feedback(row, teacher=True):
    return (
        row.get("feedback_valid") is True
        and row.get("force_valid") is True
        and (not teacher or row.get("gripper_action_source") == "teacher" and row.get("label_valid") is True)
        and row.get("action_label_valid") is True
        and row.get("send_status") == "submitted"
        and row.get("safety_override") is False
        and row.get("failure_reason") is None
        and row.get("prev_successful_tick_id") == row["tick_id"] - 1
        and all(number(row.get(k)) for k in ("force_target_effective_N", "force_mean_N", "u_label_deg_s"))
    )


def window_ok(rows, max_gap_s, teacher=True):
    return (
        bool(rows)
        and all(fresh_feedback(r, teacher) for r in rows)
        and len({r["epoch"] for r in rows}) == 1
        and len({r["force_target_effective_N"] for r in rows}) == 1
        and all(
            b["tick_id"] == a["tick_id"] + 1
            and 0 < b["decision_anchor_ns"] - a["decision_anchor_ns"] <= max_gap_s * 1e9
            for a, b in zip(rows, rows[1:], strict=False)
        )
    )


def native_band(native, start, end, target, rules):
    times, arrived, means = native
    first, stop = bisect.bisect_right(times, start) - 1, bisect.bisect_right(times, end)
    if first < 0 or first >= stop or end - times[stop - 1] > rules["max_gap_s"] * 1e9:
        return False
    return (
        all(v is not None and abs(v - target) <= rules["band_N"] for v in means[first:stop])
        and all(t <= end for t in arrived[first:stop])
        and all(
            b - a <= rules["max_gap_s"] * 1e9
            for a, b in zip(times[first : stop - 1], times[first + 1 : stop], strict=True)
        )
    )


def recovery_evidence(frames, rows, labels, markers, rules, host, native):
    """Count independently stamped perturbations, eligibility, response and physical outcomes separately."""
    aligned = align(markers, frames, labels["session_id"], labels["trial_id"], host)
    ids = [e["event_id"] for e in aligned]
    require(len(ids) == len(set(ids)), "duplicate independent event ID")
    intervals = {}
    for event in labels["recovery"]:
        if event["value"] != "unknown":
            require(event["event_id"] not in intervals, "duplicate recovery interval ID")
            intervals[event["event_id"]] = event
    times = [r["decision_anchor_ns"] for r in rows]
    output = []
    for j, marker in enumerate(aligned):
        event_id, direction, t = marker["event_id"], marker["direction"], marker["marker_ns"]
        item = {
            "event_id": event_id,
            "type": direction,
            "marker_ns": t,
            "cause": marker["cause"],
            "eligible": False,
            "returned_to_band": False,
            "effective_recovery": False,
        }
        output.append(item)
        if direction == "sham":
            item["status"] = (
                "sham_inside_recording" if marker["marker_inside_recording"] else "outside_recording"
            )
            continue
        first = marker["first_eligible_frame"]
        event = intervals.get(event_id)
        if first is None or event is None:
            item["status"] = "outside_recording" if first is None else "missing_reviewed_interval"
            continue
        if not (
            event["start"] <= first < event["stop"]
            and event["value"] == direction
            and all(event.get(k) == marker[k] for k in ("object", "grasp_id", "task_version"))
            and event["source"] in {"dual_camera_review", "operator_marker"}
            and named(event.get("evidence"))
        ):
            item["status"] = "marker_and_review_disagree"
            continue
        baseline_start = bisect.bisect_right(times, t - rules["baseline_s"] * 1e9) - 1
        baseline = rows[max(baseline_start, 0) : first]
        if (
            baseline_start < 0
            or not window_ok(baseline, rules["max_gap_s"])
            or t - baseline[-1]["decision_anchor_ns"] > rules["max_gap_s"] * 1e9
            or any(abs(r["force_target_effective_N"] - r["force_mean_N"]) > rules["band_N"] for r in baseline)
            or (j and aligned[j - 1]["marker_ns"] >= times[baseline_start])
            or not native_band(
                native, times[baseline_start], t - 1, baseline[0]["force_target_effective_N"], rules
            )
        ):
            item["status"] = "missing_independent_stable_baseline"
            continue
        deadline = t + rules["horizon_s"] * 1e9
        stop = min(event["stop"], bisect.bisect_right(times, deadline))
        if j + 1 < len(aligned):
            stop = min(stop, bisect.bisect_left(times, aligned[j + 1]["marker_ns"]))
        post = rows[first:stop]
        if not post or not window_ok(baseline[-1:] + post, rules["max_gap_s"]):
            item["status"] = "missing_contiguous_feedback_or_target_changed"
            continue
        deviation = [r["force_target_effective_N"] - r["force_mean_N"] for r in post]
        sign = -1 if direction == "over" else 1
        if direction == "contact_change":
            first_out = next((i for i, d in enumerate(deviation) if abs(d) > rules["band_N"]), None)
            if first_out is not None:
                sign = 1 if deviation[first_out] > 0 else -1
        excursion = next((i for i, d in enumerate(deviation) if sign * d > rules["band_N"]), None)
        if excursion is None:
            item["status"] = "no_matching_excursion"
            continue
        correction = next(
            (
                i
                for i in range(excursion, len(post))
                if sign * deviation[i] > rules["band_N"] and sign * post[i]["u_label_deg_s"] > 0
            ),
            None,
        )
        if correction is None:
            item["status"] = "no_direction_matched_submitted_correction"
            continue
        item.update(eligible=True, observed_outcome=event["outcome"], correction_frame=first + correction)
        in_band_since = None
        for i in range(correction + 1, len(post)):
            if abs(deviation[i]) > rules["band_N"]:
                in_band_since = None
            else:
                if in_band_since is None:
                    in_band_since = first + i
                now = times[first + i]
                dwell = int(round(rules["return_dwell_s"] * 1e9))
                if now - times[in_band_since] >= dwell and native_band(
                    native, now - dwell, now, post[i]["force_target_effective_N"], rules
                ):
                    item.update(returned_to_band=True, confirmed_frame=first + i)
                    break
        adverse = [
            e["type"]
            for e in labels["events"]
            if e["type"] in {"drop", "operator_intervention"}
            and first <= e["frame"] < event["stop"]
            and all(e.get(k) == marker[k] for k in ("object", "grasp_id", "task_version"))
        ]
        item["effective_recovery"] = (
            item["returned_to_band"]
            and event["outcome"] == "recovered"
            and event["source"] == "dual_camera_review"
            and not adverse
        )
        item["status"] = "effective" if item["effective_recovery"] else "observed_without_verified_recovery"
        item["adverse_events"] = adverse
    for event_id in sorted(intervals.keys() - set(ids)):
        output.append(
            {
                "event_id": event_id,
                "type": intervals[event_id]["value"],
                "status": "no_independent_marker",
                "eligible": False,
                "returned_to_band": False,
                "effective_recovery": False,
            }
        )
    return output


def motion_phases(frames, rows, labels, protocol, rules):
    """Visual stages come from reviewed spans. Controlled skill spans also need measured motion."""
    found = {}
    expected_object = protocol["object_id"]
    for span in labels["stages"]:
        if span["source"] == "dual_camera_review" and span.get("object") == expected_object:
            value = {
                "approach": "approach",
                "lift": "lift",
                "carry": "carry",
                "stable": "placing",
            }.get(span["value"])
            if value:
                found.setdefault(value, []).append(span["start"])
    for event in labels["events"]:
        if event["source"] == "dual_camera_review" and event.get("object") == expected_object:
            if event["type"] == "separated":
                found.setdefault("release", []).append(event["frame"])
            if event["type"] in {"support", "stable"}:
                found.setdefault("placing", []).append(event["frame"])
            if event["type"] == "contact_reset" and rows[event["frame"]]["feedback_stage"] == "reset":
                found.setdefault("grasp", []).append(event["frame"])
    previous = 0
    for span in labels.get("acquisition_intervals", []):
        a, b, value = span["start"], span["stop"], span["value"]
        require(
            type(a) is int and type(b) is int and previous <= a < b <= len(rows),
            "overlapping skill intervals",
        )
        previous = b
        require(
            value in {"loading", "fixed_loading", "fixed_dwell", "fixed_unloading", "steady_hold"},
            "unknown acquisition skill",
        )
        require(
            span.get("source") == "dual_camera_review"
            and named(span.get("evidence"))
            and span["object"] == expected_object
            and named(span.get("grasp_id"))
            and type(span["task_version"]) is int
            and span["task_version"] >= 0,
            "skill review missing identity/provenance",
        )
        segment = rows[a:b]
        if not window_ok(segment, rules["max_gap_s"], teacher=value == "steady_hold"):
            continue
        first, last = segment[0], segment[-1]
        q = [r["q_measured_deg"] for r in segment]
        if any(not number(v) for v in q):
            continue
        if not all(min(f["tactile_N"]) > 0 for f in frames[a:b]):
            continue
        sec = (last["decision_anchor_ns"] - first["decision_anchor_ns"]) / 1e9
        arms_still = all(
            max(axis) - min(axis) <= 1.0
            for axis in zip(*(f["state_deg"][:6] for f in frames[a:b]), strict=True)
        )
        sent = [r["q_sent_deg"] for r in segment]
        if value == "fixed_dwell":
            if sec >= 0.5 and arms_still and max(q) - min(q) <= 0.25 and max(sent) - min(sent) <= 0.25:
                found.setdefault(value, []).append(a)
        elif value == "steady_hold":
            if sec >= rules["return_dwell_s"] and all(
                abs(r["force_target_effective_N"] - r["force_mean_N"]) <= rules["band_N"] for r in segment
            ):
                found.setdefault(value, []).append(a)
        else:
            sign = -1 if value == "fixed_unloading" else 1
            fresh_positions = {f["joint_feedback"][-1]["receive_timestamp_ns"] for f in frames[a:b]}
            dq = sign * first["close_sign"] * (q[-1] - q[0])
            df = sign * (last["force_mean_N"] - first["force_mean_N"])
            if (
                len(fresh_positions) >= 8
                and dq >= 0.5
                and df >= rules["band_N"]
                and (value == "loading" or arms_still)
            ):
                found.setdefault(value, []).append(a)
    return found


def phases_in_order(found, requested):
    previous = -1
    for name in requested:
        eligible = [index for index in found.get(name, []) if index >= previous]
        if not eligible:
            return False
        previous = min(eligible)
    return True


def audit_saved(attempt, markers, plan, registry_path=None, *, verified=None, historical=False):
    assigned = json.loads(attempt["assignment"])
    root, uid = Path(attempt["dataset"]), attempt["episode_uid"]
    result = {"technical_valid": False, "gaps": [], "phases": [], "recovery": []}
    try:
        info, frames, rows, context, run, native = verified if verified is not None else capture(root, uid)
        result.update(info)
        if not historical:
            require(
                attempt["start_ns"]
                <= frames[0]["decision_anchor_ns"]
                <= frames[-1]["decision_anchor_ns"]
                <= attempt["end_ns"],
                "source anchors fall outside registered attempt on the capture clock",
            )
        labels = read(attempt["labels"])
        # Reuse the Stage 4 label semantics. A B-only controlled capture may declare
        # no Stage 4 task head; the external skill checklist is its stated purpose.
        gaps = assess_labels(labels, context, [f["control_tick_id"] for f in frames])
        if assigned["family"] == "B" and not labels["purposes"]:
            gaps = [g for g in gaps if g != "assign complete trial/session, split and intended purposes"]
        result["gaps"].extend(gaps)
        for field in ("trial_id", "session_id", "role"):
            require(labels[field] == assigned[field], f"companion and frozen sheet disagree on {field}")
        for field in ("object_id", "contact_condition_id", "target_N", "teacher"):
            require(result[field] == assigned[field], f"recorder and frozen sheet disagree on {field}")
        if not historical:
            review = labels.get("acquisition_contact_review") or {}
            result["contact_review"] = review
            if not (
                review.get("source") in {"dual_camera_review", "operator_marker"}
                and named(review.get("evidence"))
                and review.get("object") == assigned["object_id"]
                and review.get("contact_condition_id") == assigned["contact_condition_id"]
                and all(
                    review.get(k) == assigned["contact"][k] for k in ("grasp_point", "orientation", "support")
                )
            ):
                result["gaps"].append(
                    "actual grasp point/orientation/support lacks matching independent evidence"
                )
        require(
            assigned["object_id"] in labels["objects"]
            and assigned["object"]["contact_class"] == labels["contact_class"],
            "companion object or contact class differs from sheet",
        )
        identities = {
            (r["grasp_id"], r["task_version"])
            for key in ("stages", "events", "recovery", "acquisition_intervals")
            for r in labels.get(key, [])
            if r.get("object") == assigned["object_id"] and r.get("grasp_id")
        }
        require(
            len({grasp for grasp, _ in identities}) <= 1, "multiple physical grasps in one registered trial"
        )
        require(
            all(
                plan["holdout"]["objects"].get(obj, assigned["role"]) == assigned["role"]
                for obj in labels["objects"]
            ),
            "a scene object crosses its preregistered holdout",
        )
        require(
            all(t == assigned["target_N"] for t in info["observed_effective_targets_N"]),
            "effective target changed within this fixed-target assignment",
        )
        safety = run["safety"]
        peaks = result["native_peak_left_right_N"]
        if any(
            p >= safety[f"hard_force_limit_{side}_N"]
            for p, side in zip(peaks, ("left", "right"), strict=True)
        ):
            result["gaps"].append("recorded single-finger hard force limit reached")
        if not run["teacher"]["target_min_N"] <= assigned["target_N"] <= run["teacher"]["target_max_N"]:
            result["gaps"].append("outside recorded Teacher target limits")
        if result["submitted_axes_outside_recorded_limits"]:
            result["gaps"].append("submitted position exceeds recorded joint bounds")
        if result["largest_native_interval_ms"] > safety["force_max_age_ms"]:
            result["gaps"].append("native sample gap exceeds recorded force freshness limit")
        if assigned["role"] in {"train", "sealed"}:
            pilot = read(
                TEACHER_EXAMPLES.parents[1] / "outputs/model_development_20261126/teacher_pilot_index.json"
            )
            if any(
                any(e[k] == info[k] for k in ("run_uid", "episode_uid", "frames_sha256", "control_sha256"))
                for e in pilot["episodes"]
            ):
                result["gaps"].append(
                    "historical development recording cannot enter formal training or testing"
                )
        if labels.get("force_claim") == "strict_unseen_setpoint" or registry_path:
            require(
                registry_path is not None, "strict unseen-force claim requires a verified lineage registry"
            )
            isolation_gaps, _ = isolation(labels, read(registry_path), registry_path.parent)
            result["gaps"].extend(isolation_gaps)
        phase_frames = motion_phases(frames, rows, labels, assigned, plan["recovery_qc"])
        result["phases"] = sorted(phase_frames)
        result["phase_first_frames"] = {phase: min(times) for phase, times in phase_frames.items()}
        result["recovery"] = recovery_evidence(
            frames, rows, labels, markers, plan["recovery_qc"], attempt["host"], native
        )
        result["missing_required_phases"] = sorted(set(assigned["required_phases"]) - set(result["phases"]))
        if not result["missing_required_phases"] and not phases_in_order(
            phase_frames, assigned["required_phases"]
        ):
            result["gaps"].append("required physical stages out of order")
        adverse = [
            e["type"]
            for e in labels["events"]
            if e["type"] in {"drop", "wrong_contact", "operator_intervention"}
        ]
        result["adverse_events"] = adverse
        if adverse and result["recorded_task_outcome"] == "success":
            result["gaps"].append("declared task success conflicts with documented adverse event")
        if (
            attempt["operator_outcome"] in {"success", "failure"}
            and attempt["operator_outcome"] != result["recorded_task_outcome"]
        ):
            result["gaps"].append("operator and recorded physical outcome disagree")
        eligible = {e["type"] for e in result["recovery"] if e["eligible"]}
        result["missing_required_recovery"] = sorted(set(assigned["required_recovery"]) - eligible)
    except (KeyError, ValueError, OSError, TypeError, RuntimeError, IndexError) as exc:
        result["gaps"].append(str(exc))
    return result


def campaign(db, registry_path=None):
    import sqlite3

    db.row_factory = sqlite3.Row
    config = db.execute("SELECT * FROM config").fetchone()
    plan = json.loads(config["plan"])
    attempts = []
    fingerprints = {}
    for a in db.execute("SELECT * FROM attempt ORDER BY rowid"):
        assigned = json.loads(a["assignment"])
        markers = [
            json.loads(m["record"])
            for m in db.execute("SELECT record FROM marker WHERE id=? ORDER BY rowid", (a["id"],))
        ]
        result = {
            **assigned,
            "state": a["state"],
            "operator": a["operator"],
            "start_utc": a["start_utc"],
            "end_utc": a["end_utc"],
            "host": a["host"],
            "reason": a["reason"],
            "operator_outcome": a["operator_outcome"] or "unknown",
            "outcome_note": a["outcome_note"],
            "regrasp_evidence": a["regrasp_evidence"],
            "markers": markers,
            "technical_valid": False,
            "gaps": [],
            "phases": [],
            "recovery": [],
        }
        if a["state"] == "saved":
            result.update(audit_saved(a, markers, plan, registry_path))
            if not named(a["regrasp_evidence"]):
                result["gaps"].append("missing independent regrasp evidence")
            for k in ("run_uid", "frames_sha256", "control_sha256"):
                if result.get(k):
                    fingerprints.setdefault((k, result[k]), []).append(result)
        if named(a["regrasp_evidence"]):
            fingerprints.setdefault(("independent_regrasp_evidence", a["regrasp_evidence"]), []).append(
                result
            )
        attempts.append(result)
    for (k, _), duplicates in fingerprints.items():
        if len(duplicates) > 1:
            for trial in duplicates:
                trial["gaps"].append(f"recording reused across attempts ({k})")
                trial["duplicate_recording"] = True
    return {
        "plan_schema": plan["schema"],
        "settings_path": config["settings_path"],
        "settings_sha256": config["settings_sha256"],
        "summary": summarize(attempts),
        "attempts": attempts,
    }


def summarize(attempts, group=True):
    started = [r for r in attempts if r["state"] != "planned"]
    regrasp = [r for r in started if named(r.get("regrasp_evidence")) and not r.get("duplicate_recording")]
    valid = [r for r in regrasp if r["technical_valid"] and not r["gaps"]]
    complete = [
        r for r in valid if not r.get("missing_required_phases") and not r.get("missing_required_recovery")
    ]
    events = [e for r in valid for e in r["recovery"]]
    if not started:
        coverage = "planned_only"
    elif len(complete) == len(attempts):
        coverage = "all_registered_trials_have_requested_evidence"
    elif complete:
        coverage = "partial_requested_coverage"
    else:
        coverage = "no_trials_with_complete_requested_evidence"
    result = {
        "coverage_status": coverage,
        "planned": len(attempts),
        "started": len(started),
        "states": dict(Counter(r["state"] for r in attempts)),
        "confirmed_independent_regrasps": len(regrasp),
        "recording_valid": sum(r["technical_valid"] for r in started),
        "observed_task_outcomes": dict(
            Counter(r.get("recorded_task_outcome", r.get("operator_outcome", "unknown")) for r in started)
        ),
        "usable_regrasps_with_all_requested_evidence": len(complete),
        "successful_demos_with_all_requested_evidence": sum(
            r["recorded_task_outcome"] == "success" for r in complete
        ),
        "by_family": {
            k: {
                "started": sum(r["family"] == k for r in started),
                "confirmed_regrasps": sum(r["family"] == k for r in regrasp),
                "complete_evidence": sum(r["family"] == k for r in complete),
            }
            for k in ("A", "B")
        },
        "phase_coverage_regrasps": {k: sum(k in r["phases"] for r in valid) for k in sorted(PHASES)},
        "stamped_nonsham_events": sum(
            m["direction"] != "sham" for r in started for m in r.get("markers", [])
        ),
        "eligible_recovery_events": sum(e["eligible"] for e in events),
        "effective_recovery_events": sum(e["effective_recovery"] for e in events),
        "regrasps_with_effective_recovery": sum(
            any(e["effective_recovery"] for e in r["recovery"]) for r in valid
        ),
        "recovery_outcomes": dict(Counter(e["status"] for e in events)),
        "eligible_by_direction": dict(Counter(e["type"] for e in events if e["eligible"])),
        "effective_by_direction": dict(Counter(e["type"] for e in events if e["effective_recovery"])),
    }
    if group:
        cells = {}
        fields = ("role", "session_id", "family", "object_id", "contact_condition_id", "target_N")
        for row in attempts:
            key = tuple(row[k] for k in fields) + tuple(
                row["teacher"][k] for k in ("kp_deg_per_N", "ki_deg_per_N_s")
            )
            cells.setdefault(key, []).append(row)
        result["by_condition"] = [
            {
                **dict(zip((*fields, "kp_deg_per_N", "ki_deg_per_N_s"), key, strict=True)),
                **summarize(rows, False),
            }
            for key, rows in cells.items()
        ]
    return result


def legacy_audit(project, index_path, annotations, data_root=None):
    """Validate original episodes, then join pre-existing dual-view review by exact run and episode UID."""
    index = read(index_path)
    with annotations.open(encoding="utf-8-sig", newline="") as file:
        reviewed = {r["run_uid"]: r for r in csv.DictReader(file)}
    prior = project / "outputs/b601_system_stage4/collection"
    archived = {}
    for name in ("bottle_legacy_labels.json", "plush_legacy_labels.json"):
        path = prior / name
        companion = read(path)
        archived[companion["episode_uid"]] = (path, companion)
    plan = read(Path(__file__).with_name("collection_pilot.json"))
    trials = []
    for item in index["episodes"]:
        relative = Path(item["root"])
        root = data_root / relative.relative_to("outputs") if data_root else project / relative
        uid = item["episode_uid"]
        verified = capture(root, uid)
        info, frames = verified[:2]
        require(
            all(
                info[k] == item[k]
                for k in ("episode_uid", "run_uid", "frames_sha256", "control_sha256", "frames")
            ),
            "verified source differs from frozen development index",
        )
        annotation = reviewed[item["run_uid"]]
        require(
            annotation["episode_uid"] == uid and int(annotation["frames"]) == len(frames),
            "review identity mismatch",
        )
        phases = []
        for key, start, stop in (
            ("carry", "air_start", "air_stop_exclusive"),
            ("stable", "stable_start", "stable_stop_exclusive"),
        ):
            if annotation[start] and annotation[stop]:
                require(
                    0 <= int(annotation[start]) < int(annotation[stop]) <= len(frames),
                    "review span outside source",
                )
                phases.append(key)
        trial = {
            **info,
            "root": str(root.resolve()),
            "reviewed_phases": phases,
            "archived_companion_qc": None,
        }
        if uid in archived:
            path, companion = archived[uid]
            assignment = {k: companion[k] for k in ("session_id", "trial_id", "role")}
            assignment.update(
                {k: info[k] for k in ("object_id", "contact_condition_id", "teacher", "target_N")}
            )
            assignment.update(
                family="A",
                object={"contact_class": companion["contact_class"]},
                required_phases=["carry"],
                required_recovery=[],
            )
            attempt = {
                "assignment": json.dumps(assignment),
                "dataset": root,
                "episode_uid": uid,
                "labels": path,
                "host": "historical-host-unrecorded",
                "operator_outcome": "unknown",
            }
            checked = audit_saved(
                attempt, [], plan, prior / "legacy_registry.json", verified=verified, historical=True
            )
            trial["archived_companion_qc"] = {
                "source": str(path.resolve()),
                "declared_uses": companion["purposes"],
                **{
                    k: checked.get(k)
                    for k in (
                        "technical_valid",
                        "gaps",
                        "phases",
                        "recovery",
                        "missing_required_phases",
                        "missing_required_recovery",
                    )
                },
            }
        trials.append(trial)
    excluded = []
    for item in index["excluded_manifests"]:
        manifest = read(project / item["manifest"])
        require(not manifest["complete"] and manifest["status"] == item["status"], "excluded source changed")
        excluded.append(
            {
                "episode_uid": manifest["episode_uid"],
                "status": manifest["status"],
                "physical_result": manifest["task_result"],
                "recorder_error": manifest.get("error"),
            }
        )
    require(len({r["run_uid"] for r in trials}) == len(trials), "duplicate development run")
    return {
        "origin": "historical development only",
        "index": str(index_path.resolve()),
        "visual_review": str(annotations.resolve()),
        "independent_marker_sources_supplied": [],
        "summary": {
            "development_runs": len(trials),
            "frames": sum(r["frames"] for r in trials),
            "native_pairs": sum(r["native_pairs"] for r in trials),
            "feedback_actions": sum(r["feedback_actions"] for r in trials),
            "physical_review_runs_by_phase": dict(Counter(p for r in trials for p in r["reviewed_phases"])),
            "recorder_outcomes": dict(Counter(r["recorded_task_outcome"] for r in trials)),
            "excluded_recording_manifests": dict(Counter(r["status"] for r in excluded)),
            "independently_stamped_recovery_events_available": sum(
                e["eligible"]
                for t in trials
                if t["archived_companion_qc"]
                for e in t["archived_companion_qc"]["recovery"]
            ),
            "formal_train_or_test_admissions": 0,
        },
        "trials": trials,
        "incomplete_manifests": excluded,
    }
