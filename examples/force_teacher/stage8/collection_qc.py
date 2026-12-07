"""Read-only trial evidence and event scoring over the existing Teacher and marker contracts."""

from collections import Counter
from pathlib import Path

from ..stage7.collection_plan import named, read, require
from ..stage7.collection_qc import (
    align,
    assess_labels,
    capture,
    isolation,
    motion_phases,
    phases_in_order,
    recovery_evidence,
)
from .collection import ROOT, assignment, markers, planned_phrase, trial_folder, write


def _gain_by_frame(initial, rows):
    profile = initial
    timeline = []
    for r in rows:
        update = r.get("parameter_update")
        if update and update.get("teacher"):
            profile = update["teacher"]
        timeline.append(profile)
    return timeline


def utterances(aligned):
    return [
        {
            "frame": e["first_eligible_frame"],
            "source_ns": e["marker_ns"],
            "task_version": e["task_version"],
            "verbatim": e["raw_utterance"],
            "source": "operator_marker",
            "event_id": e["event_id"],
        }
        for e in aligned
        if e["marker_inside_recording"] and named(e.get("raw_utterance"))
    ]


def seed_marked_labels(labels, frames, events, host, task, plan, phrase):
    """Transcribe actual operator intentions; human camera judgments remain empty until reviewed."""
    aligned = align(events, frames, labels["session_id"], labels["trial_id"], host)
    sequence = [e for e in aligned if e["marker_inside_recording"]]
    labels["instruction_events"] = utterances(aligned)
    if task["module"] == "semantics" and phrase == planned_phrase(plan, task):
        labels["instruction_review"] = {
            "raw_instruction": phrase,
            "source": "task_record",
            "evidence": "spoken row matches the issued frozen task sheet verbatim",
            "object_targets_N": {o: plan["targets_N"][v] for o, v in task["goals"]},
        }
    for i, e in enumerate(sequence):
        first = e["first_eligible_frame"]
        row = {
            "object": e["object"],
            "grasp_id": e["grasp_id"],
            "task_version": e["task_version"],
            "source": "operator_marker",
            "evidence": "operator event " + e["event_id"],
        }
        if e["event"] in {"grant", "deny", "cancel", "release", "hold"}:
            channel = "authorization" if e["event"] in {"grant", "deny", "cancel"} else "release"
            stop = next(
                (
                    x["first_eligible_frame"]
                    for x in sequence[i + 1 :]
                    if x["task_version"] != e["task_version"]
                    or x["grasp_id"] != e["grasp_id"]
                    or x["event"]
                    in (
                        {"grant", "deny", "cancel", "separated", "end"}
                        if channel == "authorization"
                        else {"release", "hold", "cancel", "deny", "separated", "end"}
                    )
                ),
                len(frames),
            )
            if first < stop:
                labels[channel].append(
                    {
                        **row,
                        "start": first,
                        "stop": stop,
                        "value": {
                            "grant": "allow",
                            "deny": "deny",
                            "cancel": "revoked",
                            "release": "allow",
                            "hold": "deny",
                        }[e["event"]],
                    }
                )
                if e["event"] == "grant" and labels.get("instruction_review"):
                    labels["bindings"].append(
                        {
                            "start": first,
                            "stop": stop,
                            "task_version": e["task_version"],
                            "active_object": e["object"],
                            "source": "task_record",
                            "evidence": "verbatim task sheet and operator " + e["event_id"],
                            "object_targets_N": labels["instruction_review"]["object_targets_N"],
                        }
                    )
        if e["event"] == "cancel":
            labels["events"].append({**row, "type": "cancelled", "frame": first})


def feedback(task, plan, labels, frames, rows, events, disturbances, native, host):
    gaps = []
    rules = plan["recovery_qc"]
    obj = task["object_id"]
    review = labels.get("acquisition_contact_review") or {}
    if not (
        review.get("object") == obj
        and review.get("contact_condition_id") == task["contact_condition_id"]
        and review.get("source") in {"operator_marker", "dual_camera_review"}
        and named(review.get("evidence"))
        and all(
            review.get(k) == plan["conditions"][task["contact_condition_id"]][k]
            for k in ("grasp_point", "orientation", "support")
        )
    ):
        gaps.append("actual contact region/orientation/support lacks the trial-specific evidence")
    ids = {r["grasp_id"] for r in events if r["event"] in {"contact", "disturbance", "sham", "target"}}
    if len(ids) != 1 or not any(r["event"] == "contact" for r in events):
        gaps.append("missing unique independently marked grasp cycle")
    phases = motion_phases(frames, rows, labels, task, rules)
    if not phases_in_order(phases, task["required_phases"]):
        gaps.append("required loading/dwell/unloading/hold sequence not evidenced")
    scored = recovery_evidence(frames, rows, labels, disturbances, rules, host, native)
    ends = {e["onset_event_id"]: e for e in events if e["event"] == "stimulus_end"}
    for event in scored:
        if not (end := ends.get(event["event_id"])):
            gaps.append("missing independently timed stimulus end for " + event["event_id"])
            continue
        event["stimulus_end_ns"] = end["marker_ns"]
        if event.get("returned_to_band"):
            confirmed = frames[event["confirmed_frame"]]["decision_anchor_ns"]
            event["confirmation_relative_to_end_s"] = (confirmed - end["marker_ns"]) / 1e9
    if task["scenario"] in {"real", "sham"}:
        onsets = sorted(
            (m for m in events if m["event"] in {"disturbance", "sham"}), key=lambda m: m["marker_ns"]
        )
        for first, second in zip(onsets, onsets[1:], strict=False):
            if first["event_id"] not in ends or ends[first["event_id"]]["marker_ns"] >= second["marker_ns"]:
                gaps.append("stimuli overlap or the first stimulus has no observed end")
    for sign in task["required_recovery"]:
        if not any(e["eligible"] and e["type"] == sign for e in scored):
            gaps.append("no eligible independently marked " + sign + " response")
    if task["scenario"] == "sham" and (
        not any(e["status"] == "sham_inside_recording" for e in scored)
        or any(m["direction"] != "sham" for m in disturbances)
    ):
        gaps.append("sham must have a matching in-recording timestamp without real stimulus")
    targets = [r["force_target_effective_N"] for r in rows]
    changes = [(i, v) for i, v in enumerate(targets) if i == 0 or v != targets[i - 1]]
    planned = [plan["targets_N"][s] for s in task.get("target_sequence", [task["target"]])]
    if [v for _, v in changes] != planned:
        gaps.append("effective Owner target sequence differs from assigned force trajectory")
    if task["scenario"] == "retarget":
        updates = [m for m in events if m["event"] == "target"]
        if len(updates) != len(changes) - 1 or not updates:
            gaps.append("target changes need independently recorded task-version updates")
        for marker, (idx, target) in zip(updates, changes[1:], strict=False):
            edge = marker["first_eligible_frame"]
            if not (
                edge is not None
                and 0 < edge <= idx
                and marker.get("target_N") == target
                and marker["task_version"] > 0
                and rows[idx]["target_version"] > rows[idx - 1]["target_version"]
                and all(
                    r.get("feedback_stage") == "force_feedback" and r["epoch"] == rows[idx]["epoch"]
                    for r in rows[edge - 1 : idx + 1]
                )
            ):
                gaps.append("target-update time, version, continuous grasp or Owner receipt mismatch")
    return gaps, sorted(phases), scored


def semantics(task, plan, labels, rows, events, gains):
    """A two-object task is scored once. A stable support judgment and release authority have independent evidence."""
    gaps = []
    stages = set()
    review = labels.get("scene_review") or {}
    if not (
        review.get("left_to_right") == task["scene"]
        and review.get("source") == "dual_camera_review"
        and named(review.get("front"))
        and named(review.get("wrist"))
    ):
        gaps.append("two-object left/right arrangement needs independent front and wrist references")
    expected = {obj: plan["targets_N"][slot] for obj, slot in task["goals"]}
    bindings = labels["bindings"]
    sentence = labels.get("instruction_review") or {}
    if not (
        sentence.get("raw_instruction") == labels["raw_instruction"]
        and sentence.get("source") in {"task_record", "operator_marker"}
        and named(sentence.get("evidence"))
        and sentence.get("object_targets_N") == expected
    ):
        gaps.append("actual raw instruction lacks a checked object–force assignment")
    if (task["scenario"] == "sequence" and not bindings) or any(
        b.get("object_targets_N") != expected for b in bindings
    ):
        gaps.append("original instruction object–force bindings missing or disagree with task sheet")
    if task["scenario"] in {"cancel", "deny"}:
        intention = task["scenario"]
        candidates = [
            e
            for e in events
            if e["event"] == intention and e["object"] == task["object_id"] and named(e["detail"])
        ]
        if not candidates:
            return gaps + ["missing contemporaneous " + intention + " instruction"], [], []
        mark = candidates[0]
        i = mark["first_eligible_frame"]
        earlier = [
            e
            for e in events
            if e["event"] == "prepare"
            and e["object"] == mark["object"]
            and e["grasp_id"] == mark["grasp_id"]
            and e["marker_ns"] < mark["marker_ns"]
        ]
        if intention == "cancel" and (not earlier or mark["task_version"] <= earlier[-1]["task_version"]):
            gaps.append("cancel must revoke a previously prepared cycle with a new task version")
        if not any(e["event"] == "end" and e["marker_ns"] > mark["marker_ns"] for e in events):
            gaps.append("negative example lacks a fully observed task end")
        if (
            i is None
            or i >= len(rows) - 1
            or any(r["feedback_stage"] in {"force_feedback", "reset"} for r in rows[i:])
        ):
            gaps.append("cancel/deny followed by actual takeover or observation truncated")
        if not any(
            a["start"] <= i < a["stop"]
            and a["object"] == mark["object"]
            and a["grasp_id"] == mark["grasp_id"]
            and a["task_version"] == mark["task_version"]
            and a["value"] == {"cancel": "revoked", "deny": "deny"}[intention]
            for a in labels["authorization"]
            if i is not None
        ):
            gaps.append("label and operator cancellation/prohibition disagree")
        return gaps, [intention] if not gaps else [], []
    grants = [m for m in events if m["event"] == "grant"]
    if [g["object"] for g in grants] != [o for o, _ in task["goals"]] or len(
        {g["grasp_id"] for g in grants}
    ) != 2:
        return gaps + ["two separately grounded grasp cycles or instructed execution order missing"], [], []
    for g in grants:
        obj, cycle = g["object"], g["grasp_id"]
        marks = [e for e in events if e["object"] == obj and e["grasp_id"] == cycle]
        picks = {}
        for kind in ("prepare", "grant", "contact", "stable", "hold", "release", "separated"):
            hits = [e for e in marks if e["event"] == kind]
            if len(hits) != 1:
                gaps.append(f"{obj}: expected one independently marked {kind}")
            else:
                picks[kind] = hits[0]
        if len(picks) != 7:
            continue
        times = [r["marker_ns"] for r in picks.values()]
        if any(b <= a for a, b in zip(times, times[1:], strict=False)):
            gaps.append(f"{obj}: erroneous hold/support/release event order")
        gi, ci, si, hi, ri, ei = (
            picks[k]["first_eligible_frame"]
            for k in ("grant", "contact", "stable", "hold", "release", "separated")
        )
        if None in (gi, ci, si, hi, ri, ei) or not 0 <= gi <= ci <= si <= hi < ri <= ei < len(rows):
            gaps.append(f"{obj}: unable to assign whole hold/release interval")
            continue
        duration = rows[ri]["decision_anchor_ns"] - rows[hi]["decision_anchor_ns"]
        if duration <= 0 or any(r["feedback_stage"] != "force_feedback" for r in rows[hi:ri]):
            gaps.append(f"{obj}: continued hold was not observed up to release")
        binds = [
            b
            for b in bindings
            if b["active_object"] == obj
            and b["start"] <= ci < b["stop"]
            and b["task_version"] == picks["contact"]["task_version"]
        ]
        if not binds or any(r["force_target_effective_N"] != expected[obj] for r in rows[ci:ri]):
            gaps.append(f"{obj}: bound target differs from Owner during this grasp")
        expected_profile = plan["teacher_profiles"][task.get("object_teachers", {}).get(obj, task["teacher"])]
        if any(
            any(gains[i].get(k) != expected_profile[k] for k in ("kp_deg_per_N", "ki_deg_per_N_s"))
            for i in range(ci, ri)
        ):
            gaps.append(f"{obj}: Teacher gain differs from registered profile/receipts")
        stable = [
            s
            for s in labels["stages"]
            if s.get("value") == "stable"
            and s.get("object") == obj
            and s.get("grasp_id") == cycle
            and s["source"] == "dual_camera_review"
            and s["start"] <= hi < s["stop"]
        ]
        auth = [
            s
            for s in labels["authorization"]
            if s["value"] == "allow"
            and s.get("grasp_id") == cycle
            and s["object"] == obj
            and s["task_version"] == g["task_version"]
            and s["start"] <= gi < s["stop"]
        ]
        release = [
            s
            for s in labels["release"]
            if s["value"] == "allow"
            and s.get("grasp_id") == cycle
            and s["object"] == obj
            and s["task_version"] == picks["release"]["task_version"]
            and s["start"] <= ri < s["stop"]
        ]
        separated = [
            e
            for e in labels["events"]
            if e["type"] == "separated"
            and e["object"] == obj
            and e["grasp_id"] == cycle
            and e["source"] == "dual_camera_review"
            and ri <= e["frame"] < len(rows)
        ]
        if not all((stable, auth, release, separated)):
            gaps.append(
                f"{obj}: stable support, grant, release authority or visually confirmed separation missing"
            )
        stages.update(
            ("prepare", "continue_hold", "release") if all((stable, auth, release, separated)) else ()
        )
    if not any(e["event"] == "end" and e["marker_ns"] > max(m["marker_ns"] for m in grants) for e in events):
        gaps.append("missing observed task completion")
    return gaps, sorted(stages), []


def evaluate(
    assigned, task, plan, labels, info, frames, rows, identity, run, native, events, disturbances, registered
):
    host = registered["host"]
    gaps = assess_labels(labels, identity, [f["control_tick_id"] for f in frames])
    if task["module"] == "feedback" and not labels["purposes"]:
        gaps = [g for g in gaps if g != "assign complete trial/session, split and intended purposes"]
    require(
        all(labels[k] == assigned[k] for k in ("trial_id", "session_id", "role")),
        "trial/session/role conflict",
    )
    require(
        registered["start_ns"]
        <= frames[0]["decision_anchor_ns"]
        <= frames[-1]["decision_anchor_ns"]
        <= registered["end_ns"],
        "source clocks outside this trial",
    )
    require(
        labels["raw_instruction"] == registered["phrase"],
        "actual spoken instruction differs from recorded original text",
    )
    require(
        set(labels["objects"]) == set(task["scene"])
        and all(
            plan["holdout"]["objects"].get(o, assigned["role"]) == assigned["role"] for o in labels["objects"]
        ),
        "scene identity or held-out object leakage",
    )
    require(
        info["contact_condition_id"] == task["contact_condition_id"]
        and info["object_id"] == task["object_id"],
        "capture object's initial identity/contact condition mismatch",
    )
    safety = run["safety"]
    if (
        any(
            v >= safety[f"hard_force_limit_{side}_N"]
            for side, v in zip(("left", "right"), info["native_peak_left_right_N"], strict=True)
        )
        or info["submitted_axes_outside_recorded_limits"]
    ):
        gaps.append("recorded force or action exceeded original limits")
    if info["largest_native_interval_ms"] > safety["force_max_age_ms"]:
        gaps.append("native acquisition gap exceeds the source freshness limit")
    actual = align(events, frames, assigned["session_id"], assigned["trial_id"], host)
    if labels.get("instruction_events", []) != utterances(actual):
        gaps.append("instruction revisions differ from the actual timestamped words")
    if any(not e["marker_inside_recording"] for e in actual):
        gaps.append("operator mark outside the source recording")
    actual = [e for e in actual if e["marker_inside_recording"]]
    gains = _gain_by_frame(run["teacher"], rows)
    if task["module"] == "feedback":
        if any(
            any(p[k] != assigned["teacher"][k] for k in ("kp_deg_per_N", "ki_deg_per_N_s")) for p in gains
        ):
            gaps.append("unregistered Teacher gain change")
        x, stages, recoveries = feedback(task, plan, labels, frames, rows, actual, disturbances, native, host)
    else:
        x, stages, recoveries = semantics(task, plan, labels, rows, actual, gains)
        if task["scenario"] == "sequence":
            for grant in (e for e in actual if e["event"] == "grant"):
                selected = {
                    k: [
                        r
                        for r in labels.get(k, [])
                        if r.get("object") == grant["object"] and r.get("grasp_id") == grant["grasp_id"]
                    ]
                    for k in ("stages", "events", "acquisition_intervals")
                }
                observed = motion_phases(
                    frames, rows, selected, {"object_id": grant["object"]}, plan["recovery_qc"]
                )
                if not phases_in_order(observed, task["required_phases"]):
                    x.append(f"{grant['object']}: incomplete visual or measured task stages")
                stages.extend(observed)
    if assigned["role"] in {"train", "sealed"}:
        pilot = read(ROOT / "outputs/model_development_20261126/teacher_pilot_index.json")
        if any(
            any(e[k] == info[k] for k in ("run_uid", "episode_uid", "frames_sha256", "control_sha256"))
            for e in pilot["episodes"]
        ):
            gaps.append("old pilot cannot be admitted as formal data")
    if (
        registered["operator_outcome"] in {"success", "failure"}
        and registered["operator_outcome"] != info["recorded_task_outcome"]
    ):
        gaps.append("operator and recorded physical outcome disagree")
    outcome = labels.get("physical_outcome_evidence") or {}
    if info["recorded_task_outcome"] != "unknown" and not (
        outcome.get("source") == "dual_camera_review" and named(outcome.get("evidence"))
    ):
        gaps.append("physical outcome needs independent visual evidence")
    if info["recorded_task_outcome"] == "success" and any(
        m["event"] in {"drop", "intervention", "protection"} for m in actual
    ):
        gaps.append("successful task outcome conflicts with the failure timeline")
    return {
        "gaps": gaps + x,
        "stages": sorted(set(stages)),
        "recovery": recoveries,
        "events": actual,
        "raw_instruction": registered["phrase"],
        "bindings": labels["bindings"],
        "scene": labels["objects"],
        "physical_outcome_evidence": outcome,
        "teacher_initial": run["teacher"],
        "teacher_updates": [
            {"tick_id": r["tick_id"], "receipt": r["parameter_update"]}
            for r in rows
            if r.get("parameter_update")
        ],
    }


def audit(work, db, trial_id, registry=None):
    a, b, task, plan = assignment(db, trial_id)
    report = {
        **b,
        "schema": "stage8_collection_trial_v1",
        "module": task["module"],
        "scenario": task["scenario"],
        "route_id": task["route_id"],
        "scene_inventory": {o: plan["objects"][o].get("instance_tag") for o in task["scene"]},
        "assigned_object_targets_N": {o: plan["targets_N"][s] for o, s in task["goals"]},
        **{
            k: a[k]
            for k in (
                "state",
                "operator",
                "host",
                "start_ns",
                "end_ns",
                "reason",
                "operator_outcome",
                "outcome_note",
                "regrasp_evidence",
                "dataset",
                "episode_uid",
                "labels",
            )
        },
        "technical_valid": False,
        "gaps": [],
        "stages": [],
        "recovery": [],
        "events": markers(db, trial_id, "event8"),
    }
    phrase = db.execute("SELECT phrase FROM spoken WHERE trial=?", (trial_id,)).fetchone()
    report["raw_instruction"] = phrase[0] if phrase else None
    if a["state"] == "saved":
        try:
            info, frames, rows, identity, run, native = capture(Path(a["dataset"]), a["episode_uid"])
            report.update(info)
            label_path = Path(a["labels"])
            if not label_path.exists():
                companion = {
                    **identity,
                    **{
                        k: []
                        for k in (
                            "stages",
                            "bindings",
                            "authorization",
                            "release",
                            "events",
                            "recovery",
                            "acquisition_intervals",
                        )
                    },
                }
                if task["scenario"] == "sequence":
                    purposes = [
                        "arm_transfer",
                        "object_force_binding",
                        "grasp_authorization",
                        "delayed_release",
                    ]
                elif task["module"] == "semantics":
                    purposes = ["grasp_authorization"]
                else:
                    purposes = ["recovery"] if task["scenario"] == "real" else []
                companion.update(
                    session_id=b["session_id"],
                    trial_id=trial_id,
                    role=b["role"],
                    objects=task["scene"],
                    contact_class=b["object"]["contact_class"],
                    purposes=purposes,
                    acquisition_contact_review=None,
                    scene_review=None,
                    physical_outcome_evidence=None,
                    instruction_review=None,
                    formal_strata=task.get("strata", []),
                )
                seed_marked_labels(
                    companion, frames, report["events"], a["host"], task, plan, report["raw_instruction"]
                )
                write(label_path, companion)
            labels = read(a["labels"])
            report.update(
                evaluate(
                    b,
                    task,
                    plan,
                    labels,
                    info,
                    frames,
                    rows,
                    identity,
                    run,
                    native,
                    report["events"],
                    markers(db, trial_id, "marker"),
                    {**a, "phrase": report["raw_instruction"]},
                )
            )
            if task["module"] == "feedback" and not named(a["regrasp_evidence"]):
                report["gaps"].append("missing independent regrasp evidence")
            if task.get("strata") and set(task["strata"]) & {"unseen-force", "joint-shift"}:
                require(
                    labels.get("force_claim") == "strict_unseen_setpoint",
                    "held-force stratum needs audited force lineage",
                )
            if labels.get("force_claim") == "strict_unseen_setpoint" or registry:
                require(registry, "strict unseen target requires the full model-specific lineage registry")
                problems, _ = isolation(labels, read(registry), registry.parent)
                report["gaps"].extend(problems)
        except (KeyError, ValueError, IndexError, RuntimeError, OSError, TypeError) as exc:
            report["gaps"].append(str(exc))
    if a["state"] != "planned":
        write(trial_folder(work, db, trial_id) / "quality.json", report, replace=True)
    return report


def campaign(work, db, trial=None, registry=None):
    # Isolation checks span the ledger even when only one trial is requested for display.
    trials = [audit(work, db, r[0], registry) for r in db.execute("SELECT id FROM attempt ORDER BY rowid")]
    seen = {}
    for t in trials:
        for k in ("run_uid", "control_sha256", "frames_sha256", "regrasp_evidence"):
            if t.get(k):
                seen.setdefault((k, t[k]), []).append(t)
    for (k, _), items in seen.items():
        if len(items) > 1:
            for t in items:
                t["gaps"].append("reused trial evidence: " + k)
                if t["state"] != "planned":
                    write(trial_folder(work, db, t["trial_id"]) / "quality.json", t, replace=True)
    requested = [t for t in trials if trial is None or t["trial_id"] == trial]
    require(requested, "unknown trial")
    valid = [t for t in requested if t["state"] == "saved" and t["technical_valid"] and not t["gaps"]]
    coverage = {
        "planned": len(requested),
        "started": sum(t["state"] != "planned" for t in requested),
        "states": dict(Counter(t["state"] for t in requested)),
        "technical_valid": sum(t["technical_valid"] for t in requested),
        "usable_feedback_regrasps": sum(t["module"] == "feedback" for t in valid),
        "usable_semantic_sequences_or_negatives": sum(t["module"] == "semantics" for t in valid),
        "usable_by_research_task": {
            scenario: sum(t["scenario"] == scenario for t in valid)
            for scenario in sorted({t["scenario"] for t in requested})
        },
        "accepted_signed_feedback_events": sum(e["eligible"] for t in valid for e in t["recovery"]),
        "verified_effective_recoveries": sum(e["effective_recovery"] for t in valid for e in t["recovery"]),
        "usable_by_stage": dict(Counter(s for t in valid for s in set(t["stages"]))),
        "started_by_research_task": dict(
            Counter(t["scenario"] for t in requested if t["state"] != "planned")
        ),
        "eligible_regrasps_by_session": dict(
            Counter(t["session_id"] for t in valid if t["module"] == "feedback")
        ),
    }
    return {"schema": "stage8_collection_audit_v1", "coverage": coverage, "trials": requested}
