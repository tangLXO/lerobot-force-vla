"""Synthetic operator marks, physical evidence labels and controller rows for collection QC only."""

from copy import deepcopy

from ..stage7.collection_plan import read
from .collection import DEFAULT_SHEET, ROOT, expanded, planned_phrase
from .collection_qc import evaluate, seed_marked_labels


def configured():
    p = read(DEFAULT_SHEET)
    p["targets_N"].update(low=3.0, high=5.0)
    for key, v in p["objects"].items():
        v.update(instance_tag="synthetic-" + key, safe_force_N=[2.0, 6.0], site_reference="generated fixture")
    for v in p["teacher_profiles"].values():
        v["source"] = "synthetic commissioning"
    for t in p["tasks"]:
        if t["scenario"] in {"real", "sham"}:
            t["perturbation_reference"] = "synthetic matched route"
    return p


def fixture(scenario="sequence"):
    plan = configured()
    task = next(r for r in plan["tasks"] if r["scenario"] == scenario)
    assigned = next(
        r for r in expanded(plan, read(ROOT / "b601_capture_parameters.json")) if r["task_id"] == task["id"]
    )
    phrase = planned_phrase(plan, task)
    uid = "fake-" + task["id"]
    base = {
        "schema": "b601_collection_companion_v1",
        "raw_instruction": phrase,
        "run_uid": "fake-run",
        "episode_uid": uid,
        "frames_sha256": "0" * 64,
        "control_sha256": "1" * 64,
        "task_outcome": "success",
    }
    labels = {
        **base,
        "trial_id": assigned["trial_id"],
        "session_id": assigned["session_id"],
        "role": "development",
        "contact_class": assigned["object"]["contact_class"],
        "purposes": ["arm_transfer", "object_force_binding", "grasp_authorization", "delayed_release"]
        if scenario == "sequence"
        else ["grasp_authorization"]
        if scenario in {"cancel", "deny"}
        else [],
        "objects": task["scene"],
        "stages": [],
        "release": [],
        "authorization": [],
        "bindings": [],
        "events": [],
        "recovery": [],
        "acquisition_intervals": [],
        "force_claim": "none",
        "instruction_review": None,
        "physical_outcome_evidence": {"source": "dual_camera_review", "evidence": "synthetic outcome"},
        "scene_review": {
            "source": "dual_camera_review",
            "left_to_right": list(task["scene"]),
            "front": "synthetic front",
            "wrist": "synthetic wrist",
        },
    }
    frames = []
    rows = []
    events = []
    for i in range(105):
        j = i % 50
        target = plan["targets_N"][task["goals"][min(i // 50, len(task["goals"]) - 1)][1]]
        stage = "reset" if j == 6 else "force_feedback" if 6 < j < 41 else "pre_contact"
        if scenario in {"cancel", "deny"}:
            stage = "pre_contact"
        if scenario == "retarget":
            target = 5.0 if i < 45 else 3.0
            stage = "reset" if i == 6 else "pre_contact" if i < 6 else "force_feedback"
        t = (i + 1) * 20_000_000
        force = 1 + (j - 7) * 0.25 if stage == "force_feedback" and 7 <= j < 17 else target
        frames.append(
            {
                "control_tick_id": i,
                "decision_anchor_ns": t,
                "tactile_N": [force, force],
                "state_deg": [0.0] * 6 + [float(j)],
                "joint_feedback": [{"receive_timestamp_ns": t}] * 7,
            }
        )
        updated = (
            {"teacher": plan["teacher_profiles"][task.get("object_teachers", {}).get("B", "soft")]}
            if i == 50 and scenario == "sequence"
            else None
        )
        rows.append(
            {
                "tick_id": i,
                "decision_anchor_ns": t,
                "epoch": 0,
                "target_version": int(i >= (45 if scenario == "retarget" else 50)),
                "parameter_update": updated,
                "feedback_stage": stage,
                "feedback_valid": True,
                "force_valid": True,
                "gripper_action_source": "teacher" if stage == "force_feedback" else "teleop",
                "label_valid": True,
                "action_label_valid": True,
                "send_status": "submitted",
                "safety_override": False,
                "failure_reason": None,
                "prev_successful_tick_id": i - 1,
                "force_target_effective_N": target,
                "force_mean_N": force,
                "u_label_deg_s": 1.0,
                "q_measured_deg": j,
                "q_sent_deg": j,
                "close_sign": 1,
            }
        )

    def mark(i, kind, obj, grasp, rev, detail="synthetic contemporaneous instruction"):
        event = {
            "schema": "b601_operator_marker_v1",
            "event": kind,
            "event_id": f"e{len(events) + 1:03d}",
            "object": obj,
            "grasp_id": grasp,
            "task_version": rev,
            "session_id": assigned["session_id"],
            "trial_id": assigned["trial_id"],
            "marker_ns": frames[i]["decision_anchor_ns"],
            "host": "fixture",
            "clock": "capture_host_perf_counter_ns",
            "detail": detail,
        }
        if kind in {"cancel", "deny", "hold", "release"}:
            event["raw_utterance"] = detail
        events.append(event)
        return event

    if scenario == "sequence":
        for n, (obj, _) in enumerate(task["goals"]):
            offset = n * 50
            g = f"g{n}"
            identity = {
                "object": obj,
                "grasp_id": g,
                "task_version": n,
                "source": "dual_camera_review",
                "evidence": "synthetic reviewed views",
            }
            for k, i in (
                ("prepare", 0),
                ("grant", 2),
                ("contact", 6),
                ("stable", 26),
                ("hold", 28),
                ("release", 40),
                ("separated", 45),
            ):
                mark(offset + i, k, obj, g, n)
            for v, a, b in (("approach", 0, 5), ("lift", 17, 20), ("carry", 20, 25), ("stable", 26, 44)):
                labels["stages"].append({**identity, "value": v, "start": offset + a, "stop": offset + b})
            for k, i in (("contact_reset", 6), ("hand_open", 42), ("separated", 45)):
                labels["events"].append({**identity, "type": k, "frame": offset + i})
            labels["acquisition_intervals"].append(
                {**identity, "value": "loading", "start": offset + 7, "stop": offset + 17}
            )
        mark(100, "end", "B", "g1", 1)
    elif scenario in {"cancel", "deny"}:
        mark(2, "prepare", "A", "g0", 0)
        mark(7, scenario, "A", "g0", 1 if scenario == "cancel" else 0)
        mark(80, "end", "A", "g0", 1)
    elif scenario == "retarget":
        obj = task["object_id"]
        labels["acquisition_contact_review"] = {
            **plan["conditions"][task["contact_condition_id"]],
            "object": obj,
            "contact_condition_id": task["contact_condition_id"],
            "source": "dual_camera_review",
            "evidence": "synthetic reviewed contact",
        }
        labels["acquisition_intervals"] = [
            {
                "start": 20,
                "stop": 40,
                "value": "steady_hold",
                "object": obj,
                "grasp_id": "g0",
                "task_version": 0,
                "source": "dual_camera_review",
                "evidence": "synthetic hold",
            }
        ]
        mark(6, "contact", obj, "g0", 0)
        mark(44, "target", obj, "g0", 1)["target_N"] = 3.0
        mark(90, "end", obj, "g0", 1)
    seed_marked_labels(labels, frames, events, "fixture", task, plan, phrase)
    info = {
        "contact_condition_id": task["contact_condition_id"],
        "object_id": task["object_id"],
        "native_peak_left_right_N": [5.0, 5.0],
        "submitted_axes_outside_recorded_limits": [],
        "largest_native_interval_ms": 2.5,
        "recorded_task_outcome": "success",
    }
    run = {
        "teacher": plan["teacher_profiles"][task["teacher"]],
        "safety": {"hard_force_limit_left_N": 10, "hard_force_limit_right_N": 10, "force_max_age_ms": 50},
    }
    native = (
        [f["decision_anchor_ns"] for f in frames],
        [f["decision_anchor_ns"] for f in frames],
        [r["force_mean_N"] for r in rows],
    )
    record = {
        "host": "fixture",
        "start_ns": 0,
        "end_ns": frames[-1]["decision_anchor_ns"] + 1,
        "operator_outcome": "success",
        "phrase": phrase,
    }
    return [assigned, task, plan, labels, info, frames, rows, base, run, native, events, [], record]


def simulate():
    results = {}
    for scenario in ("sequence", "cancel", "deny", "retarget"):
        args = fixture(scenario)
        result = evaluate(*args)
        if result["gaps"]:
            raise ValueError(f"synthetic {scenario} failed: {result['gaps']}")
        results[scenario] = {
            "gaps": result["gaps"],
            "observed_stages": result["stages"],
            "n_marks": len(result["events"]),
        }
    base = fixture()
    for key in (
        "swapped_numeric_binding",
        "early_open_during_hold",
        "wrong_left_right",
        "missing_support",
        "wrong_gain",
        "wrong_execution_order",
    ):
        a = deepcopy(base)
        if key == "swapped_numeric_binding":
            a[3]["bindings"][0]["object_targets_N"] = {"A": 5, "B": 3}
        elif key == "early_open_during_hold":
            a[6][35]["feedback_stage"] = "release"
        elif key == "wrong_left_right":
            a[3]["scene_review"]["left_to_right"].reverse()
        elif key == "missing_support":
            a[3]["stages"] = [s for s in a[3]["stages"] if s["value"] != "stable"]
        elif key == "wrong_gain":
            a[6][50]["parameter_update"] = None
        else:
            a[1]["goals"].reverse()
        try:
            g = evaluate(*a)["gaps"]
        except ValueError as exc:
            g = [str(exc)]
        if not g:
            raise ValueError("accepted contradictory synthetic example: " + key)
        results[key] = {"rejected_for": g}
    for scenario in ("cancel", "deny", "retarget"):
        a = fixture(scenario)
        if scenario == "retarget":
            a[6][45]["epoch"] = 999
        else:
            a[6][9]["feedback_stage"] = "reset"
        g = evaluate(*a)["gaps"]
        if not g:
            raise ValueError("accepted contradictory synthetic " + scenario)
        results[scenario + "_violated"] = {"rejected_for": g}
    return {
        "origin": "synthetic QC observations and labels; no hardware",
        "cases": results,
        "new_physical_trials": 0,
    }
