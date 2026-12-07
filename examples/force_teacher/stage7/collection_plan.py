"""Offline task scheduling and attempt log. A started attempt survives recorder failure."""

import hashlib
import json
import math
import platform
import random
import sqlite3
import time
import uuid
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


def named(value):
    return isinstance(value, str) and bool(value.strip())


PHASES = {
    "approach",
    "grasp",
    "loading",
    "lift",
    "carry",
    "placing",
    "release",
    "fixed_loading",
    "fixed_dwell",
    "fixed_unloading",
    "steady_hold",
}
ROLES = {"train", "development", "sealed"}


def schedule(plan, settings):
    """Expand explicitly chosen tasks, never the Cartesian product of conditions."""
    require(plan["schema"] == "stage7_collection_plan_v1", "unsupported plan schema")
    limits = settings["values"]
    low, high = float(limits["target_min_N"]), float(limits["target_max_N"])
    require(0 <= low < high and math.isfinite(high), "invalid recorder target limits")
    sessions, objects, conditions = plan["sessions"], plan["objects"], plan["conditions"]
    for key, session in sessions.items():
        require(named(key) and session["role"] in ROLES, "invalid session or split")
    for held, group in (("objects", objects), ("conditions", conditions)):
        for key, role in plan["holdout"][held].items():
            require(key in group and role in {"development", "sealed"}, "unknown or invalid holdout")
    for key, target in plan["targets_N"].items():
        require(
            named(key) and (target is None or number(target) and target > 0 and low <= target <= high),
            "target outside recorder limits",
        )
    for key, profile in plan["teacher_profiles"].items():
        require(
            named(key)
            and all(number(profile[k]) and profile[k] >= 0 for k in ("kp_deg_per_N", "ki_deg_per_N_s")),
            "invalid Teacher gains",
        )
    for k, value in plan["recovery_qc"].items():
        require(number(value) and value > 0, f"invalid recovery QC parameter {k}")
    required_qc = {"band_N", "baseline_s", "return_dwell_s", "horizon_s", "max_gap_s"}
    require(set(plan["recovery_qc"]) == required_qc, "unexpected recovery QC fields")
    require(
        plan["recovery_qc"]["horizon_s"] > plan["recovery_qc"]["return_dwell_s"], "recovery horizon too short"
    )
    tasks = plan["tasks"]
    require(len(tasks) == len({t["id"] for t in tasks}) and tasks, "duplicate or absent task definition")
    by_session = {s: [] for s in sessions}
    for task in tasks:
        obj, cond = task["object_id"], task["contact_condition_id"]
        require(named(task["id"]) and task["family"] in {"A", "B"}, "invalid task family or id")
        require(obj in objects and cond in conditions, "unknown object instance or contact condition")
        require(
            task["target"] in plan["targets_N"] and task["teacher"] in plan["teacher_profiles"],
            "unknown target or Teacher profile",
        )
        require(
            all(named(conditions[cond].get(k)) for k in ("grasp_point", "orientation", "support")),
            "missing grasp point/orientation/support",
        )
        require(objects[obj]["contact_class"] in {"soft", "hard", "unknown"}, "unknown contact class")
        require(named(objects[obj]["appearance_pair"]), "missing appearance group")
        require(set(task["required_phases"]) <= PHASES, "unknown phase requirement")
        require(len(task["required_phases"]) == len(set(task["required_phases"])), "duplicate expected phase")
        require(
            set(task["required_recovery"]) <= {"under", "over", "contact_change"}, "unknown recovery type"
        )
        require(task["counts"], "empty session assignment")
        for session, count in task["counts"].items():
            require(session in sessions and type(count) is int and count > 0, "invalid session count")
            role = sessions[session]["role"]
            for key, group in ((obj, "objects"), (cond, "conditions")):
                require(plan["holdout"][group].get(key, role) == role, f"held-out {group} crosses split")
            for repeat in range(1, count + 1):
                by_session[session].append(
                    {
                        "trial_id": f"{session}/{task['id']}/{repeat}",
                        "task_id": task["id"],
                        "session_id": session,
                        "role": role,
                        "family": task["family"],
                        "object_id": obj,
                        "contact_condition_id": cond,
                        "target_N": plan["targets_N"][task["target"]],
                        "target_slot": task["target"],
                        "teacher": plan["teacher_profiles"][task["teacher"]],
                        "contact": conditions[cond],
                        "object": objects[obj],
                        "required_phases": task["required_phases"],
                        "required_recovery": task["required_recovery"],
                    }
                )
    rng = random.Random(plan["seed"])
    result = []
    for rows in by_session.values():
        rng.shuffle(rows)
        result.extend({**row, "order_in_session": i} for i, row in enumerate(rows, 1))
    require(len(result) == len({r["trial_id"] for r in result}), "trial ID collision")
    return result


def create_log(db_path, plan_path, settings_path):
    """Snapshot the full sheet/config before acquisition. Existing ledgers are never replaced."""
    plan, settings = read(plan_path), read(settings_path)
    rows = schedule(plan, settings)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.touch(exist_ok=False)
    try:
        with closing(sqlite3.connect(db_path)) as db, db:
            db.execute("CREATE TABLE config (plan TEXT, settings_sha256 TEXT, settings_path TEXT)")
            db.execute(
                "INSERT INTO config VALUES (?,?,?)",
                (
                    json.dumps(plan),
                    hashlib.sha256(settings_path.read_bytes()).hexdigest(),
                    str(settings_path.resolve()),
                ),
            )
            db.execute("""
                CREATE TABLE attempt (
                    id TEXT PRIMARY KEY, assignment TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'planned',
                    operator TEXT, host TEXT, start_utc TEXT, end_utc TEXT, start_ns INTEGER, end_ns INTEGER,
                    regrasp_evidence TEXT, reason TEXT, dataset TEXT, episode_uid TEXT UNIQUE, labels TEXT,
                    operator_outcome TEXT, outcome_note TEXT)
                """)
            db.execute("CREATE TABLE marker (id TEXT, event_id TEXT, record TEXT, PRIMARY KEY(id,event_id))")
            db.executemany(
                "INSERT INTO attempt(id,assignment) VALUES (?,?)",
                ((r["trial_id"], json.dumps(r, ensure_ascii=False)) for r in rows),
            )
    except Exception:
        db_path.unlink(missing_ok=True)
        raise


def connect(path, *, readonly=False):
    return sqlite3.connect(path.resolve().as_uri() + ("?mode=ro" if readonly else "?mode=rw"), uri=True)


def lookup(db, trial_id):
    if not db.in_transaction:
        db.execute("BEGIN IMMEDIATE")
    row = db.execute("SELECT assignment,state,host,start_ns FROM attempt WHERE id=?", (trial_id,)).fetchone()
    require(row, "trial is absent from the frozen sheet")
    return json.loads(row[0]), *row[1:]


def begin(db, trial_id, operator):
    require(named(operator), "identify the session operator")
    row, state, _, _ = lookup(db, trial_id)
    require(state == "planned", "only planned attempts can begin")
    require(row["target_N"] is not None, "freeze the chosen target before starting a real attempt")
    result = db.execute(
        """UPDATE attempt SET state='started',operator=?,host=?,start_ns=?,start_utc=?
                         WHERE id=? AND state='planned'""",
        (operator, platform.node(), time.perf_counter_ns(), datetime.now(UTC).isoformat(), trial_id),
    )
    require(result.rowcount == 1, "attempt was already started")


def finish(
    db,
    trial_id,
    state,
    reason,
    regrasp_evidence,
    dataset,
    episode_uid,
    labels,
    operator_outcome="unknown",
    outcome_note=None,
):
    require(named(reason), "record the save result or failure reason")
    require(state in {"saved", "unsaved"}, "unknown recording result")
    require(operator_outcome in {"success", "failure", "unknown"}, "unknown physical outcome")
    require(
        operator_outcome == "unknown" or named(outcome_note), "known physical outcome needs an evidence note"
    )
    _, current, host, _ = lookup(db, trial_id)
    require(current == "started" and host == platform.node(), "finish on the original workstation")
    if state == "saved":
        require(dataset and labels and episode_uid, "identify the Dataset, companion location and episode")
        parsed = uuid.UUID(episode_uid)
        require(parsed.version == 4 and str(parsed) == episode_uid, "invalid acquisition episode UID")
    else:
        require(not any((dataset, episode_uid, labels)), "unsaved attempt cannot identify a saved recording")
    updated = db.execute(
        """UPDATE attempt SET state=?,end_utc=?,end_ns=?,regrasp_evidence=?,reason=?,
                         dataset=?,episode_uid=?,labels=?,operator_outcome=?,outcome_note=? WHERE id=? AND state='started'""",
        (
            state,
            datetime.now(UTC).isoformat(),
            time.perf_counter_ns(),
            regrasp_evidence,
            reason,
            str(dataset.resolve()) if dataset else None,
            episode_uid,
            str(labels.resolve()) if labels else None,
            operator_outcome,
            outcome_note,
            trial_id,
        ),
    )
    require(updated.rowcount == 1, "attempt was already closed")


def mark(
    db,
    trial_id,
    event_id,
    grasp_id,
    version,
    cause,
    direction,
    marker_ns,
    applied_direction=None,
    reference=None,
):
    row, state, host, start = lookup(db, trial_id)
    require(state == "started" and host == platform.node(), "mark on the active capture workstation")
    require(all(named(v) for v in (event_id, grasp_id, cause)), "missing event, grasp or physical cause")
    require(
        type(version) is int and version >= 0 and direction in {"under", "over", "contact_change", "sham"},
        "invalid task version or disturbance direction",
    )
    require(start <= marker_ns <= time.perf_counter_ns(), "marker is outside the active attempt")
    record = {
        "schema": "b601_operator_marker_v1",
        "event": "disturbance",
        "session_id": row["session_id"],
        "trial_id": trial_id,
        "host": host,
        "clock": "capture_host_perf_counter_ns",
        "marker_ns": marker_ns,
        "event_id": event_id,
        "object": row["object_id"],
        "grasp_id": grasp_id,
        "task_version": version,
        "cause": cause,
        "direction": direction,
        "applied_direction": applied_direction,
        "reference": reference,
    }
    db.execute(
        "INSERT INTO marker VALUES (?,?,?)", (trial_id, event_id, json.dumps(record, ensure_ascii=False))
    )
