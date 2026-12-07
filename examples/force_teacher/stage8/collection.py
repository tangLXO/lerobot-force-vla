"""Operator's acquisition assistant. Only the existing Teacher workbench can open hardware."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sqlite3
import tempfile
import time
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from lerobot.force_control.demonstration import TeacherRecordConfig

from ..stage7 import collection_plan as ledger
from ..stage7.collection import outside_dataset
from ..stage7.collection_plan import named, number, read, require

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SHEET = ROOT / "outputs/b601_stage8_engineering/collection/PILOT_TASK_SHEET.json"
EVENTS = {
    "prepare",
    "grant",
    "cancel",
    "deny",
    "contact",
    "hold",
    "support",
    "stable",
    "release",
    "separated",
    "target",
    "gain",
    "disturbance",
    "sham",
    "stimulus_end",
    "drop",
    "intervention",
    "protection",
    "end",
}


def write(path, doc, *, replace=False):
    outside_dataset(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if not replace:
        with path.open("x", encoding="utf8") as stream:
            stream.write(body)
        return
    with tempfile.NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(body)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def expanded(plan, settings):
    require(plan["stage8_version"] == "1.0", "unknown acquisition profile")
    tasks = {r["id"]: r for r in plan["tasks"]}
    inventory = [o.get("instance_tag") for o in plan["objects"].values() if named(o.get("instance_tag"))]
    require(
        len(inventory) == len(set(inventory)), "same physical inventory ID cannot be reused under aliases"
    )
    strata = {s["id"]: s for s in plan["formal_strata"]}
    rows = []
    for a in ledger.schedule(plan, settings):
        task = tasks[a["task_id"]]
        require(task["module"] in {"feedback", "semantics"}, "unknown module")
        require(
            len(set(task["scene"])) == len(task["scene"]) and set(task["scene"]) <= set(plan["objects"]),
            "unknown/duplicate scene instance",
        )
        require(
            all(plan["holdout"]["objects"].get(obj, a["role"]) == a["role"] for obj in task["scene"]),
            "held-out distractor crosses split",
        )
        require(
            all(o in task["scene"] and t in plan["targets_N"] for o, t in task["goals"]),
            "undefined object/target",
        )
        require(all(t in plan["targets_N"] for t in task.get("target_sequence", [])), "unknown target change")
        require(named(task["raw_template"]) and named(task["route_id"]), "missing task wording or arm route")
        if a["role"] == "sealed":
            require(
                task.get("strata") and set(task["strata"]) <= strata.keys(),
                "preassign sealed evaluation strata",
            )
            for key in task["strata"]:
                s = strata[key]
                require(
                    s.get("reserved_object", task["object_id"]) == task["object_id"]
                    and s.get("reserved_condition", task["contact_condition_id"])
                    == task["contact_condition_id"],
                    "sealed stratum does not match reserved instance/contact",
                )
        if task["scenario"] == "sequence":
            require(
                len(task["scene"]) == len(task["goals"]) == 2
                and len({o for o, _ in task["goals"]}) == len({f for _, f in task["goals"]}) == 2,
                "two independent object–force assignments required",
            )
        rows.append({**a, **{k: v for k, v in task.items() if k not in {"counts", "teacher", "target"}}})
    return rows


def connect(work, readonly=False):
    conn = ledger.connect(work / "attempts.sqlite", readonly=readonly)
    conn.row_factory = sqlite3.Row
    return conn


def initialize(work, sheet, settings_path, cameras_path):
    from ..stage7.collection import emit

    outside_dataset(work)
    plan = read(sheet)
    settings = read(settings_path)
    rows = expanded(plan, settings)
    cameras = read(cameras_path)
    require(set(cameras) == {"front", "wrist"}, "expected both front and wrist camera configurations")
    work.mkdir(parents=True, exist_ok=True)
    require(
        not (work / "trials").exists() and not (work / "schedule.json").exists(),
        "choose a new acquisition work folder",
    )
    ledger.create_log(work / "attempts.sqlite", sheet, settings_path)
    with closing(connect(work)) as db, db:
        db.execute("CREATE TABLE operator_setup(settings TEXT, cameras TEXT)")
        db.execute("INSERT INTO operator_setup VALUES (?,?)", (json.dumps(settings), json.dumps(cameras)))
        db.execute("CREATE TABLE spoken (trial TEXT PRIMARY KEY, phrase TEXT NOT NULL)")
        db.execute("CREATE TABLE event8(trial TEXT, id TEXT, record TEXT, PRIMARY KEY(trial,id))")
    emit(
        {"report": "stage8_collection_schedule", "assignments": rows},
        work / "schedule.json",
        [sheet, settings_path, cameras_path],
    )


def assignment(db, trial_id):
    cfg = db.execute("SELECT plan FROM config").fetchone()
    plan = json.loads(cfg[0])
    a = db.execute("SELECT * FROM attempt WHERE id=?", (trial_id,)).fetchone()
    require(a, "unknown trial ID")
    a = dict(a)
    frozen = json.loads(a["assignment"])
    task = next(t for t in plan["tasks"] if t["id"] == frozen["task_id"])
    return a, frozen, task, plan


def folder(work, a):
    # Use sheet order, not human-entered IDs, as filesystem components.
    return work / "trials" / f"{a['rowid']:04d}"


def trial_folder(work, db, trial_id):
    row = db.execute("SELECT rowid FROM attempt WHERE id=?", (trial_id,)).fetchone()
    require(row, "unknown trial ID")
    return folder(work, dict(row))


def planned_phrase(plan, task):
    goals = task["goals"]
    fmt = {k: ("<" + k + ">" if v is None else f"{v:g}") for k, v in plan["targets_N"].items()}
    fmt.update({key: item["name"] for key, item in plan["objects"].items()})
    fmt.update(
        object=plan["objects"][task["object_id"]]["name"],
        first=plan["objects"][goals[0][0]]["name"],
        second=plan["objects"][goals[-1][0]]["name"],
    )
    return task["raw_template"].format_map(fmt)


def preflight(plan, task):
    """The object-specific field check is separate from the recorder's global safety envelope."""
    goals = list(task["goals"])
    goals.extend((task["object_id"], s) for s in task.get("target_sequence", []))
    permitted = {}
    for obj, slot in goals:
        item = plan["objects"][obj]
        band = item.get("safe_force_N")
        target = plan["targets_N"][slot]
        require(
            isinstance(band, list)
            and len(band) == 2
            and all(number(v) for v in band)
            and number(target)
            and 0 < band[0] <= target <= band[1]
            and named(item["site_reference"])
            and named(item.get("instance_tag")),
            f"fill field-verified force range/reference for {obj} and numerical {slot}",
        )
        profile = task.get("object_teachers", {}).get(obj, task["teacher"])
        require(
            named(plan["teacher_profiles"][profile].get("source")),
            f"fill provenance for Teacher profile {profile}",
        )
        permitted[(obj, slot)] = target
    if task["module"] == "semantics":
        require(len(set(permitted.values())) >= 2, "two-object binding needs distinct site-permitted numbers")
    if task["scenario"] == "retarget":
        require(len(set(permitted.values())) >= 2, "same-grasp update needs two different approved targets")
    if task["scenario"] in {"real", "sham"}:
        require(
            named(task.get("perturbation_reference") or plan.get("matched_stimulus_protocol")),
            "fill the matched, site-approved real/sham stimulus protocol",
        )
    return permitted


def start(work, db, trial_id, operator, phrase):
    a, assigned, task, plan = assignment(db, trial_id)
    require(named(phrase), "record the actual original instruction")
    preflight(plan, task)
    dest = trial_folder(work, db, trial_id)
    cfg = db.execute("SELECT * FROM operator_setup").fetchone()
    dataset = dest / "dataset"
    capture = TeacherRecordConfig(
        root=str(dataset.resolve()),
        task=phrase,
        object_id=task["object_id"],
        contact_condition_id=task["contact_condition_id"],
        camera_configs=json.loads(cfg["cameras"]),
        target_episode_count=1,
        verify_video_on_save=True,
    )
    capture.validate()
    settings = json.loads(cfg["settings"])
    values = settings["values"]
    for k in ("kp_deg_per_N", "ki_deg_per_N_s"):
        values[k] = str(assigned["teacher"][k])
    for k, v in (
        ("target_N", assigned["target_N"]),
        ("object_id", task["object_id"]),
        ("contact_condition_id", task["contact_condition_id"]),
    ):
        values[k] = str(v)
    with db:
        ledger.begin(db, trial_id, operator)
        db.execute("INSERT INTO spoken VALUES (?,?)", (trial_id, phrase))
        # Regeneration after an interrupted preparation can replace only these derived, unopened configs.
        write(dest / "teacher_record.json", asdict(capture), replace=True)
        write(dest / "settings.json", settings, replace=True)
    return dest


def marker(db, trial_id, event, obj, grasp, revision, detail="", *, now=None):
    """Save the official operator marker fields and optional acquisition-only observations."""
    t = time.perf_counter_ns() if now is None else now
    with db:
        frozen, state, host, start_ns = ledger.lookup(db, trial_id)
        _, _, task, plan = assignment(db, trial_id)
        require(
            state == "started" and host == platform.node() and start_ns <= t <= time.perf_counter_ns(),
            "marker outside local active attempt",
        )
        require(
            event in EVENTS
            and obj in task["scene"]
            and named(grasp)
            and type(revision) is int
            and revision >= 0,
            "invalid event identity",
        )
        previous = db.execute(
            "SELECT record FROM event8 WHERE trial=? ORDER BY rowid DESC LIMIT 1", (trial_id,)
        ).fetchone()
        if previous:
            last = json.loads(previous[0])
            require(
                t >= last["marker_ns"] and revision >= last["task_version"],
                "marker clock or task version regressed",
            )
        seq = db.execute("SELECT COUNT(*) FROM event8 WHERE trial=?", (trial_id,)).fetchone()[0] + 1
        eid = f"e{seq:03d}"
        rec = {
            "schema": "b601_operator_marker_v1",
            "event": event,
            "event_id": eid,
            "object": obj,
            "grasp_id": grasp,
            "task_version": revision,
            "marker_ns": t,
            "host": host,
            "clock": "capture_host_perf_counter_ns",
            "session_id": frozen["session_id"],
            "trial_id": trial_id,
            "detail": detail,
        }
        if event == "target":
            numeric, _, utterance = detail.partition(" ")
            target = float(numeric)
            slot_values = {plan["targets_N"][slot] for o, slot in task["goals"] if o == obj}
            if task["object_id"] == obj:
                slot_values.update(plan["targets_N"][s] for s in task.get("target_sequence", []))
            require(number(target) and target in slot_values, "target outside approved task sheet")
            rec["target_N"] = target
            if utterance.strip():
                rec["raw_utterance"] = utterance.strip()
        elif event in {"disturbance", "sham"}:
            direction, _, cause = detail.partition(" ")
            require(
                direction in ({"sham"} if event == "sham" else {"under", "over", "contact_change"})
                and named(cause),
                "supply under/over/contact_change/sham followed by actual cause/direction/reference",
            )
            require(
                obj == frozen["object_id"], "physical disturbance belongs to a different registered subject"
            )
            ledger.mark(
                db,
                trial_id,
                eid,
                grasp,
                revision,
                cause,
                direction,
                t,
                reference=task.get("perturbation_reference") or plan.get("matched_stimulus_protocol"),
            )
        elif event == "stimulus_end":
            history = markers(db, trial_id, "event8")
            require(
                any(
                    e["event_id"] == detail
                    and e["event"] in {"disturbance", "sham"}
                    and e["object"] == obj
                    and e["grasp_id"] == grasp
                    and e["task_version"] == revision
                    and e["marker_ns"] < t
                    for e in history
                ),
                "specify the earlier onset ID from this object/grasp/version",
            )
            require(
                not any(e.get("onset_event_id") == detail for e in history), "stimulus end already linked"
            )
            rec["onset_event_id"] = detail
        elif event in {"cancel", "deny", "hold", "release", "gain", "drop", "intervention", "protection"}:
            require(named(detail), "retain the actual instruction, physical evidence or receipt reference")
            if event in {"cancel", "deny", "hold", "release"}:
                rec["raw_utterance"] = detail
        db.execute("INSERT INTO event8 VALUES (?,?,?)", (trial_id, eid, json.dumps(rec, ensure_ascii=False)))
    return rec


def markers(db, trial_id, table):
    require(table in {"event8", "marker"}, "unknown marker source")
    key = "trial" if table == "event8" else "id"
    return [
        json.loads(r[0])
        for r in db.execute(f"SELECT record FROM {table} WHERE {key}=? ORDER BY rowid", (trial_id,))
    ]


def finish(work, db, trial_id, *, uid=None, reason, physical="unknown", note=None, regrasp=None):
    from .collection_qc import audit

    a, _, _, _ = assignment(db, trial_id)
    require(a["state"] == "started", "attempt is not open")
    dest = trial_folder(work, db, trial_id)
    root = dest / "dataset"
    labels = dest / "companion.json"
    if uid == "auto":
        found = [
            p.stem for p in (root / "meta/teacher_episodes").glob("*.json") if read(p).get("complete") is True
        ]
        require(len(found) == 1, "expected exactly one saved episode in this attempt directory; specify UID")
        uid = found[0]
    if uid:
        # Register the save result before validation so corrupt/missing evidence cannot erase the attempt.
        with db:
            ledger.finish(db, trial_id, "saved", reason, regrasp, root, uid, labels, physical, note)
    else:
        with db:
            ledger.finish(db, trial_id, "unsaved", reason, regrasp, None, None, None, physical, note)
    return audit(work, db, trial_id)


def run_operator(work, db, session, trial, operator):
    active = db.execute(
        "SELECT id,assignment,state FROM attempt WHERE state IN ('started','planned') ORDER BY CASE state WHEN 'started' THEN 0 ELSE 1 END,rowid"
    ).fetchall()
    available = [
        r
        for r in active
        if json.loads(r["assignment"])["session_id"] == session and (trial is None or r["id"] == trial)
    ]
    require(available, "no remaining/in-progress attempt in this selection")
    picked = available[0]["id"]
    _, _, task, plan = assignment(db, picked)
    dest = trial_folder(work, db, picked)
    print("本次", picked, "；场景（左到右）", task["scene"], "；规定顺序与力档", task["goals"])
    if available[0]["state"] == "planned":
        prompt = planned_phrase(plan, task)
        print("计划原句", prompt)
        phrase = input("请输入操作者实际发出的原句，原样保存；若确实逐字照读，请输入 =：")
        start(work, db, picked, operator, prompt if phrase == "=" else phrase)
    print(
        f'在另一个 PowerShell 中打开已有 Teacher 工作台：\n.\\run_force_pos_teacher.bat --settings-file "{dest / "settings.json"}" --recording-config "{dest / "teacher_record.json"}"'
    )
    print(
        "事件按回车取时。例：grant A g1 0；disturbance A g1 0 under 实际施扰记录；target A g1 1 4。输入 events 查看事件；save、fail 或 pause 结束本页。"
    )
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        t = time.perf_counter_ns()
        if line == "pause":
            return
        if line == "events":
            print(" ".join(sorted(EVENTS)))
            continue
        try:
            if line in {"save", "fail"}:
                uid = (
                    (input("已保存 episode UID（回车自动查找）：").strip() or "auto")
                    if line == "save"
                    else None
                )
                reason = input("保存/失败原因：").strip()
                physical = input("实物结果 success/failure/unknown（默认 unknown）：").strip() or "unknown"
                note = input("实物结果的独立证据（未知可空）：").strip() or None
                grasp_ref = input("该次重新摆放/重抓的唯一凭证（无实际抓取可空）：").strip() or None
                result = finish(
                    work, db, picked, uid=uid, reason=reason, physical=physical, note=note, regrasp=grasp_ref
                )
                print(result["state"], result["technical_valid"], result["gaps"], "复核文件", dest)
                return
            e, o, g, v, *detail = line.split(maxsplit=4)
            rec = marker(db, picked, e, o, g, int(v), detail[0] if detail else "", now=t)
            print(rec["event_id"], rec["marker_ns"])
        except (ValueError, OSError, KeyError, sqlite3.Error) as exc:
            print(str(exc))


def main(argv=None):
    from . import collection_qc, collection_views

    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="op", required=True)
    for op in ("plan", "init"):
        q = sub.add_parser(op)
        q.add_argument("--sheet", type=Path, default=DEFAULT_SHEET)
        q.add_argument("--settings", type=Path, default=ROOT / "b601_capture_parameters.json")
        if op == "init":
            q.add_argument("--work", type=Path, required=True)
            q.add_argument("--cameras", type=Path, default=ROOT / "b601_camera_bindings.json")
    q = sub.add_parser("run")
    q.add_argument("--work", type=Path, required=True)
    q.add_argument("--session", required=True)
    q.add_argument("--trial")
    q.add_argument("--operator", required=True)
    q = sub.add_parser("audit")
    q.add_argument("--work", type=Path, required=True)
    q.add_argument("--trial")
    q.add_argument("--registry", type=Path)
    q = sub.add_parser("views")
    q.add_argument("--work", type=Path, required=True)
    q.add_argument("--trial", required=True)
    q.add_argument("--registry", type=Path)
    q = sub.add_parser("verify")
    q.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    try:
        if args.op == "init":
            initialize(args.work, args.sheet, args.settings, args.cameras)
        elif args.op == "plan":
            plan = read(args.sheet)
            for r in expanded(plan, read(args.settings)):
                print(r["trial_id"], r["module"], r["scenario"], planned_phrase(plan, r))
        elif args.op == "verify":
            collection_views.verify(args.output)
        else:
            with closing(connect(args.work, readonly=args.op != "run")) as db:
                if args.op == "run":
                    run_operator(args.work, db, args.session, args.trial, args.operator)
                elif args.op == "views":
                    result = collection_qc.campaign(args.work, db, args.trial, registry=args.registry)
                    evidence = result["trials"][0]
                    require(
                        evidence["technical_valid"] and not evidence["gaps"],
                        "resolve QC gaps before training-view export",
                    )
                    collection_views.export(
                        Path(evidence["dataset"]),
                        evidence["episode_uid"],
                        evidence["role"],
                        trial_folder(args.work, db, args.trial) / "views",
                        evidence["trial_id"],
                        companion_path=Path(evidence["labels"]),
                    )
                else:
                    docs = collection_qc.campaign(args.work, db, args.trial, args.registry)
                    write(args.work / "quality_summary.json", docs, replace=True)
                    print(json.dumps(docs["coverage"], ensure_ascii=False))
                    return int(any(t["gaps"] for t in docs["trials"] if t["state"] == "saved"))
    except (OSError, TypeError, ValueError, KeyError, sqlite3.Error) as exc:
        print(str(exc))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
