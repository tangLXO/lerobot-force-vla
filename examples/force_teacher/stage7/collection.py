"""Prepare and audit B601 collection outside the Dataset. This entry point opens no hardware."""

import argparse
import json
import os
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

from .collection_plan import begin, connect, create_log, finish, mark, read, require, schedule

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PLAN = Path(__file__).with_name("collection_pilot.json")
SETTINGS = ROOT / "b601_capture_parameters.json"


def outside_dataset(path):
    require(
        not any((p / "meta/info.json").is_file() for p in [path.resolve(), *path.resolve().parents]),
        "choose a location outside the original dataset",
    )


def emit(data, output, protected=()):
    body = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if not output:
        print(body, end="")
        return
    outside_dataset(output)
    require(output.resolve() not in {p.resolve() for p in protected if p}, "report would overwrite an input")
    if output.exists():
        previous = read(output)
        require(previous.get("report") == data["report"], "output already belongs to another file")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=output.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(body)
    try:
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="operation")
    for name in ("schedule", "init"):
        p = sub.add_parser(name)
        p.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
        p.add_argument("--settings", type=Path, default=SETTINGS)
        if name == "schedule":
            p.add_argument("--output", type=Path)
        else:
            p.add_argument("--db", type=Path, required=True)
    for name in ("begin", "mark", "finish"):
        p = sub.add_parser(name)
        p.add_argument("--db", type=Path, required=True)
        p.add_argument("--trial", required=True)
        if name == "begin":
            p.add_argument("--operator", required=True)
        elif name == "mark":
            p.add_argument("--event-id", required=True)
            p.add_argument("--grasp-id", required=True)
            p.add_argument("--task-version", type=int, required=True)
            p.add_argument("--cause", required=True)
            p.add_argument("--applied-direction", help="physical direction in the session coordinate system")
            p.add_argument("--reference", help="independent stimulus or video reference")
            p.add_argument("--direction", choices=["under", "over", "contact_change", "sham"], required=True)
        else:
            p.add_argument("--state", choices=["saved", "unsaved"], required=True)
            p.add_argument("--reason", required=True)
            p.add_argument("--operator-outcome", choices=["success", "failure", "unknown"], default="unknown")
            p.add_argument("--outcome-note")
            p.add_argument("--regrasp-evidence")
            p.add_argument("--dataset", type=Path)
            p.add_argument("--episode-uid")
            p.add_argument("--labels", type=Path)
    p = sub.add_parser("audit")
    p.add_argument("--db", type=Path, required=True)
    p.add_argument(
        "--registry", type=Path, help="Stage 4 whole-trial/strict unseen force provenance registry"
    )
    p.add_argument("--output", type=Path)
    p = sub.add_parser("companion", help="create the Stage 4 companion for a registered attempt")
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--trial", required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--episode-uid", required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("legacy")
    p.add_argument("--project", type=Path, default=ROOT)
    p.add_argument(
        "--index", type=Path, default=ROOT / "outputs/model_development_20261126/teacher_pilot_index.json"
    )
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument(
        "--data-root", type=Path, help="verified shared read-only copy of the complete development episodes"
    )
    p.add_argument("--output", type=Path)
    p = sub.add_parser("simulate")
    p.add_argument("--output", type=Path)
    p = sub.add_parser(
        "handoff", help="verify the algorithm-owned interface and pilot against independent recording QC"
    )
    p.add_argument("--project", type=Path, default=ROOT)
    p.add_argument(
        "--acquisition-report",
        type=Path,
        default=ROOT / "outputs/b601_stage7_engineering/collection/legacy_audit.json",
    )
    p.add_argument(
        "--sample", type=Path, default=ROOT / "outputs/b601_algorithm_stage7/data/interface_c0.json"
    )
    p.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.operation == "schedule":
            rows = schedule(read(args.plan), read(args.settings))
            emit(
                {"report": "stage7_collection_schedule", "assignments": rows},
                args.output,
                [args.plan, args.settings],
            )
        elif args.operation == "init":
            outside_dataset(args.db)
            create_log(args.db, args.plan, args.settings)
        elif args.operation == "simulate":
            from .collection_fixture import run

            emit({"report": "stage7_synthetic_collection_qc", **run()}, args.output)
        elif args.operation == "handoff":
            from .collection_handoff import handoff

            result = handoff(args.project, args.acquisition_report, args.sample)
            emit(
                {"report": "stage7_collection_handoff", **result},
                args.output,
                [
                    args.acquisition_report,
                    args.sample,
                    args.project / "outputs/b601_algorithm_stage7/DATA_CONTRACT.json",
                ],
            )
            return int(result["data_contract"]["status"] != "verified")
        elif args.operation == "legacy":
            from .collection_qc import legacy_audit

            result = legacy_audit(args.project, args.index, args.annotations, args.data_root)
            emit(
                {"report": "stage7_legacy_collection_audit", **result},
                args.output,
                [args.index, args.annotations],
            )
        else:
            outside_dataset(args.db)
            db = connect(args.db, readonly=args.operation in {"audit", "companion"})
            try:
                with db:
                    if args.operation == "companion":
                        from .collection_qc import recording

                        outside_dataset(args.output)
                        require(
                            not args.output.resolve().is_relative_to(args.dataset.resolve()),
                            "write outside the source dataset",
                        )
                        row = db.execute(
                            "SELECT assignment,state FROM attempt WHERE id=?", (args.trial,)
                        ).fetchone()
                        require(
                            row and row[1] in {"started", "saved"},
                            "companion needs a registered started/saved attempt",
                        )
                        assigned = json.loads(row[0])
                        labels = recording(args.dataset, args.episode_uid)[-1]
                        labels.update({k: assigned[k] for k in ("session_id", "trial_id", "role")})
                        labels.update(
                            objects=[assigned["object_id"]],
                            contact_class=assigned["object"]["contact_class"],
                            acquisition_intervals=[],
                            acquisition_contact_review=None,
                            purposes=["arm_transfer"]
                            if assigned["family"] == "A"
                            else ["recovery"]
                            if assigned["required_recovery"]
                            else [],
                        )
                        args.output.parent.mkdir(parents=True, exist_ok=True)
                        with args.output.open("x", encoding="utf8") as stream:
                            json.dump(labels, stream, indent=2, ensure_ascii=False, allow_nan=False)
                            stream.write("\n")
                    elif args.operation == "begin":
                        begin(db, args.trial, args.operator)
                    elif args.operation == "finish":
                        finish(
                            db,
                            args.trial,
                            args.state,
                            args.reason,
                            args.regrasp_evidence,
                            args.dataset,
                            args.episode_uid,
                            args.labels,
                            args.operator_outcome,
                            args.outcome_note,
                        )
                    elif args.operation == "mark":
                        input("Press Enter at the independent onset (or matched sham). ")
                        marker_ns = time.perf_counter_ns()
                        mark(
                            db,
                            args.trial,
                            args.event_id,
                            args.grasp_id,
                            args.task_version,
                            args.cause,
                            args.direction,
                            marker_ns,
                            args.applied_direction,
                            args.reference,
                        )
                    else:
                        from .collection_qc import campaign

                        db.execute("BEGIN")
                        result = campaign(db, args.registry)
                        labels = [
                            Path(r[0])
                            for r in db.execute("SELECT labels FROM attempt WHERE labels IS NOT NULL")
                        ]
                        emit(
                            {"report": "stage7_collection_audit", **result},
                            args.output,
                            [args.db, args.registry, *labels],
                        )
                        if any(
                            r["state"] == "saved"
                            and (
                                r["gaps"]
                                or r.get("missing_required_phases")
                                or r.get("missing_required_recovery")
                            )
                            for r in result["attempts"]
                        ):
                            return 1
            finally:
                db.close()
    except (ValueError, KeyError, TypeError, OSError, sqlite3.Error) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
