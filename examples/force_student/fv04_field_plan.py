"""Offline Teacher form preparation and blocked FV04 trial allocation. Never connects or enables."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from fv04_bench import revision, save_json
from fv04_recordings import SCHEMA, validate_plan

from lerobot.force_control.demonstration import TeacherRecordConfig
from lerobot.force_control.tuning import parse_values, read_settings, settings_document
from lerobot.force_student.pilot_data import sha256_file

SEED = 20261215
OBJECTS = ("A", "B")
LEVELS = ("F1", "F2")
METHODS = ("fixed", "adaptive", "MLP-Summary", "MLP-History")


def orders():
    """Randomize each block. Balance order and first-order carryover across all 12 blocks."""
    rng = np.random.default_rng(SEED)
    base = np.asarray(list(itertools.product(OBJECTS, LEVELS)))
    demo = []
    planned = []
    # Three independent shuffles of four Williams sequences, with method labels permuted per round.
    shifts = np.array([[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]])
    for k in range(1, 4):
        methods = rng.permutation(METHODS)
        for j, ((instance, level), order) in enumerate(
            zip(rng.permutation(base), rng.permutation(shifts), strict=True)
        ):
            for pos, m in enumerate(methods[order], 1):
                n = len(planned) + 1
                planned.append(
                    {
                        "attempt": f"V{n:02}",
                        "number": n,
                        "stage": "initial_32" if n <= 32 else "additional_16",
                        "cycle": k,
                        "block": 4 * (k - 1) + j + 1,
                        "position": pos,
                        "object_slot": instance,
                        "target_slot": level,
                        "method": m,
                        "fresh_grasp_required": True,
                        "status": "planned_only",
                    }
                )
    # Independent acquisition sessions for all dev data. No new recording is presumed.
    for repeat in range(1, 7):
        for instance, level in rng.permutation(base):
            n = len(demo) + 1
            demo.append(
                {
                    "attempt": f"D{n:02}",
                    "number": n,
                    "object_slot": instance,
                    "target_slot": level,
                    "split": "train" if repeat <= 4 else "dev",
                    "session_slot": f"S{repeat}",
                    "method": "teacher",
                    "status": "planned_only",
                }
            )
    return pd.DataFrame(demo), pd.DataFrame(planned)


def blank_site():
    return {
        "schema": "fv04.preparation/1",
        "operator_reference": None,
        "common_targets_N": dict.fromkeys(LEVELS),
        "pair_width_and_response_review": None,
        "excluded_instances": [],
        "objects": {
            k: dict.fromkeys(
                (
                    "instance",
                    "object_id",
                    "grasp_point",
                    "contact_condition_id",
                    "width_mm",
                    "measured_response_ref",
                    "approved_min_N",
                    "approved_max_N",
                    "gain_source",
                )
            )
            for k in OBJECTS
        },
        "band_N": None,
        "dwell_s": None,
        "regrasp_freeze": dict.fromkeys(
            (
                "weights_and_selection_rule",
                "controller_parameters_and_limits",
                "metric_definitions_and_gaps",
                "duration_and_timeout",
                "meaningful_effect",
                "protocol_revision",
            )
        ),
    }


def named(v):
    return (
        isinstance(v, str) and bool(v.strip()) and v.strip().lower() not in {"unknown", "unspecified", "none"}
    )


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def check_site(site):
    f = site["common_targets_N"]
    objects = site["objects"]
    denied = site["excluded_instances"]
    if (
        site["schema"] != "fv04.preparation/1"
        or set(objects) != set(OBJECTS)
        or set(f) != set(LEVELS)
        or not all(positive(x) for x in f.values())
        or f["F1"] >= f["F2"]
        or not all(positive(site[k]) for k in ("band_N", "dwell_s"))
        or not all(named(site[k]) for k in ("operator_reference", "pair_width_and_response_review"))
        or not isinstance(denied, list)
        or not all(named(x) for x in denied)
    ):
        raise ValueError("Unconfirmed targets, contact pair, tolerance, or exclusion list")
    for each in objects.values():
        if (
            not all(
                named(each[k])
                for k in (
                    "instance",
                    "object_id",
                    "grasp_point",
                    "contact_condition_id",
                    "measured_response_ref",
                    "gain_source",
                )
            )
            or each["instance"] in denied
            or not positive(each["width_mm"])
            or not positive(each["approved_min_N"])
            or not positive(each["approved_max_N"])
            or not each["approved_min_N"] <= f["F1"] < f["F2"] <= each["approved_max_N"]
        ):
            raise ValueError("Incomplete instance record or target outside the common approved envelope")
    if objects["A"]["instance"] == objects["B"]["instance"]:
        raise ValueError("Use two distinct development instances")


def local_settings(desktop):
    # Parse the same two files as the Teacher workbench, without creating a camera or any transport.
    original = desktop / "b601_capture_parameters.json"
    cameras = desktop / "b601_camera_bindings.json"
    arm = []
    values, enabled, calibration = read_settings(original, on_arm_settings=arm.append)
    doc = settings_document(values, enabled, calibration, arm_settings=arm[0])
    config = json.loads(cameras.read_bytes())
    return doc, config


def forms(settings, cameras, folder, task, object_id, condition, goal):
    if not named(task):
        raise ValueError("Missing instruction")
    values = {
        **settings["values"],
        "object_id": object_id,
        "contact_condition_id": condition,
        "target_N": str(goal),
    }
    record = TeacherRecordConfig(
        root=str((folder / "dataset").resolve()),
        task=task,
        object_id=object_id,
        contact_condition_id=condition,
        camera_configs=cameras,
        target_episode_count=1,
        verify_video_on_save=True,
    )
    record.validate()
    parsed = parse_values(values, settings["enabled"])
    if (
        not parsed["target_min_N"] <= goal <= parsed["target_max_N"]
        or parsed["target_N"] != goal
        or parsed["object_id"] != record.object_id
        or parsed["contact_condition_id"] != record.contact_condition_id
    ):
        raise ValueError("Conflicting target or object across settings and recording")
    return {**settings, "values": values}, asdict(record)


def check_local(desktop):
    settings, cameras = local_settings(desktop)
    goal = parse_values(settings["values"], settings["enabled"])["target_N"]
    # This sandboxed example stays in memory. No implied approval of the installed target.
    _, paper = forms(
        settings, cameras, Path("form_validation_only"), "schema check only", "validation", "offline", goal
    )
    parsed = TeacherRecordConfig(**json.loads(json.dumps(paper)))
    parsed.validate()
    return {
        "software_only": True,
        "settings_roundtrip": True,
        "hardware_opened": False,
        "created_settings": 0,
        "roles": {
            k: {"fps": v.fps, "width": v.width, "height": v.height}
            for k, v in parsed.camera_objects().items()
        },
        "schema_version": settings["schema_version"],
        "single_episode": parsed.target_episode_count == 1,
        "does_not_check": "camera frames, encoder availability, contact, calibration or permission",
    }


def example_record():
    return {
        "purpose": "teacher_demonstration",
        **dict.fromkeys(
            (
                "root",
                "grasp_uid",
                "session",
                "instance",
                "object_id",
                "grasp_point",
                "gain_source",
                "target_N",
                "width_mm",
                "band_N",
                "dwell_s",
                "run_uid",
                "episode_uid",
                "control_sha256",
                "split",
                "lift_tick",
                "transport_tick",
                "supported_tick",
                "release_tick",
                "held",
                "dropped",
                "intervention",
                "verified_outcome",
                "outcome_source",
            )
        ),
    }


def allocation(out, desktop=None):
    demo, trial = orders()
    out.mkdir(parents=True, exist_ok=False)
    for name, table in (("teacher", demo), ("evaluation", trial)):
        table.to_csv(out / f"{name}.csv", index=False, lineterminator="\n")
    save_json(out / "site.template.json", blank_site())
    save_json(
        out / "record.template.json",
        {"schema": SCHEMA, "excluded_instances": [], "episodes": [example_record()]},
    )
    status = {
        "revision": revision(),
        "seed": SEED,
        "hardware_authorization": False,
        "new_teacher_collected": 0,
        "evaluation_executed": 0,
        "steps": [32, 16],
        "teacher_schedule_sha256": sha256_file(out / "teacher.csv"),
        "evaluation_schedule_sha256": sha256_file(out / "evaluation.csv"),
    }
    if desktop is not None:
        status["offline_validation"] = check_local(desktop)
    save_json(out / "allocation.json", status)


def materialize(site, desktop, out):
    """Only create new local, editable forms. No UI launch, device verification or implicit permission."""
    check_site(site)
    settings, cameras = local_settings(desktop)
    sheets = []
    for item in orders()[0].itertuples():
        obj = site["objects"][item.object_slot]
        goal = site["common_targets_N"][item.target_slot]
        request = f"请抓取{obj['object_id']}，以 {goal:g} N 保持到放稳后再释放。"
        dest = out / item.attempt
        params, rec = forms(
            settings, cameras, dest, request, obj["object_id"], obj["contact_condition_id"], goal
        )
        annotation = {
            **example_record(),
            "root": item.attempt + "/dataset",
            "target_N": goal,
            "band_N": site["band_N"],
            "dwell_s": site["dwell_s"],
            "split": item.split,
            "planned_session": item.session_slot,
            "attempt": item.attempt,
            **{k: obj[k] for k in ("instance", "object_id", "grasp_point", "gain_source", "width_mm")},
        }
        sheets.append((dest, params, rec, annotation))
    out.mkdir(parents=True, exist_ok=False)
    for dest, params, rec, _ in sheets:
        dest.mkdir()
        save_json(dest / "settings.json", params)
        save_json(dest / "teacher_record.json", rec)
        vals, flags, _ = read_settings(dest / "settings.json")
        parse_values(vals, flags)
        TeacherRecordConfig(**json.loads((dest / "teacher_record.json").read_bytes())).validate()
    save_json(
        out / "pending.json",
        {
            "schema": SCHEMA,
            "excluded_instances": site["excluded_instances"],
            "episodes": [s[-1] for s in sheets],
        },
    )
    # Pending rows intentionally fail the real data validator until measured evidence is supplied.
    try:
        validate_plan(json.loads((out / "pending.json").read_bytes()))
    except (KeyError, ValueError, TypeError):
        return
    raise AssertionError("Empty placeholders cannot be training data")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--desktop", type=Path)
    p.add_argument("--site", type=Path)
    args = p.parse_args()
    if args.site:
        if args.desktop is None:
            p.error("Set --desktop for local forms")
        materialize(json.loads(args.site.read_bytes()), args.desktop, args.out)
    else:
        allocation(args.out, args.desktop)
