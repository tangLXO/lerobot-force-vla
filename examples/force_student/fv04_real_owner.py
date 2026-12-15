"""Verify D students on an in-memory device. This entry has no mechanism for enabling a real backend."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import revision, save_json
from fv04_evaluate import checkpoint
from fv04_owner import CASES, MS, exercise
from fv04_regrasp_report import emit
from fv04_static_data import SOURCE

from lerobot.force_student.fv04 import METHODS, RELATIVE, load_policy
from lerobot.force_student.fv04_online import successful_write
from lerobot.force_student.fv04_scoring import Window
from lerobot.force_student.pilot_data import sha256_file


def verify(path, name, source):
    """Only admit the pre-chosen seed and the observed D training set."""
    file, sig = checkpoint(path, f"{name}_s42", "best")
    net, _, origin = load_policy(file)
    if (
        origin["seed"] != 42
        or net.method != name
        or origin["fingerprint"] != source
        or net.normalization != RELATIVE
        or origin["source"] != SOURCE
    ):
        raise ValueError("Unverified D weights")
    return file, sig


def inspect(folder, record, sig, method, window):
    """Track the actual sender, first applied delta and subsequent observations for each independent attempt."""
    s = record["score"]
    if (
        record["identity"]["sha256"] != sig
        or not record["software_only"]
        or record["identity"]["training_source"] != SOURCE
        or sha256_file(folder / "control.jsonl") != record["control_sha256"]
        or sha256_file(folder / "raw.csv") != record["raw_sha256"]
    ):
        raise ValueError("Different artifact or runtime")
    rows = list(map(json.loads, (folder / "control.jsonl").read_bytes().splitlines()))
    active = [r for r in rows if r.get("feedback_stage") == "force_feedback"]
    commands = [r for r in active if successful_write(r) is not None]
    shadow = record["case"] == "shadow"
    if not shadow:
        for r in commands:
            pr = r["student_prediction"]
            if (
                r["teacher_active"]
                or r["gripper_action_source"] != "student"
                or not pr
                or pr["sha256"] != sig
                or pr["target_N"] != window.target_n
                or not np.isclose(
                    pr["candidate_deg"],
                    r["q_prev_sent_deg"] + r["close_sign"] * pr["delta_close_deg"],
                    rtol=0,
                    atol=1e-10,
                )
            ):
                raise ValueError("Alternate sender or changed action basis")
    h = s["primary"]
    first = next((q for q in commands if q["tick_id"] == s.get("first_tick")), None)

    def elapsed(t):
        return None if t is None or h["start_ns"] is None else (t - h["start_ns"]) / MS

    response = next(
        (
            r
            for r in rows
            if first
            and r.get("feedback_received_ns")
            and r["feedback_received_ns"] > s["first_submit_ns"]
            and r.get("force_timestamp_ns")
            and r["force_timestamp_ns"] > s["first_submit_ns"]
        ),
        None,
    )
    first_force = s["diagnostic"].get("first_force_ns")
    return {
        "method": method,
        "target_N": window.target_n,
        "case": record["case"],
        "version": record["revision"],
        "sha256": sig,
        "status": s["status"],
        "complete": s["complete"],
        "accepted": s["accepted"],
        "input_checks": record["input_agreement"],
        "clips": s["clips"],
        "obs_mae_N": h["observed_mae_N"],
        "band": h["in_band"],
        "coverage": h["coverage"],
        "build_ms": s["build_ms"],
        "intervention": s["intervention"],
        "events": str(s["failures"]),
        "released": bool(s["events"].get("release_submitted_ns")),
        "closed": record["shutdown"]["transport_closed"],
        "first_reset_ms": elapsed(s["reset_ns"]),
        "first_submit_ms": elapsed(s["first_submit_ns"]),
        "first_read_ms": elapsed(s["first_angle_ns"]),
        "first_force_ms": elapsed(first_force),
        "first_source": first["gripper_action_source"] if first else None,
        "first_delta_deg": first["student_prediction"]["delta_close_deg"] if first else None,
        "first_command_deg": first["q_sent_deg"] if first else None,
        "next_measurement_deg": response["q_measured_deg"] if response else None,
        "next_left_N": response["force_left_N"] if response else None,
        "next_right_N": response["force_right_N"] if response else None,
        "control_sha256": record["control_sha256"],
        "raw_sha256": record["raw_sha256"],
        "receipt": sha256_file(folder / "result.json"),
    }


def run(root, data, out):
    out.mkdir(parents=True, exist_ok=False)
    src = json.loads((data / "data" / SOURCE / "manifest.json").read_bytes())["fingerprint"]
    reviewed = []
    for experiment in ["actual", "balanced"]:
        for name in METHODS:
            path, sig = verify(data / experiment / SOURCE, name, src)
            for target in (2, 3):
                w = Window(float(target), 3000 * MS, 400 * MS, 0.25, 10 * MS, 0.10, 40 * MS)
                folder = out / experiment / f"{target}N"
                cases = CASES if experiment == "actual" and name == "MLP-Summary" else ("normal", "unknown")
                for case in cases:
                    result = exercise(root, folder, name, path, case, window=w)
                    row = inspect(folder / name / case, result, sig, name, w)
                    reviewed.append({"experiment": experiment, **row})
    d = pd.DataFrame(reviewed)
    emit(d, out / "events.csv")
    n = d[d.case == "normal"]
    unverified = d.case.isin(
        [
            "unknown",
            "expired_before_write",
            "no_authorization",
            "no_submit",
            "revoked",
            "late_write",
            "late_return",
        ]
    )
    if (
        not d.closed.all()
        or d[unverified].first_submit_ms.notna().any()
        or (n[n.complete].first_source != "student").any()
        or not (n[n.complete].accepted == n[n.complete].input_checks).all()
    ):
        raise ValueError("Unresolved Owner results")
    save_json(
        out / "audit.json",
        {
            "code": revision(),
            "cache": src,
            "physical": False,
            "controlled_clock": True,
            "tested": len(d),
            "normal": len(n),
            "complete_normal": int(n.complete.sum()),
            "negative_checks": int(unverified.sum()),
            "events_sha256": sha256_file(out / "events.csv"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    run(**vars(a))
