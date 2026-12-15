"""Read the historical mixed-transition bottle recordings. Never promote them to new Teacher trials."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from fv04_bench import ROOT
from fv04_data import checked_cache
from fv04_recordings import read_episode, recording_identity

from lerobot.force_student.fv04 import features
from lerobot.force_student.fv04_online import WINDOW_NS, History, successful_write
from lerobot.force_student.pilot_data import sha256_file

# Git mirror of the code *content* at capture. The then dirty working copy had an earlier HEAD.
MIRROR = "f0d7bdb724a92884cc7a2b33973aecd25eef440e"
RUNS = {3: "87c39161-3ad2-4e96-b8d5-ae7a28cb9582", 5: "82fb8e0b-0e23-4291-a4f3-719b880d9f48"}


def verify_tree(code):
    if len(code) != 112:
        raise ValueError("Unexpected source set")
    prefix = MIRROR + ":src/lerobot/"
    data = subprocess.run(
        ["git", "cat-file", "--batch"],
        cwd=ROOT,
        env=os.environ.copy(),
        check=True,
        capture_output=True,
        input="".join(prefix + key + "\n" for key in code).encode(),
    ).stdout
    for name, sha in code.items():
        header, rest = data.split(b"\n", 1)
        _, kind, size = header.split()
        n = int(size)
        blob, data = rest[:n], rest[n + 1 :]
        if kind != b"blob" or sha not in {
            hashlib.sha256(b).hexdigest() for b in (blob, blob.replace(b"\n", b"\r\n"))
        }:
            raise ValueError("Unknown historical code " + name)


def valid_feedback(v, previous, goal):
    """Recompute the Teacher and compare to previous *transmitted* q, preserving wire rounding."""
    if not (
        v["mode"] == "TEACHER"
        and v["candidate_source"] == v["controller_id"] == "force_teacher_ip"
        and v["controller_algorithm"] == "ip"
        and v["arm_filtered_keys"] == ["gripper.pos"]
        and v["teacher_active"] is True
        and v["label_valid"] is True
        and v["action_label_valid"] is True
        and v["phase_at_tick_start"] == v["phase_before"] == v["phase"] == v["phase_after"] == "FORCE_TRACK"
        and v["capture_stage"] == "force_control"
        and not v["phase_changed"]
        and not v["mode_transition"]
        and not v["hybrid_transition"]
        and not v["transition"]
        and not v["clip_flags"]
        and v["force_target_effective_N"] == v["force_target_requested_N"] == goal
        and v["contact_estimate_valid"]
        and v["force_metric"] == "mean_normal"
        and not v["safety_override"]
        and v["close_sign"] == 1
        and v["delta_contact_deg"] == 0.0
        and v["parameter_update"] is None
        and v["prev_successful_tick_id"] == previous["tick_id"] == v["tick_id"] - 1
        and v["q_prev_sent_deg"] == previous["q_sent_deg"]
        and successful_write(v) is not None
    ):
        raise ValueError("Cannot attribute historical action to unmodified Teacher")
    error = goal - v["force_mean_N"]
    i = 12.0 * v["dt_control_s"] * error if abs(error) > 0.03 else 0.0
    p = -2.5 * (v["force_mean_N"] - previous["force_mean_N"])
    delta = v["q_sent_deg"] - v["q_prev_sent_deg"]
    checks = [
        (v["delta_i_deg"], i),
        (v["delta_p_deg"], p),
        (v["delta_raw_deg"], p + i),
        (v["q_candidate_deg"], v["q_prev_sent_deg"] + p + i),
        (v["q_candidate_deg"], v["q_after_safety_deg"]),
        (delta, v["u_label_deg_s"] * v["dt_control_s"]),
        (delta, v["delta_final_deg"]),
    ]
    if any(not math.isclose(a, b, abs_tol=1e-9, rel_tol=0) for a, b in checks) or abs(delta - i - p) > 2e-5:
        raise ValueError("I-P components or sent label mismatch")
    return delta


def encode(controls, events, record):
    x, labels = [], []
    hist = History()
    clock = np.asarray([v[1] for v in events], dtype=np.int64)
    goal = record["target_N"]
    entry = None
    n = 0
    aligned = False
    previous = None
    for v in controls:
        t = v["decision_anchor_ns"]
        if (
            v["run_uid"] != record["run_uid"]
            or v["force_target_effective_N"] != goal
            or v["force_target_requested_N"] != goal
            or v["target_version"] != 0
            or v["close_sign"] != 1
            or v["contact_force_threshold_N"] != 0.5
            or successful_write(v) is None
            or (previous is not None and previous["send_end_ns"] > t)
        ):
            raise ValueError("Contaminated trajectory")
        if v["phase"] == "FOLLOW_WAIT_CLEAR":
            if v["label_valid"] or v["teacher_active"]:
                raise ValueError("Feedback at release")
            hist = History()
            aligned = False
            previous = v
            continue
        hist.observe(v)
        if v["capture_stage"] == "contact_transition":
            if (
                v["transition"] != "FOLLOW->FORCE_TRACK"
                or v["label_valid"]
                or not v["teacher_active"]
                or v["delta_contact_deg"] == 0
                or v["phase"] != "FORCE_TRACK"
                or aligned
            ):
                raise ValueError("Incorrect historical contact boundary")
            # Mixed correction, including I and P. Part of the actual history, never a training label.
            entry = successful_write(v)
            n += 1
            aligned = True
            since = None
            built = False
        elif v["capture_stage"] == "force_control":
            if not aligned or previous is None:
                raise ValueError("No preceding mixed transition")
            delta = valid_feedback(v, previous, goal)
            left, right = clock.searchsorted([t - WINDOW_NS, t], side="right")
            batch = hist.batch(v, events[left:right])
            row = features(batch)[0]
            x.append(row)
            err = v["force_mean_N"] - goal
            # Label bins are descriptive, never a field safety threshold.
            if abs(err) <= 0.25:
                since = t if since is None else since
                built |= t - since >= 400_000_000
            else:
                since = None
            contact = v["contact_estimate"] == "contact"
            if contact != (v["force_mean_N"] >= 0.5):
                raise ValueError("Old contact indicator changed")
            phase = (
                "loading"
                if not built
                else (
                    "stable_hold"
                    if since is not None
                    else ("underforce_recovery" if err < 0 else "overforce_correction")
                )
            )
            if not contact:
                phase = "no_contact"
            labels.append(
                {
                    **record,
                    "tick_id": v["tick_id"],
                    "segment": n,
                    "phase": phase,
                    "first": previous["capture_stage"] == "contact_transition",
                    "entry_write_in_history": t - WINDOW_NS < entry <= t,
                    "delta_deg": delta,
                    "wire_rounding_deg": delta - v["delta_raw_deg"],
                    "contact": contact,
                    "anchor_ns": t,
                    "write_ns": successful_write(v),
                    "measured_deg": v["q_measured_deg"],
                    "q_sent_raw_deg": v["q_sent_deg"],
                    "q_prev_raw_deg": v["q_prev_sent_deg"],
                    "close_sign": 1,
                }
            )
        elif v["label_valid"] or v["teacher_active"] or aligned or v["phase"] != "FOLLOW":
            raise ValueError("Unclassified Teacher evidence")
        hist.commit(v)
        previous = v
    if aligned or n == 0 or sum(x["first"] for x in labels) != n:
        raise ValueError("Incomplete feedback segments")
    return np.stack(x), pd.DataFrame(labels), n


def prepare(desktop, out):
    segments = []
    arrays = []
    tables = []
    code = None
    for goal, owner in RUNS.items():
        root = desktop / "outputs" / f"teacher_bottle_grasp_{goal}n_home_20261103"
        for path in sorted((root / "meta/teacher_episodes").glob("*.json")):
            m = json.loads(path.read_bytes())
            s = m["provenance"]["source"]["files_sha256"]
            if code is None:
                verify_tree(s)
                code = s
            if s != code:
                raise ValueError("Changed historical software")
            i = m["episode_index"]
            fields = {
                "run_uid": owner,
                "episode_uid": path.stem,
                "object_id": "bottle",
                "target_N": goal,
                "episode_index": i,
                "selection_uid": path.stem,
                "split": "train" if i in (0, 1) else "dev",
                "control_sha256": m["files"]["control"]["sha256"],
            }
            recording_identity(m, fields)
            original = m["provenance"]["run_config"]
            teacher = original["teacher"]
            if (
                teacher["force_target_N"] != goal
                or teacher["kp_deg_per_N"] != 2.5
                or teacher["ki_deg_per_N_s"] != 12.0
                or teacher["integral_deadband_N"] != 0.03
                or teacher["controller_type"] != "ip"
                or original["close_sign"] != 1
                or original["dry_run"]
                or m["task_result"] != "success"
            ):
                raise ValueError("Wrong data source")
            controls, events, proof = read_episode(root, fields)
            a, d, n = encode(controls, events, fields)
            arrays.append(a)
            tables.append(d)
            segments.append(
                {
                    **fields,
                    **proof,
                    "labels": len(d),
                    "feedback_segments": n,
                    "manifest_sha256": sha256_file(path),
                    "frames_sha256": m["files"]["frames"]["sha256"],
                    "no_contact": int((~d.contact).sum()),
                    "entry_in_window": int(d.entry_write_in_history.sum()),
                    "max_wire_difference": float(d.wire_rounding_deg.abs().max()),
                }
            )
            print(goal, i, len(controls), n, len(d), flush=True)
    combined = pd.concat(tables, ignore_index=True)
    if len(combined) != 9584 or sum(x["feedback_segments"] for x in segments) != 32 or len(segments) != 6:
        raise ValueError("Lost historical evidence")
    checked_cache(
        out,
        np.concatenate(arrays),
        combined,
        {
            "source": "archive",
            "runs": segments,
            "source_count": len(code),
            "mirror": MIRROR,
            "selection_unit": "episode_uid",
            "split": "chronological_within_session",
            "teacher": "legacy mixed-entry IP, feedback only",
        },
    )
    pd.DataFrame(segments).to_csv(out / "episodes.csv", index=False)
    combined.groupby(["run_uid", "episode_uid", "target_N", "split", "segment"], as_index=False).agg(
        n=("tick_id", "size"),
        first_tick=("tick_id", "min"),
        last_tick=("tick_id", "max"),
        start=("anchor_ns", "min"),
        end=("write_ns", "max"),
        entry=("entry_write_in_history", "sum"),
        positive=("delta_deg", lambda x: int((x > 0).sum())),
        negative=("delta_deg", lambda x: int((x < 0).sum())),
        contact=("contact", "sum"),
    ).to_csv(out / "segments.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/fv04/data/archive")
    args = parser.parse_args()
    prepare(args.recordings, args.out)
