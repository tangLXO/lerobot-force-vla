"""Factor recorded gripper commands and task labels from learning in 10 single-grasp, fixed-feedback trials."""

import csv
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
sys.path.insert(0, str(RUNS / "b601-offline-batch1-20261201" / "handoff"))
import replay as base

NAMES = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_yaw.pos",
    "wrist_roll.pos",
    "gripper.pos",
]


def load_trials():
    path = RUNS / "pi0-b601-history-learning-20261201" / "annotations.csv"
    assert (
        base.digest(path)
        == "ecf4a62eb05e62884c139f06d5fb5abb9bd77acae8a617b036bf1edd7fa5b994"
    )
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def stats(rows, controls, ann, goals, sign):
    n = len(rows)
    c, r = int(ann["teacher_hold_on"]), int(ann["teacher_effective_open"])
    a, b = int(ann["air_start"]), int(ann["air_stop_exclusive"])

    def first(pred):
        return next((z["frame"] for z in rows if pred(z)), None)

    reset = first(lambda z: z["action_source"] == "local_reset" and z["arm_forwarded"])
    gru = first(lambda z: z["action_source"] == "frozen_GRU" and z["arm_forwarded"])
    exit_frame = first(lambda z: z["before"] == base.HOLD and z["after"] == base.EXIT)
    fault = first(lambda z: bool(z["fault"]))
    for i, z in enumerate(rows):
        if z["arm_forwarded"]:
            np.testing.assert_array_equal(
                json.loads(z["arm_targets_deg"]), goals[i, :6]
            )
    open_frame = cross_frame = measured_cross = None
    if exit_frame is not None:
        pre = rows[exit_frame]["previous_own_q"]
        open_frame = first(
            lambda z: (
                z["frame"] >= exit_frame
                and z["delta_close_deg"] is not None
                and z["delta_close_deg"] < -1e-7
            )
        )
        cross_frame = first(
            lambda z: (
                z["frame"] >= exit_frame
                and z["wire_q"] is not None
                and sign * (z["wire_q"] - pre) < -1e-7
            )
        )
        measured_cross = first(
            lambda z: (
                z["frame"] >= exit_frame
                and z["wire_q"] is not None
                and sign * (z["wire_q"] - z["measured_gripper"]) < -1e-7
            )
        )
    return {
        "contact": c,
        "teacher_exit": r,
        "confirmed_air": [a, b],
        "reset": reset,
        "first_GRU": gru,
        "first_exit": exit_frame,
        "first_opening_step": open_frame,
        "first_past_last_hold_target": cross_frame,
        "first_target_more_open_than_measured": measured_cross,
        "exit_step_deg_signed_close": rows[exit_frame]["delta_close_deg"]
        if exit_frame is not None
        else None,
        "candidate_minus_recorded_previous_at_exit_deg": rows[r]["previous_own_q"]
        - controls[r]["q_prev_sent_deg"]
        if rows[r]["arm_forwarded"]
        else None,
        "air_under_gru": sum(
            z["arm_forwarded"] and z["action_source"] == "frozen_GRU" for z in rows[a:b]
        ),
        "full_submissions": sum(z["arm_forwarded"] for z in rows),
        "nframes": n,
        "fault": rows[fault]["fault"] if fault is not None else None,
    }


def run():
    torch.set_num_threads(1)
    weights = Path(base.REPO) / "models/force_student/force_feedback_20261117/force.pt"
    assert base.digest(weights) == base.SHA
    network = base.load_inference(weights, history_contract=base.CONTRACT)
    result = {}
    signals = []
    for label in load_trials():
        meta, frames, controls = base.load_recording(label)
        n = len(frames)
        ann = dict(label)
        if not ann["stable_start"]:
            # Legacy runner uses this field only for scoring. Use a sentinel, and never infer support from it.
            ann["stable_start"] = n
        sign = meta["provenance"]["run_config"]["close_sign"]
        goals = np.asarray(
            [[z["submitted_action"][k] for k in NAMES] for z in controls]
        )
        truth = np.array([z["phase_after"] == "FORCE_TRACK" for z in controls])
        idx = np.arange(n)
        reset = int(ann["teacher_hold_on"])
        exit_at = int(ann["teacher_effective_open"])
        np.testing.assert_array_equal(truth, (idx >= reset) & (idx < exit_at))
        oracle = truth[:, None]

        replay = partial(
            base.candidate,
            meta,
            controls,
            ann,
            modes=oracle,
            source=idx,
            entry="requested",
            schedule="new_observation",
            strict=False,
            model=network,
        )

        first_rows = replay(goals)
        evidence = {"recorded_absolute": stats(first_rows, controls, ann, goals, sign)}
        # Leave every joint before exit alone; only change the origin used to express the demo's
        # post-exit travel. This diagnoses starting-reference mismatch under fixed feedback.
        rq = goals.copy()
        offset = (
            first_rows[exit_at]["previous_own_q"] - controls[exit_at]["q_prev_sent_deg"]
        )
        rq[exit_at:, 6] += offset
        relative = replay(rq)
        evidence["recorded_travel_from_own_hold"] = stats(
            relative, controls, ann, rq, sign
        )
        # Test arm/gripper independence, deliberately alternating opposite goals only during HOLD.
        # These requests must never reach motor code. Rehearsal is in memory only.
        poison = goals.copy()
        poison[truth, 6] = np.where(idx[truth] % 2 == 0, -269.0, -1.0)
        alternate = replay(poison)
        evidence["hold_angle_intervention"] = {
            "ticks": int(truth.sum()),
            "different_goals": int(
                np.count_nonzero(goals[truth, 6] != poison[truth, 6])
            ),
        }
        for x, y in zip(first_rows, alternate, strict=True):
            for k in (
                "before",
                "after",
                "arm_forwarded",
                "wire_q",
                "action_source",
                "arm_targets_deg",
                "fault",
            ):
                assert x[k] == y[k], (ann["run"], x["frame"], k)
        for nm, rows in (
            ("recorded_absolute", first_rows),
            ("recorded_travel_from_own_hold", relative),
        ):
            for z in rows[max(0, exit_at - 2) : exit_at + 31]:
                signals.append(
                    {
                        k: z[k]
                        for k in (
                            "frame",
                            "record_anchor_ns",
                            "before",
                            "after",
                            "action_source",
                            "measured_gripper",
                            "previous_own_q",
                            "neural_q7",
                            "wire_q",
                            "delta_close_deg",
                            "fault",
                        )
                    }
                    | {"run": ann["run"], "variant": nm}
                )
        result[ann["run"]] = {
            "split": ann["split"],
            "force_target_N": meta["provenance"]["run_config"]["teacher"][
                "force_target_N"
            ],
            **evidence,
        }
        print(
            ann["run"],
            [
                (
                    k,
                    v["first_exit"],
                    v["first_opening_step"],
                    v["exit_step_deg_signed_close"],
                    v["fault"],
                )
                for k, v in evidence.items()
                if "first_exit" in v
            ],
            flush=True,
        )
    report = {
        "method": "positive control only. Oracle per-current-tick state, demonstrated 6 targets + recorded absolute submitted seventh target. Native local GRU recurses own previous successful software target, actual Safety and FORCE_POS wire conversion; exogenous recorded proprioception/force. Rebased post-exit goal is diagnostic, never used by a trained model. No transport or device.",
        "student_sha": base.SHA,
        "episodes": result,
    }
    (HERE / "corpus_oracle.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    with (HERE / "corpus_opening.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, list(signals[0]))
        w.writeheader()
        w.writerows(signals)


if __name__ == "__main__":
    run()
