"""Train-split-only release motion reference, evaluated immediately after an externally correct release."""

import json
from functools import partial
from pathlib import Path

import numpy as np
import torch

from corpus_oracle import HERE, base, load_trials


def learn_stroke(annotations):
    traces = {}
    for a in annotations:
        if a["split"] != "train":
            continue
        meta, _, rows = base.load_recording(a)
        start = int(a["teacher_effective_open"])
        sign = meta["provenance"]["run_config"]["close_sign"]
        measured_commands = [rows[start]["q_prev_sent_deg"]] + [
            r["q_sent_deg"] for r in rows[start:]
        ]
        open_travel = -sign * (np.array(measured_commands) - measured_commands[0])
        increments = np.diff(open_travel)
        pauses = np.flatnonzero(increments <= 1e-6)
        count = int(pauses[0]) if len(pauses) else len(increments)
        traces[a["run"]] = open_travel[1 : 1 + count]
    assert len(traces) == 8
    shared = min(len(x) for x in traces.values())
    assert shared > 0
    median = np.median(np.stack([x[:shared] for x in traces.values()]), axis=0)
    return median, {uid: len(x) for uid, x in traces.items()}


def evaluate():
    torch.set_num_threads(1)
    annotations = load_trials()
    stroke, lengths = learn_stroke(annotations)
    net = base.load_inference(
        Path(base.REPO) / "models/force_student/force_feedback_20261117/force.pt",
        history_contract=base.CONTRACT,
    )
    assert net.identity["sha256"] == base.SHA
    output = {
        "definition": "Eight train episodes only. Measure relative travel vs own last accepted target from each Teacher release, stop at first non-opening commanded step. Use the median travel by step only for the prefix present in all eight. Feed after an oracle release by anchoring to last own software submission. Prefix ends the assessment; no end-of-release or post-stroke behavior specified. No force or jaw measurement simulated.",
        "train_initial_stroke_lengths": lengths,
        "common_stroke_travel_deg": stroke.tolist(),
        "held": {},
    }
    for a in annotations:
        if a["split"] != "held_out":
            continue
        meta, _, controls = base.load_recording(a)
        sign = meta["provenance"]["run_config"]["close_sign"]
        exit_at = int(a["teacher_effective_open"])
        stop = exit_at + len(stroke)
        controls = controls[:stop]
        truth = np.asarray([r["phase_after"] == "FORCE_TRACK" for r in controls])[
            :, None
        ]
        with np.load(base.PREVIOUS / f"joint_{a['run']}.npz") as original:
            goals = original["current"][:stop].astype("float64")

        replay = partial(
            base.candidate,
            meta,
            controls,
            a,
            modes=truth,
            source=np.arange(stop),
            entry="requested",
            schedule="new_observation",
            strict=False,
            model=net,
        )

        before = replay(goals)
        anchor = before[exit_at]["previous_own_q"]
        counterfactual = goals.copy()
        counterfactual[exit_at:, 6] = anchor - sign * stroke
        after = replay(counterfactual)
        assert all(
            (x["wire_q"], x["after"]) == (y["wire_q"], y["after"])
            for x, y in zip(before[:exit_at], after[:exit_at], strict=True)
        )
        result = {}
        teacher_anchor = controls[exit_at]["q_prev_sent_deg"]
        demo = [
            -sign * (r["q_sent_deg"] - teacher_anchor) for r in controls[exit_at:stop]
        ]
        for name, rows in (
            ("A_learned_follow", before),
            ("train_only_reference", after),
        ):
            segment = rows[exit_at:stop]
            assert all(
                r["before"] != base.HOLD or r["after"] == base.EXIT for r in segment
            )
            assert all(r["arm_forwarded"] and not r["fault"] for r in segment)
            assert all(
                r["arm_targets_deg"] == before[r["frame"]]["arm_targets_deg"]
                for r in segment
            )
            travel = [-sign * (r["wire_q"] - anchor) for r in segment]
            measured = [-sign * (r["wire_q"] - r["measured_gripper"]) for r in segment]
            result[name] = {
                "software_travel_from_hold_deg": travel,
                "software_open_relative_to_recorded_measured_deg": measured,
                "relative_travel_mae_vs_demo_deg": float(
                    np.mean(np.abs(np.asarray(travel) - demo))
                ),
                "faults_in_prefix": 0,
                "open_direction_steps": sum(
                    r["delta_close_deg"] < -1e-7 for r in segment
                ),
                "first_command_more_open_than_recorded_measurement": next(
                    (
                        r["frame"]
                        for r, d in zip(segment, measured, strict=True)
                        if d > 1e-7
                    ),
                    None,
                ),
            }
        output["held"][a["run"]] = result
        print(
            a["run"],
            "ticks",
            len(stroke),
            [
                (
                    name,
                    round(x["software_travel_from_hold_deg"][-1], 3),
                    x["open_direction_steps"],
                    x["first_command_more_open_than_recorded_measurement"],
                )
                for name, x in result.items()
            ],
        )
        result["recorded_teacher_travel_deg"] = demo
    (HERE / "release_stroke.json").write_text(
        json.dumps(output, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    evaluate()
