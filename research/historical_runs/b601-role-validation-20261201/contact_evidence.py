"""Offline sensitivity of contact evidence within a valid grasp attempt. No controller changes."""

import json

from corpus_oracle import HERE, base, load_trials


def first_contact(signals, rule, persistence):
    consecutive = 0
    for frame, (left, right, mean, valid, threshold) in enumerate(signals):
        evidence = mean if rule == "recorded_mean" else min(left, right)
        consecutive = consecutive + 1 if valid and evidence >= threshold else 0
        if consecutive >= persistence:
            return frame
    return None


def evaluate():
    output = {}
    for ann in load_trials():
        _, frames, controls = base.load_recording(ann)
        signals = [
            (
                z["force_left_N"],
                z["force_right_N"],
                z["force_mean_N"],
                z["force_valid"],
                z["contact_force_threshold_N"],
            )
            for z in controls
        ]
        onset = int(ann["teacher_hold_on"])
        t = signals[onset][4]
        assert first_contact(signals, "recorded_mean", 1) == onset
        early = onset - 10
        cases = {"recorded": signals}
        # Identical to the local inputs of a real contact. Its physical source is changed only as a thought experiment.
        copied = signals.copy()
        copied[early : early + 5] = signals[onset : onset + 5]
        cases["real_contact_trace_relabelled_as_wrong_object"] = copied
        for name, values in (
            ("one_finger_one_tick", [(3 * t, 0)]),
            ("two_fingers_one_tick", [(1.5 * t, 1.5 * t)]),
        ):
            changed = signals.copy()
            for i, (left, right) in enumerate(values, early):
                changed[i] = (left, right, (left + right) / 2, True, t)
            cases[name] = changed
        by_case = {}
        for case, values in cases.items():
            by_case[case] = {}
            for rule, persistence in (
                ("recorded_mean", 1),
                ("both_fingers", 1),
                ("recorded_mean", 2),
                ("both_fingers", 2),
            ):
                hit = first_contact(values, rule, persistence)
                by_case[case][f"{rule}_{persistence}"] = {
                    "frame": hit,
                    "ms_relative_to_recorded_contact": (
                        frames[hit]["decision_anchor_ns"]
                        - frames[onset]["decision_anchor_ns"]
                    )
                    / 1e6
                    if hit is not None
                    else None,
                }
        output[ann["run"]] = {
            "split": ann["split"],
            "recorded_contact": onset,
            "threshold_N": t,
            "cases": by_case,
        }
    report = {
        "scope": "One active correct task permit assumed. Ten successful fixed-feedback recordings. Same numerical threshold as original per recording. Requiring two fingers or two successive 50 Hz controller observations is a diagnostic intervention, not an approved rule. Faults are synthetic, not estimated incident rates. Copied trace preserves the force inputs, not trajectory dynamics.",
        "episodes": output,
    }
    (HERE / "contact_evidence.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    for case in next(iter(output.values()))["cases"]:
        for rule in next(iter(output.values()))["cases"][case]:
            deltas = [
                ep["cases"][case][rule]["ms_relative_to_recorded_contact"]
                for ep in output.values()
            ]
            print(
                case,
                rule,
                sum(d is not None and d < 0 for d in deltas),
                min(deltas),
                max(deltas),
            )


if __name__ == "__main__":
    evaluate()
