"""Build the B601 force-exposure ledger from the original traces and checkpoint receipts."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit(project, runs, data, gru_protocol, dynamic_report):
    prior = runs / "b601-offline-batch1-20261201/force"
    current = read(project / "outputs/model_development_20261126/teacher_pilot_index.json")
    draws = table(runs / "pi0-b601-release-sampling-20261201/new_training.csv")
    split = {r["run_uid"]: r for r in table(prior / "development_grasps.csv")}
    valid = read(prior / "exposure.json")
    default = read(project / "b601_student_default.json")
    assert sha(project / default["checkpoint"]) == default["sha256"] == valid["sha256"]["nov17_force"]
    histories = {}
    for row in table(prior / "weight_source_episodes.csv"):
        assert sha(Path(row["control_file"])) == row["control_sha256"]
        group = row["stage"] + "/" + row["split"]
        histories.setdefault(group, Counter()).update(json.loads(row["targets_and_slot_counts"]))
    for k, counts in histories.items():
        assert counts == valid["source_window_totals"][k]["valid_history_slots_by_N"]

    episodes = []
    train_draws = Counter(row["run_uid"] for row in draws)
    assert set(train_draws) == {uid for uid, info in split.items() if info["pi0_split"] == "train"}
    for entry in current["episodes"]:
        uid = entry["run_uid"]
        root = data / Path(entry["root"]).relative_to("outputs") / "teacher" / entry["episode_uid"]
        ctrl, frames = root / "control.jsonl", root / "frames.jsonl"
        assert sha(frames) == entry["frames_sha256"] and sha(ctrl) == entry["control_sha256"]
        frame_values = set()
        effective = Counter()
        with ctrl.open(encoding="utf-8") as ctrl_fp:
            control_anchors = {}
            for line in ctrl_fp:
                c = json.loads(line)
                assert c["tick_id"] not in control_anchors
                control_anchors[c["tick_id"]] = c["decision_anchor_ns"]
                if c.get("gripper_action_source") == "teacher" and c["send_status"] == "submitted":
                    effective[float(c["force_target_effective_N"])] += 1
        with frames.open(encoding="utf-8") as frame_fp:
            for line in frame_fp:
                f = json.loads(line)
                assert f["decision_anchor_ns"] == control_anchors.pop(f["control_tick_id"])
                frame_values.add(float(f["force_target_N"]))
        assert set(effective) == frame_values == {entry["target_N"]}
        episodes.append(
            {
                "run_uid": uid,
                "split": split[uid]["pi0_split"],
                "task": entry["task"],
                "object_id": entry["object_id"],
                "frame_targets_N": sorted(frame_values),
                "feedback_targets_N": effective,
                "current_pi0_draws": train_draws[uid],
                "control_sha256": entry["control_sha256"],
                "frames_sha256": entry["frames_sha256"],
            }
        )
    new_student = read(gru_protocol)
    stages = new_student["target_values_valid_history_N"]
    assert stages["base/train"] == [3, 5] and stages["prior_finetune/train"] == [5]
    recent_targets = {value for ep in episodes if ep["current_pi0_draws"] for value in ep["frame_targets_N"]}
    assert set(stages["multicontact/train"]) == recent_targets
    old_dev = [
        {k: r[k] for k in ["directory", "sha256", "targets"]}
        for r in read(dynamic_report)["logs"]
        if "targets" in r
    ]
    prompts_path = runs / "b601-intent-heads-20261201/sentences.csv"
    train_tasks = {ep["task"] for ep in episodes if ep["current_pi0_draws"]}
    prompts = table(prompts_path)
    old_history = {
        float(x)
        for phase in ["run006_initial/train", "nov17_paired_adaptation/train"]
        for x in histories[phase]
    }
    language_eval = sorted({float(row["target_N"]) for row in prompts if row["group"] != "recorded"})
    return {
        "unit": "N",
        "base_pi0_upstream_force_exposure": None,
        "upstream_scope": "No example-level Newton target ledger in the supplied pi0_base checkpoint/card.",
        "pi0_B601_downstream_training_instruction_targets_N": sorted(recent_targets),
        "numeric_head_supervised_instruction_targets_N": sorted(
            {float(row["target_N"]) for row in prompts if row["task"] in train_tasks}
        ),
        "numeric_head_development_challenge_targets_N": language_eval,
        "language_development_prompts_sha256": sha(prompts_path),
        "previous_proposed_numeric_cells": {
            str(value): {
                "old_gru_in_training": value in old_history,
                "new_gru_in_training": value in stages["multicontact/train"],
                "pi0_B601_in_training": value in recent_targets,
                "pi0_upstream_in_training": None,
                "project_development_includes_value": value in recent_targets or value in language_eval,
            }
            for value in (2, 4)
        },
        "previous_student_valid_history_slots_by_N": histories,
        "default_student_weight_sha256": default["sha256"],
        "new_student_valid_history_target_sets_N": stages,
        "new_student_protocol_sha256": sha(gru_protocol),
        "development_legacy_teacher_control_logs": old_dev,
        "physical_pilot_separate_weight_sequence_N": [5, 3, 6, 2, 6],
        "physical_pilot_report_sha256": sha(project / "outputs/force_student_hardware_issue_20261104.md"),
        "development_trials": episodes,
        "formal_sealed_sessions_used": [],
        "excluded_from_target_exposure": ["measured tactile values", "invalid padding"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--gru-protocol", required=True, type=Path)
    parser.add_argument("--dynamic-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit(
        Path(__file__).resolve().parents[2], args.runs, args.data, args.gru_protocol, args.dynamic_report
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
