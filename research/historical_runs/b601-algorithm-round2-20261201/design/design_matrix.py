"""Prepare the proposed collection matrix; optionally instantiate a frozen, seeded run order."""

import argparse
import csv
import itertools
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTROLLERS = ("frozen_gru", "shared_IP", "preselected_IP")
SHARED = "dual_force;per_finger_peak;reset_feedback;joint_route;video_air_support;shadow_intent"
# phase, ID, contact, target, comparison, status, controller, planned independent repeats per controller
CELLS = [
    (
        "train_teacher",
        "T_B3",
        "familiar_bottle",
        3,
        "new_candidate_training",
        "seen_force_only",
        "Teacher_IP",
        "n_B3",
    ),
    (
        "train_teacher",
        "T_B5",
        "familiar_bottle",
        5,
        "new_candidate_training",
        "seen_force_only",
        "Teacher_IP",
        "n_B5",
    ),
    (
        "train_teacher",
        "T_P3",
        "seen_soft_plush",
        3,
        "new_candidate_training",
        "only_if_holdable;seen_force_only",
        "Teacher_IP",
        "n_P3",
    ),
    (
        "train_teacher",
        "T_P5",
        "seen_soft_plush",
        5,
        "new_candidate_training",
        "seen_force_only",
        "Teacher_IP",
        "n_P5",
    ),
    ("dev_tune", "D_B3", "familiar_bottle", 3, "gain_tuning", "dev_only", "IP_candidates", "t_B3"),
    ("dev_tune", "D_B5", "familiar_bottle", 5, "gain_tuning", "dev_only", "IP_candidates", "t_B5"),
    ("dev_tune", "D_P5", "seen_soft_plush", 5, "gain_tuning", "dev_only", "IP_candidates", "t_P5"),
    ("dev_pilot", "V_B3", "familiar_bottle", 3, "variance_route_validation", "dev_only", "three", "v_B3"),
    ("dev_pilot", "V_B5", "familiar_bottle", 5, "variance_route_validation", "dev_only", "three", "v_B5"),
    (
        "dev_pilot",
        "V_P5",
        "seen_soft_plush",
        5,
        "variance_soft_entry_validation",
        "dev_only",
        "three",
        "v_P5",
    ),
    (
        "sealed_numeric",
        "B3",
        "familiar_bottle",
        3,
        "same_object_seen_force",
        "main_feasibility_required",
        "three",
        "r_B3",
    ),
    (
        "sealed_numeric",
        "B4",
        "familiar_bottle",
        4,
        "same_object_interpolation",
        "main_calibration_and_grip_required",
        "three",
        "r_B4",
    ),
    (
        "sealed_numeric",
        "B5",
        "familiar_bottle",
        5,
        "same_object_seen_force;common_force_reference",
        "main_feasibility_required",
        "three",
        "r_B5",
    ),
    (
        "sealed_numeric",
        "P5",
        "seen_soft_plush",
        5,
        "common_force_contact_change;soft_entry",
        "main_feasibility_required",
        "three",
        "r_P5",
    ),
    (
        "sealed_numeric",
        "B2",
        "familiar_bottle",
        2,
        "same_object_low_extrapolation",
        "only_if_calibrated_and_holdable",
        "three",
        "r_B2",
    ),
    (
        "sealed_numeric",
        "P2",
        "seen_soft_plush",
        2,
        "target_and_contact_joint_change;low_force_recovery",
        "only_if_calibrated_and_holdable",
        "three",
        "r_P2",
    ),
    (
        "sealed_numeric",
        "U5",
        "entire_unseen_specimen",
        5,
        "whole_unseen_object_same_force",
        "only_if_eligible_instance",
        "three",
        "r_U5",
    ),
    (
        "dev_intent",
        "D_NEG",
        "familiar_bottle_or_seen_soft_plush",
        "",
        "approach_abort_no_target_contact",
        "only_if_core_captures_lack_negatives",
        "Teacher_annotation",
        "v_neg",
    ),
    (
        "sealed_intent",
        "S_NEG",
        "specified_before_freeze",
        "",
        "approach_abort_no_target_contact",
        "only_for_frozen_intent_claim",
        "shadow_or_separate_task",
        "r_neg",
    ),
    (
        "sealed_language",
        "L",
        "specified_before_freeze",
        "",
        "language_and_complete_transfer",
        "only_after_end_to_end_timing_validation",
        "frozen_brain_and_gru",
        "r_lang_per_task",
    ),
]


def matrix():
    rows = []
    for phase, cell, item, force, question, status, which, count in CELLS:
        for controller in CONTROLLERS if which == "three" else [which]:
            prereq = status
            if cell == "U5" and controller == "preselected_IP":
                prereq += ";known_class_selector_covers_new_instance"
            visibility = "development" if phase.startswith("dev") else "sealed_session"
            if phase == "train_teacher":
                visibility = "train_session"
            annotations = SHARED if force != "" else "dual_video;intent;support;source_times;failure"
            if item == "seen_soft_plush":
                annotations += ";soft_deformation;underforce_recovery"
            rows.append(
                dict(
                    cell=cell,
                    phase=phase,
                    split=visibility,
                    contact=item,
                    target_N=force,
                    controller=controller,
                    comparison=question,
                    condition=prereq,
                    independent_regrasps_per_arm=count if force != "" else "",
                    unit="independent_regrasp" if force != "" else "complete_attempt",
                    complete_attempts_per_arm=count,
                    route="matched_R1" if force != "" else "task_specific",
                    annotations=annotations,
                    new_data_status="planned_only",
                )
            )
    return rows


def write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        w = csv.DictWriter(out, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def make_schedule(session_blocks, seed):
    """session_blocks maps each sealed session to a list of cell IDs, each entry a matched controller block.

    Use 'U5:2' only when the frozen known-class selector cannot be defined, never based on outcomes.
    """
    allowed = {e[1] for e in CELLS if e[0] == "sealed_numeric"}
    rand = random.Random(seed)
    remaining, rows = {}, []
    for session, cells in session_blocks.items():
        if not isinstance(cells, list) or not cells:
            raise ValueError("each session needs a cell list")
        order = list(cells)
        if set(order) - allowed - {"U5:2"}:
            raise ValueError("unknown formal cell")
        rand.shuffle(order)
        for j, cell in enumerate(order):
            controllers = CONTROLLERS if cell != "U5:2" else CONTROLLERS[:2]
            if not remaining.get(cell):
                cycle = list(itertools.permutations(controllers))
                rand.shuffle(cycle)
                remaining[cell] = cycle
            for position, controller in enumerate(remaining[cell].pop()):
                rows.append(
                    dict(
                        session=session,
                        block=j + 1,
                        cell=cell.split(":")[0],
                        within_block=position + 1,
                        controller=controller,
                        planned_attempt=len(rows) + 1,
                    )
                )
    if any("U5" in cs for cs in session_blocks.values()) and any(
        "U5:2" in cs for cs in session_blocks.values()
    ):
        raise ValueError("use one frozen comparator rule across unseen instances in this roster")
    return rows


def verify():
    rows = matrix()
    sealed = [r for r in rows if r["phase"] == "sealed_numeric"]
    assert len(sealed) == 21 and len({(r["cell"], r["controller"]) for r in sealed}) == 21
    for cell in {r["cell"] for r in sealed}:
        assert {r["controller"] for r in sealed if r["cell"] == cell} == set(CONTROLLERS)
    assert all(
        r["target_N"] in (3, 5) for r in rows if r["phase"] in ("dev_tune", "dev_pilot", "train_teacher")
    )
    assert {r["cell"] for r in rows if r["split"] == "train_session"} == {"T_B3", "T_B5", "T_P3", "T_P5"}
    assert all(r["split"] == "sealed_session" for r in rows if r["cell"] == "U5")
    # Synthetic block roster checks ordering only, never becomes a collection quota or a sealed schedule.
    example = {"demo1": ["B5", "P5"] * 3, "demo2": ["B5", "P5"] * 3}
    schedule = make_schedule(example, 17)
    assert schedule == make_schedule(example, 17)
    for c in ("B5", "P5"):
        blocks = {}
        for x in schedule:
            if x["cell"] == c:
                blocks.setdefault((x["session"], x["block"]), []).append(x["controller"])
        assert set(map(tuple, blocks.values())) == set(itertools.permutations(CONTROLLERS))
    assert len(make_schedule({"test": ["U5:2"]}, 1)) == 2
    return dict(
        matrix_rows=len(rows),
        unique_sealed_numeric_cells=7,
        conditional_three_arm_rows=len(sealed),
        repeated_synthetic_blocks_position_orders_checked=12,
        all_permutations_covered=True,
        two_arm_unseen_selector_case_checked=True,
        status="template_checks_only",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--schedule-spec", type=Path, help="frozen session-to-cell roster JSON")
    p.add_argument("--seed", type=int)
    p.add_argument("--output", type=Path, help="new schedule CSV")
    a = p.parse_args()
    receipt = verify()
    if a.schedule_spec or a.seed is not None or a.output:
        if not (a.schedule_spec and a.seed is not None and a.output and not a.output.exists()):
            p.error("provide --schedule-spec --seed --output (a new path) together")
        roster = json.loads(a.schedule_spec.read_text(encoding="utf-8-sig"))
        write_rows(a.output, make_schedule(roster, a.seed))
    else:
        write_rows(HERE / "collection_matrix.csv", matrix())
        (HERE / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
