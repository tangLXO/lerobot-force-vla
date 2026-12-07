"""Exercise actual GRU wiring and reject misleading task/source evidence offline."""

import copy
import json

import pytest

from examples.force_teacher.verify_language_owner import audit_rows, parse_instruction, run
from tests.force_control import test_causal_student as causal_tests


@pytest.fixture(autouse=True)
def offline_only(monkeypatch):
    yield from causal_tests.offline_only.__wrapped__(monkeypatch)


@pytest.fixture
def checkpoint(tmp_path):
    return causal_tests.checkpoint.__wrapped__(tmp_path)


@pytest.mark.parametrize("text", ["抓取瓶子", "以 4 N 的目标力抓取并放回瓶子", "以 3 N / 5 N 抓取瓶子"])
def test_parser_rejects_unsupported_or_ambiguous_instruction(text):
    with pytest.raises(ValueError):
        parse_instruction(text)


def test_real_gru_path_and_corrupted_evidence(checkpoint, tmp_path):
    output = tmp_path / "wiring"
    summary = run(checkpoint[0], output)
    assert summary["native_validation"]["valid"]
    assert summary["student_submissions"] == {"3.0": 25, "5.0": 26}
    assert not summary["pi0_numeric_understanding_tested"]
    rows = [
        json.loads(line)
        for line in (output / "stream/control.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    changes = [
        lambda row: row["arm_intent_metadata"].update(task_id="different_task"),
        lambda row: row["arm_intent_metadata"].update(task_revision=99),
        lambda row: row["arm_intent_metadata"].update(target_source="pi0"),
        lambda row: row.update(force_target_effective_N=4),
        lambda row: row["student_observation"]["predecision"].update(force_target_effective_N=4),
        lambda row: row.update(gripper_action_source="teacher"),
        lambda row: row["action_sources"].update({"shoulder_pan.pos": "teleop"}),
        lambda row: row["submitted_action"].pop("wrist_roll.pos"),
        lambda row: row["submitted_action"].update({"gripper.pos": 123}),
        lambda row: row.update(q_candidate_deg=123),
        lambda row: row["per_joint_results"][0].update(status="failed"),
    ]
    for change in changes:
        altered = copy.deepcopy(rows)
        change(next(row for row in altered if row["submitted_action"]))
        with pytest.raises(AssertionError):
            audit_rows(altered, summary["directives"])
