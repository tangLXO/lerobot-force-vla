"""Check the provenance and counterexamples in this pack, without touching an input recording."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

FOLDER = Path(__file__).resolve().parent
ROOT = FOLDER.parents[3]
sys.path.insert(0, str(ROOT / "examples/force_teacher"))
from first_round_semantics import digest, join_physical, read


def check():
    rows = read(FOLDER / "decisions.json")
    table = {(r["id"], r["method"]): r for r in rows}
    methods = ("B1_rule", "B3_frozen_pointer")
    for key, method in table:
        r = table[key, method]
        assert (
            r["shared_input_sha256"] == table[key, methods[methods.index(method) - 1]]["shared_input_sha256"]
        )
        assert all(
            r[k] is None
            for k in ("physical_control_pass", "complete_task_pass", "measured_force_n", "holding_outcome")
        )
        assert r["software_owner"].get("software_submitted") in (None, False)
    for method in methods:
        original = table["dual_position0_number0_0", method]
        number = table["dual_position0_number1_0", method]
        swapped = table["dual_position1_number0_0", method]
        assert original["track"] == number["track"] and original["active_n"] != number["active_n"]
        assert original["slot"] == swapped["slot"] and original["track"]["id"] != swapped["track"]["id"]
        assert original["software_owner"]["route"] != swapped["software_owner"]["route"]
        early, late = (table[f"same_grasp_{which}_2", method] for which in ("early", "late"))
        assert early["phase"] == "hold" and late["phase"] == "grasp"
    seq = read(FOLDER / "continuous_owner.json")
    rule, neural = (seq["methods"][m] for m in methods)
    (change,) = [r for r in rule["rows"] if r["receipt"].get("revision") == "target_updated"]
    assert (
        change["receipt"]["previous_commands_preserved"]
        and change["receipt"]["superseded_packet"]["intent"] == "wrong_attempt"
    )
    assert {
        r["consumed_feedback_target_n"] for r in rule["rows"] if r["consumed_feedback_target_n"] is not None
    } == {5}
    assert {
        r["consumed_feedback_target_n"] for r in neural["rows"] if r["consumed_feedback_target_n"] is not None
    } == {3}
    assert all(run["fault"] == "task_condition_expired" for run in (rule, neural))

    # A pre-window abort stays in the physical task denominator. A replay cannot fill it with force.
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        physical = root / "physical.json"
        key = root / "key.json"
        live = root / "live.json"
        sample = rows[0]
        plan = {
            "aborted": {
                "first": {**sample["score_key"], "grasp_group": "first"},
                "_task_kind": "transfer",
            }
        }
        ledger = {
            "schema": "b601.executed_language_events/1",
            "attempts": [
                {
                    "attempt_id": "aborted",
                    "method": "B1_rule",
                    "execution": "shared_planner",
                    "status": "aborted",
                    "instruction": sample["instruction"],
                    "events": [],
                    "observed_outcome": None,
                }
            ],
        }
        key.write_text(json.dumps(plan))
        live.write_text(json.dumps(ledger))
        physical.write_text(json.dumps({"schema": "b601.first_round_physical/1", "attempts": []}))
        join_physical(live, key, physical, root)
        (aborted,) = read(root / "joined_physical.json")["attempts"]
        assert aborted["complete_task_pass"] is False and aborted["semantic_correct"] is None
        event = {
            "id": "first",
            "run_uid": "case",
            "trace_manifest_sha256": "fixture",
            "raw_prediction": sample,
            "owner_packet": sample["software_owner"]["packet"],
            "source_ns": sample["observation"]["source_ns"],
            "window_index": 0,
        }
        ledger["attempts"][0]["events"] = [event]
        live.write_text(json.dumps(ledger))
        physical.write_text(
            json.dumps(
                {
                    "schema": "b601.first_round_physical/1",
                    "attempts": [
                        {"run_uid": "case", "backend": "mock", "source_files": {"manifest_sha256": "fixture"}}
                    ],
                }
            )
        )
        try:
            join_physical(live, key, physical, root)
        except ValueError as err:
            assert "identity or trace fingerprint" in str(err)
        else:
            raise AssertionError("Mock comparison admitted into physical denominator")
    return {
        "same_information_event_pairs": len(rows) // 2,
        "continuous_methods": 2,
        "stale_packet_refused": True,
        "abort_retained": True,
        "mock_join_rejected": True,
        "decisions_sha256": digest(FOLDER / "decisions.json"),
    }


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
