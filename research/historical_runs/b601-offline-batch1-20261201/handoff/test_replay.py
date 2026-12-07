"""Checks for this offline receipt. Run replay.py before pytest."""

import csv
import json
from collections import defaultdict
from dataclasses import replace

import numpy as np
import pytest

from replay import EXIT, FOLLOW, HERE, HOLD, PREVIOUS, Inbox, Request, choose_phase


@pytest.mark.parametrize(
    ("bad", "now", "expected"),
    [
        (dict(source_ns=10), 211, "expired"),
        (dict(source_ns=212), 211, "future"),
        (dict(grasp="previous"), 110, "wrong_grasp_or_epoch"),
        (dict(epoch=8), 110, "wrong_grasp_or_epoch"),
    ],
)
def test_bad_requests_do_not_change_identity_or_watermark(bad, now, expected):
    box = Inbox("this", 9)
    hold = Request("this", 9, 5, 2, 100, True)
    assert box.admit(replace(hold, **bad), now, 200) == expected
    assert box.last is None
    assert box.admit(hold, 110, 200) == "new"


def test_queue_origin_age_and_one_shot():
    box = Inbox("one", 1)
    h = Request("one", 1, 50, 0, 1_000, True)
    assert box.admit(h, 1_010, 200) == "new"
    assert box.admit(h, 1_015, 200) == "duplicate"
    assert box.admit(replace(h, slot=1), 1_200, 200) == "new"  # inclusive boundary
    assert box.admit(h, 1_200, 200) == "out_of_order"
    assert box.admit(replace(h, slot=2), 1_201, 200) == "expired"


def test_two_input_entry_and_single_grasp_exit():
    assert choose_phase(FOLLOW, False, True, False, False) == FOLLOW
    assert choose_phase(FOLLOW, True, None, False, False) == FOLLOW
    assert choose_phase(FOLLOW, True, False, False, False) == FOLLOW
    assert choose_phase(FOLLOW, True, True, False, False) == HOLD
    assert choose_phase(FOLLOW, True, None, False, True) == HOLD
    assert choose_phase(HOLD, True, False, False, True) == HOLD
    assert choose_phase(HOLD, True, None, True, False) == HOLD
    assert choose_phase(HOLD, True, False, True, False) == EXIT
    assert choose_phase(EXIT, True, True, False, True) == EXIT


@pytest.fixture(scope="module")
def groups():
    d = defaultdict(list)
    with (HERE / "frames.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            d[(row["run"], row["entry"], row["mode_schedule"], row["ttl"])].append(row)
    return d


def test_every_hypothetical_submission_advances_own_target_only(groups):
    assert len(groups) == 16
    for (run, entry, schedule, ttl), rows in groups.items():
        with np.load(PREVIOUS / f"joint_{run}.npz") as archive:
            goals = archive["current"]
        last = rows[0]["previous_own_q"]
        fault = False
        for i, r in enumerate(rows):
            assert r["previous_own_q"] == last
            fault = fault or bool(r["fault"])
            if fault:
                assert r["wire_q"] == r["arm_targets_deg"] == "" and r["arm_forwarded"] == "False"
                continue
            assert r["wire_q"] != "" and int(r["frame"]) == i
            np.testing.assert_array_equal(json.loads(r["arm_targets_deg"]), goals[i, :6])
            last = r["wire_q"]
            if r["action_source"] == "local_reset":
                assert r["before"] == "FOLLOW" and r["after"] == "FORCE_TRACK"
                assert float(r["raw_candidate_q"]) == min(
                    float(r["previous_own_q"]), float(r["measured_gripper"])
                )
                if i + 1 < len(rows):
                    assert rows[i + 1]["action_source"] == "frozen_GRU"
            if r["action_source"] == "frozen_GRU":
                assert r["history_sha256"] and 1 <= int(r["history_count"]) <= 20
                assert r["before"] == r["after"] == "FORCE_TRACK"


def test_reproduction_and_positive_negative_edges(groups):
    result = json.loads((HERE / "summary.json").read_text(encoding="utf8"))
    bottle, plush = result["episodes"].values()
    assert [e["old_angle_gate_exits"][0] for e in (bottle, plush)] == [550, 452]
    for e in (bottle, plush):
        assert e["recorded_teacher"]["teacher_target_max_error_deg"] == 0
        assert e["wire_reconstruction_max_error_deg"] < 1e-10
    b, p = bottle["variants"], plush["variants"]
    assert b["jointly_requested/new_observation/ideal"]["first_open"] == 672
    assert b["jointly_requested/new_observation/ideal"]["exit"] == 660
    assert p["jointly_requested/new_observation/ideal"]["fault"] == "command_tracking_error@479"
    assert p["local_contact/new_observation/ideal"]["first_open"] == 690
    for e, early, air in ((b, 476, 85), (p, 512, 65)):
        assert e["local_contact/queued_50/ideal"]["exit"] == early
        assert e["local_contact/new_observation/ideal"]["air_hold_frames"] == air
        for v in (v for k, v in e.items() if k.endswith("ttl200")):
            assert v["fault"] == "arm_intent_expired@10"
            assert v["usable_gripper_and_arm_frames"] == 10
        for v in (v for k, v in e.items() if k.endswith("/ideal")):
            assert sum(v["early_follow_dispositions"].values()) == v["early_follow_levels"]
