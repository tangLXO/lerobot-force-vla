"""No-device factorial replay of independent task events, task-scoped preauthorization, and gripper actions."""

import csv
import json
import sys
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
BATCH = RUNS / "b601-offline-batch1-20261201/handoff"
ROUND2 = RUNS / "b601-algorithm-round2-20261201"
ABC = RUNS / "pi0-b601-history-concat-20261201"
sys.path.insert(0, str(BATCH))
import replay as engine
from replay_execution import read_json


@dataclass(frozen=True)
class Attempt:
    task: str
    revision: int
    attempt: str
    epoch: int
    expected_object: str


@dataclass(frozen=True)
class Event:
    identity: Attempt
    seq: int
    source: int
    kind: str


class GrantGate:
    """Shadow contract. A phase permit may span the same approach; contact alone cannot identify the object."""

    def __init__(self, identity, lease_ns=None):
        self.identity = identity
        self.lease_ns = lease_ns
        self.pending = None
        self.highwater = -1
        self.source_highwater = -1
        self.phase = "approach"
        self.contact_stamp = None

    def accept(self, e, received, *, source_live=True):
        if self.phase in {"inactive", "released", "fault"}:
            return "closed"
        if e.identity != self.identity:
            return "identity"
        if not source_live or e.source > received or e.source < self.source_highwater:
            return "bad_source"
        if e.seq <= self.highwater:
            return "old_sequence"
        if self.lease_ns is not None and received - e.source > self.lease_ns:
            return "lease_expired"
        if e.kind not in {"grant", "cancel", "release"}:
            return "unknown"
        if self.phase == "approach" and e.kind in {"grant", "cancel"}:
            self.pending = (e, received) if e.kind == "grant" else None
        elif self.phase == "hold" and e.kind == "release":
            if e.source <= self.contact_stamp:
                return "prior_to_contact"
            self.phase = "released"
        else:
            return "wrong_phase"
        self.highwater, self.source_highwater = e.seq, e.source
        return e.kind

    def propose_entry(self, now, contact_valid, *, first_contact, observed_object=None):
        if self.phase != "approach" or not contact_valid or self.pending is None:
            return False
        e, received = self.pending
        if (
            observed_object is not None
            and observed_object != self.identity.expected_object
        ):
            return False
        return (
            received < first_contact
            and e.source < first_contact
            and (self.lease_ns is None or now - e.source <= self.lease_ns)
        )

    def submit_reset(self, now, success):
        self.pending = None
        self.contact_stamp = now
        self.phase = "hold" if success else "fault"

    def invalidate(self):
        self.pending = None
        self.phase = "inactive"


def check_identity():
    original = Attempt("t1", 1, "attempt1", 2, "bottle")
    positive = Event(original, 0, 0, "grant")
    checks = {}

    def case(label, okay):
        assert okay, label
        checks[label] = True

    for field, other in (
        ("task", "another"),
        ("revision", 2),
        ("attempt", "attempt2"),
        ("epoch", 3),
        ("expected_object", "toy"),
    ):
        gate = GrantGate(original)
        match = gate.accept(
            replace(positive, identity=replace(original, **{field: other})), 0
        )
        case(
            "reject_wrong_" + field,
            match == "identity"
            and not gate.propose_entry(100, True, first_contact=100),
        )
    for reason in (
        "link_lost",
        "task_cancelled",
        "approach_aborted",
        "attempt_superseded",
    ):
        gate = GrantGate(original)
        assert gate.accept(positive, 0) == "grant"
        gate.invalidate()
        case(
            "invalidation_" + reason,
            not gate.propose_entry(100, True, first_contact=100)
            and gate.accept(replace(positive, seq=1), 100) == "closed",
        )
    gate = GrantGate(original)
    case("reject_future", gate.accept(replace(positive, source=1), 0) == "bad_source")
    case(
        "reject_stale_source_indication",
        gate.accept(positive, 0, source_live=False) == "bad_source",
    )
    assert gate.accept(positive, 0) == "grant"
    case("no_contact_no_takeover", not gate.propose_entry(10, False, first_contact=10))
    case(
        "known_wrong_object_rejected",
        not gate.propose_entry(10, True, first_contact=10, observed_object="desk"),
    )
    case(
        "unknown_wrong_object_indistinguishable",
        gate.propose_entry(10, True, first_contact=10),
    )
    case(
        "future_release_before_contact",
        gate.accept(replace(positive, seq=1, kind="release", source=1), 1)
        == "wrong_phase",
    )
    case(
        "cancel_grant",
        gate.accept(replace(positive, seq=2, kind="cancel", source=3), 3) == "cancel",
    )
    case(
        "duplicate_or_reordered_after_revoke",
        gate.accept(positive, 4) in {"bad_source", "old_sequence"}
        and not gate.propose_entry(20, True, first_contact=20),
    )
    gate = GrantGate(original)
    gate.accept(positive, 0)
    gate.submit_reset(100, False)
    case(
        "failed_reset_no_hold_no_rearm",
        gate.phase == "fault"
        and gate.accept(replace(positive, seq=2), 101) == "closed",
    )
    gate = GrantGate(original)
    gate.accept(positive, 0)
    gate.submit_reset(100, True)
    case(
        "delayed_previous_release_not_applied",
        gate.accept(replace(positive, seq=2, source=90, kind="release"), 120)
        == "prior_to_contact",
    )
    case(
        "permit_age_alone_never_releases",
        gate.phase == "hold" and not gate.propose_entry(2000, True, first_contact=100),
    )
    release = replace(positive, seq=3, source=150, kind="release")
    case(
        "new_release_once",
        gate.accept(release, 151) == "release"
        and gate.accept(release, 152) == "closed",
    )
    gate = GrantGate(original)
    gate.submit_reset(100, True)
    case(
        "scope_alone_accepts_a_delayed_same_hold_release",
        gate.accept(replace(positive, seq=2, source=101, kind="release"), 5000)
        == "release",
    )
    gate = GrantGate(original, lease_ns=200)
    case(
        "message_age_and_lifetime_are_two_distinct_tests",
        gate.accept(positive, 0) == "grant"
        and gate.propose_entry(200, True, first_contact=199)
        and not gate.propose_entry(201, True, first_contact=201),
    )
    gate = GrantGate(original)
    gate.accept(positive, 0)
    case(
        "same_approach_does_not_detect_unreported_scene_change",
        gate.propose_entry(20000, True, first_contact=20000),
    )
    return checks


def extra_results(rows, ann, meta, goals):
    s = engine.summarize(rows, ann)
    sign = meta["provenance"]["run_config"]["close_sign"]
    accepted = [r for r in rows if r["arm_forwarded"]]
    assert all(
        np.array_equal(json.loads(r["arm_targets_deg"]), goals[r["frame"], :6])
        for r in accepted
    )
    s["six_axis_forwarded_exact"] = len(accepted)
    # Does the encoding command ask for a more open angle than the measured jaw AT THE SAME TICK?
    # Teacher feedback is replayed; after divergence this is not simulated physical motion.
    leave = s["exit"]
    if leave is not None:
        t = rows[leave]
        s["exit_wire_minus_recorded_measured_close_deg"] = float(
            sign * (t["wire_q"] - t["measured_gripper"])
        )
        s["first_follow_target_open_vs_measured"] = next(
            (
                r["frame"]
                for r in rows[leave:]
                if r["arm_forwarded"]
                and r["action_source"] == "brain_follow"
                and sign * (r["wire_q"] - r["measured_gripper"]) < -1e-6
            ),
            None,
        )
    return s


def replay_entry(
    ann,
    meta,
    ctrl,
    goals,
    modes,
    contacts,
    entry,
    model,
    *,
    schedule="new_observation",
    arrival=None,
    issued=None,
    lease_ms=None,
):
    n = len(ctrl)
    object_ids = {"7816e7b8": "red_cap_bottle", "9d6d8602": "small_plush_toy"}
    identity = Attempt(
        meta["config"]["task"],
        1,
        ann["episode_uid"],
        ctrl[0]["epoch"],
        object_ids[ann["run"]],
    )
    gate = GrantGate(identity, None if lease_ms is None else round(lease_ms * 1e6))
    actual_contact = contacts[0]
    clock = [r["decision_anchor_ns"] for r in ctrl]
    t, received, last_level, current_mode = -1, False, False, False
    receive_log = []

    def route(phase, contact, mode, armed, _):
        nonlocal t, received, last_level, current_mode
        t += 1
        # base.candidate stops calling this interface on a fault and never commits again.
        if entry == "prior" and not received and arrival <= clock[t]:
            received = True
            outcome = gate.accept(Event(identity, 1, issued, "grant"), arrival)
            receive_log.append(
                {
                    "origin_ns": issued,
                    "accepted_at_ns": arrival,
                    "first_control_tick": t,
                    "result": outcome,
                }
            )
        current_mode = bool(mode)
        falling = last_level and not current_mode
        last_level = current_mode
        if phase == engine.FOLLOW:
            yes = (
                entry == "direct"
                or (entry == "post" and clock[t] >= arrival and current_mode)
                or (
                    entry == "prior"
                    and gate.propose_entry(
                        clock[t],
                        contact_valid=contact,
                        first_contact=clock[actual_contact],
                    )
                )
            )
            if yes and contact:
                return engine.HOLD
        elif phase == engine.HOLD:
            if gate.phase == "approach":
                gate.submit_reset(clock[t - 1], True)
            source_tick = t // 50 * 50 if schedule == "queued_50" else t
            if (
                falling
                and gate.accept(
                    Event(identity, 2 + t, clock[source_tick], "release"), clock[t]
                )
                == "release"
            ):
                return engine.EXIT
        return phase

    with patch.object(engine, "choose_phase", side_effect=route):
        rows = engine.candidate(
            meta,
            ctrl,
            ann,
            goals,
            modes,
            np.arange(n) // 50 * 50,
            "jointly_requested",
            schedule,
            False,
            model,
        )
    summary = extra_results(rows, ann, meta, goals)
    summary["permit_events"] = receive_log
    return summary, rows


def median_delay(receipts):
    return round(np.median([float(r["consumer_age_ms"]) for r in receipts]) * 1e6)


def run():
    torch.set_num_threads(1)
    student = engine.load_inference(
        engine.REPO / "models/force_student/force_feedback_20261117/force.pt",
        history_contract=engine.CONTRACT,
    )
    assert student.identity["sha256"] == engine.SHA
    prior = read_json(BATCH / "summary.json")
    earlier = read_json(ROUND2 / "handoff/summary.json")
    with (ROUND2 / "network/requests-V100.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rpc = [r for r in csv.DictReader(f) if r["steps"] == "10"]
    result = {
        "scope": "No devices. Queue of six learned joint positions; gripper only is recurred using source selection, real frozen GRU, recorded safety config, previous candidate software target and FORCE_POS encoding. Recorded images, positions, forces and task identity are fixed. Timing-slice runs assume the six axes are available independently and the oracle mode is delivered at the stated test time. Counterfactual motor/scene response is unknown.",
        "checkpoint": engine.SHA,
        "counterexamples": check_identity(),
        "episodes": {},
    }
    for ann in engine.held_annotations():
        k = ann["run"]
        meta, _, controls = engine.load_recording(ann)
        n = len(controls)
        cfg = meta["provenance"]["run_config"]
        truth = np.array([r["phase_after"] == "FORCE_TRACK" for r in controls])
        lo, release = int(ann["teacher_hold_on"]), int(ann["teacher_effective_open"])
        np.testing.assert_array_equal(
            truth, (np.arange(n) >= lo) & (np.arange(n) < release)
        )
        cutoff = cfg["teacher"]["contact_force_threshold_N"]
        contacts = np.flatnonzero([r["force_mean_N"] >= cutoff for r in controls])
        assert contacts[0] == lo
        modes = np.broadcast_to(truth[:, None], (n, 50))
        clocks = np.array([r["decision_anchor_ns"] for r in controls], dtype=np.int64)
        teacher_q = np.array([r["arm_intent"]["gripper.pos"] for r in controls])
        send_q = np.array([r["q_sent_deg"] for r in controls])

        evaluate = partial(
            replay_entry, ann, meta, controls, contacts=contacts, model=student
        )

        with np.load(engine.PREVIOUS / f"joint_{k}.npz") as z:
            goals_by_arm = {"A": z["current"], "C": z["history"]}
        with np.load(ABC / f"joint_concat_{k}.npz") as z:
            goals_by_arm["B"] = z["concat"]
        with np.load(engine.MODES / f"mode_{k}.npz") as z:
            learned = z["probabilities"][1]
        ep = {
            "n": n,
            "contact": lo,
            "release": release,
            "stable": int(ann["stable_start"]),
            "cases": {},
        }
        result["episodes"][k] = ep
        case = ep["cases"]
        # Same unperturbed handoff and original six brain axes within each arm. Only change the release action.
        for arm, goals in sorted(goals_by_arm.items()):
            normal, rows = evaluate(goals, modes, entry="direct")
            case[f"oracle_mode_{arm}_seven"] = normal
            assert (
                normal["reset"] == lo
                and normal["first_GRU"] == lo + 1
                and normal["exit"] == release
            )
            assert (
                normal["air_hold_frames"] == normal["air_frames"]
                and not normal["fault"]
            )
            before = goals.copy()
            before[lo + 1 : release, 6] = np.linspace(-250, -15, release - lo - 1)
            _, challenged = evaluate(before, modes, entry="direct")
            # Their raw neural commands now differ, yet the same software targets/phase/history persist.
            assert all(
                (
                    x["before"],
                    x["after"],
                    x["wire_q"],
                    x["history_sha256"],
                    x["action_source"],
                )
                == (
                    y["before"],
                    y["after"],
                    y["wire_q"],
                    y["history_sha256"],
                    y["action_source"],
                )
                for x, y in zip(rows, challenged, strict=True)
            )
            assert all(
                r["action_source"] == "frozen_GRU" and r["arm_forwarded"]
                for r in rows[lo + 1 : release]
            )
            normal["hold_only_q7_intervention_passed_ticks"] = release - lo - 1
            fix = goals.copy()
            fix[release:, 6] = teacher_q[release:]
            # This reference uses the operator's actual intended FOLLOW angle from the release tick.
            sf, rf = evaluate(fix, modes, entry="direct")
            assert all(rows[t]["wire_q"] == rf[t]["wire_q"] for t in range(release))
            case[f"oracle_mode_{arm}_replace_only_after_exit_with_human_goal"] = sf
        goals = goals_by_arm["A"]
        phase_pos = clocks[lo - 50]
        close_pos = clocks[lo - 1]
        case["oracle_mode_post_perfect_zero_wait"], _ = evaluate(
            goals, modes, entry="post", arrival=clocks[lo]
        )
        for tag, when, lease in (
            ("scoped_1s", phase_pos, None),
            ("lease200_1s", phase_pos, 200),
            ("lease200_1tick", close_pos, 200),
        ):
            case[f"oracle_mode_pre_{tag}"], _ = evaluate(
                goals,
                modes,
                entry="prior",
                issued=int(when),
                arrival=int(when),
                lease_ms=lease,
            )
        # Real measured returns of the pre-contact OBSERVATIONS. Substituting a correct grant is a counterfactual.
        f0 = {"7816e7b8": 350, "9d6d8602": 400}[k]
        samples = [r for r in rpc if r["uid"] == k and int(r["frame"]) == f0]
        assert len(samples) == 3
        ep["pre_rpc"] = []
        for rr in samples:
            age = round(float(rr["consumer_age_ms"]) * 1e6)
            arrived = int(clocks[f0]) + age
            scoped, _ = evaluate(
                goals, modes, entry="prior", issued=int(clocks[f0]), arrival=arrived
            )
            short, _ = evaluate(
                goals,
                modes,
                entry="prior",
                issued=int(clocks[f0]),
                arrival=arrived,
                lease_ms=200,
            )
            ep["pre_rpc"].append(
                {
                    "rep": rr["repeat"],
                    "source_frame": f0,
                    "measured_consumer_age_ms": age / 1e6,
                    "arrival_minus_contact_ms": float((arrived - clocks[lo]) / 1e6),
                    "phase_grant_reset": scoped["reset"],
                    "200ms_lease_reset": short["reset"],
                    "phase_grant_fault": scoped["fault"],
                }
            )
        case["oracle_mode_post_injected_network_age"], _ = evaluate(
            goals, modes, entry="post", arrival=clocks[lo] + median_delay(samples)
        )
        case["ideal_pre_then_first_step_model"], _ = evaluate(
            goals, learned, entry="prior", issued=int(phase_pos), arrival=int(phase_pos)
        )
        case["ideal_pre_then_queued_model"], _ = evaluate(
            goals,
            learned,
            entry="prior",
            schedule="queued_50",
            issued=int(phase_pos),
            arrival=int(phase_pos),
        )
        expected = earlier["episodes"][k]["variants"]
        for key, read in (
            ("ideal_pre_then_first_step_model", "new_observation"),
            ("ideal_pre_then_queued_model", "queued_50"),
        ):
            for field in (
                "reset",
                "first_GRU",
                "exit",
                "first_open",
                "first_open_beyond_last_hold",
                "air_hold_frames",
                "fault",
            ):
                assert (
                    case[key][field]
                    == expected[f"{read}/oracle/prior_only/ideal_arm"][field]
                ), (key, field)
        with np.load(engine.MODES / f"mode_{k}.npz") as saved:
            p = saved["probabilities"][1]
            assert np.max(p[:lo]) < 0.5
        variants = prior["episodes"][k]["variants"]
        ep["reused_reference"] = {
            key: val
            for key, val in variants.items()
            if key.startswith("jointly_requested/")
        }
        ep["sources"] = {
            "phase_input": "teacher hold/contact labels or A predicted mode probabilities (specified per case)",
            "human_release_goal": "recorded arm_intent[gripper.pos], distinct from sent target and measured opening",
            "human_goal_at_reference_exit_deg": float(teacher_q[release]),
            "teacher_submitted_at_exit_deg": float(send_q[release]),
            "task": meta["config"]["task"],
            "close_sign": cfg["close_sign"],
        }
    path = HERE / "role_replay.json"
    path.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda x: x.item(),
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    run()
