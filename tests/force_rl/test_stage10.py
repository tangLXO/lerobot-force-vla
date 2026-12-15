"""Check Stage 10 semantics using recorded clocks, fake proposals and CPU artifacts."""

import random
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.online import Action
from lerobot.force_rl.replay import REPLAY_SCHEMA, ReplayBuffer
from lerobot.force_rl.reward import RewardAudit, RewardConfig, RewardTracker
from lerobot.force_rl.session import RLSession
from tests.force_control.helpers import inputs, submit, tracking_teacher
from tests.force_rl.test_online import _MS, _control
from tests.force_rl.test_reward import _sample


def _stage10():
    control, observation = _control(late_spike=True)
    config = control.config
    control.config = replace(config, reward=replace(config.reward, interval_clock="decision_v3"))
    control.reward = RewardTracker(control.config.reward)
    control.audit = RewardAudit(control.config.reward.version)
    original = replace(observation, anchor_ns=20 * _MS, sequences=np.array([1]))
    following = replace(observation, anchor_ns=26 * _MS, sequences=np.array([2]))
    control.pending = Action(
        original,
        1.0,
        original.anchor_ns,
        control.target,
        "train",
        submitted=0.9,
        send_start_ns=23 * _MS,
        model_version="fixture-1",
    )
    control.observation = following
    return control, following


def test_live_replay_retains_exact_successor_clock_and_proposal():
    control, following = _stage10()
    row = {"decision_anchor_ns": following.anchor_ns, "send_start_ns": 29 * _MS}
    ((kind, (transition, _, _)),) = control.finish_tick(row, 30 * _MS, None, None)
    assert kind == "transition" and transition.next_observation is following
    assert transition.action == pytest.approx(1 / 3000)
    assert transition.submitted_speed_deg_s == 0.9
    assert transition.reward_end_ns == transition.successor_ns == following.anchor_ns
    assert row["rl_reward"][0]["terms"]["overshoot"] == 0
    assert transition.model_version == "fixture-1"
    replay = ReplayBuffer(reward_version=transition.reward_version, capacity=2)
    replay.append(transition)
    document = replay.state_dict()
    assert document["schema"] == REPLAY_SCHEMA
    restored = ReplayBuffer.from_state_dict(document).sample(1, random.Random(0))[0]
    assert restored.successor_ns == following.anchor_ns and restored.model_version == "fixture-1"
    with pytest.raises(ValueError, match="same decision anchor"):
        replace(transition, successor_ns=following.anchor_ns + 1)


@pytest.mark.parametrize(
    ("fault", "status", "outcome"),
    [
        ("send_failed_or_unknown", "unknown", "communication_failure"),
        ("invalid_force", None, "missing_measurement"),
        ("rl_decision_period_out_of_budget", None, "timing_failure"),
        ("decision_expired", None, "timing_failure"),
    ],
)
def test_unobserved_interruption_does_not_train_critic_as_a_physical_terminal(fault, status, outcome):
    control, following = _stage10()
    row = {"decision_anchor_ns": following.anchor_ns, "send_status": status}
    if status == "unknown":
        row["send_start_ns"] = 27 * _MS
    assert control.finish_tick(row, 30 * _MS, 29 * _MS, fault) == []
    assert row["rl_outcome"] == outcome
    assert row["rl_reward"][0]["reward"] is None
    assert not row["rl_reward"][0]["terminated"]


def test_physical_loss_credits_exposed_action_and_plan_finish_bootstraps_real_final_state():
    control, following = _stage10()
    row = {"decision_anchor_ns": following.anchor_ns}
    ((kind, (transition, _, _)),) = control.finish_tick(row, 30 * _MS, 29 * _MS, "rl_contact_lost")
    assert kind == "transition" and transition.terminated and not transition.bootstrap
    assert row["rl_outcome"] == "physical_contact_loss"
    assert row["rl_reward"][0]["evidence"]["successor_ns"] is None
    control, following = _stage10()
    control.request("finish")
    row = {"decision_anchor_ns": following.anchor_ns}
    transition, save = control.finish_tick(row, 28 * _MS, None, None)
    assert transition[1][0].truncated and transition[1][0].bootstrap and save[0] == "save"
    assert row["rl_outcome"] == "planned_truncation"


def test_no_final_observation_breaks_the_stage10_hold_streak():
    config = RewardConfig(interval_clock="decision_v3", hold_duration_s=0.010)
    tracker = RewardTracker(config)
    tracker.start_segment(3, 0, 0)
    samples = tuple(_sample(stamp, 3) for stamp in range(21))

    def score(start, end, *, available=True):
        return tracker.score(
            start * _MS,
            end * _MS,
            samples,
            applied_action=0,
            previous_action=0,
            safety_intervened=False,
            observation_available=available,
        )

    assert score(0, 8, available=False).reward is None
    assert score(8, 12).terms.hold == 0
    assert score(12, 18).terms.hold == config.hold_weight


def test_long_decision_does_not_infer_and_short_jitter_cannot_inflate_motion(monkeypatch):
    control, observation = _stage10()
    control.settings = replace(control.settings, proposal_limit_deg_s=5)
    control.stage = "bc"
    control.bc = SimpleNamespace(version="fixture", actor=None, normalization=None, scale=None, contract={})
    control.builder = SimpleNamespace(build=lambda decision: observation)
    teacher = tracking_teacher()
    submit(teacher, teacher.propose(inputs(0.2)))
    proposal = teacher.propose(inputs(0.7))
    row = {"close_sign": 1, "joint_feedback_max_age_ms": 100, "force_max_age_ms": 100}
    calls = []
    monkeypatch.setattr(
        "lerobot.force_rl.online.predict_speed", lambda *args, **kwargs: calls.append(True) or 10
    )
    long = replace(proposal, inputs=replace(proposal.inputs, dt_control_s=0.03972))
    with pytest.raises(RuntimeError, match="rl_decision_period_out_of_budget"):
        control.propose(row, long, True)
    assert not calls
    jittered = replace(
        proposal,
        inputs=replace(proposal.inputs, now_ns=proposal.inputs.now_ns + 25 * _MS, dt_control_s=0.025),
    )
    after = control.propose(row, jittered, True)
    assert after.delta_raw_deg == pytest.approx(0.1)
    assert after.u_raw_deg_s == pytest.approx(4)
    assert row["rl_prediction"]["actor_proposal_deg_s"] == 10
    assert row["rl_prediction"]["proposal_projected"]


def test_fake_interaction_cannot_launder_a_verified_teacher_initialization():
    from lerobot.force_rl.observations import HISTORY_FEATURES, STATE_FEATURES

    config = RLConfig()
    session = object.__new__(RLSession)
    session.backend = "b601"
    session.config = replace(config, session=replace(config.session, proposal_limit_deg_s=5))
    policy = SimpleNamespace(
        contract={
            "schema": "force_rl_native_history_v1",
            "observation": asdict(config.observation),
            "history_features": HISTORY_FEATURES,
            "state_features": STATE_FEATURES,
            "source": "verified_teacher",
            "training_backend": "fake",
            "reward_version": "force-rl-reward-v3:fixture",
            "proposal_limit_deg_s": 5,
        },
        normalization=SimpleNamespace(relative_force_rate=config.bc.relative_force_rate),
        scale=config.action,
        actor=SimpleNamespace(config=config.model),
    )
    with pytest.raises(ValueError, match="mock or unidentified"):
        session.validate_policy(policy)


def test_receipt_distinguishes_normal_owner_cleanup_and_a_hardware_operator_abort(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    from stage10_cerebellum import Operator, attempt_outcome

    operator = Operator()
    operator.result = {"valid": True, "rl_final": {"rl": {"evaluation_completed": True}}}
    operator.stop.set()  # Normal Owner shutdown uses this same event.
    assert attempt_outcome(operator, "ip", None) == "frozen_sequence_completed"
    operator.abort()
    assert attempt_outcome(operator, "ip", None) == "operator_abort"


def test_old_replay_cannot_make_an_empty_resume_look_like_new_learning(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    from stage10_cerebellum import Operator, attempt_outcome

    operator = Operator()
    saved = {"deployment_path": "actor.pt", "new_replay_transitions": 0, "replay_size": 100}
    operator.result = {"valid": True, "rl_final": {"rl": {"interaction_steps": 1, "saved": saved}}}
    assert attempt_outcome(operator, "train-residual", None) == "window_ended_incomplete"
    saved["new_replay_transitions"] = 1
    assert attempt_outcome(operator, "train-residual", None) == "training_segment_saved"


def test_training_disturbance_annotation_preserves_the_current_actor():
    control, _ = _stage10()
    actor = control._policy()
    assert control.request("mark_disturbance") is None and control.disturbance_active
    assert control.request("mark_disturbance") is None and not control.disturbance_active
    assert control.stage == "train" and control._policy() is actor


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    import stage10_cerebellum as bench
    from stage9b_probe import mock_setup

    _, profile = mock_setup(tmp_path)
    base = {
        "phase": "FORCE_TRACK",
        "force_valid": True,
        "feedback_valid": True,
        "send_status": "submitted",
        "q_measured_deg": 2.0,
        "q_sent_deg": 2.0,
        "close_sign": 1,
        "force_left_N": 1.0,
        "force_right_N": 1.0,
        "force_mean_N": 1.0,
        "epoch": 1,
        "tick_id": 0,
        "decision_anchor_ns": 1,
        "q_prev_sent_deg": 2.0,
    }

    def row(tick, **changes):
        return {**base, "tick_id": tick, "decision_anchor_ns": 1 + tick * 20 * _MS, **changes}

    return bench, bench.PilotPreload(profile, 0.04), row


def test_frozen_pilot_waits_for_settled_preload_again_after_shadow(pilot, monkeypatch):
    bench, preload, row = pilot
    sent = []
    live = SimpleNamespace(post=sent.append, preload_waits=[], latest={"command_version": 0})
    current = 0

    def advance(operator, predicate, timeout_s=8):
        nonlocal current
        if timeout_s == 8:
            assert not predicate({"rl": {}})
            state = {
                "requested_stage": "shadow" if len(sent) == 1 else "evaluate_bc",
                "shadow_bc_verified": True,
            }
            assert not predicate({**live.latest, "rl": state})
            live.latest = {"command_version": len(sent), "tick_id": current, "rl": state}
            assert predicate(live.latest)
            return
        assert timeout_s == 12
        assert not predicate(row(current))
        for offset in range(12):
            item = row(current)
            item["rl"] = {"preload_since_ns": preload.observe(item)}
            assert predicate(item) == (offset == 11)
            current += 1

    monkeypatch.setattr(
        bench, "time", SimpleNamespace(perf_counter_ns=lambda: row(current)["decision_anchor_ns"])
    )
    monkeypatch.setattr(bench, "wait_for", advance)
    bench.pilot_takeover(live, "bc", preload.profile)
    assert sent == ["shadow_bc", "evaluate_bc"]
    assert [wait["settled"] for wait in live.preload_waits] == [True, True]
    assert [wait["observed_command_version"] for wait in live.preload_waits] == [1, 2]


def test_frozen_pilot_reports_rejected_takeover_without_retry(pilot, monkeypatch):
    bench, preload, _ = pilot
    sent = []
    live = SimpleNamespace(post=sent.append, preload_waits=[], latest={"command_version": 1})

    def advance(operator, predicate, timeout_s=8):
        if timeout_s == 12:
            return
        predicate({"command_version": 2, "rl": {"request_error": "lost preload"}})

    monkeypatch.setattr(bench, "wait_for", advance)
    with pytest.raises(RuntimeError, match="lost preload"):
        bench.pilot_takeover(live, "ip", preload.profile)
    assert sent == ["evaluate_ip"]
    assert live.preload_waits[-1]["rejected"] == "lost preload"


@pytest.mark.parametrize(
    "change",
    [
        {"clip_flags": ["soft_q_limit"]},
        {"force_left_N": 0.5},
        {"force_mean_N": 1.01},
        {"safety_override": True},
        {"feedback_valid": False},
        {"force_valid": False},
        {"contact_alignment_pending": True},
        {"send_status": "unknown"},
        {"phase": "FAULT"},
        {"tick_id": None},
        {"epoch": 2},
        {"decision_anchor_ns": 0},
        {"decision_anchor_ns": 500_000_000},
    ],
)
def test_frozen_pilot_requires_continuous_owner_evidence(pilot, change):
    _, preload, row = pilot
    for tick in range(11):
        preload.observe(row(tick))
    assert not preload.permits(row(11))
    preload.observe(row(11, **change))
    assert not preload.permits(row(12))
    assert preload.observe(row(12)) == row(12)["decision_anchor_ns"]
    assert preload.observe(row(12)) == row(12)["decision_anchor_ns"]
    preload.observe(row(44))
    assert preload.observe(row(57)) == row(57)["decision_anchor_ns"]
    assert not preload.permits(row(58))


def test_frozen_owner_rechecks_live_measurement_and_resets_on_shadow(pilot):
    _, preload, row = pilot
    control, _ = _stage10()
    control.stage = "ip"
    control.settings = replace(control.settings, frozen_only=True)
    control.pilot_preload = preload
    control.contact_since = 1
    control.pending = control.observation = None
    for tick in range(12):
        item = row(tick)
        control.finish_tick(item, item["decision_anchor_ns"], None, None)
        assert item["rl"]["preload_since_ns"] == 1
    assert control.request("evaluate_ip", row=row(12, force_mean_N=1.1))
    assert control.request("evaluate_ip", row=row(12, q_measured_deg=3.0))
    assert control.request("evaluate_ip", row=row(13))
    assert control.stage == "ip"
    assert control.request("shadow_bc", row=row(12)) is None
    assert preload.since_ns is None
    control.shadow_verified.add(control.bc.version)
    assert control.request("evaluate_bc", row=row(13))
    for tick in range(13, 25):
        preload.observe(row(tick))
    assert control.request("evaluate_bc", row=row(25)) is None
    assert control.stage == "evaluate_bc"


def test_pilot_shadow_input_error_breaks_preload_and_verification(pilot, monkeypatch):
    _, preload, row = pilot
    control, _ = _stage10()
    control.stage, control.shadow_policy = "shadow", control.bc
    control.shadow_verified.add(control.bc.version)
    control.pilot_preload = preload
    control.pending = control.observation = None
    preload.observe(row(0))

    def missing_window(state):
        raise ValueError("missing window")

    monkeypatch.setattr(control.builder, "build", missing_window)
    item = row(1, joint_feedback_max_age_ms=100, force_max_age_ms=100)
    proposal = tracking_teacher().propose(inputs(1.0))
    assert control.propose(item, proposal, True) is proposal
    control.finish_tick(item, item["decision_anchor_ns"], None, None)
    assert not item["rl"]["shadow_bc_verified"]
    assert preload.since_ns is None


def test_first_round_regrasps_and_frozen_start_match(tmp_path, monkeypatch):
    import hashlib
    import json

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    from first_round_physical import check_disturbances, paired_starts, slots

    from lerobot.force_control.contact_probe import START_KEYS

    order = slots()
    for place in (1, 2, 3):
        assert {order[f"B{b}-G{place}"] for b in (1, 2, 3)} == {"ip", "bc", "adaptive-ip"}
    plan = [
        {
            "event_id": k,
            "kind": k,
            "evaluation_index": i,
            "cue_start_s": 0.2,
            "cue_end_s": 0.4,
            "recovery_window_s": 0.5,
            "procedure": "test",
        }
        for i, k in enumerate(("underforce", "overforce", "sham"))
    ]
    trial = {"targets_N": [1, 2, 1], "target_hold_s": 1}
    check_disturbances({"disturbance_plan": plan}, trial)
    check_disturbances({"disturbance_mode": "target_steps_only", "disturbance_plan": []}, trial)
    with pytest.raises(ValueError, match="cannot include external"):
        check_disturbances({"disturbance_mode": "target_steps_only", "disturbance_plan": plan}, trial)
    with pytest.raises(ValueError, match="Assign one"):
        check_disturbances({"disturbance_plan": []}, trial)
    plan[1]["evaluation_index"] = 0
    with pytest.raises(ValueError, match="before the next cue"):
        check_disturbances({"disturbance_plan": plan}, trial)
    probe = tmp_path / "probe.json"
    probe.write_text(
        json.dumps(
            {
                "start_limits": dict.fromkeys(START_KEYS, [0, 10]),
                "match_max_span": dict.fromkeys(START_KEYS, 1),
            }
        )
    )
    site = tmp_path / "site.json"
    site.write_text(json.dumps({"probe_profile": probe.name}))
    rows = [
        {
            "slot": slot,
            "method": method,
            "run_uid": slot,
            "start_state": dict.fromkeys(START_KEYS, 2),
            "input_sha256": {
                "probe_profile": hashlib.sha256(probe.read_bytes()).hexdigest(),
                "settings": "s",
                "trial": "t",
                "scoring_protocol": "p",
            },
            "pilot_site_sha256": hashlib.sha256(site.read_bytes()).hexdigest(),
            "force_valid": True,
            "position_valid": True,
        }
        for slot, method in order.items()
        if slot.startswith("B1-")
    ]
    assert paired_starts(rows, site)[0]["matched"]
    rows[1]["start_state"]["left_N"] = 3.01
    assert "unmatched_span:left_N" in paired_starts(rows, site)[0]["reasons"]
    rows[1]["start_state"]["left_N"] = 2
    rows[1]["force_valid"] = False
    assert not paired_starts(rows, site)[0]["matched"]
    assert len(rows) == 3 and not paired_starts(rows[:2], site)[0]["matched"]


def test_first_round_dispatch_keeps_bc_parent_and_refuses_changed_bytes(tmp_path, monkeypatch):
    import hashlib
    import json

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    import first_round_physical as pilot
    import stage9b_probe

    monkeypatch.setattr(stage9b_probe, "hardware_setup", lambda *args: None)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    identity = dict.fromkeys(("object_id", "condition_id", "grasp_point", "support"), "synthetic")
    (tmp_path / "probe.json").write_text(json.dumps(identity))
    (tmp_path / "trial.json").write_text(json.dumps({**identity, "target_hold_s": 1, "targets_N": [1, 2, 1]}))
    (tmp_path / "score.json").write_text(
        json.dumps(
            {
                "dwell_s": 0.1,
                "window_s": 1,
                "max_gap_s": 0.01,
                "tail_s": 0.5,
                "minimum_coverage": 0.8,
                "required_in_band_fraction": 0.7,
                "error_band_n": 0.3,
            }
        )
    )
    site = tmp_path / "site.json"
    site.write_text(
        json.dumps(
            {
                "settings": settings.name,
                "probe_profile": "probe.json",
                "trial": "trial.json",
                "scoring_protocol": "score.json",
                "disturbance_plan": [
                    {
                        "event_id": k,
                        "kind": k,
                        "evaluation_index": i,
                        "cue_start_s": 0,
                        "cue_end_s": 0.2,
                        "recovery_window_s": 0.5,
                        "procedure": "synthetic",
                    }
                    for i, k in enumerate(("underforce", "overforce", "sham"))
                ],
            }
        )
    )
    monkeypatch.setattr(pilot, "PARENT", tmp_path)
    for name, attr in (("bc.pt", "BC_SHA256"), ("config.json", "CONFIG_SHA256")):
        (tmp_path / name).write_bytes(name.encode())
        monkeypatch.setattr(pilot, attr, hashlib.sha256(name.encode()).hexdigest())
    entry = pilot.arguments(site, "B1-G1", tmp_path, "--check")
    assert entry[1] == "--check"
    assert dict(zip(entry[2::2], entry[3::2], strict=True)) == {
        "--method": "bc",
        "--settings": settings,
        "--trial": tmp_path / "trial.json",
        "--config": tmp_path / "config.json",
        "--bc": tmp_path / "bc.pt",
        "--output": tmp_path / "B1-G1",
        "--pilot-site": site,
    }
    (tmp_path / "bc.pt").write_bytes(b"different")
    with pytest.raises(ValueError, match="SHA256 differs for bc.pt"):
        pilot.arguments(site, "B1-G1", tmp_path, "--check")
