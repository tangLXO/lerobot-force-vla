"""Attribute Owner faults to proposals without duplicating replay termination."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.force_control.types import ControlPhase
from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.observations import STATE_FEATURES, Observation
from lerobot.force_rl.online import Action, OnlineControl
from lerobot.sensors import SensorSample
from tests.force_control.helpers import inputs, submit, tracking_teacher

_MS = 1_000_000


def _control(*, late_spike=False):
    baseline = SimpleNamespace(version="bc", contract={})
    deployment = SimpleNamespace(version="deployment", contract={"sac_updates": 2, "warmup_updates": 1})
    learner = SimpleNamespace(
        progress={},
        status={},
        saved=None,
        learning=SimpleNamespace(value=0),
        actor_learning=SimpleNamespace(value=0),
    )
    control = OnlineControl(RLConfig(), baseline, deployment, learner, "test_object")
    control.target = (3, 0, 1)
    control.contact_since = 0
    control.stage = "train"
    for sequence in range(16):
        force = 9.0 if late_spike and sequence == 14 else 3.0
        control.observe_raw(
            SensorSample(
                timestamp_ns=sequence * 2 * _MS,
                sequence=sequence,
                values={"left.normal_force": force, "right.normal_force": force},
            )
        )
    state = np.zeros(len(STATE_FEATURES), dtype=np.float32)
    state[6] = 1.0
    observation = Observation(np.asarray([[3, 3, 0, 0, 1]], dtype=np.float32), state)
    control.pending = Action(observation, 1.0, 2 * _MS, control.target, "train", submitted=0.9)
    return control, observation


def test_intertick_fault_terminates_the_preceding_submitted_proposal():
    control, _ = _control()
    row = {"communication_only": True, "decision_anchor_ns": 30 * _MS}
    messages = control.finish_tick(row, 30 * _MS, 30 * _MS, "left_force_hard_limit")
    transition = messages[0][1][0]
    assert transition.action_ns == 2 * _MS
    assert transition.submitted_speed_deg_s == 0.9
    assert transition.terminated and not transition.bootstrap
    assert transition.reward == -2030
    assert transition.next_observation is None
    assert row["rl_reward"][0]["fault_timestamp_ns"] == 30 * _MS

    repeat = {"decision_anchor_ns": 31 * _MS}
    assert control.finish_tick(repeat, 31 * _MS, 30 * _MS, "left_force_hard_limit") == []
    assert "rl_reward" not in repeat


def test_safety_rejection_terminates_the_current_proposal_without_inventing_submission():
    control, observation = _control()
    control.observation = observation
    control.current = Action(observation, -3.0, 26 * _MS, control.target, "train")
    row = {"decision_anchor_ns": 26 * _MS, "rl_safety_rejection": "tracking_error"}
    messages = control.finish_tick(row, 28 * _MS, 28 * _MS, "tracking_error")
    first, second = (value[0] for _, value in messages)
    assert first.action_ns == 2 * _MS and first.bootstrap
    assert second.action_ns == 26 * _MS and second.terminated
    assert second.submitted_speed_deg_s is None
    assert second.action == -0.001
    assert second.reward == -2030


def test_decision_clock_closes_old_goal_before_new_send_and_late_force():
    control, observation = _control(late_spike=True)
    control.pending = None
    control.current = Action(observation, 1.0, 20 * _MS, control.target, "train")
    first = {
        "decision_anchor_ns": 20 * _MS,
        "send_start_ns": 23 * _MS,
        "send_status": "submitted",
        "u_label_deg_s": 0.9,
    }
    assert control.finish_tick(first, 24 * _MS, None, None) == []
    control.target = (5, 26 * _MS, 1)
    following = replace(observation, state=observation.state.copy())
    following.state[0] = 5
    control.observation = following
    row = {"decision_anchor_ns": 26 * _MS, "send_start_ns": 29 * _MS}
    transition = control.finish_tick(row, 30 * _MS, None, None)[0][1][0]
    result = row["rl_reward"][0]
    assert (result["start_ns"], result["end_ns"], result["target_n"]) == (20 * _MS, 26 * _MS, 3)
    assert result["evidence"]["send_start_ns"] == 23 * _MS
    assert result["terms"]["overshoot"] == 0.0
    assert transition.next_observation is following
    assert transition.submitted_speed_deg_s == 0.9
    assert transition.reward_version.startswith("force-rl-reward-v2:")


@pytest.mark.parametrize("command", ["pause", "finish"])
def test_end_of_training_keeps_a_real_final_observation_and_disables_learning(command):
    control, observation = _control()
    control.observation = observation
    assert control.request(command) is None
    row = {"decision_anchor_ns": 26 * _MS}
    if command == "pause":
        row["send_start_ns"] = 27 * _MS
    messages = control.finish_tick(row, 28 * _MS, None, None)
    transition, learn, _ = messages[0][1]
    assert transition.truncated and transition.bootstrap
    assert transition.next_observation is observation
    assert not learn and not control.learner.learning.value
    if command == "finish":
        assert [kind for kind, _ in messages] == ["transition", "save"]


def test_shadow_confirmation_is_bound_to_the_selected_policy():
    control, _ = _control()
    assert control.staged_policy is None
    control.shadow_verified.add(control.deployment.version)
    assert control.request("bc")
    assert control.request("deploy") is None
    assert control.request("shadow_bc") is None
    assert control.shadow_policy is control.bc
    control.shadow_verified.add(control.bc.version)
    assert control.request("bc") is None


@pytest.mark.parametrize("stage", ["bc", "shadow"])
def test_rl_replacement_clears_optional_teacher_components_but_shadow_keeps_them(monkeypatch, stage):
    control, observation = _control()
    observation = replace(observation, sequences=np.arange(16))
    control.stage = stage
    policy = SimpleNamespace(version="test", actor=None, normalization=None, scale=None)
    control.bc = control.shadow_policy = policy
    control.builder = SimpleNamespace(build=lambda state: observation)
    monkeypatch.setattr("lerobot.force_rl.online.predict_speed", lambda *args, **kwargs: 0.3)
    teacher = tracking_teacher(setpoint_gain_deg_per_N=0.5, p_force_filter_tau_s=0.02)
    submit(teacher, teacher.propose(inputs(0.2)))
    teacher.set_target(2)
    proposal = teacher.propose(inputs(0.7))
    assert proposal.delta_setpoint_deg > 0 and proposal.p_filter_active
    row = {"close_sign": 1, "joint_feedback_max_age_ms": 100, "force_max_age_ms": 100}
    selected = control.propose(row, proposal, True)
    if stage == "shadow":
        assert selected is proposal
    else:
        assert selected.delta_setpoint_deg == selected.delta_i_deg == selected.delta_p_deg == 0
        assert selected.delta_student_deg == pytest.approx(0.006)
        assert not selected.teacher_feedback_active and not selected.p_filter_active
        assert row["delta_setpoint_deg"] == 0 and row["p_force_N"] is None


def test_warmup_schedules_targets_without_actor_updates_and_requires_explicit_enable():
    control, observation = _control()
    exploration = SimpleNamespace(version="bc:explore", contract={})
    control.exploration_policy = exploration
    control.active_policy = exploration
    control.target = (5, 0, 1)
    control.learner.status = {"updates": 1000, "warmup": False}
    teacher = SimpleNamespace(
        config=SimpleNamespace(force_target_N=5, contact_force_threshold_N=0.1),
        phase=ControlPhase.FORCE_TRACK,
    )
    teacher.set_target = lambda target: setattr(teacher.config, "force_target_N", target)
    runtime = SimpleNamespace(event=None, controller=teacher)
    control.before_proposal(runtime, 3_000 * _MS, SimpleNamespace(mean_N=5))
    assert teacher.config.force_target_N == 1  # Scheduler no longer waits for a learned snapshot.
    assert control._policy() is exploration
    control.staged_policy = SimpleNamespace(
        version="sac:1100", contract={"sac_updates": 1100, "warmup_updates": 1000, "sac_actor_updates": 0}
    )
    assert control._evaluation_sac_policy() is None
    control.observation = observation
    control.finish_tick({"decision_anchor_ns": 26 * _MS}, 28 * _MS, None, None)
    assert control.learner.learning.value and not control.learner.actor_learning.value
    assert control.request("enable_actor") is None
    control.finish_tick({"decision_anchor_ns": 30 * _MS}, 30 * _MS, None, None)
    assert control.learner.actor_learning.value
    control.request("pause")
    control.finish_tick({"decision_anchor_ns": 31 * _MS}, 31 * _MS, None, None)
    assert not control.learner.learning.value and not control.learner.actor_learning.value


def test_train_schedule_preserves_repeated_targets_for_descending_steps():
    control, _ = _control()
    teacher = SimpleNamespace(
        config=SimpleNamespace(force_target_N=3, contact_force_threshold_N=0.1),
        phase=ControlPhase.FORCE_TRACK,
    )
    teacher.set_target = lambda target: setattr(teacher.config, "force_target_N", target)
    runtime = SimpleNamespace(event=None, controller=teacher)
    force = SimpleNamespace(mean_N=3)
    hold_ns = round(control.settings.target_hold_s * 1e9)
    targets = []
    for step in range(1, 12):
        runtime.event = None
        control.before_proposal(runtime, step * hold_ns, force)
        targets.append(control.target[0])

    assert targets == [1, 3, 5, 7, 10, 1, 10, 7, 5, 3, 1]


def test_actor_enable_rejected_before_warmup_and_reset_requires_new_enable():
    control, _ = _control()
    control.learner.status = {"warmup": True}
    assert control.request("enable_actor")
    assert not control.actor_updates_enabled
    control.learner.status = {"warmup": False}
    assert control.request("enable_actor") is None
    control.reset_reference(35 * _MS, "start")
    assert not control.actor_updates_enabled
