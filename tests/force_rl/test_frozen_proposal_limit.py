"""A checkpoint's action coordinate may exceed Safety only with a verified frozen pre-integration cap."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.force_control.config import SafetyConfig, TeacherConfig
from lerobot.force_control.runtime import RuntimeConfig
from lerobot.force_control.safety import SafetySupervisor
from lerobot.force_rl.config import RLConfig
from lerobot.scripts.lerobot_force_teacher import ForceTeacherRunConfig
from tests.force_control.helpers import inputs, submit, tracking_teacher
from tests.force_rl.test_online import _control


@pytest.mark.parametrize(
    ("frozen", "clock", "limit", "allowed"),
    [
        (True, "decision_v3", 2.0, True),
        (True, "decision_v3", None, False),
        (True, "decision_v3", 2.1, False),
        (False, "decision_v3", 2.0, False),
        (True, "decision_v2", 2.0, False),
    ],
)
def test_only_explicitly_projected_frozen_v3_uses_narrower_profile(frozen, clock, limit, allowed):
    profile = ForceTeacherRunConfig(
        allow_motion=True,
        explicit_arm=True,
        initial_mode="approach",
        runtime=RuntimeConfig(object_id="dry-test"),
        fake_sample_rate_hz=400,
        teacher=TeacherConfig.fake(target_max_N=10, contact_force_threshold_N=0.1),
        safety=SafetyConfig.fake(max_open_speed_deg_s=2, max_close_speed_deg_s=4),
    )
    base = RLConfig()
    cfg = replace(
        base,
        reward=replace(base.reward, interval_clock=clock),
        session=replace(base.session, frozen_only=frozen, proposal_limit_deg_s=limit),
    )
    if allowed:
        cfg.validate_profile(profile)
        assert cfg.action == base.action and cfg.action.opening_deg_s == 3000
    else:
        with pytest.raises(ValueError, match="reviewed opening or closing speed limit"):
            cfg.validate_profile(profile)


@pytest.mark.parametrize("actor_speed", [-240.0, 240.0])
@pytest.mark.parametrize(
    ("stage", "residual"), [("evaluate_bc", False), ("evaluate_sac", False), ("evaluate_sac", True)]
)
def test_frozen_speed_in_degrees_is_projected_then_safety_checked(monkeypatch, actor_speed, stage, residual):
    control, observation = _control()
    observation = replace(observation, sequences=np.array([1]))
    cfg = control.config
    control.config = replace(
        cfg,
        reward=replace(cfg.reward, interval_clock="decision_v3"),
        session=replace(cfg.session, frozen_only=True, proposal_limit_deg_s=2.0),
    )
    control.settings = control.config.session
    control.stage = stage
    control.eval_policy = SimpleNamespace(
        version="frozen",
        actor="actor",
        normalization=None,
        scale=cfg.action,
        contract={"policy_kind": "residual" if residual else "full"},
    )
    control.bc = SimpleNamespace(actor="parent", normalization=None, scale=cfg.action)
    control.builder = SimpleNamespace(build=lambda _: observation)
    parent_speed = -2 * actor_speed if residual else 0.0
    monkeypatch.setattr(
        "lerobot.force_rl.online.predict_speed",
        lambda actor, *_, **__: parent_speed if actor == "parent" else actor_speed,
    )
    teacher = tracking_teacher()
    submit(teacher, teacher.propose(inputs(0.2)))
    start = inputs(0.7, dt=0.025)
    proposal = teacher.propose(start)
    row = {"close_sign": 1, "joint_feedback_max_age_ms": 100, "force_max_age_ms": 100}
    after = control.propose(row, proposal, True)
    sign = 1 if actor_speed + parent_speed > 0 else -1
    assert row["rl_prediction"]["actor_proposal_deg_s"] == actor_speed
    assert row["rl_prediction"]["speed_deg_s"] == actor_speed + parent_speed
    assert after.delta_raw_deg == pytest.approx(sign * 2.0 * 0.020)
    assert after.u_raw_deg_s == pytest.approx(sign * 1.6)
    safety = SafetySupervisor(
        SafetyConfig.fake(max_close_speed_deg_s=2, max_open_speed_deg_s=3, acceleration_limit_deg_s2=None), 1
    )
    decision = safety.apply(start, after, now_ns=start.now_ns)
    assert decision.fault_reason is None and decision.u_limited_deg_s == pytest.approx(after.u_raw_deg_s)
    overload = replace(start, force=replace(start.force, left_N=99))
    assert safety.apply(overload, after, now_ns=start.now_ns).fault_reason == "left_force_hard_limit"
