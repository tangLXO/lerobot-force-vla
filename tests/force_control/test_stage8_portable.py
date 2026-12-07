import json
from dataclasses import replace

import pytest

from lerobot.force_control.async_plan import Attempt
from lerobot.force_student.portable_feedback import (
    FORCE_DEFINITION,
    FeedbackContract,
    HistoryReset,
    LatentSpace,
    OpeningReference,
    PortableCondition,
    PortableTask,
    SourceStamp,
    SupportEvidence,
    history_reset,
)


def make_task():
    scope = Attempt("transfer", 1, "physical-1", 2, "cup")
    source = SourceStamp(scope, 4, 40, 90, "adapter_a")
    return PortableTask(
        source,
        "lift",
        "carry",
        "force_feedback",
        0.9,
        None,
        PortableCondition("C1", "model_slot_copy", 3.0, FORCE_DEFINITION, (4, 5)),
    )


def test_changed_target_keeps_only_continuous_physical_and_submitted_history():
    task = make_task()
    a = task.stamp.attempt
    b = replace(a, revision=2)
    assert history_reset(a, b) == HistoryReset(True, False, False)
    assert history_reset(a, a, contact_continuity_lost=True) == HistoryReset(False, True, False)
    assert history_reset(a, a, command_reference_lost=True) == HistoryReset(False, False, True)
    for result in (
        history_reset(a, replace(a, grasp="another")),
        history_reset(a, replace(a, object_id="other")),
        history_reset(a, a, released=True),
        history_reset(a, a, fault=True),
    ):
        assert result == HistoryReset(True, True, True)
    assert task.stamp.valid_at(40, a) and task.stamp.valid_at(90, a)
    assert not task.stamp.valid_at(60, b) and not task.stamp.valid_at(91, a)


def test_action_unit_measured_interval_and_independent_opening_support():
    task = make_task()
    stamp = task.stamp
    evidence = SupportEvidence(replace(stamp, producer="external_support"), "unknown")
    opening = OpeningReference(replace(stamp, producer="opening_head"), -12.0, -13.0, 1)
    msg = replace(task, support=evidence, opening=opening)
    assert PortableTask.from_payload(json.loads(json.dumps(msg.to_payload()))) == msg
    assert opening.opens_from(-12.0) and not opening.opens_from(-15.0)
    with pytest.raises(ValueError, match="another"):
        replace(
            msg, support=replace(evidence, stamp=replace(stamp, attempt=replace(stamp.attempt, revision=3)))
        )
    for dt in (0.014, 0.026):
        kwargs = {"active": stamp.attempt, "now_ns": 60, "dt_s": dt, "predict": lambda obs, goal: 2 * goal}
        inc = FeedbackContract("example", "delta_deg_per_decision").propose(msg, None, **kwargs)
        rate = FeedbackContract("example", "velocity_deg_s").propose(msg, None, **kwargs)
        assert (inc.delta_close_deg, rate.delta_close_deg) == (6.0, 6.0 * dt)
        assert rate.absolute_target(15.0, -1) == 15.0 - 6.0 * dt


@pytest.mark.parametrize("width", [3, 8, 19])
def test_encoder_name_and_width_are_owned_by_the_selected_skill(width):
    space = LatentSpace("projected_space_a", width)
    cond = PortableCondition(
        "C2", "adapter_projection", space=space, latent=tuple(float(i) for i in range(width))
    )
    assert FeedbackContract("model", "delta_deg_per_decision", space).input_value(cond) == cond.latent
    with pytest.raises(ValueError, match="incompatible"):
        FeedbackContract(
            "model", "delta_deg_per_decision", LatentSpace("different_space", width)
        ).input_value(cond)
    with pytest.raises(ValueError, match="C2"):
        replace(cond, target_force_N=5.0)
    with pytest.raises(ValueError, match="mean normal"):
        PortableCondition("C1", "adapter", 7.0, "sum_of_fingers_N")
