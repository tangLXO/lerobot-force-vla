import json

import pytest

from lerobot.force_control.async_plan import Attempt
from lerobot.force_student.task_condition import FeedbackAction, TaskCondition, TaskIntent


def test_task_identity_and_c2_survive_json():
    attempt = Attempt("pilot", 2, "grasp-2", 1, "routed-object")
    intent = TaskIntent(
        attempt, 12, 900, "frozen-head", TaskCondition("C2", latent=(0.2,) * 8), "force_feedback", 0.8, None
    )
    assert TaskIntent.from_payload(json.loads(json.dumps(intent.to_payload()))) == intent
    with pytest.raises(ValueError, match="version"):
        TaskIntent.from_payload({**intent.to_payload(), "interface_version": "2"})
    with pytest.raises(ValueError, match="no force"):
        TaskCondition("C2", target_force_N=5, latent=(0.2,) * 8)


@pytest.mark.parametrize("sign", [-1, 1])
def test_feedback_decodes_from_submitted_reference(sign):
    assert FeedbackAction(0.5).absolute_target(-17, sign) == -17 + sign * 0.5
