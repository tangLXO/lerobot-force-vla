"""Check physical decoding, native capabilities and the boundary of the local 50 Hz Owner clock."""

from dataclasses import replace

import numpy as np
import pytest

from examples.force_teacher.stage8.adapters import (
    AXES,
    JOINTS,
    AdapterObservation,
    MockDeltaAdapter,
    NativeVLAAdapter,
)
from lerobot.force_control.async_plan import PERIOD_NS, AsyncExecution, Attempt, Observation
from lerobot.force_student.portable_feedback import (
    FORCE_DEFINITION,
    FeedbackContract,
    LatentSpace,
    PortableCondition,
    PortableTask,
)
from lerobot.force_student.task_condition import TaskCondition


def source_frame():
    """A measured joint source with two distinct image channels."""
    scope = Attempt("controlled", 3, "grasp", 1, "bottle")
    source = Observation(scope, 7, 1_000_000_000, (1.0, 2.0, 3.0, 4.0, 5.0, 6.0))
    rgb = {k: np.full((480, 640, 3), val, np.uint8) for k, val in (("front", 7), ("wrist", 2))}
    return AdapterObservation(source, -220.0, rgb, "Take the bottle at 5 N")


def test_variable_horizon_reversed_radians_and_source_bound_queue_expiry():
    """Seven 40 ms slots become fourteen covered ticks, with no trailing invented action."""
    obs = source_frame()
    chunk = MockDeltaAdapter(slots=7).predict(obs)
    plan = chunk.to_brain_chunk()
    assert (plan.arm.attempt, plan.arm.sequence, plan.arm.plan_start_ns) == (
        obs.source.attempt,
        7,
        obs.source.captured_ns,
    )
    assert len(plan.arm.arm_deg) == 14 and plan.arm.arm_deg[0] == plan.arm.arm_deg[1]
    expected = np.array(obs.source.arm_deg) + 7 * np.rad2deg(np.arange(6, 0, -1) * 0.00001)
    np.testing.assert_allclose(plan.arm.arm_deg[-1], expected)
    queue = AsyncExecution(obs.source.attempt, grant_age_ns=200_000_000, release_age_ns=200_000_000)
    queue.observe(obs.source, obs.source.captured_ns)
    assert queue.offer_arm(plan.arm, obs.source.captured_ns) == "accepted"
    assert queue.arm_at(obs.source.captured_ns + 14 * PERIOD_NS) is None
    assert plan.intent is None and plan.gripper_deg is None


@pytest.mark.parametrize("change", [{"slot0_offset_ns": PERIOD_NS}, {"period_ns": 30_000_000}])
def test_owner_rejects_time_grid_with_uncovered_or_fractional_source_slots(change):
    """Unsupported times cannot create an apparently fresh source or padding command."""
    chunk = replace(MockDeltaAdapter().predict(source_frame()), **change)
    with pytest.raises(ValueError, match="source-aligned"):
        chunk.to_brain_chunk()


def test_synthetic_semantics_keep_source_and_never_become_teacher_ground_truth():
    """Only deliberately configured mock C1 is a predicted capability in this fixture."""
    chunk = MockDeltaAdapter(predicted_target_N=5.0).predict(source_frame())
    assert chunk.to_brain_chunk().intent.producer == chunk.model_id
    with pytest.raises(ValueError, match="ground truth"):
        replace(chunk, model_intent=replace(chunk.model_intent, condition=TaskCondition("C0", 5.0)))
    with pytest.raises(ValueError, match="producer and source"):
        replace(chunk, model_intent=replace(chunk.model_intent, source_ns=0))


def test_public_task_schema_preserves_missing_outputs_and_external_scope_expiry():
    """A separate oracle cannot inherit the backbone's origin or outlive its original source."""
    chunk = MockDeltaAdapter().predict(source_frame())
    stamp = chunk.source.captured_ns
    own = chunk.portable_task(valid_until_ns=stamp + 20)
    assert (
        own.condition
        is own.grasp_probability
        is own.release_probability
        is own.support
        is own.opening
        is None
    )
    condition = PortableCondition("C0", "teacher-label", 5.0, FORCE_DEFINITION)
    external = replace(
        own, stamp=replace(own.stamp, producer="other-measured-condition"), condition=condition
    )
    parsed = PortableTask.from_payload(external.to_payload())
    assert chunk.external_task(parsed, now_ns=stamp + 20) == external
    for other, now in (
        (external, stamp + 21),
        (replace(external, stamp=replace(external.stamp, sequence=8)), stamp),
        (replace(external, stamp=replace(external.stamp, producer=chunk.model_id)), stamp),
    ):
        with pytest.raises(ValueError, match="producer, source identity or lifetime"):
            chunk.external_task(other, now_ns=now)
    with pytest.raises(ValueError, match="incompatible"):
        FeedbackContract("explicit", "delta_deg_per_decision").input_value(
            PortableCondition("C2", "another-model", space=LatentSpace("z8", 8), latent=(0.0,) * 8)
        )


@pytest.mark.parametrize(
    "model,native,width,names", [("V0-pi0-A6", 6, 6, AXES), ("V1-pi05-base", 32, 7, JOINTS)]
)
def test_native_boundary_checks_original_language_all_channels_units_and_source(model, native, width, names):
    """Inject a deterministic backend to test conversion guards independently of billion-parameter models."""
    observation = source_frame()
    raw = np.full((50, native), 0.5, np.float32)

    class Backend:
        identity = {
            "model_id": model,
            "weight_sha256": "fixture",
            "mapped_names": list(names),
            "mean": [1.0] * 6,
            "std": [2.0] * 6,
            "q01": [-8.0] * 7,
            "q99": [8.0] * 7,
            "encoding": "test",
        }
        bad = False

        def forward(self, obs):
            assert obs.instruction == observation.instruction and np.array_equal(obs.state, observation.state)
            physical = (raw + raw + 1.0 + obs.state[:6]) if width == 6 else np.full((50, 7), 4.0)
            return raw, physical + self.bad

    backend = Backend()
    adapter = NativeVLAAdapter(backend)
    chunk = adapter.predict(observation)
    assert chunk.model_intent is None and (chunk.gripper_deg is None) == (width == 6)
    assert chunk.raw.shape == (50, native) and len(chunk.to_arm_reply().arm_deg) == 50
    backend.bad = True
    with pytest.raises(AssertionError):
        adapter.predict(observation)
