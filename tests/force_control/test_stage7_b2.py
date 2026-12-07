"""B2's deployment inputs are available before the submitted action being predicted."""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from examples.force_teacher.stage7 import local_b2
from examples.force_teacher.stage7.coordination import FeedbackContext, GripperMeasurement, SubmittedAction
from lerobot.force_control.async_plan import Attempt
from lerobot.force_control.types import ForceObservation
from lerobot.force_student.pilot_experiment import CONDITION_LOCAL_COLUMNS, feature_columns
from lerobot.force_student.task_condition import FeedbackAction, TaskCondition, TaskIntent
from lerobot.sensors.sensor import SensorSample

MS = 1_000_000


@pytest.fixture
def model(tmp_path, monkeypatch):
    slots = feature_columns("B2")
    protocol = {
        "input_slots": [*slots, "gain_B"],
        "visible": {"B2": slots},
        "window_ms": 100,
        "contract_sha256": local_b2.CONTRACT_SHA,
    }
    (tmp_path / "protocol.json").write_text(json.dumps(protocol))
    (tmp_path / "weights").mkdir()
    payload = b"synthetic weight for exercising the adapter"
    (tmp_path / "weights/B2_s42.pt").write_bytes(payload)
    monkeypatch.setattr(local_b2, "WEIGHT_SHA", hashlib.sha256(payload).hexdigest())

    class Model:
        def predict(self, values):
            assert values.shape == (1, 23)
            return np.array([0.375], dtype=np.float32)

    monkeypatch.setattr(local_b2, "load_action_mlp", lambda _: Model())
    return local_b2.FrozenB2(tmp_path)


def sample(measured, arrived, seq, left, valid=True):
    return SensorSample(
        measured * MS,
        seq,
        {"left.normal_force": left, "right.normal_force": left + 1},
        arrived * MS,
        is_valid=valid,
        status="ok" if valid else "synthetic_failure",
        error=None if valid else "injected invalid frame",
    )


def receipt(end, source_time, absolute, delta, source):
    return SubmittedAction(end * MS, (), absolute, -999, source, True, delta, source_time * MS)


@pytest.fixture
def context():
    raw = (
        sample(100, 100, 0, -10),
        sample(140, 141, 1, 2),
        sample(175, 186, 2, 3),
        sample(185, 186, 3, 5),
        sample(188, 189, 4, 12, valid=False),
        sample(190, 202, 5, 12),
        sample(200, 200, 6, 6),
        sample(205, 206, 7, 13),
    )
    positions = (
        GripperMeasurement(140 * MS, 145 * MS, 3, True, 1),
        GripperMeasurement(140 * MS, 159 * MS, 3, True, 1),
        GripperMeasurement(195 * MS, 199 * MS, 2, True, 2),
        GripperMeasurement(198 * MS, 205 * MS, 15, True, 3),
    )
    actions = (
        receipt(150, 145, 3.5, 0.5, "contact_reset"),
        receipt(180, 175, 3.1, 0.4, "force_feedback"),
        receipt(200, 200, 101, 98, "force_feedback"),
        receipt(205, 195, 103, 100, "force_feedback"),
    )
    return FeedbackContext(
        now_ns=200 * MS,
        dt_s=0.017,
        phase="force_feedback",
        condition=TaskCondition("C0", 4),
        tactile=raw,
        raw_tactile=raw,
        current_force=ForceObservation(6, 7, 200 * MS, 200 * MS, 6),
        gripper_deg=2,
        feedback_ns=195 * MS,
        q_prev_sent_deg=3.1,
        close_sign=-1,
        contact_force_threshold_N=0.1,
        action_history=actions,
        gripper_history=positions,
        gripper_sample_is_new=True,
        condition_producer="oracle fixture",
    )


def test_real_interval_and_causal_slots_do_not_use_current_write_or_gain(model, context):
    model.observe(replace(context, now_ns=180 * MS, phase="contact_reset"))
    out = model.predict(context)
    slots = dict(zip(model.slots, model.last_input[0], strict=True))
    assert isinstance(out, FeedbackAction) and out.delta_close_deg == 0.375
    assert out.absolute_target(context.q_prev_sent_deg, context.close_sign) == 2.725
    expected = {
        "control_dt": 0.017,
        "task_force": 4,
        "gain_B": 0,
        "cmd_count": 2,
        "cmd_delta_mean": 0.45,
        "cmd_span_close": 0.4,
        "prev_delta_close": 0.4,
        "pos_count": 2,
        "pos_span_deg": 1,
        "pos_travel_close": 1,
        "native_count": 4,
        "left_now_N": 6,
        "left_since_prev_decision_N": 4,
        "left_change_N": 4,
    }
    for key, value in expected.items():
        assert slots[key] == pytest.approx(value)


def test_cold_start_masks_and_nonzero_reset_command_have_distinct_meanings(model, context):
    reset = receipt(180, 179, 2.1, -1.7, "contact_reset")
    sampleless = replace(context, raw_tactile=(), gripper_history=(), action_history=(reset,))
    slots = dict(zip(model.slots, model.input_for(sampleless)[0], strict=True))
    assert slots["prev_delta_close"] == 0 and slots["cmd_delta_mean"] == pytest.approx(-1.7)
    assert slots["native_count"] == slots["pos_count"] == 0 and slots["cmd_count"] == 1
    assert np.isnan(slots["left_change_N"]) and np.isnan(slots["pos_span_deg"])
    model.reset()
    assert model.previous_anchor is None and model.last_input is None


@pytest.mark.parametrize(
    "change", ["C2", "absent", "release", "future", "ambiguous_delta", "duplicate_receipt"]
)
def test_unusable_context_cannot_propose_a_b2_action(model, context, change):
    ctx = context
    if change == "C2":
        ctx = replace(ctx, condition=TaskCondition("C2", latent=(0.0,) * 8))
    elif change == "absent":
        ctx = replace(ctx, condition=None)
    elif change == "release":
        ctx = replace(ctx, phase="release")
    elif change == "future":
        ctx = replace(ctx, current_force=replace(ctx.current_force, arrival_timestamp_ns=201 * MS))
    elif change == "ambiguous_delta":
        ctx = replace(ctx, action_history=(replace(ctx.action_history[0], delta_close_deg=None),))
    else:
        ctx = replace(ctx, action_history=(ctx.action_history[0], ctx.action_history[0]))
    with pytest.raises(ValueError):
        model.predict(ctx)


def test_predicted_explicit_condition_is_used_directly(model, context):
    ctx = replace(context, condition=TaskCondition("C1", 6.25))
    assert model.input_for(ctx)[0, model.slots.index("task_force")] == 6.25


@pytest.fixture
def condition_folder(tmp_path, monkeypatch):
    (tmp_path / "weights").mkdir()
    hashes, artifacts, examples = {}, [], []
    for kind in ("C1", "C2"):
        name = kind + "_s42"
        payload = (name + " synthetic fixture").encode()
        hashes[kind] = hashlib.sha256(payload).hexdigest()
        (tmp_path / f"weights/{name}.pt").write_bytes(payload)
        artifacts.append({"model": name, "sha256": hashes[kind]})
        task = TaskCondition("C1", 4.0) if kind == "C1" else TaskCondition("C2", latent=tuple(range(8)))
        intent = TaskIntent(
            Attempt("t", 0, "g", 0, "o"), 1, 1, "fixture-encoder", task, "force_feedback", 0.3, 0.0
        )
        examples.append({"local_model": name, "intent": intent.to_payload()})
    (tmp_path / "protocol.json").write_text(
        json.dumps(
            {
                "artifacts": artifacts,
                "task_slots": 8,
                "contract_sha256": local_b2.CONTRACT_SHA,
                "local_columns": CONDITION_LOCAL_COLUMNS,
            }
        )
    )
    (tmp_path / "interface_examples.json").write_text(json.dumps(examples))
    monkeypatch.setattr(local_b2, "CONDITION_WEIGHTS", hashes)

    class Model:
        def predict(self, matrix):
            self.input = matrix
            return np.array([0.25], np.float32)

    monkeypatch.setattr(local_b2, "load_action_mlp", lambda _: Model())
    return tmp_path


@pytest.mark.parametrize("kind", ["C1", "C2"])
def test_condition_heads_use_local_sensor_row_last_real_receipt_and_only_incoming_condition(
    condition_folder, kind, context
):
    head = local_b2.FrozenConditionHead(condition_folder, kind)
    condition = TaskCondition("C1", 4.25) if kind == "C1" else TaskCondition("C2", latent=tuple(range(8)))
    reset = receipt(180, 175, 2.0, -1.7, "contact_reset")
    ctx = replace(context, condition=condition, condition_producer="fixture-encoder", action_history=(reset,))
    action = head.predict(ctx)
    assert action.delta_close_deg == 0.25
    values = head.model.input[0]
    assert values.shape == (28,)
    # Dedicated heads take the previous observed movement even for a reset, with no Teacher-mode label.
    assert values[CONDITION_LOCAL_COLUMNS.index("prev_delta_close")] == pytest.approx(-1.7)
    expected = [4.25, 0, 0, 0, 0, 0, 0, 0] if kind == "C1" else list(range(8))
    np.testing.assert_array_equal(values[-8:], expected)
    with pytest.raises(ValueError, match="condition kind"):
        head.predict(replace(ctx, condition=TaskCondition("C0", 4.25)))
    if kind == "C2":
        with pytest.raises(ValueError, match="latent encoder producer"):
            head.predict(replace(ctx, condition_producer="different-encoder"))


def test_runtime_and_offline_b2_call_the_published_sensor_encoder(model, context, monkeypatch):
    kernel = local_b2.local_feedback_features
    captured = []

    def record(tick, previous, history, *, previous_feedback_delta):
        captured.append((tick, previous, history, previous_feedback_delta))
        return kernel(tick, previous, history, previous_feedback_delta=previous_feedback_delta)

    monkeypatch.setattr(local_b2, "local_feedback_features", record)
    model.observe(replace(context, now_ns=180 * MS, phase="contact_reset"))
    model.predict(context)
    assert len(captured) == 1
    tick, prev, history, previous_feedback_delta = captured[0]
    assert "q_sent_deg" not in tick and "task_force" not in tick and "gain_B" not in tick
    assert int(history["force_mask"].sum()) == 4 and int(history["command_mask"].sum()) == 2
    assert prev == [180 * MS] and previous_feedback_delta == [0.4]
