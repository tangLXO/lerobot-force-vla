"""Exercise native timing, resets and causal reconstruction."""

from dataclasses import replace

import numpy as np
import pytest

from lerobot.force_rl.observations import DecisionState, ObservationBuilder, ObservationConfig
from lerobot.sensors import SensorSample

MS = 1_000_000


def _sample(seq, timestamp_ms, arrival_ms, *, valid=True):
    return SensorSample(
        sequence=seq,
        timestamp_ns=timestamp_ms * MS,
        arrival_timestamp_ns=arrival_ms * MS,
        values={"left.normal_force": 2.0, "right.normal_force": 3.0} if valid else {},
        is_valid=valid,
        status="ok" if valid else "timeout",
        error=None if valid else "read timed out",
    )


def _decision(anchor_ms):
    return DecisionState(
        anchor_ns=anchor_ms * MS,
        target_N=3,
        q_measured_deg=130,
        q_prev_sent_deg=129,
        previous_speed_deg_s=-0.5,
        dt_s=0.02,
        target_changed_ns=(anchor_ms - 8) * MS,
        close_sign=-1,
        in_contact=True,
        feedback_received_ns=(anchor_ms - 1) * MS,
        feedback_max_age_ms=10,
        force_max_age_ms=10,
    )


def test_native_observation_matches_incremental_delivery():
    samples = [
        _sample(1, 500, 500),
        _sample(2, 891, 891, valid=False),
        _sample(3, 895, 895),
        _sample(4, 890, 897),
        _sample(5, 903, 899),  # measured beyond the first decision
        _sample(6, 898, 904),  # published beyond the first decision
    ]
    online, offline = ObservationBuilder(), ObservationBuilder()
    offline.extend(samples)
    online.extend(samples[:5])
    first = online.build(_decision(900))
    reference = offline.build(_decision(900))
    assert first.sequences.tolist() == [4, 2, 3]
    assert first.window_count == 3
    assert first.window_start_ns == 500 * MS
    assert first.latest_valid_age_s == 0.005
    np.testing.assert_allclose(first.history[:, 2], [0, 0.001, 0.004])
    np.testing.assert_allclose(first.history[:, 3], [0.010, 0.009, 0.005])
    np.testing.assert_array_equal(first.history[1, [0, 1, 4]], [0, 0, 0])
    np.testing.assert_array_equal(first.history, reference.history)
    np.testing.assert_array_equal(first.state, reference.state)
    online.append(samples[-1])
    updated = online.build(_decision(905))
    assert updated.sequences.tolist() == [4, 2, 3, 6, 5]
    assert not updated.history.flags.writeable
    assert not updated.state.flags.writeable


def test_translation_target_change_and_history_reset():
    builder = ObservationBuilder()
    builder.extend([_sample(41, 893, 894), _sample(42, 898, 899)])
    decision = _decision(900)
    original = builder.build(decision)
    translated = builder.build(replace(decision, q_measured_deg=1130, q_prev_sent_deg=1129))
    np.testing.assert_array_equal(original.state, translated.state)
    target = builder.build(replace(decision, target_N=5, target_changed_ns=900 * MS))
    assert target.state[0] == 5
    assert target.state[5] == 0
    np.testing.assert_array_equal(target.history, original.history)

    builder.reset(900 * MS, "reconnect")
    builder.extend([_sample(0, 899, 901), _sample(1, 901, 902)])
    after = builder.build(_decision(903))
    assert after.sequences.tolist() == [1]
    assert after.reset_reason == "reconnect"


def test_freshness_is_checked_without_feedback_age_feature():
    builder = ObservationBuilder()
    builder.append(_sample(7, 898, 899))
    decision = _decision(900)
    assert builder.build(decision).state[-1] == 0
    with pytest.raises(ValueError, match="Joint feedback is stale"):
        builder.build(replace(decision, feedback_received_ns=889 * MS))
    with pytest.raises(ValueError, match="causal monotonic"):
        builder.build(replace(decision, feedback_received_ns=901 * MS))
    with pytest.raises(ValueError, match="No fresh causal force"):
        builder.build(_decision(909))
    age = ObservationBuilder(ObservationConfig(use_feedback_age=True))
    age.append(_sample(7, 898, 899))
    assert age.build(decision).state[-1] == pytest.approx(0.001)
