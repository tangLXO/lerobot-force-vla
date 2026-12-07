import numpy as np
import pandas as pd
import pytest

from lerobot.force_student.pilot_experiment import (
    conditional_input,
    fit_action_mlp,
    fixed_input,
    load_action_mlp,
    local_feedback_features,
    score_actions,
)


def test_dev_perturbation_cannot_fit_the_normalizer_or_checkpoint(tmp_path):
    x = np.array([[1.0, 0], [3.0, 1], [5.0, 2], [9.0, 4]], dtype=np.float32)
    y = np.array([0.0, 0.2, -0.1, 1.0], dtype=np.float32)
    train = np.array([True, True, True, False])
    fit = fit_action_mlp(x, y, train, steps=3, batch_size=2)
    x[-1], y[-1] = 1e6, -1000.0
    alternate = fit_action_mlp(x, y, train, steps=3, batch_size=2)
    np.testing.assert_array_equal(fit.center, [3.0, 1.0])
    np.testing.assert_array_equal(fit.predict(x), alternate.predict(x))
    saved = tmp_path / "action.pt"
    fit.save(saved)
    np.testing.assert_array_equal(fit.predict(x), load_action_mlp(saved).predict(x))


def test_deadband_and_hidden_slots():
    frame = pd.DataFrame({"position": [1.0, 2.0], "force": [2.0, 5.0]})
    actual = fixed_input(frame, ["position", "force"], ["position"])
    assert actual.tolist() == [[1.0, 0.0], [2.0, 0.0]]
    result = score_actions([-0.021, 0.02, 0.5], [0.021, 0.019, 0.03])
    assert result["n_active"] == 2
    assert result["opposite_active"] == 1
    assert result["active_direction_accuracy"] == 0.5


def test_single_decision_needs_only_sensors_prior_receipts_and_task_payload():
    current = pd.DataFrame(
        [
            {
                "close_sign": -1,
                "force_left_N": 1.1,
                "force_right_N": 0.8,
                "current_force_valid": True,
                "current_position_valid": True,
                "q_measured_deg": 12.0,
                "q_prev_sent_deg": 11.5,
                "dt_control_s": 0.02,
            }
        ]
    )
    valid = np.array([[True, True]])
    history = {
        "command": np.array([[12.0, 11.5]]),
        "command_delta": np.array([[0.3, 0.5]]),
        "command_mask": valid,
        "position": np.array([[12.5, 12.0]]),
        "position_mask": valid,
        "force": np.array([[[0.8, 0.6], [1.1, 0.8]]]),
        "force_mask": valid,
        "force_time_ns": np.array([[8, 18]]),
        "force_arrival_ns": np.array([[9, 19]]),
    }
    local = local_feedback_features(current, [10], history)
    assert local.lead_close.iat[0] == local.prev_delta_close.iat[0] == 0.5
    assert local.left_since_prev_decision_N.iat[0] == pytest.approx(0.3)
    np.testing.assert_array_equal(conditional_input(local, target_N=3)[0, -8:], [3, 0, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(conditional_input(local, latent=np.arange(8))[0, -8:], np.arange(8))
    with pytest.raises(ValueError, match="either"):
        conditional_input(local, target_N=3, latent=np.arange(8))
    with pytest.raises(ValueError, match="eight-dimensional"):
        conditional_input(local, latent=np.arange(8).reshape(2, 4))
