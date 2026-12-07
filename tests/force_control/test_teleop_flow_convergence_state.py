"""Check deterministic recovery and learning-rate-only branching of flow training."""

import numpy as np
import pytest
import torch

from lerobot.force_student.teleop_flow_convergence_state import ConvergenceState


@pytest.fixture
def train_data():
    """Supply two updates per epoch including both exact and adjacent contact rows."""
    rng = np.random.default_rng(113)
    windows = rng.normal(size=(132, 5, 8))
    windows[..., -1] = 1
    stages = np.repeat(np.arange(4), 33)
    alignments = (stages == 1) & (np.arange(132) % 2 == 0)
    train = [{"x": windows, "y": rng.normal(size=132), "groups": stages, "alignment": alignments}]
    norm = {
        "feature_mean": [0.0] * 7,
        "feature_scale": [1.0] * 7,
        "action_mean": 0.0,
        "action_scale": 1.0,
    }
    return train, norm


def _assert_same_weights(a, b):
    for name, expected in a.model.state_dict().items():
        torch.testing.assert_close(b.model.state_dict()[name], expected, rtol=0, atol=0)


def test_saved_boundary_reproduces_uninterrupted_training(tmp_path, train_data):
    uninterrupted = ConvergenceState(*train_data, seed=43, device="cpu")
    uninterrupted.train_epoch()
    boundary = tmp_path / "resume.pt"
    torch.save(uninterrupted.snapshot(), boundary)
    second = uninterrupted.train_epoch()

    restored = ConvergenceState(*train_data, seed=43, device="cpu")
    restored.restore(torch.load(boundary, weights_only=True))
    assert restored.train_epoch() == second
    _assert_same_weights(uninterrupted, restored)


def test_lower_learning_rate_keeps_identical_draws_and_optimizer_moments(train_data):
    common = ConvergenceState(*train_data, seed=44, device="cpu")
    common.train_epoch()
    boundary = common.snapshot()
    lowered = ConvergenceState(*train_data, seed=44, device="cpu")
    lowered.restore(boundary, learning_rate=0.0003)
    _assert_same_weights(common, lowered)
    assert common.learning_rate == 0.001
    assert lowered.learning_rate == 0.0003
    for key, optim_buffer in lowered.optimizer.state_dict()["state"].items():
        for name, value in optim_buffer.items():
            torch.testing.assert_close(value, boundary["optimizer_state_dict"]["state"][key][name])

    orig, adjusted = common.train_epoch(), lowered.train_epoch()
    assert orig["train_loss"] != adjusted["train_loss"]
    for key in ("sample_order_sha256", "noise_sha256", "flow_time_sha256", "epoch", "batches_per_epoch"):
        assert orig[key] == adjusted[key]
    assert any(
        not torch.equal(value, lowered.model.state_dict()[key])
        for key, value in common.model.state_dict().items()
    )

    replay = ConvergenceState(*train_data, seed=44, device="cpu")
    replay.restore(boundary, learning_rate=0.0003)
    assert replay.train_epoch() == adjusted
    _assert_same_weights(lowered, replay)
