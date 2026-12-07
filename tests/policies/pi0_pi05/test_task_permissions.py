from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from lerobot.policies.pi0.task_permissions import (
    NumericForceHead,
    ObservedForceHistory,
    TaskPermissionHeads,
    predict_task_now,
)
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE


class TextBackbone(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embed_language_tokens = nn.Embedding(12, width)

    def forward(self, *, inputs_embeds, **kwargs):
        return (inputs_embeds[0], None), None


class TwoCameraPrefix:
    def __init__(self, width):
        self.paligemma_with_expert = TextBackbone(width)

    def embed_prefix(self, images, present, tokens, mask):
        text = self.paligemma_with_expert.embed_language_tokens(tokens)
        pad = torch.cat([*(k[:, None] for k in present), mask], 1)
        return torch.cat([*images, text], 1), pad, torch.zeros_like(pad)


def test_readout_ignores_teacher_answers_and_actions_and_keeps_events_independent():
    torch.manual_seed(42)
    width = 8
    batch = {
        "front": torch.randn(2, 1, width),
        "wrist": torch.randn(2, 1, width),
        OBS_LANGUAGE_TOKENS: torch.tensor([[1, 2, 0], [1, 3, 0]]),
        OBS_LANGUAGE_ATTENTION_MASK: torch.tensor([[True, True, False], [True, True, False]]),
        OBS_STATE: torch.zeros(2, 7),
        "observation.tactile": torch.zeros(2, 2),
    }
    policy = SimpleNamespace(
        model=TwoCameraPrefix(width),
        _preprocess_images=lambda b: (
            [b["front"], b["wrist"]],
            [torch.ones(2, dtype=torch.bool)] * 2,
        ),
    )
    anchors = [100, 200]
    history = [ObservedForceHistory(a, 0, 600, torch.randn(1, 18)) for a in anchors]
    event = TaskPermissionHeads(width * 3 + 9 + 18)
    force = NumericForceHead(width * 2)

    def predict(b, h, timestamps=anchors):
        return predict_task_now(policy, b, h, event, force, source_observation_ns=timestamps)

    clean = predict(batch, history)
    hostile = {
        **batch,
        "observation.force_target": torch.tensor([100.0, -100.0]),
        "action": torch.ones(2, 50, 7),
        "gripper_hold": torch.ones(2, 50),
        "frame_index": torch.tensor([650, 661]),
    }
    altered = predict(hostile, history)
    for field in vars(clean):
        torch.testing.assert_close(getattr(clean, field), getattr(altered, field))
    with torch.no_grad():
        event.release.bias.add_(3)
    released = predict(hostile, history)
    torch.testing.assert_close(
        clean.grasp_authorization_probability, released.grasp_authorization_probability
    )
    torch.testing.assert_close(clean.target_force_N, released.target_force_N)
    assert (released.release_permission_probability > clean.release_permission_probability).all()
    zeroed = [ObservedForceHistory(a, 0, 600, torch.zeros(1, 18)) for a in anchors]
    changed_history = predict(batch, zeroed)
    torch.testing.assert_close(clean.target_force_N, changed_history.target_force_N)
    startup = predict(batch, [ObservedForceHistory(a, 0, 5, None) for a in anchors])
    torch.testing.assert_close(
        startup.release_permission_probability, changed_history.release_permission_probability
    )
    with pytest.raises(ValueError, match="requires a measured"):
        predict(batch, None)
    with pytest.raises(ValueError, match="source observation"):
        predict(batch, history, [101, 200])


def test_startup_requires_an_observed_short_window_and_rejects_late_dropout():
    window = SimpleNamespace(source_timestamp_ns=np.arange(8), valid_mask=np.ones(8, bool))

    def unencoded(w, anchor):
        return None

    measured = ObservedForceHistory.from_window(unencoded, window, 10, 10)
    assert measured.valid_samples == 8 and not measured.available
    with pytest.raises(ValueError, match="real samples"):
        ObservedForceHistory.from_window(unencoded, window, 6, 2)
    with pytest.raises(ValueError, match="outside the short startup"):
        ObservedForceHistory.from_window(unencoded, window, 2_000_000_000, 0)
    with pytest.raises(ValueError, match="queried"):
        ObservedForceHistory.from_window(unencoded, None, 10, 10)


def test_padded_tokens_do_not_set_numeric_force():
    torch.manual_seed(41)
    tokens = torch.randn(2, 8, 16)
    mask = torch.tensor([[True] * 4 + [False] * 4] * 2)
    model = NumericForceHead(16)
    expected = model(tokens, mask)
    tokens[~mask] = 100
    torch.testing.assert_close(model(tokens, mask), expected)
