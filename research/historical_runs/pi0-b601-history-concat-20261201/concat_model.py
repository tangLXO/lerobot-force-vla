"""B601 state-fusion ablation sharing C's native history encoder and all trainable tensor shapes."""

import json
import weakref
from types import MethodType

import torch
from comparison import learned_tensors, tensor_hash
from history_tools import HERE as C_RUN
from history_tools import open_model
from lerobot.policies.pi0.modeling_pi0 import PI0Policy
from lerobot.utils.constants import OBS_STATE
from torch import nn
from torch.nn import functional as F

FEATURE_KEY = "b601_concat_history"
HISTORY_DIM = 18


class PooledHistoryReadout(nn.Module):
    """Return native pooled features; the shared projection weight is consumed by the fused affine layer."""

    def __init__(self, native_projection):
        super().__init__()
        assert (
            native_projection.in_features == HISTORY_DIM
            and native_projection.bias is None
        )
        self.weight = native_projection.weight

    def forward(self, pooled):
        return pooled


class ConcatStateProjection(nn.Module):
    """One affine map over [original padded state, native force features], yielding one expert token."""

    def __init__(self, original, history_readout):
        super().__init__()
        self.weight = original.weight
        self.bias = original.bias
        self.out_features = original.out_features
        # Keep the history block under its original encoder parameter name and register it only once.
        self._history_readout = weakref.ref(history_readout)

    def forward(self, concatenated):
        history_weight = self._history_readout().weight
        assert concatenated.shape[-1] == self.weight.shape[1] + history_weight.shape[1]
        return F.linear(
            concatenated, torch.cat((self.weight, history_weight), dim=1), self.bias
        )


def prepare_concat_state(policy, batch):
    if "tactile_history_token" in batch:
        raise ValueError(
            "The state-concat policy takes history solely as part of its state."
        )
    state = PI0Policy.prepare_state(policy, batch)
    features = batch[FEATURE_KEY]
    assert features.shape == (state.shape[0], HISTORY_DIM)
    return torch.cat((state, features.to(state)), dim=1)


def with_concat_history(batch, features):
    """Allow single/mixed native windows; unavailable history contributes a zero feature block."""
    state = batch[OBS_STATE]
    if isinstance(features, (list, tuple)):
        features = torch.cat(
            [
                item if item is not None else state.new_zeros(1, HISTORY_DIM)
                for item in features
            ],
            dim=0,
        )
    if features is None:
        features = state.new_zeros(state.shape[0], HISTORY_DIM)
    assert features.shape == (state.shape[0], HISTORY_DIM)
    return {**batch, FEATURE_KEY: features}


def open_concat_model(cfg, train_stats):
    policy, base_hash = open_model(cfg, train_stats)
    reference = json.loads((C_RUN / "training.json").read_text())
    encoder = policy.history_encoder
    initial = tensor_hash(learned_tensors(policy))
    encoder.projection = PooledHistoryReadout(encoder.projection)
    policy.model.state_proj = ConcatStateProjection(
        policy.model.state_proj, encoder.projection
    )
    policy.prepare_state = MethodType(prepare_concat_state, policy)
    heads = learned_tensors(policy)
    assert tensor_hash(heads) == initial
    assert base_hash == reference["common_base_initial_sha"]
    assert {key: list(value.shape) for key, value in heads.items()} == reference[
        "parameters"
    ]
    assert (
        tensor_hash(dict(encoder.named_parameters()))
        == reference["encoder_param_initial_sha"]
    )
    assert sum(p.numel() for p in encoder.parameters()) == 18_912
    return policy, base_hash


@torch.no_grad()
def verify_fusion(policy, clean, window, anchor):
    """Test equivalence to C's encoder, separate gradients' destinations, and the number of expert slots."""
    from lerobot.policies.pi0.tactile_history import NativeForceHistoryEncoder

    encoder = policy.history_encoder
    projection = policy.model.state_proj
    z = encoder(window, anchor)
    assert z is not None
    original = NativeForceHistoryEncoder(
        encoder.mean, encoder.denominator, 0, projection.out_features
    )
    original.to(encoder.mean.device)
    original.load_state_dict(encoder.state_dict())
    shared_token = original(window, anchor)
    reconstructed = F.linear(z, encoder.projection.weight)
    torch.testing.assert_close(reconstructed, shared_token, rtol=0, atol=0)
    x = policy.prepare_state(with_concat_history(clean, z))
    assert x.shape == (1, 50) and torch.equal(x[:, 32:], z)
    s = PI0Policy.prepare_state(policy, clean)
    assert torch.equal(x[:, :32], s)
    expected = F.linear(s, projection.weight, projection.bias) + shared_token
    fused = projection(x)
    torch.testing.assert_close(fused, expected, rtol=1e-4, atol=1e-5)
    x_missing = policy.prepare_state(with_concat_history(clean, None))
    torch.testing.assert_close(
        projection(x_missing),
        F.linear(s, projection.weight, projection.bias),
        rtol=1e-4,
        atol=1e-5,
    )
    dummy_actions = x.new_zeros(1, 50, policy.config.max_action_dim)
    embeds, pads, _, _ = policy.model.embed_suffix(x, dummy_actions, x.new_ones(1))
    assert embeds.shape[:2] == pads.shape == (1, 51)
    torch.testing.assert_close(embeds[:, 0], fused, rtol=0, atol=0)
    return {
        "encoder_equivalence_error": float((reconstructed - shared_token).abs().max()),
        "block_affine_max_error": float((fused - expected).abs().max()),
        "state_width": x.shape[-1],
        "expert_suffix_slots": embeds.shape[1],
        "history_parameter_count": sum(p.numel() for p in encoder.parameters()),
    }
