"""Experimental, observation-time B601 readouts for a frozen PI0 prefix.

The caller owns task identity, revocation, contact consumption and freshness.
These heads do not advance the action queue or command actuators.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class TaskReadout:
    grasp_authorization_probability: Tensor
    release_permission_probability: Tensor
    target_force_N: Tensor


def pool_prefix(policy, batch, token_ids: Tensor, language_mask: Tensor) -> Tensor:
    """Pool the contextual front, wrist and language tokens of the current observation."""
    from lerobot.policies.common.vla_utils import make_att_2d_masks, prepare_attention_masks_4d

    images, present = policy._preprocess_images(batch)
    if len(images) < 2 or not all(mask.all() for mask in present[:2]):
        raise ValueError("Task readout requires both recorded front and wrist images.")
    embeds, pad, groups = policy.model.embed_prefix(images, present, token_ids, language_mask)
    model = policy.model.paligemma_with_expert
    (hidden, _), _ = model.forward(
        inputs_embeds=[embeds, None],
        attention_mask=prepare_attention_masks_4d(make_att_2d_masks(pad, groups)),
        position_ids=pad.long().cumsum(1) - 1,
        use_cache=False,
    )
    image_tokens = (hidden.shape[1] - token_ids.shape[1]) // len(images)
    front = hidden[:, :image_tokens].mean(1)
    wrist = hidden[:, image_tokens : 2 * image_tokens].mean(1)
    language = hidden[:, -token_ids.shape[1] :]
    pooled = (language * language_mask.unsqueeze(-1)).sum(1) / language_mask.sum(1, keepdim=True)
    return torch.cat([F.layer_norm(x.float(), (x.shape[-1],)) for x in (front, wrist, pooled)], dim=-1)


def text_token_features(policy, token_ids: Tensor, mask: Tensor) -> Tensor:
    """Encode only the raw tokenized sentence, preserving token identity and word order."""
    from lerobot.policies.common.vla_utils import make_att_2d_masks, prepare_attention_masks_4d

    model = policy.model.paligemma_with_expert
    embeddings = model.embed_language_tokens(token_ids)
    (context, _), _ = model.forward(
        inputs_embeds=[embeddings, None],
        attention_mask=prepare_attention_masks_4d(make_att_2d_masks(mask, torch.zeros_like(mask))),
        position_ids=mask.long().cumsum(1) - 1,
        use_cache=False,
    )
    return torch.cat([F.layer_norm(x.float(), (x.shape[-1],)) for x in (embeddings, context)], dim=-1)


class TaskPermissionHeads(nn.Module):
    """Independent binary supervision for currently valid grasp and release permission."""

    def __init__(self, observation_width: int):
        super().__init__()
        self.register_buffer("center", torch.zeros(observation_width))
        self.register_buffer("scale", torch.ones(observation_width))
        self.grasp = nn.Linear(observation_width, 1)
        self.release = nn.Linear(observation_width, 1)

    def forward(self, observations: Tensor) -> Tensor:
        inputs = (observations - self.center) / self.scale
        return torch.cat([self.grasp(inputs), self.release(inputs)], dim=-1)


class NumericForceHead(nn.Module):
    """Learn token attention and a scalar in newtons using sentence-level supervision."""

    def __init__(self, token_width: int):
        super().__init__()
        self.attend = nn.Linear(token_width, 1)
        self.value = nn.Sequential(nn.Linear(token_width, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, tokens: Tensor, mask: Tensor) -> Tensor:
        scores = self.attend(tokens).squeeze(-1).masked_fill(~mask, float("-inf"))
        return (scores.softmax(-1) * self.value(tokens).squeeze(-1)).sum(-1)


@torch.inference_mode()
def predict_task_now(policy, batch, history_features, permissions, numeric) -> TaskReadout:
    """Input is the processed *source* observation. None selects the current-force control."""
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

    ids, mask = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK].bool()
    scene = pool_prefix(policy, batch, ids, mask)
    inputs = [scene, batch[OBS_STATE], batch["observation.tactile"]]
    if history_features is not None:
        inputs.append(history_features)
    grasp, release = permissions(torch.cat(inputs, -1)).sigmoid().unbind(-1)
    force = numeric(text_token_features(policy, ids, mask), mask)
    return TaskReadout(grasp, release, force)
