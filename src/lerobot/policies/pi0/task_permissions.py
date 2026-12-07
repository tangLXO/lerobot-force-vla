"""Experimental, observation-time B601 readouts for a frozen PI0 prefix.

The caller owns task identity, revocation, contact consumption and freshness.
These heads do not advance the action queue or command actuators.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional


@dataclass(frozen=True)
class TaskReadout:
    grasp_authorization_probability: Tensor
    release_permission_probability: Tensor
    target_force_N: Tensor  # noqa: N815 - B601 interface records newtons explicitly


@dataclass(frozen=True)
class ObservedForceHistory:
    """One queried native window; an unencoded startup window retains its evidence."""

    source_observation_ns: int
    episode_start_ns: int
    valid_samples: int
    encoded: Tensor | None

    @property
    def available(self) -> bool:
        return self.encoded is not None

    @classmethod
    def from_window(cls, encoder, window, source_observation_ns: int, episode_start_ns: int):
        if window is None:
            raise ValueError("A source-anchored, queried tactile window is required.")
        return cls.from_encoded_window(
            window, encoder(window, source_observation_ns), source_observation_ns, episode_start_ns
        )

    @classmethod
    def from_encoded_window(cls, window, encoded, source_observation_ns: int, episode_start_ns: int):
        if window is None or source_observation_ns < episode_start_ns:
            raise ValueError("A source-anchored, queried tactile window is required.")
        times = window.source_timestamp_ns[window.valid_mask]
        count = len(times)
        if not count or (times > source_observation_ns).any():
            raise ValueError("Tactile history needs real samples available at the source observation.")
        # Frozen B consumes at least 17 contiguous samples of the preceding 1.5 s.
        if encoded is None and (count >= 17 or source_observation_ns - episode_start_ns >= 1_500_000_000):
            raise ValueError("A valid B601 history could not be encoded outside the short startup window.")
        if (times <= source_observation_ns - 1_500_000_000).any():
            raise ValueError("Tactile history contains samples outside the source window.")
        return cls(source_observation_ns, episode_start_ns, count, encoded)


def pool_prefix(policy, batch, token_ids: Tensor, language_mask: Tensor) -> Tensor:
    """Pool the contextual front, wrist and language tokens of the current observation."""
    scene, _, _ = encode_task_prefix(policy, batch, token_ids, language_mask, use_cache=False)
    return scene


def encode_task_prefix(policy, batch, token_ids, language_mask, *, use_cache):
    """A single multimodal forward supplies permission features and optional action-expert KV."""
    from lerobot.policies.common.vla_utils import make_att_2d_masks, prepare_attention_masks_4d

    images, present = policy._preprocess_images(batch)
    if len(images) < 2 or not all(mask.all() for mask in present[:2]):
        raise ValueError("Task readout requires both recorded front and wrist images.")
    embeds, pad, groups = policy.model.embed_prefix(images, present, token_ids, language_mask)
    model = policy.model.paligemma_with_expert
    (hidden, _), cache = model.forward(
        inputs_embeds=[embeds, None],
        attention_mask=prepare_attention_masks_4d(make_att_2d_masks(pad, groups)),
        position_ids=pad.long().cumsum(1) - 1,
        use_cache=use_cache,
    )
    image_tokens = (hidden.shape[1] - token_ids.shape[1]) // len(images)
    front = hidden[:, :image_tokens].mean(1)
    wrist = hidden[:, image_tokens : 2 * image_tokens].mean(1)
    language = hidden[:, -token_ids.shape[1] :]
    pooled = (language * language_mask.unsqueeze(-1)).sum(1) / language_mask.sum(1, keepdim=True)
    scene = torch.cat(
        [functional.layer_norm(x.float(), (x.shape[-1],)) for x in (front, wrist, pooled)], dim=-1
    )
    return scene, pad, cache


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
    return torch.cat(
        [functional.layer_norm(x.float(), (x.shape[-1],)) for x in (embeddings, context)], dim=-1
    )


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
def predict_task_now(
    policy, batch, history, permissions, numeric, *, source_observation_ns, prefix_scene=None
) -> TaskReadout:
    """Use the processed source observation and its causally available history.

    A history checkpoint receives the same zero block used in training while
    fewer than one valid convolution window has arrived after startup.
    """
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

    ids, mask = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK].bool()
    scene = pool_prefix(policy, batch, ids, mask) if prefix_scene is None else prefix_scene
    inputs = [scene, batch[OBS_STATE], batch["observation.tactile"]]
    history_width = permissions.grasp.in_features - sum(x.shape[-1] for x in inputs)
    if len(source_observation_ns) != len(scene):
        raise ValueError("Each observation needs its original source timestamp.")
    if history_width:
        if history is None or len(history) != len(scene):
            raise ValueError("History checkpoint requires a measured window for each observation.")
        encoded = []
        for item, anchor in zip(history, source_observation_ns, strict=True):
            if not isinstance(item, ObservedForceHistory) or item.source_observation_ns != int(anchor):
                raise ValueError("Tactile history does not belong to this source observation.")
            age = item.source_observation_ns - item.episode_start_ns
            if (
                age < 0
                or item.valid_samples <= 0
                or (not item.available and (item.valid_samples >= 17 or age >= 1_500_000_000))
            ):
                raise ValueError("Invalid tactile history coverage.")
            features = item.encoded if item.available else scene.new_zeros(1, history_width)
            if features.shape != (1, history_width):
                raise ValueError("History width does not match the trained permission checkpoint.")
            encoded.append(features)
        inputs.append(torch.cat(encoded))
    elif history is not None:
        raise ValueError("Current-force checkpoint takes no tactile history block.")
    grasp, release = permissions(torch.cat(inputs, -1)).sigmoid().unbind(-1)
    force = numeric(text_token_features(policy, ids, mask), mask)
    return TaskReadout(grasp, release, force)
