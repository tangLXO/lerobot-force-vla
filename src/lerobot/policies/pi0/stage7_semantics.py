"""Observation-time task readouts for the stage-seven B601 pilot."""

import re

import torch
from torch import Tensor, nn

from lerobot.force_student.task_condition import TASK_LATENT_WIDTH, TaskCondition

from .task_permissions import text_token_features


@torch.inference_mode()
def prepare_instruction(policy, tokenizer, instructions: list[str]) -> tuple[Tensor, Tensor]:
    """Encode new raw instructions with the same frozen PI0 text tower used in training."""
    raw = [text.rstrip("\n") + "\n" for text in instructions]
    if any(len(ids) > 48 for ids in tokenizer(raw, truncation=False).input_ids):
        raise ValueError("The complete task instruction must fit the 48-token pilot context")
    tokens = tokenizer(raw, max_length=48, padding="max_length", truncation=True, return_tensors="pt")
    device = next(policy.parameters()).device
    ids, mask = tokens.input_ids.to(device), tokens.attention_mask.to(device).bool()
    # Float16 storage matches the archived source features before the small float32 head.
    return text_token_features(policy, ids, mask)[:, :, ::16].to(torch.float16).float(), mask


class LanguageConditionHead(nn.Module):
    """Score both possible objects from unmasked, frozen PI0 token features."""

    def __init__(self, width: int = 256):
        super().__init__()
        self.token = nn.Linear(width, 32)
        self.attend = nn.Linear(32, 2)
        self.encode = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, TASK_LATENT_WIDTH))
        self.force = nn.Linear(TASK_LATENT_WIDTH, 1)
        self.roles = nn.Linear(TASK_LATENT_WIDTH, 5)

    def forward(self, tokens: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if tokens.ndim != 3 or tokens.shape[:2] != mask.shape or not mask.any(dim=1).all():
            raise ValueError("Every instruction requires at least one visible token")
        hidden = torch.nn.functional.silu(self.token(tokens))
        scores = self.attend(hidden).masked_fill(~mask[..., None], -torch.inf)
        selected = torch.einsum("blo,blh->boh", scores.softmax(1), hidden)
        summary = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        latent = self.encode(torch.cat([selected, summary[:, None].expand_as(selected)], -1))
        return self.force(latent).squeeze(-1), latent, self.roles(latent)

    @torch.inference_mode()
    def source_conditions(self, tokens: Tensor, mask: Tensor, visual_object_probabilities: Tensor):
        """Build the shared C1 and C2 payloads for a single source observation."""
        if (
            len(tokens) != 1
            or visual_object_probabilities.shape != (2,)
            or not visual_object_probabilities.isfinite().all()
        ):
            raise ValueError("Expected one instruction and two visual object scores")
        force, latent, _ = self(tokens, mask)
        chosen = int(visual_object_probabilities.argmax())
        value = float(force[0, chosen])
        explicit = TaskCondition("C1", target_force_N=value) if value >= 0 else None
        return explicit, TaskCondition("C2", latent=tuple(latent[0, chosen].tolist()))


class ObservationIntentHead(nn.Module):
    """Independent source-time grasp and release scores; contact belongs to the Owner."""

    def __init__(self, width: int, outputs: int = 2):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.head = nn.Sequential(nn.Linear(width, 24), nn.SiLU(), nn.Linear(24, outputs))

    def forward(self, physical_and_visual: Tensor) -> Tensor:
        return self.head((physical_and_visual - self.center) / self.scale)


_FORCE = re.compile(r"(?<![\w.])([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*(?:newtons?\b|N\b)", re.I)
_OBJECT = re.compile(r"\b(bottle|plush(?:\s+toy)?|toy)\b", re.I)
_BREAK = re.compile(r"\b(?:and|then|before|after|but)\b|[,;]|\.(?=\s|$)", re.I)


def parse_bound_force(instruction: str, observed_object: int) -> float | None:
    """Pair an explicit newton value with its named object in the same clause."""
    if observed_object not in (0, 1):
        raise ValueError("Expected the visually selected bottle (0) or plush (1)")
    assigned = []
    for clause in _BREAK.split(instruction):
        units = _FORCE.findall(clause)
        objects = {int(match[0].lower() != "bottle") for match in _OBJECT.finditer(clause)}
        if objects == {observed_object} and len(units) == 1:
            assigned.append(float(units[0]))
    values = set(assigned)
    return values.pop() if len(values) == 1 else None
