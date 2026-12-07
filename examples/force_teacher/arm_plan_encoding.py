"""B601 six-arm-axis plan coordinates, always referenced to the source observation."""

from __future__ import annotations

import torch
from torch import Tensor


def _arm_reference(source_deg: Tensor, center_deg: Tensor, relative: bool) -> Tensor:
    if source_deg.ndim != 2 or source_deg.shape[-1] != 7 or center_deg.shape != (7,):
        raise ValueError("Expected seven recorded B601 angles per source and per center")
    if relative:
        return torch.cat((source_deg[:, :6], center_deg[6:].expand(len(source_deg), 1)), dim=1)
    return center_deg.expand_as(source_deg)


def encode_plan(
    target_deg: Tensor, source_deg: Tensor, center_deg: Tensor, scale_deg: Tensor, *, relative: bool
) -> Tensor:
    """Use the same training-axis scales for both treatments. The gripper stays absolute."""
    reference = _arm_reference(source_deg, center_deg, relative)
    return (target_deg - reference[:, None, :]) / scale_deg


def decode_plan(
    plan: Tensor, source_deg: Tensor, center_deg: Tensor, scale_deg: Tensor, *, relative: bool
) -> Tensor:
    """Materialize absolute slots on receipt using the immutable source observation."""
    reference = _arm_reference(source_deg, center_deg, relative)
    return plan * scale_deg + reference[:, None, :]


def signed_excursion_loss(clean_estimate: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    """Match six signed, normalized excursions from slot zero. Each source carries equal weight."""
    residual = (clean_estimate - target)[..., :6]
    error = (residual[:, 1:] - residual[:, :1]).square().mean(dim=-1)
    mask = valid[:, 1:] & valid[:, :1]
    return ((error * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)).mean()
