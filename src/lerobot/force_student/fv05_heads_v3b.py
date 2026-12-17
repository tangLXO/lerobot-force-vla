"""Training-only FV05 v3b heads. Deployment uses the original stateless FV04 action contract."""

from __future__ import annotations

import copy

import torch
from torch import nn
from torch.nn import functional

from .fv04 import COLUMNS, N_STATE, RELATIVE, FeedbackNet, Scales


def _head(width: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, outputs))


class JointFeedback(nn.Module):
    """A single physical-feedback policy, with auxiliary heads excluded from control."""

    def __init__(self, base: FeedbackNet, context_size: int, *, history: bool = False, local: bool = False):
        """Register the original policy and every auxiliary parameter before optimization."""
        super().__init__()
        if base.normalization != RELATIVE or base.method != "MLP-Summary":
            raise ValueError("Expected the frozen D-Summary S0")
        self.history = history
        if history:
            # Reuse original eight causal bins and validity bits. No change to the wire contract.
            scales = Scales(base.mean, base.std, float(base.offset), float(base.scale))
            with torch.random.fork_rng(devices=[]):
                actor = FeedbackNet("MLP-History", scales, normalization=RELATIVE)
            actor.load_state_dict(base.state_dict(), strict=True)
            with torch.no_grad():
                actor.action[0].weight[:, N_STATE:].zero_()
            self.actor = actor
        else:
            self.actor = copy.deepcopy(base)
        self.actor.train().requires_grad_(True)
        self.c = nn.Parameter(torch.zeros(128))
        # The first fit produced a nearly uniform opening shift. Allow the same q to have
        # opposite effects at different contacts. A diagonal term folds into the second layer.
        self.local = nn.Parameter(torch.zeros(128)) if local else None
        self.force = _head(130, 6)
        self.value = _head(128 + context_size, 1)
        self.quality = _head(128 + context_size + 2, 1)

    def first(self, x: torch.Tensor, *, physical: bool = False):
        """Encode the current state, optionally hiding explicit target and error."""
        z = self.actor.normalize(x)
        if physical:
            z = z.clone()
            z[:, [COLUMNS.index("target_N"), COLUMNS.index("error_N")]] = 0
        return self.actor.action[1](self.actor.action[0](z))

    def forward(self, x: torch.Tensor, q: torch.Tensor | float):
        """Predict one signed angle increment per state under the requested threshold."""
        if x.ndim != 2 or x.shape[1] != len(COLUMNS):
            raise ValueError("v3b expects B x 79 observations")
        h = self.first(x)
        layers = self.actor.action
        if isinstance(q, torch.Tensor) and q.ndim:
            if q.numel() != len(h):
                raise ValueError("One ex ante threshold per decision required")
            offset = self.c if self.local is None else self.c + h * self.local
            y = layers[2](h) + q.detach().reshape(-1, 1).to(h) * offset
        else:
            # Scalar inference uses the same order of operations as the exported policy.
            # Moving the add after GEMM can flip a float32 position packet near a bin boundary.
            weight = layers[2].weight
            if self.local is not None:
                weight = weight + torch.diag(float(q) * self.local)
            y = functional.linear(h, weight, layers[2].bias + float(q) * self.c)
        return layers[4](layers[3](y)).squeeze(-1) * self.actor.scale + self.actor.offset

    def predict_force(self, x, submitted):
        """Predict normalized changes of both fingers conditional on the actual submission."""
        h = self.first(x, physical=True)
        target = self.actor.normalize(x)[:, COLUMNS.index("target_N"), None]
        action = (submitted.detach().reshape(-1, 1).to(h) - self.actor.offset) / self.actor.scale
        return self.force(torch.cat((h, target, action), dim=1)).view(-1, 3, 2)

    def predict_values(self, x, context, option):
        """Estimate the local state return and the selected option return separately."""
        h = self.first(x)
        state = torch.cat((h, context.detach().to(h)), dim=1)
        value = self.value(state).squeeze(-1)
        quality = self.quality(torch.cat((state, option.detach().to(h)), dim=1)).squeeze(-1)
        if value.shape != quality.shape or value.shape != (len(x),):
            raise ValueError("Unsafe auxiliary value shape")
        return value, quality

    @torch.no_grad()
    def deploy(self, q: float) -> FeedbackNet:
        """Fold a constant request into an independent action-only copy exactly once."""
        if not 0 <= q <= 0.75:
            raise ValueError("Untrained deployment condition")
        result = copy.deepcopy(self.actor).eval().requires_grad_(False)
        result.action[2].bias.add_(self.c * q)
        if self.local is not None:
            result.action[2].weight.diagonal().add_(self.local * q)
        return result


def force_loss(prediction, labels, valid, center, scale):
    """Average only available horizons on both fingers in training-fold units."""
    if labels.shape != prediction.shape or valid.shape != labels.shape[:2]:
        raise ValueError("Force shape or horizon mask mismatch")
    mask = valid[..., None].expand_as(labels)
    if not mask.any():
        return None
    expected = (labels[mask] - center.expand_as(labels)[mask]) / scale.expand_as(labels)[mask]
    return functional.smooth_l1_loss(prediction[mask], expected)


def value_loss(v, q, g):
    """Match scalar V and Q to the realized return without implicit broadcasting."""
    if v.shape != q.shape or v.shape != g.shape or g.ndim != 1:
        raise ValueError("No broadcasting of value labels")
    return functional.smooth_l1_loss(v, g) + functional.smooth_l1_loss(q, g)
