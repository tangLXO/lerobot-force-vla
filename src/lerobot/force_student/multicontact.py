"""Offline multi-contact candidates for the 20-tick B601 GRU."""

import torch
from torch import nn

from .causal import FEATURES
from .model import ForceStudent

MEASURED_FORCE_CHANNELS = (
    "force_left_N",
    "force_right_N",
    "force_mean_N",
    "force_error_N",
    "force_age_s",
    "contact_estimate",
)
REMOVED = tuple(FEATURES.index(name) for name in MEASURED_FORCE_CHANNELS)
VARIANTS = ("total", "ip", "object", "object_ip", "no_force")


class MultiContactGRU(nn.Module):
    """Share the original GRU and predict the entire submitted correction velocity."""

    def __init__(self, variant):
        """Initialize the frozen-baseline topology and the selected added heads."""
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown multi-contact candidate {variant}")
        self.variant = variant
        self.policy = ForceStudent("gru", features=FEATURES)
        self.object_bias = nn.Parameter(torch.zeros(128)) if variant in ("object", "object_ip") else None
        self.ip_head = nn.Linear(128, 2) if variant in ("ip", "object_ip") else None

    def forward(self, windows, object_code=None):
        """Object-conditioned candidates take -1 for bottle or +1 for plush."""
        if self.variant == "no_force":
            windows = windows.clone()
            windows[..., list(REMOVED)] = 0
        _, hidden = self.policy.gru(windows)
        state = hidden[0]
        if self.object_bias is not None:
            if object_code is None or object_code.shape != state.shape[:1]:
                raise ValueError("One explicit object code per observation is required")
            state = state + object_code[:, None] * self.object_bias
        rate = self.policy.head(state).squeeze(-1)
        return rate, self.ip_head(state) if self.ip_head is not None else None

    def local_state_dict(self):
        """Export the unconditioned scalar action head to the existing local inference class."""
        if self.object_bias is not None:
            raise ValueError("A context-conditioned policy requires an explicit object input")
        state = {key: value.detach().cpu().clone() for key, value in self.policy.state_dict().items()}
        if self.variant == "no_force":
            state["gru.weight_ih_l0"][:, list(REMOVED)] = 0
        return state
