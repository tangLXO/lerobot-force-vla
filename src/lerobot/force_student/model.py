"""The two scalar-action force-student networks."""

import torch
from torch import nn

from .data import FEATURES


def make_mlp_head(width: int) -> nn.Sequential:
    """Shared scalar-action head for current features or a fixed-size history encoding."""
    return nn.Sequential(nn.Linear(width, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))


class ForceStudent(nn.Module):
    """Predict one normalized gripper reference velocity per window."""

    def __init__(self, model_type, *, features=FEATURES):
        """Build the current-sample MLP or the temporal GRU."""
        super().__init__()
        self.model_type = model_type
        self.features = tuple(features)
        width = len(self.features) + 1
        if model_type == "mlp":
            self.head = make_mlp_head(width)
        elif model_type == "gru":
            self.gru = nn.GRU(width, 128, batch_first=True)
            self.head = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1))
        else:
            raise ValueError(f"Unknown model: {model_type}")

    def forward(self, inputs):
        """Consume [batch, time, features] with a fresh hidden state for every window."""
        if self.model_type == "gru":
            _, hidden = self.gru(inputs)
            return self.head(hidden[0]).squeeze(-1)
        return self.head(inputs[:, -1]).squeeze(-1)


def resolve_device(name):
    """Respect the requested device and report CUDA incompatibility explicitly."""
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable in torch {torch.__version__}")
    return device
