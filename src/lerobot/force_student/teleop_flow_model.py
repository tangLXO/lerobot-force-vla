"""Conditional flow matching for one offline teleoperation gripper action."""

from __future__ import annotations

import re
from pathlib import Path

import torch
from torch import Tensor, nn

from lerobot.policies.common.flow_matching import euler_integrate

from .teleop_contract import TeleopContract, number

CONTRACT = TeleopContract("trend7", "measured_offset", history=5)
CONTRACT_NAME = "teleop_flow_matching_v1"
DEFAULT_STEPS = 8
HIDDEN_SIZE = 128
GRU_LAYERS = 2
HEAD_SIZE = 64


class FlowGRU(nn.Module):
    """Encode one causal window and generate one normalized position offset."""

    def __init__(self):
        """Initialize the same GRU as the regression baseline before the flow head."""
        super().__init__()
        self.gru = nn.GRU(len(CONTRACT.features) + 1, HIDDEN_SIZE, num_layers=GRU_LAYERS, batch_first=True)
        self.head = nn.Sequential(nn.Linear(HIDDEN_SIZE + 2, HEAD_SIZE), nn.SiLU(), nn.Linear(HEAD_SIZE, 1))

    def encode(self, inputs: Tensor) -> Tensor:
        """Use a fresh recurrent state for each window of shape [batch, 5, 8]."""
        _, hidden = self.gru(inputs)
        return hidden[-1]

    def velocity(self, context: Tensor, noisy: Tensor, time: Tensor) -> Tensor:
        """Predict the flow derivative for one scalar per item in the batch."""
        combined = torch.cat((context, noisy[:, None], time[:, None]), dim=-1)
        return self.head(combined).squeeze(-1)

    @torch.inference_mode()
    def sample(self, context: Tensor, *, steps: int = DEFAULT_STEPS, noise: Tensor | None = None) -> Tensor:
        """Integrate from noise to action with the shared LeRobot solver."""
        if type(steps) is not int or steps <= 0:
            raise ValueError("Flow inference steps must be a positive integer")
        if noise is None:
            noise = context.new_zeros(context.shape[0])
        if (
            noise.shape != (context.shape[0],)
            or noise.device != context.device
            or noise.dtype != context.dtype
        ):
            raise ValueError("Flow noise must contain one scalar per context using the same dtype and device")
        return euler_integrate(lambda x_t, time: self.velocity(context, x_t, time), noise, steps)


def flow_path(action: Tensor, noise: Tensor, time: Tensor) -> tuple[Tensor, Tensor]:
    """Return the straight path from action at zero to noise at one and its derivative."""
    return (1 - time) * action + time * noise, noise - action


def flow_loss(model: FlowGRU, inputs: Tensor, action: Tensor, noise: Tensor, time: Tensor) -> Tensor:
    """Fit the conditional flow field with independent caller-provided noise and time draws."""
    x_t, target = flow_path(action, noise, time)
    return nn.functional.mse_loss(model.velocity(model.encode(inputs), x_t, time), target)


def checkpoint_identity(arm: str) -> dict:
    """Specify the exact feature, action and inference semantics for each experiment arm."""
    if arm not in ("A", "D"):
        raise ValueError(f"Unknown flow arm: {arm!r}")
    immediate = arm == "D"
    return {
        **CONTRACT.identity,
        "contract": CONTRACT_NAME,
        "arm": arm,
        "window_features": [*CONTRACT.features, "history_valid"],
        "force_trend": "two_unique_points" if immediate else "five_point_fit",
        "trend": (
            "force_last_2_unique_source_timestamps;intent_least_squares_last_5_unique_source_timestamps;singleton_zero"
            if immediate
            else CONTRACT.identity["trend"]
        ),
        "output_reference": "q_measured_deg",
        "architecture": {"hidden": HIDDEN_SIZE, "layers": GRU_LAYERS, "head": HEAD_SIZE},
        "flow": {
            "path": "linear_action_t0_noise_t1",
            "training_noise": "standard_normal",
            "training_time": "uniform_0_1",
            "target": "noise_minus_action",
            "solver": "euler_1_to_0",
            "steps": DEFAULT_STEPS,
            "start": 0.0,
        },
        "purpose": "offline_only_not_owner_integrated",
    }


def load_flow_checkpoint(path: Path, *, arm: str) -> tuple[FlowGRU, dict]:
    """Load only a matching offline checkpoint using exact feature and output contracts."""
    identity = checkpoint_identity(arm)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or any(
        checkpoint.get(key) != value for key, value in identity.items()
    ):
        raise ValueError("Flow checkpoint feature, action or inference contract mismatch")

    norm = checkpoint.get("normalization", {})
    try:
        feature_means = [number(v) for v in norm["feature_mean"]]
        feature_scales = [number(v) for v in norm["feature_scale"]]
        number(norm["action_mean"])
        action_scale = number(norm["action_scale"])
    except (TypeError, KeyError, ValueError, OverflowError) as exc:
        raise ValueError("Invalid flow checkpoint normalization") from exc
    if (
        len(feature_means) != len(CONTRACT.features)
        or len(feature_scales) != len(CONTRACT.features)
        or min(feature_scales) <= 0
        or action_scale <= 0
    ):
        raise ValueError("Invalid flow checkpoint normalization")

    job = checkpoint.get("job")
    training = checkpoint.get("training_episodes")
    if (
        not isinstance(job, dict)
        or job.get("arm") != arm
        or job.get("seed") not in (42, 43, 44)
        or job.get("split") not in ("episode_fold0", "episode_fold1", "episode_fold2")
        or not isinstance(job.get("held"), list)
        or len(job["held"]) != 2
        or not isinstance(training, list)
        or len(training) != 4
    ):
        raise ValueError("Invalid flow checkpoint training split or seed")
    episodes = training + job["held"]
    if any(not isinstance(uid, str) or not uid for uid in episodes) or len(set(episodes)) != len(episodes):
        raise ValueError("Invalid flow checkpoint episode identities")

    fingerprints = checkpoint.get("fingerprints")
    if (
        not isinstance(fingerprints, dict)
        or not fingerprints
        or any(
            not isinstance(key, str)
            or not key
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
            for key, digest in fingerprints.items()
        )
    ):
        raise ValueError("Invalid flow checkpoint provenance fingerprints")

    state = checkpoint.get("state_dict")
    if not isinstance(state, dict) or any(
        not isinstance(v, Tensor) or v.dtype != torch.float32 or not torch.isfinite(v).all()
        for v in state.values()
    ):
        raise ValueError("Invalid flow checkpoint weights")
    with torch.random.fork_rng(devices=[]):
        model = FlowGRU().eval()
    model.load_state_dict(state, strict=True)
    return model, checkpoint
