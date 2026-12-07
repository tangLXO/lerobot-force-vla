"""Behavior cloning and SAC use the same scalar force-policy actor."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

from .observations import HISTORY_FEATURES, STATE_FEATURES


class PolicyInput(Protocol):
    """The two finite arrays consumed by the model."""

    @property
    def history(self) -> np.ndarray:
        """Return variable-length native records with validity as the final column."""

    @property
    def state(self) -> np.ndarray:
        """Return the relative state feature vector."""


@dataclass(frozen=True, kw_only=True)
class ActionScale:
    """Physical opening and closing speed magnitudes in degrees per second."""

    opening_deg_s: float
    closing_deg_s: float

    def __post_init__(self) -> None:
        """Require both magnitudes to be positive and finite."""
        for value in (self.opening_deg_s, self.closing_deg_s):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Action speed magnitudes must be finite and positive")

    def normalize(self, speed_deg_s: float) -> float:
        """Map physical signed speed into [-1, 1], rejecting out-of-range labels."""
        speed_deg_s = float(speed_deg_s)
        if not math.isfinite(speed_deg_s) or not -self.opening_deg_s <= speed_deg_s <= self.closing_deg_s:
            raise ValueError(f"Speed outside the action contract: {speed_deg_s} deg/s")
        return speed_deg_s / (self.opening_deg_s if speed_deg_s < 0 else self.closing_deg_s)

    def denormalize(self, action: float) -> float:
        """Map a normalized action into signed physical speed."""
        action = float(action)
        if not math.isfinite(action) or not -1.0 <= action <= 1.0:
            raise ValueError(f"Invalid normalized action: {action}")
        return action * (self.opening_deg_s if action < 0 else self.closing_deg_s)


@dataclass(frozen=True, kw_only=True)
class ModelConfig:
    """Configurable dimensions and activation for the force networks."""

    gru_width: int = 128
    gru_layers: int = 1
    state_widths: tuple[int, ...] = (64, 64)
    actor_widths: tuple[int, ...] = (128, 128)
    critic_widths: tuple[int, ...] = (256, 256)
    activation: str = "silu"
    initialization: str = "default"
    log_std_min: float = -5.0
    log_std_max: float = 1.0

    def __post_init__(self) -> None:
        """Validate the architecture and canonicalize widths loaded from JSON."""
        for name in ("state_widths", "actor_widths", "critic_widths"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for widths in (
            (self.gru_width, self.gru_layers),
            self.state_widths,
            self.actor_widths,
            self.critic_widths,
        ):
            if not widths or any(type(width) is not int or width <= 0 for width in widths):
                raise ValueError("Model dimensions and layer counts must be positive integers")
        if self.activation not in ("silu", "relu", "tanh"):
            raise ValueError("Unsupported model activation")
        if self.initialization not in ("default", "orthogonal"):
            raise ValueError("Unsupported model initialization")
        if not -20.0 <= self.log_std_min < self.log_std_max <= 5.0:
            raise ValueError("Exploration bounds must satisfy -20 <= log_std_min < log_std_max <= 5")


@dataclass(frozen=True)
class Normalization:
    """Training-only normalization for continuous inputs."""

    history_mean: tuple[float, ...]
    history_scale: tuple[float, ...]
    state_mean: tuple[float, ...]
    state_scale: tuple[float, ...]

    def __post_init__(self) -> None:
        """Check the serialized contract before allowing inference."""
        for mean, scale, width in (
            (self.history_mean, self.history_scale, len(HISTORY_FEATURES)),
            (self.state_mean, self.state_scale, len(STATE_FEATURES)),
        ):
            if len(mean) != width or len(scale) != width:
                raise ValueError("Normalization width does not match the input contract")
            if any(not math.isfinite(value) for value in (*mean, *scale)) or min(scale) <= 0:
                raise ValueError("Normalization must be finite with positive scales")
        if self.history_mean[-1] != 0.0 or self.history_scale[-1] != 1.0:
            raise ValueError("The native validity flag must remain unscaled")

    @classmethod
    def identity(cls) -> Normalization:
        """Return an unscaled transform for explicit diagnostics."""
        return cls(
            (0.0,) * len(HISTORY_FEATURES),
            (1.0,) * len(HISTORY_FEATURES),
            (0.0,) * len(STATE_FEATURES),
            (1.0,) * len(STATE_FEATURES),
        )

    @classmethod
    def fit(cls, observations: Iterable[PolicyInput], *, minimum_scale: float = 1e-5) -> Normalization:
        """Fit finite moments without materializing or padding a dataset."""
        if not math.isfinite(minimum_scale) or minimum_scale <= 0:
            raise ValueError("Minimum normalization scale must be finite and positive")
        forces = _Moments(2)
        times = _Moments(2)
        states = _Moments(len(STATE_FEATURES))
        for observation in observations:
            history, state = _arrays(observation)
            forces.add(history[history[:, -1] == 1.0, :2])
            times.add(history[:, 2:4])
            states.add(state[None, :])
        if not states.count:
            raise ValueError("No training observations to fit normalization")
        force_mean, force_scale = forces.transform(minimum_scale)
        time_mean, time_scale = times.transform(minimum_scale)
        state_mean, state_scale = states.transform(minimum_scale)
        for index, name in enumerate(STATE_FEATURES):
            if name in ("contact", "in_contact", "has_contact"):
                state_mean[index], state_scale[index] = 0.0, 1.0
        return cls(
            (*force_mean.tolist(), *time_mean.tolist(), 0.0),
            (*force_scale.tolist(), *time_scale.tolist(), 1.0),
            tuple(state_mean.tolist()),
            tuple(state_scale.tolist()),
        )


class _Moments:
    def __init__(self, width: int) -> None:
        self.count = 0
        self.mean = np.zeros(width, dtype=np.float64)
        self.sum_squares = np.zeros(width, dtype=np.float64)

    def add(self, samples: np.ndarray) -> None:
        count = len(samples)
        if count:
            mean = samples.mean(axis=0, dtype=np.float64)
            centered = samples - mean
            delta = mean - self.mean
            total = self.count + count
            self.sum_squares += (centered * centered).sum(axis=0)
            self.sum_squares += delta * delta * (self.count * count / total)
            self.mean += delta * (count / total)
            self.count = total

    def transform(self, minimum_scale: float) -> tuple[np.ndarray, np.ndarray]:
        std = np.sqrt(self.sum_squares / max(self.count, 1))
        return self.mean, np.where(std >= minimum_scale, std, 1.0)


def _arrays(observation: PolicyInput, *, validate_values: bool = True) -> tuple[np.ndarray, np.ndarray]:
    history = np.asarray(observation.history, dtype=np.float32)
    state = np.asarray(observation.state, dtype=np.float32)
    if history.ndim != 2 or history.shape[1] != len(HISTORY_FEATURES):
        raise ValueError("Unexpected native history shape")
    if state.shape != (len(STATE_FEATURES),):
        raise ValueError("Unexpected relative state shape")
    if validate_values:
        _validate_values(history, state)
    return history, state


def _validate_values(history: np.ndarray, state: np.ndarray) -> None:
    if not np.isfinite(history).all() or not np.isfinite(state).all():
        raise ValueError("Model inputs must be finite")
    validity = history[..., -1]
    if not ((validity == 0.0) | (validity == 1.0)).all():
        raise ValueError("History validity must be binary")


@dataclass(frozen=True)
class ObservationBatch:
    """Dense inputs with a separate mask for padding, independent of validity."""

    history: Tensor
    mask: Tensor
    state: Tensor


def collate(
    observations: Sequence[PolicyInput], normalization: Normalization, device: str | torch.device = "cpu"
) -> ObservationBatch:
    """Pad variable native windows and normalize values without filling missing forces."""
    if not observations:
        raise ValueError("Cannot collate an empty batch")
    rows = [_arrays(obs, validate_values=False) for obs in observations]
    lengths = np.array([len(history) for history, _ in rows])
    padded_length = max(1, int(lengths.max()))
    history_mean = np.asarray(normalization.history_mean, dtype=np.float32)
    history_scale = np.asarray(normalization.history_scale, dtype=np.float32)
    histories = np.zeros((len(rows), padded_length, len(HISTORY_FEATURES)), dtype=np.float32)
    for index, (history, _) in enumerate(rows):
        histories[index, : len(history)] = history
    states = np.stack([state for _, state in rows])
    _validate_values(histories, states)
    mask = np.arange(padded_length)[None, :] < lengths[:, None]
    histories -= history_mean
    histories /= history_scale
    histories[~mask] = 0.0
    histories[..., :2][histories[..., -1] == 0.0] = 0.0
    states -= np.asarray(normalization.state_mean, dtype=np.float32)
    states /= np.asarray(normalization.state_scale, dtype=np.float32)
    if not np.isfinite(histories).all() or not np.isfinite(states).all():
        raise ValueError("Normalization produced nonfinite inputs")
    return ObservationBatch(*(torch.from_numpy(value).to(device) for value in (histories, mask, states)))


def _mlp(input_width: int, widths: tuple[int, ...], config: ModelConfig) -> nn.Sequential:
    activation = {"silu": nn.SiLU, "relu": nn.ReLU, "tanh": nn.Tanh}[config.activation]
    modules = []
    for width in widths:
        modules.extend((nn.Linear(input_width, width), activation()))
        input_width = width
    return nn.Sequential(*modules)


def _initialize_linear(module: nn.Module, config: ModelConfig) -> None:
    if config.initialization == "orthogonal":
        for layer in module.modules():
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight)
                nn.init.zeros_(layer.bias)


class ForceEncoder(nn.Module):
    """Encode one unidirectional, freshly initialized native window and relative state."""

    def __init__(self, config: ModelConfig) -> None:
        """Build independent GRU and state branches."""
        super().__init__()
        self.history = nn.GRU(
            len(HISTORY_FEATURES), config.gru_width, num_layers=config.gru_layers, batch_first=True
        )
        self.state = _mlp(len(STATE_FEATURES), config.state_widths, config)
        self.output_width = config.gru_width + config.state_widths[-1]
        _initialize_linear(self.state, config)

    def forward(self, batch: ObservationBatch) -> Tensor:
        """Read each row at its last actual point, with a zero encoding for empty windows."""
        lengths = batch.mask.sum(dim=1)
        sequence, _ = self.history(batch.history)
        row = torch.arange(len(lengths), device=lengths.device)
        features = sequence[row, (lengths - 1).clamp_min(0)]
        features = features.masked_fill(lengths[:, None] == 0, 0.0)
        return torch.cat((features, self.state(batch.state)), dim=-1)


class Actor(nn.Module):
    """Gaussian actor with a shared deterministic BC and deployment path."""

    def __init__(self, config: ModelConfig = ModelConfig()) -> None:
        """Build the independent encoder and mean and standard deviation heads."""
        super().__init__()
        self.config = config
        self.encoder = ForceEncoder(config)
        self.fusion = _mlp(self.encoder.output_width, config.actor_widths, config)
        self.mean = nn.Linear(config.actor_widths[-1], 1)
        self.log_std = nn.Linear(config.actor_widths[-1], 1)
        _initialize_linear(self.fusion, config)
        _initialize_linear(self.mean, config)
        default_log_std = min(max(math.log(0.1), config.log_std_min), config.log_std_max)
        nn.init.zeros_(self.log_std.weight)
        nn.init.constant_(self.log_std.bias, default_log_std)

    def reset_exploration(self, std: float) -> None:
        """Initialize exploration independently of the BC mean path."""
        if not math.isfinite(std) or std <= 0:
            raise ValueError("Exploration standard deviation must be finite and positive")
        log_std = math.log(std)
        if not self.config.log_std_min <= log_std <= self.config.log_std_max:
            raise ValueError("Initial exploration standard deviation is outside the model's bounds")
        nn.init.zeros_(self.log_std.weight)
        nn.init.constant_(self.log_std.bias, log_std)

    def forward(self, batch: ObservationBatch) -> Tensor:
        """Return deterministic normalized actions."""
        features = self.fusion(self.encoder(batch))
        return self.mean(features).squeeze(-1).tanh()

    def sample(
        self, batch: ObservationBatch, *, generator: torch.Generator | None = None
    ) -> tuple[Tensor, Tensor]:
        """Sample a reparameterized action and its tanh-corrected log probability."""
        features = self.fusion(self.encoder(batch))
        mean = self.mean(features).squeeze(-1)
        log_std = self.log_std(features).squeeze(-1).clamp(self.config.log_std_min, self.config.log_std_max)
        noise_device = mean.device if generator is None else generator.device
        noise = torch.randn(mean.shape, dtype=mean.dtype, device=noise_device, generator=generator)
        noise = noise.to(mean.device)
        pre_tanh = mean + log_std.exp() * noise
        gaussian_log_prob = -0.5 * (noise.square() + math.log(2 * math.pi)) - log_std
        # This stable log Jacobian stays finite even when tanh rounds to +/-1.
        log_jacobian = 2 * (math.log(2) - pre_tanh - F.softplus(-2 * pre_tanh))
        return pre_tanh.tanh(), gaussian_log_prob - log_jacobian


class TwinCritic(nn.Module):
    """Critic-only encoder and two independently initialized Q heads."""

    def __init__(self, config: ModelConfig) -> None:
        """Build the critic encoder and both scalar heads."""
        super().__init__()
        self.encoder = ForceEncoder(config)
        self.heads = nn.ModuleList(
            nn.Sequential(
                _mlp(self.encoder.output_width + 1, config.critic_widths, config),
                nn.Linear(config.critic_widths[-1], 1),
            )
            for _ in range(2)
        )
        _initialize_linear(self.heads, config)

    def forward(self, batch: ObservationBatch, action: Tensor) -> Tensor:
        """Evaluate the proposed normalized action and return both Q values."""
        inputs = torch.cat((self.encoder(batch), action.unsqueeze(-1)), dim=-1)
        return torch.stack([head(inputs).squeeze(-1) for head in self.heads])


@torch.inference_mode()
def predict_speed(
    actor: Actor,
    observation: PolicyInput,
    normalization: Normalization,
    action_scale: ActionScale,
    *,
    deterministic: bool = True,
    generator: torch.Generator | None = None,
) -> float:
    """Re-encode the current native window and return signed speed in degrees per second."""
    batch = collate([observation], normalization, next(actor.parameters()).device)
    if deterministic:
        return action_scale.denormalize(actor(batch).item())
    action, _ = actor.sample(batch, generator=generator)
    return action_scale.denormalize(action.item())
