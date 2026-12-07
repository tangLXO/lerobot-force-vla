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
    """Hardware reference for stored actions, and optional policy coordinates (°/s)."""

    opening_deg_s: float
    closing_deg_s: float
    learning_scale_deg_s: float | None = None
    policy_limit_deg_s: float | None = None

    def __post_init__(self) -> None:
        """Require both magnitudes to be positive and finite."""
        for value in (self.opening_deg_s, self.closing_deg_s):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Action speed magnitudes must be finite and positive")
        if (self.learning_scale_deg_s is None) != (self.policy_limit_deg_s is None):
            raise ValueError("Specify both the learning scale and the policy speed limit")
        if self.learning_scale_deg_s is not None:
            if not math.isfinite(self.learning_scale_deg_s) or self.learning_scale_deg_s <= 0:
                raise ValueError("Learning speed scale must be finite and positive")
            if not 0 < self.policy_limit_deg_s <= min(self.opening_deg_s, self.closing_deg_s):
                raise ValueError("Policy speed limit must be positive and within both hardware limits")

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

    def bc_label(self, speed_deg_s: float) -> float:
        """Return a supervised target in learning units; report unrepresentable labels."""
        action = self.normalize(speed_deg_s)
        if self.policy_limit_deg_s is None:
            return action
        if abs(speed_deg_s) > self.policy_limit_deg_s:
            raise ValueError(f"Speed outside the policy output range: {speed_deg_s} deg/s")
        return speed_deg_s / self.learning_scale_deg_s

    def learning_action(self, action: Tensor) -> Tensor:
        """Convert a stored proposal to the Critic/BC coordinate, including its tails."""
        if self.learning_scale_deg_s is None:
            return action
        return action * self._hardware_magnitude(action) / self.learning_scale_deg_s

    def _hardware_magnitude(self, signed: Tensor) -> Tensor:
        return torch.where(signed < 0, self.opening_deg_s, self.closing_deg_s)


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
    actor_target_age: bool = True
    actor_control_dt: bool = True
    log_std_min: float = -5.0
    log_std_max: float = 1.0

    def __post_init__(self) -> None:
        """Validate the architecture and canonicalize widths loaded from JSON."""
        if type(self.actor_target_age) is not bool:
            raise ValueError("actor_target_age must be boolean")
        if type(self.actor_control_dt) is not bool:
            raise ValueError("actor_control_dt must be boolean")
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
    relative_force_rate: bool = False

    def __post_init__(self) -> None:
        """Check the serialized contract before allowing inference."""
        if type(self.relative_force_rate) is not bool:
            raise ValueError("relative_force_rate must be boolean")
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
    def identity(cls, *, relative_force_rate: bool = False) -> Normalization:
        """Return an unscaled transform for explicit diagnostics."""
        return cls(
            (0.0,) * len(HISTORY_FEATURES),
            (1.0,) * len(HISTORY_FEATURES),
            (0.0,) * len(STATE_FEATURES),
            (1.0,) * len(STATE_FEATURES),
            relative_force_rate=relative_force_rate,
        )

    @classmethod
    def fit(
        cls,
        observations: Iterable[PolicyInput],
        *,
        minimum_scale: float = 1e-5,
        relative_force_rate: bool = False,
    ) -> Normalization:
        """Fit finite moments without materializing or padding a dataset."""
        if not math.isfinite(minimum_scale) or minimum_scale <= 0:
            raise ValueError("Minimum normalization scale must be finite and positive")
        forces = _Moments(2)
        times = _Moments(2)
        states = _Moments(len(STATE_FEATURES))
        for observation in observations:
            history, state = _arrays(observation, relative_force_rate=relative_force_rate)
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
            relative_force_rate=relative_force_rate,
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


def _arrays(
    observation: PolicyInput, *, validate_values: bool = True, relative_force_rate: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    history = np.asarray(observation.history, dtype=np.float32)
    state = np.asarray(observation.state, dtype=np.float32)
    if history.ndim != 2 or history.shape[1] != len(HISTORY_FEATURES):
        raise ValueError("Unexpected native history shape")
    if state.shape != (len(STATE_FEATURES),):
        raise ValueError("Unexpected relative state shape")
    if validate_values or relative_force_rate:
        _validate_values(history, state)
    if relative_force_rate:
        history, state = history.copy(), state.copy()
        valid = history[:, -1] == 1
        dt = float(state[4])
        previous = np.flatnonzero(valid & (history[:, 3] >= dt))
        rate = 0.0
        if len(previous):
            if dt <= 0:
                raise ValueError("Force rate requires a positive decision period")
            latest = np.flatnonzero(valid)[-1]
            current_force = history[latest, :2].mean(dtype=np.float64)
            previous_force = history[previous[-1], :2].mean(dtype=np.float64)
            rate = (current_force - previous_force) / dt
        history[valid, :2] -= state[0]  # Center the whole native window on the current decision's target.
        state[0] = rate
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
    rows = [
        _arrays(obs, validate_values=False, relative_force_rate=normalization.relative_force_rate)
        for obs in observations
    ]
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


def _mlp(
    input_width: int, widths: tuple[int, ...], config: ModelConfig, *, layer_norm: bool = False
) -> nn.Sequential:
    activation = {"silu": nn.SiLU, "relu": nn.ReLU, "tanh": nn.Tanh}[config.activation]
    modules = []
    for width in widths:
        modules.append(nn.Linear(input_width, width))
        if layer_norm:
            modules.append(nn.LayerNorm(width))
        modules.append(activation())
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

    def __init__(
        self, config: ModelConfig = ModelConfig(), *, action_scale: ActionScale | None = None
    ) -> None:
        """Build the independent encoder and mean and standard deviation heads."""
        super().__init__()
        self.config = config
        self.action_scale = action_scale
        self.encoder = ForceEncoder(config)
        self.fusion = _mlp(self.encoder.output_width, config.actor_widths, config)
        self.mean = nn.Linear(config.actor_widths[-1], 1)
        self.log_std = nn.Linear(config.actor_widths[-1], 1)
        width = config.actor_widths[-1]
        self.register_buffer("mean_feature_center", torch.zeros(width, dtype=torch.float64))
        self.register_buffer("mean_feature_transform", torch.eye(width, dtype=torch.float64))
        self.register_buffer("mean_features_ready", torch.tensor(False))
        self._mean_features_fitted = False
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

    def check_action_scale(self, scale: ActionScale) -> None:
        """Prevent reinterpreting an Actor's output using a different speed contract."""
        if self.action_scale is None and scale.policy_limit_deg_s is None:
            return  # Legacy Actors used an external hardware scale.
        if self.action_scale != scale:
            raise ValueError("Actor action coordinates differ from the supplied action scale")

    def forward(self, batch: ObservationBatch) -> Tensor:
        """Return deterministic normalized actions."""
        features = self._features(batch)
        return self._squash(self._mean(features).squeeze(-1))[0]

    def _features(self, batch: ObservationBatch) -> Tensor:
        if not self.config.actor_target_age or not self.config.actor_control_dt:
            state = batch.state.clone()
            if not self.config.actor_target_age:
                state[:, STATE_FEATURES.index("target_age_s")] = 0.0
            if not self.config.actor_control_dt:
                state[:, STATE_FEATURES.index("dt_s")] = 0.0
            batch = ObservationBatch(batch.history, batch.mask, state)
        return self.fusion(self.encoder(batch))

    def _squash(self, latent: Tensor) -> tuple[Tensor, Tensor, Tensor | float]:
        """Return a=u/M, the tanh argument, and its pre-squash affine log Jacobian."""
        scale = self.action_scale
        if scale is None or scale.policy_limit_deg_s is None:
            return latent.tanh(), latent, 0.0
        argument = latent * (scale.learning_scale_deg_s / scale.policy_limit_deg_s)
        hardware = scale._hardware_magnitude(latent)
        action = argument.tanh() * (scale.policy_limit_deg_s / hardware)
        return action, argument, (scale.learning_scale_deg_s / hardware).log()

    def _mean(self, features: Tensor) -> Tensor:
        if self._mean_features_fitted:
            features_mean = (features.double() - self.mean_feature_center) @ self.mean_feature_transform
        else:
            features_mean = features
        return self.mean(features_mean.to(self.mean.weight.dtype)).to(features.dtype)

    @torch.no_grad()
    def normalize_mean_features(self, batch: ObservationBatch) -> None:
        """Whiten the output coordinates once, preserving the current policy function."""
        if self._mean_features_fitted:
            return
        features = self._features(batch).double().cpu()
        center = features.mean(dim=0)
        centered = features - center
        covariance = centered.T @ centered / len(features)
        eigenvalues, vectors = torch.linalg.eigh(covariance)
        scales = eigenvalues.clamp_min(0).sqrt()
        scales = torch.where(scales >= 1e-5, scales, torch.ones_like(scales))
        root = (vectors * scales) @ vectors.T
        transform = (vectors / scales) @ vectors.T
        weight = self.mean.weight.detach().double().cpu()
        self.mean.double()
        self.mean.weight.copy_((weight @ root).to(self.mean.weight.device))
        self.mean.bias.add_((weight @ center).to(self.mean.bias.device))
        self.mean_feature_center.copy_(center)
        self.mean_feature_transform.copy_(transform)
        self.mean_features_ready.fill_(True)
        self._mean_features_fitted = True

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Old actors retain identity coordinates and their original parameter dtype."""
        weights = state_dict.copy()
        if hasattr(state_dict, "_metadata"):
            weights._metadata = state_dict._metadata
        defaults = self.state_dict()
        for name in ("mean_feature_center", "mean_feature_transform", "mean_features_ready"):
            weights.setdefault(name, defaults[name])
        self.mean.to(dtype=weights["mean.weight"].dtype)
        result = super().load_state_dict(weights, strict=strict, assign=assign)
        self._mean_features_fitted = bool(self.mean_features_ready.item())
        return result

    def sample(
        self,
        batch: ObservationBatch,
        *,
        generator: torch.Generator | None = None,
        num_samples: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Sample a reparameterized action and its tanh-corrected log probability."""
        features = self._features(batch)
        mean = self._mean(features)
        log_std = self.log_std(features).clamp(self.config.log_std_min, self.config.log_std_max)
        if num_samples is None:
            mean, log_std = mean.squeeze(-1), log_std.squeeze(-1)
            shape = mean.shape
        else:
            if type(num_samples) is not int or num_samples <= 0:
                raise ValueError("Actor sample count must be a positive integer")
            shape = (len(mean), num_samples)
        noise_device = mean.device if generator is None else generator.device
        noise = torch.randn(shape, dtype=mean.dtype, device=noise_device, generator=generator)
        noise = noise.to(mean.device)
        pre_tanh = mean + log_std.exp() * noise
        gaussian_log_prob = -0.5 * (noise.square() + math.log(2 * math.pi)) - log_std
        action, argument, affine_log_jacobian = self._squash(pre_tanh)
        # This stable log Jacobian stays finite even when tanh rounds to +/-1.
        log_jacobian = 2 * (math.log(2) - argument - F.softplus(-2 * argument))
        log_prob = gaussian_log_prob - (log_jacobian + affine_log_jacobian)
        scale = self.action_scale
        if (
            scale is not None
            and scale.policy_limit_deg_s is not None
            and scale.opening_deg_s != scale.closing_deg_s
        ):
            # The log density jumps by log(M_close/M_open) at zero. A pathwise
            # derivative through its sampled sign misses the change in P(x > 0).
            side_term = torch.special.ndtr(mean * (-log_std).exp()) * math.log(
                scale.closing_deg_s / scale.opening_deg_s
            )
            log_prob = log_prob + (side_term - side_term.detach())
        return action, log_prob


class TwinCritic(nn.Module):
    """Critic-only encoder and two independently initialized Q heads."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        layer_norm: bool = False,
        action_std: float = 1.0,
        action_scale: ActionScale | None = None,
    ) -> None:
        """Build the critic encoder and both scalar heads."""
        super().__init__()
        if not math.isfinite(action_std) or action_std <= 0:
            raise ValueError("Critic action standard deviation must be finite and positive")
        self.action_std = action_std
        self.action_scale = action_scale
        self.encoder = ForceEncoder(config)
        self.heads = nn.ModuleList(
            nn.Sequential(
                _mlp(self.encoder.output_width + 1, config.critic_widths, config, layer_norm=layer_norm),
                nn.Linear(config.critic_widths[-1], 1),
            )
            for _ in range(2)
        )
        _initialize_linear(self.heads, config)
        # Compensate the initial weights for the change in action units.
        with torch.no_grad():
            for head in self.heads:
                head[0][0].weight[:, -1].mul_(action_std)

    def forward(self, batch: ObservationBatch, action: Tensor) -> Tensor:
        """Evaluate the proposed normalized action and return both Q values."""
        features = self.encoder(batch)
        if action.ndim == 2:
            features = features[:, None, :].expand(-1, action.shape[1], -1)
        value = (
            self.action_scale.learning_action(action)
            if self.action_scale is not None
            else action / self.action_std
        )
        inputs = torch.cat((features, value.unsqueeze(-1)), dim=-1)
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
    actor.check_action_scale(action_scale)
    batch = collate([observation], normalization, next(actor.parameters()).device)
    if deterministic:
        return action_scale.denormalize(actor(batch).item())
    action, _ = actor.sample(batch, generator=generator)
    return action_scale.denormalize(action.item())
