"""BC pretraining, SAC optimization, and CPU-portable force-policy checkpoints."""

from __future__ import annotations

import copy
import json
import math
import os
import random
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

from lerobot.force_student.model import resolve_device
from lerobot.utils.transition import move_state_dict_to_device

from .model import ActionScale, Actor, ModelConfig, Normalization, PolicyInput, TwinCritic, collate
from .replay import ReplayBuffer, Transition
from .reward import RewardConfig

_CHECKPOINT_VERSION = 1


@dataclass(frozen=True, kw_only=True)
class BCConfig:
    """Optimization and normalization settings for behavior cloning."""

    epochs: int = 60
    batch_size: int = 128
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    grad_clip: float = 1.0
    seed: int = 42
    patience: int = 12
    huber_delta: float = 1.0
    normalize_inputs: bool = True
    minimum_scale: float = 1e-5
    relative_force_rate: bool = False

    def __post_init__(self) -> None:
        """Check optimization settings before preparing a run."""
        if type(self.relative_force_rate) is not bool:
            raise ValueError("relative_force_rate must be boolean")
        _positive_integers(self.epochs, self.batch_size, self.patience)
        _positive(self.learning_rate, self.grad_clip, self.huber_delta, self.minimum_scale)
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Weight decay must be finite and nonnegative")
        _validate_seed(self.seed)


@dataclass(frozen=True, kw_only=True)
class SACConfig:
    """SAC optimization, exploration, and target averaging settings."""

    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    temperature_lr: float = 3e-4
    tau: float = 0.005
    batch_size: int = 256
    utd: int = 1  # Critic updates per accepted sampling step; Actor updates at most once.
    warmup_updates: int = 1000
    initial_temperature: float = 0.01
    target_entropy: float = -0.5
    learn_temperature: bool = True
    grad_clip: float = 1.0
    exploration_std: float = 0.1
    conservative_weight: float = 0.0
    whiten_actor: bool = False
    seed: int = 42

    def __post_init__(self) -> None:
        """Validate bounded target averaging and finite optimization parameters."""
        _positive_integers(self.batch_size, self.utd)
        _positive(
            self.actor_lr,
            self.critic_lr,
            self.temperature_lr,
            self.initial_temperature,
            self.grad_clip,
            self.exploration_std,
        )
        if type(self.warmup_updates) is not int or self.warmup_updates < 0:
            raise ValueError("Warmup updates must be a nonnegative integer")
        if not 0 < self.tau <= 1:
            raise ValueError("Target update coefficient must be in (0, 1]")
        if not math.isfinite(self.target_entropy):
            raise ValueError("Target entropy must be finite")
        if not math.isfinite(self.conservative_weight) or self.conservative_weight < 0:
            raise ValueError("Conservative Q weight must be finite and nonnegative")
        if type(self.whiten_actor) is not bool:
            raise ValueError("whiten_actor must be boolean")
        _validate_seed(self.seed)


def _positive_integers(*values: int) -> None:
    if any(type(value) is not int or value <= 0 for value in values):
        raise ValueError("Optimization counts must be positive integers")


def _positive(*values: float) -> None:
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("Optimization rates and scales must be finite and positive")


def _validate_seed(seed: int) -> None:
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Seed must be an integer in [0, 2**63)")


class BCRow(Protocol):
    """An offline row can be observed without carrying a supervised label."""

    @property
    def observation(self) -> PolicyInput | None:
        """Return the causal decision observation when available."""

    @property
    def speed_deg_s(self) -> float | None:
        """Return the submitted signed speed if eligible as a label."""


@dataclass(frozen=True)
class BCRun:
    """The fitted policy, fixed normalization, and epoch metrics."""

    actor: Actor
    normalization: Normalization
    config: BCConfig
    metrics: list[dict[str, float | int | None]]
    best_epoch: int
    independent_validation: bool


def _labeled(rows: Sequence[BCRow], scale: ActionScale) -> list[tuple[PolicyInput, float]]:
    samples = []
    for row in rows:
        if row.speed_deg_s is not None:
            if row.observation is None:
                raise ValueError("A BC label is missing its decision observation")
            samples.append((row.observation, scale.bc_label(row.speed_deg_s)))
    return samples


def train_bc(
    train_rows: Sequence[BCRow],
    validation_rows: Sequence[BCRow],
    *,
    action_scale: ActionScale,
    model_config: ModelConfig = ModelConfig(),
    config: BCConfig = BCConfig(),
    device: str | torch.device = "cpu",
    progress: Callable[[dict[str, float | int | None]], None] | None = None,
) -> BCRun:
    """Train the exact actor mean path used for deployment and SAC initialization."""
    device = resolve_device(device)
    train = _labeled(train_rows, action_scale)
    validation = _labeled(validation_rows, action_scale)
    if not train:
        raise ValueError("No eligible training labels after applying the BC mask")
    normalization = (
        Normalization.fit(
            (row.observation for row in train_rows if row.observation is not None),
            minimum_scale=config.minimum_scale,
            relative_force_rate=config.relative_force_rate,
        )
        if config.normalize_inputs
        else Normalization.identity(relative_force_rate=config.relative_force_rate)
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        actor = Actor(model_config, action_scale=action_scale).to(device)
    optimizer = torch.optim.AdamW(
        actor.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    rng = random.Random(config.seed)

    def epoch_loss(samples: list[tuple[PolicyInput, float]], *, training: bool) -> float:
        actor.train(training)
        total_loss = 0.0
        with torch.set_grad_enabled(training):
            for start in range(0, len(samples), config.batch_size):
                batch = samples[start : start + config.batch_size]
                observations, labels = zip(*batch, strict=True)
                outputs = action_scale.learning_action(actor(collate(observations, normalization, device)))
                targets = torch.tensor(labels, dtype=outputs.dtype, device=device)
                loss = F.huber_loss(outputs, targets, delta=config.huber_delta)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), config.grad_clip, error_if_nonfinite=True)
                    optimizer.step()
                total_loss += loss.detach().item() * len(batch)
        return total_loss / len(samples)

    metrics = []
    best_epoch = 0
    best_loss = math.inf
    best_weights = None
    for epoch in range(1, config.epochs + 1):
        rng.shuffle(train)
        train_loss = epoch_loss(train, training=True)
        validation_loss = epoch_loss(validation, training=False) if validation else None
        row = {"epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss}
        metrics.append(row)
        if progress is not None:
            progress(row)
        if validation_loss is not None:
            if validation_loss < best_loss:
                best_epoch = epoch
                best_loss = validation_loss
                best_weights = _cpu_weights(actor)
            if epoch - best_epoch >= config.patience:
                break
        else:
            best_epoch = epoch
    if best_weights is not None:
        actor.load_state_dict(best_weights)
    return BCRun(actor.eval(), normalization, config, metrics, best_epoch, bool(validation))


class SACLearner:
    """Own learning tensors, critics, optimizers, and replay sampling randomness."""

    def __init__(
        self,
        actor: Actor,
        normalization: Normalization,
        action_scale: ActionScale,
        config: SACConfig,
        reward_config: RewardConfig,
        device: str | torch.device,
        *,
        _critic_version: int | None = None,
    ) -> None:
        """Initialize critic-only and target networks from the BC encoder."""
        if _critic_version is None:
            _critic_version = 3 if action_scale.learning_scale_deg_s is not None else 2
        if type(_critic_version) is not int or _critic_version not in (1, 2, 3):
            raise ValueError("Unsupported force Critic version")
        if (_critic_version == 3) != (action_scale.learning_scale_deg_s is not None):
            raise ValueError("Critic version and action coordinate contract differ")
        actor.check_action_scale(action_scale)
        self.critic_version = _critic_version
        self.device = resolve_device(device)
        self.actor = copy.deepcopy(actor).to(self.device).train()
        self.actor.reset_exploration(config.exploration_std)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config.seed)
            action_std = config.exploration_std if _critic_version == 2 else 1.0
            if _critic_version == 3:
                action_std = action_scale.learning_scale_deg_s / action_scale.closing_deg_s
            self.critic = TwinCritic(
                actor.config,
                layer_norm=_critic_version >= 2,
                action_std=action_std,
                action_scale=action_scale if _critic_version == 3 else None,
            ).to(self.device)
        self.critic.encoder.load_state_dict(actor.encoder.state_dict())
        self.target = copy.deepcopy(self.critic).requires_grad_(False).eval()
        for network in (self.actor, self.critic, self.target):
            network.encoder.history.flatten_parameters()
        self.normalization = normalization
        self.action_scale = action_scale
        self.config = config
        self.reward_config = reward_config
        self.reward_version = reward_config.version
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config.critic_lr)
        self.log_temperature = nn.Parameter(
            torch.tensor(math.log(config.initial_temperature), dtype=torch.float64, device=self.device),
            requires_grad=config.learn_temperature,
        )
        self.temperature_optimizer = torch.optim.Adam([self.log_temperature], lr=config.temperature_lr)
        self.updates = 0
        self.actor_updates = 0
        self._backup_count = 0
        self._clip_count = 0
        self._replay_rng = random.Random(config.seed)
        self._torch_rng = torch.Generator().manual_seed(config.seed)
        self._cql_rng = torch.Generator().manual_seed(config.seed)

    @classmethod
    def from_bc(
        cls,
        actor: Actor,
        normalization: Normalization,
        action_scale: ActionScale,
        config: SACConfig,
        reward_config: RewardConfig,
        device: str | torch.device = "cpu",
    ) -> SACLearner:
        """Transfer BC weights while independently initializing exploration and Q heads."""
        return cls(actor, normalization, action_scale, config, reward_config, device)

    @property
    def warming_up(self) -> bool:
        """Report whether additional critic-only warmup updates are required."""
        return self.updates < self.config.warmup_updates

    @property
    def temperature(self) -> float:
        """Report the current entropy regularization coefficient."""
        return self.log_temperature.detach().exp().item()

    @torch.no_grad()
    def _critic_targets(self, rows: Sequence[Transition]) -> tuple[Tensor, int, int]:
        targets = torch.tensor([row.reward for row in rows], dtype=torch.float64, device=self.device)
        indices = [index for index, row in enumerate(rows) if row.bootstrap]
        if not indices:
            return targets, 0, 0
        final_observations = []
        for index in indices:
            observation = rows[index].next_observation
            assert observation is not None
            final_observations.append(observation)
        following = collate(final_observations, self.normalization, self.device)
        action, log_prob = self.actor.sample(following, generator=self._torch_rng)
        q = self.target(following, action).min(dim=0).values.double()
        clipped = 0
        if self.reward_config.entropy_backup_enabled:
            entropy = -self.log_temperature.exp() * log_prob.double()
            bound = self.reward_config.entropy_backup_bound
            limited = entropy.clamp(-bound, bound)
            clipped = int((limited != entropy).sum().item())
            q = q + limited
        targets[indices] += self.reward_config.gamma * q
        return targets, clipped, len(indices)

    def update(
        self, replay: ReplayBuffer, *, update_actor: bool = True
    ) -> dict[str, float | int | bool | None]:
        """Run extra critic updates before one optional Actor/temperature update."""
        if replay.reward_version != self.reward_version:
            raise ValueError("Replay reward version differs from learner configuration")
        if len(replay) < self.config.batch_size:
            raise ValueError("Replay must reach the batch size before learning")
        repeats = self.config.utd
        if self.warming_up:
            repeats = min(repeats, self.config.warmup_updates - self.updates)
        for index in range(repeats):
            metrics = self._update_batch(
                replay.sample(self.config.batch_size, self._replay_rng),
                update_actor=update_actor and index == repeats - 1,
            )
        return metrics

    def _update_batch(
        self, rows: Sequence[Transition], *, update_actor: bool = True
    ) -> dict[str, float | int | bool | None]:
        observations = collate([row.observation for row in rows], self.normalization, self.device)
        actions = torch.tensor([row.action for row in rows], dtype=torch.float32, device=self.device)
        targets, clipped, backed_up = self._critic_targets(rows)
        if self.config.conservative_weight:
            q, conservative_loss = self._conservative_values(observations, actions)
        else:
            q, conservative_loss = self.critic(observations, actions), None
        critic_loss = (q.double() - targets[None, :]).square().mean()
        if conservative_loss is not None:
            critic_loss = critic_loss + self.config.conservative_weight * conservative_loss
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.grad_clip, error_if_nonfinite=True)
        self.critic_optimizer.step()

        actor_loss_value = None
        if update_actor and not self.warming_up:
            if self.actor_updates == 0 and (self.critic_version == 2 or self.config.whiten_actor):
                self.actor.normalize_mean_features(observations)
            self.critic.requires_grad_(False)
            try:
                sampled, log_prob = self.actor.sample(observations, generator=self._torch_rng)
                policy_q = self.critic(observations, sampled).min(dim=0).values
                actor_loss = (self.log_temperature.detach().exp() * log_prob.double() - policy_q).mean()
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.actor.parameters(), self.config.grad_clip, error_if_nonfinite=True
                )
                self.actor_optimizer.step()
                self.actor_updates += 1
                actor_loss_value = actor_loss.detach().item()
            finally:
                self.critic.requires_grad_(True)
            if self.config.learn_temperature:
                temperature_loss = -(
                    self.log_temperature * (log_prob.detach().double() + self.config.target_entropy)
                ).mean()
                self.temperature_optimizer.zero_grad(set_to_none=True)
                temperature_loss.backward()
                nn.utils.clip_grad_norm_(
                    [self.log_temperature], self.config.grad_clip, error_if_nonfinite=True
                )
                self.temperature_optimizer.step()

        with torch.no_grad():
            for target, trained in zip(self.target.parameters(), self.critic.parameters(), strict=True):
                target.lerp_(trained, self.config.tau)
        self.updates += 1
        self._backup_count += backed_up
        self._clip_count += clipped
        return {
            "updates": self.updates,
            "actor_updates": self.actor_updates,
            "warmup": self.warming_up,
            "critic_loss": critic_loss.detach().item(),
            "conservative_loss": None if conservative_loss is None else conservative_loss.detach().item(),
            "actor_loss": actor_loss_value,
            "temperature": self.temperature,
            "entropy_clip_rate": self._clip_count / max(self._backup_count, 1),
        }

    def _conservative_values(self, observations, actions: Tensor) -> tuple[Tensor, Tensor]:
        """CQL(H): correct optimistic unsupported actions without constraining the Actor."""
        count = 10
        with torch.no_grad():
            policy, log_prob = self.actor.sample(observations, generator=self._cql_rng, num_samples=count)
            low, high = -1.0, 1.0
            if self.action_scale.policy_limit_deg_s is not None:
                low = -self.action_scale.policy_limit_deg_s / self.action_scale.opening_deg_s
                high = self.action_scale.policy_limit_deg_s / self.action_scale.closing_deg_s
            uniform = torch.rand(policy.shape, generator=self._cql_rng).to(self.device) * (high - low) + low
        values = self.critic(observations, torch.cat((actions[:, None], uniform, policy), dim=1))
        recorded = values[:, :, 0]
        # Both proposal densities are expressed in Replay coordinates a=u/M.
        candidates = torch.cat(
            (values[:, :, 1 : count + 1] + math.log(high - low), values[:, :, count + 1 :] - log_prob), dim=2
        )
        return recorded, (candidates.logsumexp(dim=2) - recorded).mean()

    def save(
        self,
        path: str | Path,
        replay: ReplayBuffer,
        *,
        observation_contract: dict[str, Any],
        progress: dict[str, Any] | None = None,
    ) -> None:
        """Atomically save all state required for a run to resume."""
        if replay.reward_version != self.reward_version:
            raise ValueError("Cannot save a learner with a different replay reward contract")
        checkpoint = _policy_checkpoint(
            self.actor, self.normalization, self.action_scale, observation_contract
        )
        checkpoint.update(
            kind="sac",
            sac_config=asdict(self.config),
            reward_config=asdict(self.reward_config),
            reward_version=self.reward_version,
            critic_version=self.critic_version,
            critic=_cpu_weights(self.critic),
            target=_cpu_weights(self.target),
            log_temperature=self.log_temperature.detach().cpu().clone(),
            actor_optimizer=move_state_dict_to_device(self.actor_optimizer.state_dict()),
            critic_optimizer=move_state_dict_to_device(self.critic_optimizer.state_dict()),
            temperature_optimizer=move_state_dict_to_device(self.temperature_optimizer.state_dict()),
            updates=self.updates,
            actor_updates=self.actor_updates,
            backup_count=self._backup_count,
            clip_count=self._clip_count,
            replay_rng=self._replay_rng.getstate(),
            torch_rng=self._torch_rng.get_state(),
            cql_rng=self._cql_rng.get_state(),
            replay=replay.state_dict(),
            progress=_json_metadata(progress or {}),
        )
        _atomic_save(path, checkpoint)

    @classmethod
    def load(
        cls, path: str | Path, device: str | torch.device = "cpu"
    ) -> tuple[SACLearner, ReplayBuffer, dict[str, Any], dict[str, Any]]:
        """Restore a learner and replay, using CPU loading even for a GPU checkpoint."""
        checkpoint = _read_checkpoint(path)
        if checkpoint["kind"] != "sac":
            raise ValueError("A full SAC checkpoint is required for training resume")
        actor, normalization, scale, contract = _load_policy(checkpoint, "cpu")
        reward_config = RewardConfig(**checkpoint["reward_config"])
        if checkpoint["reward_version"] != reward_config.version:
            raise ValueError("Checkpoint reward configuration does not match its version")
        replay = ReplayBuffer.from_state_dict(checkpoint["replay"])
        if replay.reward_version != reward_config.version:
            raise ValueError("Checkpoint replay configuration does not match the reward version")
        learner = cls(
            actor,
            normalization,
            scale,
            SACConfig(**checkpoint["sac_config"]),
            reward_config,
            device,
            _critic_version=checkpoint.get("critic_version", 1),
        )
        learner.actor.load_state_dict(checkpoint["actor"])
        learner.critic.load_state_dict(checkpoint["critic"])
        learner.target.load_state_dict(checkpoint["target"])
        with torch.no_grad():
            learner.log_temperature.copy_(checkpoint["log_temperature"])
        learner.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        learner.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        learner.temperature_optimizer.load_state_dict(checkpoint["temperature_optimizer"])
        learner.updates = checkpoint["updates"]
        learner.actor_updates = checkpoint.get(
            "actor_updates", max(0, learner.updates - learner.config.warmup_updates)
        )
        learner._backup_count = checkpoint["backup_count"]
        learner._clip_count = checkpoint["clip_count"]
        learner._replay_rng.setstate(checkpoint["replay_rng"])
        learner._torch_rng.set_state(checkpoint["torch_rng"])
        if "cql_rng" in checkpoint:
            learner._cql_rng.set_state(checkpoint["cql_rng"])
        return learner, replay, contract, checkpoint["progress"]

    def resume_optimization(self, requested: SACConfig) -> dict:
        """Change rates or critic-to-Actor update ratio without discarding state."""
        rates = {"actor_lr", "critic_lr", "temperature_lr"}
        old, new = asdict(self.config), asdict(requested)
        changed = {key for key in old if old[key] != new[key]}
        if changed - rates - {"utd", "conservative_weight"}:
            raise ValueError(
                "Resume may change only learning rates, UTD and conservative Q weight; "
                "other SAC settings must match"
            )
        for name, optimizer in (
            ("actor_lr", self.actor_optimizer),
            ("critic_lr", self.critic_optimizer),
            ("temperature_lr", self.temperature_optimizer),
        ):
            for group in optimizer.param_groups:
                group["lr"] = new[name]
        self.config = requested
        return {key: {"before": old[key], "after": new[key]} for key in sorted(changed)}


def _cpu_weights(module: nn.Module) -> dict[str, Tensor]:
    return {name: value.detach().to(device="cpu", copy=True) for name, value in module.state_dict().items()}


def _json_metadata(values: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(values, allow_nan=False))


def _policy_checkpoint(
    actor: Actor,
    normalization: Normalization,
    action_scale: ActionScale,
    observation_contract: dict[str, Any],
) -> dict[str, Any]:
    actor.check_action_scale(action_scale)
    return {
        "version": _CHECKPOINT_VERSION,
        "kind": "policy",
        "actor": _cpu_weights(actor),
        "model_config": asdict(actor.config),
        "normalization": asdict(normalization),
        "action_scale": asdict(action_scale),
        "observation_contract": _json_metadata(observation_contract),
    }


def _atomic_save(path: str | Path, checkpoint: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as stream:
        staging = Path(stream.name)
    try:
        torch.save(checkpoint, staging)
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def save_policy(
    path: str | Path,
    actor: Actor,
    normalization: Normalization,
    action_scale: ActionScale,
    *,
    observation_contract: dict[str, Any],
) -> None:
    """Publish a lightweight CPU snapshot for a deployment process."""
    _atomic_save(path, _policy_checkpoint(actor, normalization, action_scale, observation_contract))


def save_bc(
    path: str | Path,
    run: BCRun,
    action_scale: ActionScale,
    *,
    observation_contract: dict[str, Any],
) -> None:
    """Save the fitted actor with BC metrics and frozen contracts."""
    checkpoint = _policy_checkpoint(run.actor, run.normalization, action_scale, observation_contract)
    checkpoint.update(
        kind="bc",
        bc_config=asdict(run.config),
        bc_metrics=run.metrics,
        best_epoch=run.best_epoch,
        independent_validation=run.independent_validation,
    )
    _atomic_save(path, checkpoint)


def _read_checkpoint(path: str | Path) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("version") != _CHECKPOINT_VERSION:
        raise ValueError("Unsupported force RL checkpoint version")
    return checkpoint


def _load_policy(
    checkpoint: dict[str, Any], device: str | torch.device
) -> tuple[Actor, Normalization, ActionScale, dict[str, Any]]:
    with torch.random.fork_rng(devices=[]):
        scale = ActionScale(**checkpoint["action_scale"])
        actor = Actor(ModelConfig(**checkpoint["model_config"]), action_scale=scale)
    actor.load_state_dict(checkpoint["actor"])
    return (
        actor.to(resolve_device(device)).eval(),
        Normalization(**checkpoint["normalization"]),
        scale,
        checkpoint["observation_contract"],
    )


def load_policy(
    path: str | Path, device: str | torch.device = "cpu", *, allowed_kinds: tuple[str, ...] | None = None
) -> tuple[Actor, Normalization, ActionScale, dict[str, Any]]:
    """Load only the policy and its input/output contracts for inference."""
    checkpoint = _read_checkpoint(path)
    if allowed_kinds is not None and checkpoint.get("kind") not in allowed_kinds:
        raise ValueError(
            "Select the supervised BC or frozen deployment artifact, not a full training checkpoint"
        )
    return _load_policy(checkpoint, device)
