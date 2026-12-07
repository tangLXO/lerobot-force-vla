"""Versioned RL Teacher settings shared by the CLI, workbench, Owner and learner."""

# Explicit physical units match the existing I-P profile naming.
# ruff: noqa: N815

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .learner import BCConfig, SACConfig
from .model import ActionScale, ModelConfig
from .observations import ObservationConfig
from .reward import RewardConfig

EVALUATION_TARGETS = (1, 3, 5, 7, 10, 1, 10, 7, 5, 3, 1)
SCHEMA = "force_rl_teacher_v1"


@dataclass(frozen=True)
class SessionConfig:
    """Session-only choices. The existing reviewed profile owns all hardware limits."""

    target_min_N: float = 1.0
    target_max_N: float = 10.0
    target_hold_s: float = 2.0
    training_budget_s: float = 3600.0
    evaluation_interval_s: float = 300.0
    evaluation_hold_s: float = 2.0
    evaluation_rounds: int = 3
    evaluation_targets_N: tuple[float, ...] = EVALUATION_TARGETS
    contact_loss_threshold_N: float = 0.1
    contact_loss_s: float = 0.15
    replay_capacity: int = 200_000
    balance_objects: bool = True
    historical_mix: float = 0.0
    transition_queue: int = 256
    learner_device: str = "auto"
    learner_start_timeout_s: float = 180.0
    save_timeout_s: float = 300.0
    weights_interval_updates: int = 100
    display_hz: float = 5.0
    plot_seconds: float = 20.0

    def __post_init__(self):
        """Validate bounded resources and the planned force range."""
        positive = (
            self.target_min_N,
            self.target_max_N,
            self.target_hold_s,
            self.training_budget_s,
            self.evaluation_interval_s,
            self.evaluation_hold_s,
            self.contact_loss_threshold_N,
            self.contact_loss_s,
            self.learner_start_timeout_s,
            self.save_timeout_s,
            self.display_hz,
            self.plot_seconds,
        )
        if any(
            type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in positive
        ):
            raise ValueError("RL session durations, target limits and rates must be positive and finite")
        if not self.target_min_N < self.target_max_N or self.contact_loss_threshold_N >= self.target_min_N:
            raise ValueError("RL target range must be ordered and above the contact-loss threshold")
        if not isinstance(self.evaluation_targets_N, (list, tuple)) or not self.evaluation_targets_N:
            raise ValueError("Specify at least one evaluation target")
        for target in self.evaluation_targets_N:
            self.validate_target(target)
        object.__setattr__(self, "evaluation_targets_N", tuple(self.evaluation_targets_N))
        counts = (
            (self.evaluation_rounds, 100),
            (self.replay_capacity, 1_000_000),
            (self.transition_queue, 4096),
            (self.weights_interval_updates, 1_000_000),
        )
        if any(type(value) is not int or not 1 <= value <= limit for value, limit in counts):
            raise ValueError("Invalid RL round count, queue capacity or weight update interval")
        if not isinstance(self.balance_objects, bool):
            raise ValueError("balance_objects must be boolean")
        if type(self.historical_mix) not in (int, float) or self.historical_mix != 0:
            raise ValueError("Historical SAC mixing requires verified pre-Safety proposals. Use zero.")
        if self.learner_device not in ("auto", "cpu", "cuda"):
            raise ValueError("learner_device must be auto, cpu or cuda")
        if not 1 <= self.display_hz <= 20 or self.plot_seconds > 300:
            raise ValueError("Use a display rate of 1–20 Hz and at most 300 seconds of chart history")

    def validate_target(self, target):
        """Require a finite target in the reviewed learning range."""
        if type(target) not in (int, float) or not self.target_min_N <= target <= self.target_max_N:
            raise ValueError(f"RL target must be within [{self.target_min_N:g}, {self.target_max_N:g}] N")


@dataclass(frozen=True)
class RLConfig:
    """Shared input, optimization, action and session configuration."""

    observation: ObservationConfig = field(default_factory=ObservationConfig)
    # Convert the previously used physical exploration bounds (~0.37 to 10 °/s) to u/20.
    model: ModelConfig = field(
        default_factory=lambda: ModelConfig(log_std_min=-9.0 + math.log(150), log_std_max=math.log(0.5))
    )
    action: ActionScale = field(
        default_factory=lambda: ActionScale(
            opening_deg_s=3000, closing_deg_s=3000, learning_scale_deg_s=20, policy_limit_deg_s=400
        )
    )
    bc: BCConfig = field(default_factory=BCConfig)
    sac: SACConfig = field(
        default_factory=lambda: SACConfig(actor_lr=1e-7, exploration_std=0.15, target_entropy=-5.5)
    )
    reward: RewardConfig = field(default_factory=RewardConfig)
    session: SessionConfig = field(default_factory=SessionConfig)

    def __post_init__(self):
        """Ensure the learner can sample one full batch."""
        if self.session.replay_capacity < self.sac.batch_size:
            raise ValueError("Replay capacity must accommodate at least one SAC batch")

    def document(self):
        """Return the versioned document used by CLI and Qt."""
        return {"schema": SCHEMA, **asdict(self)}

    @classmethod
    def from_document(cls, document):
        """Decode and validate every configuration group."""
        kinds = {
            "observation": ObservationConfig,
            "model": ModelConfig,
            "action": ActionScale,
            "bc": BCConfig,
            "sac": SACConfig,
            "reward": RewardConfig,
            "session": SessionConfig,
        }
        if not isinstance(document, dict) or document.get("schema") != SCHEMA:
            raise ValueError("Unsupported RL Teacher configuration schema")
        if document.keys() != kinds.keys() | {"schema"}:
            raise ValueError("RL configuration has missing or unknown groups")
        return cls(**{name: factory(**document[name]) for name, factory in kinds.items()})

    @classmethod
    def load(cls, path):
        """Read a saved versioned settings document."""
        return cls.from_document(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path):
        """Atomically replace a saved settings document."""
        path = Path(path)
        staging = path.with_suffix(path.suffix + ".tmp")
        staging.write_text(
            json.dumps(self.document(), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        staging.replace(path)

    def validate_profile(self, profile):
        """Validate an unchanged mechanical envelope against the learning task."""
        if (
            profile.runtime.joint_names != ("gripper",)
            or profile.runtime.control_hz != 50
            or (profile.runtime.left_feature, profile.runtime.right_feature)
            != ("left.normal_force", "right.normal_force")
            or profile.initial_mode != "approach"
            or not profile.explicit_arm
            or not profile.allow_motion
            or profile.observe_only
            or profile.recording is not None
            or profile.student is not None
        ):
            raise ValueError("RL Teacher requires standalone 50 Hz gripper approach with stationary arm")
        if profile.teacher.contact_force_threshold_N is None:
            raise ValueError("Configure the reviewed contact threshold before starting RL Teacher")
        if not 0.02 <= self.observation.window_s <= 2.0:
            raise ValueError("Use a native history window between 0.02 and 2 seconds for the online owner")
        if profile.runtime.object_id.strip() in ("", "unspecified"):
            raise ValueError("Give the supported test object an explicit object ID")
        self.session.validate_target(profile.teacher.force_target_N)
        for target in (self.session.target_min_N, self.session.target_max_N):
            profile.teacher.validate_target(target)
        if (
            self.action.opening_deg_s > profile.safety.max_open_speed_deg_s
            or self.action.closing_deg_s > profile.safety.max_close_speed_deg_s
        ):
            raise ValueError("Checkpoint action scale exceeds the reviewed opening or closing speed limit")
