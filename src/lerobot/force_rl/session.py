"""Prepare and supervise an RL session without touching the gripper transport."""

import copy
import hashlib
import shutil
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from .config import RLConfig
from .observations import HISTORY_FEATURES, STATE_FEATURES
from .online import COMMANDS, OnlineControl
from .process import LearnerProcess, load_cpu_policy
from .replay import REPLAY_SCHEMA


def _digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class FrozenRun:
    """Provide Owner status without constructing queues, optimizers or a learner process."""

    started = False
    saved = error = None

    def __init__(self):
        """Present immutable evaluation counters and inactive learning flags to the Owner."""
        self.progress, self.status = {}, {"updates": 0, "actor_updates": 0, "frozen": True}
        self.learning, self.actor_learning = SimpleNamespace(value=False), SimpleNamespace(value=False)

    def submit(self, kind, value):
        """Fail if the evaluator tries to queue training data or a save."""
        raise RuntimeError(f"Frozen session unexpectedly attempted to write learner data ({kind})")


class RLSession:
    """Run in the control supervisor. The Owner only uses the prepared adapter."""

    def __init__(self, profile, *, preflight=False, config=None, adaptive_estimator=None):
        """Pin the BC artifact and prepare the independent learner process."""
        settings = profile.rl
        self.config = config if config is not None else RLConfig.load(settings.settings)
        self.config.validate_profile(profile)
        self.output = profile.trace_root.parent / "rl"
        self.backend = profile.backend
        self.frozen = self.config.session.frozen_only
        self.has_student = profile.student is not None
        self.bc = self.exploration_policy = self.deployment = self.bc_digest = None
        if self.frozen and settings.resume_checkpoint is not None:
            raise ValueError("Frozen sessions use a deployment artifact, not a training resume")
        if not self.frozen and settings.bc_checkpoint is None:
            raise ValueError("Training starts from a verified BC checkpoint")
        if (
            self.backend == "b601"
            and self.config.stage10
            and (settings.bc_checkpoint is not None or settings.deployment_checkpoint is not None)
            and self.config.session.proposal_limit_deg_s is None
        ):
            raise ValueError(
                "Confirm the learned proposal speed limit before preparing a hardware checkpoint"
            )
        if not preflight:
            self.output.mkdir(parents=True, exist_ok=False)
            self.config.save(self.output / "config.json")
        if settings.bc_checkpoint is not None:
            bc_path = self._pin(settings.bc_checkpoint, "bc.pt", preflight)
            self.bc_digest = _digest(bc_path)
            self.bc = load_cpu_policy(
                bc_path, f"bc:{self.bc_digest[:12]}", supervised_only=self.backend == "b601"
            )
            self.validate_policy(self.bc, baseline=True)
            if not self.frozen:
                self.exploration_policy = load_cpu_policy(
                    bc_path, f"{self.bc.version}:explore", exploration_std=self.config.sac.exploration_std
                )
            self.deployment = self.bc
        if settings.deployment_checkpoint is not None:
            path = self._pin(settings.deployment_checkpoint, "input_deployment.pt", preflight)
            digest = _digest(path)
            self.deployment = load_cpu_policy(path, f"deploy:{digest[:12]}")
            self.validate_policy(self.deployment)
            if (
                self.backend == "b601"
                and self.deployment.contract.get("training_backend") != "b601"
                and (not self.frozen or settings.legacy_deployment_sha256 != digest)
            ):
                raise ValueError(
                    "Historical actors require an independently reviewed SHA256 for a frozen diagnosis"
                )
        self.adaptive = None
        if settings.adaptive_settings is not None:
            from .adaptive_ip import AdaptiveIP

            path = self._pin(settings.adaptive_settings, "adaptive_ip.json", preflight)
            self.adaptive = AdaptiveIP.load(
                path, hardware=self.backend == "b601", estimate_slope=adaptive_estimator
            )
        self.interaction_contract = {
            "replay_schema": REPLAY_SCHEMA,
            "backend": profile.backend,
            "control_hz": profile.runtime.control_hz,
            "close_sign": profile.close_sign,
            "safety": asdict(profile.safety),
            "contact_threshold_N": profile.teacher.contact_force_threshold_N,
            "contact_loss_threshold_N": self.config.session.contact_loss_threshold_N,
            "contact_loss_s": self.config.session.contact_loss_s,
            "proposal_limit_deg_s": self.config.session.proposal_limit_deg_s,
            "residual_limit_deg_s": self.config.session.residual_limit_deg_s,
        }
        if preflight and settings.resume_checkpoint is not None:
            self._check_resume(settings.resume_checkpoint)
        if self.frozen:
            self.learner = FrozenRun()
        elif not preflight:
            self.learner = LearnerProcess(
                self.config,
                bc_path,
                settings.resume_checkpoint,
                self.output,
                interaction_contract=self.interaction_contract if self.config.stage10 else None,
            )
        self.object_id = profile.runtime.object_id
        self.sidecar = None

    def _pin(self, source, filename, preflight):
        if preflight:
            return Path(source)
        target = self.output / filename
        shutil.copyfile(source, target)
        return target

    def _check_resume(self, path):
        import torch

        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        progress = checkpoint.get("progress", {})
        replay = checkpoint.get("replay", {})
        if self.config.stage10 and (
            checkpoint.get("kind") != "sac"
            or checkpoint.get("reward_version") != self.config.reward.version
            or replay.get("reward_version") != self.config.reward.version
            or replay.get("schema") != REPLAY_SCHEMA
            or progress.get("interaction_contract") != self.interaction_contract
            or progress.get("bc_sha256") != self.bc_digest
            or progress.get("update_interrupted", False)
        ):
            raise ValueError("Resume requires the same Stage 10 BC, reward, Replay and interaction contract")

    def validate_policy(self, policy, *, baseline=False):
        """Check that an actor uses the reviewed feature and action contract."""
        contract = policy.contract
        residual = contract.get("policy_kind") == "residual"
        scale = self.config.learner_action if residual else self.config.action
        if (
            contract.get("schema") != "force_rl_native_history_v1"
            or contract.get("observation") != self.config.document()["observation"]
            or tuple(contract.get("history_features", ())) != HISTORY_FEATURES
            or tuple(contract.get("state_features", ())) != STATE_FEATURES
            or policy.normalization.relative_force_rate != self.config.bc.relative_force_rate
            or policy.scale != scale
            or policy.actor.config != self.config.model
        ):
            raise ValueError(
                "Checkpoint input, architecture or action scale differs from the reviewed configuration"
            )
        if self.backend == "b601" and contract.get("source") != "verified_teacher":
            raise ValueError("Hardware requires a checkpoint prepared from verified Teacher evidence")
        if baseline and (residual or contract.get("sac_updates", 0)):
            raise ValueError("The BC baseline must be the original supervised policy")
        if residual and (
            self.config.session.residual_limit_deg_s is None
            or self.bc is None
            or contract.get("bc_sha256") != self.bc_digest
        ):
            raise ValueError("A residual checkpoint requires its exact frozen BC and residual action limit")
        if contract.get("reward_version", "").startswith("force-rl-reward-v3:"):
            if self.backend == "b601" and contract.get("training_backend") != "b601":
                raise ValueError("A mock or unidentified Stage 10 learner cannot be used on B601")
            if contract.get("proposal_limit_deg_s") != self.config.session.proposal_limit_deg_s:
                raise ValueError("This checkpoint used a different total action projection limit")

    def start(self, cancelled):
        """Wait for a viable learner and prepare Owner-side inference."""
        if not self.frozen:
            self.learner.start(cancelled)
        self.control = OnlineControl(
            self.config,
            self.bc,
            self.deployment,
            self.learner,
            self.object_id,
            exploration_policy=self.exploration_policy,
            adaptive=self.adaptive,
            has_student=self.has_student,
        )
        self.poll()
        if self.config.stage10 and self.control.staged_policy is not None:
            self.control.exploration_policy = self.control.staged_policy
        return self.control

    def poll(self):
        """Check recorder and learner health and warm incoming weights."""
        if self.sidecar is not None:
            self.sidecar.check_health()
        if self.frozen:
            return
        updated = self.learner.poll()
        if updated is not None:
            path, version = updated
            policy = load_cpu_policy(path, version)
            self.validate_policy(policy)
            self.control.staged_policy = policy
            path = Path(path)
            if path.name.startswith("actor_"):
                for earlier in self.output.glob("actor_*.pt"):
                    if earlier.name < path.name:
                        earlier.unlink(missing_ok=True)

    def status_row(self, row):
        """Merge supervisor save receipts into a detached Owner status row."""
        status = dict(row)
        learner = copy.deepcopy(self.learner.status)
        if self.learner.saved is not None:
            for key in ("updates", "actor_updates"):
                if key in self.learner.saved:
                    learner[key] = self.learner.saved[key]
        status["rl"] = {
            **copy.deepcopy(status.get("rl", {})),
            "learner": learner,
            "saved": copy.deepcopy(self.learner.saved),
            "learner_error": self.learner.error,
        }
        if self.sidecar is not None:
            status["rl_sidecar"] = self.sidecar.status
        return status

    def validate_request(self, kind, value, row):
        """Limit incoming events to reviewed RL controls and force targets."""
        if kind == "rl_command":
            if not isinstance(value, str) or value not in COMMANDS:
                raise ValueError("Unknown RL Teacher command")
        elif kind == "target":
            self.config.session.validate_target(value)
            if row.get("rl", {}).get("evaluation_index") is not None:
                raise ValueError("Finish or exit the current evaluation before changing its target")
        else:
            raise ValueError("Use the reviewed RL Teacher controls during an RL session")

    def start_evidence(self, sensor, owner, *, force_instance, timeout_s):
        """Start the independent camera-free Sidecar v2 writer."""
        from .sidecar import RLSidecarRecorder

        self.sidecar = RLSidecarRecorder(
            self.output / "evidence",
            sensor,
            owner,
            force_instance=force_instance,
            task=f"Contact force tracking for {self.object_id}",
            queue_capacity=self.config.session.transition_queue,
        )
        self.sidecar.start(timeout_s)

    @property
    def has_resources(self):
        """Report unresolved learner or recording resources during shutdown."""
        return self.learner.started or (self.sidecar is not None and self.sidecar.has_resources)

    def close(self, timeout_s):
        """Release the recording lease before Sensor disconnect."""
        try:
            if self.sidecar is not None:
                self.sidecar.close(timeout_s)
        finally:
            if not self.frozen:
                self.learner.close()
