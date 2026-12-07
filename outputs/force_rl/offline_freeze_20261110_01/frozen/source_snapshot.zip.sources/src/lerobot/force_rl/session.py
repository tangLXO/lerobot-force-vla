"""Prepare and supervise an RL session without touching the gripper transport."""

import copy
import hashlib
import shutil
from pathlib import Path

from .config import RLConfig
from .observations import HISTORY_FEATURES, STATE_FEATURES
from .online import COMMANDS, OnlineControl
from .process import LearnerProcess, load_cpu_policy


def _digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class RLSession:
    """Run in the control supervisor. The Owner only uses the prepared adapter."""

    def __init__(self, profile):
        """Pin the BC artifact and prepare the independent learner process."""
        settings = profile.rl
        self.config = RLConfig.load(settings.settings)
        self.config.validate_profile(profile)
        self.output = profile.trace_root.parent / "rl"
        self.output.mkdir(parents=True, exist_ok=False)
        self.config.save(self.output / "config.json")
        bc_path = self.output / "bc.pt"
        shutil.copyfile(settings.bc_checkpoint, bc_path)
        self.bc = load_cpu_policy(bc_path, f"bc:{_digest(bc_path)[:12]}")
        self.backend = profile.backend
        self.validate_policy(self.bc)
        self.exploration_policy = load_cpu_policy(
            bc_path, f"{self.bc.version}:explore", exploration_std=self.config.sac.exploration_std
        )
        self.deployment = self.bc
        if settings.deployment_checkpoint is not None:
            path = settings.deployment_checkpoint
            self.deployment = load_cpu_policy(path, f"deploy:{_digest(path)[:12]}")
            self.validate_policy(self.deployment)
        self.learner = LearnerProcess(self.config, bc_path, settings.resume_checkpoint, self.output)
        self.object_id = profile.runtime.object_id
        self.sidecar = None

    def validate_policy(self, policy):
        """Check that an actor uses the reviewed feature and action contract."""
        contract = policy.contract
        if (
            contract.get("schema") != "force_rl_native_history_v1"
            or contract.get("observation") != self.config.document()["observation"]
            or tuple(contract.get("history_features", ())) != HISTORY_FEATURES
            or tuple(contract.get("state_features", ())) != STATE_FEATURES
            or policy.normalization.relative_force_rate != self.config.bc.relative_force_rate
            or policy.scale != self.config.action
            or policy.actor.config != self.config.model
        ):
            raise ValueError(
                "Checkpoint input, architecture or action scale differs from the reviewed configuration"
            )
        if self.backend == "b601" and contract.get("source") != "verified_teacher":
            raise ValueError("Hardware requires a checkpoint prepared from verified Teacher evidence")

    def start(self, cancelled):
        """Wait for a viable learner and prepare Owner-side inference."""
        self.learner.start(cancelled)
        self.control = OnlineControl(
            self.config,
            self.bc,
            self.deployment,
            self.learner,
            self.object_id,
            exploration_policy=self.exploration_policy,
        )
        self.poll()
        return self.control

    def poll(self):
        """Check recorder and learner health and warm incoming weights."""
        if self.sidecar is not None:
            self.sidecar.check_health()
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
            self.learner.close()
