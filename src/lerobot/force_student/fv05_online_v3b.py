"""Single-target FV05 v3b inference scope. A checkpoint never grants a physical session."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from lerobot.force_rl.fv05_v3b.common import LEVELS, MS, S0, STUDY

from .fv04 import RELATIVE
from .fv04_online import FrozenFeedback, TeacherApproachWindow
from .fv05_live import live_features


@dataclass(frozen=True)
class JointWindow(TeacherApproachWindow):
    """One explicit target, one fixed checkpoint and no added action. No placeholder probes."""

    stop_on_loss: ClassVar[bool] = True
    minimum_write_ns: ClassVar[int] = 5 * MS
    study: str = STUDY
    parent_sha256: str = ""
    model: str = ""
    slot: str = ""
    goal: float = 0
    role: str = ""
    number: int = 0
    evidence: str = ""

    def __post_init__(self):
        """Reject any mismatch in duration, goal, evidence class or registered role."""
        super().__post_init__()
        if (
            self.study != STUDY
            or self.duration_ns != 5000 * MS
            or self.last_slot_min_ns != 10 * MS
            or self.evidence not in ("mock", "physical")
            or self.slot not in ("A", "B")
            or self.goal not in (2.0, 3.0)
            or self.model not in ("S0", "v3b")
            or self.role not in ("screen", "learning")
            or (self.role == "learning" and self.model != "v3b")
            or type(self.number) is not int
            or self.number < 1
            or (self.role == "screen" and self.number > 24)
            or len(self.parent_sha256) != 64
            or any(x not in "0123456789abcdef" for x in self.parent_sha256)
            or (self.model == "S0") != (self.parent_sha256 == S0)
        ):
            raise ValueError("Invalid FV05 v3b scope")


class JointDeployment(FrozenFeedback):
    """Live inference is the ordinary FV04 MLP on actual history. No optimizer or value path."""

    # Owner provides a single causal, unpadded native history. Use the same checked encoder
    # for the two policies in the v3b screen and for the deployment timing replay.
    @staticmethod
    def single_features(batch):
        """Preserve the signed zero produced by FV04's negated timestamp difference."""
        x = live_features(batch)
        ages = x[0, 5:8]
        ages[ages == 0] = -0.0
        return x

    def __init__(self, path, window: JointWindow):
        """Bind one frozen model to the exact digest recorded before the grasp."""
        super().__init__(path)
        self.window = window
        meta = self.origin
        if self.identity["sha256"] != window.parent_sha256 or self.net.normalization != RELATIVE:
            raise ValueError("v3b actor identity mismatch")
        if window.model == "S0":
            if self.identity["sha256"] != S0:
                raise ValueError("Unrecognized reference")
        elif (
            meta.get("source") != "fv05_v3b_joint"
            or meta.get("study") != STUDY
            or meta.get("s0") != S0
            or meta.get("evidence") != "physical_replay"
            or meta.get("q") not in LEVELS
            or self.net.method not in ("MLP-Summary", "MLP-History")
            or meta.get("updates", 0) <= 0
            or not meta.get("training_uids")
            or not meta.get("training_state_sha256")
            or meta.get("research_only") is not True
            or sum(p.numel() for p in self.net.parameters()) != 26881
        ):
            raise ValueError("Not a verified v3b training export")

    def before_write(self, row, now):
        """Do not command closure beyond the maximum outward stroke of this screening station."""
        super().before_write(row, now)
        if self.window.role in ("screen", "learning"):
            from .fv05_screen import LIMITS

            end = LIMITS["goal_deg"] + LIMITS["max_travel_deg"]
            if not (row["q_after_safety_deg"] <= end and row["q_measured_deg"] <= end):
                raise ValueError("FV05 v3b outside supervised return travel")

    def bind_context(self, context):
        """Reject a target, window or object substitution before invoking feedback."""
        if (
            context.supported != self.window
            or context.target.target_force_N != self.window.goal
            or context.stamp.attempt.object_id != "development_bottle_" + self.window.slot
        ):
            raise ValueError("Wrong v3b object, permission window or target")
        super().bind_context(context)
