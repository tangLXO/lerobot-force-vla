"""A single-use FV05 prediction envelope. No optimizer, actuation or live authority here."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import ClassVar

import numpy as np

from lerobot.force_rl.fv05_bursts import Cursor
from lerobot.force_rl.fv05_continuous import CONTINUOUS, RANDOM, Program, RandomCycle
from lerobot.force_rl.fv05_data import MS, WINDOW, Exposure
from lerobot.force_rl.fv05_pilot import PILOT, pilot_plan
from lerobot.force_rl.fv05_plan import plan
from lerobot.force_rl.fv05_retest import RETEST, SOURCE, STRENGTH, epoch, retest_plan

from .fv04 import RELATIVE, features
from .fv04_ds42 import DS_ID
from .fv04_online import FrozenFeedback, TeacherApproachWindow
from .fv05_cycle import HOLD_NS, NS, Cycle, cycle_for
from .fv05_online_v3 import actor_input


@dataclass(frozen=True)
class LearningWindow(TeacherApproachWindow):
    """Fully specified per grasp. Frozen evaluation has neither a sign nor an envelope."""

    stop_on_loss: ClassVar[bool] = True
    minimum_write_ns: ClassVar[int] = 5 * MS
    number: int = 0
    actual_version: str = ""
    parent_sha256: str = ""
    evidence: str = ""
    exposure: Exposure | None = None
    cycle: Cycle | RandomCycle | None = None

    def __post_init__(self):
        """Reject version, source, time or visibility mismatches before the first action."""
        super().__post_init__()
        random_cycle = isinstance(self.cycle, RandomCycle)
        if random_cycle and not isinstance(self, ContinuousWindow):
            raise ValueError("Random cycles require a continuous study")
        duration = self.cycle.duration_ns if random_cycle else HOLD_NS if self.cycle is not None else WINDOW
        if (
            type(self.number) is not int
            or self.number < 1
            or (not isinstance(self, ContinuousWindow) and self.number > 336)
            or self.duration_ns != duration
            or self.last_slot_min_ns != 10 * MS
            or self.evidence not in ("mock", "physical")
            or len(self.parent_sha256) != 64
            or not self.actual_version
        ):
            raise ValueError("Incomplete FV05 single-grasp contract")
        row = self.slot
        if isinstance(self, RetestWindow) and (
            self.study != RETEST
            or self.evidence != "physical"
            or self.actual_version != row.version
            or self.cycle is None
            or self.cycle.initial != (2.0 if row.condition == "X" else 3.0)
            or self.cycle.probe != "none"
            or self.exposure is not None
        ):
            raise ValueError("The fixed retest admits only the exact frozen controller and force sequence")
        if (
            self.cycle is not None
            and not random_cycle
            and (not isinstance(self.cycle, Cycle) or self.cycle != cycle_for(row, self.cycle.initial))
        ):
            raise ValueError("Unregistered probe or target sequence")
        if (
            bool(row.learn) != (self.exposure is not None)
            or (self.exposure is not None and not isinstance(self.exposure, Exposure))
            or (
                self.actual_version != row.version
                and not (
                    row.method in ("A", "R")
                    and (
                        self.actual_version == "S0"
                        or (
                            self.actual_version.startswith(row.method)
                            and self.actual_version[1:].isdigit()
                            and 0 < int(self.actual_version[1:]) < int(row.version[1:])
                        )
                    )
                )
            )
        ):
            raise ValueError("Wrong role/version or evaluation exploration")
        if self.actual_version == "S0" and self.parent_sha256 != DS_ID["sha256"]:
            raise ValueError("Wrong initial actor")

    @property
    def slot(self):
        """Bind the slot to its own schedule when reconstructing logged inputs."""
        return plan()[self.number - 1]

    @classmethod
    def from_record(cls, data):
        """Rebuild from the locked metadata, not a per-tick predicted offset."""
        target = {PILOT: PilotWindow, RETEST: RetestWindow, CONTINUOUS: ContinuousWindow}.get(
            data.get("study"), cls
        )
        if ("program" in data) != (target is ContinuousWindow):
            raise ValueError("Continuous program does not match the study")
        cycle_data = data.get("cycle")
        cycle_type = RandomCycle if cycle_data and cycle_data.get("protocol") == RANDOM else Cycle
        return target(
            **{
                **data,
                "exposure": Exposure(**data["exposure"]) if data["exposure"] else None,
                "cycle": cycle_type(**cycle_data) if cycle_data else None,
            }
        )


@dataclass(frozen=True)
class PilotWindow(LearningWindow):
    """An independent v3a study on the registered v2 physical staircase."""

    study: str = PILOT

    def __post_init__(self):
        """Use S0 only, with no exploration beyond the original five-tick envelope."""
        super().__post_init__()
        if (
            self.study != PILOT
            or self.actual_version != "S0"
            or self.cycle is None
            or self.exposure not in tuple(Exposure(w, 5, 650, 0.04, 0.85) for w in (0.1, 0.2, 0.4))
        ):
            raise ValueError("Changed pilot actor, event or exposure")

    @property
    def slot(self):
        """Bind one exact registered pair, sign and learning route."""
        slots = pilot_plan()
        if not 1 <= self.number <= len(slots):
            raise ValueError("Unregistered pilot position")
        return slots[self.number - 1]


@dataclass(frozen=True)
class ContinuousWindow(LearningWindow):
    """Single-route program. Every position requires its exact group parent."""

    study: str = CONTINUOUS
    program: dict = field(default_factory=dict, hash=False)

    @staticmethod
    def read_program(data):
        """Require the complete program without silently filling defaults."""
        if not isinstance(data, dict):
            raise ValueError("Missing continuous training program")
        try:
            registered = Program(**data)
        except TypeError as exc:
            raise ValueError("Missing or unknown program field") from exc
        canonical = asdict(registered)
        if "base_epoch" not in data:
            del canonical["base_epoch"]
        for key in ("bursts", "starts_deg"):
            # Keep earlier v3a records byte-compatible with their original digest.
            if key not in data and canonical[key] is None:
                del canonical[key]
        if data != canonical:
            raise ValueError("Incomplete continuous training program")
        return registered

    def __post_init__(self):
        """Retain an independent copy of the displayed program, including both event types."""
        if self.study != CONTINUOUS:
            raise ValueError("Wrong continuous training study")
        registered = self.read_program(self.program)
        canonical = asdict(registered)
        object.__setattr__(self, "program", {key: canonical[key] for key in self.program})
        super().__post_init__()
        permitted = (
            (registered.exposure(),)
            if registered.bursts is not None
            else tuple(Exposure(w, 5, 650, 0.04, 0.85) for w in (0.1, 0.2, 0.4))
        )
        if (
            self.actual_version != self.slot.version
            or self.cycle is None
            or self.cycle.probe != registered.probe(self.number)
            or (registered.random is not None) != isinstance(self.cycle, RandomCycle)
            or (registered.random is not None and self.cycle != registered.cycle(self.number))
            or self.exposure not in permitted
            or (registered.bursts is not None and self.cycle.probe != "build")
            or (self.actual_version != "S0" and self.parent_sha256 == DS_ID["sha256"])
        ):
            raise ValueError("Changed continuous actor, event or exposure")

    @property
    def burst_deadlines_ns(self):
        """Planned segment ends relative to first contact, independent of switching latency."""
        return self.cycle.deadlines_ns if isinstance(self.cycle, RandomCycle) else (5 * NS, 10 * NS, HOLD_NS)

    @property
    def bursts(self):
        """Regenerate this grasp's schedule from the approved program, never from action labels."""
        return Program(**self.program).events(self.number) if self.program.get("bursts") is not None else ()

    @property
    def burst_budget_deg(self):
        """The explicit operator limit, or None for the original multi-probe protocol."""
        return (self.program.get("bursts") or {}).get("budget_deg")

    @property
    def slot(self):
        """Reject positions beyond this operator's requested number of grasps."""
        return Program(**self.program).slot(self.number)


@dataclass(frozen=True)
class RetestWindow(LearningWindow):
    """Distinct protocol tag keeps all existing LearningWindow trace records unchanged."""

    study: str = RETEST

    @property
    def slot(self):
        """Resolve the exact pre-registered comparison slot."""
        if not 1 <= self.number <= 24:
            raise ValueError("Unregistered comparison slot")
        return retest_plan()[self.number - 1]


def replay_features(policy, batch):
    """Independently verify v3 inputs, retaining live +0.0 for zero-age feature digests."""
    window = getattr(policy, "window", None)
    if isinstance(window, (PilotWindow, ContinuousWindow)):
        return actor_input(batch, batch.target_n[0])[None]
    return features(batch)


class Sequence:
    """Causal single-template trigger or a predeclared schedule of bounded signed events."""

    def __init__(self, window: LearningWindow):
        """Reset exploration on a fresh capture only."""
        self.window = window
        self.slot = window.slot
        self.sign = {"": 0, "+": 1, "-": -1}[self.slot.sign]
        self.index = -1
        self.last = None
        self.stable_since = None
        cfg = window.exposure
        self.events = window.bursts if isinstance(window, ContinuousWindow) else ()
        self.cursor = None
        if isinstance(window, ContinuousWindow) and window.program.get("bursts") is not None:
            if (
                not self.events
                or self.events[0].stage != 0
                or any(event.amplitude > cfg.half_width or event.ticks > cfg.ticks for event in self.events)
            ):
                raise ValueError("Event outside the approved envelope")
            self.cursor = Cursor(self.events, window.burst_deadlines_ns, budget_deg=window.burst_budget_deg)
        self.offsets = (
            ()
            if cfg is None or self.cursor is not None
            else tuple(cfg.offset(np.arange(cfg.ticks), self.sign).tolist())
        )

    def step(self, row, mean):
        """Emit the exact signed contribution and the raw network output at this decision."""
        stamp = row["decision_anchor_ns"]
        if self.last is not None and stamp <= self.last:
            raise ValueError("Repeated or out-of-order attempt to explore")
        if self.last is not None and stamp - self.last > 40 * MS:
            self.stable_since = None
        self.last = stamp
        end = row["fv04"]["supported_end_ns"]
        elapsed = stamp - (end - self.window.duration_ns)
        if not 0 <= elapsed < self.window.duration_ns:
            raise ValueError("Missing feedback clock or late FV05 action")
        error = row["force_target_effective_N"] - row["force_mean_N"]
        noise = 0.0
        cfg = self.window.exposure
        cycle = self.window.cycle
        stage = cycle.stage(elapsed) if cycle else 0
        extra = {}
        if cycle:
            edge = row["fv04"]["target_effective_ns"] if stage else end - self.window.duration_ns
            if (
                row["force_target_effective_N"] != cycle.at(stage)
                or row["target_version"] != stage
                or edge > stamp
            ):
                raise ValueError("Inconsistent target at exploration boundary")
            extra = {"plateau": stage, "probe": cycle.probe, "since_edge_ns": stamp - edge}
        if self.cursor is not None:
            event_index, self.index, noise = self.cursor.step(elapsed, stage)
            if event_index == -1:
                if self.index != -1 or noise != 0.0:
                    raise ValueError("Unscheduled probe offset")
                sign = 0
            else:
                if not 0 <= event_index < len(self.events):
                    raise ValueError("Unexpected probe index")
                event = self.events[event_index]
                sign = event.sign
                if (
                    event.stage != stage
                    or not 0 <= self.index < event.ticks
                    or not 0 < noise * sign <= event.amplitude
                ):
                    raise ValueError("Unbounded or mistimed probe")
            extra.update(event_index=event_index, sign=sign, template={1: "+", -1: "-", 0: ""}[sign])
        elif cfg is not None and (cycle is None or cycle.probe_stage == stage):
            if cycle is None:
                fire = cfg.trigger(error, elapsed)
            elif isinstance(cycle, RandomCycle) and cycle.probe == "hold":
                # Witness a continuous 400 ms dwell on this plateau before the
                # five-tick event. An expired opportunity is never made up.
                target = cycle.at(stage)
                if not target - 0.10 <= row["force_mean_N"] <= target + 0.10:
                    self.stable_since = None
                elif self.stable_since is None:
                    self.stable_since = stamp
                fire = (
                    stamp - edge >= NS
                    and self.stable_since is not None
                    and stamp - self.stable_since >= 400 * MS
                    and cycle.deadlines_ns[stage] - elapsed >= 1500 * MS
                )
            elif cycle.probe == "hold":
                # A single signed template only after a witnessed three seconds of tracking.
                fire = 3 * NS <= stamp - edge < 3 * NS + cfg.until_ms * MS and abs(error) <= 0.25
            else:
                fire = cfg.trigger(cycle.direction(stage) * error, stamp - edge)
            if self.index >= 0 or fire:
                self.index += 1
            if 0 <= self.index < cfg.ticks:
                noise = self.offsets[self.index]
            if not np.isfinite(noise) or abs(noise) > cfg.half_width:
                raise ValueError("Unbounded exploration")
        return {
            "number": self.window.number,
            "version": self.window.actual_version,
            "parent": self.window.parent_sha256,
            "template": self.slot.sign,
            "step": self.index,
            "mean_deg": mean,
            "perturb_deg": noise,
            "proposal_deg": mean + noise,
            "triggered": self.index >= 0,
            "elapsed_ns": elapsed,
            **extra,
        }


class LearningFeedback(FrozenFeedback):
    """FV04 frozen delta policy plus a recorded training-only perturbation, before Owner Safety."""

    def __init__(self, path, window: LearningWindow):
        """Load the explicitly selected frozen actor and check its evidence kind."""
        super().__init__(path)
        self.window = window
        self.sequence = Sequence(window)
        v = window.actual_version
        origin = self.origin
        continuous = isinstance(window, ContinuousWindow)
        if continuous and v != "S0":
            route = window.slot.method
            evidence = f"v3a_{window.evidence}_replay"
            if (
                origin.get("continuous_study") != CONTINUOUS
                or not isinstance(origin.get("lock_sha256"), str)
                or len(origin["lock_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in origin["lock_sha256"])
                or origin.get("research_only") is not True
                or origin.get("evidence") != evidence
                or origin.get("source") != f"fv05_{evidence}_{route}"
                or origin.get("config", {}).get("route") != route
                or origin.get("s0") != DS_ID["sha256"]
                or origin.get("epoch") != epoch(v)
                or origin.get("frozen_only")
            ):
                raise ValueError("Wrong continuous learner, version or evidence")
        elif "continuous_study" in origin or str(origin.get("evidence", "")).startswith("v3a_"):
            raise ValueError("Unregistered v3a checkpoint for this study")
        if (
            self.identity["sha256"] != window.parent_sha256
            or self.net.method != "MLP-Summary"
            or self.net.normalization != RELATIVE
            or v == "T"
            or (v == "S0" and any(self.identity.get(k) != val for k, val in DS_ID.items()))
            or (
                v != "S0"
                and not continuous
                and (
                    origin.get("s0") != DS_ID["sha256"]
                    or origin["epoch"] != epoch(v)
                    or (origin.get("frozen_only") is True) != (v in SOURCE)
                    or (
                        v in SOURCE
                        and (
                            not isinstance(window, RetestWindow)
                            or origin.get("candidate") != v
                            or origin.get("study") != RETEST
                            or origin.get("candidate_sha256") != SOURCE[v]
                            or origin.get("steady_coefficient") != STRENGTH[v]
                        )
                    )
                    or origin.get("config", {}).get("route") != v[0]
                    or origin["source"] != f"fv05_{origin['evidence']}_{v[0]}"
                    or (window.evidence == "physical" and origin.get("evidence") != "physical")
                )
            )
        ):
            raise ValueError("FV05 role, parent, evidence kind or checkpoint changed")

    def bind_context(self, context):
        """Admit only the selected policy and registered single-grasp scope."""
        if context.supported != self.window:
            raise ValueError("Different approved exploration scope")
        super().bind_context(context)

    def predict(self, row):
        """Add the authorized offset once before the existing safety and submission path."""
        prediction = super().predict(row)
        details = self.sequence.step(row, prediction["delta_close_deg"])
        delta = details["proposal_deg"]
        prediction.update(
            fv05=details,
            delta_close_deg=delta,
            candidate_deg=row["q_prev_sent_deg"] + row["close_sign"] * delta,
            rate_deg_s=delta / row["dt_control_s"],
        )
        return prediction

    def verifier(self):
        """Use a separate envelope from the approved scope, ignoring the logged trigger decision."""
        seq = Sequence(self.window)

        def check(row, mean):
            expected = seq.step(row, mean)
            if row["student_prediction"].get("fv05") != expected:
                raise ValueError("FV05 trigger, parent, mean or perturbation did not replay")
            return expected["perturb_deg"]

        return check
