"""Finite gripper-only position interventions. Called by the existing Owner, never a bus client."""

import itertools
import math
import random

from lerobot.force_control.types import ControlPhase

SEED = 20261226
STAGES = ("early", "late", "hold")


def schedule(obj):
    rng = random.Random(f"{SEED}/{obj}")
    out = []
    for stage in STAGES:
        orders = list(itertools.permutations("CSP"))
        rng.shuffle(orders)
        for i, order in enumerate(orders, 1):
            for arm in order:
                out.append(
                    {"id": f"{obj}-{stage}-{i}-{arm}", "stage": stage, "block": i, "arm": arm, "pilot": False}
                )
    return out


def pilot(obj):
    return [
        {"id": f"{obj}-pilot-{i}", "stage": stage, "block": 0, "arm": arm, "pilot": True}
        for i, (stage, arm) in enumerate(
            (("hold", "C"), ("hold", "P"), ("hold", "S"), ("early", "C"), ("late", "C"), ("early", "P")), 1
        )
    ]


def absolute(q0, sign, delta, arm, tick):
    """No dependence on tracking error, subsequent force, or the accepted height of the first step."""
    return q0 + sign * delta if arm == "S" or (arm == "P" and tick == 0) else q0


class Sequence:
    """One run with independent, supported regrips. Only the Owner mutates this state."""

    def __init__(self, trials, delta, opening, speed, *, fractions=(0.35, 0.80)):
        if not trials or not math.isfinite(delta) or delta <= 0 or not 0 < fractions[0] < fractions[1] < 1:
            raise ValueError("Invalid response batch")
        if any(t["arm"] not in ("C", "S", "P") or t["stage"] not in STAGES for t in trials):
            raise ValueError("Unknown intervention or stage")
        self.trials, self.delta = trials, delta
        self.opening, self.speed = opening, speed
        self.fractions = fractions
        self.index = 0
        self.phase = "open"
        self.since = self.clear = self.contact = self.stable = self.write_ns = None
        self.tick = 0

    def before(self, owner, x, row):
        teacher, now = owner.controller, x.now_ns
        if self.phase == "done":
            row["grip_finished"] = True
            return
        if teacher.phase in (ControlPhase.DISABLED, ControlPhase.ARMED, ControlPhase.FAULT):
            return
        cfg = teacher.config
        f = x.force
        trial = self.trials[self.index]
        row["trial"] = trial["id"]
        if self.since is None:
            self.since = now
        if self.phase in ("open", "return"):
            at_open = (
                abs(x.q_prev_sent_deg - self.opening) < 0.001 and abs(x.q_measured_deg - self.opening) <= 1
            )
            clear = max(abs(f.left_N), abs(f.right_N)) < cfg.contact_force_threshold_N
            self.clear = (self.clear or now) if at_open and clear else None
            # Separately register unloading, then keep recording a pre-approach baseline.
            if self.clear is not None and now - self.clear >= 800_000_000:
                if self.phase == "return":
                    row["unloaded"] = True
                    self.index += 1
                    self.since = now
                    if self.index == len(self.trials):
                        self.phase = "done"
                        teacher.disable()
                        row["grip_finished"] = True
                    else:
                        self.phase = "open"
                        self.clear = None
                else:
                    teacher.approach(now, x.q_measured_deg)
                    self.phase = "build"
                    self.since = now
                    self.contact = self.stable = self.clear = self.write_ns = None
                    row["approach_start"] = True
            elif now - self.since > 6_000_000_000:
                raise RuntimeError("Open position or unloading unconfirmed")
        elif self.phase == "build":
            both = min(f.left_N, f.right_N) >= cfg.contact_force_threshold_N
            if both and self.contact is None:
                self.contact = now
            if teacher.phase == ControlPhase.FORCE_TRACK and both:
                level = f.mean_N / cfg.force_target_N
                self.stable = (self.stable or now) if abs(level - 1) <= 0.1 else None
                triggers = {
                    "early": level >= self.fractions[0],
                    "late": level >= self.fractions[1],
                    "hold": self.stable is not None and now - self.stable >= 500_000_000,
                }
                row["eligible"] = triggers
                if triggers[trial["stage"]]:
                    if owner.last_success_tick is None or owner.last_sent != x.q_prev_sent_deg:
                        raise RuntimeError("Missing successful pre-intervention position")
                    self.q0 = owner.last_sent
                    self.phase = "wave"
                    row.update(contact_age_ms=(now - self.contact) / 1e6, takeover=True)
            else:
                self.stable = None
            if self.phase == "build" and now - self.since >= 8_000_000_000:
                row["missed_trigger"] = True
                self.reopen(teacher, x)
        if self.phase == "wave":
            if self.tick and self.write_ns is None:
                raise RuntimeError("Missing submission time")
            if self.tick and now - self.write_ns >= 600_000_000:
                self.reopen(teacher, x)
            else:
                target = absolute(self.q0, teacher.close_sign, self.delta, trial["arm"], self.tick)
                if self.tick == 0 or (trial["arm"] == "P" and self.tick == 1):
                    teacher.move_to(now, x.q_measured_deg, target)
                row.update(wave_tick=self.tick, q0_deg=self.q0, experiment_target_deg=target)
                self.tick += 1
        row["response_phase"] = self.phase

    def reopen(self, teacher, x):
        teacher.move_to(x.now_ns, x.q_measured_deg, self.opening, self.speed)
        self.phase = "return"
        self.since = x.now_ns
        self.clear = None
        self.tick = 0
