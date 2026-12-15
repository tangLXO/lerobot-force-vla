"""Paired software-only contact changes on the FV04 open-start plant."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from unittest.mock import patch

import fv04_fast as fast
import fv04_response as response
import numpy as np
import pandas as pd
from fv04_panel import CLASSIC, MLPS, calibration, check, model
from fv04_stress import stress_inputs

from lerobot.force_student.contact_simulation import ContactProfile, Trial, contact_force

GOALS = (2.0, 2.25, 2.5, 2.75, 3.0)
EVENTS = ("none", "build_change", "build_shift", "build_sag", "post_change", "post_sag", "out", "in")
# Elapsed times of the measured falls, rounded to the nearest 400 Hz sample interval.
ANCHORS = {
    "V13": (3.1062563875, 0.35500073, 7),
    "D03": (2.9297366875, 0.4025629825, 8),
    "D20": (2.51442506, 0.118660465, 7),
}
DESIGN_SEED = 2026121604
ON, OFF = round(fast.CFG.pulse_start_s * 400), round(fast.CFG.pulse_end_s * 400)


@dataclass(frozen=True)
class Scene(fast.Start):
    event: str = "none"
    damping: float = 0.0
    threshold: float = 0.0
    low_n: float = 0.0
    ramp: int = 7
    multiplier: float = 1.0
    anchor: str = "synthetic"
    block: int = 0


def contacts():
    # Four separately seeded replications per speed, stiffness and damping combination.
    result = []
    for i, (rep, soft, slow, c) in enumerate(
        product(range(4), (True, False), (True, False), (0.0, 0.003, 0.009))
    ):
        rng = np.random.default_rng(DESIGN_SEED + i * 997)
        k = rng.uniform(0.21, 0.38) if soft else rng.uniform(0.63, 1.12)
        servo = rng.uniform(0.125, 0.23) if slow else rng.uniform(0.045, 0.095)
        p = ContactProfile(
            f"P{i:02}",
            "soft" if soft else "firm",
            "additional",
            k,
            rng.uniform(0.01, 0.22),
            rng.uniform(0.03, 0.22),
            rng.uniform(0.28, 0.92),
            servo,
            int(rng.integers(3, 10)),
            rng.uniform(65, 83),
            rng.uniform(0.003, 0.012),
        )
        result.append((p, c, rep))
    return result


def scenes(indices, *, field=False):
    result = []
    params = contacts()
    # Use the same outward/inward convention and largest step as the original stress fixture.
    amp = max(s.trial.pulse_sign for s in stress_inputs())
    for i in indices:
        p, c, block = params[i]
        for j in range(6):
            seed = (820000 if field else 810000) + i * 100 + j
            rng = np.random.default_rng(seed)
            surface = rng.uniform(-246.5, -240.0)
            gap = rng.uniform(3.0, 11.0)
            phase = int(rng.integers(300_000, 2_450_000))
            write = int(rng.integers(1_100_000, 4_200_000))
            pulse = (1, 2, 4, 1, 4, amp)[j]
            gain = (0.65, 1.45, 1.1, 1.5, 0.7, 1.0)[(i + j) % 6]
            if field:
                design = product((3.0,), (50_000,), EVENTS[1:4], ANCHORS)
            else:
                design = product(GOALS, (50_000, 14_100_000), EVENTS, ("synthetic",))
            for goal, age, event, anchor in design:
                if field:
                    threshold, low, ramp = ANCHORS[anchor]
                else:
                    threshold = (0.84, 0.92, 0.96)[(j + i) % 3] * goal
                    low = (0.025, 0.115, 0.14, 0.28, 0.45, 0.65)[(j + 5 * i) % 6] * goal
                    ramp = 7 + (i + j) % 2
                trial = Trial(p, goal, {"out": pulse, "in": -pulse}.get(event, 0), seed)
                result.append(
                    Scene(
                        trial,
                        surface,
                        gap,
                        age,
                        phase,
                        write,
                        approach_age_ns=50_000,
                        event=event,
                        damping=c,
                        threshold=threshold,
                        low_n=low,
                        ramp=ramp,
                        multiplier=gain,
                        anchor=anchor,
                        block=block,
                    )
                )
    return tuple(result)


def spec(items):
    df = pd.DataFrame(
        [
            {
                **asdict(s.trial.profile),
                **{k: v for k, v in asdict(s).items() if k != "trial"},
                "goal_N": s.trial.target_n,
                "noise_seed": s.trial.seed,
                "pulse": s.trial.pulse_sign,
            }
            for s in items
        ]
    )
    df["stage"] = df.event.str.split("_").str[0].replace({"none": "normal", "out": "post", "in": "post"})
    return df


class Plant(fast.Station):
    """Damped unilateral force, with at most one change mechanism per attempt."""

    def __init__(self, cases, *, approach=False):
        self.c = np.array([s.damping for s in cases])
        self.events_enabled = False
        # Also include damping in the common approach. No mechanism is armed until after reset.
        with patch.object(fast, "Station", Plant):
            super().__init__(cases, approach=approach)
        if approach:
            return
        self.ramp = np.array([s.ramp for s in cases])
        self.gain = np.array([s.multiplier for s in cases])
        self.trigger = np.array([s.threshold for s in cases])
        self.low = np.array([s.low_n for s in cases])
        self.build = np.array([s.event.startswith("build_") for s in cases])
        self.timed = np.array([s.event.startswith("post_") for s in cases]) | (self.pulse_sign != 0)
        self.change = np.array([s.event.endswith("_change") for s in cases])
        self.shift = np.array([s.event.endswith("_shift") for s in cases])
        self.sag = np.array([s.event.endswith("_sag") for s in cases])
        self.switch = np.full(len(cases), -1, dtype=int)
        self.start_force = self.mean_force.copy()
        self.start_q = self.q.copy()
        self.events_enabled = True

    def _finger_load(self):
        if self._raw <= fast.WARM:
            return super()._finger_load()
        j = self._raw - fast.WARM
        # ContactBatch already applies the signed surface motion and the ordinary relaxation law.
        surface = self.surface
        if ON <= j < OFF:
            surface = surface + self.pulse_sign * fast.CFG.surface_displacement_deg
        velocity = 400 * (self.q - self._q_hist[:, self._raw - 1])
        damping = self.c * velocity * np.clip((self.q - surface) / 0.75, 0, 1)
        self.mean_force = np.maximum(0, self.mean_force + damping)
        if not self.events_enabled:
            return super()._finger_load()
        now = (self.build & (self.mean_force >= self.trigger)) | (self.timed & (j == ON))
        now &= (self.switch < 0) & self.active
        self.switch[now] = j
        self.start_q[now] = self.q[now]
        self.start_force[now] = self.mean_force[now]
        active = self.switch >= 0
        if not active.any():
            return super()._finger_load()
        elapsed = j - self.switch
        phase = np.clip(elapsed / self.ramp, 0, 1)
        # The changed law has a new intercept and slope. Displacement continues to affect force.
        changed = np.maximum(0, self.low + self.gain * self.k * (self.q - self.start_q))
        v = self.start_force * (1 - phase) + changed * phase
        force = np.where(self.change, v, self.mean_force)
        # An alternative permanent loss of indentation leaves the elastic slope law intact.
        offset = np.maximum(0, (self.start_q - self.surface) - self.low / self.k) * phase
        depth = np.maximum(0, self.q - self.surface - offset)
        self.memory -= np.where(
            self.shift & active, self.relax_alpha * (np.maximum(0, self.q - self.surface) - depth), 0
        )
        shifted = contact_force(depth, self.memory, self.k, self.curve, self.relax)
        shifted += self.c * velocity * np.clip(depth / 0.75, 0, 1)
        force = np.where(self.shift, np.maximum(0, shifted), force)
        # Temporary load loss and rebound over 120 ms; no permanent change of stiffness.
        fraction = self.low / np.maximum(self.start_force, 0.1)
        sag = phase * np.clip((48 - elapsed) / (48 - self.ramp), 0, 1)
        force = np.where(self.sag, force * (1 - sag * (1 - np.clip(fraction, 0, 1))), force)
        self.mean_force = np.where(active, force, self.mean_force)
        return super()._finger_load()


def controller(m, seed, n, reset_force=None):
    if m in MLPS:
        return model(m, seed).predict_batch
    if m == "A":
        ctrl = response.MatchedAdaptive(
            n,
            CLASSIC[m],
            calibration(),
            {**response.CAL, "contact_proxy_N": 0.1},
            {"estimate_expiry_ms": response.TUNE_EXPIRY, "adaptive_multiplier_bounds": [0.5, 1.5]},
        )
    else:
        ctrl = fast.policy("fixed", n, CLASSIC[m], None)
    if reset_force is not None:
        (ctrl.ip if m == "A" else ctrl).previous = reset_force.copy()
    return ctrl


def run(items, m, seed, *, intervention=None):
    start = Plant(items)
    predict = controller(m, seed, len(items), start.reset_force)
    switches = []
    if intervention:
        predict = intervention.wrap(predict)

    def record(env, actions):
        result = fast.Station.advance(env, actions)
        switches.append(env.switch.copy())
        return result

    # As in fv04_response.rollout, isolate the starting state inside each worker, leaving the
    # v2 integrator, decision eligibility, action projection, native checks and scores unchanged.
    with patch.object(fast, "cached_start", lambda _: start), patch.object(Plant, "advance", record):
        table, tape = fast.run(items, predict, trace=True)
    table["trigger_raw"] = tape["dynamic_transition"] = switches[-1]
    check(
        np.allclose(np.diff(tape["reference"], axis=1), tape["delta"][1:].T, atol=1e-9),
        "reference is not the integral of accepted actions",
    )
    check(np.allclose(tape["reference"][:, 0], start.reference + tape["delta"][0]), "reset")
    return table, tape
