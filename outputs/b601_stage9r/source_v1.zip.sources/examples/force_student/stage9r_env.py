"""Offline-only 50 Hz action and replay contract for the stage 9R comparison."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from stage8_feedback_protocol import PROFILES, SETTINGS

from lerobot.force_student.contact_simulation import (
    CONTROL_NS,
    RAW_NS,
    SUBSTEPS,
    ContactBatch,
    ContactProfile,
    Trial,
)
from lerobot.force_student.multiscale_feedback import FeedbackBatch, ordered_force_history

PLANT = replace(SETTINGS, ticks=300)
SWITCH_TICK = 210
SINGLE = (next(p for p in PROFILES if p.name == "train_firm1"),)
TRAIN_CONTACTS = tuple(p for p in PROFILES if p.split == "train")
DEV_CONTACTS = tuple(p for p in PROFILES if p.split == "dev")
# New parameter tuples. The first pair is within the training ranges of stiffness and delay.
HOLDOUT_CONTACTS = (
    ContactProfile("new_soft", "soft", "holdout", 0.205, 0.19, 0.09, 0.52, 0.044, 5, 92, 0.032),
    ContactProfile("new_firm", "firm", "holdout", 0.565, 0.105, 0.07, 0.45, 0.041, 6, 93, 0.029),
    ContactProfile("new_soft_delay", "soft", "stress", 0.115, 0.37, 0.18, 0.85, 0.064, 11, 74, 0.043),
    ContactProfile("new_firm_delay", "firm", "stress", 0.82, 0.20, 0.13, 0.52, 0.062, 9, 76, 0.039),
)


@dataclass(frozen=True)
class Case:
    profile: ContactProfile
    initial_force_n: float
    first_n: float
    second_n: float
    pulse: int
    seed: int


@dataclass(frozen=True)
class Reward:
    version: str = "b601.stage9r.decision_to_decision/1"
    scale: float = 0.2
    track: float = 0.9
    overshoot: float = 0.5
    outside_band: float = 0.18
    travel: float = 0.025
    change: float = 0.12
    safety_projection: float = 0.20
    near_single_finger_limit: float = 0.4
    failure: float = -2.0


REWARD = Reward()


@dataclass(frozen=True)
class Step:
    next_batch: FeedbackBatch
    target_n: np.ndarray
    proposed_deg: np.ndarray
    submitted_deg: np.ndarray
    submitted_mask: np.ndarray
    projected: np.ndarray
    receipt_ns: np.ndarray
    start_ns: np.ndarray
    end_ns: np.ndarray
    raw_ns: np.ndarray
    raw_arrival_ns: np.ndarray
    raw_force: np.ndarray
    raw_mask: np.ndarray
    reward: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray

    @property
    def bootstrap(self):
        return self.submitted_mask & ~self.terminated


def score_reward(raw_force, target_n, submitted, previous, projected, terminal, cfg=REWARD, plant=PLANT):
    """Use native measurements on this transition, with the goal that was active at its start."""
    err = raw_force.mean(2) - target_n[:, None]
    single_finger_margin = np.maximum(raw_force.max(axis=(1, 2)) - (plant.finger_limit_n - 1), 0.0)
    cost = (
        cfg.track * np.abs(err).mean(1)
        + cfg.overshoot * np.maximum(err.max(1), 0)
        + cfg.outside_band * (np.abs(err) > plant.band_n).mean(1)
        + cfg.travel * submitted**2
        + cfg.change * (submitted - previous) ** 2
        + cfg.safety_projection * projected
        + cfg.near_single_finger_limit * single_finger_margin
    )
    return np.where(terminal, cfg.failure, cfg.scale / (1 + cost))


class ContactEnv:
    """Act on the last successful reference and expose the next 50 Hz decision boundary."""

    def __init__(self, cases: list[Case], *, settings=PLANT, switch_tick=SWITCH_TICK):
        if not cases or len({c.initial_force_n for c in cases}) != 1:
            raise ValueError("A batched rollout needs a common initial preload")
        if not 0 < switch_tick < settings.ticks or not all(
            0 < c.first_n < settings.finger_limit_n
            and 0 < c.second_n < settings.finger_limit_n
            and c.pulse in (-1, 0, 1)
            for c in cases
        ):
            raise ValueError(
                "Finite positive goals, a valid pulse, and a switch within the horizon are required"
            )
        self.settings = replace(settings, initial_force_n=cases[0].initial_force_n)
        self.switch_tick = switch_tick
        self.tick = 0
        self.plant = ContactBatch(
            [Trial(c.profile, c.first_n, c.pulse, c.seed) for c in cases], self.settings
        )
        self.second_targets = np.array([c.second_n for c in cases])
        self.batch = self.plant.observation()

    def step(self, proposed_deg) -> Step:
        start = self.batch
        proposed = np.asarray(proposed_deg, dtype=float)
        advance = self.plant.advance(proposed)
        self.tick += 1
        if self.tick == self.switch_tick:
            self.plant.target = self.second_targets.copy()
        next_batch = self.batch = self.plant.observation()
        raw = next_batch.force[:, -SUBSTEPS:]
        raw_ns = next_batch.force_time_ns[:, -SUBSTEPS:]
        raw_arrival = next_batch.force_arrival_ns[:, -SUBSTEPS:]
        available = advance["active"]
        terminal = available & ~self.plant.active
        first_crossing = (raw.max(2) > self.settings.finger_limit_n).argmax(1)
        valid = available[:, None] & (~terminal[:, None] | (np.arange(SUBSTEPS) <= first_crossing[:, None]))
        stop_ns = raw_arrival[np.arange(len(available)), first_crossing]
        return Step(
            next_batch=next_batch,
            target_n=start.target_n,
            proposed_deg=proposed,
            submitted_deg=advance["delta"],
            submitted_mask=available,
            projected=advance["clipped"],
            receipt_ns=np.where(available, next_batch.command_time_ns[:, -1], -1),
            start_ns=start.anchor_ns,
            end_ns=np.where(terminal, stop_ns, next_batch.anchor_ns),
            raw_ns=raw_ns,
            raw_arrival_ns=raw_arrival,
            raw_force=raw,
            raw_mask=valid,
            reward=np.where(
                available,
                score_reward(
                    raw,
                    start.target_n,
                    advance["delta"],
                    start.prev_feedback_delta_deg,
                    advance["clipped"],
                    terminal,
                    plant=self.settings,
                ),
                0.0,
            ),
            terminated=terminal,
            truncated=available & ~terminal & (self.tick == self.settings.ticks),
        )


def action_bounds(batch: FeedbackBatch, settings=PLANT):
    """Use the same step and reference limits as the plant, in normalized action coordinates."""
    scale = settings.max_increment_deg
    reference = batch.prev_command_close_deg
    return np.column_stack(
        (
            np.maximum(-1, (settings.lower_angle_deg - reference) / scale),
            np.minimum(1, (settings.upper_angle_deg - reference) / scale),
        )
    ).astype(np.float32)


def encode(batch: FeedbackBatch, settings=PLANT):
    """Policy inputs from the published interface, with scale constants fixed before training."""
    anchor = batch.anchor_ns[:, None]
    f_history = ordered_force_history(
        batch.force,
        batch.force_time_ns,
        batch.force_arrival_ns,
        batch.force_mask,
        batch.anchor_ns,
        batch.force_now,
    )
    pos_ok = batch.position_mask[:, -6:] & (batch.position_time_ns[:, -6:] <= anchor)
    cmd_ok = batch.command_mask[:, -6:] & (batch.command_time_ns[:, -6:] <= anchor)
    start = batch.previous_anchor_ns[:, None]
    prior_force = (batch.force_time_ns <= start) & (batch.force_arrival_ns <= start) & batch.force_mask
    previous_ix = batch.force.shape[1] - 1 - prior_force[:, ::-1].argmax(1)
    previous_force = batch.force[np.arange(len(anchor)), previous_ix]
    step = np.where(prior_force.any(1)[:, None], batch.force_now - previous_force, 0.0)
    return np.column_stack(
        (
            batch.force_now / 4,
            batch.target_n / 4,
            (batch.target_n - batch.force_now.mean(1)) / 4,
            (batch.prev_command_close_deg - batch.measured_close_deg) / 3,
            step * 2,
            batch.dt_s / (CONTROL_NS / 1e9),
            np.where(pos_ok, (batch.position[:, -6:] - batch.measured_close_deg[:, None]) / 3, 0.0),
            pos_ok,
            np.where(cmd_ok & batch.command_delta_mask[:, -6:], batch.command_delta[:, -6:], 0.0),
            cmd_ok & batch.command_delta_mask[:, -6:],
            f_history,
            action_bounds(batch, settings),
        )
    ).astype(np.float32)


def validation_evidence():
    """Use common random numbers to isolate sign, delay, and receipt alignment."""
    case = Case(SINGLE[0], 1.2, 3, 5, 0, 91001)
    plant = ContactEnv([case] * 3)
    start = plant.batch.anchor_ns.copy()
    frames = [plant.step([0.60, 0, -0.60])]
    for _ in range(9):
        frames.append(plant.step([0, 0, 0]))
    differences = np.concatenate([s.raw_force[0] - s.raw_force[1] for s in frames])
    other = np.concatenate([s.raw_force[2] - s.raw_force[1] for s in frames])
    raw_ns = np.concatenate([s.raw_ns[0] for s in frames])
    detect = np.flatnonzero(np.abs(differences).max(1) > 1e-5)[0]
    return {
        "decision_period_ms": CONTROL_NS / 1e6,
        "raw_period_ms": RAW_NS / 1e6,
        "receipt_after_anchor_ms": float((frames[0].receipt_ns[0] - start[0]) / 1e6),
        "first_detectable_force_difference_ms_after_anchor": float((raw_ns[detect] - start[0]) / 1e6),
        "close_minus_hold_at_100ms_N": list(map(float, differences[5 * SUBSTEPS - 1])),
        "open_minus_hold_at_100ms_N": list(map(float, other[5 * SUBSTEPS - 1])),
        "max_pre_effect_difference_N": float(np.abs(differences[:detect]).max(initial=0.0)),
    }
