"""Deterministic, motor-side contact dynamics for action-dependent feedback experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .multiscale_feedback import FeedbackBatch

RAW_HZ = 400
CONTROL_HZ = 50
SUBSTEPS = RAW_HZ // CONTROL_HZ
RAW_NS = 1_000_000_000 // RAW_HZ
CONTROL_NS = SUBSTEPS * RAW_NS
DT = 1 / CONTROL_HZ
WARM_TICKS = 21


@dataclass(frozen=True)
class ContactProfile:
    """Assumed motor-side contact and servo parameters, unrelated to object identity."""

    name: str
    family: str
    split: str
    stiffness_n_deg: float
    curvature: float
    relaxation_fraction: float
    relaxation_s: float
    servo_s: float
    delay_samples: int
    max_speed_deg_s: float
    noise_n: float


@dataclass(frozen=True)
class SimSettings:
    """Physical parameters shared by every policy and tuning/evaluation condition."""

    ticks: int = 250
    pulse_start_s: float = 2.0
    pulse_end_s: float = 2.8
    surface_displacement_deg: float = 4.0
    initial_force_n: float = 0.22
    lower_angle_deg: float = -310.0
    upper_angle_deg: float = 20.0
    max_increment_deg: float = 2.4
    finger_limit_n: float = 12.0
    band_n: float = 0.35
    sustain_ticks: int = 10


@dataclass(frozen=True)
class Trial:
    """One independently seeded initial state and disturbance schedule."""

    profile: ContactProfile
    target_n: float
    pulse_sign: int
    seed: int


def contact_force(indent, relaxed, stiffness, curvature, relaxation_fraction):
    """Return unilateral normal force. Curvature uses a reference length of 20 motor degrees."""
    depth = np.maximum(indent, 0.0)
    elastic = depth + curvature * depth**2 / 20.0
    return np.where(
        depth > 0, np.maximum(0, stiffness * (elastic + relaxation_fraction * (depth - relaxed))), 0
    )


class ContactBatch:
    """Advance many independent contacts on one explicit clock, with paired innovations.

    Each 50 Hz action changes the reference used by eight subsequent 400 Hz physical steps.
    Simulated force sensors publish 0.2 ms after their measurement. The decision follows
    the latest measurement by 0.5 ms. A distinct 50 Hz position receipt is 12.5 ms old.
    """

    def __init__(self, trials: list[Trial], config=SimSettings(), *, initial_gap_deg=None):
        """Place each trial at the same light-load equilibrium with recorded, paired prehistory."""
        self.trials, self.config = trials, config
        self.size = len(trials)
        self.target = np.asarray([t.target_n for t in trials], dtype=float)
        self.pulse_sign = np.asarray([t.pulse_sign for t in trials], dtype=float)
        self.row = np.arange(self.size)
        self.k = np.asarray([t.profile.stiffness_n_deg for t in trials])
        self.curve = np.asarray([t.profile.curvature for t in trials])
        self.relax = np.asarray([t.profile.relaxation_fraction for t in trials])
        self.relax_alpha = -np.expm1(-1 / (RAW_HZ * np.asarray([t.profile.relaxation_s for t in trials])))
        # This is the exact first-order position update used by FakePlant and force_rl's fixed clock.
        self.servo_alpha = -np.expm1(-1 / (RAW_HZ * np.asarray([t.profile.servo_s for t in trials])))
        self.max_step = np.asarray([t.profile.max_speed_deg_s / RAW_HZ for t in trials])
        self.delay = np.asarray([t.profile.delay_samples for t in trials], dtype=int)
        self.noise_sd = np.asarray([t.profile.noise_n for t in trials])
        self._tick = WARM_TICKS
        self._raw = self._tick * SUBSTEPS
        total = WARM_TICKS + config.ticks + 1
        raw_total = total * SUBSTEPS + 1
        seeds, self.seed_index = np.unique([t.seed for t in trials], return_inverse=True)
        offsets, loads, noise = [], [], []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            # Independently vary opening across mechanical families; expose no material ID to a learner.
            offsets.append(rng.uniform(-238.0, -105.0))
            loads.append(rng.uniform(-0.11, 0.11))
            noise.append(rng.normal(size=(raw_total, 2)).astype(np.float32))
        self.surface = np.asarray(offsets)[self.seed_index]
        self.imbalance = np.asarray(loads)[self.seed_index]
        self.innovations = np.stack(noise)
        # Solve k*(d+curvature*d^2/20)=F0 stably, including zero curvature.
        depth = (2 * config.initial_force_n / self.k) / (
            1 + np.sqrt(1 + self.curve * config.initial_force_n / (5 * self.k))
        )
        if initial_gap_deg is not None:
            depth = np.full(self.size, -float(initial_gap_deg))
        self.q = self.surface + depth
        self.reference = self.q.copy()
        self.memory = np.maximum(depth, 0)
        self.mean_force = contact_force(depth, self.memory, self.k, self.curve, self.relax)
        self.active = np.ones(self.size, dtype=bool)
        self.stop_tick = np.full(self.size, -1, dtype=int)
        self._q_hist = np.empty((self.size, raw_total), dtype=float)
        self._ref_hist = np.empty((self.size, raw_total), dtype=float)
        self._force_hist = np.empty((self.size, raw_total, 2), dtype=np.float32)
        self._cmd = np.empty((self.size, total), dtype=float)
        self._deltas = np.empty_like(self._cmd)
        warm = slice(0, self._raw + 1)
        self._q_hist[:, warm] = self.q[:, None]
        self._ref_hist[:, warm] = self.reference[:, None]
        finger_load = self._finger_load()
        self._force_hist[:, warm] = (
            finger_load[:, None, :] + self.noise_sd[:, None, None] * self.innovations[self.seed_index, warm]
        )
        self._cmd[:, : self._tick] = self.reference[:, None]
        self._deltas[:, : self._tick] = 0.0
        self.clock_offset_ns = 1_000_000_000

    def _finger_load(self):
        return np.column_stack(
            (self.mean_force * (1 + self.imbalance), self.mean_force * (1 - self.imbalance))
        )

    def observation(self, back_ticks=0):
        """Expose current observations and past sources; never include the current candidate action."""
        tick = self._tick - back_ticks
        if tick <= 0 or back_ticks < 0:
            raise ValueError("Requested a decision outside the acquired history")
        raw = tick * SUBSTEPS
        raw_ix = np.arange(max(0, raw - 79), raw + 1)
        pos_ix = np.arange(max(1, tick - 9), tick + 1) * SUBSTEPS - 5
        cmd_ix = np.arange(max(0, tick - 10), tick)
        force_ns = self.clock_offset_ns + raw_ix * RAW_NS
        anchor = self.clock_offset_ns + raw * RAW_NS + 500_000
        fshape, pshape, cshape = (self.size, len(raw_ix)), (self.size, len(pos_ix)), (self.size, len(cmd_ix))
        chronological = np.broadcast_to(force_ns, fshape)
        mask = np.ones(cshape, dtype=bool)
        return FeedbackBatch(
            anchor_ns=np.full(self.size, anchor, dtype=np.int64),
            dt_s=np.full(self.size, DT),
            target_n=self.target,
            mode_feedback=np.ones(self.size),
            measured_close_deg=self._q_hist[:, raw - 5],
            prev_command_close_deg=self._cmd[:, tick - 1],
            prev_feedback_delta_deg=self._deltas[:, tick - 1],
            force_now=self._force_hist[:, raw],
            force=self._force_hist[:, raw_ix[0] : raw + 1],
            force_time_ns=chronological,
            force_arrival_ns=np.broadcast_to(force_ns + 200_000, fshape),
            force_mask=np.ones(fshape, dtype=bool),
            position=self._q_hist[:, pos_ix],
            position_time_ns=np.broadcast_to(self.clock_offset_ns + pos_ix * RAW_NS, pshape),
            position_mask=np.ones(pshape, dtype=bool),
            command=self._cmd[:, cmd_ix[0] : tick],
            command_delta=self._deltas[:, cmd_ix[0] : tick],
            command_time_ns=np.broadcast_to(self.clock_offset_ns + cmd_ix * CONTROL_NS + 800_000, cshape),
            command_mask=mask,
            command_delta_mask=mask,
            previous_anchor_ns=np.full(self.size, anchor - CONTROL_NS, dtype=np.int64),
        )

    def advance(self, proposed):
        """Submit a bounded position increment; return truth/receipt diagnostics for that step."""
        action = np.asarray(proposed, dtype=float)
        if action.shape != (self.size,) or not np.isfinite(action).all():
            raise ValueError("One finite action per controlled plant is required")
        tick = self._tick - WARM_TICKS
        if tick >= self.config.ticks:
            raise RuntimeError("Simulation horizon completed")
        was_active = self.active.copy()
        cfg = self.config
        submitted = np.clip(
            self.reference + np.clip(action, -cfg.max_increment_deg, cfg.max_increment_deg),
            cfg.lower_angle_deg,
            cfg.upper_angle_deg,
        )
        delta = np.where(was_active, submitted - self.reference, 0.0)
        self.reference += delta
        self._cmd[:, self._tick] = self.reference
        self._deltas[:, self._tick] = delta
        peak_mean = np.zeros(self.size)
        peak_finger = np.zeros(self.size)
        for _ in range(SUBSTEPS):
            self._raw += 1
            k = self._raw
            self._ref_hist[:, k] = self.reference
            delayed = self._ref_hist[self.row, k - self.delay]
            update = np.clip(self.servo_alpha * (delayed - self.q), -self.max_step, self.max_step)
            self.q += np.where(self.active, update, 0.0)
            self._q_hist[:, k] = self.q
            time_s = (k - WARM_TICKS * SUBSTEPS) / RAW_HZ
            pulse = (
                self.pulse_sign * cfg.surface_displacement_deg
                if cfg.pulse_start_s <= time_s < cfg.pulse_end_s
                else 0.0
            )
            depth = np.maximum(0.0, self.q - self.surface - pulse)
            self.memory += self.relax_alpha * (depth - self.memory)
            self.mean_force = contact_force(depth, self.memory, self.k, self.curve, self.relax)
            finger = self._finger_load()
            measured = finger + self.noise_sd[:, None] * self.innovations[self.seed_index, k]
            self._force_hist[:, k] = measured
            peak_mean = np.maximum(peak_mean, self.mean_force)
            peak_finger = np.maximum(peak_finger, finger.max(axis=1))
            crossing = self.active & (measured.max(axis=1) > cfg.finger_limit_n)
            self.stop_tick[crossing] = tick
            self.active[crossing] = False
        self._tick += 1
        return {
            "active": was_active,
            "force": self.mean_force.copy(),
            "measured": self._force_hist[:, self._raw].mean(1),
            "raw_peak_mean": peak_mean,
            "raw_peak_finger": peak_finger,
            "q": self.q.copy(),
            "reference": self.reference.copy(),
            "delta": delta,
            "clipped": was_active & (np.abs(delta - action) > 1e-9),
        }
