"""Causal, VLA-independent force-feedback features for recorded and simulated observations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class FeedbackBatch:
    """Decision-aligned arrays with one row per observation or independent simulation.

    All angles are degrees with positive direction toward closure. A previous command is a
    successful host write. Each history contains only its own physical/command context,
    oldest to newest. All timestamps use the same monotonic nanosecond clock. Invalid current
    observations use NaN; invalid or left-padded history entries have a false source mask.
    """

    anchor_ns: np.ndarray
    dt_s: np.ndarray
    target_n: np.ndarray
    mode_feedback: np.ndarray
    measured_close_deg: np.ndarray
    prev_command_close_deg: np.ndarray
    prev_feedback_delta_deg: np.ndarray
    force_now: np.ndarray
    force: np.ndarray
    force_time_ns: np.ndarray
    force_arrival_ns: np.ndarray
    force_mask: np.ndarray
    position: np.ndarray
    position_time_ns: np.ndarray
    position_mask: np.ndarray
    command: np.ndarray
    command_delta: np.ndarray
    command_time_ns: np.ndarray
    command_mask: np.ndarray
    command_delta_mask: np.ndarray
    previous_anchor_ns: np.ndarray | None = None

    def take(self, selection):
        """Preserve a batch dimension when selecting an array of rows."""
        if isinstance(selection, (int, np.integer)):
            selection = np.array([selection])
        return type(self)(
            **{key: None if val is None else np.asarray(val)[selection] for key, val in vars(self).items()}
        )


def _eligible(time_ns, valid, anchor_ns, duration_ms):
    end = np.asarray(anchor_ns, dtype=np.int64)[:, None]
    return np.asarray(valid, dtype=bool) & (time_ns > end - duration_ms * 1_000_000) & (time_ns <= end)


def _ends(values, mask):
    """Get first and last eligible sample without repeating a missing observation."""
    shape = (len(values), *values.shape[2:])
    if values.shape[1] == 0:
        return np.full(shape, np.nan), np.full(shape, np.nan)
    rows = np.arange(len(values))
    dtype = np.result_type(values.dtype, np.float32)
    first = values[rows, mask.argmax(1)].astype(dtype, copy=True)
    last = values[rows, values.shape[1] - 1 - mask[:, ::-1].argmax(1)].astype(dtype, copy=True)
    valid = mask.any(1)
    first[~valid] = np.nan
    last[~valid] = np.nan
    return first, last


def _moments(values, mask):
    count = mask.sum(1)
    mean = np.where(mask, values, 0).sum(1) / count.clip(min=1)
    std = np.sqrt(np.where(mask, (values - mean[:, None]) ** 2, 0).sum(1) / count.clip(min=1))
    return np.where(count > 0, mean, np.nan), np.where(count > 0, std, np.nan)


def _base(batch):
    mask = _eligible(batch.command_time_ns, batch.command_mask, batch.anchor_ns, 100)
    mask &= np.isfinite(batch.command)
    delta = mask & batch.command_delta_mask & np.isfinite(batch.command_delta)
    avg, std = _moments(batch.command_delta, delta)
    first, last = _ends(batch.command, mask)
    return np.column_stack(
        (
            batch.target_n,
            batch.mode_feedback,
            batch.measured_close_deg,
            batch.prev_command_close_deg - batch.measured_close_deg,
            batch.dt_s,
            batch.prev_feedback_delta_deg,
            avg,
            std,
            last - first,
            mask.sum(1),
        )
    )


def _trend(batch, force_mask):
    mask = force_mask & _eligible(batch.force_time_ns, batch.force_mask, batch.anchor_ns, 20)
    mask &= np.isfinite(batch.force_now).all(axis=1)[:, None]
    values = (
        np.asarray(batch.force, dtype=np.float64) - np.asarray(batch.force_now, dtype=np.float64)[:, None, :]
    )
    first, last = _ends(values, mask)
    ts_first, ts_last = _ends(batch.force_time_ns - batch.anchor_ns[:, None], mask)
    active = mask.sum(1) >= 2
    scale = 20_000_000 / np.maximum(1, ts_last - ts_first)
    return np.column_stack((np.where(active[:, None], (last - first) * scale[:, None], 0.0), active))


def _ordered(values, mask, times, anchor, current):
    """Compress all eligible measured samples into eight ordered 25 ms bins with support."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 2:
        x = x[:, :, None]
    ref = np.asarray(current, dtype=np.float64).reshape(len(anchor), 1, x.shape[2])
    mask = mask & np.isfinite(ref[:, 0]).all(axis=1)[:, None]
    relative = x - ref
    age = np.asarray(anchor, dtype=np.int64)[:, None] - times
    bins = []
    for slot in range(8):
        lower = (7 - slot) * 25_000_000
        upper = (8 - slot) * 25_000_000
        valid = mask & (age <= upper) & ((age > lower) if slot < 7 else (age >= 0))
        n = valid.sum(1)
        mean = np.where(valid[:, :, None], relative, 0).sum(1) / n.clip(min=1)[:, None]
        bins.extend((mean, (n > 0)[:, None]))
    return np.column_stack(bins)


def _b2(batch, force_mask):
    """Reproduce the frozen stage-seven B2 feature order, including its previous-decision force."""
    pm = _eligible(batch.position_time_ns, batch.position_mask, batch.anchor_ns, 100) & np.isfinite(
        batch.position
    )
    pf, pl = _ends(batch.position, pm)
    if batch.position.shape[1]:
        span = np.where(
            pm.any(1),
            np.where(pm, batch.position, -np.inf).max(1) - np.where(pm, batch.position, np.inf).min(1),
            np.nan,
        )
    else:
        span = np.full(len(pm), np.nan)
    mask = force_mask & _eligible(batch.force_time_ns, batch.force_mask, batch.anchor_ns, 100)
    early, late = _ends(batch.force, mask)
    std = [_moments(batch.force[:, :, k], mask)[1] for k in range(2)]
    prev = batch.previous_anchor_ns
    if prev is None:
        prev = batch.anchor_ns - np.rint(batch.dt_s * 1e9).astype(np.int64)
    pmask = mask & (batch.force_time_ns <= prev[:, None]) & (batch.force_arrival_ns <= prev[:, None])
    _, prev_force = _ends(batch.force, pmask)
    return np.column_stack(
        (pl - pf, span, pm.sum(1), late - early, *std, batch.force_now - prev_force, mask.sum(1))
    )


def _available_force(force, time_ns, arrival_ns, mask, anchor_ns):
    return (
        _eligible(time_ns, mask, anchor_ns, 200)
        & (arrival_ns <= anchor_ns[:, None])
        & np.isfinite(force).all(axis=2)
    )


def ordered_force_history(force, force_time_ns, force_arrival_ns, force_mask, anchor_ns, force_now):
    """Return the left/right relative means and support of eight causal 25 ms bins.

    This sensor-only (batch, 24) context is shared by high- and low-level models. Neither
    a task reference nor knowledge of the current grasp's intended force is needed.
    """
    mask = _available_force(force, force_time_ns, force_arrival_ns, force_mask, anchor_ns)
    return _ordered(force, mask, force_time_ns, anchor_ns, force_now).astype(np.float32)


_ARCHIVE = {
    "S0": "outputs/b601_stage8_algorithm/multiscale/weights/S0_s{seed}.pt",
    "S1": "outputs/b601_algorithm_stage7/contact/weights/current_s{seed}.pt",
    "S2": "outputs/b601_algorithm_stage7/contact/weights/short_trend_s{seed}.pt",
    "S3": "outputs/b601_algorithm_stage7/contact/sensitivity/force_200ms_s{seed}.pt",
    "S4": "outputs/b601_stage8_algorithm/multiscale/weights/S4_s{seed}.pt",
    "SLOW": "outputs/b601_algorithm_stage7/contact/weights/slope_window_base_s{seed}.pt",
    "S5": "outputs/b601_algorithm_stage7/small_brain/weights/B2_s{seed}.pt",
}


def encode_feedback(batch: FeedbackBatch, variant: str) -> np.ndarray:
    """Encode the selected candidate. S5 has 22 features plus a permanently masked gain slot."""
    if variant not in _ARCHIVE:
        raise ValueError(f"Unknown feedback representation {variant!r}")
    base = _base(batch)
    output = np.zeros((len(base), 23 if variant == "S5" else 72), dtype=np.float32)
    output[:, :10] = base
    if variant == "S0":
        return output
    output[:, 10:12] = batch.force_now
    if variant == "S1":
        return output
    if variant in ("S2", "S5"):
        force_mask = _available_force(
            batch.force, batch.force_time_ns, batch.force_arrival_ns, batch.force_mask, batch.anchor_ns
        )
        if variant == "S2":
            output[:, 12:15] = _trend(batch, force_mask)
        else:
            output[:, 12:22] = _b2(batch, force_mask)
        return output
    output[:, 12:36] = ordered_force_history(
        batch.force,
        batch.force_time_ns,
        batch.force_arrival_ns,
        batch.force_mask,
        batch.anchor_ns,
        batch.force_now,
    )
    if variant == "S3":
        return output
    pm = _eligible(batch.position_time_ns, batch.position_mask, batch.anchor_ns, 200) & np.isfinite(
        batch.position
    )
    cm = _eligible(batch.command_time_ns, batch.command_mask, batch.anchor_ns, 200) & np.isfinite(
        batch.command
    )
    output[:, 36:52] = _ordered(
        batch.position, pm, batch.position_time_ns, batch.anchor_ns, batch.measured_close_deg
    )
    output[:, 52:68] = _ordered(
        batch.command, cm, batch.command_time_ns, batch.anchor_ns, batch.prev_command_close_deg
    )
    if variant == "S4":
        force_mask = _available_force(
            batch.force, batch.force_time_ns, batch.force_arrival_ns, batch.force_mask, batch.anchor_ns
        )
        output[:, 68:71] = _trend(batch, force_mask)
    return output


def checkpoint_path(repo_root, variant, seed=42):
    """Resolve an independently versioned immutable real-data policy checkpoint."""
    if variant not in _ARCHIVE:
        raise ValueError(f"Unknown feedback representation {variant!r}")
    return Path(repo_root) / _ARCHIVE[variant].format(seed=seed)


def load_real_policy(repo_root, variant, seed=42):
    """Return the frozen physical-degree-per-decision model and its training normalization."""
    from .pilot_experiment import load_action_mlp

    return load_action_mlp(checkpoint_path(repo_root, variant, seed))
