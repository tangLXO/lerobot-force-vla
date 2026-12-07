"""Read the frozen ten-run Force-VLA pilot and its pre-decision sensor histories."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CONTRACT_PATH = Path("outputs/b601_algorithm_stage7/DATA_CONTRACT.json")
CONTRACT_VERSION = "1.0.0"


@dataclass(frozen=True)
class PilotEpisode:
    """One complete acquisition; annotations and post-decision labels stay in ticks."""

    run_uid: str
    episode_uid: str
    split: str
    task: str
    ticks: pd.DataFrame
    native: pd.DataFrame


def sha256_file(path: Path) -> str:
    """Read one immutable source and return its SHA-256 digest."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _frozen_path(root, record):
    path = root / record["path"]
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"Frozen pilot input differs: {path}")
    return path


def _decision_context(ticks):
    # The exit decision sees its own preceding grasp. Its outcome is first available
    # to the following decision. The pure touch/reset is part of the current grasp.
    identity = ticks[["epoch", "target_version", "segment_id"]]
    changed = identity.ne(identity.shift()).any(axis=1).to_numpy()
    changed |= ticks.observation_start_frame.to_numpy() == np.arange(len(ticks))
    stage = ticks.feedback_stage
    exit_tick = stage.shift().eq("force_feedback") & ~stage.eq("force_feedback")
    changed |= exit_tick.shift(fill_value=False).to_numpy()
    return np.maximum.accumulate(np.where(changed, np.arange(len(ticks)), 0))


def _annotate(ticks, meta, segments):
    ticks = ticks.reset_index(drop=True).copy()
    if not np.array_equal(ticks.frame_index, np.arange(len(ticks))):
        raise ValueError(f"Non-contiguous saved frame sequence in {meta['run_uid']}")
    ticks["target_N"] = meta["target_N"]
    ticks["gain_id"] = meta["gain_id"]
    ticks["delta_close_deg"] = ticks.close_sign * (ticks.q_sent_deg - ticks.q_prev_sent_deg)
    submitted = ticks.send_status.eq("submitted") & ticks.submission_complete & ticks.action_label_valid
    ticks["valid_feedback_label"] = (
        submitted
        & ticks.label_valid
        & ticks.teacher_active
        & ticks.feedback_stage.eq("force_feedback")
        & ticks.gripper_action_source.eq("teacher")
        & ~ticks.safety_override
    )
    force_age = ticks.decision_anchor_ns - ticks.force_timestamp_ns
    grip_age = ticks.decision_anchor_ns - ticks.grip_rx_ns
    ticks["current_force_valid"] = (
        ticks.force_valid
        & force_age.between(0, ticks.force_max_age_ms * 1e6)
        & ticks.force_arrival_timestamp_ns.le(ticks.decision_anchor_ns)
        & np.isfinite(ticks[["force_left_N", "force_right_N"]]).all(axis=1)
    )
    ticks["current_position_valid"] = (
        ticks.feedback_valid
        & grip_age.between(0, ticks.joint_feedback_max_age_ms * 1e6)
        & np.isfinite(ticks.q_measured_deg)
    )
    interval = ticks.decision_anchor_ns.diff().fillna(1)
    gap = ticks.tick_id.diff().fillna(1).ne(1) | interval.le(0) | interval.gt(60_000_000)
    ticks["observation_start_frame"] = np.maximum.accumulate(np.where(gap, np.arange(len(ticks)), 0))
    ticks["history_start_frame"] = _decision_context(ticks)
    prior = np.zeros(len(ticks), dtype=np.float64)
    prior_valid = np.zeros(len(ticks), dtype=bool)
    previous_delta, has_previous = 0.0, False
    for i, row in enumerate(ticks.itertuples(index=False)):
        if row.history_start_frame == i or row.feedback_stage != "force_feedback":
            previous_delta, has_previous = 0.0, False
        prior[i], prior_valid[i] = previous_delta, has_previous
        if row.valid_feedback_label:
            previous_delta, has_previous = row.delta_close_deg, True
    ticks["prev_delta_close_deg"] = prior
    ticks["prev_feedback_delta_valid"] = prior_valid

    segments = segments.sort_values("first_frame")
    starts = segments.first_frame.to_numpy(dtype=np.int64)
    ends = segments.last_frame.to_numpy(dtype=np.int64)
    if starts[0] != 0 or ends[-1] != len(ticks) - 1 or not np.array_equal(starts[1:], ends[:-1] + 1):
        raise ValueError(f"Stage segments do not partition {meta['run_uid']}")
    segment_indices = np.searchsorted(starts, ticks.frame_index, side="right") - 1
    if not np.array_equal(segments.stage.to_numpy()[segment_indices], ticks.stage):
        raise ValueError(f"Phase annotation disagrees in {meta['run_uid']}")
    ids = [f"{meta['run_uid']}/{int(tick)}" for tick in segments.first_tick]
    ticks["event_id"] = np.asarray(ids)[segment_indices]
    ticks["event_supported"] = segments.stage_evidence_supported.to_numpy()[segment_indices]
    ticks["event_returned_to_band"] = segments.qualified_closed_loop_return.to_numpy()[segment_indices]
    return ticks


def load_pilot_data(repo_root: str | Path) -> list[PilotEpisode]:
    """Read immutable cached observations, verifying the checksums used by all models."""
    root = Path(repo_root).resolve()
    contract = json.loads((root / CONTRACT_PATH).read_text(encoding="utf-8"))
    if contract["version"] != CONTRACT_VERSION:
        raise ValueError(f"Unsupported pilot contract version {contract['version']}")
    sources = contract["reader_inputs"]
    ticks = pd.read_parquet(_frozen_path(root, sources["aligned_ticks"]))
    native = pd.read_parquet(_frozen_path(root, sources["native_force"]))
    segments = pd.read_csv(_frozen_path(root, sources["segments"]))
    flags = pd.read_parquet(_frozen_path(root, sources["control_evidence"]))
    ticks = ticks.merge(flags, how="left", on=["run_uid", "tick_id"], validate="one_to_one")
    if ticks.submission_complete.isna().any():
        raise ValueError("Missing command receipt evidence for a saved tick")
    episodes = []
    for meta in contract["episodes"]:
        uid = meta["run_uid"]
        frame = ticks.loc[ticks.run_uid.eq(uid)].sort_values("frame_index")
        raw = native.loc[native.run_uid.eq(uid)].sort_values("sequence").reset_index(drop=True)
        if len(frame) != meta["frames"] or len(raw) != meta["raw_samples"]:
            raise ValueError(f"Pilot input count disagrees in {uid}")
        if not frame.split.eq(meta["split"]).all() or not raw.episode_uid.eq(meta["episode_uid"]).all():
            raise ValueError(f"Episode identity or split disagrees in {uid}")
        frame = _annotate(frame, meta, segments.loc[segments.run_uid.eq(uid)])
        episodes.append(PilotEpisode(uid, meta["episode_uid"], meta["split"], meta["task"], frame, raw))
    return episodes


def _window_indices(anchors, times, duration_ns, context_start, *, arrived=None, origin=None, prior=False):
    """Pack real observations into a left-padded suffix, ordered by their source clock."""
    if len(times) > 1 and (times[1:] < times[:-1]).any():
        raise ValueError("Window inputs must be sorted on their measurement or completion clock")
    earliest = anchors - duration_ns
    after_boundary = context_start > 0
    # Valid samples measured at a new context's first anchor may enter immediately.
    earliest[after_boundary] = np.maximum(
        earliest[after_boundary], anchors[context_start[after_boundary]] - 1
    )
    left = np.searchsorted(times, earliest, side="right")
    right = np.searchsorted(times, anchors, side="right")
    selections = []
    for frame, (lo, hi) in enumerate(zip(left, right, strict=True)):
        ix = np.arange(lo, hi, dtype=np.int64)
        if arrived is not None:
            ix = ix[arrived[ix] <= anchors[frame]]
        if origin is not None:
            reference = origin[ix]
            ix = ix[(reference >= context_start[frame]) & (reference <= frame - int(prior))]
        selections.append(ix)
    width = max(1, max(map(len, selections), default=0))
    indices = np.zeros((len(anchors), width), dtype=np.int64)
    mask = np.zeros_like(indices, dtype=bool)
    for frame, ix in enumerate(selections):
        if len(ix):
            indices[frame, -len(ix) :] = ix
            mask[frame, -len(ix) :] = True
    return indices, mask


def _gather(source, ix, mask, *, pad=0):
    values = np.asarray(source)
    out = np.full((*mask.shape, *values.shape[1:]), pad, dtype=values.dtype)
    out[mask] = values[ix[mask]]
    return out


def causal_inputs(
    episode: PilotEpisode, window_ms: int | float, *, boundary: str = "grasp"
) -> dict[str, np.ndarray]:
    """Return each real native sample or device event in (decision - window, decision].

    Histories are oldest first, left padded. Invalid entries have value 0, provenance -1.
    Force requires both measurement and publication by the anchor. Position is de-duplicated
    by receive identity. Command histories require a successful *earlier* frame and a host
    write already completed. No interpolation or repeated upsampling creates new observations.
    For a learned intent head use boundary="observation": only recording and observed clock
    gaps delimit history. This view does not reveal reference resets or the Teacher's exit.
    """
    if isinstance(window_ms, bool) or not np.isfinite(window_ms) or window_ms <= 0:
        raise ValueError("A positive finite window duration in milliseconds is required")
    ticks, raw = episode.ticks, episode.native
    anchors = ticks.decision_anchor_ns.to_numpy(dtype=np.int64)
    if boundary not in ("grasp", "observation"):
        raise ValueError("boundary must be 'grasp' or 'observation'")
    context_field = "history_start_frame" if boundary == "grasp" else "observation_start_frame"
    context = ticks[context_field].to_numpy(dtype=np.int64)
    duration_ns = round(window_ms * 1_000_000)
    if duration_ns < 1:
        raise ValueError("Window duration is below the source clock resolution")
    forces = raw.loc[raw.is_valid & np.isfinite(raw[["force_left_N", "force_right_N"]]).all(axis=1)]
    forces = forces.sort_values(["timestamp_ns", "sequence"])
    measured = forces.timestamp_ns.to_numpy(dtype=np.int64)
    arrived = forces.arrival_timestamp_ns.to_numpy(dtype=np.int64)
    ix, ok = _window_indices(anchors, measured, duration_ns, context, arrived=arrived)
    out = {
        "force": _gather(forces[["force_left_N", "force_right_N"]].to_numpy(dtype=np.float32), ix, ok),
        "force_mask": ok,
        "force_time_ns": _gather(measured, ix, ok, pad=-1),
        "force_arrival_ns": _gather(arrived, ix, ok, pad=-1),
        "force_sequence": _gather(forces.sequence.to_numpy(dtype=np.int64), ix, ok, pad=-1),
    }
    packet_key = ["grip_rx_seq", "grip_rx_ns"]
    if boundary == "grasp":
        packet_key.insert(0, "epoch")
    positions = ticks.loc[ticks.current_position_valid].drop_duplicates(packet_key)
    positions = positions.sort_values(["grip_rx_ns", "frame_index"])
    position_time = positions.grip_rx_ns.to_numpy(dtype=np.int64)
    ix, ok = _window_indices(
        anchors, position_time, duration_ns, context, origin=positions.frame_index.to_numpy(dtype=np.int64)
    )
    out.update(
        position=_gather(positions.q_measured_deg.to_numpy(dtype=np.float64), ix, ok),
        position_mask=ok,
        position_time_ns=_gather(position_time, ix, ok, pad=-1),
        position_sequence=_gather(positions.grip_rx_seq.to_numpy(dtype=np.int64), ix, ok, pad=-1),
    )
    commands = ticks.loc[ticks.submission_complete & ticks.send_status.eq("submitted")].sort_values(
        ["grip_write_end_ns", "frame_index"]
    )
    command_time = commands.grip_write_end_ns.to_numpy(dtype=np.int64)
    ix, ok = _window_indices(
        anchors,
        command_time,
        duration_ns,
        context,
        origin=commands.frame_index.to_numpy(dtype=np.int64),
        prior=True,
    )
    deltas = commands.close_sign.to_numpy() * (
        commands.q_sent_deg.to_numpy() - commands.q_prev_sent_deg.to_numpy()
    )
    out.update(
        command=_gather(commands.q_sent_deg.to_numpy(dtype=np.float64), ix, ok),
        command_delta=_gather(deltas.astype(np.float64), ix, ok),
        command_mask=ok,
        command_time_ns=_gather(command_time, ix, ok, pad=-1),
        command_source_frame=_gather(commands.frame_index.to_numpy(dtype=np.int64), ix, ok, pad=-1),
    )
    if boundary == "grasp":
        out["command_is_reset"] = _gather(commands.feedback_stage.eq("reset").to_numpy(), ix, ok)
    return out
