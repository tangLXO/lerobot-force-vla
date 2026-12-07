"""Read verified Teacher episodes and reconstruct inputs for behavior cloning."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from lerobot.datasets.sensor_transaction import SensorTransactionError
from lerobot.datasets.sensor_window import SensorStreamReader
from lerobot.force_student.cache import check_split
from lerobot.force_student.data import holding_decision
from lerobot.force_student.prepare import _episode_inputs
from lerobot.sensors import SensorSample

from .observations import (
    FORCE_FEATURES,
    HISTORY_FEATURES,
    STATE_FEATURES,
    DecisionState,
    Observation,
    ObservationBuilder,
    ObservationConfig,
)

if TYPE_CHECKING:
    from .model import ActionScale


@dataclass(frozen=True)
class BCTick:
    """A control tick with separate observation and supervision availability."""

    tick_id: int
    anchor_ns: int
    observation: Observation | None
    speed_deg_s: float | None
    submitted_speed_deg_s: float | None
    target_N: float | None  # noqa: N815
    measured_force_N: float | None  # noqa: N815
    phase: str | None
    event: str | None
    exclusion: tuple[str, ...]
    input_error: str | None


@dataclass(frozen=True)
class PreparedEpisode:
    """An intact episode timeline assigned to a single split."""

    root: Path
    episode_uid: str
    split: str
    ticks: tuple[BCTick, ...]


@dataclass(frozen=True)
class PreparedData:
    """Verified timelines and their serializable preparation report."""

    episodes: tuple[PreparedEpisode, ...]
    report: dict

    @property
    def train(self) -> tuple[BCTick, ...]:
        """Return all control ticks in the training split."""
        return tuple(tick for episode in self.episodes if episode.split == "train" for tick in episode.ticks)

    @property
    def validation(self) -> tuple[BCTick, ...]:
        """Return all control ticks in the independent validation split."""
        return tuple(tick for episode in self.episodes if episode.split == "val" for tick in episode.ticks)


def _raw_samples(root: Path, uid: str) -> tuple[SensorSample, ...]:
    reader = SensorStreamReader(root, episode_uid=uid, verify="full", cache_mb=0)
    sources = reader.manifest.get("frame_view", {}).get("sources", [])
    if (
        reader.manifest.get("sidecar_schema_version") != 2
        or [item["feature"] for item in sources] != list(FORCE_FEATURES)
        or sources[0]["instance"] != sources[1]["instance"]
    ):
        raise ValueError("BC import requires the Sidecar v2 two-force view")
    rows = reader.read_raw(instance=sources[0]["instance"])
    return tuple(
        SensorSample(
            timestamp_ns=row["timestamp_ns"],
            sequence=row["sequence"],
            arrival_timestamp_ns=row["arrival_timestamp_ns"],
            values=row["values"] or {},
            is_valid=row["is_valid"],
            status=row["status"],
            error=row["error"],
        )
        for row in sorted(rows, key=lambda row: row["sequence"])
    )


def _finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _submitted_speed(row: dict) -> float | None:
    if row.get("send_status") != "submitted":
        return None
    sent, previous, dt, sign = (
        row.get(key) for key in ("q_sent_deg", "q_prev_sent_deg", "dt_control_s", "close_sign")
    )
    if not all(map(_finite, (sent, previous, dt, sign))) or dt <= 0 or sign not in (-1, 1):
        return None
    speed = sign * (sent - previous) / dt
    return speed if math.isfinite(speed) else None


def _reset_boundary(previous: dict | None, row: dict) -> tuple[int, str] | None:
    if previous is None:
        return row["tick_start_ns"], "episode_start"
    if row.get("control_reference_reset_ns") is not None:
        return row["control_reference_reset_ns"], row.get("event") or "reference_reset"
    if row.get("event") in ("reset", "reconnect"):
        return row["decision_anchor_ns"], row["event"]
    if previous.get("phase") == "FAULT" or previous.get("failure_reason"):
        return row["tick_start_ns"], "previous_control_fault"
    if (
        previous["run_uid"] != row["run_uid"]
        or previous.get("epoch") != row.get("epoch")
        or previous["tick_id"] + 1 != row["tick_id"]
    ):
        return row["tick_start_ns"], "trace_discontinuity"
    return None


def _observation(
    builder: ObservationBuilder, row: dict, previous_speed: float | None, target_changed_ns: int
) -> Observation:
    if row.get("force_valid") is not True or row.get("feedback_valid") is not True:
        raise ValueError("Teacher force or feedback was unavailable")
    if previous_speed is None:
        raise ValueError("Previous submitted speed is absent at the history boundary")
    mean, threshold = row.get("force_mean_N"), row.get("contact_force_threshold_N")
    if not _finite(mean) or not _finite(threshold) or threshold <= 0:
        raise ValueError("Teacher contact estimate is unavailable")
    return builder.build(
        DecisionState(
            anchor_ns=row["decision_anchor_ns"],
            target_N=row.get("force_target_effective_N"),
            q_measured_deg=row.get("q_measured_deg"),
            q_prev_sent_deg=row.get("q_prev_sent_deg"),
            previous_speed_deg_s=previous_speed,
            dt_s=row.get("dt_control_s"),
            target_changed_ns=target_changed_ns,
            close_sign=row.get("close_sign"),
            in_contact=mean >= threshold,
            feedback_received_ns=row.get("feedback_received_ns"),
            feedback_max_age_ms=row.get("joint_feedback_max_age_ms"),
            force_max_age_ms=row.get("force_max_age_ms"),
        )
    )


def label_range_exclusion(speed: float, action: ActionScale) -> tuple[str, ...]:
    """Report labels the actor cannot reproduce, retaining their submitted speed in the timeline."""
    try:
        action.bc_label(speed)
    except ValueError:
        within_hardware = -action.opening_deg_s <= speed <= action.closing_deg_s
        return ("outside_policy_speed_range",) if within_hardware else ("outside_action_scale",)
    return ()


def overrange_report(ticks):
    """Locate excluded speed labels even when other quality checks also excluded the tick."""
    return [
        {
            "tick_id": tick.tick_id,
            "anchor_ns": tick.anchor_ns,
            "speed_deg_s": tick.submitted_speed_deg_s,
            "reason": reason,
            "otherwise_supervisable": len(tick.exclusion) == 1,
        }
        for tick in ticks
        for reason in tick.exclusion
        if reason in ("outside_action_scale", "outside_policy_speed_range")
    ]


def _encode(
    rows: list[dict],
    frames: dict,
    raw: tuple[SensorSample, ...],
    config: ObservationConfig,
    action: ActionScale,
) -> tuple[tuple[BCTick, ...], list[dict]]:
    builder = ObservationBuilder(config)
    pending = iter(raw)
    sample = next(pending, None)
    previous = None
    speed_by_tick = {}
    target_changed_ns = None
    previous_target = None
    timeline = []
    for row in rows:
        anchor, tick = row["decision_anchor_ns"], row["tick_id"]
        if previous is not None and anchor < previous["decision_anchor_ns"]:
            raise ValueError("Teacher decisions are out of monotonic order")
        boundary = _reset_boundary(previous, row)
        previous_speed = speed_by_tick.get(row.get("prev_successful_tick_id"))
        if boundary is not None:
            builder.reset(*boundary)
            if row.get("control_reference_reset_ns") is not None:
                previous_speed = 0.0
            elif previous is not None:
                previous_speed = None
            speed_by_tick.clear()

        while sample is not None and sample.arrival_timestamp_ns <= anchor:
            builder.append(sample)
            sample = next(pending, None)
        target = row.get("force_target_effective_N")
        if _finite(target) and target != previous_target:
            target_changed_ns = anchor
            previous_target = target
        observation, input_error = None, None
        try:
            observation = _observation(builder, row, previous_speed, target_changed_ns)
        except ValueError as exc:
            input_error = str(exc)

        submitted = _submitted_speed(row)
        recorded = row.get("u_label_deg_s")
        has_submitted_speed = (
            submitted is not None
            and _finite(recorded)
            and math.isclose(submitted, recorded, rel_tol=1e-8, abs_tol=1e-8)
        )
        if has_submitted_speed:
            # Runtime emits u_label only when it advances the submitted reference.
            speed_by_tick[tick] = submitted

        excluded = []
        if not holding_decision(row):
            excluded.append("outside_post_alignment_force_track")
        if row.get("controller_algorithm", "ip") != "ip" or row.get("gripper_action_source") in (
            "student",
            "rl",
        ):
            excluded.append("not_ip_demonstration")
        if tick not in frames:
            excluded.append("no_aligned_frame")
        if observation is None:
            excluded.append("unusable_observation")
        if row.get("label_valid") is not True or row.get("action_label_valid") is not True:
            excluded.append("teacher_label_masked")
        if not has_submitted_speed:
            excluded.append("unverified_submitted_speed")
        if submitted is not None:
            excluded.extend(label_range_exclusion(submitted, action))
        timeline.append(
            BCTick(
                tick_id=tick,
                anchor_ns=anchor,
                observation=observation,
                speed_deg_s=submitted if not excluded else None,
                submitted_speed_deg_s=submitted,
                target_N=target,
                measured_force_N=row.get("force_mean_N"),
                phase=row.get("phase"),
                event=row.get("event"),
                exclusion=tuple(excluded),
                input_error=input_error,
            )
        )
        previous = row
    return tuple(timeline), overrange_report(timeline)


def _distribution(values) -> dict:
    values = list(values)
    return (
        dict(
            zip(
                ("min", "p01", "p50", "p99", "max"),
                np.percentile(values, [0, 1, 50, 99, 100]).tolist(),
                strict=True,
            )
        )
        if values
        else {}
    )


def _episode_report(entry, ticks, raw, overrange):
    supervised = [tick for tick in ticks if tick.speed_deg_s is not None]
    elapsed = (raw[-1].arrival_timestamp_ns - raw[0].arrival_timestamp_ns) / 1e9 if raw else 0
    measurement_times = [sample.timestamp_ns for sample in raw]
    measurement_s = (max(measurement_times) - min(measurement_times)) / 1e9 if raw else 0
    return {
        **entry,
        "control_rows": len(ticks),
        "supervised_rows": len(supervised),
        "observation_rows": sum(tick.observation is not None for tick in ticks),
        "targets_N": sorted({tick.target_N for tick in supervised}),
        "exclusion_counts": dict(Counter(reason for tick in ticks for reason in tick.exclusion)),
        "input_error_counts": dict(Counter(tick.input_error for tick in ticks if tick.input_error)),
        "raw_rows": len(raw),
        "raw_invalid_rows": sum(not sample.is_valid for sample in raw),
        "raw_sequence_gaps": raw[-1].sequence - raw[0].sequence + 1 - len(raw) if raw else 0,
        "raw_publication_rate_hz": (len(raw) - 1) / elapsed if elapsed > 0 else None,
        "raw_measurement_rate_hz": (len(raw) - 1) / measurement_s if measurement_s > 0 else None,
        "window_points": _distribution(
            tick.observation.window_count for tick in ticks if tick.observation is not None
        ),
        "all_submitted_speed_deg_s": _distribution(
            tick.submitted_speed_deg_s for tick in ticks if tick.submitted_speed_deg_s is not None
        ),
        "bc_label_speed_deg_s": _distribution(tick.speed_deg_s for tick in supervised),
        "overrange": overrange,
    }


def prepare_data(
    train_roots,
    val_roots=(),
    *,
    observation_config: ObservationConfig = ObservationConfig(),
    action_scale: ActionScale,
    progress: Callable[[dict], None] | None = None,
) -> PreparedData:
    """Split whole acquisition runs before constructing windows, with read-only source access."""
    sources = []
    for split, roots in (("train", train_roots), ("val", val_roots)):
        for root in roots:
            root = Path(root).resolve()
            paths = sorted((root / "meta/teacher_episodes").glob("*.json"))
            if not paths:
                raise ValueError(f"No Teacher episodes found under {root}")
            sources.extend((split, root, path.stem) for path in paths)
    if not sources:
        raise ValueError("Select at least one Teacher dataset root")
    if len({uid for _, _, uid in sources}) != len(sources):
        raise ValueError("A Teacher episode was selected more than once")

    verified, entries, excluded = [], [], []
    for split, root, uid in sources:
        if progress is not None:
            progress({"event": "verify", "root": str(root), "episode_uid": uid})
        entry = {"split": split, "root": str(root), "episode_uid": uid}
        try:
            metadata, rows, frames = _episode_inputs(root, uid)
            run_uids = {row.get("run_uid") for row in rows}
            if not run_uids or any(not isinstance(run, str) or not run.strip() for run in run_uids):
                raise ValueError("Missing control session identity")
        except (OSError, ValueError) as exc:
            excluded.append({**entry, "reason": str(exc)})
            continue
        config = metadata.get("config", {})
        entry.update(
            run_uids=sorted(run_uids),
            object_id=config.get("object_id"),
            contact_condition_id=config.get("contact_condition_id"),
            task_result=metadata.get("task_result", "unknown"),
            hardware_backend=metadata.get("provenance", {}).get("run_config", {}).get("backend"),
        )
        entries.append(entry)
        verified.append((entry, root, rows, frames))

    check_split(entries)
    episodes, reports = [], []
    for entry, root, rows, frames in verified:
        uid = entry["episode_uid"]
        if progress is not None:
            progress({"event": "native_windows", "root": str(root), "episode_uid": uid})
        try:
            raw = _raw_samples(root, uid)
            ticks, overrange = _encode(rows, frames, raw, observation_config, action_scale)
        except (OSError, SensorTransactionError, ValueError) as exc:
            excluded.append({**entry, "reason": str(exc)})
            continue
        reports.append(_episode_report(entry, ticks, raw, overrange))
        episodes.append(PreparedEpisode(root, uid, entry["split"], ticks))
    report = {
        "version": 1,
        "observation_config": asdict(observation_config),
        "history_features": list(HISTORY_FEATURES),
        "state_features": list(STATE_FEATURES),
        "action_scale": asdict(action_scale),
        "episodes": reports,
        "excluded_episodes": excluded,
        "evaluation_scope": "independent_session"
        if any(row["split"] == "val" and row["supervised_rows"] for row in reports)
        else "training_diagnostic",
        "target_timing": "For the first observed target, age starts at its first retained decision.",
        "coverage": {
            split: {
                "targets_N": sorted(
                    {target for row in reports if row["split"] == split for target in row["targets_N"]}
                ),
                "object_ids": sorted(
                    {
                        row["object_id"]
                        for row in reports
                        if row["split"] == split and row["supervised_rows"] and row["object_id"]
                    }
                ),
            }
            for split in ("train", "val")
        },
    }
    return PreparedData(tuple(episodes), report)
