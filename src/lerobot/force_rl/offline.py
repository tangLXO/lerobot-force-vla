"""Inspect Teacher data and train the native-history BC actor without connecting hardware."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import torch

from lerobot.force_control.tuning import read_settings
from lerobot.force_student.cache import write_json
from lerobot.sensors import SensorSample

from .config import RLConfig
from .data import BCTick, PreparedData, PreparedEpisode, label_range_exclusion, overrange_report, prepare_data
from .learner import BCRun, save_bc, train_bc
from .model import collate
from .observations import HISTORY_FEATURES, STATE_FEATURES, DecisionState, ObservationBuilder


def _demo_data(config: RLConfig) -> PreparedData:
    """Produce repeatable synthetic trajectories for a software-only workflow exercise."""
    episodes = []
    lower = config.session.target_min_N
    upper = config.session.target_max_N
    schedule = (lower, lower + (upper - lower) / 2, upper, lower)
    targets = sorted(set(schedule))
    report_episodes = []
    for episode, (split, stiffness) in enumerate((("train", 1.2), ("train", 1.8), ("val", 1.5))):
        position = reference = 0.6 / stiffness
        speed = 0.0
        builder = ObservationBuilder(config.observation)
        ticks = []
        base_ns = 1_000_000_000
        response = -math.expm1(-0.0025 / 0.045)
        for segment, target in enumerate(schedule):
            target_anchor_ns = base_ns + segment * 50 * 20_000_000
            for step in range(50):
                tick = len(ticks)
                anchor = base_ns + tick * 20_000_000
                for native in range(8):
                    position += (reference - position) * response
                    mean = max(0.0, position * stiffness)
                    builder.append(
                        SensorSample(
                            timestamp_ns=anchor - (7 - native) * 2_500_000,
                            sequence=tick * 8 + native,
                            values={
                                "left.normal_force": mean * 0.97,
                                "right.normal_force": mean * 1.03,
                            },
                        )
                    )
                observation = builder.build(
                    DecisionState(
                        anchor_ns=anchor,
                        target_N=target,
                        q_measured_deg=position,
                        q_prev_sent_deg=reference,
                        previous_speed_deg_s=speed,
                        dt_s=0.02,
                        target_changed_ns=target_anchor_ns,
                        close_sign=1,
                        in_contact=mean >= 0.5,
                        feedback_received_ns=anchor,
                        feedback_max_age_ms=50,
                        force_max_age_ms=50,
                    )
                )
                speed = max(
                    -config.action.opening_deg_s, min(config.action.closing_deg_s, 6 * (target - mean))
                )
                reference += speed * 0.02
                exclusion = label_range_exclusion(speed, config.action)
                ticks.append(
                    BCTick(
                        tick_id=tick,
                        anchor_ns=anchor,
                        observation=observation,
                        speed_deg_s=None if exclusion else speed,
                        submitted_speed_deg_s=speed,
                        target_N=target,
                        measured_force_N=mean,
                        phase="FORCE_TRACK",
                        event="target" if step == 0 else None,
                        exclusion=exclusion,
                        input_error=None,
                    )
                )
        uid = f"demo-{episode}"
        episodes.append(PreparedEpisode(Path("synthetic"), uid, split, tuple(ticks)))
        overrange = overrange_report(ticks)
        report_episodes.append(
            {
                "root": "synthetic",
                "episode_uid": uid,
                "run_uids": [uid],
                "object_id": f"synthetic_{episode}",
                "split": split,
                "control_rows": len(ticks),
                "observation_rows": len(ticks),
                "supervised_rows": len(ticks) - len(overrange),
                "targets_N": list(targets),
                "raw_rows": len(ticks) * 8,
                "raw_invalid_rows": 0,
                "raw_publication_rate_hz": 400.0,
                "overrange": overrange,
                "exclusion_counts": {"outside_policy_speed_range": len(overrange)} if overrange else {},
            }
        )
    return PreparedData(
        episodes=tuple(episodes),
        report={
            "version": 1,
            "evaluation_scope": "synthetic_demo",
            "history_features": list(HISTORY_FEATURES),
            "state_features": list(STATE_FEATURES),
            "observation_config": asdict(config.observation),
            "action_scale": asdict(config.action),
            "episodes": report_episodes,
            "excluded_episodes": [],
            "coverage": {
                split: {
                    "targets_N": list(targets),
                    "object_ids": [row["object_id"] for row in report_episodes if row["split"] == split],
                }
                for split in ("train", "val")
            },
        },
    )


@torch.inference_mode()
def _predict_csv(path: Path, prepared: PreparedData, fit: BCRun, config: RLConfig) -> dict:
    device = next(fit.actor.parameters()).device
    errors = {"train": [], "val": []}
    fields = (
        "split",
        "episode_uid",
        "tick_id",
        "anchor_ns",
        "elapsed_s",
        "phase",
        "event",
        "target_N",
        "measured_force_N",
        "submitted_speed_deg_s",
        "predicted_speed_deg_s",
        "supervised",
        "window_points",
        "exclusion",
        "input_error",
    )
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for episode in prepared.episodes:
            first = episode.ticks[0].anchor_ns
            for start in range(0, len(episode.ticks), config.bc.batch_size):
                batch = episode.ticks[start : start + config.bc.batch_size]
                observations = [tick.observation for tick in batch if tick.observation is not None]
                predictions = iter(
                    fit.actor(collate(observations, fit.normalization, device)).cpu().tolist()
                    if observations
                    else ()
                )
                for tick in batch:
                    observation = tick.observation
                    predicted = None if observation is None else config.action.denormalize(next(predictions))
                    if tick.speed_deg_s is not None:
                        errors[episode.split].append(predicted - tick.speed_deg_s)
                    writer.writerow(
                        (
                            episode.split,
                            episode.episode_uid,
                            tick.tick_id,
                            tick.anchor_ns,
                            (tick.anchor_ns - first) / 1e9,
                            tick.phase,
                            tick.event,
                            tick.target_N,
                            tick.measured_force_N,
                            tick.submitted_speed_deg_s,
                            predicted,
                            int(tick.speed_deg_s is not None),
                            None if observation is None else observation.window_count,
                            "|".join(tick.exclusion),
                            tick.input_error,
                        )
                    )
    return {
        split: {
            "count": len(values),
            "mae_deg_s": math.fsum(abs(value) for value in values) / len(values),
            "rmse_deg_s": math.sqrt(math.fsum(value * value for value in values) / len(values)),
        }
        if values
        else {"count": 0}
        for split, values in errors.items()
    }


def run_offline(
    config: RLConfig,
    output: Path,
    *,
    train_roots=(),
    val_roots=(),
    check_only=False,
    demo=False,
    device=None,
    ip_settings=None,
    progress=None,
) -> dict:
    """Create a new inspection or training run and return its final report."""
    output = Path(output).resolve()
    train_roots, val_roots = tuple(train_roots), tuple(val_roots)
    if demo and (train_roots or val_roots):
        raise ValueError("Use synthetic demo or Teacher roots")
    if not demo and not train_roots:
        raise ValueError("Select at least one training root")
    if any(output.is_relative_to(Path(root).resolve()) for root in (*train_roots, *val_roots)):
        raise ValueError("Output must be outside the source datasets")
    if ip_settings is not None:
        ip_settings = Path(ip_settings).resolve()
        values, _, _ = read_settings(ip_settings)
        config = replace(
            config,
            action=replace(
                config.action,
                opening_deg_s=float(values["max_open_speed_deg_s"]),
                closing_deg_s=float(values["max_close_speed_deg_s"]),
            ),
        )
    output.mkdir(parents=True)
    config.save(output / "config.json")

    def publish(row):
        if progress is not None:
            progress(row)

    prepared = (
        _demo_data(config)
        if demo
        else prepare_data(
            train_roots,
            val_roots,
            observation_config=config.observation,
            action_scale=config.action,
            progress=publish,
        )
    )
    backends = {
        split: {
            row.get("hardware_backend")
            for row in prepared.report["episodes"]
            if row["split"] == split and row["supervised_rows"]
        }
        for split in ("train", "val")
    }
    if demo or "fake" in backends["train"]:
        source = "synthetic_demo"
    else:
        source = "verified_teacher" if backends["train"] == {"b601"} else "teacher_backend_unknown"
    data_report = {**prepared.report, "source": source}
    if ip_settings is not None:
        data_report["action_scale_ip_settings"] = str(ip_settings)
    if source == "synthetic_demo":
        data_report["evaluation_scope"] = "synthetic_demo"
    elif "fake" in backends["val"]:
        data_report["evaluation_scope"] = "synthetic_validation"
    elif backends["val"] and backends["val"] != {"b601"}:
        data_report["evaluation_scope"] = "validation_backend_unknown"
    write_json(output / "data_report.json", data_report)
    train_count = sum(tick.speed_deg_s is not None for tick in prepared.train)
    if check_only:
        return {
            "event": "complete",
            "output": str(output),
            "source": source,
            "train_samples": train_count,
            "evaluation_scope": data_report["evaluation_scope"],
        }
    device = device or config.session.learner_device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    fit = train_bc(
        prepared.train,
        prepared.validation,
        action_scale=config.action,
        model_config=config.model,
        config=config.bc,
        device=device,
        progress=lambda row: publish({"event": "epoch", **row}),
    )
    metrics = _predict_csv(output / "predictions.csv", prepared, fit, config)
    checkpoint = output / "best.pt"
    save_bc(
        checkpoint,
        fit,
        config.action,
        observation_contract={
            "schema": "force_rl_native_history_v1",
            "source": source,
            "observation": asdict(config.observation),
            "history_features": list(HISTORY_FEATURES),
            "state_features": list(STATE_FEATURES),
        },
    )
    report = {
        "event": "complete",
        "source": source,
        "output": str(output),
        "checkpoint": str(checkpoint),
        "device": str(device),
        "best_epoch": fit.best_epoch,
        "independent_validation": fit.independent_validation
        and source == "verified_teacher"
        and backends["val"] == {"b601"},
        "evaluation_scope": data_report["evaluation_scope"],
        "epochs": fit.metrics,
        "teacher_forced_speed_error": metrics,
    }
    write_json(output / "bc_report.json", report)
    return report


def main() -> int:
    """Read CLI options and stream JSON status records for a GUI or shell."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=Path, action="extend", nargs="+", default=[])
    parser.add_argument("--validation", type=Path, action="extend", nargs="+", default=[])
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument(
        "--ip-settings", type=Path, help="Read hardware speed references from a saved B601 I-P setup"
    )
    args = parser.parse_args()

    def publish(row):
        print(json.dumps(row, allow_nan=False, ensure_ascii=True), flush=True)

    try:
        config = RLConfig.load(args.config) if args.config else RLConfig()
        torch.set_num_threads(min(4, torch.get_num_threads()))
        result = run_offline(
            config,
            args.output,
            train_roots=args.train,
            val_roots=args.validation,
            check_only=args.check_only,
            demo=args.demo,
            device=args.device,
            ip_settings=args.ip_settings,
            progress=publish,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        publish({"event": "error", "type": type(exc).__name__, "detail": str(exc)})
        return 1
    publish(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
