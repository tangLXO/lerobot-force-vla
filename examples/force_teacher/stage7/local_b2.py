"""Causal, one-decision CPU adapter and recorded-action parity check for Stage 7 B2."""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lerobot.force_control.types import ForceObservation
from lerobot.force_student.pilot_data import load_pilot_data, sha256_file
from lerobot.force_student.pilot_experiment import (
    CONDITION_LOCAL_COLUMNS,
    action_table,
    feature_columns,
    fixed_input,
    load_action_mlp,
    local_feedback_features,
    predict_feedback_action,
)
from lerobot.force_student.task_condition import FeedbackAction, TaskCondition, TaskIntent
from lerobot.sensors.sensor import SensorSample

from .coordination import FeedbackContext, GripperMeasurement, SubmittedAction

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FOLDER = ROOT / "outputs/b601_algorithm_stage7/small_brain"
CONTRACT_SHA = "b0b5de870f402c9a48ef3221282fc4f9e8147aefaf60a061a27cd0a6a87e8bf8"
WEIGHT_SHA = "8d2eade94633e66b84b3f8b7f054f9205fdff299ffc86c258e8bbf1235ee3e94"
FORCE_KEYS = ("left.normal_force", "right.normal_force")
CONDITION_WEIGHTS = {
    "C1": "bbb313603b71be8df00b84ed9a0bd4ab9742add8c4f6f45962f7f73d910958cb",
    "C2": "b4178f977994662cc87eba06d7690e7cdd79e0c968a97c78162d5957eefa5b1f",
}


def _packed(values, dtype, *, empty=0):
    return np.asarray([values or [empty]], dtype=dtype)


class _LocalObservation:
    """Project the Owner clocks and raw receipts into the algorithm-owned single-row encoder."""

    def __init__(self, clock):
        self.clock = clock
        self.reset()

    def reset(self):
        self.last_anchor = None
        self.previous_anchor = None
        self.last_timings_ns = None
        self.last_input = None

    def observe(self, context: FeedbackContext):
        # The previous *decision* clock can differ from the preceding control-period value.
        if self.last_anchor == context.now_ns:
            return
        if self.last_anchor is not None and context.now_ns < self.last_anchor:
            raise ValueError("B2 decision clock regressed")
        self.previous_anchor = self.last_anchor
        self.last_anchor = context.now_ns

    def sensor_row(self, ctx: FeedbackContext, *, feedback_history: bool):
        self.observe(ctx)
        if ctx.phase != "force_feedback":
            raise ValueError("feedback head requires an authorized feedback context")
        now, start = ctx.now_ns, ctx.now_ns - 100_000_000
        if not math.isfinite(ctx.dt_s) or ctx.dt_s <= 0 or ctx.close_sign not in (-1, 1):
            raise ValueError("invalid B2 decision interval or closure direction")
        force = ctx.current_force
        if not force.is_valid or max(force.timestamp_ns, force.arrival_timestamp_ns, ctx.feedback_ns) > now:
            raise ValueError("B2 current observation invalid or not yet available")
        if not all(
            math.isfinite(x) for x in (ctx.gripper_deg, ctx.q_prev_sent_deg, force.left_N, force.right_N)
        ):
            raise ValueError("missing current B2 proprioception or force")
        previous = self.previous_anchor if self.previous_anchor is not None else now - round(ctx.dt_s * 1e9)
        tactile = sorted(
            (
                s
                for s in ctx.raw_tactile
                if s.is_valid
                and start < s.timestamp_ns <= now
                and s.arrival_timestamp_ns <= now
                and all(math.isfinite(s.values[k]) for k in FORCE_KEYS)
            ),
            key=lambda s: (s.timestamp_ns, s.sequence),
        )
        receipts = sorted(
            (r for r in ctx.action_history if r.is_valid and start < r.now_ns <= now), key=lambda r: r.now_ns
        )
        if any(r.decision_ns is None for r in receipts):
            raise ValueError("B2 command history lacks originating decision time")
        receipts = [r for r in receipts if r.decision_ns < now]
        if any(r.decision_ns > r.now_ns for r in receipts) or len({r.decision_ns for r in receipts}) != len(
            receipts
        ):
            raise ValueError("B2 requires one completed receipt per earlier source decision")
        if any(r.delta_close_deg is None or not math.isfinite(r.delta_close_deg) for r in receipts):
            raise ValueError("B2 command history lacks actual committed closure increment")
        positions, seen = [], set()
        for r in sorted(ctx.gripper_history, key=lambda r: (r.timestamp_ns, r.observed_ns)):
            identity = (r.sequence, r.timestamp_ns)
            if r.is_valid and start < r.timestamp_ns <= now and r.observed_ns <= now and identity not in seen:
                seen.add(identity)
                positions.append(r.gripper_deg)
        current = pd.DataFrame(
            [
                {
                    "close_sign": ctx.close_sign,
                    "q_measured_deg": ctx.gripper_deg,
                    "q_prev_sent_deg": ctx.q_prev_sent_deg,
                    "dt_control_s": ctx.dt_s,
                    "current_position_valid": True,
                    "force_left_N": force.left_N,
                    "force_right_N": force.right_N,
                    "current_force_valid": force.is_valid,
                }
            ]
        )
        hist = {
            "force": _packed([[s.values[k] for k in FORCE_KEYS] for s in tactile], np.float32, empty=[0, 0]),
            "force_mask": np.full((1, max(1, len(tactile))), bool(tactile)),
            "force_time_ns": _packed([s.timestamp_ns for s in tactile], np.int64, empty=-1),
            "force_arrival_ns": _packed([s.arrival_timestamp_ns for s in tactile], np.int64, empty=-1),
            "command": _packed([r.gripper_deg for r in receipts], np.float64),
            "command_delta": _packed([r.delta_close_deg for r in receipts], np.float64),
            "command_mask": np.full((1, max(1, len(receipts))), bool(receipts)),
            "position": _packed(positions, np.float64),
            "position_mask": np.full((1, max(1, len(positions))), bool(positions)),
        }
        previous_delta = None
        if feedback_history:
            previous_delta = [
                receipts[-1].delta_close_deg if receipts and receipts[-1].source == "force_feedback" else 0.0
            ]
        return local_feedback_features(current, [previous], hist, previous_feedback_delta=previous_delta)


class FrozenB2(_LocalObservation):
    """Run the frozen explicit-force head. The Owner supplies same-grasp, committed observations."""

    def on_target_update(self, previous, current):
        # This feed-forward head has no target-conditioned hidden state. Keep both
        # decision clocks; the next input uses the Owner's newly committed condition.
        self.last_input = None

    def __init__(self, folder: Path | str, *, clock=time.perf_counter_ns):
        super().__init__(clock)
        folder = Path(folder)
        protocol = json.loads((folder / "protocol.json").read_bytes())
        self.slots = tuple(protocol["input_slots"])
        self.visible = tuple(protocol["visible"]["B2"])
        path = folder / "weights/B2_s42.pt"
        if (
            protocol["contract_sha256"] != CONTRACT_SHA
            or sha256_file(path) != WEIGHT_SHA
            or protocol["window_ms"] != 100
            or list(self.visible) != feature_columns("B2")
            or self.slots != (*self.visible, "gain_B")
        ):
            raise ValueError("B2_s42 requires its frozen weight, contract and 100 ms input-slot protocol")
        self.model = load_action_mlp(path)

    def input_for(self, ctx: FeedbackContext) -> np.ndarray:
        if ctx.condition is None or ctx.condition.kind not in {"C0", "C1"}:
            raise ValueError("B2 requires an explicit C0/C1 force in newtons")
        features = self.sensor_row(ctx, feedback_history=True)
        features["task_force"] = ctx.condition.target_force_N
        features["mode_feedback"] = 1.0
        return fixed_input(features, self.slots, self.visible)

    def predict(self, context: FeedbackContext) -> FeedbackAction:
        start = self.clock()
        x = self.input_for(context)
        self.last_input = x
        features_done = self.clock()
        action = FeedbackAction(float(self.model.predict(x)[0]))
        end = self.clock()
        self.last_timings_ns = (features_done - start, end - features_done, end - start)
        return action


class FrozenConditionHead(_LocalObservation):
    """The published C1_s42 or C2_s42 head with its matching observation-only history semantics."""

    def __init__(self, folder: Path | str, kind: str, *, clock=time.perf_counter_ns):
        super().__init__(clock)
        if kind not in CONDITION_WEIGHTS:
            raise ValueError("choose a released C1 or C2 head")
        folder = Path(folder)
        self.kind = kind
        protocol = json.loads((folder / "protocol.json").read_bytes())
        name = f"{kind}_s42"
        path = folder / f"weights/{name}.pt"
        artifacts = {e["model"]: e["sha256"] for e in protocol["artifacts"]}
        if (
            protocol["contract_sha256"] != CONTRACT_SHA
            or tuple(protocol["local_columns"]) != CONDITION_LOCAL_COLUMNS
            or protocol["task_slots"] != 8
            or sha256_file(path) != artifacts.get(name)
            or artifacts.get(name) != CONDITION_WEIGHTS[kind]
        ):
            raise ValueError("published condition head or input contract mismatch")
        examples = json.loads((folder / "interface_examples.json").read_bytes())
        producers = {
            TaskIntent.from_payload(e["intent"]).producer for e in examples if e["local_model"] == name
        }
        if len(producers) != 1:
            raise ValueError("frozen condition head has no unique published producer")
        self.producer = producers.pop()
        self.model = load_action_mlp(path)

    def predict(self, context: FeedbackContext) -> FeedbackAction:
        if context.condition is None or context.condition.kind != self.kind:
            raise ValueError("condition kind differs from the frozen head")
        if self.kind == "C2" and context.condition_producer != self.producer:
            raise ValueError("latent encoder producer differs from the frozen head")
        start = self.clock()
        local = self.sensor_row(context, feedback_history=False)
        features_done = self.clock()
        action = predict_feedback_action(self.model, local, context.condition)
        end = self.clock()
        self.last_timings_ns = (features_done - start, end - features_done, end - start)
        return action


def _recorded_contexts(episode, *, observation_only=False):
    """Feed raw sensor arrivals and completed writes forward in time; never inject this tick's label."""
    raw = iter(episode.native.sort_values(["arrival_timestamp_ns", "sequence"]).itertuples(index=False))
    pending = next(raw, None)
    tactile, positions, receipts = deque(), deque(), deque()
    seen_positions = set()
    boundary_ns = None
    for row in episode.ticks.itertuples(index=False):
        now = int(row.decision_anchor_ns)
        boundary = row.frame_index == (
            row.observation_start_frame if observation_only else row.history_start_frame
        )
        if boundary:
            tactile.clear()
            positions.clear()
            receipts.clear()
            seen_positions.clear()
            boundary_ns = now if row.frame_index else None
        while pending is not None and pending.arrival_timestamp_ns <= now:
            if pending.is_valid and (boundary_ns is None or pending.timestamp_ns >= boundary_ns):
                tactile.append(
                    SensorSample(
                        timestamp_ns=int(pending.timestamp_ns),
                        arrival_timestamp_ns=int(pending.arrival_timestamp_ns),
                        sequence=int(pending.sequence),
                        values=dict(
                            zip(FORCE_KEYS, (pending.force_left_N, pending.force_right_N), strict=True)
                        ),
                    )
                )
            pending = next(raw, None)
        start = now - 100_000_000
        while tactile and tactile[0].timestamp_ns <= start:
            tactile.popleft()
        while positions and positions[0].timestamp_ns <= start:
            positions.popleft()
        while receipts and receipts[0].now_ns <= start:
            receipts.popleft()
        key = (row.epoch, row.grip_rx_seq, row.grip_rx_ns)
        new_position = row.current_position_valid and key not in seen_positions
        if new_position:
            seen_positions.add(key)
            positions.append(
                GripperMeasurement(
                    int(row.grip_rx_ns), now, float(row.q_measured_deg), True, int(row.grip_rx_seq)
                )
            )
        phase = {"reset": "contact_reset", "force_feedback": "force_feedback", "inactive": "release"}.get(
            row.feedback_stage, "position"
        )
        force = ForceObservation(
            row.force_left_N,
            row.force_right_N,
            int(row.force_timestamp_ns),
            int(row.force_arrival_timestamp_ns),
            int(row.force_sequence),
            is_valid=bool(row.current_force_valid),
        )
        ctx = FeedbackContext(
            now_ns=now,
            dt_s=float(row.dt_control_s),
            phase=phase,
            condition=None if observation_only else TaskCondition("C0", float(row.force_target_effective_N)),
            tactile=tuple(tactile),
            raw_tactile=tuple(tactile),
            current_force=force,
            gripper_deg=float(row.q_measured_deg),
            feedback_ns=int(row.grip_rx_ns),
            q_prev_sent_deg=float(row.q_prev_sent_deg),
            close_sign=int(row.close_sign),
            contact_force_threshold_N=float(row.contact_force_threshold_N),
            action_history=tuple(receipts),
            gripper_history=tuple(positions),
            gripper_sample_is_new=bool(new_position),
            condition_producer="recorded_teacher_oracle",
        )
        yield row, ctx, boundary
        if row.send_status == "submitted" and row.submission_complete:
            receipts.append(
                SubmittedAction(
                    int(row.grip_write_end_ns),
                    (),
                    float(row.q_sent_deg),
                    float(row.u_label_deg_s),
                    phase,
                    True,
                    float(row.close_sign * (row.q_sent_deg - row.q_prev_sent_deg)),
                    now,
                )
            )


def _latency(values):
    return {
        k: float(v)
        for k, v in zip(
            ("p50", "p95", "p99", "max"),
            np.percentile(np.asarray(values, dtype=np.float64) / 1e6, (50, 95, 99, 100)),
            strict=True,
        )
    }


def _condition_examples(episodes, folder):
    examples = json.loads((folder / "interface_examples.json").read_bytes())
    heads = {kind: FrozenConditionHead(folder, kind) for kind in CONDITION_WEIGHTS}
    by_frame = {}
    for example in examples:
        intent = TaskIntent.from_payload(example["intent"])
        by_frame.setdefault((example["run_uid"], intent.sequence), []).append((intent, example))
    results = []
    for episode in episodes:
        for tick, ctx, boundary in _recorded_contexts(episode, observation_only=True):
            for head in heads.values():
                if boundary:
                    head.reset()
                head.observe(ctx)
            for intent, example in by_frame.get((episode.run_uid, tick.frame_index), []):
                if not (
                    intent.source_ns == ctx.now_ns
                    and intent.mode == "force_feedback"
                    and intent.attempt.grasp == episode.episode_uid
                    and intent.attempt.object_id == tick.object_id
                    and intent.condition is not None
                    and example["local_model"] == intent.condition.kind + "_s42"
                    and ctx.close_sign == example["close_sign"]
                    and math.isclose(
                        ctx.gripper_deg, example["current_measured_deg"], rel_tol=0, abs_tol=1e-8
                    )
                    and math.isclose(
                        ctx.q_prev_sent_deg, example["previous_submitted_deg"], rel_tol=0, abs_tol=1e-8
                    )
                ):
                    raise ValueError("published condition example has different source observations")
                head = heads[intent.condition.kind]
                action = head.predict(
                    replace(
                        ctx, phase=intent.mode, condition=intent.condition, condition_producer=intent.producer
                    )
                )
                candidate = action.absolute_target(ctx.q_prev_sent_deg, ctx.close_sign)
                results.append(
                    {
                        "run_uid": episode.run_uid,
                        "frame_index": tick.frame_index,
                        "kind": head.kind,
                        "producer": intent.producer,
                        "weight_sha256": CONDITION_WEIGHTS[head.kind],
                        "intent_grasp_probability": intent.grasp_probability,
                        "intent_release_probability": intent.release_probability,
                        "delta_close_deg": action.delta_close_deg,
                        "published_delta_deg": example["predicted_delta_close_deg"],
                        "candidate_deg": candidate,
                        "published_candidate_deg": example["predicted_candidate_deg"],
                        "candidate_abs_error_deg": abs(candidate - example["predicted_candidate_deg"]),
                    }
                )
    if len(results) != len(examples) or {r["kind"] for r in results} != {"C1", "C2"}:
        raise ValueError("incomplete comparison against published condition examples")
    return {
        "source_sha256": sha256_file(folder / "interface_examples.json"),
        "data": results,
        "passed": all(
            r["candidate_abs_error_deg"] <= 1e-5
            and abs(r["published_delta_deg"] - r["delta_close_deg"]) <= 1e-5
            for r in results
        ),
        "hardware_submissions": 0,
    }


def replay(root, folder, condition_folder):
    models = FrozenB2(folder)
    dev = [e for e in load_pilot_data(root) if e.split == "dev"]
    tab = action_table(dev)
    reference = fixed_input(tab, models.slots, models.visible)
    published = pd.read_parquet(folder / "predictions.parquet", columns=["run_uid", "frame_index", "B2_s42"])
    indexed = published.set_index(["run_uid", "frame_index"], verify_integrity=True)
    model_batch = models.model.predict(reference)
    ref_rows = {(r.run_uid, r.frame_index): i for i, r in enumerate(tab.itertuples())}
    # A real, unscored public input warms CPU dispatch before timings.
    models.model.predict(reference[:1])
    summaries, compact_inputs, measured, timings = [], [], [], []
    for episode in dev:
        models.reset()
        indices, local_inputs, local_predictions = [], [], []
        for row, ctx, boundary in _recorded_contexts(episode):
            if boundary:
                models.reset()
            models.observe(ctx)
            if not row.valid_feedback_label:
                continue
            i = ref_rows[(episode.run_uid, row.frame_index)]
            local_predictions.append(models.predict(ctx).delta_close_deg)
            local_inputs.append(models.last_input[0])
            timings.append(models.last_timings_ns)
            indices.append(i)
        local_x, local_y = np.asarray(local_inputs), np.asarray(local_predictions)
        ids = [(episode.run_uid, int(tab.iloc[i].frame_index)) for i in indices]
        expected_y = indexed.loc[ids, "B2_s42"].to_numpy()
        absolute = np.abs(local_x - reference[indices])
        masks_match = bool(np.array_equal(np.isfinite(local_x), np.isfinite(reference[indices])))
        max_by_slot = {
            name: float(np.max(np.where(np.isfinite(absolute[:, j]), absolute[:, j], 0.0)))
            for j, name in enumerate(models.slots)
        }
        summaries.append(
            {
                "run_uid": episode.run_uid,
                "n": len(indices),
                "finite_masks_match": masks_match,
                "max_abs_input_difference_by_slot": max_by_slot,
                "max_abs_prediction_minus_published_deg": float(np.max(np.abs(local_y - expected_y))),
                "max_abs_prediction_minus_official_batch_deg": float(
                    np.max(np.abs(local_y - model_batch[indices]))
                ),
                "max_abs_official_batch_minus_published_deg": float(
                    np.max(np.abs(model_batch[indices] - expected_y))
                ),
            }
        )
        compact_inputs.extend(indices)
        measured.extend(local_y)
    if sorted(compact_inputs) != list(range(len(tab))) or len(tab) != 498:
        raise ValueError("did not cover the frozen two-recording, 498-action comparison")
    ms = np.asarray(timings)
    passed = all(
        r["finite_masks_match"]
        and max(r["max_abs_input_difference_by_slot"].values()) <= 1e-5
        and r["max_abs_prediction_minus_official_batch_deg"] <= 1e-5
        and r["max_abs_prediction_minus_published_deg"] <= 1e-5
        for r in summaries
    )
    condition_examples = _condition_examples(dev, condition_folder)
    return {
        "protocol": "real frozen B2_s42, CPU replay of recorded prior commands and current observations",
        "source": "algorithm Stage 7 C0 oracle on two development recordings",
        "hardware_actions": 0,
        "weight_sha256": WEIGHT_SHA,
        "data_contract_sha256": CONTRACT_SHA,
        "window_ms": 100,
        "input_slot_count": len(models.slots),
        "hidden_slot": "gain_B=0",
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "host": platform.node(),
        "n": len(measured),
        "episodes": summaries,
        "warm_compute_ms": {
            k: _latency(ms[:, i])
            for i, k in enumerate(("feature_adapter", "normalized_mlp", "adapter_plus_mlp"))
        },
        "absolute_tolerance": 1e-5,
        "shared_encoder": "lerobot.force_student.pilot_experiment.local_feedback_features",
        "condition_head_examples": condition_examples,
        "passed": passed and condition_examples["passed"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--condition-folder", type=Path, default=DEFAULT_FOLDER.parent / "condition_actions")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.output.resolve().is_relative_to(args.folder.resolve())
        or args.output.resolve().is_relative_to((args.repo / "outputs/b601_algorithm_stage7").resolve())
        or any((p / "meta/info.json").is_file() for p in args.output.resolve().parents)
    ):
        parser.error("write the engineering benchmark outside the frozen data/model directories")
    if args.output.exists() and json.loads(args.output.read_bytes()).get("weight_sha256") != WEIGHT_SHA:
        parser.error("output belongs to a different artifact")
    torch.set_num_threads(1)
    result = replay(args.repo, args.folder, args.condition_folder)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
