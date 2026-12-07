"""Paired offline action imitation on the ten B601 pilot recordings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .model import make_mlp_head
from .task_condition import TASK_LATENT_WIDTH, FeedbackAction, TaskCondition

DIRECTION_BAND_DEG = 0.02
BASE = (
    "task_force",
    "mode_feedback",
    "position_close",
    "lead_close",
    "control_dt",
    "prev_delta_close",
    "cmd_delta_mean",
    "cmd_delta_std",
    "cmd_span_close",
    "cmd_count",
)
CURRENT_FORCE = ("left_now_N", "right_now_N")
POSITION_HISTORY = ("pos_travel_close", "pos_span_deg", "pos_count")
FORCE_HISTORY = (
    "left_change_N",
    "right_change_N",
    "left_std_N",
    "right_std_N",
    "left_since_prev_decision_N",
    "right_since_prev_decision_N",
    "native_count",
)


def feature_columns(variant):
    """List the information visible to a paired feedback condition."""
    return list(
        {
            "B0": BASE,
            "B1": BASE + CURRENT_FORCE,
            "B2": BASE + CURRENT_FORCE + POSITION_HISTORY + FORCE_HISTORY,
        }[variant]
    )


CONDITION_LOCAL_COLUMNS = tuple(k for k in feature_columns("B2") if k not in ("task_force", "mode_feedback"))


def conditional_input(local, *, target_N=None, latent=None):  # noqa: N803
    """Assemble C0/C1/C2 inputs for the frozen local head; exactly one task representation is required."""
    if (target_N is None) == (latent is None):
        raise ValueError("Supply either explicit newtons or a task vector")
    if latent is None:
        task = np.zeros((len(local), TASK_LATENT_WIDTH), dtype=np.float32)
        task[:, 0] = target_N
    else:
        task = np.asarray(latent, dtype=np.float32)
        if task.ndim == 1 and len(local) == 1:
            task = task[None, :]
        if task.shape != (len(local), TASK_LATENT_WIDTH):
            raise ValueError("Each source observation requires its own eight-dimensional task vector")
    if not np.isfinite(task).all():
        raise ValueError("The task representation must be finite")
    return np.column_stack([local[list(CONDITION_LOCAL_COLUMNS)].to_numpy(np.float32), task])


def predict_feedback_action(model, local, condition: TaskCondition) -> FeedbackAction:
    """Read a single sensor-only feature row with a versioned task condition and propose a closure increment."""
    if len(local) != 1:
        raise ValueError("A local feedback proposal consumes one decision at a time")
    features = conditional_input(
        local, target_N=condition.target_force_N, latent=condition.latent if condition.kind == "C2" else None
    )
    return FeedbackAction(float(model.predict(features)[0]))


def _summary(values, mask):
    """First, last, standard deviation, extent, mean and count for left-padded histories."""
    count = mask.sum(axis=1)
    safe_n = count.clip(min=1)
    first = values[np.arange(len(values)), mask.argmax(axis=1)]
    last = values[np.arange(len(values)), mask.shape[1] - 1 - mask[:, ::-1].argmax(axis=1)]
    mean = np.where(mask, values, 0).sum(axis=1) / safe_n
    std = np.sqrt(np.where(mask, (values - mean[:, None]) ** 2, 0).sum(axis=1) / safe_n)
    maximum = np.where(mask, values, -np.inf).max(axis=1)
    minimum = np.where(mask, values, np.inf).min(axis=1)
    span = np.where(count > 0, maximum, 0) - np.where(count > 0, minimum, 0)
    return tuple(np.where(count > 0, x, np.nan) for x in (first, last, std, span, mean)) + (count,)


def local_feedback_features(t, previous_decision_ns, hist, *, previous_feedback_delta=None):
    """Encode only current measurements and earlier receipts. Tick labels and task force are unnecessary.

    Rows of the current observation and the left-padded causal histories have matching order.
    Pass the previous successful feedback increment only for the C0 diagnostic baseline.
    The observation-only path uses the most recent actual command, including any reset.
    """
    previous = np.asarray(previous_decision_ns, dtype=np.int64)
    result = pd.DataFrame(index=t.index)
    sign = t["close_sign"].to_numpy()
    current_force = t[["force_left_N", "force_right_N"]].to_numpy()
    current_force = np.where(t.current_force_valid.to_numpy()[:, None], current_force, np.nan)
    command_mask = hist["command_mask"]
    command = _summary(hist["command"], command_mask)
    increments = _summary(hist["command_delta"], command_mask)
    position = _summary(hist["position"], hist["position_mask"])
    force = hist["force"]
    fmask = hist["force_mask"]
    previous_mask = (
        fmask & (hist["force_time_ns"] <= previous[:, None]) & (hist["force_arrival_ns"] <= previous[:, None])
    )
    # The frozen source has monotone force measurement times. Select by measurement
    # time explicitly even for a late publication, using arrival eligibility above.
    latest = np.where(previous_mask, hist["force_time_ns"], -1).argmax(axis=1)
    prev_force = np.where(previous_mask.any(axis=1)[:, None], force[np.arange(len(t)), latest], np.nan)
    measured = t.q_measured_deg.where(t.current_position_valid)
    result["position_close"] = sign * measured
    result["lead_close"] = sign * (t.q_prev_sent_deg - measured)
    result["control_dt"] = t.dt_control_s
    # For a free-standing intent stream every past receipt is observable. It must
    # never infer Teacher entry/exit from a feedback-only prior-action mask.
    result["prev_delta_close"] = increments[1] if previous_feedback_delta is None else previous_feedback_delta
    result["cmd_delta_mean"], result["cmd_delta_std"] = increments[4], increments[2]
    result["cmd_span_close"], result["cmd_count"] = sign * (command[1] - command[0]), command[5]
    result["pos_travel_close"], result["pos_span_deg"] = sign * (position[1] - position[0]), position[3]
    result["pos_count"], result["native_count"] = position[5], fmask.sum(axis=1)
    for j, side in enumerate(("left", "right")):
        first, last, std, _, _, _ = _summary(force[:, :, j], fmask)
        result[f"{side}_now_N"] = current_force[:, j]
        result[f"{side}_change_N"], result[f"{side}_std_N"] = last - first, std
        result[f"{side}_since_prev_decision_N"] = current_force[:, j] - prev_force[:, j]
    return result


def action_table(episodes, window_ms=100, *, boundary="grasp"):
    """One row per successful Teacher correction. All history construction uses the public reader."""
    from .pilot_data import causal_inputs

    tables = []
    for episode in episodes:
        tick = episode.ticks
        hist = causal_inputs(episode, window_ms, boundary=boundary)
        chosen = tick["valid_feedback_label"].to_numpy(dtype=bool)
        t = tick.loc[chosen].copy()
        anchors = tick["decision_anchor_ns"].to_numpy()
        previous = np.r_[anchors[0], anchors[:-1]][chosen]
        local = local_feedback_features(
            t,
            previous,
            {key: value[chosen] for key, value in hist.items()},
            previous_feedback_delta=None if boundary == "observation" else t.prev_delta_close_deg,
        )
        t["task_force"] = t.force_target_effective_N
        t["mode_feedback"] = 1.0
        t[local.columns] = local
        tables.append(t)
    return pd.concat(tables, ignore_index=True)


def fixed_input(frame, slots, visible):
    """Use identical input width for all B arms. Hidden slots carry a constant zero."""
    visible = set(visible)
    return np.column_stack(
        [
            frame[name].to_numpy(dtype=np.float32) if name in visible else np.zeros(len(frame), np.float32)
            for name in slots
        ]
    )


@dataclass
class FittedActionMLP:
    """A scalar-action head together with its training-fold input and output scales."""

    model: nn.Module
    center: np.ndarray
    scale: np.ndarray
    y_center: float
    y_scale: float
    curve: list[dict]

    def _input(self, x):
        v = (np.asarray(x, dtype=np.float32) - self.center) / self.scale
        return torch.as_tensor(np.where(np.isfinite(v), v, 0.0), device=next(self.model.parameters()).device)

    @torch.inference_mode()
    def predict(self, x):
        """Return signed closure increments in physical degrees per decision."""
        self.model.eval()
        v = self._input(x)
        return (
            torch.cat([self.model(b).reshape(-1) for b in v.split(4096)]).cpu().numpy() * self.y_scale
            + self.y_center
        )

    def save(self, path):
        """Write the head, training normalization and optimizer loss curve."""
        torch.save(
            {
                "version": 1,
                "state": {name: value.detach().cpu() for name, value in self.model.state_dict().items()},
                "center": torch.from_numpy(self.center),
                "scale": torch.from_numpy(self.scale),
                "y_center": self.y_center,
                "y_scale": self.y_scale,
                "curve": self.curve,
            },
            Path(path),
        )


def load_action_mlp(path):
    """Restore the saved action model and its matching input representation on CPU."""
    d = torch.load(Path(path), map_location="cpu", weights_only=True)
    if d["version"] != 1:
        raise ValueError("Unknown pilot action model version")
    model = make_mlp_head(len(d["center"]))
    model.load_state_dict(d["state"])
    model.eval()
    return FittedActionMLP(
        model, d["center"].numpy(), d["scale"].numpy(), d["y_center"], d["y_scale"], d["curve"]
    )


def fit_action_mlp(features, y, train_mask, *, seed=42, steps=500, batch_size=128, lr=3e-4, device="cpu"):
    """Fit normalization and all optimizer updates on training rows; return physical degrees per tick."""
    x = np.asarray(features, dtype=np.float32)[np.asarray(train_mask)]
    target = np.asarray(y, dtype=np.float32)[np.asarray(train_mask)]
    if x.ndim != 2 or len(x) == 0 or target.shape != (len(x),) or not np.isfinite(target).all():
        raise ValueError("A nonempty feature matrix and finite training labels are required")
    finite = np.isfinite(x)
    denom = finite.sum(axis=0).clip(min=1)
    center = (np.where(finite, x, 0).sum(axis=0, dtype=np.float64) / denom).astype(np.float32)
    variance = np.where(finite, (x - center) ** 2, 0).sum(axis=0, dtype=np.float64) / denom
    scale = np.where(variance > 1e-12, np.sqrt(variance), 1.0).astype(np.float32)
    y_center, y_scale = float(target.mean()), max(float(target.std()), 1e-6)
    torch.manual_seed(seed)
    result = FittedActionMLP(make_mlp_head(x.shape[1]).to(device), center, scale, y_center, y_scale, [])
    inputs = result._input(x)
    labels = torch.from_numpy((target - y_center) / y_scale).to(device)
    optimizer = torch.optim.AdamW(result.model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    for step in range(1, steps + 1):
        batch = torch.as_tensor(rng.integers(0, len(x), size=batch_size), device=device)
        prediction = result.model(inputs[batch]).reshape(-1)
        loss = nn.functional.smooth_l1_loss(prediction, labels[batch])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 25 == 0 or step == steps:
            result.curve.append({"step": step, "loss": float(loss.detach().cpu())})
    result.model.eval()
    return result


def score_actions(y, pred):
    """Compare submitted and predicted increments, including direction on active Teacher actions."""
    y, pred = np.asarray(y, dtype=np.float64), np.asarray(pred, dtype=np.float64)
    if y.shape != pred.shape or y.ndim != 1 or not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError("Scoring needs matching finite one-dimensional labels and predictions")
    if not len(y):
        return {"n": 0}
    truth_class = np.where(abs(y) > DIRECTION_BAND_DEG, np.sign(y), 0)
    pred_class = np.where(abs(pred) > DIRECTION_BAND_DEG, np.sign(pred), 0)
    active = truth_class != 0
    err = pred - y
    return {
        "n": len(y),
        "n_active": int(active.sum()),
        "mae_deg": float(abs(err).mean()),
        "bias_deg": float(err.mean()),
        "direction_accuracy": float((truth_class == pred_class).mean()),
        "active_direction_accuracy": float((truth_class[active] == pred_class[active]).mean())
        if active.any()
        else None,
        "false_active": int(((~active) & (pred_class != 0)).sum()),
        "opposite_active": int((truth_class * pred_class < 0).sum()),
        "net_error_deg": float(err.sum()),
    }
