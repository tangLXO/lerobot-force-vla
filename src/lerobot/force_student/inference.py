"""Checkpoint loading and one causal prediction, shared by replay and the control owner."""

from __future__ import annotations

import hashlib
import io
import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from .data import (
    ACTION,
    FEATURES,
    history_boundary,
    model_features,
    normalized_window,
    observation,
    position_candidate,
)
from .model import ForceStudent


def load_checkpoint(path, device):
    """Check the action contract and load only weights and primitive metadata."""
    path = Path(path).resolve()
    content = path.read_bytes()
    checkpoint = torch.load(io.BytesIO(content), map_location=device, weights_only=True)
    if checkpoint.get("contract") not in (None, "legacy"):
        raise ValueError("Checkpoint requires explicit matching history contract")
    config = checkpoint["config"]
    features = model_features(config.get("use_absolute_position", True), config.get("use_feedback_age", True))
    if (
        checkpoint["version"] != 1
        or checkpoint["features"] != [*features, "history_valid"]
        or checkpoint["action"] != ACTION
        or checkpoint["action_unit"] != "deg/s"
        or checkpoint["positive_direction"] != "close"
    ):
        raise ValueError("Checkpoint feature or action semantics differ")
    history = checkpoint["config"]["history"]
    if type(history) is not int or history < 1 or (checkpoint["model"] == "mlp" and history != 1):
        raise ValueError("Invalid checkpoint history")
    normalization = checkpoint["normalization"]
    for key in ("feature_mean", "feature_scale"):
        values = np.asarray(normalization[key], dtype=float)
        if values.shape != (len(features),) or not np.isfinite(values).all():
            raise ValueError(f"Invalid checkpoint {key}")
    if (
        np.any(np.asarray(normalization["feature_scale"]) <= 0)
        or not math.isfinite(normalization["action_mean_deg_s"])
        or not math.isfinite(normalization["action_scale_deg_s"])
        or normalization["action_scale_deg_s"] <= 0
    ):
        raise ValueError("Invalid checkpoint normalization")
    model = ForceStudent(checkpoint["model"], features=features).to(device).eval()
    model.load_state_dict(checkpoint["state_dict"])
    identity = {
        "path": str(path),
        "sha256": hashlib.sha256(content).hexdigest(),
        "model": checkpoint["model"],
        "features": checkpoint["features"],
        "config": checkpoint["config"],
        "normalization": normalization,
        "action": ACTION,
        "action_unit": checkpoint["action_unit"],
        "positive_direction": checkpoint["positive_direction"],
        "epoch": checkpoint["epoch"],
        "device": str(device),
    }
    return model, checkpoint, identity


class StudentInference:
    """Retain only the most recent causal observations, with a fresh GRU state per window."""

    def __init__(self, path, device="cpu"):
        """Load and warm up the checkpoint before entering the control loop."""
        self.model, checkpoint, self.identity = load_checkpoint(path, device)
        self.device = torch.device(device)
        self.history = checkpoint["config"]["history"]
        self.normalization = checkpoint["normalization"]
        self.feature_indices = tuple(FEATURES.index(name) for name in self.model.features)
        self.values = deque(maxlen=self.history)
        self.previous = None
        self.pending_reset = "start"
        self.contact = None
        self.tensor = np.zeros((self.history, len(self.feature_indices)), dtype=np.float64)
        self.valid = np.zeros(self.history, dtype=bool)
        self._forward(normalized_window(self.tensor, self.valid, self.normalization))

    def reset(self, reason):
        """Reset context without carrying a contact estimate across control boundaries."""
        if self.previous is not None or self.pending_reset == "start":
            self.pending_reset = reason
        self.previous = self.contact = None
        self.values.clear()

    @torch.inference_mode()
    def _forward(self, window):
        tensor = torch.from_numpy(window[None]).to(self.device)
        start = time.perf_counter_ns()
        value = self.model(tensor).item()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        rate = value * self.normalization["action_scale_deg_s"] + self.normalization["action_mean_deg_s"]
        if not math.isfinite(rate):
            raise ValueError("Model produced a nonfinite action")
        return rate, elapsed

    def step(self, row):
        """Infer from the owner-selected force sample and the actual preceding wire reference."""
        start = time.perf_counter_ns()
        values = observation(row)
        if values is None:
            self.reset("invalid_input")
            raise ValueError("Invalid student observation")
        boundary = history_boundary(self.previous, row)
        if boundary:
            self.reset(self.pending_reset or boundary)
        contact = bool(values[-1])
        contact_event = None
        if self.contact is not None and self.contact != contact:
            contact_event = "contact_restored" if contact else "contact_lost"
        self.contact = contact
        self.values.append(tuple(values[index] for index in self.feature_indices))
        count = len(self.values)
        self.tensor[-count:] = self.values
        self.valid[:] = False
        self.valid[-count:] = True
        window = normalized_window(self.tensor, self.valid, self.normalization)
        rate, model_ms = self._forward(window)
        candidate = position_candidate(row, rate)
        if not math.isfinite(candidate):
            raise ValueError("Model produced a nonfinite candidate")
        self.previous = {
            key: row.get(key) for key in ("tick_id", "epoch", "run_uid", "gripper_action_source")
        }
        evidence = {
            "features": list(values),
            "history_count": count,
            "history_reset": self.pending_reset,
            "contact_event": contact_event,
            "rate_deg_s": rate,
            "candidate_deg": candidate,
            "model_ms": model_ms,
            "inference_ms": (time.perf_counter_ns() - start) / 1e6,
        }
        self.pending_reset = None
        return evidence


def load_inference(path, *, history_contract="legacy", device="cpu"):
    """Select a history contract explicitly; never infer or convert it from weights."""
    if history_contract == "legacy":
        return StudentInference(path, device=device)
    if history_contract == "b601.fv04.delta/1":
        from .fv04_online import FrozenFeedback

        if torch.device(device) != torch.device("cpu"):
            raise ValueError("Frozen FV04 inference requires CPU")
        return FrozenFeedback(path)
    from .causal import CONTRACT, CausalRegressionInference

    if history_contract != CONTRACT:
        raise ValueError(f"Unknown student history contract: {history_contract}")
    if torch.device(device) != torch.device("cpu"):
        raise ValueError("Causal regression inference requires CPU")
    return CausalRegressionInference(path)


def main():
    """Inspect and warm up a selected checkpoint without constructing any device."""
    import argparse

    parser = argparse.ArgumentParser(description="Inspect a force-student checkpoint on CPU.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--history-contract", default="legacy", choices=("auto", "legacy", "causal_contact_observation_v1")
    )
    args = parser.parse_args()
    contract = args.history_contract
    if contract == "auto":
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        contract = checkpoint.get("contract", "legacy")
        if contract is None:
            contract = "legacy"
    print(
        json.dumps(
            load_inference(args.checkpoint, history_contract=contract).identity,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
