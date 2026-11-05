"""Shared training loop for the MLP and GRU force-student entry points."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from lerobot.utils.import_utils import require_package

from .cache import read_prepared, reserve_output, write_json
from .data import ACTION, fit_normalization, model_features, windows
from .evaluate import export_evaluation, predict
from .model import ForceStudent, resolve_device


@dataclass(frozen=True)
class TrainConfig:
    """FP32 training settings shared by the two model types."""

    history: int = 20
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0
    epochs: int = 60
    patience: int = 12
    seed: int = 42
    workers: int = 0
    near_zero_epsilon_deg_s: float = 0.01
    use_absolute_position: bool = True
    use_feedback_age: bool = True

    def validate(self, model_type):
        """Reject settings that cannot produce the selected model or a training run."""
        for key in ("history", "batch_size", "epochs", "patience"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("workers", "seed"):
            value = getattr(self, key)
            if type(value) is not int or value < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        for key in ("learning_rate", "weight_decay", "gradient_clip", "near_zero_epsilon_deg_s"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be a finite nonnegative number")
        if not self.learning_rate or not self.gradient_clip:
            raise ValueError("learning_rate and gradient_clip must be positive")
        if model_type == "mlp" and self.history != 1:
            raise ValueError("The MLP uses the current sample only (history=1)")


def _loader(episodes, config, normalization, features):
    x, y = [], []
    for episode in episodes:
        indices = np.flatnonzero(episode["supervised"])
        if len(indices):
            x.append(windows(episode, indices, config.history, normalization, features))
            y.append(episode["label"][indices])
    labels = (np.concatenate(y) - normalization["action_mean_deg_s"]) / normalization["action_scale_deg_s"]
    dataset = TensorDataset(torch.from_numpy(np.concatenate(x)), torch.from_numpy(labels.astype(np.float32)))
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.workers,
        generator=torch.Generator().manual_seed(config.seed),
    )


def _val_mae(model, validation, normalization, config, device):
    errors = []
    for _, episode in validation:
        mask = episode["supervised"]
        if mask.any():
            prediction = predict(model, episode, normalization, config.history, device, config.batch_size)
            errors.append(np.abs(prediction[mask] - episode["label"][mask]))
    return float(np.concatenate(errors).mean()) if errors else None


def _save(path, checkpoint):
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def train(model_type, prepared, config, output, device):
    """Train on a fixed split and export best validation or preliminary training results."""
    config.validate(model_type)
    features = model_features(config.use_absolute_position, config.use_feedback_age)
    require_package("matplotlib", extra="matplotlib-dep")
    manifest, episodes = read_prepared(prepared)
    train_episodes = [(entry, episode) for entry, episode in episodes if entry["split"] == "train"]
    validation = [(entry, episode) for entry, episode in episodes if entry["split"] == "val"]
    training = [episode for _, episode in train_episodes]
    normalization = fit_normalization(training, config.history, features)
    loader = _loader(training, config, normalization, features)
    torch.manual_seed(config.seed)
    model = ForceStudent(model_type, features=features).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    criterion = nn.SmoothL1Loss()
    reserve_output(output, prepared, manifest)
    config_dict = asdict(config)
    write_json(output / "normalization.json", normalization)
    write_json(
        output / "train_config.json",
        {
            "training": config_dict,
            "model": model_type,
            "device": str(device),
            "precision": "float32",
            "architecture": str(model),
            "features": [*features, "history_valid"],
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "prepared_manifest_sha256": hashlib.sha256((prepared / "manifest.json").read_bytes()).hexdigest(),
            "prepared": str(prepared.resolve()),
            "split": manifest,
        },
    )
    best_mae, best_epoch = math.inf, 0
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("epoch", "train_loss", "val_mae_deg_s"))
        for epoch in range(1, config.epochs + 1):
            model.train()
            train_loss, count = 0.0, 0
            for inputs, label in loader:
                inputs, label = inputs.to(device), label.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(inputs), label)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip, error_if_nonfinite=True)
                optimizer.step()
                train_loss += loss.item() * len(label)
                count += len(label)

            model.eval()
            val_mae = _val_mae(model, validation, normalization, config, device)
            writer.writerow((epoch, train_loss / count, val_mae))
            handle.flush()
            checkpoint = {
                "version": 1,
                "model": model_type,
                "config": config_dict,
                "state_dict": model.state_dict(),
                "architecture": str(model),
                "features": [*features, "history_valid"],
                "action": ACTION,
                "action_unit": "deg/s",
                "positive_direction": "close",
                "normalization": normalization,
                "epoch": epoch,
                "val_mae_deg_s": val_mae,
            }
            _save(output / "last.pt", checkpoint)
            if val_mae is not None and val_mae < best_mae:
                best_mae, best_epoch = val_mae, epoch
                _save(output / "best.pt", checkpoint)
            if epoch == 1 or epoch % 10 == 0 or epoch == config.epochs:
                print(
                    f"{model_type} epoch {epoch}: loss={train_loss / count:.6g}, val MAE={val_mae}",
                    flush=True,
                )
            if best_epoch and epoch - best_epoch >= config.patience:
                break
    selected = output / ("best.pt" if best_epoch else "last.pt")
    model.load_state_dict(torch.load(selected, map_location=device, weights_only=True)["state_dict"])
    split = "val" if validation else "train"
    report = export_evaluation(
        model,
        validation or train_episodes,
        normalization,
        config.history,
        device,
        config.batch_size,
        output,
        split,
        config.near_zero_epsilon_deg_s,
    )
    report["checkpoint"] = selected.name
    report["validation_coverage"] = manifest["validation_coverage"]
    report["sample_composition"] = {
        "episodes": [
            {
                key: entry[key]
                for key in ("episode_uid", "split", "targets_N", "supervised_rows", "exclusion_counts")
                if key in entry
            }
            for entry in manifest["episodes"]
        ],
        "excluded_episodes": manifest["excluded_episodes"],
    }
    write_json(output / "metrics.json", report)
    return report


def main(model_type):
    """Train the requested model from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    document = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    overrides = document.get("training", document)
    config = TrainConfig(**({"history": 1 if model_type == "mlp" else 20} | overrides))
    train(model_type, args.prepared, config, args.output, resolve_device(args.device))
