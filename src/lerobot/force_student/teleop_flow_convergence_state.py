"""Resumable D-arm training that reproduces the archived flow fit schedule."""

from __future__ import annotations

import hashlib
from copy import deepcopy

import numpy as np
import torch

from .contact_ablation import ContactSampler
from .sweep_teleop import SweepGRU
from .teleop_flow_experiment import BATCH
from .teleop_flow_model import FlowGRU, flow_loss
from .train_teleop import tensors


def _cpu_state(value):
    """Copy a nested state to independent CPU tensors for weights-only loading."""
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", copy=True)
    if isinstance(value, dict):
        return {key: _cpu_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_state(item) for item in value)
    return value


class ConvergenceState:
    """Own the optimizer and independent RNG streams for a matched D-arm job."""

    def __init__(self, train, norm, seed, device="cuda"):
        """Initialize exactly as the archived flow experiment for the same seed."""
        self.seed = seed
        self.device = torch.device(device)
        self.epoch = 0
        torch.manual_seed(seed)
        self.model = FlowGRU()
        torch.manual_seed(seed)
        reference = SweepGRU(128, 2)
        if not all(
            torch.equal(a, b)
            for a, b in zip(self.model.gru.parameters(), reference.gru.parameters(), strict=True)
        ):
            raise ValueError("Flow and regression encoders have different initial weights")

        self.model.to(self.device).train()
        self.x, self.y = tensors(train, norm, self.device)
        groups = np.concatenate([e["groups"] for e in train])
        self.pools = [np.flatnonzero(groups == stage) for stage in range(4)]
        self.rng = np.random.default_rng(seed + 1000)
        self.noise_rng = torch.Generator(device=self.device).manual_seed(seed + 2000)
        self.time_rng = torch.Generator(device=self.device).manual_seed(seed + 3000)
        self.sampler = ContactSampler(train, seed)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        self.batches_per_epoch = (len(self.y) + BATCH - 1) // BATCH

    @property
    def learning_rate(self):
        """Return the current learning rate of the single AdamW parameter group."""
        return self.optimizer.param_groups[0]["lr"]

    def train_epoch(self):
        """Run the archived update order and hash the draws used by this epoch."""
        self.model.train()
        sample_hash = hashlib.sha256()
        noise_draws = []
        time_draws = []
        total = 0.0
        for _ in range(self.batches_per_epoch):
            indices = np.concatenate([self.rng.choice(pool, 32, replace=True) for pool in self.pools])
            self.rng.shuffle(indices)
            indices = self.sampler(indices)
            sample_hash.update(indices.astype("<i8", copy=False).tobytes())
            ix = torch.as_tensor(indices, device=self.device)
            noise = torch.randn(BATCH, device=self.device, generator=self.noise_rng)
            flow_time = torch.rand(BATCH, device=self.device, generator=self.time_rng)
            self.optimizer.zero_grad(set_to_none=True)
            loss = flow_loss(self.model, self.x[ix], self.y[ix], noise, flow_time)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite flow training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
            self.optimizer.step()
            total += loss.item()
            noise_draws.append(noise)
            time_draws.append(flow_time)

        self.epoch += 1
        return {
            "epoch": self.epoch,
            "train_loss": total / self.batches_per_epoch,
            "batches_per_epoch": self.batches_per_epoch,
            "sample_order_sha256": sample_hash.hexdigest(),
            "noise_sha256": hashlib.sha256(
                torch.cat(noise_draws).cpu().numpy().astype("<f4", copy=False)
            ).hexdigest(),
            "flow_time_sha256": hashlib.sha256(
                torch.cat(time_draws).cpu().numpy().astype("<f4", copy=False)
            ).hexdigest(),
        }

    def snapshot(self):
        """Copy the exact training state at an epoch boundary."""
        return {
            "version": 1,
            "seed": self.seed,
            "device": str(self.device),
            "epoch": self.epoch,
            "model_state_dict": _cpu_state(self.model.state_dict()),
            "optimizer_state_dict": _cpu_state(self.optimizer.state_dict()),
            "batch_rng_state": deepcopy(self.rng.bit_generator.state),
            "contact_rng_state": deepcopy(self.sampler.rng.bit_generator.state),
            "noise_rng_state": self.noise_rng.get_state().clone(),
            "flow_time_rng_state": self.time_rng.get_state().clone(),
            "torch_rng_state": torch.get_rng_state().clone(),
            "cuda_rng_state": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        }

    def restore(self, snapshot, *, learning_rate=None):
        """Restore a complete snapshot and optionally change only AdamW's learning rate."""
        if (
            snapshot["version"] != 1
            or snapshot["seed"] != self.seed
            or snapshot["device"] != str(self.device)
        ):
            raise ValueError("Incompatible convergence training state")

        self.model.load_state_dict(snapshot["model_state_dict"])
        self.optimizer.load_state_dict(deepcopy(snapshot["optimizer_state_dict"]))
        if learning_rate is not None:
            self.optimizer.param_groups[0]["lr"] = learning_rate
        self.rng.bit_generator.state = snapshot["batch_rng_state"]
        self.sampler.rng.bit_generator.state = snapshot["contact_rng_state"]
        self.noise_rng.set_state(snapshot["noise_rng_state"])
        self.time_rng.set_state(snapshot["flow_time_rng_state"])
        torch.set_rng_state(snapshot["torch_rng_state"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(snapshot["cuda_rng_state"], self.device)
        self.epoch = snapshot["epoch"]
