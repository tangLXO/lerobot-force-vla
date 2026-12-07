"""Run the fixed 500-update branch inside the existing stage-six native trainer."""

import csv
import json
import os
from collections import deque
from pathlib import Path

import freeze
import stage6_observer as previous
import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader

from lerobot.scripts import lerobot_train
from lerobot.utils.collate import lerobot_collate_fn
from lerobot.utils.random_utils import serialize_rng_state

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "frozen"
PROTOCOL = json.loads((FROZEN / "protocol.json").read_text())
STD_LR = PROTOCOL["common_training"]["lr_constant"]


def frozen_loader(cfg, train, dev, step, original):
    """Use the registered source sequence without consuming the model's RNG."""
    batches = freeze.batches_for_view(
        train, FROZEN / "balanced.csv", PROTOCOL["frozen_schedules_sha256"]["balanced"], step + 1
    )
    assert len(batches) == 1000 - step
    assert cfg.batch_size == 2 and cfg.num_workers == 0 and cfg.seed == 417
    return DataLoader(
        train,
        batch_sampler=batches,
        num_workers=0,
        pin_memory=True,
        generator=torch.Generator().manual_seed(cfg.seed),
        collate_fn=lerobot_collate_fn,
    ), None


def hash_rng(state):
    """Hash the native RNG tensors by stream name."""
    return {name: previous.tensor_sha(value) for name, value in state.items()}


class Exposure:
    """Observe native dataset reads, actual AdamW steps, learning rates and restored RNG."""

    def __init__(self, cfg, train, dev, policy, optim, sched, budget, pre, post, step):
        """Bind update counters and prove the full parent training state was restored."""
        self.train = train
        self.watch = True
        self.fifo = deque()
        self.opt = getattr(optim, "optimizer", optim)
        self.sc = getattr(sched, "scheduler", sched)
        self.budget = budget
        self.step = step
        self.batch = None
        self.out = Path(cfg.output_dir) / "diagnostics"
        self.out.mkdir(parents=True, exist_ok=True)
        self.trace = self.out / f"training_from_{step}.jsonl"
        assert not self.trace.exists() and cfg.steps == 1000 and step == 500
        assert cfg.resume and cfg.dataset.teacher_action_view == "arm6" and cfg.batch_size == 2
        assert cfg.parallelism.dp_world_size == cfg.accelerator.gradient_accumulation.steps == 1
        assert "H100" in torch.cuda.get_device_name(0) and self.sc.last_epoch == 500
        assert set(dev.run_uids) == set(PROTOCOL["evaluation"]["development_runs"])
        self.rows = list(csv.DictReader((FROZEN / "balanced.csv").open()))
        names = {id(p): name for name, p in policy.named_parameters()}
        state = {}
        for parameter, values in self.opt.state.items():
            state[names[id(parameter)]] = {
                k: [str(v.dtype), list(v.shape), previous.tensor_sha(v)] if torch.is_tensor(v) else v
                for k, v in values.items()
            }
        model_hash = previous.digest({name: previous.tensor_sha(p) for name, p in policy.named_parameters()})
        adam_hash = previous.digest(state)
        rng_hash = hash_rng(serialize_rng_state())
        parent = PROTOCOL["parent"]
        assert model_hash == parent["parameter_sha256"] and adam_hash == parent["adam_sha256"]
        assert rng_hash == parent["rng_per_field_sha256"]
        assert vars(budget) == {"micro_batch_steps": 500, "optimizer_updates": 500, "samples_seen": 1000}
        assert all(g["lr"] == STD_LR for g in self.opt.param_groups)
        self.sc.lr_lambdas = [lambda _, constant=STD_LR / lr: constant for lr in self.sc.base_lrs]
        self.opt.register_step_post_hook(self.did_update)
        previous.write(
            self.out / "initial.json",
            {
                "restored_real_updates": step,
                "parameter_sha256": model_hash,
                "adam_sha256": adam_hash,
                "rng_per_field_sha256": rng_hash,
                "scheduler_position": self.sc.last_epoch,
                "fixed_lr": STD_LR,
                "schedule_sha256": PROTOCOL["frozen_schedules_sha256"]["balanced"],
                "device": torch.cuda.get_device_name(),
                "job": os.environ["SLURM_JOB_ID"],
            },
        )

    def before_update(self):
        """Verify the two samples handed to the native update before it runs."""
        assert 500 <= self.step < 1000 and self.batch is None
        offset = 2 * (self.step - 500)
        expected = [(r["run_uid"], int(r["frame"])) for r in self.rows[offset : offset + 2]]
        actual = [self.fifo.popleft(), self.fifo.popleft()]
        if actual != expected:
            raise ValueError(f"Update {self.step + 1}: expected {expected}, read {actual}")
        assert all(g["lr"] == STD_LR for g in self.opt.param_groups)
        self.batch = actual

    def did_update(self, *_):
        """Count steps only when AdamW's post-step hook actually fires."""
        assert self.batch is not None
        self.step += 1

    def record(self, step, metrics, parts):
        """Reconcile the real optimizer, sampler and scheduler after each update."""
        assert step == self.step == self.sc.last_epoch == self.budget.optimizer_updates
        assert self.budget.micro_batch_steps == step and self.budget.samples_seen == 2 * step
        assert all(g["lr"] == STD_LR for g in self.opt.param_groups) and metrics.lr.val == STD_LR
        with self.trace.open("a") as stream:
            stream.write(
                json.dumps(
                    {"step": step, "windows": self.batch, "lr": STD_LR, "loss": metrics.loss.val},
                    allow_nan=False,
                )
                + "\n"
            )
        self.batch = None
        if step == 1000:
            uniform_rng = load_file(
                str(previous.HERE / "training/extend/checkpoints/001000/training_state/rng_state.safetensors")
            )
            final_rng = hash_rng(serialize_rng_state())
            previous.write(
                self.out / "final.json",
                {
                    "actual_optimizer_updates": step,
                    "additional_updates": step - 500,
                    "total_samples": self.budget.samples_seen,
                    "final_rng": final_rng,
                    "matches_uniform_final_rng": final_rng == hash_rng(uniform_rng),
                    "scheduler_position": self.sc.last_epoch,
                    "trainable_parameters_with_adamw_state": len(self.opt.state),
                },
            )
        return step == 1000


def main():
    """Install run-local observers and call the same native training entry point."""
    native_update = lerobot_train.update_policy

    def setup(*args):
        previous.ACTIVE = Exposure(*args)
        return previous.ACTIVE

    def checked_update(*args, **kwargs):
        previous.ACTIVE.before_update()
        return native_update(*args, **kwargs)

    previous.fit_loader = frozen_loader
    previous.setup = setup
    lerobot_train.update_policy = checked_update
    lerobot_train.main()


if __name__ == "__main__":
    main()
