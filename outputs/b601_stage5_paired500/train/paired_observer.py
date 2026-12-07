"""Run-local observations for native LeRobot training. No extra optimizer or scheduler steps."""
import hashlib
import json
import os
import socket
import time
from collections import deque
from pathlib import Path

import torch

from lerobot.datasets.sampler import EpisodeAwareSampler
from lerobot.utils.random_utils import serialize_rng_state

BASE_DIGEST = "dde2db005c840bcf686a9569902babfced0efe41e6c7c011105b41dcbf2ca9b0"
BOUNDARIES = (50, 300, 500)
active = None


def digest_tensor(value):
    data = value.detach().reshape(-1)
    obj = hashlib.sha256()
    for part in data.split(2**22):
        obj.update(memoryview(part.cpu().contiguous().view(torch.uint8).numpy()))
    return obj.hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_file(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def note_window(dataset, index):
    if active is not None and dataset is active.dataset:
        active.windows.append(dataset.window_id(index))


def begin(cfg, dataset, model, optimizer, scheduler, step, budget):
    global active
    if active is not None:
        raise RuntimeError("one training stage per Python process")
    active = TrainingObserver(cfg, dataset, model, optimizer, scheduler, step, budget)
    return active


class TrainingObserver:
    def __init__(self, cfg, dataset, model, optimizer, scheduler, step, budget):
        self.start = time.monotonic()
        self.cfg, self.dataset, self.model = cfg, dataset, model
        self.optimizer = getattr(optimizer, "optimizer", optimizer)
        self.scheduler = getattr(scheduler, "scheduler", scheduler)
        self.budget = budget
        self.stop = int(os.environ["PAIRED_STOP_AT"])
        self.first = step + 1
        assert (step, self.stop) in {(0, 50), (50, 300), (300, 500)}
        assert cfg.batch_size == 2 and cfg.steps == 500 and cfg.num_workers == 0 and cfg.seed == 417
        assert cfg.accelerator.gradient_accumulation.steps == 1 and cfg.parallelism.dp_world_size == 1
        assert "H100" in torch.cuda.get_device_name() and cfg.ema.enable is False
        self.out = Path(cfg.output_dir) / "paired_receipts"
        self.out.mkdir(parents=True, exist_ok=True)
        self.windows = deque()
        sampler = EpisodeAwareSampler(dataset.meta.episodes["dataset_from_index"],
                                      dataset.meta.episodes["dataset_to_index"],
                                      episode_indices_to_use=dataset.episodes, shuffle=True, seed=cfg.seed)
        self.expected_windows = [dataset.window_id(i) for i in sampler][:1002]
        self.counters = {"optimizer_calls": step, "sample_budgets_checked": step}
        self.optimizer.register_step_post_hook(self.optimizer_called)
        self.trace = self.out / f"steps_{step+1}_{self.stop}.jsonl"
        self.segment_id = str(time.time_ns())
        self.trace = self.out / f"steps_{step+1}_{self.stop}_{self.segment_id}.jsonl"
        self.initial = self.snapshot(step, restoring=True)
        self.elapsed_compute = 0
        self.peak = 0
        self.events = None
        self.optimizer.register_step_pre_hook(self.optimizer_start)
        self.log_hardware = {"gpu":torch.cuda.get_device_name(0),"total_bytes":torch.cuda.get_device_properties(0).total_memory,
                             "host":socket.gethostname(),"slurm_job":os.environ.get("SLURM_JOB_ID"),"torch":str(torch.__version__)}

    def optimizer_start(self, optimizer, args, kwargs):
        if self.current_step in {1,50,51,300,301,500}:
            self.events = (torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
            self.events[0].record()
        else:
            self.events = None

    def optimizer_called(self, optimizer, args, kwargs):
        self.counters["optimizer_calls"] += 1
        if self.events is not None:
            self.events[1].record()

    def snapshot(self, step, *, restoring):
        params = {n:digest_tensor(p) for n,p in self.model.named_parameters()}
        frozen = {n:h for n,h in params.items() if not self.model.get_parameter(n).requires_grad}
        named = {id(p):n for n,p in self.model.named_parameters()}
        adam = {}
        bytes_used = 0
        adam_steps = set()
        for parameter,state in self.optimizer.state.items():
            record = {}
            for key,value in state.items():
                if torch.is_tensor(value):
                    bytes_used += value.numel()*value.element_size()
                    record[key] = [str(value.dtype),list(value.shape),digest_tensor(value)]
                    if key == "step":
                        adam_steps.add(int(value.item()))
                else:
                    record[key] = value
            adam[named[id(parameter)]] = record
        rng = {key:digest_tensor(value) for key,value in serialize_rng_state().items()}
        snapshot = {"step":step,"parameter_sha":digest_json(params),"frozen_sha":digest_json(frozen),
                    "adam_sha":digest_json(adam),"adam_bytes":bytes_used,"adam_parameters":len(adam),
                    "adam_step_values":sorted(adam_steps),"scheduler":self.scheduler.state_dict(),
                    "lr":[g["lr"] for g in self.optimizer.param_groups], "rng":rng,
                    "budget":vars(self.budget).copy(),"optimizer_calls":self.counters["optimizer_calls"],
                    "next_windows":self.expected_windows[step*2:step*2+2]}
        if step == 0:
            assert snapshot["parameter_sha"] == BASE_DIGEST and not adam
            write_file(self.out / "initial_params.json", params)
        else:
            initial = json.loads((self.out/"initial_params.json").read_text())
            changed = [n for n in params if params[n] != initial[n]]
            snapshot["changed_parameters"] = changed
            assert changed and all(n not in frozen for n in changed)
            assert adam_steps == {step} and bytes_used > 0
        assert self.budget.optimizer_updates == self.scheduler.last_epoch == self.counters["optimizer_calls"] == step
        assert self.budget.samples_seen == 2*step
        if restoring and step:
            reference=json.loads((self.out/f"saved_{step}.json").read_text())
            # Compare through JSON so tuple/list presentation is identical.
            current=json.loads(json.dumps(snapshot))
            mismatches={k:{"saved":reference[k],"restored":v} for k,v in current.items() if reference.get(k)!=v}
            write_file(self.out/f"restore_{step}.json",{"passed":not mismatches,"compared_keys":sorted(snapshot),
                                                       "mismatches":mismatches,"restored":snapshot})
            if mismatches:
                raise RuntimeError(f"Restored state differs at {step}: {sorted(mismatches)}")
        else:
            write_file(self.out/f"{'initial' if step==0 else 'saved'}_{step}.json",snapshot)
        return snapshot

    def before_update(self, step):
        self.current_step = step
        self.batch_windows = [self.windows.popleft() for _ in range(2)]
        expected = self.expected_windows[(step-1)*2:step*2]
        if self.batch_windows != expected:
            raise RuntimeError(f"Sample order changed at {step}: {self.batch_windows} != {expected}")
        if step == self.first:
            current={k:digest_tensor(v) for k,v in serialize_rng_state().items()}
            if current != self.initial["rng"]:
                raise RuntimeError(f"DataLoader changed global training RNG before step {step}: {set(k for k in current if current[k]!=self.initial['rng'][k])}")
        self.step_start = time.monotonic()

    def after_update(self, step, metrics, parts):
        torch.cuda.synchronize()
        dt=time.monotonic()-self.step_start
        self.elapsed_compute += dt
        self.peak=max(self.peak,torch.cuda.max_memory_allocated())
        self.counters["sample_budgets_checked"] += 1
        assert self.counters["sample_budgets_checked"] == self.counters["optimizer_calls"] == step
        per_axis=parts["loss_per_dim"]
        dims=len(self.model.config.action_feature_names)
        assert len(per_axis) == dims
        row={"step":step,"windows":self.batch_windows,"loss":metrics.loss.val,"per_axis_flow_loss":per_axis,
             "arm6_mean_flow_loss":sum(per_axis[:6])/6,"gradient_norm":metrics.grad_norm.val,"lr_after":metrics.lr.val,
             "update_s":dt,"allocated_peak":torch.cuda.max_memory_allocated(),
             "reserved_peak":torch.cuda.max_memory_reserved()}
        if self.events is not None:
            row["optimizer_gpu_ms"]=self.events[0].elapsed_time(self.events[1])
        with self.trace.open("a") as stream:
            stream.write(json.dumps(row,allow_nan=False)+"\n")

    def start_save(self):
        self.saving = time.monotonic()

    def saved(self, step, checkpoint):
        save_seconds=time.monotonic()-self.saving
        assert step == self.stop
        self.snapshot(step,restoring=False)
        size=sum(p.stat().st_size for p in Path(checkpoint).rglob("*") if p.is_file())
        write_file(self.out/f"gate_{step}.json",{**self.log_hardware,"passed":True,"step":step,
                   "wall_seconds":time.monotonic()-self.start,"segment_update_seconds":self.elapsed_compute,
                   "max_update_allocated_bytes":self.peak,"checkpoint_save_s":save_seconds,
                   "checkpoint_bytes":size,"checkpoint":str(checkpoint),"trace":self.trace.name,
                   "training_micro_batches":self.budget.micro_batch_steps,"real_updates":self.counters["optimizer_calls"],
                   "samples_seen":self.budget.samples_seen,"schedule_horizon":500,
                   "scheduler_progress":self.scheduler.last_epoch})

