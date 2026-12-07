"""Run native B601 π0 preflight on one assigned H100. The only weight operation is loading."""
import argparse
import csv
import hashlib
import json
import os
import socket
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open

from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_train_eval_datasets
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.policies.pi0.configuration_pi0 import PI0Config
from lerobot.processor.relative_action_processor import AbsoluteActionsProcessorStep, RelativeActionsProcessorStep
from lerobot.processor.rename_processor import rename_stats
from lerobot.scripts.lerobot_train import _preprocess_dataset_batch
from lerobot.utils.collate import lerobot_collate_fn

BASE_SHA = "8229fd9a7c3c2aafc1e223567b61b5fe3e25eef873bb4233928dbee4bd836303"
RAW = {"observation.images.front", "observation.images.wrist", "observation.state", "task"}
LANG = {"observation.language.tokens", "observation.language.attention_mask"}


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")


def digest(tensor, dtype=None):
    tensor = tensor.detach().reshape(-1)
    h = hashlib.sha256()
    for part in tensor.split(2**21):
        array = part.to(device="cpu", dtype=dtype or tensor.dtype).contiguous().view(torch.uint8).numpy()
        h.update(memoryview(array))
    return h.hexdigest()


def audited_initial(policy, checkpoint):
    result = {}
    with safe_open(str(checkpoint), framework="pt", device="cpu") as base:
        keys = set(base.keys())
        for name, p in policy.named_parameters():
            key = name.removeprefix("model.")
            if key not in keys and key.endswith("paligemma.model.language_model.embed_tokens.weight"):
                key = "paligemma_with_expert.paligemma.lm_head.weight"
            ref = base.get_tensor(key)
            actual = digest(p)
            assert p.shape == ref.shape and actual == digest(ref, p.dtype), name
            result[name] = actual
    return result


def read_batch(view, indices):
    samples = [view[i] for i in indices]
    assert all(set(sample) == RAW | {"action"} for sample in samples)
    return lerobot_collate_fn(samples)


def run(config_path, out):
    name = config_path.name.split("_")[0]
    width = {"A6": 6, "A7": 7}[name]
    gpu = torch.cuda.get_device_properties(0)
    assert "H100" in gpu.name, gpu.name
    counters = {"optimizer_steps": 0, "scheduler_steps": 0, "ema_updates": 0}
    report = {"group": name, "job": os.environ["SLURM_JOB_ID"], "host": os.uname().nodename,
              "gpu": gpu.name, "total_memory": gpu.total_memory, "torch": torch.__version__,
              "device_list": subprocess.check_output(["nvidia-smi", "-L"], text=True),
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "updates": counters}
    def checkpoint(stage):
        report["last_completed"] = stage
        dump(out / f"{name}.json", report)
        print(name, stage, flush=True)
    cfg = TrainPipelineConfig.from_pretrained(str(config_path), cli_args=[])
    cfg.validate()
    assert isinstance(cfg.policy, PI0Config) and cfg.steps == 0 and not cfg.resume
    assert cfg.policy.train_expert_only and cfg.policy.max_action_dim == 32
    assert cfg.policy.chunk_size == 50 and cfg.policy.num_inference_steps == 10
    base_path = Path(cfg.policy.pretrained_path) / "model.safetensors"
    sha, filename = Path("base.sha256").read_text().strip().split(maxsplit=1)
    assert sha == BASE_SHA and Path(filename).resolve() == base_path.resolve()
    report.update(base_sha256=sha, config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
                  free_bytes_before_load=torch.cuda.mem_get_info()[0])
    train, dev = make_train_eval_datasets(cfg)
    torch.manual_seed(cfg.seed)
    policy = make_policy(cfg=cfg.policy, ds_meta=train.meta, rename_map=cfg.rename_map)
    pre, post = make_pre_post_processors(policy_cfg=cfg.policy, pretrained_path=None,
                                        dataset_stats=rename_stats(train.meta.stats, cfg.rename_map))
    names = train.meta.features["action"]["names"]
    assert names == policy.config.action_feature_names and len(names) == width
    rel = next(s for s in pre.steps if isinstance(s, RelativeActionsProcessorStep))
    absolute = next(s for s in post.steps if isinstance(s, AbsoluteActionsProcessorStep))
    mask = [True]*6 + ([False] if width == 7 else [])
    assert rel.enabled and absolute.enabled and rel._build_mask(width) == mask
    assert absolute.relative_step is rel and absolute.relative_step._build_mask(width) == mask
    assert policy.model.action_in_proj.in_features == policy.model.action_out_proj.out_features == 32
    model_params = dict(policy.named_parameters())
    before = audited_initial(policy, base_path)
    dump(out / f"{name}_parameter_hashes_before.json", before)
    opt = cfg.optimizer.build(policy.get_optim_params())
    opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    assert all(id(p) in opt_ids for p in model_params.values() if p.requires_grad)
    assert all(not p.requires_grad for p in policy.model.paligemma_with_expert.paligemma.parameters())
    report.update(resident_bytes=torch.cuda.memory_allocated(), train_windows=len(train), dev_windows=len(dev),
                  action_names=names, mask=mask, dtype=cfg.policy.dtype, action_internal=32,
                  action_projection_shapes=[list(policy.model.action_in_proj.weight.shape), list(policy.model.action_out_proj.weight.shape)],
                  stats={k: np.asarray(v).tolist() for k,v in train.meta.stats["action"].items() if k in ("mean","std")},
                  trainable_numel=sum(p.numel() for p in model_params.values() if p.requires_grad),
                  total_numel=sum(p.numel() for p in model_params.values()))
    checkpoint("native load and all pretrained parameters matched")
    conditions = set(cfg.policy.input_features) | LANG
    def process(batch):
        return _preprocess_dataset_batch(batch, train.meta.camera_keys, cfg.rename_map, pre)
    def poisoned(raw):
        batch = dict(raw)
        for key in ("observation.tactile", "observation.force_target", "gripper_hold", "sensor_windows",
                    "teacher.action_pre_safety", "future_tactile", "observation.tactile_history"):
            batch[key] = torch.full((len(raw["action"]),2), 123456.)
        return batch
    def prediction(raw, noise):
        inference_raw = {k:v for k,v in raw.items() if k != "action"}
        batch = process(inference_raw)
        assert set(batch) == conditions, set(batch)
        with torch.no_grad():
            encoded = policy.predict_action_chunk(batch, noise=noise.clone())
            result = post(encoded).detach().cpu()
        assert list(result.shape) == [len(noise),50,width] and torch.isfinite(result).all()
        return encoded, result
    raw = read_batch(train, [len(train)//3])
    batch = process(dict(raw))
    modified = process(poisoned(raw))
    assert set(batch) == set(modified) == conditions | {"action"}
    assert all(torch.equal(batch[k], modified[k]) for k in batch)
    decode_error = (post(batch["action"]).cpu() - raw["action"].cpu()).abs().max().item()
    assert decode_error <= 1e-4
    noise = torch.randn((1,50,32),generator=torch.Generator().manual_seed(417)).cuda()
    enc, pred = prediction(raw,noise)
    enc2, pred2 = prediction(poisoned(raw),noise)
    assert torch.equal(enc,enc2) and torch.equal(pred,pred2)
    report.update(conditions=sorted(conditions), raw_conditions=sorted(RAW), task=raw["task"],
                  output_shape=list(pred.shape), decode_error_deg=decode_error, noise_sha256=digest(noise),
                  poisoned_prediction_max_abs=(pred-pred2).abs().max().item())
    del batch, modified, enc, enc2
    perf = []
    params_info = {}
    def forbidden(key):
        def fail(*args, **kwargs):
            counters[key] += 1
            raise RuntimeError(f"Forbidden zero-update operation {key}")
        return fail
    # No scheduler or EMA object is ever created. A patched scheduler method also traps implicit construction.
    with patch.object(opt, "step", forbidden("optimizer_steps")), patch.object(
        torch.optim.lr_scheduler.LRScheduler, "step", forbidden("scheduler_steps")
    ):
        for size in (1,2):
            opt.zero_grad(set_to_none=True)
            source = read_batch(train, [len(train)//3 + 50*i for i in range(size)])
            batch = process(dict(source))
            corrupt = process(poisoned(source))
            assert all(torch.equal(batch[k],corrupt[k]) for k in batch)
            assert policy.prepare_state(batch).shape[-1] == 32
            padded = policy.prepare_action(batch)
            assert padded.shape == (size,50,32) and torch.count_nonzero(padded[:,:,width:]).item() == 0
            del padded
            policy.train()
            torch.manual_seed(417)
            with torch.no_grad():
                reference_loss, ref_metrics = policy(corrupt)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            initial_alloc = torch.cuda.memory_allocated()
            torch.manual_seed(417)
            start=time.perf_counter()
            loss, metrics=policy(batch)
            torch.cuda.synchronize()
            forward=time.perf_counter()-start
            forward_peak=torch.cuda.max_memory_allocated()
            assert torch.equal(reference_loss,loss.detach())
            assert len(metrics["loss_per_dim"]) == width and torch.isfinite(loss)
            assert np.allclose(metrics["loss_per_dim"],ref_metrics["loss_per_dim"],rtol=0,atol=0)
            start=time.perf_counter()
            loss.backward()
            torch.cuda.synchronize()
            backward=time.perf_counter()-start
            peak=torch.cuda.max_memory_allocated()
            reserved=torch.cuda.max_memory_reserved()
            grad_bytes=0
            for n,p in model_params.items():
                g=p.grad
                if g is not None:
                    assert p.requires_grad and id(p) in opt_ids and torch.isfinite(g).all().item(), n
                    grad_bytes += g.numel()*g.element_size()
                params_info[n] = {"shape":list(p.shape),"dtype":str(p.dtype),"requires_grad":p.requires_grad,
                                  "in_optimizer":id(p) in opt_ids,"has_grad":g is not None}
            assert grad_bytes and any(d["has_grad"] for n,d in params_info.items() if "gemma_expert.model.layers.0." in n)
            perf.append(dict(micro_batch=size, forward_s=forward, backward_s=backward,
                             initial_allocated=initial_alloc, forward_peak=forward_peak,
                             forward_backward_peak=peak, peak_reserved=reserved, gradient_bytes=grad_bytes,
                             loss=loss.item(), loss_per_dim=metrics["loss_per_dim"],
                             lr=[g["lr"] for g in opt.param_groups], optimizer_state_entries=len(opt.state)))
            opt.zero_grad(set_to_none=True)
            del batch, corrupt, loss, reference_loss
            assert all(p.grad is None for p in model_params.values())
            report["microbatches"]=perf
            checkpoint(f"micro-batch {size} backward and cleared gradients")
    dump(out / f"{name}_parameters.json",params_info)
    after={n:digest(p) for n,p in model_params.items()}
    dump(out / f"{name}_parameter_hashes_after.json",after)
    assert after == before and not any(counters.values()) and len(opt.state)==0
    report.update(all_parameter_hashes_equal=True,gradients_cleared=True, scheduler_instantiated=False,
                  ema_instantiated=False, optimizer_state_entries=0, scheduler_progress=0)
    # Use the same predeclared developer windows for both arms; the seventh command is scored by source.
    entries = {e["run_uid"]:e for e in json.loads(Path(cfg.dataset.teacher_pilot_index).read_text())["episodes"]}
    sample_errors = {}
    phase_scores = {}
    for j,uid in enumerate(dev.run_uids):
        e=entries[uid]
        spans=e["gripper_stage_ranges"]
        reset=next(s["start"] for s in spans if s["gripper_source"]=="transition")
        release=e["exit_force_track_frame_indices"][0]
        offset=dev.ends[j-1] if j else 0
        for origin in (reset-12, release-25):
            local=int(np.argmin(np.abs(dev.starts[j]-origin)))
            i=offset+local
            sample=read_batch(dev,[i])
            _,prediction_deg=prediction(sample,noise)
            error=(prediction_deg-sample["action"]).abs()[0].numpy()
            frame=dev.window_id(i)[1]
            sample_errors[f"{uid}/{frame}"]=error.mean(axis=0).tolist()
            if width==7:
                for k in range(50):
                    source=next(s["gripper_source"] for s in spans if s["start"]<=frame+k<s["stop"])
                    phase_scores.setdefault(source,[]).append(float(error[k,6]))
    report["untrained_development_window_mae_deg"]=sample_errors
    report["untrained_gripper_by_source"]={k:{"slots":len(v),"mae_deg":float(np.mean(v)),"rmse_deg":float(np.sqrt(np.mean(np.square(v))))} for k,v in phase_scores.items()}
    report["passed"]=True
    checkpoint("complete")


def compare(folder):
    reports=[json.loads((folder/f"{n}.json").read_text()) for n in ("A6","A7")]
    a,b=reports
    for key in ("job","host","gpu","cuda_visible_devices","noise_sha256","base_sha256","action_projection_shapes","train_windows","dev_windows"):
        assert a[key]==b[key],key
    assert a["passed"] and b["passed"]
    for key in ("mean","std"):
        assert a["stats"][key]==b["stats"][key][:6]
    assert (folder/"A6_parameter_hashes_before.json").read_bytes()==(folder/"A7_parameter_hashes_before.json").read_bytes()
    dump(folder/"pair.json",{"passed":True,"job":a["job"],"gpu":a["gpu"],"same_base_all_parameters":True,
                             "same_arm_statistics":True,"same_allocation":True,"same_noise":True})


def claim_allocation():
    """Both queues may offer the same probe. Only one allocation may evaluate either arm."""
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        raise RuntimeError("A scheduled GPU allocation is required")
    marker = Path("probe_allocation.lock")
    try:
        with marker.open("x", encoding="utf8") as stream:
            stream.write(job + "\n")
        print(f"Selected Slurm allocation {job} on {socket.gethostname()}", flush=True)
        return True
    except FileExistsError:
        return marker.read_text().strip() == job


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--compare",type=Path)
    args=parser.parse_args()
    if not claim_allocation():
        print("Another allocation owns this pair; exiting before model or data loading.")
        raise SystemExit(0)
    if args.compare is not None:
        compare(args.compare)
    else:
        run(args.config,args.output)

