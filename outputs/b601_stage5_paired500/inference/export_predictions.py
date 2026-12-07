"""Export paired 2/10-step frozen checkpoint predictions for the preregistered B601 windows."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from accelerate import init_empty_weights
from safetensors import safe_open

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_train_eval_datasets
from lerobot.policies import make_pre_post_processors
from lerobot.policies.pi0.modeling_pi0 import PI0Policy
from lerobot.processor.relative_action_processor import AbsoluteActionsProcessorStep, RelativeActionsProcessorStep
from lerobot.scripts.lerobot_train import _preprocess_dataset_batch
from lerobot.utils.collate import lerobot_collate_fn


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def load_paired_noise(protocol_path):
    """Load the exact preregistered values instead of re-sampling host-dependent normal noise."""
    protocol = _json(protocol_path)
    path = protocol_path.parent / protocol["noise_artifact"]
    assert protocol["noise_seed"] == 417 and protocol["noise_shape"] == [1,50,32]
    assert _digest(path) == protocol["noise_artifact_sha256"]
    array = np.load(path, allow_pickle=False)
    assert array.dtype == np.dtype("<f4") and array.shape == (1,50,32) and array.flags.c_contiguous
    digest = hashlib.sha256(array.tobytes()).hexdigest()
    assert digest == protocol["noise_float32_cpu_bytes_sha256"] == "15e5c337d63e605f7d85c46ae24b09082cf73fff80639343fb5bbd4843764fcb"
    return torch.from_numpy(array), digest


def _load_policy(folder, cfg):
    """Restore *native saved* state names, including aliases explicitly recorded by safetensors."""
    device = cfg.device
    cfg.device = None
    try:
        with init_empty_weights(include_buffers=False):
            policy = PI0Policy(cfg)
    finally:
        cfg.device = device
    with safe_open(str(folder / "model.safetensors"), framework="pt", device="cpu") as store:
        values = {name: store.get_tensor(name) for name in store.keys()}
        aliases = store.metadata() or {}
        for name in policy.state_dict():
            if name not in values and aliases.get(name) in values:
                values[name] = values[aliases[name]]
        expected = policy.state_dict()
        if set(expected) != set(values):
            raise RuntimeError(f"Checkpoint keys mismatch: missing={set(expected)-set(values)}, extra={set(values)-set(expected)}")
        for name, target in expected.items():
            if target.shape != values[name].shape or target.dtype != values[name].dtype:
                raise ValueError(f"Checkpoint shape or dtype mismatch at {name}")
        policy.load_state_dict(values, strict=True, assign=True)
        policy.to(device).eval()
        # Assignment above covers every tensor. Confirm representative learned blocks after the CPU→GPU move.
        for name in (
            "model.action_out_proj.weight", "model.state_proj.weight",
            "model.paligemma_with_expert.gemma_expert.model.layers.0.self_attn.q_proj.weight",
        ):
            actual = policy.get_parameter(name).detach().cpu()
            if not torch.equal(actual, values[name].to(actual.dtype)):
                raise RuntimeError(f"Loaded GPU values differ from saved checkpoint: {name}")
    assert not any(p.is_meta for p in policy.parameters())
    return policy


def _run(args):
    start = time.monotonic()
    folder = args.checkpoint.resolve(strict=True)
    width = {"A6": 6, "A7": 7}[args.arm]
    if folder.parent.name != f"{args.update:06d}" or folder.name != "pretrained_model":
        raise ValueError("Expected the requested numbered native checkpoint's pretrained_model directory")
    protocol = _json(args.protocol)
    assert args.update in protocol["actual_optimizer_updates"] and protocol["denoising_steps"] == [2, 10]
    assert protocol["noise_shape"] == [1, 50, 32] and protocol["noise_seed"] == 417
    noise, digest = load_paired_noise(args.protocol)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    tracked = [folder / name for name in ("config.json", "train_config.json", "policy_preprocessor.json", "policy_postprocessor.json", "model.safetensors")]
    tracked.extend(sorted(folder.glob("policy_*processor*.safetensors")))
    identity = {"arm":args.arm, "update":args.update, "protocol_sha256":_digest(args.protocol),
                "exporter_sha256":_digest(Path(__file__)), "checkpoint_files":{x.name:_digest(x) for x in tracked}}
    receipt_path = out / "receipt.json"
    if receipt_path.exists():
        prior = _json(receipt_path)
        if not prior.get("passed") or prior["identity"] != identity:
            raise RuntimeError(f"Existing receipt has another identity: {receipt_path}")
        for path, sha in prior["packages"].items():
            assert _digest(out / path) == sha
        print("Verified complete prior export", receipt_path, flush=True)
        return
    identity_sha = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cfg = TrainPipelineConfig.from_pretrained(folder / "train_config.json", cli_args=[])
    policy_cfg = PreTrainedConfig.from_pretrained(folder, local_files_only=True)
    names = policy_cfg.action_feature_names
    assert policy_cfg.max_action_dim == 32 and policy_cfg.chunk_size == 50 and len(names) == width
    assert policy_cfg.require_pretrained_weights and policy_cfg.strict_input_features and policy_cfg.device == "cuda"
    assert cfg.dataset.teacher_action_view == f"arm{width}"
    train, dev = make_train_eval_datasets(cfg)
    assert set(train.run_uids).isdisjoint(dev.run_uids)
    assert set(dev.run_uids) == set(protocol["held_out_run_uids"])
    assert set(train.run_uids) | set(dev.run_uids) == set(protocol["starts_by_run"])
    policy = _load_policy(folder, policy_cfg)
    pre, post = make_pre_post_processors(policy_cfg=policy_cfg, pretrained_path=str(folder))
    rel = next(x for x in pre.steps if isinstance(x, RelativeActionsProcessorStep))
    abs_step = next(x for x in post.steps if isinstance(x, AbsoluteActionsProcessorStep))
    mask = [True] * 6 + ([False] if width == 7 else [])
    assert rel.enabled and abs_step.enabled and abs_step.relative_step is rel and rel._build_mask(width) == mask
    noise = noise.cuda()
    legal = set(policy_cfg.input_features) | {"observation.language.tokens", "observation.language.attention_mask"}
    packages = {}
    elapsed = {}
    ncalls = {2:0,10:0}
    max_roundtrip = 0.0
    for split, dataset in (("train",train),("dev",dev)):
        for j, uid in enumerate(dataset.run_uids):
            frames = np.asarray(protocol["starts_by_run"][uid],dtype=np.int64)
            grid = dataset.starts[j][(dataset.starts[j] % 50) == 0]
            required = grid if split == "dev" else grid[np.rint(np.linspace(0,len(grid)-1,8)).astype(int)]
            np.testing.assert_array_equal(frames,required)
            indices = np.searchsorted(dataset.starts[j],frames) + (dataset.ends[j-1] if j else 0)
            assert [dataset.window_id(int(i)) for i in indices] == [(uid, int(f)) for f in frames]
            path = out / f"{split}_{uid}.npz"
            if path.exists():
                with np.load(path,allow_pickle=False) as saved:
                    np.testing.assert_array_equal(saved["frame"],frames)
                    assert str(saved["identity_sha256"]) == identity_sha
                    assert all(saved[f"pred_{n}"].shape == (len(frames),50,width) and np.isfinite(saved[f"pred_{n}"]).all() for n in (2,10))
                    max_roundtrip = max(max_roundtrip,float(saved["max_roundtrip_deg"]))
                packages[path.name] = _digest(path)
                continue
            clock = time.monotonic()
            collected = {k:[] for k in ("target","anchor","pred_2","pred_10")}
            run_roundtrip = 0.0
            for offset in range(0,len(indices),args.batch_size):
                samples = [dataset[int(i)] for i in indices[offset:offset+args.batch_size]]
                raw = lerobot_collate_fn(samples)
                assert set(raw) == {"observation.images.front","observation.images.wrist","observation.state","task","action"}
                collected["target"].append(raw["action"].numpy())
                collected["anchor"].append(raw["observation.state"].numpy())
                # Reuse this checkpoint's saved normalizer and its paired relative conversion.
                check = _preprocess_dataset_batch(dict(raw),dataset.meta.camera_keys,cfg.rename_map,pre)
                error = (post(check["action"]).cpu()-raw["action"]).abs().max().item()
                assert error <= 1e-4, error
                run_roundtrip = max(run_roundtrip,error)
                obs = _preprocess_dataset_batch({k:v for k,v in raw.items() if k!="action"},dataset.meta.camera_keys,cfg.rename_map,pre)
                assert set(obs) == legal
                n = len(samples)
                paired_noise = noise.expand(n,-1,-1).contiguous()
                for steps in (2,10):
                    pred = policy.predict_action_chunk(obs,noise=paired_noise.clone(),num_steps=steps)
                    decoded = post(pred).detach().float().cpu()
                    assert decoded.shape == (n,50,width) and torch.isfinite(decoded).all()
                    collected[f"pred_{steps}"].append(decoded.numpy())
                    ncalls[steps] += 1
            arrays = {key:np.concatenate(parts) for key,parts in collected.items()}
            temp = path.with_suffix(".tmp")
            with temp.open("wb") as stream:
                np.savez_compressed(stream,**arrays,frame=frames,valid=np.ones((len(frames),50),dtype=bool),
                                    uid=uid,split=split,identity_sha256=identity_sha,noise_sha=digest,max_roundtrip_deg=run_roundtrip)
            os.replace(temp,path)
            packages[path.name] = _digest(path)
            elapsed[uid] = time.monotonic()-clock
            max_roundtrip = max(max_roundtrip,run_roundtrip)
            print(args.arm,args.update,split,uid,len(frames),"ready",round(elapsed[uid],2),flush=True)
    assert len(packages)==10
    _write_json(receipt_path,{"passed":True,"identity":identity,"checkpoint":str(folder),"noise_sha256":digest,
        "batch_size":args.batch_size,"max_roundtrip_deg":max_roundtrip,"packages":packages,"elapsed_by_new_run_s":elapsed,
        "inference_calls_this_invocation":ncalls,"elapsed_s":time.monotonic()-start,"grad_enabled":torch.is_grad_enabled(),
        "optimizer_updates":0,"job":os.environ.get("SLURM_JOB_ID"),"gpu":torch.cuda.get_device_name(0)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--protocol",type=Path,required=True)
    parser.add_argument("--arm",choices=["A6","A7"],required=True)
    parser.add_argument("--update",type=int,choices=[300,500],required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--batch-size",type=int,default=4)
    parsed = parser.parse_args()
    if parsed.batch_size < 1:
        parser.error("--batch-size must be positive")
    with torch.inference_mode():
        _run(parsed)
