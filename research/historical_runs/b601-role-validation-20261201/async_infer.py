"""Materialize only synchronous-cache misses at the virtual asynchronous request origins, with frozen A weights."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from comparison import (
    HELD,
    OUT,
    PROCESSORS,
    apply_tensors,
    load_base,
    setup,
    tensor_hash,
)
from evaluate import observed_inputs
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.collate import lerobot_collate_fn
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent


@torch.inference_mode()
def run(uid8, project=False):
    prefix = "async_project" if project else "async"
    origin_file = HERE / f"{prefix}_origins.json"
    origins = json.loads(origin_file.read_text())[uid8]
    uid = next(s for s in HELD if s.startswith(uid8))
    top, _, held, pre = setup()
    _, post = make_pre_post_processors(top.policy, pretrained_path=PROCESSORS)
    policy = load_base(top.policy).eval()
    weights = load_file(OUT / "new_heads.safetensors")
    sig = tensor_hash(weights)
    assert sig == json.loads((OUT / "new_train.json").read_text())["final_parameter_sha"]
    apply_tensors(policy, weights)
    noise = torch.randn(1, 50, top.policy.max_action_dim, generator=torch.Generator().manual_seed(417)).cuda()
    part = held.run_uids.index(uid)
    offset = held.ends[part - 1] if part else 0
    with np.load(OUT / f"mode_{uid8}.npz") as old:
        mode = old["probabilities"][1]
    with np.load(OUT.parent / "b601-execution-replay-20261201" / f"joint_{uid8}.npz") as old:
        deg = old["current"]
    data = {}
    maxp = 0.0
    maxq = 0.0
    reference_checks = 0
    for frame in origins:
        if frame % 50 == 0 and frame + 50 <= len(deg):
            data[f"{uid8}_{frame}"] = deg[frame : frame + 50]
    missing = sorted((set(origins) - {int(s.split("_")[1]) for s in data}) | {0, 350})
    for j in range(0, len(missing), 4):
        fs = missing[j : j + 4]
        raw = lerobot_collate_fn([held[offset + f] for f in fs])
        assert raw["frame_index"].tolist() == fs
        action, score = policy.predict_action_and_mode_chunk(
            observed_inputs(raw, pre), num_steps=10, noise=noise.expand(len(fs), -1, -1).contiguous().clone()
        )
        goals = post(action).detach().cpu().numpy()
        p = score.detach().cpu().numpy()
        assert goals.shape == (len(fs), 50, 7) and p.shape == (len(fs), 50) and np.isfinite(goals).all()
        for f, q, probs in zip(fs, goals, p, strict=True):
            delta = float(abs(probs - mode[f]).max())
            assert delta < 5e-5
            maxp = max(maxp, delta)
            if f % 50 == 0 and f + 50 <= len(deg):
                error = float(abs(deg[f : f + 50] - q).max())
                assert error < 0.002
                maxq = max(maxq, error)
                reference_checks += 1
            if f in origins:
                data.setdefault(f"{uid8}_{f}", q)
    assert len(data) == len(origins) and reference_checks >= 2
    dest = HERE / f"{prefix}_policy_{uid8}.npz"
    np.savez_compressed(dest, **data)
    meta = {
        "uid": uid,
        "signature": sig,
        "seed": 417,
        "steps": 10,
        "origins": len(origins),
        "completed_frames": len(missing),
        "archive_mode_max": maxp,
        "physical_anchor_checks": reference_checks,
        "archive_degrees_max": maxq,
        "job": os.environ.get("SLURM_JOB_ID"),
        "device": torch.cuda.get_device_name(),
        "schedule_sha256": hashlib.sha256(origin_file.read_bytes()).hexdigest(),
    }
    print(meta, flush=True)
    dest.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("uid8", choices=[u[:8] for u in HELD])
    parser.add_argument("--project", action="store_true")
    args = parser.parse_args()
    run(args.uid8, args.project)
