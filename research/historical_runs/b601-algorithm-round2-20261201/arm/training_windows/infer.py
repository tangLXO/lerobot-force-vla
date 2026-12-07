"""Frozen current-force PI0 inference on selected, previously sampled training inputs."""

import hashlib
import json
import os
import socket
import time
from pathlib import Path

import numpy as np
import torch
from comparison import OUT, PROCESSORS, apply_tensors, load_base, setup, tensor_hash
from evaluate import observed_inputs
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.collate import lerobot_collate_fn
from safetensors.torch import load_file

HERE=Path(__file__).resolve().parent


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    device=torch.cuda.get_device_name(0)
    print(device, flush=True)
    assert "V100" in device
    top,train,held,pre=setup()
    policy=load_base(top.policy)
    heads=load_file(OUT/"new_heads.safetensors")
    sig=tensor_hash(heads)
    assert sig=="1fce24be1bb2d0fbe0a0f7e3b0d3fb8b14c611c4d90095c096d39b57b15bce89"
    apply_tensors(policy,heads)
    policy.eval()
    noise=torch.randn(1,50,32,generator=torch.Generator().manual_seed(417)).cuda()
    _,post=make_pre_post_processors(top.policy,pretrained_path=PROCESSORS)
    selection=HERE/"selection.json"
    manifest=json.loads(selection.read_text())
    assert hashlib.sha256((OUT/"sampling.csv").read_bytes()).hexdigest()==manifest["training_sampling_sha256"]
    arrays={}; records=[]
    for e in manifest["entries"]:
        if e["split"]!="train":
            continue
        uid=e["run_uid"]; part=train.run_uids.index(uid); f=e["frame"]
        index=(train.ends[part-1] if part else 0)+f
        raw=lerobot_collate_fn([train[index]])
        assert int(raw["frame_index"][0])==f and not raw["action_is_pad"].any()
        assert train.run_uids[int(raw["episode_index"][0])]==uid and uid not in held.run_uids
        obs=observed_inputs(raw,pre)
        # transition_to_batch always returns an action key, None for observations alone.
        assert obs.get("action") is None and "gripper_hold" not in obs
        before=time.perf_counter()
        z=policy.predict_action_chunk(obs, noise=noise.clone(), num_steps=10)
        y=post(z)[0].detach().cpu().float().numpy()
        assert y.shape==(50,7) and np.isfinite(y).all()
        key=uid[:8]+"_"+str(f)
        arrays["degrees_"+key]=y
        arrays["normalized_"+key]=z[0].detach().cpu().float().numpy()
        arrays["teacher_"+key]=raw["action"][0].numpy()
        arrays["measured_"+key]=raw["observation.state"][0].numpy()
        records.append({"uid":uid,"frame":f,"global_index":index,"wall_s":time.perf_counter()-before})
        print(key,flush=True)
    assert len(records)==16
    np.savez_compressed(HERE/"train_predictions.npz",**arrays)
    trace={"job":os.environ["SLURM_JOB_ID"],"device":device,"node":socket.gethostname(),
           "torch":str(torch.__version__),"num_grad_steps":0,"denoise_steps":10,"seed":417,"head_sha256":sig,
           "selection_sha256":hashlib.sha256(selection.read_bytes()).hexdigest(),"records":records}
    (HERE/"inference.json").write_text(json.dumps(trace,indent=2)+"\n")


if __name__=="__main__":
    main()
