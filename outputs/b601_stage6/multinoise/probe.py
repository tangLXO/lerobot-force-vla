"""Run fixed-noise checks using the previous trial's strict loader, processor and evaluation windows."""
import argparse
import gc
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path.cwd()
PRIOR = Path.home() / "work/force-vla/runs/b601-stage5-paired500-20261202"
sys.path.insert(0, str(PRIOR / "inference"))
from export_predictions import (PreTrainedConfig, TrainPipelineConfig, _digest, _load_policy,
                                _preprocess_dataset_batch, lerobot_collate_fn, make_pre_post_processors,
                                make_train_eval_datasets)
SEEDS = (101,729,2027)


def noise_bank(create):
    f = ROOT/"multinoise/noise_bank.npz"
    if create:
        if f.exists():
            raise FileExistsError(f)
        arrays = {str(seed): torch.randn(1,50,32,generator=torch.Generator().manual_seed(seed)).numpy()
                  for seed in SEEDS}
        arrays["417"] = np.load(PRIOR/"inference/paired_noise_seed417_linux.npy")
        np.savez(f, **arrays)
        hashes = {k: hashlib.sha256(v.tobytes()).hexdigest() for k,v in arrays.items()}
        (ROOT/"multinoise/noise_bank.json").write_text(json.dumps(hashes, indent=2)+"\n")
        return
    hashes = json.loads((ROOT/"multinoise/noise_bank.json").read_text())
    with np.load(f, allow_pickle=False) as z:
        assert set(z.files) == set(map(str, (*SEEDS,417)))
        bank = {int(k):z[k] for k in z.files}
    for k,v in bank.items():
        assert v.shape==(1,50,32) and v.dtype==np.float32 and hashlib.sha256(v.tobytes()).hexdigest()==hashes[str(k)]
    assert hashes["417"]=="15e5c337d63e605f7d85c46ae24b09082cf73fff80639343fb5bbd4843764fcb"
    return {k:torch.from_numpy(v).cuda() for k,v in bank.items()}


def run(group, update, bank):
    prior_protocol=json.loads((PRIOR/"protocol.json").read_text())
    previous=PRIOR/"predictions"/group/f"step_{update:06d}"
    prior_receipt=json.loads((previous/"receipt.json").read_text())
    folder=PRIOR/"training"/group/"checkpoints"/f"{update:06d}"/"pretrained_model"
    assert prior_receipt["passed"] and _digest(folder/"model.safetensors")==prior_receipt["identity"]["checkpoint_files"]["model.safetensors"]
    cfg=TrainPipelineConfig.from_pretrained(folder/"train_config.json",cli_args=[])
    policy_cfg=PreTrainedConfig.from_pretrained(folder,local_files_only=True)
    train,dev=make_train_eval_datasets(cfg)
    policy=_load_policy(folder,policy_cfg)
    pre,post=make_pre_post_processors(policy_cfg=policy_cfg,pretrained_path=str(folder))
    out=ROOT/"multinoise"/group/f"step_{update:06d}"
    out.mkdir(parents=True,exist_ok=True)
    receipt={"arm":group, "updates":update, "seeds":SEEDS,
             "job":os.environ["SLURM_JOB_ID"],"device":torch.cuda.get_device_name(),
             "weight_sha256":prior_receipt["identity"]["checkpoint_files"]["model.safetensors"],
             "bank_sha256":_digest(ROOT/"multinoise/noise_bank.npz"),"packages":{}, "anchor_checks_deg":{}}
    assert "H100" in receipt["device"]
    for split,ds in (("dev",dev),("train",train)):
        for j,uid in enumerate(ds.run_uids):
            filename=f"{split}_{uid}.npz"
            assert _digest(previous/filename)==prior_receipt["packages"][filename]
            with np.load(previous/filename,allow_pickle=False) as z:
                frames=z["frame"]
                target=z["target"]
                anchor=z["anchor"]
                valid=z["valid"]
                reference={n:z[f"pred_{n}"] for n in (2,10)}
            assert np.array_equal(frames,prior_protocol["starts_by_run"][uid])
            start=(ds.ends[j-1] if j else 0)
            indices=(start+np.searchsorted(ds.starts[j],frames)).tolist()
            preds={n:[[] for _ in SEEDS] for n in (2,10)}
            checks=[]
            for i in range(0,len(indices),4):
                rows=[ds[k] for k in indices[i:i+4]]
                raw=lerobot_collate_fn(rows)
                np.testing.assert_array_equal(raw["observation.state"].numpy(),anchor[i:i+len(rows)])
                np.testing.assert_array_equal(raw["action"].numpy(),target[i:i+len(rows)])
                obs=_preprocess_dataset_batch({k:v for k,v in raw.items() if k!="action"},ds.meta.camera_keys,cfg.rename_map,pre)
                for si,seed in enumerate((*SEEDS,417)):
                    if seed==417 and i!=0:
                        continue
                    for n in (2,10):
                        generated=policy.predict_action_chunk(obs,noise=bank[seed].expand(len(rows),-1,-1).contiguous().clone(),num_steps=n)
                        values=post(generated).detach().float().cpu().numpy()
                        assert np.isfinite(values).all()
                        if seed==417:
                            err=float(np.max(np.abs(values-reference[n][i:i+len(rows)])))
                            assert err<=1e-3, (uid,n,err)
                            checks.append(err)
                        else:
                            preds[n][si].append(values)
            temp=out/(filename+".tmp")
            with temp.open("wb") as stream:
                np.savez_compressed(stream,frame=frames,anchor=anchor,target=target,valid=valid,uid=uid,split=split,
                                    seeds=SEEDS,**{f"pred_{n}":np.stack([np.concatenate(x) for x in preds[n]]) for n in (2,10)})
            os.replace(temp,out/filename)
            receipt["packages"][filename]=_digest(out/filename)
            receipt["anchor_checks_deg"][uid]=max(checks)
            print(group,update,uid,len(frames),max(checks),flush=True)
    receipt["passed"]=True
    (out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--initialize-bank",action="store_true")
    args=parser.parse_args()
    if args.initialize_bank:
        noise_bank(True)
    else:
        bank=noise_bank(False)
        with torch.inference_mode():
            for update in (300,500):
                for arm in ("A6","A7"):
                    dest=ROOT/"multinoise"/arm/f"step_{update:06d}"/"receipt.json"
                    if dest.exists() and json.loads(dest.read_text())["passed"]:
                        continue
                    run(arm,update,bank)
                    gc.collect()
                    torch.cuda.empty_cache()

