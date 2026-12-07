"""CPU audit of the recorded B601 π0 action path, with a Teacher-valued oracle at the action expert."""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1]
DATA = RUNS.parent / "data/b601_demos"
REF = RUNS / "pi0-b601-release-sampling-20261201"
QUEUE = RUNS / "b601-execution-replay-20261201"
PRIOR = HERE / "server/pi0-b601-tactile-20261127-7a21"
P = PRIOR / "training-v2/checkpoints/000016/pretrained_model"
INDEX = HERE / "server/teacher_pilot_index.json"
HELD = ["7816e7b8-4bfe-4650-ac69-aa9c9383cb0c", "9d6d8602-f8c4-4377-bbde-326fb7bc955a"]
RENAME = {"observation.images.front": "observation.images.base_0_rgb", "observation.images.wrist": "observation.images.left_wrist_0_rgb"}
sys.path.insert(0, str(PRIOR / "source/src"))
os.environ["HF_HUB_OFFLINE"] = os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.dont_write_bytecode = True

import numpy as np
import pyarrow.parquet as pq
import torch
from lerobot.configs.default import DatasetConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_train_eval_datasets
from lerobot.policies.common.flow_matching import euler_integrate
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi0.modeling_pi0 import PI0Policy, PI0Pytorch
from lerobot.scripts.lerobot_train import _preprocess_dataset_batch
from lerobot.utils.collate import lerobot_collate_fn
from safetensors.torch import load_file


def getjson(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_hash(params):
    h = hashlib.sha256()
    for name, value in sorted(params.items()):
        h.update(name.encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def save_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class OracleExpert(torch.nn.Module):
    """Provide a known velocity; exercise the original target sign, loss reducer and Euler sampler."""

    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.dummy = torch.nn.Parameter(torch.zeros(()))
        att = SimpleNamespace(q_proj=SimpleNamespace(weight=self.dummy))
        lm = SimpleNamespace(layers=[SimpleNamespace(self_attn=att)])
        self.paligemma_with_expert = SimpleNamespace(
            paligemma=SimpleNamespace(model=SimpleNamespace(language_model=lm)),
            forward=lambda **kwargs: ((None, kwargs["inputs_embeds"][1]), None),
        )
        self.delta = 0.0
        self.sampler_calls = 0

    def stage(self, target):
        self.target = target
        self.noise = torch.randn(target.shape, generator=torch.Generator().manual_seed(417))

    def sample_noise(self, shape, device):
        assert self.noise.shape == shape
        return self.noise

    def sample_time(self, batch, device):
        return torch.full((batch,), 0.35, device=device)

    def embed_prefix(self, *args):
        return torch.zeros(1, 1, 32), torch.ones(1, 1, dtype=torch.bool), torch.zeros(1, 1)

    def embed_suffix(self, state, xt, time):
        torch.testing.assert_close(xt, self.noise * time[:, None, None] + self.target * (1-time[:, None, None]))
        return xt, torch.ones(1, xt.shape[1], dtype=torch.bool), torch.ones(1, xt.shape[1]), None

    def _apply_checkpoint(self, func, *args):
        return func(*args)

    def mode_head(self, state):
        return torch.zeros((1, 50))

    def action_out_proj(self, hidden):
        return self.noise - self.target + self.delta

    def forward(self, *args):
        return PI0Pytorch.forward(self, *args)

    def sample_actions(self, *args, **kwargs):
        self.sampler_calls += 1
        return euler_integrate(lambda xt, time: self.noise - self.target, self.noise, 10)


def identity_check():
    expected = getjson(REF / "base_and_processors.json")
    verified = {}
    for name, data in expected.items():
        if "/000016/pretrained_model/" in name:
            local = P / name.split("/000016/pretrained_model/")[-1]
            assert local.stat().st_size == data["size"] and hash_file(local) == data["sha256"]
            verified[local.name] = data["sha256"]
    base = {"model." + k: v for k,v in load_file(HERE / "server/base_projections.safetensors").items()}
    trained = load_file(REF / "new_heads.safetensors")
    for name, value in trained.items():
        if name.startswith("model.mode_head."):
            base[name] = torch.zeros_like(value)
    provenance = getjson(REF / "new_train.json")
    assert hash_file(REF / "sampling.csv") == provenance["schedule_sha"]
    assert tensor_hash(base) == provenance["initial_parameter_sha"]
    assert tensor_hash(trained) == provenance["final_parameter_sha"]
    changed = {k:float((trained[k] - base[k]).norm() / base[k].norm()) for k in trained if base[k].norm()>0}
    train_src = PRIOR / "source/src/lerobot"
    infer_src = HERE / "server/pi0-b601-history-learning-20261201/source/src/lerobot"
    source = {}
    for name in ("datasets/teacher_pilot.py","processor/normalize_processor.py","policies/pi0/configuration_pi0.py","policies/pi0/modeling_pi0.py"):
        source[name] = [hash_file(folder / name) for folder in (train_src, infer_src)]
        if "modeling" not in name:
            assert source[name][0] == source[name][1]
    assert source["policies/pi0/modeling_pi0.py"] == [
        "20898e0ed77ae66b9174d47a6e4380a66cc13b7793b23c5a43bd8fb7af1357e9",
        "e2a879a73810e651cbd6b8f5a438274140dbf1d50557d1963a51deb05c396953"]
    for uid in HELD:
        assert getjson(QUEUE / f"joint_{uid[:8]}.json")["models"]["current"]["signature"] == tensor_hash(trained)
    return {"processors":verified, "source_hashes":source, "base_projection_init_sha":tensor_hash(base),
            "trained_head_sha":tensor_hash(trained), "relative_weight_change_l2":changed}


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    report = {"identity":identity_check()}
    cfg = PreTrainedConfig.from_pretrained(P, cli_overrides=["--device=cpu"])
    assert cfg.action_delta_indices == list(range(50)) and not cfg.use_relative_actions
    assert cfg.n_action_steps == cfg.chunk_size == 50 and cfg.num_inference_steps == 10
    names = cfg.action_feature_names
    dc = DatasetConfig("local/b601_demos", root=str(DATA), teacher_pilot_index=str(INDEX), held_out_run_uids=HELD,
                       video_backend="pyav", use_imagenet_stats=False)
    top = TrainPipelineConfig(policy=cfg, dataset=dc, rename_map=RENAME, batch_size=1, steps=512, num_workers=0)
    train, held = make_train_eval_datasets(top)
    assert len(train) == 11450 and len(held) == 2667 and set(train.run_uids).isdisjoint(held.run_uids)
    pre, post = make_pre_post_processors(cfg, pretrained_path=P, preprocessor_overrides={"device_processor":{"device":"cpu"}})
    ps = load_file(next(P.glob("policy_preprocessor_step*.safetensors")))
    qs = load_file(next(P.glob("policy_postprocessor_step*.safetensors")))
    for key in ("observation.state","observation.tactile","action"):
        for measure in ("mean","std"):
            ref = ps[key+"."+measure].float()
            torch.testing.assert_close(ref, torch.as_tensor(train.meta.stats[key][measure]).float())
            if key == "action":
                torch.testing.assert_close(ref, qs[key+"."+measure].float(), atol=0, rtol=0)
    mean, std = ps["action.mean"].float(), ps["action.std"].float()
    report["action_mean_deg"], report["action_std_deg"] = mean.tolist(), std.tolist()
    # Instantiate only the real wrapper. The expert value is deliberately replaced by a known flow.
    shell = PI0Policy.__new__(PI0Policy)
    torch.nn.Module.__init__(shell)
    shell.config = cfg
    shell.model = OracleExpert(cfg)
    entries = {e["run_uid"]:e for e in getjson(INDEX)["episodes"]}
    arrays = {}
    for uid, e in entries.items():
        path = DATA / e["root"]
        assert getjson(path/"meta/info.json")["features"]["action"]["names"] == names
        table = pq.read_table(next((path/"data").rglob("*.parquet")), columns=["action","observation.state"])
        goal = torch.tensor(table["action"].to_pylist(),dtype=torch.float32)
        state = torch.tensor(table["observation.state"].to_pylist(),dtype=torch.float32)
        directory = path / "teacher" / e["episode_uid"]
        with (directory/"control.jsonl").open(encoding="utf-8") as stream:
            controls = {(c["epoch"],c["tick_id"]): c for c in map(json.loads,stream)}
        with (directory/"frames.jsonl").open(encoding="utf-8") as stream:
            for i,f in enumerate(map(json.loads,stream)):
                c=controls[f["epoch"],f["control_tick_id"]]
                assert i==f["frame_index"] and f["action_valid"] and c["send_status"]=="submitted"
                assert c["run_uid"]==uid and c["decision_anchor_ns"]==f["decision_anchor_ns"]
                assert [c["submitted_action"][j] for j in names]==f["action_deg"]
                assert all(c["action_sources"][j]=="teleop" for j in names[:6])
                assert np.array_equal(np.float32(f["action_deg"]),goal[i].numpy())
                assert np.array_equal(np.float32(f["state_deg"]),state[i].numpy())
        assert i+1==len(goal)
        arrays[uid]=(goal,state)
    report["submitted_frames_all_runs"]=sum(len(v[0]) for v in arrays.values())
    all_train = torch.cat([arrays[uid][0] for uid in train.run_uids])
    report["exact_train_frame_stats_maxdiff_deg"] = {
        "mean":float((mean-all_train.mean(0)).abs().max()),
        "std":float((std-all_train.std(0,unbiased=False)).abs().max())}
    with (REF/"sampling.csv").open(encoding="utf-8") as f:
        draws = [r for r in csv.DictReader(f) if r["arm"]=="new"]
    valid_slots = 0
    full_seen=set()
    for draw in draws:
        uid=draw["run_uid"]; local=int(draw["frame"]); part=train.run_uids.index(uid)
        local_ds=train.parts[part]
        offset=train.ends[part-1] if part else 0
        assert int(draw["global_index"])==offset+local
        reader=local_ds.reader
        ep=entries[uid]["episode_index"]
        idx,pad=reader._get_query_indices(local,ep)
        gt=arrays[uid][0]
        clamp=(torch.arange(50)+local).clamp_max(len(gt)-1)
        labels=reader._query_hf_dataset(idx)["action"]
        assert torch.equal(labels,gt[clamp]) and torch.equal(pad["action_is_pad"],torch.arange(50)+local>=len(gt))
        real=(~pad["action_is_pad"]).sum().item(); valid_slots+=real
        assert real==int(draw["valid_steps"])
        if uid not in full_seen:
            full_seen.add(uid)
            item = train[int(draw["global_index"])]
            assert torch.equal(item["action"],labels) and torch.equal(item["action_is_pad"],pad["action_is_pad"])
    report["schedule"]={"draws":len(draws),"valid_slots":valid_slots,"masked_slots":len(draws)*50-valid_slots,
                        "full_dataset_samples_with_both_cameras":len(full_seen)}
    error=[]; phase_rows=[]; arm_range=[]; loss_probe={}
    for part,uid in enumerate(held.run_uids):
        goal,state=arrays[uid]; n=len(goal); shell.reset(); initial_calls=shell.model.sampler_calls
        offset=held.ends[part-1] if part else 0
        with np.load(QUEUE/f"joint_{uid[:8]}.npz",allow_pickle=False) as npz:
            assert npz["joint_names"].tolist()==names
            origin=npz["source_frame"]; np.testing.assert_array_equal(origin, np.arange(n)//50*50)
            real_pred=torch.from_numpy(npz["current"].copy())
        expected=(real_pred-mean)/std
        assert torch.allclose(post(expected.unsqueeze(0))[0],real_pred,atol=4e-5,rtol=0)
        for t in range(0,n,50):
            item=held[offset+t]
            raw=lerobot_collate_fn([item])
            ids=(torch.arange(50)+t).clamp_max(n-1)
            assert torch.equal(raw["action"][0],goal[ids]) and torch.equal(raw["action_is_pad"][0],t+torch.arange(50)>=n)
            assert torch.equal(raw["observation.state"][0],state[t])
            batch=_preprocess_dataset_batch(raw,list(RENAME),RENAME,pre)
            z=(goal[ids]-mean)/std
            torch.testing.assert_close(batch["action"][0],z,rtol=1e-6,atol=2e-6)
            target=shell.prepare_action(batch)
            torch.testing.assert_close(target[:,:,:7],batch["action"],rtol=0,atol=0)
            assert not target[:,:,7:].count_nonzero()
            shell.model.stage(target)
            if t==0 and not loss_probe:
                # Locate which physical columns actually affect native training loss.
                for j in range(8):
                    delta=torch.zeros_like(target); delta[:,:,j]=1
                    shell.model.delta=delta
                    _,m=shell.forward(batch)
                    observed=m["motion_loss"]; nominal=1/7 if j<7 else 0
                    assert abs(observed-nominal)<1e-6, (j,observed)
                    loss_probe[names[j] if j<7 else "padded_axis_8"]=observed
                shell.model.delta=0.0
            for t0 in range(t,min(t+50,n)):
                obs={k:v for k,v in batch.items() if k.startswith("observation.")}
                value=shell.select_action(obs if t0==t else {})
                degree=post(value)
                error.append((degree[0]-goal[t0]).abs().numpy())
        assert shell.model.sampler_calls-initial_calls==len(range(0,n,50))
        for j,name in enumerate(names[:6]):
            truth=goal[:,j].numpy(); pred=real_pred[:,j].numpy()
            alt=(goal[:,j]-state[origin,j]).numpy()
            pd=(real_pred[:,j]-state[origin,j]).numpy()
            starts=np.arange(0,n,50)
            within=np.concatenate([np.diff(pred[q:min(q+50,n)]) for q in starts])
            arm_range.append({"run":uid[:8],"axis":name,"teacher_min_deg":float(truth.min()),"teacher_max_deg":float(truth.max()),
                              "model_min_deg":float(pred.min()),"model_max_deg":float(pred.max()),"model_std_deg":float(pred.std()),
                              "teacher_std_deg":float(truth.std()),"model_vs_teacher_pearson":float(np.corrcoef(pred,truth)[0,1]),
                              "model_norm_min":float(expected[:,j].min()),"model_norm_max":float(expected[:,j].max()),
                              "model_beyond_1norm_fraction":float((expected[:,j].abs()>1).float().mean()),
                              "mean_within_step_deg":float(np.mean(abs(within)))})
            for name2, lo,hi in ([("lift",480,510),("approach_worst",350,360)] if uid==HELD[0] else [("lift",536,564),("approach_worst",419,429)]):
                active=(np.arange(n)>=lo)&(np.arange(n)<hi)&(np.abs(truth-truth[origin])>.5)&(np.abs(alt)>.5)
                if active.any():
                    ratio=pd[active]/alt[active]
                    phase_rows.append({"run":uid[:8],"phase":name2,"axis":name,"n":int(active.sum()),
                                       "direction_correct":int((np.sign(pd[active])==np.sign(alt[active])).sum()),
                                       "signed_median_ratio":float(np.median(ratio)),
                                       "held_mae_deg":float(np.mean(np.abs(truth[active]-pred[active]))),
                                       "teacher_disp_norm_median":float(np.median(alt[active])/std[j]),
                                       "model_disp_norm_median":float(np.median(pd[active])/std[j])})
    maxerrs=np.stack(error).max(0)
    assert len(error)==len(held) and np.max(maxerrs)<0.0002
    report["held_oracle"]={"actual_queued_frames":len(error),"refills":shell.model.sampler_calls,"max_abs_error_by_axis_deg":maxerrs.tolist(),
                          "max_abs_error_first6_deg":float(maxerrs[:6].max()),"native_loss_per_unit_error":loss_probe}
    save_rows(HERE/"range_by_run_axis.csv",arm_range)
    save_rows(HERE/"signed_lift.csv",phase_rows)
    (HERE/"audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="identity"},indent=2))


if __name__=="__main__":
    run()
