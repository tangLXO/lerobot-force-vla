"""Isolated, run-scoped observation and diagnostic sampling around the native LeRobot trainer."""
import hashlib
import json
import os
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from safetensors.torch import save_file
from lerobot.datasets.sampler import EpisodeAwareSampler
from lerobot.utils.collate import lerobot_collate_fn
from lerobot.utils.random_utils import serialize_rng_state
from score_b601_arm_plan import fk, load_end_chain, orientation_error_deg


HERE=Path(os.environ["STAGE6_RUN"]).resolve()
FILES=HERE/"train"
MODE=os.environ["STAGE6_MODE"]
SPEC=json.loads((FILES/"fit_protocol.json").read_text())
ACTIVE=None
PLAN=None


def write(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def tensor_sha(t):
    h=hashlib.sha256()
    for piece in t.detach().reshape(-1).split(2**22):
        h.update(memoryview(piece.cpu().contiguous().view(torch.uint8).numpy()))
    return h.hexdigest()


def digest(v): return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def read_index(view,uid,frame):
    p=view.run_uids.index(uid)
    j=int(np.searchsorted(view.starts[p],frame))
    idx=(view.ends[p-1] if p else 0)+j
    if view.window_id(idx)!=(uid,frame): raise ValueError(f"Window missing: {uid} {frame}")
    return idx


def fit_loader(cfg,train,dev,step,original):
    global PLAN
    if MODE=="extend": return original()
    ids=[read_index(train,uid,frame) for uid,frame in SPEC[MODE]]
    rng=np.random.default_rng(417)
    selected=[]
    while len(selected)<2*cfg.steps:
        selected.extend(rng.permutation(ids).tolist())
    PLAN=selected[:2*cfg.steps]
    batches=np.asarray(PLAN[2*step:]).reshape(-1,2).tolist()
    loader=DataLoader(train,batch_sampler=batches,num_workers=0,collate_fn=lerobot_collate_fn,
                      generator=torch.Generator().manual_seed(417))
    return loader,None


def on_read(view,i):
    if ACTIVE is not None and ACTIVE.watch and view is ACTIVE.train: ACTIVE.fifo.append(view.window_id(i))


def setup(cfg,train,dev,policy,optim,sched,budget,pre,post,step):
    global ACTIVE
    ACTIVE=Diagnostics(cfg,train,dev,policy,optim,sched,budget,pre,post,step)
    if MODE!="extend": ACTIVE.at(0)
    return ACTIVE


class Diagnostics:
    def __init__(self,cfg,train,dev,policy,optim,sched,budget,pre,post,step):
        self.start=time.monotonic()
        self.cfg,self.train,self.dev,self.p,self.pre,self.post=cfg,train,dev,policy,pre,post
        self.opt=getattr(optim,"optimizer",optim)
        self.sc=getattr(sched,"scheduler",sched)
        self.budget=budget
        self.watch=True
        self.fifo=deque()
        self.dir=Path(cfg.output_dir)/"diagnostics"
        self.dir.mkdir(parents=True,exist_ok=True)
        self.trace=self.dir/f"training_from_{step}.jsonl"
        if self.trace.exists(): raise RuntimeError("This training segment already has actual exposure")
        self.names={id(p):n for n,p in self.p.named_parameters()}
        self.chain=load_end_chain(FILES/"B601-DM.urdf")
        self.scale=np.array(SPEC["shape_scale_deg"])
        self.noises=torch.from_numpy(np.load(FILES/"fit_noise.npy")).to(cfg.policy.device)
        self.nupdates=step
        self.opt.register_step_post_hook(self.updated)
        self.scores={}
        assert cfg.dataset.teacher_action_view=="arm6" and cfg.batch_size==2 and cfg.seed==417
        assert cfg.accelerator.gradient_accumulation.steps==1 and "H100" in torch.cuda.get_device_name(0)
        assert cfg.num_workers==0 and cfg.parallelism.dp_world_size==1
        assert np.allclose(train.meta.stats["action"]["std"],np.array([3.70259364,10.29131723,6.70097043,8.15832777,3.92161915,4.09096841]),rtol=2e-6)
        self.initial_hash=self.hash_model()
        self.step_origin=step
        if MODE=="extend":
            assert step==500 and cfg.steps==2000 and self.sc.last_epoch==500
            self.comparison=json.loads((FILES/"previous500_metrics.json").read_text())
            parent=json.loads((FILES/"A6_saved_500.json").read_text())
            observed_adam={}
            for parameter,state in self.opt.state.items():
                observed_adam[self.names[id(parameter)]]={k:[str(v.dtype),list(v.shape),tensor_sha(v)] if torch.is_tensor(v) else v for k,v in state.items()}
            assert digest(self.initial_hash)==parent["parameter_sha"] and digest(observed_adam)==parent["adam_sha"]
            assert vars(budget)==parent["budget"] and [g["lr"] for g in self.opt.param_groups]==parent["lr"]
            assert {k:tensor_sha(v) for k,v in serialize_rng_state().items()}==parent["rng"]
            # The old 500-step schedule is complete. Preserve the current LR and all moments.
            # Replacing only future multipliers avoids applying a 2,000-step cosine to update 501.
            self.sc.lr_lambdas=[lambda _,x=2.5e-6/lr:x for lr in self.sc.base_lrs]
            self.seq=[train.window_id(i) for i in EpisodeAwareSampler(train.meta.episodes["dataset_from_index"],train.meta.episodes["dataset_to_index"],episode_indices_to_use=train.episodes,shuffle=True,seed=417)][:4000]
            assert [list(x) for x in self.seq[1000:1002]]==parent["next_windows"]
        else:
            assert step==0 and cfg.steps==1000
            assert digest(self.initial_hash)=="dde2db005c840bcf686a9569902babfced0efe41e6c7c011105b41dcbf2ca9b0"
            self.seq=[train.window_id(i) for i in PLAN]
        write(self.dir/"initial.json",{"mode":MODE,"step":step,"initial_parameter_sha":digest(self.initial_hash),"real_old_updates":self.budget.optimizer_updates,"prior_lr":[g["lr"] for g in self.opt.param_groups],"prior_scheduler_step":self.sc.last_epoch,"uniform_sampler":MODE=="extend","stage5_state_restored":MODE=="extend","next_two_windows":self.seq[step*2:step*2+2]})

    def hash_model(self):
        return {n:tensor_sha(p) for n,p in self.p.named_parameters()}

    def updated(self,*_):
        self.nupdates+=1

    def record(self,step,metrics,parts):
        assert self.nupdates==self.sc.last_epoch==self.budget.optimizer_updates==step
        batch=[self.fifo.popleft(),self.fifo.popleft()]
        assert batch==self.seq[2*step-2:2*step]
        if MODE=="extend": assert all(abs(g["lr"]-2.5e-6)<1e-15 for g in self.opt.param_groups)
        with self.trace.open("a") as stream:
            stream.write(json.dumps({"step":step,"windows":batch,"loss":metrics.loss.val,"per_axis_flow_loss":parts["loss_per_dim"],"gradient_norm":metrics.grad_norm.val,"lr":metrics.lr.val},allow_nan=False)+"\n")
        gates=[1000,2000] if MODE=="extend" else [100,300,500,1000]
        if step not in gates:return False
        return self.at(step)

    def delta(self,step):
        names={self.names[id(p)] for p in self.opt.state}
        tensors={n:p.detach().cpu().contiguous() for n,p in self.p.named_parameters() if n in names}
        assert tensors and all(self.p.get_parameter(n).requires_grad for n in tensors)
        file=self.dir/f"trainable_{step:06d}.safetensors"
        save_file(tensors,str(file),metadata={"mode":MODE,"step":str(step),"base_fp":digest(self.initial_hash)})
        del tensors
        with file.open("rb") as stream: checksum=hashlib.file_digest(stream,"sha256").hexdigest()
        return {"file":file.name,"sha256":checksum,"tensor_count":len(names),"base_parameter_sha":digest(self.initial_hash)}

    @torch.no_grad()
    def preds(self,view,items,noise,denoise):
        from lerobot.scripts.lerobot_train import _preprocess_dataset_batch

        raw=lerobot_collate_fn([view[read_index(view,*item)] for item in items])
        target=raw.pop("action").cpu().numpy().copy()
        state=raw["observation.state"].cpu().numpy().copy()
        obs=_preprocess_dataset_batch(dict(raw),view.meta.camera_keys,self.cfg.rename_map,self.pre)
        assert set(obs)==set(self.p.config.input_features)|{"observation.language.tokens","observation.language.attention_mask"}
        result={}
        for n in denoise:
            pred=self.p.predict_action_chunk(obs,noise=noise.expand(len(items),-1,-1).contiguous().clone(),num_steps=n)
            result[n]=self.post(pred).float().cpu().numpy().copy()
            assert result[n].shape==target.shape and np.isfinite(result[n]).all()
        return target,state,result

    def fit_metrics(self,p,t,source):
        g=t-t[:1]; d=p-p[:1]
        denom=np.sum(abs(g[:,:3]/self.scale))
        assert denom>0
        active=abs(g[:,:3])>0.5
        xyz,rot=fk(p,self.chain);truth,tr=fk(t,self.chain);origin,_=fk(source,self.chain)
        return dict(mae=float(abs(p-t).mean()),hold_mae=float(abs(source[:6]-t).mean()),
            amplitude=float(np.sum(abs(d[:,:3]/self.scale))/denom),shape=float(np.sum(abs((d[:,:3]-g[:,:3])/self.scale))/denom),
            direction=float((np.sign(d[:,:3][active])==np.sign(g[:,:3][active])).mean()),
            fk_mm=float(np.linalg.norm(xyz-truth,axis=-1).mean()*1000),hold_fk_mm=float(np.linalg.norm(origin-truth,axis=-1).mean()*1000),
            orientation_deg=float(orientation_error_deg(rot,tr).mean()))

    def fit_eval(self,step,out):
        items=SPEC[MODE]; results=[]; arrays=[]
        for noise in self.noises:
            target,state,plans=self.preds(self.train,items,noise.unsqueeze(0),[10])
            arrays.append(plans[10]);results.append([self.fit_metrics(p,t,s) for p,t,s in zip(plans[10],target,state,strict=True)])
        scores=[]
        for ix,item in enumerate(items):
            vals={k:float(np.median([r[ix][k] for r in results])) for k in results[0][ix]}
            passed=vals["mae"]<vals["hold_mae"] and .7<=vals["amplitude"]<=1.3 and vals["shape"]<=.5 and vals["direction"]>=.75 and vals["fk_mm"]<vals["hold_fk_mm"]
            scores.append(dict(window=item,passed=passed,**vals))
        np.savez_compressed(out/"fit.npz",uids=[x[0] for x in items],frames=[x[1] for x in items],target=target,anchor=state,pred_10=np.stack(arrays))
        return {"by_noise_window":results,"by_window":scores,"passed":bool(scores[0]["passed"] and sum(v["passed"] for v in scores)>=(1 if MODE=="single" else 5))}

    def extend_eval(self,step,out):
        protocol=json.loads((FILES/"paired_protocol.json").read_text())
        z=torch.from_numpy(np.load(FILES/"paired_noise.npy")).to(self.cfg.policy.device)
        dev_metrics={}
        for view,split in [(self.train,"train"),(self.dev,"dev")]:
            for uid in view.run_uids:
                frames=protocol["starts_by_run"][uid]
                all_t=[];all_s=[];all_p={2:[],10:[]}
                for offset in range(0,len(frames),4):
                    items=[(uid,t) for t in frames[offset:offset+4]]
                    t,s,ps=self.preds(view,items,z,[2,10]);all_t.extend(t);all_s.extend(s)
                    for n in (2,10):all_p[n].extend(ps[n])
                t=np.asarray(all_t);s=np.asarray(all_s);p=np.asarray(all_p[10])
                np.savez_compressed(out/f"{split}_{uid}.npz",frame=frames,uid=uid,split=split,target=t,anchor=s,
                                    valid=np.ones(t.shape[:2],bool),pred_2=all_p[2],pred_10=p)
                if split!="dev":continue
                mask=np.isin(frames,protocol["runs"][uid]["high_motion_origins"])
                dx=(p-p[:,:1])[:,:,:3]/self.scale;gt=(t-t[:,:1])[:,:,:3]/self.scale
                dev_metrics[uid]={"mae":float(abs(t-p).mean()),"amplitude":float(abs(dx[mask]).sum()/abs(gt[mask]).sum()),"shape":float(abs(dx-gt).sum()/abs(gt).sum())}
        stop=all(v["mae"]<self.comparison[k]["mae"] and v["amplitude"]<self.comparison[k]["amplitude"] for k,v in dev_metrics.items())
        return {"dev":dev_metrics,"reference_500":self.comparison,"prespecified_mae_down_amp_down":bool(stop),"stop":bool(stop or step==2000)}

    def at(self,step):
        self.watch=False
        out=self.dir/f"step_{step:06d}";out.mkdir(exist_ok=True)
        previous={k:tensor_sha(v) for k,v in serialize_rng_state().items()}
        self.p.eval()
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            result=self.extend_eval(step,out) if MODE=="extend" else self.fit_eval(step,out)
        self.p.train()
        assert previous=={k:tensor_sha(v) for k,v in serialize_rng_state().items()}
        self.watch=True
        if step in (300,500,1000,2000): result["delta"]=self.delta(step)
        stop=result["stop"] if MODE=="extend" else step==1000 or (step==500 and result["passed"])
        result.update(step=step,actual_updates=self.nupdates,scheduler_position=self.sc.last_epoch,
                      cumulative_windows=self.budget.samples_seen,elapsed_s=time.monotonic()-self.start,stop=stop,mode=MODE)
        write(out/"score.json",result)
        if stop:write(self.dir/"final.json",result)
        return stop

