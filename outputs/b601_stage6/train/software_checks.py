"""CPU contract checks on actual selected Teacher windows, reference packets and native sampling."""
import json
import os
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_train_eval_datasets
from lerobot.policies.pi0.configuration_pi0 import PI0Config

from score_b601_arm_plan import load_end_chain


def main():
    local=Path(__file__).resolve().parent
    stage=local.parent
    project=stage.parents[1]
    os.environ["STAGE6_RUN"]=str(stage);os.environ["STAGE6_MODE"]="six"
    import stage6_observer as observer
    p5=project/"outputs/b601_stage5_paired500"
    cfg=TrainPipelineConfig.from_pretrained(p5/"A6_TRAIN_CONFIG.json",cli_args=[])
    cfg.dataset.root=str(Path.home()/"work/force-vla/data/b601_demos")
    import lerobot
    worktree=Path(lerobot.__file__).resolve().parents[2]
    cfg.dataset.teacher_pilot_index=str(worktree/"examples/force_teacher/teacher_pilot_index.json")
    cfg.dataset.teacher_window_manifest=str(project/"outputs/b601_stage5_native/data/windows.csv")
    cfg.steps=1000
    train,dev=make_train_eval_datasets(cfg)
    ac=Accelerator(cpu=True)
    rng=torch.get_rng_state()
    loader,_=observer.fit_loader(cfg,train,dev,0,lambda:None)
    loader=ac.prepare(loader)
    it=iter(loader)
    for i in range(3):
        batch=next(it)
        assert set(batch)=={"observation.images.front","observation.images.wrist","observation.state","action","task"}
        assert batch["action"].shape==(2,50,6)
        for j in range(2):
            torch.testing.assert_close(batch["action"][j],train[observer.PLAN[2*i+j]]["action"])
    assert torch.equal(rng,torch.get_rng_state())
    obj=object.__new__(observer.Diagnostics)
    obj.scale=np.array(observer.SPEC["shape_scale_deg"]);obj.chain=load_end_chain(local/"B601-DM.urdf")
    for uid,frame in observer.SPEC["six"]:
        sample=train[observer.read_index(train,uid,frame)]
        t=sample["action"].numpy();s=sample["observation.state"].numpy()
        oracle=obj.fit_metrics(t,t,s);static=obj.fit_metrics(np.broadcast_to(t[:1],t.shape),t,s)
        assert oracle["mae"]==oracle["shape"]==0 and oracle["direction"]==oracle["amplitude"]==1
        assert static["shape"]==1 and static["amplitude"]==0
    prot=json.loads((local/"paired_protocol.json").read_text())
    reference=json.loads((local/"previous500_metrics.json").read_text())
    measured={}
    for uid,expected in reference.items():
        fp=p5/"predictions/A6/step_000500"/f"dev_{uid}.npz"
        with np.load(fp) as pack:
            p,t=pack["pred_10"].astype(np.float64),pack["target"].astype(np.float64)
            high=np.isin(pack["frame"],prot["runs"][uid]["high_motion_origins"])
        dx=(p-p[:,:1])[:,:,:3]/obj.scale;gt=(t-t[:,:1])[:,:,:3]/obj.scale
        vals={"mae":float(abs(p-t).mean()),"amplitude":float(abs(dx[high]).sum()/abs(gt[high]).sum())}
        for key in vals:np.testing.assert_allclose(vals[key],expected[key],atol=1e-7,rtol=1e-7)
        measured[uid]=vals
    result={"train_windows":len(train),"dev_windows":len(dev),"fixed_six_sampler_batches_verified":3,
      "cpu_rng_preserved":True,"fit_score_oracle_and_static_checks":6,"old_A6_500_gate_recomputed":measured,
      "optimizer_steps":0,"gpu_allocations":0}
    (local/"software_checks.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":main()

