"""Read-only CPU verification of the finished stage-six 1000-update native checkpoint."""
import hashlib
import json
import struct
from pathlib import Path


def digest_json(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def handle(path, tensors=False):
    whole=hashlib.sha256(); vals={}; metadata={}
    with path.open("rb") as f:
        if tensors:
            prefix=f.read(8);raw=f.read(int.from_bytes(prefix,"little"))
            whole.update(prefix+raw);header=json.loads(raw);metadata=header.pop("__metadata__",{})
            off=f.tell()
            for key,item in sorted(header.items(),key=lambda x:x[1]["data_offsets"][0]):
                lo,hi=item["data_offsets"]
                assert off+lo==f.tell()
                local=hashlib.sha256();remain=hi-lo; small=b""
                while remain:
                    block=f.read(min(remain,8<<20));assert block
                    local.update(block);whole.update(block);remain-=len(block)
                    if hi-lo<=8:small+=block
                record={"sha256":local.hexdigest(),"dtype":item["dtype"],"shape":item["shape"],"bytes":hi-lo}
                if key.endswith("/step"):
                    assert item["dtype"]=="F32" and len(small)==4;record["step"]=struct.unpack("<f",small)[0]
                vals[key]=record
            assert not f.read(1)
        else:
            for b in iter(lambda:f.read(8<<20),b""):whole.update(b)
    return {"size":path.stat().st_size,"sha256":whole.hexdigest()},vals,metadata


def get(path):return json.loads(path.read_text(encoding="utf8"))


def main():
    project=Path.home()/"work/force-vla"
    root=(project/"runs/b601-stage6-20261202").resolve(strict=True)
    output=root/"training/extend"
    check=output/"checkpoints/001000"; data=check/"training_state"; diag=output/"diagnostics"
    prior=(project/"runs/b601-stage5-paired500-20261202/training/A6/checkpoints/000500").resolve(strict=True)
    parent_save=get(prior.parent.parent/"paired_receipts/saved_500.json")
    stopped=get(diag/"final.json")
    assert stopped["step"]==stopped["actual_updates"]==1000 and stopped["stop"]
    hashes={}; role_names={
        "pretrained_model/model.safetensors":"model", "training_state/optimizer_state.safetensors":"adam",
        "training_state/rng_state.safetensors":"rng"}
    tables={}
    for f in sorted(p for p in check.rglob("*") if p.is_file()):
        key=f.relative_to(check).as_posix();role=role_names.get(key)
        hashes[key],vals,meta=handle(f,tensors=role is not None)
        if role:tables[role]=vals
    assert len(hashes)==15 and len(tables)==3
    record=stopped["delta"];delta_path=diag/record["file"]
    delta_file,delta,meta=handle(delta_path,True)
    assert delta_file["sha256"]==record["sha256"] and meta=={"step":"1000","mode":"extend","base_fp":parent_save["parameter_sha"]}
    prior_file,parent,_=handle(prior/"pretrained_model/model.safetensors",True)
    saved=tables["model"]
    assert len(parent)==len(saved)==778 and parent.keys()==saved.keys() and len(delta)==173
    assert digest_json({n:v["sha256"] for n,v in parent.items()})==record["base_parameter_sha"]==parent_save["parameter_sha"]
    changed={n for n in parent if parent[n]!=saved[n]}
    reconstructed=dict(parent,**delta)
    assert reconstructed==saved and changed==set(delta)
    opt=tables["adam"]
    ids={name.split("/")[1] for name in opt};assert len(ids)==173 and len(opt)==519
    assert {n.split("/")[-1] for n in opt}=={"step","exp_avg","exp_avg_sq"}
    assert all(opt[f"state/{idx}/step"]["step"]==1000 for idx in ids)
    tstat=get(data/"training_step.json");budget=get(data/"teacher_budget.json");sched=get(data/"scheduler_state.json");groups=get(data/"optimizer_param_groups.json")
    assert budget=={"micro_batch_steps":1000,"optimizer_updates":1000,"samples_seen":2000}
    assert tstat["batch_size"]==2 and tstat["grad_accum_steps"]==1 and tstat["step"]==1000 and tstat["dp_world_size"]==1
    assert len(groups)==1 and len(groups[0]["params"])==778 and groups[0]["lr"]==2.5e-6
    assert {int(i) for i in ids} <= set(groups[0]["params"])
    assert sched["last_epoch"]==1000 and sched["_last_lr"]==[2.5e-6]
    assert all(r["bytes"]>0 for r in tables["rng"].values()) and {"torch_rng_state","torch_cuda_rng_state"}<=set(tables["rng"])
    cfg=get(check/"pretrained_model/train_config.json")
    assert Path(cfg["policy"]["pretrained_path"]).resolve()==prior/"pretrained_model" and Path(cfg["output_dir"]).resolve()==output
    assert cfg["resume"] and cfg["steps"]==2000 and cfg["seed"]==417 and cfg["dataset"]["teacher_action_view"]=="arm6"
    init=get(diag/"initial.json");assert init["stage5_state_restored"] is True and init["initial_parameter_sha"]==parent_save["parameter_sha"]
    trace=[json.loads(line) for line in (diag/"training_from_500.jsonl").read_text().splitlines()]
    assert len(trace)==500 and trace[0]["step"]==501 and trace[-1]["step"]==1000
    assert trace[0]["windows"]==parent_save["next_windows"] and all(r["lr"]==2.5e-6 for r in trace)
    assert not (output/"checkpoints/002000").exists() and not (diag/"trainable_002000.safetensors").exists()
    report={"checkpoint_dir":str(check),"checkpoint_relative_to_stage6_run":str(check.relative_to(root)),"verified_on":"CPU login node; read-only byte and training-state verification, no optimizer or GPU run",
       "files_relative_to_checkpoint":hashes,"files":hashes,"file_count":len(hashes),"total_bytes":sum(v["size"] for v in hashes.values()),
       "parent":{"path":str(prior),"model_file":prior_file,"named_parameter_sha":parent_save["parameter_sha"],"initial_restore_receipt":init},
       "delta":{"path":str(delta_path),**delta_file,"header":meta,"changed_named_tensors":len(changed),"total_named_tensors":len(saved),
         "all_parent_plus_delta_tensors_match_full":True,"untouched_parent_named_tensors":len(saved)-len(changed),"full_named_parameter_sha":digest_json({n:v["sha256"] for n,v in saved.items()})},
       "optimizer":{"class":"AdamW","has_state_parameters":len(ids),"tensors":len(opt),"tensor_bytes":sum(t["bytes"] for t in opt.values()),"all_tensor_steps":1000,
         "parameter_group_counts":[len(g["params"]) for g in groups],"group_hyperparameters":{k:v for k,v in groups[0].items() if k!="params"}},
       "schedule":sched,"extension_schedule_implementation":"The saved LambdaLR omits its Python callable (lr_lambdas [null]). stage6_observer.Diagnostics.__init__ binds a *constant* 2.5e-6 multiplier after checking the parent 500 state. Native default cosine alone does not encode it.",
       "budget":budget,"training_metadata":tstat,"rng_tensors":tables["rng"],"previous_source_and_model_reference":cfg["policy"]["pretrained_path"],
       "recorded_current_output_dir":cfg["output_dir"],"observed_extension":{"start":501,"end":1000,"updates":len(trace),"constant_lr":2.5e-6,"first_two_sources":trace[0]["windows"]},
       "stopped_at_1000":True,"checkpoint_2000_present":False,"predictive_delta_2000_present":False}
    print(json.dumps(report,indent=2,ensure_ascii=True))


if __name__=="__main__":main()

