"""Materialize a stage-six-only overlay from the sealed pre-paired native trainer."""
import argparse
import difflib
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
TRAIN="src/lerobot/scripts/lerobot_train.py"
VIEW="src/lerobot/datasets/teacher_action_view.py"


def rep(s,k,v):
    if s.count(k)!=1: raise RuntimeError(f"Native anchor differs: {k!r}")
    return s.replace(k,v,1)


def put(path,data):
    if path.is_file() and path.read_bytes()==data:return
    tmp=path.with_suffix(".part");tmp.write_bytes(data);tmp.replace(path)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--native",type=Path,required=True)
    cli.add_argument("--paired",type=Path,required=True)
    a=cli.parse_args()
    run,native,paired=[p.resolve(strict=True) for p in (a.root,a.native,a.paired)]
    assert run not in (native,paired) and (run/"source").resolve().is_relative_to(run)
    if (run/"training").exists():raise RuntimeError("Keep the installed stage six source for existing output")
    edits={
        TRAIN:[
            ("from .lerobot_eval import eval_policy_all","import stage6_observer\nfrom .lerobot_eval import eval_policy_all"),
            ("        sampler=sampler,\n        pin_memory=", "        sampler=sampler,\n        generator=torch.Generator().manual_seed(cfg.seed),\n        pin_memory="),
            ("    dataloader, eval_dataloader = make_dataloaders(cfg, dataset, eval_dataset, step, parallel_dims)",
             "    dataloader, eval_dataloader = stage6_observer.fit_loader(cfg,dataset,eval_dataset,step,lambda: make_dataloaders(cfg,dataset,eval_dataset,step,parallel_dims))"),
            ("    # --- auxiliaries (after the core assembly",
             "    observer=stage6_observer.setup(cfg,dataset,eval_dataset,accelerator.unwrap_model(policy),optimizer,lr_scheduler,teacher_budget,preprocessor,postprocessor,step)\n\n    # --- auxiliaries (after the core assembly"),
            ("        train_tracker, _ = update_policy(","        train_tracker, observed_parts = update_policy("),
            ("        if is_main_process():\n            progbar.update(1)",
             "        end_diagnostic=observer.record(step,train_tracker,observed_parts)\n        if is_main_process():\n            progbar.update(1)"),
            ("        is_saving_step = should_save_checkpoint(step, cfg.save_freq, cfg.steps)",
             "        is_saving_step = stage6_observer.MODE == 'extend' and step == 1000"),
            ("        if cfg.env and is_env_eval_step:",
             "        if end_diagnostic:\n            progbar.close()\n            accelerator.end_training()\n            return\n\n        if cfg.env and is_env_eval_step:")
        ],
        VIEW:[("        return self.project_sample(self.parts[part][frame])",
               "        item=self.project_sample(self.parts[part][frame])\n        from stage6_observer import on_read\n        on_read(self,index)\n        return item")]
    }
    patches=[]
    for name,changes in edits.items():
        original=(native/"training-source"/name).read_text(encoding="utf-8")
        source=original
        for b,c in changes:source=rep(source,b,c)
        compile(source,name,"exec")
        file=run/"source"/name
        assert file.resolve().is_relative_to(run)
        if file.read_text(encoding="utf8") not in (source,original):raise ValueError(f"Wrong source copy: {name}")
        put(file,source.encode())
        patches.extend(difflib.unified_diff(original.splitlines(True),source.splitlines(True),fromfile="a/"+name,tofile="b/"+name))
    put(run/"stage6_native.patch","".join(patches).encode())
    template=json.loads((paired/"A6_TRAIN_CONFIG.json").read_text())
    for mode in ("single","six"):
        cfg={**template,"steps":1000,"seed":417,"batch_size":2,"num_workers":0,"save_checkpoint":False,
             "save_freq":0,"env_eval_freq":0,"eval_steps":0,"output_dir":str(run/"training"/mode),"job_name":"stage6_"+mode}
        put(run/f"{mode}.json",(json.dumps(cfg,indent=2)+"\n").encode())
    put(run/"locations.json",(json.dumps({"native":str(native),"paired":str(paired)},indent=2)+"\n").encode())
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [*sorted(HERE.glob("*.py")),*sorted(HERE.glob("*.json")),*sorted(HERE.glob("*.npy")),HERE/"B601-DM.urdf",run/"stage6_native.patch",run/"single.json",run/"six.json"]}
    put(run/"source_receipt.json",(json.dumps(hashes,indent=2)+"\n").encode())
    print("Prepared stage6 inputs",hashes["fit_protocol.json"])


if __name__=="__main__":main()

