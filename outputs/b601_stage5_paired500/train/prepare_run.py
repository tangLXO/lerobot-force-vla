"""Prepare a pinned copy of the audited native trainer for this specific paired run."""
import argparse
import difflib
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECEIPTS = "src/lerobot/scripts/paired_observer.py"
TRAIN = "src/lerobot/scripts/lerobot_train.py"
VIEW = "src/lerobot/datasets/teacher_action_view.py"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected native source; expected exactly one {old!r}")
    return source.replace(old, new, 1)


def atomic(path, value):
    temporary = path.with_suffix(path.suffix + ".preparing")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def prepare(run, prior):
    run, prior = run.resolve(strict=True), prior.resolve(strict=True)
    assert run != prior and (run/"source").resolve().is_relative_to(run)
    if (run/"training").exists():
        raise RuntimeError("Training outputs already exist; keep the installed and recorded source")
    before = {p:(prior/"training-source"/p).read_text(encoding="utf8") for p in (TRAIN,VIEW)}
    edits = {
        TRAIN:[
            ("from .lerobot_eval import eval_policy_all","from . import paired_observer\nfrom .lerobot_eval import eval_policy_all"),
            ("        sampler=sampler,\n        pin_memory=", "        sampler=sampler,\n        generator=torch.Generator().manual_seed(cfg.seed),\n        pin_memory="),
            ("    # --- auxiliaries (after the core assembly", "    observer = paired_observer.begin(cfg, dataset, accelerator.unwrap_model(policy), optimizer, lr_scheduler, step, teacher_budget)\n\n    # --- auxiliaries (after the core assembly"),
            ("        train_tracker, _ = update_policy(","        observer.before_update(step + 1)\n        train_tracker, paired_parts = update_policy("),
            ("        train_tracker.step_s = time.perf_counter() - step_start","        observer.after_update(step + 1, train_tracker, paired_parts)\n        train_tracker.step_s = time.perf_counter() - step_start"),
            ("        is_saving_step = should_save_checkpoint(step, cfg.save_freq, cfg.steps)","        is_saving_step = step == observer.stop"),
            ("            save_checkpoint(\n","            observer.start_save()\n            save_checkpoint(\n"),
            ("            accelerator.wait_for_everyone()\n\n        if cfg.env and is_env_eval_step:",
             "            accelerator.wait_for_everyone()\n            observer.saved(step, checkpoint_dir)\n            progbar.close()\n            accelerator.end_training()\n            return\n\n        if cfg.env and is_env_eval_step:"),
        ],
        VIEW:[
            ("from lerobot.utils.constants import ACTION, OBS_STATE","from lerobot.scripts import paired_observer\nfrom lerobot.utils.constants import ACTION, OBS_STATE"),
            ("        return self.project_sample(self.parts[part][frame])","        result = self.project_sample(self.parts[part][frame])\n        paired_observer.note_window(self, index)\n        return result"),
        ],
    }
    patch=[]
    for relative,changes in edits.items():
        path = run/"source"/relative
        if not path.resolve().is_relative_to(run) or path.read_text(encoding="utf8") != before[relative]:
            raise ValueError(f"Copy the pristine training-source into the new run first: {relative}")
        source=before[relative]
        for old,new in changes:
            source=replace_once(source,old,new)
        compile(source,str(path),"exec")
        atomic(path,source)
        patch.extend(difflib.unified_diff(before[relative].splitlines(True),source.splitlines(True),
                                         fromfile="a/"+relative,tofile="b/"+relative))
    observer=(HERE/"paired_observer.py").read_text(encoding="utf8")
    atomic(run/"source"/RECEIPTS,observer)
    patch.extend(difflib.unified_diff([],observer.splitlines(True),fromfile="/dev/null",tofile="b/"+RECEIPTS))
    atomic(run/"paired_native.patch","".join(patch))
    for width in (6,7):
        group=f"A{width}"
        filename=f"{group}_STANDARD_PI0_CONFIG.json"
        cfg=json.loads((prior/filename).read_text())
        cfg.update(batch_size=2,num_workers=0,steps=500,seed=417,eval_steps=0,env_eval_freq=0,
                   save_freq=0,log_freq=10,output_dir=str(run/"training"/group),job_name=f"paired500_{group}")
        cfg["accelerator"]={"mixed_precision":"no","gradient_accumulation":{"steps":1}}
        cfg["dataset"]["teacher_pilot_index"]=str(run/"source/examples/force_teacher/teacher_pilot_index.json")
        assert cfg["policy"]["dtype"]=="bfloat16" and not cfg["policy"]["push_to_hub"]
        assert cfg["policy"]["require_pretrained_weights"] and cfg["policy"]["strict_input_features"]
        atomic(run/f"{group}_TRAIN_CONFIG.json",json.dumps(cfg,indent=2)+"\n")
    files=[run/"source"/p for p in (TRAIN,VIEW,RECEIPTS)]
    files += [run/f"A{w}_TRAIN_CONFIG.json" for w in (6,7)]
    atomic(run/"training_sources.json",json.dumps({str(path.relative_to(run)):hashlib.sha256(path.read_bytes()).hexdigest() for path in files},indent=2)+"\n")


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--run-dir",type=Path,required=True)
    cli.add_argument("--prior",type=Path,required=True)
    args=cli.parse_args()
    prepare(args.run_dir,args.prior)

