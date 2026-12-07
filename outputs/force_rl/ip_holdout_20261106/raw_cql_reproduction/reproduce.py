"""Repeat the original single-factor CQL run with a resumable offline checkpoint."""
import importlib.util
import json
import random
from dataclasses import asdict, replace
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "ip_action_scale_20261106/ablation/run.py"
spec = importlib.util.spec_from_file_location("original_cql_ablation", SOURCE)
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)
REFERENCE = json.loads(SOURCE.with_name("cql5.json").read_text(encoding="utf8"))
ROLLING = HERE / "rolling_training.pt"
FINAL = HERE / "OFFLINE_ONLY_raw_cql5_sac.pt"
REPORT = HERE / "reproduction.json"


def main():
    torch.set_num_threads(1)
    old, source, _, _ = experiment.SACLearner.load(experiment.REAL)
    actor, norm, scale, contract = experiment.load_policy(experiment.FRESH)
    split = int(.75 * len(source))
    tail = source._rows[split + 25:]
    held = random.Random(42).sample(tail, 256)
    config = replace(old.config, actor_lr=1e-7, exploration_std=.15, conservative_weight=5.,
                     whiten_actor=False, warmup_updates=3000, utd=1)
    plant = json.loads(experiment.PLANT.read_text(encoding="utf8"))
    assert REFERENCE["sac"] == asdict(config)
    paths = dict(bc_sha256=experiment.FRESH, replay_sha256=experiment.REAL, plant_sha256=experiment.PLANT,
                 model_source_sha256=experiment.REPO/"src/lerobot/force_rl/model.py",
                 learner_source_sha256=experiment.REPO/"src/lerobot/force_rl/learner.py")
    for key, path in paths.items():
        assert REFERENCE[key] == experiment.digest(path), (key, path)
    if ROLLING.exists():
        learner, train, _, _ = experiment.SACLearner.load(ROLLING, device="cuda")
        assert learner.config == config and learner.action_scale == scale
        report = json.loads(REPORT.read_text(encoding="utf8"))
        report["checks"] = [x for x in report["checks"] if x["critic_updates"] <= learner.updates]
        print("resume", learner.updates, learner.actor_updates, flush=True)
    else:
        train = experiment.ReplayBuffer(capacity=source.capacity, reward_version=source.reward_version,
                                        balanced=source.balanced)
        for row in source._rows[:split]:
            train.append(row)
        learner = experiment.SACLearner.from_bc(actor, norm, scale, config, old.reward_config, device="cuda")
        learner._replay_rng.seed(456)
        report = {k: v for k, v in REFERENCE.items() if k not in ("checks", "status")}
        report.update(status="running", checks=[])
    assert learner.critic_version == 3 and len(train) == 15017 and len(tail) == 4981
    checks = {x["critic_updates"]: x for x in REFERENCE["checks"]}
    done = {x["critic_updates"] for x in report["checks"]}
    for step in range(learner.updates, 15001):
        if step in checks and step not in done:
            item = experiment.measurements(learner, plant, held, tail)
            report["checks"].append(item)
            report["comparison_to_original"] = [
                dict(critic_updates=c["critic_updates"],
                     all_reported_values_exact=all(json.loads(json.dumps(c[k])) == checks[c["critic_updates"]][k]
                                                   for k in c if k != "elapsed_s"))
                for c in report["checks"]
            ]
            experiment.atomic_json(REPORT, report)
            print("stage", step, learner.actor_updates, report["comparison_to_original"][-1], flush=True)
        if step and step % 500 == 0:
            snapshot_contract = {**contract, "offline_diagnostic": True, "sac_updates": learner.updates,
                                 "sac_actor_updates": learner.actor_updates}
            learner.save(ROLLING, train, observation_contract=snapshot_contract,
                         progress={"offline_diagnostic": True, "train_replay_rows": len(train)})
            print("saved", step, learner.actor_updates, flush=True)
        if step < 15000:
            learner.update(train)
    ROLLING.replace(FINAL)
    report["status"] = "complete"
    report["final_checkpoint_sha256"] = experiment.digest(FINAL)
    experiment.atomic_json(REPORT, report)


if __name__ == "__main__":
    main()
