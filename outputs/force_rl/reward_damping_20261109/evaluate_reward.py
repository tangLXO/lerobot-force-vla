"""Same-step evaluation and exact resume check for the offline reward variant."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT / "actor_critic_diagnosis_20261109"))
from observed_windows import RUN, infer, load_windows
from evaluate_candidates import simulate
import compare_closed_loop as runner
from compare_closed_loop import Plant
from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.learner import SACLearner, load_policy


def main():
    torch.set_num_threads(1)
    base = RLConfig.load(RUN / "rl/config.json")
    config = RLConfig.load(OUT / "damping_reward_config.json")
    learner, replay, contract, progress = SACLearner.load(OUT / "damping_reward_last.pt")
    assert learner.action_scale == config.action == base.action
    assert learner.reward_version == replay.reward_version == config.reward.version
    assert learner.reward_config.fault_reward == base.reward.fault_reward
    validated = {"updates": learner.updates, "actor_updates": learner.actor_updates,
                 "rows": len(replay), "reward_version": replay.reward_version}
    del learner, replay
    paths = {"frozen_36700": RUN / "rl/actor_00036700.pt",
             "same_reward": OUT / "same_reward_policy.pt",
             "damping_reward": OUT / "damping_reward_policy.pt",
             "actor_centered": ROOT / "actor_critic_diagnosis_20261109/actor_centered_policy.pt"}
    models = {k: load_policy(path, device="cuda") for k, path in paths.items()}
    assert all(m[2] == base.action for m in models.values())
    runner.CFG = base
    runner.IP_CONFIG = json.loads((RUN / "stream/manifest.json").read_bytes())["metadata"]["config"]
    identification = json.loads((ROOT / "actor_critic_diagnosis_20261109/plant.json").read_bytes())
    plant = Plant(**identification["plant"])
    old_plant = json.loads((ROOT / "closure_resolution_20261105/plant_identification.json").read_bytes())
    secondary = Plant(**{k: old_plant[k] for k in vars(plant)})
    report = {"schedule": base.session.evaluation_targets_N, "hold_s": base.session.evaluation_hold_s,
              "checkpoint_reload": validated, "heldout_plant_fidelity": identification["heldout"]}
    windows = load_windows()
    comparisons = {}
    base_action = paths["frozen_36700"]
    for label, from_target, target, start, end in [
        ("5N_last_5s", None, 5., 25., 30.),
        ("5to3_last_5s", 5., 3., 25., 30.),
        ("10to1_first_1s", 10., 1., 0., 1.),
        ("10to1_before_min", 10., 1., 1.8, 2.1),
    ]:
        obs = [o for o, r, a, t in windows if r["rl"]["stage"] == "evaluate_sac"
               and (from_target is None or a == from_target) and o.state[0] == target and start <= t < end]
        reference = infer(obs, load_policy(base_action))
        entry = {"n":len(obs)}
        for name, path in paths.items():
            u = infer(obs, load_policy(path))
            entry[name] = {"speed_mean":float(u.mean()), "difference_mean":float((u-reference).mean()),
                           "abs_speed_p95":float(np.quantile(abs(u),.95))}
        comparisons[label] = entry
    report["real_observation_actions"] = comparisons
    destination = OUT / "evaluation.json"
    destination.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    hold = base.session.evaluation_hold_s
    report["full"] = simulate(plant, models, base.session.evaluation_targets_N, hold, 5., "cuda")
    destination.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    report["historical_5to3"] = simulate(secondary, models, (3.,), hold, 5., "cuda")
    report["historical_10to1"] = simulate(secondary, models, (1.,), hold, 10., "cuda")
    report["complete"] = True
    destination.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("Completed matched offline evaluation", flush=True)

if __name__ == "__main__":
    main()
