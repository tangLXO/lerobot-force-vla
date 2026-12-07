"""Compare fixed actors and critics on independent real observations and offline models."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train import CENTER, HOLDOUT, OUT, ROOT, RUN, write_json
import observed_windows
from diagnose import q_preferences, synthetic
from evaluate_candidates import simulate
import compare_closed_loop as runner
from compare_closed_loop import Plant
from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.learner import SACLearner, load_policy

TARGETS = (5, 5, 3, 3, 10, 1, 1, 5, 3, 3, 10, 1, 1)


def summarize(actions, obs):
    state = np.stack([o.state for o in obs])
    f = [np.asarray(o.history)[-1, :2].mean() for o in obs]
    speeds = np.abs(actions)
    return {
        "mean_deg_s": float(actions.mean()),
        "p95_abs_deg_s": float(np.quantile(speeds, .95)),
        "mean_abs_increment_deg_s": float(np.abs(np.diff(actions)).mean()),
        "mean_force_N": float(np.mean(f)),
        "mean_force_error_N": float(state[:, 1].mean()),
    }


def evaluate(seed):
    torch.set_num_threads(1)
    folder = OUT / f"seed_{seed}"
    train = json.loads((folder / "training_report.json").read_bytes())
    assert train["complete"]
    arms = list(train["updates"][-1]["metrics"])
    base = RLConfig.load(RUN / "rl/config.json")
    runner.CFG = base
    runner.IP_CONFIG = json.loads((HOLDOUT / "stream/manifest.json").read_bytes())["metadata"]["config"]
    observed_windows.RUN = HOLDOUT
    windows = [item for item in observed_windows.load_windows() if item[1]["rl"]["stage"] == "evaluate_sac"]
    groups = {}
    for obs, row, from_target, age in windows:
        index = row["rl"]["evaluation_index"]
        target = row["force_target_effective_N"]
        if target in (1., 3., 5.) and 25 <= age < 30:
            groups.setdefault(f"segment_{index}_target_{target:g}_tail", []).append((obs, row))
        if (from_target, target) in ((5., 3.), (10., 1.)) and age < 3:
            groups.setdefault(f"segment_{index}_{from_target:g}to{target:g}_first_3s", []).append((obs, row))
    baseline = load_policy(CENTER)
    all_obs = [o for o, _, _, _ in windows]
    action_error = max(abs(observed_windows.infer(all_obs, baseline)
                           - np.array([r["rl_prediction"]["speed_deg_s"] for _, r, _, _ in windows])))
    assert action_error < .001, action_error
    report = {"independent_holdout": str(HOLDOUT), "windows": len(windows),
              "recorded_actor_max_delta_deg_s": float(action_error), "actors": {}, "critics": {}}
    centered_states = [synthetic(e, target=t) for t in (1., 3., 5.) for e in (-.08, 0., .08)]
    paths = {"centered": CENTER, **{arm: folder / f"{arm}_actor1500.pt" for arm in arms}}
    intermediate = {f"{arm}_500": folder / f"{arm}_actor500.pt" for arm in arms}
    for name, path in (paths | intermediate).items():
        policy = load_policy(path)
        assert policy[2] == base.action
        report["actors"][name] = {
            "synthetic_at_errors_minus_008_zero_plus_008_deg_s": observed_windows.infer(centered_states, policy).tolist(),
            "real_windows": {},
        }
        for key, group in groups.items():
            obs = [o for o, _ in group]
            actions = observed_windows.infer(obs, policy)
            report["actors"][name]["real_windows"][key] = summarize(actions, obs)
    for arm in arms:
        learner, replay, _, _ = SACLearner.load(folder / f"{arm}_last.pt", device="cuda")
        config = RLConfig.load(folder / f"{arm}_config.json")
        assert learner.reward_version == replay.reward_version == config.reward.version
        assert learner.action_scale == base.action
        del replay
        info = {}
        for key, group in groups.items():
            obs = [o for o, _ in group]
            state = np.stack([o.state for o in obs])
            mask = ((state[:, 1] >= .04) & (state[:, 1] <= .15) & (abs(state[:, 2]) < .10)
                    & (abs(state[:, 3]) < 1.))
            if mask.any():
                selected = [o for o, keep in zip(obs, mask, strict=True) if keep]
                comparison = q_preferences(selected, np.zeros(len(selected)), learner)[:, 1]
                info[key] = {"n": len(selected), "closing_preference_fraction": float((comparison > 0).mean()),
                             "mean_q_close_minus_open": float(comparison.mean())}
        report["critics"][arm] = info
        del learner
    dest = folder / "evaluation.json"
    write_json(dest, report)
    policies = {name: load_policy(path, device="cuda") for name, path in paths.items()}
    fit = json.loads((ROOT / "actor_critic_diagnosis_20261109/plant.json").read_bytes())
    report["model_fidelity"] = fit["heldout"]
    report["simulated"] = simulate(Plant(**fit["plant"]), policies, TARGETS, 30., 5., "cuda")
    report["complete"] = True
    write_json(dest, report)
    print(dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    evaluate(args.seed)
