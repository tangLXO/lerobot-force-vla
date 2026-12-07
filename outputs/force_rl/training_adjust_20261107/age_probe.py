"""Read-only sensitivity of the saved policy to age and previous speed, with force held fixed."""

import json
from pathlib import Path

import numpy as np
import torch

from lerobot.force_rl.learner import load_policy
from lerobot.force_rl.model import collate
from lerobot.force_rl.observations import Observation

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
POLICY = REPO / "outputs/force_rl/hardware_rate_rl_20261106_184655/evaluated_policy.pt"


def steady(target, error, age, previous=0.0, lead=0.0):
    history = np.zeros((160, 5), dtype=np.float32)
    history[:, :2] = target - error
    history[1:, 2] = 0.0025
    history[:, 3] = np.arange(159, -1, -1) * 0.0025
    history[:, 4] = 1.0
    state = np.array([target, error, lead, previous, 0.02, age, 1.0, 0.3975, 1.0, 0.0], dtype=np.float32)
    return Observation(history, state)


def predict(actor, norm, scale, observations):
    with torch.inference_mode():
        values = actor(collate(observations, norm)).tolist()
    return [scale.denormalize(value) for value in values]


def quick_probe():
    torch.set_num_threads(1)
    actor, norm, scale, _ = load_policy(POLICY)
    ages = [0.0, 2.0, 20.0, 120.0]
    results = []
    for target in [1.0, 5.0]:
        for error in [-0.1, 0.0, 0.1]:
            obs = [steady(target, error, age) for age in ages]
            speeds = predict(actor, norm, scale, obs)
            results.append(
                {"target_N": target, "fixed_error_N": error, "ages_s": ages, "speeds_deg_s": speeds}
            )
    previous = [-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0]
    previous_results = []
    for target in [1.0, 5.0]:
        for age in [2.0, 20.0, 120.0]:
            observations = [steady(target, 0, age, p) for p in previous]
            previous_results.append(
                {
                    "target_N": target,
                    "age_s": age,
                    "previous_deg_s": previous,
                    "speeds_deg_s": predict(actor, norm, scale, observations),
                }
            )
    result = {
        "policy": str(POLICY),
        "normalization_age_mean_s": norm.state_mean[5],
        "normalization_age_sd_s": norm.state_scale[5],
        "fixed_force_age": results,
        "fixed_force_previous_speed": previous_results,
    }
    (OUT / "age_probe.json").write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    quick_probe()
