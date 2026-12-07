"""Compare the frozen pre-training policy and a candidate on identical raw inputs."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from age_probe import OUT, POLICY, predict, steady
from lerobot.force_rl.learner import load_policy
from lerobot.force_rl.observations import Observation


def numbers(values):
    values = np.asarray(values)
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
        "median": float(np.median(values)),
        "rms": float(np.sqrt(np.mean(values**2))),
    }


def age2(observation):
    state = observation.state.copy()
    state[5] = 2.0
    return replace(observation, state=state)


def main(candidate, output):
    torch.set_num_threads(1)
    stored = torch.load(OUT / "repeat_observations.pt", weights_only=True)
    ids = sorted(stored["observations"])
    observations = [
        Observation(stored["observations"][i]["history"].numpy(), stored["observations"][i]["state"].numpy())
        for i in ids
    ]
    state = np.stack([o.state for o in observations])
    models = {"old": POLICY, "candidate": candidate}
    predictions = {}
    counterfactual = {}
    grid = {}
    for name, path in models.items():
        actor, norm, scale, _ = load_policy(path)
        outputs = []
        altered = []
        for i in range(0, len(observations), 128):
            batch = observations[i : i + 128]
            outputs.extend(predict(actor, norm, scale, batch))
            altered.extend(predict(actor, norm, scale, [age2(o) for o in batch]))
        predictions[name] = np.array(outputs)
        counterfactual[name] = np.array(altered)
        grid[name] = [
            {
                "target_N": target,
                "error_N": error,
                "ages_s": [0, 2, 20, 120],
                "speeds_deg_s": predict(
                    actor, norm, scale, [steady(target, error, age) for age in [0, 2, 20, 120]]
                ),
            }
            for target in [1, 5]
            for error in [-0.1, 0, 0.1]
        ]
    target = state[:, 0]
    age = state[:, 5]
    error = state[:, 1]
    starts = np.r_[0, np.flatnonzero(target[1:] != target[:-1]) + 1]
    ends = np.r_[starts[1:], len(ids)]
    segments = []
    for i, j in zip(starts, ends, strict=True):
        ix = np.arange(i, j)
        intervals = {}
        for label, part in [
            ("first_second", ix[age[ix] - age[i] < 1]),
            ("after_3s", ix[age[ix] > 3]),
            ("last_10s", ix[age[ix] > age[j - 1] - 10]),
            ("last_second", ix[age[ix] > age[j - 1] - 1]),
        ]:
            intervals[label] = {
                "n": len(part),
                "original_measured_force_N": numbers(target[part] - error[part]),
                "old_speed_deg_s": numbers(predictions["old"][part]),
                "candidate_speed_deg_s": numbers(predictions["candidate"][part]),
                "change_deg_s": numbers(predictions["candidate"][part] - predictions["old"][part]),
                "old_age2_minus_real_deg_s": numbers(counterfactual["old"][part] - predictions["old"][part]),
                "candidate_age2_minus_real_deg_s": numbers(
                    counterfactual["candidate"][part] - predictions["candidate"][part]
                ),
            }
        segments.append(
            {
                "target_N": float(target[i]),
                "start_tick": int(ids[i]),
                "end_tick": int(ids[j - 1]),
                "ages_s": [float(age[i]), float(age[j - 1])],
                "start_error_N": float(error[i]),
                "start_old_speed_deg_s": float(predictions["old"][i]),
                "start_candidate_speed_deg_s": float(predictions["candidate"][i]),
                "intervals": intervals,
            }
        )
    report = {
        "policies": {k: str(v) for k, v in models.items()},
        "observations": len(ids),
        "same_raw_observations": True,
        "constant_history_age_grid": grid,
        "segments": segments,
        "scope": "Policy action comparison on frozen real raw states; candidate actions have not been applied to the plant or hardware.",
    }
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, default=OUT / "actor_500_policy.pt")
    parser.add_argument("--output", type=Path, default=OUT / "actor_500_age_comparison.json")
    args = parser.parse_args()
    main(args.candidate, args.output)
