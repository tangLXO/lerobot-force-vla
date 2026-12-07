"""Offline ablation: baseline SAC, force-response critic calibration, and actor bias only."""
import copy
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from diagnose import synthetic
from observed_windows import OUT, RUN, infer
from compare_closed_loop import Plant
from lerobot.force_rl.learner import SACLearner, load_policy, save_policy
from lerobot.force_rl.model import collate


def local_returns(plant, config, rows, speeds, directions):
    """First move then hold the resulting reference. Omit the one-time hold bonus here."""
    state = np.stack([row.observation.state for row in rows]).astype(np.float64)
    target, error, lead, prev, dt, age = state[:, :6].T
    pos = np.linspace(plant.q_range_train[0] - 1., plant.q_range_train[1] + 1., 8192)
    values = plant.force(pos)
    assert np.all(np.diff(values) >= 0.)
    q = np.interp(target - error, values, pos)
    ref = q + lead
    new_ref = ref + speeds * dt
    fast = plant.alpha(.0025)
    gamma = config.gamma
    total = np.zeros(len(q))
    previous = prev
    for i in range(20):
        trajectory = []
        for native in range(8):
            held = ref if i == 0 and native < 3 else new_ref
            q += fast * (held - q)
            trajectory.append(plant.force(q))
        errors = np.stack(trajectory) - target
        band = abs(errors) <= config.error_band_n
        distance = abs(errors) / config.error_band_n
        huber = np.where(distance <= 1, .5 * distance ** 2, distance - .5).mean(axis=0)
        overshoot = np.maximum(0., (errors * directions).max(axis=0)) / config.overshoot_scale_n
        late = (age + i * .02 >= config.settle_deadline_s) * (~band).mean(axis=0)
        applied = speeds if i == 0 else 0.
        reward = (config.band_weight * band.mean(axis=0) - config.error_weight * huber
                  - config.overshoot_weight * overshoot**2 - config.late_weight * late
                  - config.action_weight * (applied / 3000.)**2
                  - config.smoothness_weight * ((applied - previous) / 3000.)**2)
        total += gamma**i * np.clip(reward, -config.normal_negative_bound, config.normal_positive_cap)
        previous = applied
    return total


def auxiliary_data(learner, replay, plant, directions):
    # Only calibration uses the near-target region. TD/Actor keep the full original Replay.
    dynamic, steady = [], []
    for row in replay._rows:
        if row.action_ns not in directions:
            continue
        state = row.observation.state
        if abs(state[1]) <= .65:
            if state[5] < 4. or abs(state[2]) >= .10:
                dynamic.append(row)
            else:
                steady.append(row)
    rng = np.random.default_rng(318)
    rows = [*dynamic, *[steady[i] for i in rng.choice(len(steady), min(3600, len(steady)), replace=False)]]
    model = (learner.actor, learner.normalization, learner.action_scale, None)
    model = (copy.deepcopy(model[0]).cpu().eval(), *model[1:])
    anchors = infer([r.observation for r in rows], model)
    anchors[::2] = 0.
    directions = np.array([directions[r.action_ns] for r in rows], dtype=np.float64)
    low, high = anchors - 2., anchors + 2.
    assert max(abs(low).max(), abs(high).max()) < learner.action_scale.policy_limit_deg_s
    reward = learner.reward_config
    differences = local_returns(plant, reward, rows, high, directions) - local_returns(plant, reward, rows, low, directions)
    return rows, low, high, differences, {"recent_dynamic_rows": len(dynamic), "sampled_steady_rows": len(rows) - len(dynamic)}


def calibrate(learner, data, indices):
    rows, low, high, diffs = data
    obs = collate([rows[i].observation for i in indices], learner.normalization, learner.device)
    t = lambda x: torch.tensor(x[indices], dtype=torch.float32, device=learner.device)
    q_delta = learner.critic(obs, t(high) / 3000.) - learner.critic(obs, t(low) / 3000.)
    loss = F.smooth_l1_loss(q_delta, t(diffs)[None, :].expand_as(q_delta))
    learner.critic_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(learner.critic.parameters(), learner.config.grad_clip, error_if_nonfinite=True)
    learner.critic_optimizer.step()
    return float(loss.detach())


def centered_actor():
    actor, norm, scale, contract = load_policy(RUN / "rl/actor_00036700.pt")
    # Existing mean-head intercept only. The policy itself keeps the same bounded map.
    obs = [synthetic(0., target=t) for t in (1., 3., 5., 7., 10.)]
    speed = infer(obs, (actor, norm, scale, contract))
    latent = np.arctanh(speed / scale.policy_limit_deg_s) * scale.policy_limit_deg_s / scale.learning_scale_deg_s
    shift = -float(np.mean(latent))
    with torch.no_grad():
        actor.mean.bias.add_(shift)
    save_policy(OUT / "actor_centered_policy.pt", actor, norm, scale, observation_contract=contract)
    return {"mean_head_bias_delta": shift, "speed_at_goal_before_deg_s": speed.tolist(),
            "speed_at_goal_after_deg_s": infer(obs, (actor, norm, scale, contract)).tolist()}


def main():
    torch.set_num_threads(1)
    centered = centered_actor()
    spec = json.loads((OUT / "plant.json").read_bytes())
    plant = Plant(**spec["plant"])
    directions = {int(k): v for k,v in json.loads((OUT / "train_directions.json").read_bytes()).items()}
    baseline, replay, contract, _ = SACLearner.load(RUN / "rl/last.pt", device="cuda")
    calibrated, copy_replay, _, _ = SACLearner.load(RUN / "rl/last.pt", device="cuda")
    del copy_replay
    data = auxiliary_data(baseline, replay, plant, directions)
    meta = data[-1]
    data = data[:-1]
    # A symmetric pair with the same starting force/lead is used to measure action ranking.
    report = {"centered_actor": centered, "action_scale": vars(baseline.action_scale),
              "reward_version": baseline.reward_version, "replay_rows": len(replay), "auxiliary": meta,
              "local_Q_target_median": float(np.median(data[-1])), "updates": []}
    print(json.dumps({k:v for k,v in report.items() if k != "updates"}), flush=True)
    report_path = OUT / "offline_training.json"
    rng = np.random.default_rng(32)
    started = time.monotonic()
    peers = {"sac_same_update": baseline, "critic_calibrated": calibrated}
    for i in range(1700):
        aux_loss = calibrate(calibrated, data, rng.choice(len(data[0]), 128, replace=False))
        stats = {k: c.update(replay, update_actor=i >= 300) for k, c in peers.items()}
        if (i + 1) % 200 == 0 or i == 1699:
            entry = {"step":i+1, "auxiliary_loss":aux_loss, "elapsed_s":time.monotonic()-started, "updates":stats}
            report["updates"].append(entry)
            print(json.dumps(entry), flush=True)
            report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    for name, learner in peers.items():
        save_policy(OUT / (name + "_policy.pt"), learner.actor, learner.normalization, learner.action_scale,
                    observation_contract=contract)
        torch.save({k: v.detach().cpu() for k,v in learner.critic.state_dict().items()}, OUT / (name + "_critic.pt"))
    report["complete"] = True
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
