"""Single-factor offline SAC comparisons on the same BC and chronological replay split."""
import argparse
import json
import math
import random
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paired_replay
from fresh_replay import FRESH, atomic_json, tail_buckets
from paired_replay import M, PLANT, REAL, REPO, TARGETS, ReplayBuffer, SACLearner, collate, digest, load_policy


@torch.inference_mode()
def measurements(learner, plant, held, tail):
    probes = [(t, e) for t in TARGETS for e in (-1., 0., 1.) if t > e]
    obs = [paired_replay.observation([t - e] * 160, t, 0., 0., 1.) for t, e in probes]
    speed = learner.actor(collate(obs, learner.normalization, learner.device)) * M
    batch = collate([r.observation for r in held], learner.normalization, learner.device)
    actions = torch.tensor([r.action for r in held], dtype=torch.float32, device=learner.device)
    rng = learner._torch_rng.get_state()
    try:
        y, _, _ = learner._critic_targets(held)
    finally:
        learner._torch_rng.set_state(rng)
    mse = (learner.critic(batch, actions).double() - y).square().mean().item()
    loop = paired_replay.closed_loop(learner, plant)
    return dict(critic_updates=learner.updates, actor_updates=learner.actor_updates,
                whitened=learner.actor._mean_features_fitted, td_mse_temporal_tail=mse,
                probes_target_error=probes, signed_speeds_deg_s=speed.tolist(), closed_loop=loop,
                temporal_tail_buckets=tail_buckets(learner, tail))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('variant', choices=['cql5', 'whiten'])
    args = parser.parse_args()
    torch.set_num_threads(1)
    path = Path(__file__).with_name(args.variant + '.json')
    old, replay, _, _ = SACLearner.load(REAL)
    actor, norm, scale, _ = load_policy(FRESH)
    split = int(.75 * len(replay))
    tail = replay._rows[split + 25:]
    held = random.Random(42).sample(tail, 256)
    train = ReplayBuffer(capacity=replay.capacity, reward_version=replay.reward_version, balanced=replay.balanced)
    for row in replay._rows[:split]:
        train.append(row)
    config = replace(old.config, actor_lr=1e-7, exploration_std=.15,
                     conservative_weight=5. if args.variant == 'cql5' else 0.,
                     whiten_actor=(args.variant == 'whiten'), warmup_updates=3000, utd=1)
    learner = SACLearner.from_bc(actor, norm, scale, config, old.reward_config, device='cuda')
    learner._replay_rng.seed(456)
    assert learner.critic_version == 3 and len(train) == 15017 and len(tail) == 4981
    report = dict(status='running', variant=args.variant, production_update=True, model=str(FRESH),
                  bc_sha256=digest(FRESH), replay_sha256=digest(REAL), plant_sha256=digest(PLANT),
                  model_source_sha256=digest(REPO/'src/lerobot/force_rl/model.py'),
                  learner_source_sha256=digest(REPO/'src/lerobot/force_rl/learner.py'),
                  train_rows=len(train), tail_rows=len(tail), purge_ticks=25, action=asdict(scale),
                  sac=asdict(config), checks=[])
    plant = json.loads(PLANT.read_text(encoding='utf-8'))
    start = time.monotonic()
    for step in range(15001):
        if step in {0, 3000, 4000, 6000, 9000, 12000, 15000}:
            item = measurements(learner, plant, held, tail)
            item['elapsed_s'] = time.monotonic() - start
            report['checks'].append(item)
            atomic_json(path, report)
            print(args.variant, step, item['actor_updates'], item['closed_loop']['failure'], flush=True)
        if step < 15000:
            learner.update(train)
    report['status'] = 'complete'
    atomic_json(path, report)


if __name__ == '__main__':
    main()
