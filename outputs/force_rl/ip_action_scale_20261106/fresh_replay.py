"""Audit the freshly trained BC on the same fixed replay; never touch the hardware."""

import argparse
import json
import random
import time
from dataclasses import asdict, replace

import numpy as np
import torch

from paired_replay import (
    BC,
    M,
    PLANT,
    REAL,
    REPO,
    ROOT,
    SACLearner,
    ReplayBuffer,
    collate,
    digest,
    load_policy,
    make_learner,
    measure,
    verified_fast_updates,
)


FRESH = REPO / "outputs/force_rl/ip20_policy400_20261106/bc/best.pt"


@torch.inference_mode()
def tail_buckets(learner, rows):
    # Replay stores the decision-time target-minus-observed-force error.
    errors = np.asarray([r.observation.state[1] for r in rows])
    targets = np.asarray([r.observation.state[0] for r in rows])
    recorded = np.asarray([r.action * M for r in rows])
    signed, q_delta, q_at_actor = [], [], []
    for i in range(0, len(rows), 256):
        group = rows[i : i + 256]
        batch = collate([r.observation for r in group], learner.normalization, learner.device)
        speed = learner.actor(batch)
        plus = torch.full_like(speed, 3.0 / M)
        q_close = learner.critic(batch, plus).amin(0)
        q_open = learner.critic(batch, -plus).amin(0)
        limit = learner.action_scale.policy_limit_deg_s / M
        q_up = learner.critic(batch, (speed + plus).clamp(-limit, limit)).amin(0)
        q_down = learner.critic(batch, (speed - plus).clamp(-limit, limit)).amin(0)
        signed.extend((speed * M).cpu().tolist())
        q_delta.extend((q_close - q_open).cpu().tolist())
        q_at_actor.extend((q_up - q_down).cpu().tolist())
    signed, q_delta, q_at_actor = np.asarray(signed), np.asarray(q_delta), np.asarray(q_at_actor)
    results = {}
    for name, mask in [("over", errors < -0.2), ("near", abs(errors) <= 0.2), ("under", errors > 0.2)]:
        if not mask.any():
            results[name] = {"count": 0}
            continue
        u = signed[mask]
        q = q_delta[mask]
        results[name] = {
            "count": int(mask.sum()),
            "error_median_N": float(np.median(errors[mask])),
            "recorded_median_speed_deg_s": float(np.median(recorded[mask])),
            "actor_median_speed_deg_s": float(np.median(u)),
            "actor_mean_speed_deg_s": float(np.mean(u)),
            "actor_closing_fraction": float((u > 0).mean()),
            "Q_plus3_minus_Q_minus3_median": float(np.median(q)),
            "Q_prefers_closing_fraction": float((q > 0).mean()),
            "Q_around_actor_plus3_minus_minus3_median": float(np.median(q_at_actor[mask])),
            "Q_around_actor_prefers_closing_fraction": float((q_at_actor[mask] > 0).mean()),
        }
        by_target = {}
        for target in np.unique(targets[mask]):
            segment = mask & (targets == target)
            by_target[float(target)] = {
                "count": int(segment.sum()),
                "median_actor_speed_deg_s": float(np.median(signed[segment])),
                "closing_fraction": float((signed[segment] > 0).mean()),
                "recorded_median_deg_s": float(np.median(recorded[segment])),
                "Q_plus3_minus_Q_minus3_median": float(np.median(q_delta[segment])),
                "Q_around_actor_plus3_minus_minus3_median": float(np.median(q_at_actor[segment])),
            }
        results[name]["by_target_N"] = by_target
    return results


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paired-tail-only", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    old, replay, _, _ = SACLearner.load(REAL)
    split = int(0.75 * len(replay))
    tail = replay._rows[split + 25 :]
    if args.paired_tail_only:
        source, norm, _, _ = load_policy(BC)
        result = {}
        for variant, scale, bound in [("old", 3000.0, 3000.0), ("new", 20.0, 400.0)]:
            initial = make_learner(source, norm, old, scale, bound, args.device)
            last, _, _, _ = SACLearner.load(ROOT / f"{variant}_offline_only.pt", device=args.device)
            result[variant] = {
                "initial": tail_buckets(initial, tail),
                "after_12000_actor_updates": tail_buckets(last, tail),
            }
        if (ROOT / "fresh_bc/offline_only.pt").exists():
            actor, norm, scale, _ = load_policy(FRESH)
            config = replace(
                old.config,
                actor_lr=1e-7,
                exploration_std=0.15,
                conservative_weight=0.0,
                whiten_actor=False,
                warmup_updates=3000,
                utd=1,
            )
            initial = SACLearner.from_bc(actor, norm, scale, config, old.reward_config, device=args.device)
            last, _, _, _ = SACLearner.load(ROOT / "fresh_bc/offline_only.pt", device=args.device)
            result["fresh"] = {
                "initial": tail_buckets(initial, tail),
                "after_12000_actor_updates": tail_buckets(last, tail),
            }
        atomic_json(ROOT / "paired_tail_buckets.json", result)
        return
    folder = ROOT / "fresh_bc"
    folder.mkdir(exist_ok=True)
    plant = json.loads(PLANT.read_text(encoding="utf-8"))
    actor, norm, scale, contract = load_policy(FRESH)
    assert scale.learning_scale_deg_s == 20.0 and scale.policy_limit_deg_s == 400.0
    config = replace(
        old.config,
        actor_lr=1e-7,
        exploration_std=0.15,
        conservative_weight=0.0,
        whiten_actor=False,
        warmup_updates=3000,
        utd=1,
    )
    learner = SACLearner.from_bc(actor, norm, scale, config, old.reward_config, device=args.device)
    learner._replay_rng.seed(456)
    assert learner.critic_version == 3
    training = ReplayBuffer(
        capacity=replay.capacity, reward_version=replay.reward_version, balanced=replay.balanced
    )
    for row in replay._rows[:split]:
        training.append(row)
    held = random.Random(42).sample(tail, 256)
    report = {
        "status": "running",
        "bc": str(FRESH),
        "bc_sha256": digest(FRESH),
        "replay_sha256": digest(REAL),
        "model_source_sha256": digest(REPO / "src/lerobot/force_rl/model.py"),
        "learner_source_sha256": digest(REPO / "src/lerobot/force_rl/learner.py"),
        "action": asdict(scale),
        "sac": asdict(config),
        "train_rows": split,
        "tail_rows": len(tail),
        "purge_ticks": 25,
        "verified_fast_path": verified_fast_updates(learner, training._rows),
        "checks": [],
    }
    started = time.monotonic()
    for step in range(15001):
        if step in {0, 4000, 6000, 9000, 12000, 15000}:
            check = measure(learner, plant, held)
            check["temporal_tail_buckets"] = tail_buckets(learner, tail)
            check["elapsed_s"] = time.monotonic() - started
            report["checks"].append(check)
            atomic_json(folder / "report.json", report)
            print(f"fresh: {step} critic steps, {check['actor_updates']} actor steps", flush=True)
        if step < 15000:
            learner.update(training)
    learner.save(
        folder / "offline_only.pt",
        replay,
        observation_contract=contract,
        progress={"offline_diagnostic": True, "hardware_not_validated": True, "training_replay_rows": split},
    )
    report["status"] = "complete"
    atomic_json(folder / "report.json", report)


if __name__ == "__main__":
    main()
