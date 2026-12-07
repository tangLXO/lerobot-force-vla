"""Frozen-Replay experiment using the production SAC update and a single rate input adapter."""

import json
import random
import time
from dataclasses import asdict, replace

import fresh_replay
import torch
from evaluate import digest
from native_identifiability import native_features
from rate_bc import CK, CONTRACT, OUT, REPO, rate_input, score, write
from relative_trial import ORIGINAL_OBSERVATION, peer

from lerobot.force_rl.learner import SACLearner, load_policy
from lerobot.force_rl.model import collate
from lerobot.force_rl.replay import ReplayBuffer

MARKS = {0, 3000, 4000, 6000, 9000, 12000, 15000}
FINAL = OUT / "OFFLINE_ONLY_rate_sac.pt"
ROLL = OUT / "rolling_training.pt"
REPORT = OUT / "sac_report.json"


def policy_observation(*args):
    """Feed the same rate adapter into synthetic closed-loop and static probes."""
    return rate_input(ORIGINAL_OBSERVATION(*args))


def q_buckets(learner, raw_rows):
    """Use physical targets for scoring, and transformed features only for inference."""
    used_collate = fresh_replay.collate
    fresh_replay.collate = lambda obs, norm, device: collate([rate_input(o) for o in obs], norm, device)
    try:
        return fresh_replay.tail_buckets(learner, raw_rows)
    finally:
        fresh_replay.collate = used_collate


def train():
    """Run production SAC on frozen original transitions and evaluate the final offline checkpoint."""
    torch.set_num_threads(1)
    original, replay, _, _ = SACLearner.load(peer.REAL)
    split = int(0.75 * len(replay))
    tail = replay._rows[split + 25 :]
    assert split == 15017 and len(tail) == 4981

    def transform(t):
        return replace(
            t, observation=rate_input(t.observation), next_observation=rate_input(t.next_observation)
        )

    held = [transform(t) for t in random.Random(42).sample(tail, 256)]
    plant = json.loads(peer.PLANT.read_bytes())
    sha = digest(CK)
    if ROLL.exists():
        learner, buffer, contract, progress = SACLearner.load(ROLL, device="cuda")
        assert contract == CONTRACT and progress["bc_sha256"] == sha
        report = json.loads(REPORT.read_bytes())
        report["checks"] = [x for x in report["checks"] if x["critic_updates"] <= learner.updates]
    else:
        actor, norm, scale, contract = load_policy(CK)
        assert contract == CONTRACT
        cfg = replace(
            original.config,
            actor_lr=1e-7,
            exploration_std=0.15,
            conservative_weight=0.0,
            whiten_actor=False,
            warmup_updates=3000,
            utd=1,
        )
        assert cfg.conservative_weight == 0 and not cfg.whiten_actor
        learner = SACLearner.from_bc(actor, norm, scale, cfg, original.reward_config, device="cuda")
        learner._replay_rng.seed(456)
        assert learner.critic_version == 3 and not learner.actor._mean_features_fitted
        buffer = ReplayBuffer(
            capacity=replay.capacity, reward_version=replay.reward_version, balanced=replay.balanced
        )
        missing = {"observation": 0, "next_observation": 0}
        for row in replay._rows[:split]:
            for field in missing:
                o = getattr(row, field)
                if o is not None and native_features(o) is None:
                    missing[field] += 1
            buffer.append(transform(row))
        report = {
            "status": "running",
            "bc_sha256": sha,
            "replay_sha256": digest(peer.REAL),
            "model_sha256": digest(REPO / "src/lerobot/force_rl/model.py"),
            "learner_sha256": digest(REPO / "src/lerobot/force_rl/learner.py"),
            "action": asdict(scale),
            "sac": asdict(cfg),
            "train_rows": len(buffer),
            "tail_rows": len(tail),
            "train_missing_rate": missing,
            "purge_ticks": 25,
            "checks": [],
            "config": "unchanged production SACLearner.update, replay seed 456, heldout seed 42, native-only rate adapter for observation and successor, original stored rewards and actions.",
        }
    peer.observation = policy_observation
    started = time.monotonic()
    try:
        while True:
            step = learner.updates
            if step in MARKS and (not report["checks"] or step > report["checks"][-1]["critic_updates"]):
                ck = peer.measure(learner, plant, held)
                ck["temporal_tail_buckets"] = q_buckets(learner, tail)
                ck["elapsed_this_process_s"] = time.monotonic() - started
                report["checks"].append(ck)
                write(REPORT, report)
                print(
                    step,
                    learner.actor_updates,
                    "segments",
                    len(ck["closed_loop"]["segments"]),
                    ck["closed_loop"]["failure"],
                    flush=True,
                )
            if step == 15000:
                break
            if step and step % 500 == 0:
                learner.save(
                    ROLL,
                    buffer,
                    observation_contract=contract,
                    progress={"bc_sha256": sha, "offline_representation_trial": True},
                )
            learner.update(buffer)
    finally:
        peer.observation = ORIGINAL_OBSERVATION
    assert learner.actor_updates == 12000 and learner.updates == 15000
    learner.save(
        FINAL,
        buffer,
        observation_contract=contract,
        progress={"bc_sha256": sha, "offline_representation_trial": True},
    )
    report["status"] = "complete"
    report["final_sha256"] = digest(FINAL)
    write(REPORT, report)
    if ROLL.exists():
        ROLL.unlink()
    score(FINAL)


if __name__ == "__main__":
    train()
