"""Continue SAC from an existing physical-experience checkpoint, offline."""

import argparse
import hashlib
import json
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from lerobot.force_rl.learner import SACLearner, load_policy, save_policy
from lerobot.force_rl.replay import ReplayBuffer
from lerobot.force_rl.reward import RewardConfig


OUT = Path(__file__).resolve().parent
FROZEN = OUT.parent / "offline_freeze_20261110_01/frozen/balanced"
STOP = OUT.parent / "matched_repeat_20261110_01/STOP"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_report(path, report):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


class FocusedReplay:
    """Retain general coverage while sampling more near-band, low-force transitions."""

    def __init__(self, replay, fraction):
        self.replay = replay
        self.reward_version = replay.reward_version
        self.fraction = fraction
        self.groups = {1.0: [], 3.0: []}
        for row in replay._rows:
            target, error = row.observation.state[:2]
            if target in self.groups and abs(error) <= 0.25 and row.bootstrap:
                self.groups[target].append(row)
        if not all(self.groups.values()):
            raise ValueError("Focused replay requires supported 1 N and 3 N samples")

    def __len__(self):
        return len(self.replay)

    def sample(self, size, rng):
        focused = round(size * self.fraction)
        rows = self.replay.sample(size - focused, rng)
        for index, group in enumerate(self.groups.values()):
            rows.extend(rng.choices(group, k=focused // 2 + (index < focused % 2)))
        rng.shuffle(rows)
        return rows


def main(args):
    if not STOP.is_file():
        raise RuntimeError("Expected experiment stop marker is absent")
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training batch")
    folder = OUT / args.round
    folder.mkdir(exist_ok=False)
    source = args.source.resolve()
    learner, replay, contract, progress = SACLearner.load(source, device="cuda")
    if source == (FROZEN / "training/last.pt").resolve():
        frozen_actor, norm, scale, _ = load_policy(FROZEN / "deployment.pt")
        assert norm == learner.normalization and scale == learner.action_scale
        assert all(torch.equal(value, learner.actor.state_dict()[key].cpu())
                   for key, value in frozen_actor.state_dict().items())
    start_critic, start_actor = learner.updates, learner.actor_updates
    changes = learner.resume_optimization(replace(
        learner.config,
        actor_lr=learner.config.actor_lr if args.actor_lr is None else args.actor_lr,
    ))
    source_hash = digest(source)
    label_audit = None
    if args.reward_labels:
        labels = json.loads(args.reward_labels.read_bytes())
        assert labels["source_sha256"] == source_hash and labels["old_version"] == replay.reward_version
        reward = RewardConfig(**labels["new_reward"])
        assert reward.version == labels["new_version"] and len(replay) == labels["matched"]
        adjusted = ReplayBuffer(reward_version=reward.version, capacity=replay.capacity, balanced=replay.balanced)
        for row in replay._rows:
            adjusted.append(replace(row, reward=labels["scores"][str(row.action_ns)], reward_version=reward.version))
        learner.reward_config = reward
        learner.reward_version = reward.version
        replay = adjusted
        label_audit = {key: labels[key] for key in ("old_version", "new_version", "matched", "changed", "old_label_max_abs_error")}
        label_audit["file"] = str(args.reward_labels.resolve())
        label_audit["sha256"] = digest(args.reward_labels)
    sampler = FocusedReplay(replay, args.focus) if args.focus else replay
    report = {
        "source": str(source), "source_sha256": source_hash, "device": torch.cuda.get_device_name(),
        "replay_rows": len(replay), "replay_targets": dict(Counter(float(r.observation.state[0]) for r in replay._rows)),
        "terminal_rows": sum(r.terminated for r in replay._rows),
        "reward_version": replay.reward_version, "reward": asdict(learner.reward_config),
        "sac": asdict(learner.config), "optimization_changes": changes, "focused_batch_fraction": args.focus,
        "focused_rows": {str(key): len(rows) for key, rows in sampler.groups.items()} if args.focus else {},
        "start_critic_updates": start_critic, "start_actor_updates": start_actor,
        "planned_updates": args.steps, "critic_only_updates": args.critic_only, "reward_relabel": label_audit,
        "updates": [], "status": "running",
    }
    report_path = folder / "training.json"
    write_report(report_path, report)
    print(json.dumps({"round": args.round, "replay": len(replay), "updates": start_critic,
                      "actor_updates": start_actor, "changes": changes, "focus": args.focus}), flush=True)
    start = time.monotonic()
    block = []
    for step in range(1, args.steps + 1):
        block.append(learner.update(sampler, update_actor=step > args.critic_only))
        if step % 100 == 0 or step == args.steps:
            item = {"step": step, "elapsed_s": time.monotonic() - start, **block[-1]}
            item["median_critic_loss"] = float(np.median([m["critic_loss"] for m in block]))
            report["updates"].append(item)
            write_report(report_path, report)
            print(json.dumps(item, allow_nan=False), flush=True)
            block.clear()
        if (step % args.snapshot == 0 and step > args.critic_only) or step == args.steps:
            save_policy(folder / f"actor_{step:04}.pt", learner.actor, learner.normalization,
                        learner.action_scale, observation_contract={**contract, "sac_updates": learner.updates,
                        "sac_actor_updates": learner.actor_updates, "warmup_updates": learner.config.warmup_updates})
    continuation = dict(progress)
    continuation["offline_frontier_rounds"] = [*progress.get("offline_frontier_rounds", []), {
        "round": args.round, "source_sha256": report["source_sha256"],
        "critic_updates": learner.updates - start_critic, "actor_updates": learner.actor_updates - start_actor,
        "focused_batch_fraction": args.focus, "optimization_changes": changes, "reward_relabel": label_audit,
    }]
    if "pending_update_batches" in continuation:
        continuation["pending_update_batches"] = max(0, continuation["pending_update_batches"] - args.steps)
    checkpoint = folder / "last.pt"
    learner.save(checkpoint, replay, observation_contract=contract, progress=continuation)
    report.update(status="complete", checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
                  critic_updates=learner.updates - start_critic, actor_updates=learner.actor_updates - start_actor)
    write_report(report_path, report)
    print(json.dumps({"round": args.round, "status": "complete", "checkpoint": str(checkpoint)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", required=True)
    parser.add_argument("--source", type=Path, default=FROZEN / "training/last.pt")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--snapshot", type=int, default=400)
    parser.add_argument("--focus", type=float, default=0.0)
    parser.add_argument("--actor-lr", type=float)
    parser.add_argument("--critic-only", type=int, default=0)
    parser.add_argument("--reward-labels", type=Path)
    options = parser.parse_args()
    if options.steps <= 0 or options.snapshot <= 0 or not 0 <= options.focus < 1:
        parser.error("Updates and snapshot interval must be positive, and focus must be in [0, 1)")
    if not 0 <= options.critic_only < options.steps:
        parser.error("Critic-only steps must be shorter than the complete run")
    main(options)
