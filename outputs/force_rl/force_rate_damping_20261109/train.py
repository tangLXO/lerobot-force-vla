"""Reprice recorded transitions and run the paired force-rate ablation."""
import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT / "actor_critic_diagnosis_20261109"))
from observed_windows import RUN, PRIOR, verified
from trace_audit import OLD
from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.learner import SACLearner, load_policy, save_policy
from lerobot.force_rl.replay import ReplayBuffer
from lerobot.force_rl.report import _Raw
from lerobot.force_rl.reward import RewardTracker

CENTER = ROOT / "actor_critic_diagnosis_20261109/actor_centered_policy.pt"
HOLDOUT = ROOT / "hardware_strategy_validation_20261109_124241/b06d6258db924e0da8c28beca4b5e713/run"
WEIGHTS = {"A": 0., "B": .2, "C": .5}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def migrate(replay, configs):
    needed = {row.action_ns: row for row in replay._rows}
    assert len(needed) == len(replay)
    assert not any(row.get("send_start_ns") in needed for row in verified(HOLDOUT / "stream/control.jsonl"))
    results = {}
    summaries = {}
    for run in [RUN, PRIOR, OLD[2], *OLD[:2]]:
        stream = run / "stream"
        metadata = json.loads((stream / "manifest.json").read_bytes())
        complete = run != OLD[2]
        raw = _Raw(verified(stream / "raw_force.jsonl", require_complete=complete), metadata["metadata"])
        assert raw.rejected == 0
        trackers = {key: RewardTracker(cfg.reward) for key, cfg in configs.items()}
        lookback = max(cfg.reward.sample_lookback_ns for cfg in configs.values())
        epoch = segment = None
        summary = defaultdict(int)
        cost_groups = defaultdict(lambda: defaultdict(list))
        for row in verified(stream / "control.jsonl", require_complete=complete):
            if row.get("epoch") != epoch:
                epoch, segment = row.get("epoch"), None
                for tracker in trackers.values():
                    tracker.reset_episode()
            for record in row.get("rl_reward", []):
                start, end = record["start_ns"], record["end_ns"]
                ev = record["evidence"]
                key = (record["target_n"], ev["segment_start_ns"], ev["direction"])
                if key != segment:
                    for tracker in trackers.values():
                        tracker.start_segment(*key)
                    segment = key
                points = raw.between(start - lookback, end)
                scored = {name: tracker.score(
                    start, end, points, applied_action=ev["applied_action"],
                    previous_action=ev["previous_action"], safety_intervened=ev["safety_intervened"],
                    fault_reason=record["fault_reason"], fault_timestamp_ns=record["fault_timestamp_ns"],
                    truncated=record["truncated"], observation_available=ev["observation_available"],
                    attributed=ev.get("attributed", True),
                ) for name, tracker in trackers.items()}
                if start not in needed:
                    continue
                old = needed[start]
                assert start not in results
                assert all(item is not None and item.reward is not None for item in scored.values()), (run, start)
                delta = abs(scored["A"].reward - old.reward)
                assert delta < 1e-7, (run, start, delta, scored["A"].reward, old.reward)
                summary["baseline_max_abs_delta"] = max(summary["baseline_max_abs_delta"], delta)
                group = (
                    "near_1_or_3N" if key[0] in (1., 3.) and abs(old.observation.state[1]) <= .25
                    else "far_error_over_1N" if abs(old.observation.state[1]) >= 1.
                    else "other"
                )
                results[start] = {}
                for name, item in scored.items():
                    assert (item.terminated, item.truncated, item.bootstrap) == (
                        old.terminated, old.truncated, old.bootstrap
                    )
                    results[start][name] = item.reward
                    if item.terms:
                        summary[name + "_clipped"] += item.terms.raw != item.terms.clipped
                        cost_groups[group][name].append(-item.terms.damping)
                summary["rows"] += 1
                summary["faults"] += old.terminated
        summaries[str(run)] = {
            **summary, "manifest_complete": metadata["complete"],
            "damping_mean_by_group": {
                group: {name: sum(cost) / len(cost) for name, cost in values.items()}
                for group, values in cost_groups.items()
            }
        }
        print(run.parent.name, summaries[str(run)], flush=True)
    assert len(results) == len(replay), (len(results), len(replay))
    return results, summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arms", nargs="+", choices=tuple(WEIGHTS), default=list(WEIGHTS))
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = RUN / "rl/last.pt"
    base = RLConfig.load(RUN / "rl/config.json")
    configs = {name: replace(base, reward=replace(base.reward, force_damping_weight=weight))
               for name, weight in WEIGHTS.items()}
    actor, norm, scale, _ = load_policy(CENTER)
    assert scale == base.action
    folder = OUT / f"seed_{args.seed}"
    folder.mkdir(exist_ok=True)
    learners = {}
    original, replay, contract, progress = SACLearner.load(source, device="cuda")
    cache = OUT / "rescore.pt"
    provenance = {"source": digest(source), "versions": {k: v.reward.version for k, v in configs.items()}}
    if cache.exists():
        saved = torch.load(cache, weights_only=True)
        assert saved["provenance"] == provenance
        scores, summaries = saved["scores"], saved["summaries"]
    else:
        scores, summaries = migrate(replay, configs)
        torch.save(dict(provenance=provenance, scores=scores, summaries=summaries), cache)
    report = dict(provenance, seed=args.seed, matched_rows=len(scores), sources=summaries,
                  centered_sha256=digest(CENTER), action=asdict(scale), updates=[])
    for name in args.arms:
        learner, duplicate, _, _ = SACLearner.load(source, device="cuda")
        del duplicate
        assert learner.normalization == norm
        learner.actor.load_state_dict(actor.state_dict())
        learner.actor_optimizer = torch.optim.Adam(learner.actor.parameters(), lr=base.sac.actor_lr)
        learner._replay_rng.seed(args.seed)
        learner._torch_rng.manual_seed(args.seed)
        learner._cql_rng.manual_seed(args.seed)
        learner.reward_config = configs[name].reward
        learner.reward_version = configs[name].reward.version
        adjusted = ReplayBuffer(reward_version=learner.reward_version, capacity=replay.capacity,
                                balanced=replay.balanced)
        for row in replay._rows:
            adjusted.append(replace(row, reward=scores[row.action_ns][name], reward_version=learner.reward_version))
        learners[name] = learner, adjusted
        configs[name].save(folder / f"{name}_config.json")
        save_policy(folder / f"{name}_actor0.pt", learner.actor, norm, scale, observation_contract=contract)
    del original, replay
    start = time.monotonic()
    for index in range(3000):
        stage = {name: learner.update(rows, update_actor=index >= 1500)
                 for name, (learner, rows) in learners.items()}
        count = index + 1
        if count % 300 == 0 or count in (2000, 3000):
            entry = dict(updates=count, elapsed_s=time.monotonic() - start, metrics=stage)
            report["updates"].append(entry)
            write_json(folder / "training_report.json", report)
            print(count, round(entry["elapsed_s"], 1), {k: round(v["critic_loss"], 3) for k, v in stage.items()}, flush=True)
        if count in (2000, 3000):
            for name, (learner, rows) in learners.items():
                policy_contract = dict(contract, sac_updates=learner.updates, sac_actor_updates=learner.actor_updates)
                save_policy(folder / f"{name}_actor{count-1500}.pt", learner.actor, norm, scale,
                            observation_contract=policy_contract)
    for name, (learner, rows) in learners.items():
        continuation = dict(progress, pending_update_batches=max(0, progress["pending_update_batches"] - 3000))
        continuation["force_rate_ablation"] = {
            "source_sha256": provenance["source"], "centered_sha256": report["centered_sha256"],
            "seed": args.seed, "arm": name, "critic_only_updates": 1500, "actor_updates": 1500,
        }
        learner.save(folder / f"{name}_last.pt", rows, observation_contract=contract, progress=continuation)
    report["complete"] = True
    write_json(folder / "training_report.json", report)


if __name__ == "__main__":
    main()
