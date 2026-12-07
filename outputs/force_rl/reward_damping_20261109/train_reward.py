"""Paired reward-only continuation from the latest complete real checkpoint."""
import hashlib
import json
import sys
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT / "actor_critic_diagnosis_20261109"))
sys.path.insert(0, str(ROOT / "training_adjust_20261107"))
from observed_windows import RUN, PRIOR, verified
from trace_audit import OLD
from prepare_refinement import rescore
from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.learner import SACLearner, save_policy
from lerobot.force_rl.replay import ReplayBuffer

CHANGES = {"band_weight": .5, "late_weight": .5, "overshoot_weight": 6.}
CRITIC_ONLY = 1200
ACTOR_STEPS = 1800


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def migrate(replay, original, candidate):
    needed = {row.action_ns: row for row in replay._rows}
    assert len(needed) == len(replay)
    scores = {}
    audit = {}
    ratios = {"band": candidate.band_weight/original.band_weight - 1.,
              "late": candidate.late_weight/original.late_weight - 1.,
              "overshoot": candidate.overshoot_weight/original.overshoot_weight - 1.}
    for run in [RUN, PRIOR, OLD[2], *OLD[:2]]:
        manifest = json.loads((run / "stream/manifest.json").read_bytes())
        assert manifest["complete"] or run == OLD[2]
        source = RLConfig.load(run / "rl/config.json").reward if (run / "rl/config.json").exists() else original
        if source.error_band_n != original.error_band_n:
            # The early sessions used a different band. Rebuild their original
            # rewards from native Raw force first, as in the original migration.
            _, records, _ = rescore(run, source, original)
            evidence = (asdict(record) for ns, (record, _) in records.items() if ns in needed)
        else:
            def saved_records():
                for row in verified(run / "stream/control.jsonl", require_complete=run != OLD[2]):
                    for record in row.get("rl_reward", []):
                        if record["reward"] is not None and record["start_ns"] in needed:
                            yield record
            evidence = saved_records()
        counts = Counter()
        maximum_difference = 0.
        for record in evidence:
            assert record["reward_version"] == original.version
            ns = record["start_ns"]
            old = needed[ns]
            assert ns not in scores
            assert old.terminated == record["terminated"] and old.truncated == record["truncated"]
            assert old.bootstrap == record["bootstrap"]
            difference = abs(old.reward - record["reward"])
            maximum_difference = max(maximum_difference, difference)
            assert difference < 1e-7, (ns, difference)
            terms = record["terms"]
            if old.terminated:
                scores[ns] = candidate.fault_reward
            else:
                raw = terms["raw"] + sum(terms[k] * ratio for k, ratio in ratios.items())
                scores[ns] = min(candidate.normal_positive_cap, max(-candidate.normal_negative_bound, raw)) + terms["hold"]
                counts["new_clipped"] += raw != scores[ns] - terms["hold"] and (
                    raw > candidate.normal_positive_cap or raw < -candidate.normal_negative_bound)
            counts["rows"] += 1
            counts["faults"] += old.terminated
        audit[str(run)] = dict(counts, max_original_reward_delta=maximum_difference,
                               manifest_complete=manifest["complete"])
        print(run.parent.name, audit[str(run)], flush=True)
    assert len(scores) == len(replay), (len(scores), len(replay), sorted(needed.keys() - scores.keys())[:10])
    rescored = ReplayBuffer(reward_version=candidate.version, capacity=replay.capacity, balanced=replay.balanced)
    for row in replay._rows:
        rescored.append(replace(row, reward=scores[row.action_ns], reward_version=candidate.version))
    assert replay.object_counts == rescored.object_counts
    return rescored, audit


def main():
    torch.set_num_threads(1)
    source = RUN / "rl/last.pt"
    config = RLConfig.load(RUN / "rl/config.json")
    candidate_config = replace(config, reward=replace(config.reward, **CHANGES))
    assert config.reward.fault_reward == candidate_config.reward.fault_reward
    original, replay, contract, progress = SACLearner.load(source, device="cuda")
    candidate, duplicate, _, _ = SACLearner.load(source, device="cuda")
    del duplicate
    assert original.action_scale == config.action == candidate.action_scale
    adjusted, sources = migrate(replay, config.reward, candidate_config.reward)
    candidate.reward_config = candidate_config.reward
    candidate.reward_version = candidate_config.reward.version
    configs = {"same_reward": config, "damping_reward": candidate_config}
    peers = {"same_reward": (original, replay), "damping_reward": (candidate, adjusted)}
    report = {"source_checkpoint": str(source.resolve()), "source_sha256": digest(source),
              "reward_change": {k: [getattr(config.reward, k), v] for k, v in CHANGES.items()},
              "reward_versions": {k:v.reward.version for k,v in configs.items()},
              "action": asdict(config.action), "fault_reward": config.reward.fault_reward,
              "critic_only_steps": CRITIC_ONLY, "actor_steps": ACTOR_STEPS,
              "matched_replay_rows": len(replay), "sources": sources, "updates": []}
    report_path = OUT / "training_report.json"
    start = time.monotonic()
    for i in range(CRITIC_ONLY + ACTOR_STEPS):
        result = {name: learner.update(rows, update_actor=i >= CRITIC_ONLY)
                  for name, (learner, rows) in peers.items()}
        if (i + 1) % 300 == 0 or i + 1 == CRITIC_ONLY + ACTOR_STEPS:
            state = {"steps": i+1, "elapsed_s": time.monotonic()-start, "learners": result}
            report["updates"].append(state)
            report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            print(json.dumps(state), flush=True)
    for name, (learner, rows) in peers.items():
        policy_contract = dict(contract, sac_updates=learner.updates, sac_actor_updates=learner.actor_updates)
        save_policy(OUT / (name + "_policy.pt"), learner.actor, learner.normalization,
                    learner.action_scale, observation_contract=policy_contract)
        configs[name].save(OUT / (name + "_config.json"))
    candidate_progress = dict(progress)
    candidate_progress["pending_update_batches"] = max(0, progress["pending_update_batches"] - CRITIC_ONLY - ACTOR_STEPS)
    candidate_progress["offline_reward_continuation"] = {
        "source_sha256": report["source_sha256"], "old_reward_version": config.reward.version,
        "new_reward_version": candidate_config.reward.version, "weights": CHANGES, "matched_replay_rows": len(adjusted),
        "critic_only_steps": CRITIC_ONLY, "actor_steps": ACTOR_STEPS, "scope": "offline_experiment",
    }
    destination = OUT / "damping_reward_last.pt"
    candidate.save(destination, adjusted, observation_contract=contract, progress=candidate_progress)
    report["candidate_checkpoint"] = str(destination.resolve())
    report["candidate_sha256"] = digest(destination)
    report["complete"] = True
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("Completed paired offline continuation", flush=True)


if __name__ == "__main__":
    main()
