"""Paired offline SAC continuation with the original and doubled continuous force-error weights."""
import json
import time
from collections import Counter
from dataclasses import replace

import torch

from trace_audit import OLD, OUT, ROOT, RUN, verified
from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.learner import SACLearner, save_policy
from lerobot.force_rl.replay import ReplayBuffer
from lerobot.force_rl.reward import RewardConfig


def source_runs():
    return [RUN, OLD[2], *OLD[:2],
            *sorted(set(p.parent.parent for p in ROOT.glob("hardware_resume_20261109*/*/run/stream/manifest.json")) - {RUN})]


def migrate(replay, config, candidate):
    needed = {row.action_ns: row for row in replay._rows}
    assert len(needed) == len(replay)
    scores = {}
    sources = {}
    for run in source_runs():
        if not (run / "stream/control.jsonl").exists():
            continue
        manifest = json.loads((run / "stream/manifest.json").read_bytes())
        if not manifest["complete"] and run != OLD[2]:
            continue
        old_path = run / "rl/config.json"
        old = RLConfig.load(old_path).reward if old_path.exists() else config
        if old.error_band_n != config.error_band_n:
            # Historical source rewards used a different band width. Regenerate
            # the exact stored baseline reward from native timestamps and forces.
            import sys
            sys.path.insert(0, str(ROOT / "training_adjust_20261107"))
            from prepare_refinement import rescore
            _, rescored, _ = rescore(run, old, config)
            evidence = ((ns, result.reward, result.terms.error if result.terms is not None else 0.,
                         result.terms.raw if result.terms is not None else 0.,
                         result.terms.hold if result.terms is not None else 0.,
                         result.terminated, result.truncated)
                        for ns, (result, _) in rescored.items())
        else:
            def logged():
                for row in verified(run / "stream/control.jsonl", require_complete=run != OLD[2]):
                    for result in row.get("rl_reward", []):
                        if result["reward"] is None or result["start_ns"] not in needed:
                            continue
                        assert result["reward_version"] == config.version
                        terms = result["terms"]
                        yield (result["start_ns"], result["reward"], terms["error"] if terms else 0.,
                               terms["raw"] if terms else 0., terms["hold"] if terms else 0.,
                               result["terminated"], result["truncated"])
            evidence = logged()
        counts = Counter()
        maximum_difference = 0.
        for ns, reward, error_term, raw, hold, terminated, truncated in evidence:
            if ns not in needed:
                continue
            row = needed[ns]
            assert ns not in scores, ns
            difference = abs(row.reward - reward)
            maximum_difference = max(maximum_difference, difference)
            assert difference < 1e-7, (run, ns, difference, row.reward, reward)
            assert (row.terminated, row.truncated) == (terminated, truncated)
            new_raw = raw + error_term * (candidate.error_weight / config.error_weight - 1)
            cap, floor = candidate.normal_positive_cap, -candidate.normal_negative_bound
            scores[ns] = candidate.fault_reward if terminated else min(cap, max(floor, new_raw)) + hold
            counts["rows"] += 1
            counts["baseline_negative_clips"] += not terminated and raw < floor
            counts["candidate_negative_clips"] += not terminated and new_raw < floor
            counts["terminated"] += terminated
        sources[str(run)] = dict(counts, maximum_old_reward_difference=maximum_difference, manifest_complete=manifest["complete"])
        print(run.parent.name, sources[str(run)], flush=True)
        if len(scores) == len(needed):
            break
    unmatched = sorted(needed.keys() - scores.keys())
    if unmatched:
        (OUT / "unmatched.json").write_text(json.dumps(unmatched), encoding="utf-8")
        raise RuntimeError(f"Missing exact reward evidence for {len(unmatched)} of {len(needed)} transitions")
    modified = ReplayBuffer(reward_version=candidate.version, capacity=replay.capacity, balanced=replay.balanced)
    for row in replay._rows:
        modified.append(replace(row, reward=scores[row.action_ns], reward_version=candidate.version))
    assert replay.object_counts == modified.object_counts
    return modified, sources


def main():
    torch.set_num_threads(1)
    config = RLConfig.load(RUN / "rl/config.json")
    candidate = replace(config, reward=replace(config.reward, error_weight=2.0))
    assert candidate.reward.fault_reward == config.reward.fault_reward
    baseline, replay, contract, progress = SACLearner.load(RUN / "rl/last.pt", device="cuda")
    assert baseline.reward_version == config.reward.version and baseline.action_scale == config.action
    modified, sources = migrate(replay, config.reward, candidate.reward)
    other, duplicate, _, _ = SACLearner.load(RUN / "rl/last.pt", device="cuda")
    del duplicate
    other.reward_config, other.reward_version = candidate.reward, candidate.reward.version
    configs = {"continued_original": config, "continued_error2": candidate}
    peers = {"continued_original": (baseline, replay), "continued_error2": (other, modified)}
    report = {"reward_versions": {k: v.reward.version for k, v in configs.items()},
              "fault_reward": candidate.reward.fault_reward, "source_checkpoint": str(RUN / "rl/last.pt"),
              "matched_replay_rows": len(replay), "sources": sources,
              "change": {"error_weight": [1., 2.]}, "updates": []}
    report_file = OUT / "training_report.json"

    def save_report():
        report_file.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    save_report()
    before_actor = baseline.actor_updates
    start = time.monotonic()
    for i in range(3000):
        update_actor = i >= 1500
        metrics = {name: learner.update(rows, update_actor=update_actor)
                   for name, (learner, rows) in peers.items()}
        if (i + 1) % 250 == 0:
            record = {"steps": i + 1, "seconds": round(time.monotonic() - start, 2), "metrics": metrics}
            report["updates"].append(record)
            save_report()
            print(json.dumps(record), flush=True)
        if i == 1999:
            for name, (learner, _) in peers.items():
                save_policy(OUT / f"{name}_500_policy.pt", learner.actor, learner.normalization,
                            learner.action_scale, observation_contract=contract)
    for name, (learner, _) in peers.items():
        assert learner.actor_updates - before_actor == 1500
        save_policy(OUT / f"{name}_policy.pt", learner.actor, learner.normalization,
                    learner.action_scale, observation_contract=contract)
        configs[name].save(OUT / f"{name}_config.json")
    report["complete"] = True
    save_report()


if __name__ == "__main__":
    main()

