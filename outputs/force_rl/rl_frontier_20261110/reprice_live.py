"""Migrate live01's complete replay to a stronger out-of-band time penalty."""

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import torch

from lerobot.force_rl.learner import _atomic_save
from lerobot.force_rl.report import _Raw
from lerobot.force_rl.reward import RewardConfig, RewardTracker

from train import OUT, digest, write_report


sys.path.insert(0, str(OUT.parent / "actor_critic_diagnosis_20261109"))
from observed_windows import PRIOR, RUN, verified
from trace_audit import OLD


def read(path):
    return json.loads(path.read_bytes())


def main():
    torch.set_num_threads(1)
    live = read(OUT / "live01/training_summary.json")
    source = Path(live["checkpoint"])
    assert digest(source) == live["checkpoint_sha256"]
    checkpoint = torch.load(source, map_location="cpu", mmap=True, weights_only=True)
    before = RewardConfig(**checkpoint["reward_config"])
    assert before.late_weight == 1.0 and before.version == checkpoint["reward_version"]
    after = replace(before, late_weight=2.0)
    rows = checkpoint["replay"]["rows"]
    indexed = {row["action_ns"]: row for row in rows}
    assert len(rows) == len(indexed) == live["replay_rows"] and None not in indexed
    assert not any(row["terminated"] for row in rows)
    seen = set()
    maximum_error = 0.0
    affected = 0
    sources = []

    def reprice(record, terms):
        nonlocal maximum_error, affected
        stamp = record["start_ns"]
        if stamp not in indexed:
            return
        assert stamp not in seen and terms is not None
        row = indexed[stamp]
        assert row["reward_version"] == before.version
        assert (row["terminated"], row["truncated"]) == (record["terminated"], record["truncated"])
        old = terms["clipped"] + terms["hold"]
        error = abs(old - row["reward"])
        assert error < 1e-7, (stamp, error, old, row["reward"])
        maximum_error = max(maximum_error, error)
        raw = terms["raw"] - (after.late_weight - before.late_weight) * terms["late_fraction"] * terms["time_scale"]
        new = min(after.normal_positive_cap, max(-after.normal_negative_bound, raw)) + terms["hold"]
        affected += abs(new - old) > 1e-9
        row["reward"] = new
        row["reward_version"] = after.version
        seen.add(stamp)

    for run in (RUN, PRIOR, OLD[2], *OLD[:2]):
        stream = run / "stream"
        manifest = read(stream / "manifest.json")
        complete = run != OLD[2]
        raw = _Raw(verified(stream / "raw_force.jsonl", require_complete=complete), manifest["metadata"])
        assert raw.rejected == 0
        tracker = RewardTracker(before)
        epoch = segment = None
        start_count = len(seen)
        for row in verified(stream / "control.jsonl", require_complete=complete):
            if row.get("epoch") != epoch:
                epoch, segment = row.get("epoch"), None
                tracker.reset_episode()
            for record in row.get("rl_reward", []):
                start, end = record["start_ns"], record["end_ns"]
                evidence = record["evidence"]
                key = record["target_n"], evidence["segment_start_ns"], evidence["direction"]
                if key != segment:
                    tracker.start_segment(*key)
                    segment = key
                value = tracker.score(start, end, raw.between(start - before.sample_lookback_ns, end),
                    applied_action=evidence["applied_action"], previous_action=evidence["previous_action"],
                    safety_intervened=evidence["safety_intervened"], fault_reason=record["fault_reason"],
                    fault_timestamp_ns=record["fault_timestamp_ns"], truncated=record["truncated"],
                    observation_available=evidence["observation_available"], attributed=evidence.get("attributed", True))
                if start in indexed:
                    assert value is not None and value.reward is not None and value.terms is not None
                    reprice(record, asdict(value.terms))
        sources.append({"stream": str(stream), "rows": len(seen) - start_count, "files": manifest["files"]})
        print(json.dumps({"source": run.parent.name, "matched_total": len(seen)}), flush=True)
        del raw

    recent = []
    for name in ("hardware_live_damping_20261109_194916", "hardware_B_balanced_20261109_210638"):
        training = read(OUT.parent / name / "hardware_training_metrics.json")["training"]
        recent.append(Path(training["checkpoint"]).parents[1])
    recent.append(source.parents[1])
    for run in recent:
        stream = run / "stream"
        manifest = read(stream / "manifest.json")
        start_count = len(seen)
        for row in verified(stream / "control.jsonl"):
            for record in row.get("rl_reward", []):
                if record["start_ns"] in indexed:
                    assert record["reward_version"] == before.version
                    assert abs(record["reward"] - indexed[record["start_ns"]]["reward"]) < 1e-7
                    reprice(record, record["terms"])
        sources.append({"stream": str(stream), "rows": len(seen) - start_count,
                        "files": {"control.jsonl": manifest["files"]["control.jsonl"]}})
        print(json.dumps({"source": run.parent.name, "matched_total": len(seen)}), flush=True)
    assert seen == indexed.keys() and affected > 0, (len(seen), len(indexed))
    checkpoint["reward_config"] = asdict(after)
    checkpoint["reward_version"] = after.version
    checkpoint["replay"]["reward_version"] = after.version
    receipt = {"source": str(source), "source_sha256": live["checkpoint_sha256"],
               "old_version": before.version, "new_version": after.version,
               "late_weight": [before.late_weight, after.late_weight], "matched_rows": len(seen),
               "rewards_changed": affected, "max_original_reward_error": maximum_error}
    checkpoint["progress"]["live_late_reward_migration"] = receipt
    destination = OUT / "live02_seed"
    destination.mkdir(exist_ok=False)
    derived = destination / "last.pt"
    _atomic_save(derived, checkpoint)
    receipt.update(checkpoint=str(derived), checkpoint_sha256=digest(derived), sources=sources)
    write_report(destination / "migration.json", receipt)
    print(json.dumps({key: value for key, value in receipt.items() if key != "sources"}), flush=True)


if __name__ == "__main__":
    main()
