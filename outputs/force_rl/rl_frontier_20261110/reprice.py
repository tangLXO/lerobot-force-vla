"""Increase the existing rate penalty from 0.2 to 0.5 using auditable labels."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.reward import RewardConfig

from probe import verified_lines
from train import OUT, digest, write_report


def main():
    source = OUT / "round02_focus/last.pt"
    data = torch.load(source, map_location="cpu", mmap=True, weights_only=True)
    before = RewardConfig(**data["reward_config"])
    assert before.force_damping_weight == 0.2
    after = replace(before, force_damping_weight=0.5)
    original = {row["action_ns"]: row["reward"] for row in data["replay"]["rows"]}
    assert len(original) == len(data["replay"]["rows"]) and None not in original
    assert not any(row["terminated"] for row in data["replay"]["rows"])
    del data
    historical = OUT.parent / "force_rate_damping_20261109"
    assert RLConfig.load(historical / "seed_42/B_config.json").reward == before
    assert RLConfig.load(historical / "seed_42/C_config.json").reward == after
    cache_path = historical / "rescore.pt"
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    assert cache["provenance"]["versions"]["B"] == before.version
    assert cache["provenance"]["versions"]["C"] == after.version
    scores = {}
    max_error = 0.0
    for stamp, values in cache["scores"].items():
        if stamp in original:
            error = abs(values["B"] - original[stamp])
            assert error < 1e-7, (stamp, error)
            max_error = max(max_error, error)
            scores[stamp] = values["C"]
    provenance = [{"file": str(cache_path), "sha256": digest(cache_path), "matched": len(scores)}]
    for name in ("hardware_live_damping_20261109_194916", "hardware_B_balanced_20261109_210638"):
        training = json.loads((OUT.parent / name / "hardware_training_metrics.json").read_bytes())["training"]
        stream = Path(training["checkpoint"]).parents[1] / "stream"
        manifest = json.loads((stream / "manifest.json").read_bytes())
        assert manifest["complete"]
        description = manifest["files"]["control.jsonl"]
        matched = 0
        for row in verified_lines(stream / "control.jsonl", description):
            for record in row.get("rl_reward", []):
                stamp = record["start_ns"]
                if stamp not in original:
                    continue
                assert stamp not in scores and record["reward_version"] == before.version
                assert not record["terminated"] and record["terms"] is not None
                terms = record["terms"]
                assert abs(terms["clipped"] + terms["hold"] - original[stamp]) < 1e-7
                error = abs(record["reward"] - original[stamp])
                assert error < 1e-7, (stamp, error)
                max_error = max(max_error, error)
                raw = terms["raw"] + (after.force_damping_weight / before.force_damping_weight - 1) * terms["damping"]
                scores[stamp] = min(after.normal_positive_cap, max(-after.normal_negative_bound, raw)) + terms["hold"]
                matched += 1
        provenance.append({"file": str(stream / "control.jsonl"), "sha256": description["sha256"], "matched": matched})
    assert scores.keys() == original.keys(), (len(scores), len(original))
    assert all(reward <= original[stamp] + 1e-7 for stamp, reward in scores.items())
    changed = sum(abs(scores[k] - v) > 1e-9 for k, v in original.items())
    write_report(OUT / "reward_0p5.json", {"source_sha256": digest(source), "old_version": before.version,
                 "new_reward": asdict(after), "new_version": after.version, "matched": len(scores),
                 "changed": changed, "old_label_max_abs_error": max_error, "sources": provenance, "scores": scores})
    print(json.dumps({"matched": len(scores), "changed": changed, "max_original_label_error": max_error,
                      "counts_by_source": [row["matched"] for row in provenance]}), flush=True)


if __name__ == "__main__":
    main()
