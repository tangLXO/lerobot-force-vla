"""Audit the saved online updates, then compare measured frozen traces."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

from outputs.force_rl.hardware_long_validation_20261109_190715 import measure as metrics
from compare_trace import read_stream

OUT = Path(__file__).resolve().parent
BASE = OUT.parent / "hardware_long_validation_20261109_190715/hardware_metrics.json"
SOURCE = OUT.parent / "force_rate_damping_20261109/seed_42/B_last.pt"


def training():
    [run] = (OUT / "train").glob("*/run")
    result = json.loads((run / "result.json").read_bytes())
    manifest = json.loads((run / "stream/manifest.json").read_bytes())
    assert manifest["complete"] and result["valid"]
    shutdown = result["shutdown_evidence"]
    assert shutdown["transport_closed"] and shutdown["fault_disposition"]["disabled_feedback_observed"]
    saved = result["rl_final"]["rl"]["saved"]
    old = torch.load(SOURCE, weights_only=True, mmap=True, map_location="cpu")
    new = torch.load(saved["path"], weights_only=True, mmap=True, map_location="cpu")
    old_rows, new_rows = old["replay"]["rows"], new["replay"]["rows"]
    assert len(new_rows) > len(old_rows)
    assert old["reward_version"] == new["reward_version"]
    assert all(a["action_ns"] == b["action_ns"] and a["reward"] == b["reward"]
               for a, b in zip(old_rows, new_rows))
    kept = {r["action_ns"]: r for r in new_rows[len(old_rows):]}
    assert len(kept) == len(new_rows) - len(old_rows)
    real_rows_by_target = Counter()
    damped_by_target = Counter()
    damping_sum = Counter()
    train_model = Counter()
    for row in read_stream(run):
        info = row.get("rl", {})
        if info.get("stage") == "train" and row["send_status"] == "submitted":
            train_model[info["model"]] += 1
        for audit in row.get("rl_reward", []):
            match = kept.pop(audit["start_ns"], None)
            if match is None:
                continue
            assert (match["reward"], match["reward_version"]) == (audit["reward"], audit["reward_version"])
            target = str(audit["target_n"])
            real_rows_by_target[target] += 1
            if audit["terms"] and audit["terms"]["damping"] < 0:
                damped_by_target[target] += 1
                damping_sum[target] -= audit["terms"]["damping"]
    assert not kept, len(kept)
    raw = manifest["files"]["raw_force.jsonl"]
    with (run / "stream/raw_force.jsonl").open("rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == raw["sha256"]
    return {
        "updates_before": old["updates"], "updates_after": new["updates"],
        "actor_updates_before": old["actor_updates"], "actor_updates_after": new["actor_updates"],
        "replay_before": len(old_rows), "replay_after": len(new_rows), "new_rows_by_target": real_rows_by_target,
        "new_rows_with_damping": damped_by_target, "damping_sum_by_target": damping_sum,
        "train_action_models": train_model, "checkpoint": saved["path"], "deployment": saved["deployment_path"],
        "raw_count": raw["rows"], "shutdown": shutdown, "hardware_result": result["statistics"],
        "pending_updates_before": old["progress"]["pending_update_batches"],
        "pending_updates_after": new["progress"]["pending_update_batches"],
    }


if __name__ == "__main__":
    metrics.OUT = OUT
    previous = json.loads(BASE.read_bytes())["B"]["stages"]
    report = {"training": training(), "frozen_after": metrics.measure("trained_B"),
              "frozen_before": previous["B"], "I-P_reference": previous["I-P"]}
    destination = OUT / "hardware_training_metrics.json"
    destination.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(destination)
