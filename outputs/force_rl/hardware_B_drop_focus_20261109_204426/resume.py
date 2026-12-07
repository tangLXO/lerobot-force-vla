"""Continue from the saved, disabled stale-force interruption."""

import argparse
import json
from pathlib import Path

import torch

from outputs.force_rl.hardware_live_damping_20261109_194916 import run as live

OUT = Path(__file__).resolve().parent


def main():
    [partial] = (OUT / "train").glob("*/run")
    result = json.loads((partial / "result.json").read_bytes())
    shutdown = result["shutdown_evidence"]
    assert shutdown["fault_disposition"]["reason"] == "stale_force"
    assert shutdown["fault_disposition"]["disabled_feedback_observed"] and shutdown["transport_closed"]
    saved = result["rl_final"]["rl"]["saved"]
    source, actor = Path(saved["path"]), Path(saved["deployment_path"])
    doc = torch.load(source, weights_only=True, mmap=True, map_location="cpu")
    assert doc["updates"] == saved["updates"] and doc["actor_updates"] == saved["actor_updates"]
    assert doc["reward_config"]["force_damping_weight"] == .2
    live.START_UPDATES = doc["updates"]
    live.START_ACTOR = doc["actor_updates"]
    live.START_REPLAY = len(doc["replay"]["rows"])
    del doc
    live.TRAIN = ((10, 15), (1, 45)) * 5
    settings = json.loads((source.parent / "config.json").read_bytes())
    root = OUT / "recovery"
    root.mkdir()
    path = live.run_stage(root / "train", settings, actor, source)
    result = json.loads(path.read_bytes())
    saved = result["rl_final"]["rl"]["saved"]
    assert saved["updates"] > live.START_UPDATES and saved["actor_updates"] > live.START_ACTOR
    trained = Path(saved["deployment_path"])
    live.emit("trained_checkpoint_saved", checkpoint=saved["path"], actor=str(trained),
              actor_hash=live.digest(trained), updates=saved["updates"], actor_updates=saved["actor_updates"])
    live.run_stage(root / "trained_B", settings, trained)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--operator-confirmed", action="store_true", required=True)
    parser.parse_args()
    main()
