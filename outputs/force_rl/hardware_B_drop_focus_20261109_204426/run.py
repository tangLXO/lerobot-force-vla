"""Resume B with more 10-to-1 hardware transitions and the same frozen test."""

import argparse
import json
from pathlib import Path

from outputs.force_rl.hardware_live_damping_20261109_194916 import run as live

OUT = Path(__file__).resolve().parent
PRIOR = OUT.parent / "hardware_live_damping_20261109_194916"


def main():
    previous = json.loads((PRIOR / "hardware_training_metrics.json").read_bytes())
    assert previous["frozen_after"]["complete"] and previous["frozen_after"]["exit_ok"]
    start = previous["training"]
    source, actor = Path(start["checkpoint"]), Path(start["deployment"])
    assert live.digest(actor) == previous["frozen_after"]["plan"]["sha256"]
    settings = json.loads((source.parent / "config.json").read_bytes())
    assert settings["reward"]["force_damping_weight"] == .2
    assert settings["session"]["evaluation_targets_N"] == list(live.TARGETS)
    assert settings["session"]["evaluation_hold_s"] == live.HOLD_S
    live.START_UPDATES = start["updates_after"]
    live.START_ACTOR = start["actor_updates_after"]
    live.START_REPLAY = start["replay_after"]
    live.TRAIN = ((5, 90), (3, 60)) + ((10, 15), (1, 45)) * 5
    result_path = live.run_stage(OUT / "train", settings, actor, source)
    result = json.loads(result_path.read_bytes())
    saved = result["rl_final"]["rl"]["saved"]
    assert saved["updates"] > live.START_UPDATES and saved["actor_updates"] > live.START_ACTOR
    trained = Path(saved["deployment_path"])
    live.emit("trained_checkpoint_saved", checkpoint=saved["path"], actor=str(trained),
              actor_hash=live.digest(trained), updates=saved["updates"], actor_updates=saved["actor_updates"])
    live.run_stage(OUT / "trained_B", settings, trained)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--operator-confirmed", action="store_true", required=True)
    parser.parse_args()
    main()
