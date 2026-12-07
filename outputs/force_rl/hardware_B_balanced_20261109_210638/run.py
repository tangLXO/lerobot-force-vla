"""Train the corrected B with interleaved holds, then repeat the matched test."""

import argparse
import json
from pathlib import Path

from outputs.force_rl.hardware_live_damping_20261109_194916 import run as live

OUT = Path(__file__).resolve().parent


def main():
    prior = OUT / "prepared"
    proof = json.loads((prior / "migration.json").read_bytes())
    source, actor = prior / "last.pt", prior / "deployment.pt"
    assert live.digest(source) == proof["migrated_sha256"]
    settings = json.loads((prior / "config.json").read_bytes())
    assert not settings["model"]["actor_control_dt"]
    assert settings["action"] == proof["action"] and settings["reward"] == proof["reward"]
    live.PRIOR = prior
    live.START_UPDATES = 49952
    live.START_ACTOR = 41486
    live.START_REPLAY = 86221
    live.TRAIN = ((5, 45), (3, 45), (10, 15), (1, 45)) * 3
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
