"""Carry the good B checkpoint forward with the Actor's tick input at its training mean."""

import argparse
import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from diagnose import EARLY, LATE, OUT, stationary, windows
from lerobot.force_rl.learner import load_policy
from lerobot.force_rl.model import collate
from lerobot.force_rl.observations import STATE_FEATURES
from outputs.force_rl.hardware_live_damping_20261109_194916 import run as live


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def migrate(source, original_policy, original_bc, output, prior):
    bc = output / "run/rl/bc.pt"
    bc.parent.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(live.PRIOR / "reviewed.json", output / "reviewed.json")
    settings = json.loads((source.parent / "config.json").read_bytes())
    settings["model"]["actor_control_dt"] = False
    live.write_json(output / "config.json", settings)
    for original, destination in ((original_bc, bc), (original_policy, output / "deployment.pt"),
                                  (source, output / "last.pt")):
        value = torch.load(original, weights_only=True, mmap=True, map_location="cpu")
        value["model_config"]["actor_control_dt"] = False
        if original == source:
            progress = value["progress"]
            assert progress["bc_sha256"] == digest(original_bc)
            progress["bc_sha256"] = digest(bc)
            progress["actor_tick_input_migration"] = {
                "source_sha256": digest(source),
                "original_bc_sha256": digest(original_bc),
                "change": "Actor uses the training mean for the control tick input",
            }
            assert value["updates"] == prior["training"]["updates_after"] == 49952
            assert value["actor_updates"] == prior["training"]["actor_updates_after"] == 41486
            assert len(value["replay"]["rows"]) == prior["training"]["replay_after"] == 86221
        torch.save(value, destination)
        del value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    prior = json.loads((EARLY / "hardware_training_metrics.json").read_bytes())
    source = Path(prior["training"]["checkpoint"])
    original_policy = Path(prior["training"]["deployment"])
    original_bc = live.PRIOR / "run/rl/bc.pt"
    output = OUT / "prepared"
    if not args.verify_existing:
        migrate(source, original_policy, original_bc, output, prior)
    bc = output / "run/rl/bc.pt"
    settings = json.loads((output / "config.json").read_bytes())
    old = load_policy(original_policy)
    new = load_policy(output / "deployment.pt")
    assert old[1:4] == new[1:4] and not new[0].config.actor_control_dt
    assert all(torch.equal(v, new[0].state_dict()[k]) for k, v in old[0].state_dict().items())
    dt_index = STATE_FEATURES.index("dt_s")
    reference = old[1].state_mean[dt_index]
    [windows.RUN] = (LATE / "recovery/trained_B").glob("*/run")
    (burst,) = [o for o, row, _, _ in windows.load_windows() if row["tick_id"] == 11836]
    probe = [stationary(target, error) for target in (1., 3., 5., 10.) for error in (-.08, 0., .08)]
    probe.append(burst)
    batch = collate(probe, old[1])
    state = batch.state.clone()
    state[:, dt_index] = 0.
    with torch.inference_mode():
        default = np.array([old[2].denormalize(x) for x in old[0](replace(batch, state=state)).tolist()])
    actual = windows.infer(probe, new)
    matched = float(np.max(abs(default - actual)))
    assert matched < 1e-5, matched
    assert abs(actual[-1]) < 2., actual[-1]
    report = {
        "source_checkpoint": str(source), "source_sha256": digest(source),
        "migrated_sha256": digest(output / "last.pt"), "bc_sha256": digest(bc),
        "nominal_control_dt_ms": reference * 1000, "actor_weights_unchanged": True,
        "matched_reference_max_speed_delta_deg_s": matched,
        "3N_burst_original_speed_deg_s": float(windows.infer([burst], old)[0]),
        "3N_burst_corrected_speed_deg_s": float(actual[-1]),
        "action": settings["action"], "reward": settings["reward"],
    }
    live.write_json(output / "migration.json", report)
    print(json.dumps(report), flush=True)
