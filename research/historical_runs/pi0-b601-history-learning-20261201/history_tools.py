"""Native causal B601 windows and the shared initial conditions for the history comparison."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from comparison import (
    CORPUS,
    INDEX,
    PROJECT,
    learned_tensors,
    load_base,
    sample_table,
    tensor_hash,
)
from lerobot.datasets.sensor_window import SensorStreamReader, SensorWindow
from lerobot.policies.pi0.tactile_history import NativeForceHistoryEncoder
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
CONTROL = PROJECT / "runs/pi0-b601-release-sampling-20261201"
PROBE = PROJECT / "runs/pi0-b601-history-20261201"
INIT_ENCODER = PROBE / "history_encoder.safetensors"
SCHEDULE_SHA = "690e9b955ab08f0d8102ebff9b982e16d7e354a0e738f609f949c880e2870936"
INIT_SHA = "def3b887a90c90d5147a43db1391177e1aa12f9c53b8ac58eb18b410876c6883"


def open_model(cfg, train_stats):
    policy = load_base(cfg)
    base_hash = tensor_hash(learned_tensors(policy))
    assert (
        base_hash
        == json.loads((CONTROL / "new_train.json").read_text())["initial_parameter_sha"]
    )
    initial = load_file(INIT_ENCODER)
    assert hashlib.sha256(INIT_ENCODER.read_bytes()).hexdigest() == INIT_SHA
    mean, std = (
        torch.as_tensor(train_stats["observation.tactile"][k]).float()
        for k in ("mean", "std")
    )
    with torch.random.fork_rng(devices=[]):
        encoder = NativeForceHistoryEncoder(
            mean, std, 1e-8, policy.model.state_proj.out_features
        )
    torch.testing.assert_close(encoder.mean, initial["mean"], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(
        encoder.denominator, initial["denominator"], rtol=1e-6, atol=1e-6
    )
    encoder.load_state_dict(initial)
    policy.history_encoder = encoder.to("cuda")
    return policy, base_hash


class NativeWindows:
    def __init__(self, uids):
        entries = {e["run_uid"]: e for e in sample_table(INDEX)}
        self.readers = {}
        self.entries = {uid: entries[uid] for uid in uids}

    def get(self, uid, number, current):
        e = self.entries[uid]
        if uid not in self.readers:
            reader = SensorStreamReader(
                CORPUS / e["root"],
                instance="gripper_force",
                episode_uid=e["episode_uid"],
            )
            names = [
                f["name"]
                for f in reader.manifest["streams"]["gripper_force"][
                    "semantic_features"
                ]
            ]
            assert names == ["left.normal_force", "right.normal_force"]
            self.readers[uid] = reader
        reader = self.readers[uid]
        anchor = int(reader.frame_anchor(e["episode_index"], number))
        # get_window(None) retains native invalid rows and enforces the episode boundary and arrival cutoff.
        w = reader.get_window(anchor, 1500, target_hz=None)
        order = np.lexsort((w.sequence, w.source_timestamp_ns))
        w = SensorWindow(**{k: v[order] for k, v in w.as_dict().items()})
        valid = np.flatnonzero(w.valid_mask)
        assert (
            len(valid)
            and np.all(w.source_timestamp_ns <= anchor)
            and np.all(w.source_timestamp_ns > anchor - 1_500_000_000)
        )
        np.testing.assert_allclose(w.values[valid[-1]], current, rtol=0, atol=1e-6)
        return w, anchor
