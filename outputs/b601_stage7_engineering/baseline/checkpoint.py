"""Bind the saved A6 weights, AdamW state and schedule to the observed cumulative update."""

import argparse
import hashlib
import json
import struct
from pathlib import Path


def digest(path):
    """Hash a stored checkpoint in bounded memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect(path):
    """Check real AdamW step tensors and the native optimizer, scheduler and sample counters."""
    state = path / "training_state"
    counters = json.loads((state / "teacher_budget.json").read_text())
    assert counters == {"micro_batch_steps": 1000, "optimizer_updates": 1000, "samples_seen": 2000}
    metadata = json.loads((state / "training_step.json").read_text())
    scheduler = json.loads((state / "scheduler_state.json").read_text())
    assert [metadata[k] for k in ("step", "dp_world_size", "batch_size", "grad_accum_steps")] == [
        1000,
        1,
        2,
        1,
    ]
    assert scheduler["last_epoch"] == 1000 and scheduler["_last_lr"] == [2.5e-6]
    opt_file = state / "optimizer_state.safetensors"
    with opt_file.open("rb") as stream:
        header_size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_size))
        checks = [entry for name, entry in header.items() if name.endswith("/step")]
        assert len(checks) == 173
        for entry in checks:
            assert entry["shape"] == [] and entry["dtype"] == "F32"
            begin, end = entry["data_offsets"]
            stream.seek(8 + header_size + begin)
            assert struct.unpack("<f", stream.read(end - begin))[0] == 1000
    model = path / "pretrained_model/model.safetensors"
    return {
        "checkpoint": str(path.resolve()),
        "weight_sha256": digest(model),
        "weight_size": model.stat().st_size,
        "optimizer_sha256": digest(opt_file),
        "rng_sha256": digest(state / "rng_state.safetensors"),
        "adamw_parameters_at_step_1000": len(checks),
        "training_step": metadata,
        "teacher_budget": counters,
        "scheduler_epoch": scheduler["last_epoch"],
        "lr": scheduler["_last_lr"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = inspect(args.checkpoint)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload))
