"""Apply an evaluation-only Stage 6 tensor delta to its exact original/full predecessor."""
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open


def tensor_hash(value):
    h=hashlib.sha256()
    for part in value.detach().reshape(-1).split(2**22):
        h.update(memoryview(part.cpu().contiguous().view(torch.uint8).numpy()))
    return h.hexdigest()


def full_named_fingerprint(policy):
    hashes={n:tensor_hash(p) for n,p in policy.named_parameters()}
    return hashlib.sha256(json.dumps(hashes,sort_keys=True,separators=(",",":")).encode()).hexdigest()


@torch.no_grad()
def apply_delta(policy, score_path):
    """Start from the raw A6 base for fit, or the frozen A6-500 model for extension."""
    score_path=Path(score_path)
    score=json.loads(score_path.read_text(encoding="utf8"))
    record=score["delta"]
    path=score_path.parent.parent/record["file"]
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream,"sha256").hexdigest()==record["sha256"]
    assert full_named_fingerprint(policy)==record["base_parameter_sha"]
    with safe_open(str(path),framework="pt",device="cpu") as saved:
        metadata=saved.metadata()
        assert len(saved.keys())==record["tensor_count"] and metadata["base_fp"]==record["base_parameter_sha"]
        assert metadata["mode"]==score["mode"] and int(metadata["step"])==score["step"]
        for name in saved.keys():
            p=policy.get_parameter(name)
            v=saved.get_tensor(name)
            if p.shape!=v.shape or p.dtype!=v.dtype:
                raise ValueError(f"Delta tensor mismatch: {name}")
            p.copy_(v)
            if tensor_hash(p)!=tensor_hash(v):
                raise RuntimeError(f"Failed to restore {name}")
    policy.eval()
    return policy

