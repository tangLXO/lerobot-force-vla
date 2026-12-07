"""Reconcile the two H100 zero-update backward passes against the registered optimizer roster."""

import hashlib
import json
import math
from pathlib import Path


def check():
    """Export independently derived counts and identify any trainable tensors with no gradient."""
    out = Path(__file__).resolve().parent
    previous = out.parents[1] / "b601_stage5_native/gpu/gpu-1895902"
    result = {}
    for arm in ("A6", "A7"):
        path = previous / f"{arm}_parameters.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        report = json.loads((previous / f"{arm}.json").read_text(encoding="utf-8"))
        assert report["passed"] and report["all_parameter_hashes_equal"]
        excluded = {}
        trainable = 0
        active = 0
        for name, row in raw.items():
            size = math.prod(row["shape"])
            if row["requires_grad"]:
                assert row["in_optimizer"]
                trainable += size
                if row["has_grad"]:
                    active += size
                else:
                    excluded[name] = {**row, "numel": size}
            else:
                assert not row["has_grad"]
        head = "model.paligemma_with_expert.gemma_expert.lm_head.weight"
        assert list(excluded) == [head] and excluded[head]["shape"] == [257152, 1024]
        assert trainable - active == 263323648 == excluded[head]["numel"]
        result[arm] = {
            "backward_test_job": report["job"], "source": path.name,
            "parameter_evidence_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "trainable": trainable, "gradient_present": active, "gradient_absent": excluded,
            "actual_updates": report["updates"],
        }
    (out / "gradient_audit.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    check()
