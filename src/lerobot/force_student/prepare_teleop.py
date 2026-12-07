"""Prepare both teleop inputs and outputs from existing raw traces, without training.

Usage: uv run python -m lerobot.force_student.prepare_teleop --manifest PATH --output NEW_DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from lerobot.force_control.types import HANDOFF_CONTRACT, FeedbackStage, logged_feedback_stage

from .teleop_contract import TeleopContract, encode_rows


def prepare(manifest_path, output, *, supervision="legacy"):
    """Read original sources, export separate caches, and attest unchanged inputs."""
    manifest_path, output = Path(manifest_path).resolve(), Path(output).resolve()
    TeleopContract(supervision=supervision)
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    sources = []
    seen = set()
    for entry in manifest["episodes"]:
        uid = entry["episode_uid"]
        if not isinstance(uid, str) or not uid or any(c not in "0123456789abcdef-" for c in uid):
            raise ValueError("unsafe episode identity")
        if uid in seen:
            raise ValueError("duplicate episode identity")
        seen.add(uid)
        evidence = entry["input_evidence"]["control"]
        source = (Path(entry["root"]) / evidence["path"]).resolve()
        content = source.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest != evidence["sha256"]:
            raise ValueError(f"Original source hash mismatch: {uid}")
        if output == source.parent or output in source.parents or source.parent in output.parents:
            raise ValueError("output must be separate from original traces")
        rows = [json.loads(line) for line in content.splitlines()]
        stages = [logged_feedback_stage(row) for row in rows]
        if supervision == HANDOFF_CONTRACT and FeedbackStage.RESET not in stages:
            raise ValueError(f"Missing versioned contact reset evidence: {uid}")
        if supervision == "legacy" and any(stage is not None for stage in stages):
            raise ValueError(f"Use --supervision {HANDOFF_CONTRACT} for versioned contact data: {uid}")
        if supervision == HANDOFF_CONTRACT:
            alignment = [i for i, stage in enumerate(stages) if stage == FeedbackStage.RESET]
        else:
            alignment = [i for i, row in enumerate(rows) if row.get("delta_contact_deg", 0) != 0]
        sources.append((entry, source, digest, source.stat().st_mtime_ns, rows, alignment))
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "complete": False,
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "claim": "Offline cache/contract validation only; no training or hardware validation.",
        "episodes": [],
        "contracts": [],
    }
    for inputs in ("base5", "trend7"):
        for action in ("reference_velocity", "measured_offset"):
            contract = TeleopContract(inputs, action, supervision=supervision)
            name = f"{inputs}_{action}"
            folder = output / name
            folder.mkdir()
            report["contracts"].append({"name": name, **contract.identity})
            for entry, source, digest, mtime, rows, alignment in sources:
                encoded = encode_rows(rows, contract)
                mask = encoded["supervised"]
                errors = [
                    abs(contract.action(r, float(y)) - r["q_sent_deg"])
                    for r, y, valid in zip(rows, encoded["labels"], mask, strict=True)
                    if valid
                ]
                np.savez_compressed(
                    folder / f"{entry['episode_uid']}.npz",
                    **{k: v for k, v in encoded.items() if k != "reasons"},
                )
                report["episodes"].append(
                    {
                        "contract": name,
                        "episode_uid": entry["episode_uid"],
                        "run_uids": entry["run_uids"],
                        "source": str(source),
                        "source_sha256": digest,
                        "source_mtime_ns": mtime,
                        "rows": len(rows),
                        "supervised": int(mask.sum()),
                        "alignment_rows": len(alignment),
                        "supervised_alignment": sum(bool(mask[i]) for i in alignment),
                        "exclusions": dict(Counter(x for x in encoded["reasons"] if x)),
                        "max_target_roundtrip_error_deg": max(errors, default=None),
                    }
                )
    for _, source, digest, mtime, _, _ in sources:
        if source.stat().st_mtime_ns != mtime or hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError("source changed during preparation")
    if manifest_path.read_bytes() != manifest_bytes:
        raise ValueError("manifest changed during preparation")
    report.update(complete=True, source_integrity_verified=True)
    (output / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    """Prepare an explicit new output directory without opening devices."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--supervision", choices=("legacy", HANDOFF_CONTRACT), default="legacy")
    args = parser.parse_args()
    report = prepare(args.manifest, args.output, supervision=args.supervision)
    for contract in report["contracts"]:
        entries = [e for e in report["episodes"] if e["contract"] == contract["name"]]
        print(
            contract["name"],
            "supervised=",
            sum(e["supervised"] for e in entries),
            "alignment=",
            sum(e["supervised_alignment"] for e in entries),
        )


if __name__ == "__main__":
    main()
