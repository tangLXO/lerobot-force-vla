"""Recompute principal held-out values directly from physical packets and the raw Teacher table."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

PAIR = Path(__file__).resolve().parents[1]


def read_rows(path):
    """Read a small score table using the column names written to disk."""
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main(args):
    """Check each arm, checkpoint, step count and development object independently of the scorer."""
    protocol = json.loads((PAIR / "protocol.json").read_text(encoding="utf-8"))
    receipt = json.loads((args.results / "score_receipt.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((PAIR / "protocol.json").read_bytes()).hexdigest() == receipt["protocol_sha256"]
    arm = {
        (r["condition"], int(r["updates"]), int(r["denoise"]), r["uid"], r["subset"]): r
        for r in read_rows(args.results / "arm_metrics.csv")
    }
    grip = {
        (r["condition"], int(r["updates"]), int(r["denoise"]), r["uid"], r["group"]): r
        for r in read_rows(args.results / "gripper_sources.csv")
    }
    errors = []

    def check(value, previous):
        error = abs(float(value) - float(previous))
        assert error <= 2e-6, (value, previous, error)
        errors.append(error)

    for uid in protocol["held_out_run_uids"]:
        root = args.corpus / protocol["runs"][uid]["root"]
        (parquet,) = list((root / "data").rglob("*.parquet"))
        actions = np.asarray(
            pq.read_table(parquet, columns=["action"])["action"].to_pylist(), dtype=np.float32
        )
        for condition in ("A6", "A7"):
            for checkpoint in receipt["updates"]:
                path = args.predictions / condition / f"step_{checkpoint:06d}" / f"dev_{uid}.npz"
                with np.load(path, allow_pickle=False) as packet:
                    starts = packet["frame"]
                    assert starts.tolist() == list(range(0, 1300, 50))
                    times = starts[:, None] + np.arange(50)
                    gt = actions[times].astype(np.float64)
                    for step in (2, 10):
                        predictions = packet[f"pred_{step}"].astype(np.float64)
                        for subset, select in (
                            ("all", range(len(starts))),
                            (
                                "high_motion",
                                [
                                    i
                                    for i, x in enumerate(starts)
                                    if int(x) in protocol["runs"][uid]["high_motion_origins"]
                                ],
                            ),
                        ):
                            assert len(select) == (26 if subset == "all" else 17)
                            row = arm[condition, checkpoint, step, uid, subset]
                            gt6 = gt[select, :, :6]
                            p6 = predictions[select, :, :6]
                            check(
                                math.fsum(np.abs(a - b) for a, b in zip(p6.flat, gt6.flat, strict=True))
                                / gt6.size,
                                row["six_mae_deg"],
                            )
                            target_magnitude = math.fsum(
                                np.abs(gt6[:, :, j] - gt6[:, 0, j, None]).sum() / scale
                                for j, scale in enumerate(protocol["fixed_axis_scales_deg"][:3])
                            )
                            pred_magnitude = math.fsum(
                                np.abs(p6[:, :, j] - p6[:, 0, j, None]).sum() / scale
                                for j, scale in enumerate(protocol["fixed_axis_scales_deg"][:3])
                            )
                            check(pred_magnitude / target_magnitude, row["proximal_amplitude_ratio"])
                        if condition == "A7":
                            err = predictions[:, :, 6] - gt[:, :, 6]
                            check(
                                math.sqrt(math.fsum(x * x for x in err.flat) / err.size),
                                grip[condition, checkpoint, step, uid, "all"]["rmse_gripper_deg"],
                            )
                            release = protocol["runs"][uid]["effective_open"]
                            event_err = err[(times >= release) & (times <= release + 20)]
                            assert len(event_err) == 21
                            check(
                                math.fsum(abs(x) for x in event_err) / 21,
                                grip[condition, checkpoint, step, uid, "true_effective_open_and_next20"][
                                    "mae_gripper_deg"
                                ],
                            )
    result = {
        "frozen_protocol_sha256": receipt["protocol_sha256"],
        "updates": receipt["updates"],
        "comparisons": len(errors),
        "max_abs_difference_from_published_metrics": max(errors),
        "tolerance": 2e-6,
        "checked": "Separate implementation using raw Parquet physical labels, package predictions, explicit 6-axis frame denominator, axis-by-axis movement and per-event physical moments.",
    }
    (args.results / "numerical_crosscheck.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(len(errors), max(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=PAIR / "score/results")
    parser.add_argument("--predictions", type=Path, default=PAIR / "predictions")
    parser.add_argument("--corpus", type=Path, default=Path.home() / "work/force-vla/data/b601_demos")
    main(parser.parse_args())
