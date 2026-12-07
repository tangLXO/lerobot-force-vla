"""Compare frozen candidates on separate real, control-only bottle force steps."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from multicontact_data import read_json, sha, write_csv

from lerobot.force_student.causal import (
    ObservationHistory,
    OwnerObservationContext,
    observation_packet,
)
from lerobot.force_student.data import student_decision
from lerobot.force_student.multicontact import MultiContactGRU


def audit(run_dir, repo):
    export = read_json(run_dir / "protocol.json")
    config = read_json(repo / "b601_student_default.json")
    baseline = repo / config["checkpoint"]
    if sha(baseline) != export["freeze_sha256"]:
        raise ValueError("Frozen baseline changed")
    checkpoint = torch.load(baseline, map_location="cpu", weights_only=True)
    norm = checkpoint["normalization"]
    origin = repo / "outputs/ip_bottle_drop_capture_20261106_160314/capture_report.json"
    evidence = read_json(origin)
    separate = set(export["train_runs"] + export["dev_runs"])
    rows, windows, source_hashes = [], [], {}
    for record in evidence["runs"]:
        path = Path(record["stream_path"]) / "control.jsonl"
        uid = record["run_uid"]
        digest = sha(path)
        if digest != record["files"]["control.jsonl"]["sha256"] or uid in separate:
            raise ValueError(f"Prior trajectory changed or overlaps with training: {uid}")
        source_hashes[str(path)] = digest
        ctx = OwnerObservationContext(uid, "recorded_bottle_coordinate", 60_000_000)
        observer = ObservationHistory(norm)
        with path.open("rb") as stream:
            for row in map(json.loads, stream):
                if (
                    row["run_uid"] != uid
                    or row["candidate_source"] != "force_teacher_ip"
                    or row["object_id"] != "bottle"
                ):
                    raise ValueError("Unexpected control source")
                window, _ = observer.observe(observation_packet(row, ctx, "recorded_policy"))
                if student_decision(row) and row["label_valid"] and row["action_label_valid"]:
                    dt = row["dt_control_s"]
                    truth = row["close_sign"] * (row["q_sent_deg"] - row["q_prev_sent_deg"])
                    if (
                        row["send_status"] != "submitted"
                        or window is None
                        or abs(truth - row["u_label_deg_s"] * dt) > 1e-4
                    ):
                        raise ValueError("Invalid recorded correction")
                    windows.append(window)
                    rows.append(
                        {
                            "run": uid,
                            "tick": row["tick_id"],
                            "dt": dt,
                            "target": row["force_target_effective_N"],
                            "error": row["force_target_effective_N"] - row["force_mean_N"],
                            "truth": truth,
                            "lead": row["close_sign"] * (row["q_prev_sent_deg"] - row["q_measured_deg"]),
                        }
                    )
                observer.finish(row)
    x = torch.from_numpy(np.stack(windows))
    ids = torch.full((len(x),), -1.0)
    truth = np.array([r["truth"] for r in rows])
    dt = np.array([r["dt"] for r in rows])
    error = np.array([r["error"] for r in rows])
    ticks = np.array([r["tick"] for r in rows])
    uids = np.array([r["run"] for r in rows])
    lead = np.array([r["lead"] for r in rows])
    results = []
    preds = {}
    for path in [baseline, *sorted(run_dir.glob("*_s*.pt"))]:
        ck = torch.load(path, weights_only=True, map_location="cpu")
        variant = ck.get("multicontact", {}).get("variant", "total")
        model = MultiContactGRU(variant).eval()
        if ck["contract"] == "b601_multicontact_object_v1":
            model.load_state_dict(ck["state_dict"])
        else:
            # Native exports use only the scalar action path, including the
            # no-force candidate whose input weights encode the measurement mask.
            model = MultiContactGRU("total").eval()
            model.policy.load_state_dict(ck["state_dict"])
        name = path.stem if path != baseline else "frozen"
        with torch.inference_mode():
            rate = torch.cat([model(x[i], ids[i])[0] for i in torch.arange(len(x)).split(256)]).numpy()
        pred = (rate * norm["action_scale_deg_s"] + norm["action_mean_deg_s"]) * dt
        preds[name] = pred
        for uid in sorted(set(uids)):
            pools = {
                "all": np.ones(len(rows), bool),
                "under": error > 0.5,
                "over": error < -0.5,
                "large_under": (error > 0.5) & (lead > export["large_lead_threshold_deg"]),
                "large_over": (error < -0.5) & (lead > export["large_lead_threshold_deg"]),
            }
            for group, mask in pools.items():
                ix = (uids == uid) & mask
                abs_error = abs(pred[ix] - truth[ix])
                results.append(
                    {
                        "model": name,
                        "run": uid,
                        "group": group,
                        "n": int(ix.sum()),
                        "contiguous_bouts": int(1 + np.sum(np.diff(ticks[ix]) != 1)) if ix.any() else 0,
                        "mae_deg": float(abs_error.mean()) if ix.any() else None,
                        "p95_deg": float(np.percentile(abs_error, 95)) if ix.any() else None,
                        "zero_mae_deg": float(abs(truth[ix]).mean()) if ix.any() else None,
                        "opposite": int(
                            (
                                (abs(pred[ix]) > 0.02) & (abs(truth[ix]) > 0.02) & (pred[ix] * truth[ix] < 0)
                            ).sum()
                        ),
                        "teacher_material": int((abs(truth[ix]) > 0.02).sum()),
                    }
                )
    write_csv(run_dir / "bottle_step_windows.csv", rows)
    write_csv(run_dir / "bottle_step_metrics.csv", results)
    np.savez_compressed(run_dir / "bottle_step_predictions.npz", **preds)
    result = {
        "source_sha256": source_hashes,
        "recorded_states_only": True,
        "same_50Hz_causal_inference": True,
        "training_overlap_runs": [],
        "count": len(rows),
        "development_effective_targets_N": sorted({r["target"] for r in rows}),
    }
    (run_dir / "bottle_step_receipt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    torch.set_num_threads(1)
    audit(args.run, args.repo)
