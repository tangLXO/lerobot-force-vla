"""Reopen candidates through the local observer and compare with archived predictions."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from multicontact_data import read_csv, read_json, sha

from lerobot.force_student.causal import CausalRegressionInference
from lerobot.force_student.multicontact import REMOVED


def run(out, runs, repo):
    spec = importlib.util.spec_from_file_location(
        "previous_gru_audit", runs / "b601-offline-batch1-20261201/gru/audit_gru.py"
    )
    prior_audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior_audit)
    annotations = {
        r["run_uid"]: r for r in read_csv(runs / "pi0-b601-history-learning-20261201/annotations.csv")
    }
    episodes = read_json(repo / "outputs/model_development_20261126/teacher_pilot_index.json")["episodes"]
    rows = read_csv(out / "windows.csv")
    old = {
        (r["run"], int(r["tick"])): float(r["pred20"])
        for r in read_csv(runs / "b601-algorithm-round2-20261201/gru/windows.csv")
    }
    indexes = {(r["run"], int(r["tick"])): i for i, r in enumerate(rows)}
    record = {}
    with np.load(out / "predictions.npz", allow_pickle=False) as predictions:
        frozen_reference_error = max(
            abs(predictions["frozen"][k] - old[r["run"][:8], int(r["tick"])]) for k, r in enumerate(rows)
        )
        if frozen_reference_error > 2e-4:
            raise ValueError("Frozen normalization, weights, or reference windows disagree")
        record["all_frozen_vs_prior_max_deg"] = float(frozen_reference_error)
        for name in ("total_s42", "total_s43"):
            model = CausalRegressionInference(out / (name + ".pt"))
            diffs = []
            for ep in episodes:
                ann = annotations[ep["run_uid"]]
                if ann["split"] == "held_out":
                    fresh, _ = prior_audit.audit_episode(ep, ann, repo / ep["root"], model)
                    for r in fresh:
                        i = indexes[ep["run_uid"], r["tick"]]
                        if r["window_sha256"] != rows[i]["window_sha256"]:
                            raise ValueError("Integrated observer produced a different input")
                        diffs.append(abs(r["gru_delta_deg"] - predictions[name][i]))
            if max(diffs) > 2e-4:
                raise ValueError("Recorded deployment-path predictions disagree")
            record[name] = {
                "replayed_development_windows": len(diffs),
                "max_deg": float(max(diffs)),
                "sha256": model.identity["sha256"],
            }
    for seed in (42, 43):
        nf = CausalRegressionInference(out / f"no_force_s{seed}.pt")
        if torch.count_nonzero(nf.model.gru.weight_ih_l0[:, list(REMOVED)]):
            raise ValueError("An omitted force measurement can influence the no-force export")
        identities = [read_json(f)["order_sha256"] for f in out.glob(f"*_s{seed}.json")]
        if len(identities) != 5 or len(set(identities)) != 1:
            raise ValueError("Candidate training orders differ")
    record["five_matched_training_orders_per_seed"] = True
    record["all_six_force_channels_zero_in_no_force_export"] = True
    (out / "verification.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if (
        sha(repo / read_json(repo / "b601_student_default.json")["checkpoint"])
        != read_json(out / "protocol.json")["freeze_sha256"]
    ):
        raise ValueError("Original checkpoint changed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.out, args.runs, args.repo)
