"""Offline, frozen cross-recording action diagnostics. Never score the force that a new policy would cause."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import ROOT, revision, save_json
from fv04_data import load_cache
from fv04_evaluate import checkpoint
from fv04_handover import legacy_inputs
from fv04_train import action_metrics
from fv04_transfer import events

from lerobot.force_student.fv04 import METHODS, load_policy
from lerobot.force_student.pilot_data import sha256_file


def archive_diagnostics(root, out):
    _, _, labels, _ = load_cache(root / "data/archive")
    train = labels[labels.split.eq("train")]
    test = labels[labels.split.eq("dev")].reset_index(drop=True)
    medians = train.groupby("target_N").measured_deg.median()
    threshold = medians.mean()
    guessed = np.where(test.measured_deg >= threshold, medians.idxmax(), medians.idxmin())
    groups = {
        "all": np.ones(len(test), dtype=bool),
        "first": test["first"].to_numpy(),
        "within_200ms": test.entry_write_in_history.to_numpy(),
        "later": ~test.entry_write_in_history.to_numpy(),
    }
    probe = {
        "training_medians": {str(k): float(v) for k, v in medians.items()},
        "threshold_deg": float(threshold),
    }
    for name, mask in groups.items():
        probe[name] = {"correct": int((guessed[mask] == test.target_N[mask]).sum()), "n": int(mask.sum())}
    save_json(out / "angle_only.json", probe)
    return probe


def older_inputs(desktop):
    sessions = []
    parents = (
        "bottle_contact_ip_timing_20261117",
        "bottle_contact_ip_timing_5s_20261117",
        "student_closed_loop_20261117",
    )
    for parent in parents:
        names = (
            ["01_next_tick", "04_next_tick"]
            if parent != parents[2]
            else ["04_comparison_teacher", "07_comparison_teacher"]
        )
        for name in names:
            folder = desktop / "outputs" / parent / name / "run/stream"
            controls, _, m = events(folder)
            if not m["complete"] or m["metadata"]["config"].get("dry_run"):
                raise ValueError("Invalid held contact")
            (early, late), ticks, _ = legacy_inputs(folder)
            selected = [v for v in controls if v.get("feedback_stage") == "force_feedback"]
            if not np.array_equal(ticks[:, 0], [v["tick_id"] for v in selected]) or any(
                not (
                    v["gripper_action_source"] == "teacher"
                    and v["teacher_active"]
                    and v["force_target_effective_N"] == v["force_target_requested_N"] == 5
                    and v["close_sign"] == 1
                    and not v["safety_override"]
                )
                for v in selected
            ):
                raise ValueError("Legacy clock or action identity changed")
            use = np.array(
                [
                    r["label_valid"]
                    and r["action_label_valid"]
                    and not r["clip_flags"]
                    and not r["failure_reason"]
                    and not r["deadline_miss"]
                    for r in selected
                ]
            )
            for r in np.asarray(selected, dtype=object)[use]:
                if (
                    abs((r["q_sent_deg"] - r["q_prev_sent_deg"]) - r["dt_control_s"] * r["u_label_deg_s"])
                    > 1e-8
                ):
                    raise ValueError("Wrong archived degree label")
            meta = {
                "date": "1117",
                "uid": m["run_uid"],
                "episode": parent + "/" + name,
                "object": "bottle",
                "target_N": 5.0,
                "earliest": "send_start_ns",
                "latest": "send_end_ns",
                "control_sha256": m["files"]["control.jsonl"]["sha256"],
                "native_sha256": m["files"]["raw_force.jsonl"]["sha256"],
                "excluded": int((~use).sum()),
                "n": int(use.sum()),
            }
            sessions.append((early[use], late[use], ticks[use, 2], meta, np.arange(len(use))[use] == 0))
    return sessions


def full_inputs(root, source):
    x, y, t, rec = load_cache(root / "data" / source)
    archive = source == "archive"
    result = []
    for name, g in t[t.split.eq("dev")].groupby("episode_uid" if archive else "run_uid"):
        idx = g.index.to_numpy()
        meta = {
            "date": "1103" if archive else "1119",
            "uid": name,
            "target_N": float(g.target_N.iloc[0]),
            "episode": "chronological_" + str(name) if archive else "pilot_" + str(name),
            "object": g.object_id.iloc[0],
            "earliest": "write_completed_ns",
            "latest": "write_completed_ns",
            "cache": rec["fingerprint"],
            "n": len(g),
            "excluded": None,
        }
        result.append(
            (x[idx], x[idx], y[idx], meta, g["first"].to_numpy() if archive else np.arange(len(idx)) == 0)
        )
    return result


def historical_law(x, kp, ki):
    """Offline diagnostic of known command structure. Use only prior and now available observations."""
    err = x[:, 9]
    if not (x[:, 15] == 1).all():
        raise ValueError("Cannot reconstruct the previous observation")
    return ki * x[:, 4] * np.where(abs(err) > 0.03, err, 0.0) - kp * x[:, 13:15].mean(1)


def candidates(root):
    for exp, source in [
        ("shared", "archive"),
        ("relative", "archive"),
        ("shared", "pilot"),
        ("shared", "workspace"),
        ("relative", "workspace"),
        ("shared", "sim"),
        ("relative", "sim"),
    ]:
        for method in METHODS:
            category = "main" if source == "pilot" and method in METHODS[:2] else exp
            for seed in [42] if source == "pilot" else [42, 43, 44]:
                folder = root / category / source
                path, digest = checkpoint(folder, f"{method}_s{seed}", "best")
                model, _, meta = load_policy(path)
                if meta["source"] != source:
                    raise ValueError("Cross-recording model origin mismatch")
                yield (
                    {
                        "experiment": category,
                        "source": source,
                        "method": method,
                        "seed": seed,
                        "weight": digest,
                    },
                    model,
                )


def measure(root, desktop, out):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    archive_diagnostics(root, out)
    records = full_inputs(root, "archive") + older_inputs(desktop) + full_inputs(root, "pilot")
    if len(records) != 10 or len({r[3]["uid"] for r in records}) != 10:
        raise ValueError("Missing or duplicate recording")
    tape = []
    predictions = []
    for meta, model in candidates(root):
        for a, b, y, rec, first in records:
            p = model.predict(a)
            q = model.predict(b)
            law_a = historical_law(b, 2.5, 12.0)
            law_b = historical_law(b, 2.0, 25.0)
            shifted = b.copy()
            shifted[:, 2] += 80
            moved = model.predict(shifted)
            if meta["experiment"] == "relative" and not np.array_equal(q, moved):
                raise ValueError("Suppressed angle affected proposals")
            key = {
                **meta,
                "date": rec["date"],
                "uid": rec["uid"],
                "N": rec["target_N"],
                "object": rec["object"],
            }
            predictions.append(
                pd.DataFrame(
                    {**key, "order": np.arange(len(y)), "first": first, "observed": y, "early": p, "late": q}
                )
            )
            for name, ids in [
                ("all", np.ones(len(y), bool)),
                ("first", first),
                ("later", ~first),
                ("over_001", abs(y) > 0.01),
            ]:
                if not ids.any():
                    continue
                item = {
                    **key,
                    "part": name,
                    **action_metrics(y[ids], q[ids]),
                    "zero_deg": float(abs(y[ids]).mean()),
                    "law_A_deg": float(abs(law_a[ids] - y[ids]).mean()),
                    "law_B_deg": float(abs(law_b[ids] - y[ids]).mean()),
                    "model_to_A_deg": float(abs(q[ids] - law_a[ids]).mean()),
                    "angle_intervention_deg": float(abs(q[ids] - moved[ids]).mean()),
                    "angle_sign_changes": int((np.sign(q[ids]) != np.sign(moved[ids])).sum()),
                    "mae_start_deg": float(abs(p[ids] - y[ids]).mean()),
                    "clock_max_deg": float(abs(p[ids] - q[ids]).max()),
                    "clock_sign_changes": int((np.sign(p[ids]) != np.sign(q[ids])).sum()),
                    "outside_rate": int((abs(q[ids]) > 0.16).sum()),
                    "label_outside_rate": int((abs(y[ids]) > 0.16).sum()),
                }
                tape.append(item)
    df = pd.DataFrame(tape)
    table = out / "cross.csv"
    df.to_csv(table, index=False)
    artifact = out / "predictions.parquet"
    pd.concat(predictions, ignore_index=True).to_parquet(artifact, index=False, compression="zstd")
    save_json(
        out / "cross.json",
        {
            "code": revision(),
            "episodes": [v[3] for v in records],
            "table_sha256": sha256_file(table),
            "predictions_sha256": sha256_file(artifact),
            "rows": len(df),
            "no_hardware": True,
        },
    )
    print(
        df[df.part.eq("all") & df.source.isin(["pilot", "archive"])]
        .groupby(["experiment", "source", "method", "date"])
        .mae_deg.mean()
        .unstack()
        .round(5)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    parser.add_argument("--desktop", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    measure(args.root, args.desktop, args.output)
