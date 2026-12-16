"""File replay and fault injection for the frozen DS42 checkpoint. No physical entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_action_queries import inputs
from fv04_bench import ROOT, revision, save_json
from fv04_bottles_audit import window_checks
from fv04_dossier import stop_evidence
from fv04_observed import read
from fv04_owner import exercise
from fv04_regrasp_report import emit
from fv04_station_model import station_model
from fv04_teacher_station import stopped_dev_b

from lerobot.force_student.fv04_ds42 import DS_ID, DS_SOURCE
from lerobot.force_student.fv04_scoring import Window


def replay(root, out, controller):
    """Score proposals on unchanged Teacher histories. Keep the D03/D20 failures outside fitting."""
    records = pd.read_csv(root / "teacher-through-D20/attempts.csv")
    parts = []
    for r in records.itertuples():
        if r.outcome == "not_started":
            if r.station != "D14" or r.submitted:
                raise ValueError("Different no-start ledger")
            continue
        folder = root / r.directory / r.station / "physical-01"
        x, df, source = inputs(folder, r.station, "fixed", r.instance, r.target_N)
        if source["hash"] != r.source or source["run"] != r.run_uid or source["rows"] != r.submitted:
            raise ValueError("Different Teacher trace")
        if r.station in ("D03", "D20"):
            checked = window_checks(
                root, folder, "B", 3.0, "fixed", 1, physical=True, development="demonstration"
            )
            if checked["complete"] != (r.station == "D03") or checked["passed"] or r.labels:
                raise ValueError("Lost historical force miss or early truncation")
        # Evaluate the actual single-decision shape used on the host, never a rollout on recorded data.
        predictions = np.array([controller.net.predict(a[None, :])[0] for a in x])
        if not np.isfinite(predictions).all():
            raise ValueError("Invalid proposal")
        df["DS_proposal_deg"] = predictions
        df["abs_difference_deg"] = abs(df.DS_proposal_deg - df.delta_deg)
        df["subset"] = r.split if r.labels else "failed_excluded"
        df["receipt"] = r.source
        parts.append(df)
    actions = pd.concat(parts, ignore_index=True)
    if (
        not actions.groupby("station")
        .size()
        .equals(records[records.submitted > 0].set_index("station").submitted.sort_index())
    ):
        raise ValueError("Dropped a Teacher command")
    emit(actions, out / "teacher_history_queries.csv")
    stats = actions.groupby(["subset", "station", "slot", "target_N"], as_index=False).agg(
        commands=("tick", "size"),
        mae_deg=("abs_difference_deg", "mean"),
        max_abs_deg=("abs_difference_deg", "max"),
    )
    emit(stats, out / "by_recording.csv")
    return {
        name: {
            "recordings": int(g.station.nunique()),
            "commands": len(g),
            "action_mae_deg": float(g.abs_difference_deg.mean()),
        }
        for name, g in actions.groupby("subset")
    }


def inject(root, out, path):
    """Use the existing deterministic Owner fixture to distinguish inference, failed sends and receipt."""
    records = []
    for goal in (2, 3):
        w = Window(float(goal), 3_000_000_000, 400_000_000, 0.25, 10_000_000, 0.10, 40_000_000)
        for case in (
            "normal",
            "reset_unknown",
            "no_authorization",
            "revoked",
            "no_submit",
            "unknown",
            "expired_before_write",
            "late_write",
            "late_return",
            "interrupted",
            "peak_between",
        ):
            folder = out / "injected" / f"{goal}N"
            v = exercise(root, folder, DS_ID["method"], path, case, window=w)
            s = v["score"]
            if (
                not v["software_only"]
                or any(v["identity"].get(k) != val for k, val in DS_ID.items())
                or not v["shutdown"]["transport_closed"]
                or s["complete"] != (case == "normal")
                or (case == "normal" and not s["accepted"] == v["input_agreement"] > 0)
                or (
                    case not in ("normal", "interrupted", "peak_between")
                    and (s["first_submit_ns"] is not None or s["accepted"])
                )
                or (
                    case == "unknown"
                    and v["injection"]["reference_before"] != v["injection"]["reference_after"]
                )
            ):
                raise ValueError(f"Unexpected controlled-clock result {goal} N {case}")
            records.append(
                {
                    "goal_N": goal,
                    "case": case,
                    "status": s["status"],
                    "accepted": s["accepted"],
                    "predictions": v["input_agreement"],
                    "complete": s["complete"],
                    "closed": v["shutdown"]["transport_closed"],
                    "source": s["first_source"],
                    "control_sha256": v["control_sha256"],
                    "raw_sha256": v["raw_sha256"],
                }
            )
    emit(pd.DataFrame(records), out / "owner_cases.csv")
    return len(records)


def run(root, out):
    out.mkdir(parents=True, exist_ok=False)
    path, _, net = station_model(root, DS_SOURCE)
    stop_evidence(root, out)
    _, _, d20 = stopped_dev_b(root)
    if d20["complete"] or read(out / "status.json")["unloaded"] is not False:
        raise ValueError("D20 is not an unloaded, complete trial")
    report = {
        "code": revision(),
        "new_physical_attempts": 0,
        "controller": net.identity,
        "updates": net.origin["updates"],
        "teacher_histories_only": replay(root, out, net),
        "synthetic_owner_cases": inject(root, out, path),
    }
    save_json(out / "checks.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    torch.set_num_threads(1)
    run(ROOT / "outputs/fv04", parser.parse_args().out)
