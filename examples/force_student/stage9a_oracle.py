"""Build an offline, independently calibrated contact prior. No device or test trace is an input."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from stage9a_response import DEFAULT_CONFIG, read_manifest

from lerobot.force_student.contact_response import HORIZONS_MS, OUTPUTS
from lerobot.force_student.pilot_data import sha256_file


def build_prior(manifest, config):
    samples, audit = read_manifest(manifest, config, allowed_splits=("oracle_calibration",))
    rows = []
    for key, _, delta, targets in samples:
        for ms, change in zip(HORIZONS_MS, targets, strict=True):
            if np.isfinite(change).all():
                rows.append(
                    {
                        **key,
                        "horizon_ms": ms,
                        "delta_deg": delta,
                        **dict(zip(OUTPUTS, map(float, change), strict=True)),
                    }
                )
    keys = ["condition_id", "match_group", "horizon_ms", "delta_deg"]
    cells = []
    if rows:
        # Each independent regrasp first contributes one estimate per cell, regardless of the number of probes.
        by_grasp = (
            pd.DataFrame(rows)
            .groupby([*keys, "run_uid", "session_id"], as_index=False)[list(OUTPUTS)]
            .median()
        )
        for _, block in by_grasp.groupby(keys[:-1]):
            support = block.groupby("delta_deg").session_id.nunique()
            usable = support.index[support >= 2]
            if set(np.sign(usable)) != {-1, 0, 1}:
                continue
            for delta, cell in block[block.delta_deg.isin(usable)].groupby("delta_deg"):
                values = cell[list(OUTPUTS)].to_numpy()
                cells.append(
                    {
                        **{
                            k: cell.iloc[0][k].item()
                            if isinstance(cell.iloc[0][k], np.generic)
                            else cell.iloc[0][k]
                            for k in keys[:-1]
                        },
                        "delta_deg": float(delta),
                        "median": np.median(values, axis=0).tolist(),
                        "regrasp_min": values.min(0).tolist(),
                        "regrasp_max": values.max(0).tolist(),
                        "n_regrasps": len(cell),
                        "n_sessions": cell.session_id.nunique(),
                    }
                )
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    files = {
        t[k] for t in meta["trials"] if not t.get("unavailable_reason") for k in ("ticks", "native_force")
    }
    return {
        "schema": "b601.calibrated_contact_prior/1",
        "outputs": OUTPUTS,
        "calibration_run_uids": sorted(t["run_uid"] for t in meta["trials"]),
        "calibration_episode_uids": sorted(
            t["episode_uid"] for t in meta["trials"] if not t.get("unavailable_reason")
        ),
        "calibration_session_ids": sorted({t["session_id"] for t in meta["trials"]}),
        "manifest_sha256": sha256_file(manifest),
        "response_config_sha256": hashlib.sha256(
            json.dumps(config, sort_keys=True, allow_nan=False).encode()
        ).hexdigest(),
        "input_sha256": {f: sha256_file(manifest.parent / f) for f in sorted(files)},
        "label_status_counts": pd.Series([row["status"] for row in audit], dtype="object")
        .value_counts()
        .to_dict(),
        "cells": cells,
    }


def checked_prior(path, frozen_sha256, new_run_uid, new_episode_uid, new_session):
    if sha256_file(path) != frozen_sha256:
        raise ValueError("Prior differs from the frozen artifact")
    prior = json.loads(path.read_text(encoding="utf-8"))
    if prior["schema"] != "b601.calibrated_contact_prior/1":
        raise ValueError("Unknown contact prior")
    if (
        not new_run_uid
        or not new_episode_uid
        or not new_session
        or new_run_uid in prior["calibration_run_uids"]
        or new_episode_uid in prior["calibration_episode_uids"]
        or new_session in prior["calibration_session_ids"]
    ):
        raise ValueError("Evaluation requires an independent regrasp and session")
    return prior


def issue_prior(
    path, receipt_path, *, frozen_sha256, new_run_uid, new_episode_uid, new_session, condition_id, match_group
):
    """Record the table and routing once, on the acquisition host, before the intervention."""
    prior = checked_prior(path, frozen_sha256, new_run_uid, new_episode_uid, new_session)
    if not any(c["condition_id"] == condition_id and c["match_group"] == match_group for c in prior["cells"]):
        raise ValueError("No independently supported calibration for this routing")
    record = {
        "schema": "b601.prior_issuance/1",
        "host": platform.node(),
        "issued_ns": time.perf_counter_ns(),
        "prior_sha256": frozen_sha256,
        "run_uid": new_run_uid,
        "episode_uid": new_episode_uid,
        "session_id": new_session,
        "condition_id": condition_id,
        "match_group": match_group,
    }
    with receipt_path.open("x", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
    return sha256_file(receipt_path)


def prior_for_attempt(
    path,
    receipt_path,
    *,
    ledger_receipt_sha256,
    ledger_ns,
    new_run_uid,
    new_episode_uid,
    new_session,
    decision_ns,
    decision_host,
):
    """Lookup using the prior issuance referenced in the trial ledger, without accepting a new route."""
    if sha256_file(receipt_path) != ledger_receipt_sha256:
        raise ValueError("Prior issuance differs from the trial ledger")
    issue = json.loads(receipt_path.read_text(encoding="utf-8"))
    expected = ("b601.prior_issuance/1", decision_host, new_run_uid, new_episode_uid, new_session)
    if tuple(issue[k] for k in ("schema", "host", "run_uid", "episode_uid", "session_id")) != expected:
        raise ValueError("Prior issuance belongs to a different clock or attempt")
    if (
        type(ledger_ns) is not int
        or type(decision_ns) is not int
        or not 0 <= issue["issued_ns"] <= ledger_ns <= decision_ns
    ):
        raise ValueError("Prior issuance was unavailable at this decision")
    prior = checked_prior(path, issue["prior_sha256"], new_run_uid, new_episode_uid, new_session)
    return [
        c
        for c in prior["cells"]
        if c["condition_id"] == issue["condition_id"] and c["match_group"] == issue["match_group"]
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibration-manifest", type=Path, required=True)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    prior = build_prior(
        args.calibration_manifest, json.loads(args.config.read_text(encoding="utf-8"))["response"]
    )
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(prior, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
    print(len(prior["cells"]), "supported calibration cells", sha256_file(args.output))


if __name__ == "__main__":
    main()
