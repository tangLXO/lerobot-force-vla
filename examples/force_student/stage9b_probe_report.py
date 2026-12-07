"""Export the gripper bench trace to the Stage 9A probe contract and report every attempt."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from stage9a_export import write_response_tables
from stage9a_response import DEFAULT_CONFIG, HORIZONS_MS, OUTPUTS, SCHEMA, comparison_coverage, read_manifest

from lerobot.force_control.trace import CONTROL_FILE, MANIFEST_FILE, RAW_FILE, validate_trace
from lerobot.force_student.pilot_data import sha256_file

MS = 1_000_000


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_lines(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def clock_frame(rows):
    frame = pd.DataFrame(rows)
    for name in frame.columns:
        if name.endswith("_ns") or name == "tick_id":
            frame[name] = pd.array([row.get(name) for row in rows], dtype="Int64")
    return frame


def field_review(root, backend):
    path = root / "field_observation.json"
    if backend == "fake":
        return "mock_fixture", [], None
    if not path.is_file():
        return "onsite_review_pending", [], None
    try:
        review = read_json(path)
        intervals = review["external_intervention_intervals_ns"]
        if (
            review.get("support_verified") is not True
            or not review["observer"].strip()
            or not review["evidence"].strip()
            or not isinstance(intervals, list)
            or any(type(a) is not int or type(b) is not int or not 0 <= a <= b for a, b in intervals)
        ):
            raise ValueError("Require documented support and ordered host-monotonic intervention intervals")
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        return "onsite_review_invalid", [], str(error)
    return "onsite_reviewed", intervals, None


def axis_receipt(row):
    return next((item for item in row.get("per_joint_results", ()) if item["name"] == "gripper"), {})


def export_tables(control, raw, run_uid, episode_uid, output, source_files):
    """Use the Stage 9A columns with the single-axis receipt instead of Sidecar's seven-axis group."""
    rows = []
    for row in control:
        gripper = next(
            (q for q in row.get("joint_snapshot", {}).get("joints", ()) if q["name"] == "gripper"), {}
        )
        receipt = axis_receipt(row)
        anchor = row["decision_anchor_ns"]
        receive_ns = gripper.get("receive_timestamp_ns")
        write_ns = receipt.get("write_completed_ns")
        submitted = (
            row["send_status"] == "submitted"
            and receipt.get("status") == "success"
            and write_ns is not None
            and row["q_sent_deg"] == receipt["submitted_deg"]
        )
        angle_valid = (
            gripper.get("is_valid") is True
            and row["feedback_valid"] is True
            and 0 <= anchor - receive_ns <= row["joint_feedback_max_age_ms"] * MS
        )
        rows.append(
            {
                "run_uid": run_uid,
                "tick_id": row["tick_id"],
                "decision_anchor_ns": anchor,
                "physical_context": row["epoch"],
                "history_context": row["epoch"],
                "grip_rx_ns": receive_ns,
                "grip_rx_seq": gripper.get("receive_sequence"),
                "q_measured_deg": gripper.get("position_deg"),
                "feedback_valid": angle_valid,
                "force_valid": row["force_valid"],
                "contact": row.get("contact_estimate") == "contact",
                "close_sign": row["close_sign"],
                "send_status": row["send_status"],
                "submission_complete": submitted,
                "grip_send_start_ns": receipt.get("send_start_ns"),
                "grip_write_completed_ns": write_ns,
                "grip_send_end_ns": receipt.get("send_end_ns"),
                "owner_receipt_end_ns": row["send_end_ns"],
                "q_sent_deg": receipt.get("submitted_deg"),
                "safety_override": row["safety_override"],
                "clip_flags": "|".join(row["clip_flags"]),
                "failure_reason": row.get("failure_reason"),
                "probe_stage": row.get("probe", {}).get("stage"),
            }
        )
    ticks = pd.DataFrame(rows)
    for name in (
        "grip_rx_ns",
        "grip_rx_seq",
        "grip_send_start_ns",
        "grip_write_completed_ns",
        "grip_send_end_ns",
        "owner_receipt_end_ns",
    ):
        ticks[name] = pd.array([row[name] for row in rows], dtype="Int64")
    native = pd.DataFrame(
        [
            {
                "run_uid": run_uid,
                "episode_uid": episode_uid,
                "sequence": row["sequence"],
                "timestamp_ns": row["timestamp_ns"],
                "arrival_timestamp_ns": row["arrival_timestamp_ns"],
                "is_valid": row["is_valid"],
                "status": row["status"],
                "error": row.get("error"),
                "force_left_N": row["values"].get("left.normal_force"),
                "force_right_N": row["values"].get("right.normal_force"),
            }
            for row in raw
        ]
    )
    for name in ("force_left_N", "force_right_N"):
        native[name] = pd.to_numeric(native[name]).astype(float)
    ticks["q_measured_deg"] = pd.to_numeric(ticks["q_measured_deg"]).astype(float)
    ticks["q_sent_deg"] = pd.to_numeric(ticks["q_sent_deg"]).astype(float)
    prefix = f"tables/{episode_uid}"
    files = {"ticks": f"{prefix}/ticks.parquet", "native_force": f"{prefix}/native_force.parquet"}
    write_response_tables(
        output / prefix,
        ticks,
        native,
        {
            "source": "bench_trace",
            "run_uid": run_uid,
            "episode_uid": episode_uid,
            "control_sha256": source_files[CONTROL_FILE]["sha256"],
            "raw_sha256": source_files[RAW_FILE]["sha256"],
            "control_rows": len(ticks),
            "native_rows": len(native),
            "successful": int(ticks.submission_complete.sum()),
        },
    )
    return files, ticks, native


def review_attempt(entry, control, profile):
    """Reconcile the issued plan, exact held wire reference and terminal event with original rows."""
    request_id = entry["request_id"]
    origin = next(
        (r for r in control if r.get("probe_registration", {}).get("request_id") == request_id), None
    )
    event = next(
        (
            e
            for r in control
            for key in ("probe_event", "probe_terminal")
            if (e := r.get(key, {})).get("request_id") == request_id and e.get("status") != "recovered"
        ),
        {},
    )
    recovered = any(
        r.get("probe_terminal", {}).get("request_id") == request_id
        and r["probe_terminal"]["status"] == "recovered"
        for r in control
    )
    attempt = dict(entry)
    attempt.update(
        tick_id=None, status="excluded", reason=None, held_reference_verified=False, recovered=recovered
    )
    if origin is None:
        attempt["reason"] = entry.get("operator_rejection") or event.get("reason") or "no_owner_decision"
        return attempt, None
    probe = origin.get("probe", {})
    if probe.get("stage") != "hold" or probe.get("request_id") != request_id:
        attempt["reason"] = event.get("reason") or origin.get("failure_reason") or "owner_did_not_start_probe"
        return attempt, None
    receipt = axis_receipt(origin)
    decision = origin["decision_anchor_ns"]
    wire = receipt.get("submitted_deg")
    write_ns = receipt.get("write_completed_ns")
    deadline = entry["hold_until_ns"]
    attempt.update(
        tick_id=origin["tick_id"],
        decision_ns=decision,
        submitted_deg=wire,
        write_completed_ns=write_ns,
        receipt_end_ns=receipt.get("send_end_ns"),
        owner_receipt_end_ns=origin.get("send_end_ns"),
        origin_position_receive_ns=origin.get("joint_receive_timestamp_ns"),
        start_state=probe["start_state"],
        terminal_reason=event.get("reason"),
    )
    if (
        origin["probe_registration"] != entry
        or not entry["known_at_ns"] < decision <= entry["start_by_ns"] < deadline
    ):
        attempt["reason"] = "registration_or_clock_mismatch"
        return attempt, None
    if wire is None:
        attempt["reason"] = (
            origin.get("failure_reason") or event.get("reason") or "initial_submission_missing"
        )
        return attempt, None
    first_clock = (receipt.get("send_start_ns"), write_ns, receipt.get("send_end_ns"))
    if (
        any(type(stamp) is not int for stamp in first_clock)
        or not decision <= first_clock[0] <= first_clock[1] <= first_clock[2]
    ):
        attempt["reason"] = "missing_or_inconsistent_first_write_clock"
        return attempt, None
    if write_ns >= entry["start_by_ns"]:
        attempt["reason"] = "initial_write_outside_registered_dispatch_window"
        return attempt, None
    if abs(wire - entry["q_target_deg"]) > profile["receipt_tolerance_deg"]:
        attempt["reason"] = "initial_reference_mismatch"
        return attempt, None
    window = [r for r in control if decision <= r["decision_anchor_ns"] < deadline]
    if any(r["send_status"] == "submitted" and r["q_sent_deg"] != wire for r in window):
        reason = "unregistered_reference_change"
    elif any(
        r["phase"] == "FAULT"
        or r["safety_override"]
        or r["clip_flags"]
        or r["send_status"] != "submitted"
        or r.get("teacher_active")
        or r.get("gripper_action_source") != "contact_probe"
        or axis_receipt(r).get("write_completed_ns") is None
        or axis_receipt(r)["write_completed_ns"] >= deadline
        for r in window
    ):
        reason = (
            next((r["failure_reason"] for r in window if r.get("failure_reason")), None)
            or event.get("reason")
            or "hold_interrupted"
        )
    elif not control or control[-1]["decision_anchor_ns"] < deadline:
        reason = "recording_ended_during_hold"
    else:
        reason = None
        attempt["held_reference_verified"] = True
    attempt["status"] = "completed" if reason is None and recovered else "excluded"
    attempt["reason"] = reason or (None if recovered else event.get("reason") or "recovery_unconfirmed")
    spec = dict(entry, tick_id=origin["tick_id"])
    return attempt, spec


def clocks(audit, attempts):
    keys = {(row["run_uid"], row["tick_id"]): row for row in attempts if row.get("tick_id") is not None}
    rows = []
    for item in audit:
        attempt = keys.get((item["run_uid"], item.get("tick_id")))
        if not attempt or item.get("horizon_ms") is None:
            continue
        row = dict(
            item,
            request_id=attempt["request_id"],
            known_at_ns=attempt["known_at_ns"],
            decision_ns=attempt["decision_ns"],
            write_completed_ns=attempt["write_completed_ns"],
            receipt_end_ns=attempt["receipt_end_ns"],
            owner_receipt_end_ns=attempt["owner_receipt_end_ns"],
            attempt_status=attempt["status"],
            attempt_reason=attempt["reason"],
        )
        row["label_target_ns"] = row["decision_ns"] + row["horizon_ms"] * MS
        for kind in ("force", "position"):
            stamp = row.get(f"{kind}_source_ns")
            if stamp is not None:
                for anchor in ("decision", "write_completed", "receipt_end"):
                    reference = row[f"{anchor}_ns"]
                    row[f"{kind}_since_{anchor}_ms"] = None if reference is None else (stamp - reference) / MS
        if row.get("force_source_ns") and row.get("position_source_ns"):
            row["position_minus_force_ms"] = (row["position_source_ns"] - row["force_source_ns"]) / MS
        rows.append(row)
    return rows


def distribution(values):
    values = np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=float)
    result = {"count": len(values), "p05": None, "median": None, "p95": None, "std": None}
    if len(values):
        result.update(
            zip(("p05", "median", "p95"), map(float, np.quantile(values, (0.05, 0.5, 0.95))), strict=True)
        )
        result["std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
    return result


def recommend_configuration(stream, control, raw, *, zero_interval=None, settled_interval=None):
    """Summarize observed noise, timing and state ranges without choosing a motion envelope."""
    sensor_fields = ("left.normal_force", "right.normal_force")
    native = sorted(
        (r for r in raw if r.get("is_valid") and all(k in r.get("values", {}) for k in sensor_fields)),
        key=lambda row: row["timestamp_ns"],
    )
    source_ns = np.unique([r["timestamp_ns"] for r in native])
    positions = {
        row["joint_receive_timestamp_ns"]: row["q_measured_deg"]
        for row in control
        if row.get("feedback_valid")
        and row.get("joint_receive_timestamp_ns") is not None
        and row.get("q_measured_deg") is not None
    }
    position_ns = np.array(sorted(positions))
    movement = np.abs(np.diff([positions[t] for t in position_ns]))
    movement = movement[movement > 1e-9]
    stable_ticks = [
        row
        for row in control
        if row.get("force_valid")
        and row.get("feedback_valid")
        and (
            settled_interval[0] <= row["decision_anchor_ns"] <= settled_interval[1]
            if settled_interval
            else (row.get("probe") or {}).get("ready") is True
        )
    ]
    matched_start = [
        row["probe"]["start_state"] for row in stable_ticks if (row.get("probe") or {}).get("start_state")
    ]
    stable_native = []
    intervals = []
    for row in stable_ticks:
        anchor = row["decision_anchor_ns"]
        if intervals and anchor - intervals[-1][-1] <= 30 * MS:
            intervals[-1][-1] = anchor
        else:
            intervals.append([anchor, anchor])
    stamps = np.array([r["timestamp_ns"] for r in native])
    for start, end in intervals:
        stable_native.extend(native[stamps.searchsorted(start) : stamps.searchsorted(end, side="right")])
    unloaded = (
        []
        if zero_interval is None
        else native[
            stamps.searchsorted(zero_interval[0]) : stamps.searchsorted(zero_interval[1], side="right")
        ]
    )
    timing = {
        "control_period_ms": distribution(
            row["dt_control_s"] * 1000
            for row in control
            if not row.get("communication_only") and row.get("dt_control_s") is not None
        ),
        "valid_native_interval_ms": distribution(np.diff(source_ns) / MS),
        "position_receipt_interval_ms": distribution(np.diff(position_ns) / MS),
        "force_arrival_lag_ms": distribution(
            (r["arrival_timestamp_ns"] - r["timestamp_ns"]) / MS for r in native
        ),
    }
    measured = {
        key: distribution(x.get(key) for x in matched_start)
        for key in sorted(set().union(*(x.keys() for x in matched_start)))
    }
    return {
        "stream": str(stream.resolve()),
        "zero_load_interval_ns": zero_interval,
        "steady_selection": "operator_marked_window" if settled_interval else "probe_ready",
        "zero_load_N": {k: distribution(r["values"][k] for r in unloaded) for k in sensor_fields},
        "steady_native_N": {k: distribution(r["values"][k] for r in stable_native) for k in sensor_fields},
        "steady_selected_N": {
            k: distribution(r.get(field) for r in stable_ticks)
            for k, field in zip(sensor_fields, ("force_left_N", "force_right_N"), strict=True)
        },
        "start_state_observed": measured,
        "candidate_match_spans_p05_p95": {
            k: v["p95"] - v["p05"] for k, v in measured.items() if v["p95"] is not None
        },
        "timing": timing,
        "raw_rows": len(raw),
        "valid_native_unique": len(source_ns),
        "valid_native_rate_hz_over_recording": float(
            (len(source_ns) - 1) * 1e9 / (source_ns[-1] - source_ns[0])
        )
        if len(source_ns) > 1
        else None,
        "position_changes_deg": distribution(movement),
        "minimum_observed_position_change_deg": float(movement.min()) if len(movement) else None,
        "candidate_label_tolerance_ms": {
            name: metric["p95"] / 2 if metric["p95"] is not None else None
            for name, metric in (
                ("force", timing["valid_native_interval_ms"]),
                ("position", timing["position_receipt_interval_ms"]),
            )
        },
    }


def observed_responses(samples, coverage, attempts, resolution):
    matched = {
        (row.run_uid, row.tick_id, row.horizon_ms)
        for row in coverage.itertuples()
        if row.comparison_status == "matched_for_comparison"
    }
    lookup = {(row["run_uid"], row["tick_id"]): row for row in attempts if row["tick_id"] is not None}
    rows = []
    for key, _, _, labels in samples:
        for horizon, values in zip(HORIZONS_MS, labels, strict=True):
            if not np.isfinite(values).all():
                continue
            trial = key["run_uid"], key["tick_id"]
            a = lookup[trial]
            rows.append(
                {
                    **key,
                    "request_id": a["request_id"],
                    "action": a["action"],
                    "horizon_ms": horizon,
                    "matched": (*trial, horizon) in matched,
                    "no_resolved_movement": abs(values[2]) <= resolution,
                    **dict(zip(OUTPUTS, map(float, values), strict=True)),
                }
            )
    frame = pd.DataFrame(rows)
    if frame.empty or not frame.matched.any():
        return frame, pd.DataFrame()
    group = ["split", "condition_id", "match_group", "horizon_ms"]
    equal_grasp = (
        frame[frame.matched].groupby([*group, "run_uid", "action"], as_index=False)[list(OUTPUTS)].mean()
    )
    comparisons = []
    for keys, block in equal_grasp.groupby(group):
        means = block.groupby("action")[list(OUTPUTS)].mean()
        n = block.groupby("action").run_uid.nunique()
        by_grasp = block.pivot(index="run_uid", columns="action", values=list(OUTPUTS)).dropna()
        for action in ("open", "close"):
            # All three interventions must have usable labels in the same regrasp.
            paired = by_grasp.xs(action, axis=1, level="action") - by_grasp.xs("hold", axis=1, level="action")
            comparisons.append(
                {
                    **dict(zip(group, keys, strict=True)),
                    "contrast": f"{action}_minus_hold",
                    "action_grasps": int(n[action]),
                    "hold_grasps": int(n["hold"]),
                    **(means.loc[action] - means.loc["hold"]).to_dict(),
                    "complete_triplet_grasps": len(paired),
                    **{f"paired_mean_{key}": paired[key].mean() for key in OUTPUTS},
                    **{f"paired_sd_{key}": paired[key].std(ddof=1) for key in OUTPUTS},
                }
            )
    return frame, pd.DataFrame(comparisons)


def plot_time_series(attempts, tables, output, cap_ms):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for attempt in attempts:
        if attempt.get("decision_ns") is None or attempt["run_uid"] not in tables:
            continue
        ticks, raw = tables[attempt["run_uid"]]
        decision = attempt["decision_ns"]
        start = decision - round(cap_ms * MS)
        end = attempt["hold_until_ns"] + round(cap_ms * MS)
        f = raw[raw.timestamp_ns.between(start, end)]
        q = ticks[ticks.feedback_valid & ticks.grip_rx_ns.between(start, end)].drop_duplicates("grip_rx_seq")
        u = ticks[ticks.submission_complete & ticks.grip_write_completed_ns.between(start, end)]
        fig, (force, angle) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, layout="constrained")
        for side, color in (("left", "#226f99"), ("right", "#b7472b")):
            force.plot(
                (f.timestamp_ns - decision) / MS,
                f[f"force_{side}_N"].where(f.is_valid),
                color=color,
                label=side,
            )
        angle.plot((q.grip_rx_ns - decision) / MS, q.q_measured_deg, ".-", label="Position received")
        angle.step(
            (u.grip_write_completed_ns - decision) / MS, u.q_sent_deg, where="post", label="Written reference"
        )
        for axis in (force, angle):
            axis.axvline(0, color="#666666", linestyle=":", label="Decision")
            for key, color, label in (
                ("write_completed_ns", "#3d823f", "Write complete"),
                ("receipt_end_ns", "#9575ad", "Receipt end"),
                ("hold_until_ns", "#888888", "Hold deadline"),
            ):
                if attempt.get(key) is not None:
                    axis.axvline((attempt[key] - decision) / MS, color=color, linestyle="--", label=label)
            axis.grid(axis="y", alpha=0.18)
            axis.legend(loc="best", ncol=2, fontsize=8)
        force.set(ylabel="Finger force (N)")
        angle.set(xlabel="Host time from decision (ms)", ylabel="Motor angle (deg)")
        fig.suptitle(
            f"{attempt['backend']} | {attempt['action']} | {attempt['status']} | {attempt['request_id'][:8]}"
        )
        fig.savefig(output / f"response_{attempt['request_id']}.png", dpi=145)
        plt.close(fig)


def generate_report(roots, output):
    output = output.resolve()
    if any(output.is_relative_to(root.resolve() / "stream") for root in roots):
        raise ValueError("Keep derived evidence outside the immutable original stream")
    output.mkdir(parents=True, exist_ok=False)
    inputs, attempts, trials, tables, suggestions = [], [], [], {}, []
    profile = None
    for root in roots:
        session = read_json(root / "session.json")
        if session["schema"] != "b601.contact_probe.session/1":
            raise ValueError(f"Unknown probe session schema in {root}")
        if profile is None:
            profile = session["profile"]
        elif profile != session["profile"]:
            raise ValueError("Compare runs with the same frozen probe profile in one report")
        entries = json_lines(root / "probe_requests.jsonl")
        if len({r["request_id"] for r in entries}) != len(entries):
            raise ValueError("Duplicate registration ID")
        stream = root / "stream"
        verified = validate_trace(stream, require_complete=False)
        manifest_path = stream / MANIFEST_FILE
        manifest = read_json(manifest_path) if manifest_path.exists() else {}
        run_uid = manifest.get("run_uid") or f"unavailable-{sha256_file(root / 'session.json')[:20]}"
        # BenchTrace has no dataset episode. Its one-grasp run UID supplies both unique keys.
        episode_uid = run_uid
        field_status, external_intervals, field_error = field_review(root, session["backend"])
        meta = {
            "run_uid": run_uid,
            "episode_uid": episode_uid,
            "split": session["split"],
            "session_id": session["session_id"],
            "condition_id": profile["condition_id"],
            "minimum_distinct_command_deg": profile["minimum_distinct_command_deg"],
            "external_intervention_intervals_ns": external_intervals,
            "field_observation_status": field_status,
            "probes": [],
        }
        inputs.append(
            {
                "root": str(root.resolve()),
                "backend": session["backend"],
                "run_uid": run_uid,
                "trace_complete": verified.get("complete"),
                "trace_integrity": verified["valid"],
                "trace_errors": verified["errors"],
                "trace_statistics": verified["statistics"],
                "registration_sha256": sha256_file(root / "probe_requests.jsonl"),
                "stream_manifest_sha256": sha256_file(manifest_path) if manifest_path.exists() else None,
                "support_confirmation": session.get("support_confirmation"),
                "field_observation_status": field_status,
                "field_observation_error": field_error,
            }
        )
        control = json_lines(stream / CONTROL_FILE) if verified["valid"] else []
        run_attempts = []
        for entry in entries:
            attempt, spec = review_attempt(entry, control, profile)
            attempt.update(run_uid=run_uid, backend=session["backend"], session_id=session["session_id"])
            if not verified["valid"]:
                attempt["reason"] = "unavailable_trace:" + (
                    verified["errors"][0] if verified["errors"] else "unknown"
                )
            elif (
                session["backend"] == "b601" and meta["split"] != "dev" and field_status != "onsite_reviewed"
            ):
                attempt.update(
                    status="excluded", reason="field_observation_required_for_calibration_or_training"
                )
            elif spec is not None:
                meta["probes"].append(spec)
            run_attempts.append(attempt)
        attempts.extend(run_attempts)
        scorable_ids = {p["request_id"] for p in meta["probes"]}
        meta["unavailable_probes"] = [r for r in run_attempts if r["request_id"] not in scorable_ids]
        if not meta["probes"]:
            meta["unavailable_reason"] = "no_verified_probe_origin"
            meta["probes"] = entries
        if control:
            raw = json_lines(stream / RAW_FILE)
            suggestions.append(recommend_configuration(stream, control, raw))
        if control and entries:
            files, ticks, native = export_tables(
                control, raw, run_uid, episode_uid, output, manifest["files"]
            )
            meta.update(files)
            tables[run_uid] = ticks, native
        trials.append(meta)
    probe_manifest = output / "probe_manifest.json"
    save_json(
        probe_manifest, {"schema": SCHEMA, "match_max_span": profile["match_max_span"], "trials": trials}
    )
    config = read_json(DEFAULT_CONFIG)
    for key in ("receipt_tolerance_deg", "force_label_tolerance_ms", "position_label_tolerance_ms"):
        config["response"][key] = profile[key]
    save_json(output / "response_config.json", config)

    samples, audit, evaluation_error = [], [], None
    try:
        splits = {t["split"] for t in trials}
        allowed = ("oracle_calibration",) if splits == {"oracle_calibration"} else ("train", "dev")
        samples, audit = read_manifest(probe_manifest, config["response"], allowed_splits=allowed)
    except (OSError, TypeError, ValueError, KeyError) as error:
        evaluation_error = f"{type(error).__name__}: {error}"
    # Stage 9A ignores unavailable probe entries in a partially usable grasp.
    # Expand these to the requested three horizons in the report's own denominator.
    audit = [item for item in audit if item.get("horizon_ms") is not None]
    for meta in trials:
        for attempt in meta["unavailable_probes"]:
            audit.extend(
                {
                    "run_uid": meta["run_uid"],
                    "tick_id": attempt["tick_id"],
                    "request_id": attempt["request_id"],
                    "session_id": meta["session_id"],
                    "split": meta["split"],
                    "condition_id": meta["condition_id"],
                    "match_group": attempt["match_group"],
                    "candidate_delta_deg": attempt.get("candidate_delta_deg"),
                    "horizon_ms": ms,
                    "status": "unavailable_probe",
                    "reason": attempt["reason"],
                }
                for ms in HORIZONS_MS
            )
    covered = comparison_coverage(audit)
    covered.to_csv(output / "origin_audit.csv", index=False)
    clock_rows = clocks(audit, attempts)
    clock_frame(clock_rows).to_csv(output / "time_alignment.csv", index=False)
    observations, comparisons = observed_responses(
        samples, covered, attempts, profile["angle_resolution_deg"]
    )
    observations.to_csv(output / "responses.csv", index=False)
    comparisons.to_csv(output / "paired_responses.csv", index=False)
    clock_frame(attempts).to_csv(output / "attempts.csv", index=False)
    plot_time_series(attempts, tables, output, cap_ms=100)

    attempt_counts = dict(Counter(a["status"] for a in attempts))
    reasons = dict(Counter(a["reason"] for a in attempts if a["reason"]))
    horizons = {
        str(ms): {
            "registered": len(attempts),
            "evaluated": sum(
                item.get("horizon_ms") == ms and item["status"] != "unavailable_probe" for item in audit
            ),
            "valid": sum(item.get("horizon_ms") == ms and item["status"] == "valid" for item in audit),
            "matched": int(
                (covered.horizon_ms.eq(ms) & covered.comparison_status.eq("matched_for_comparison")).sum()
            )
            if not covered.empty
            else 0,
        }
        for ms in HORIZONS_MS
    }
    aligned = [r for r in clock_rows if r["status"] == "valid"]
    timing = {}
    for key in ("force_offset_ms", "position_offset_ms", "position_minus_force_ms"):
        values = [abs(row[key]) for row in aligned if key in row and math.isfinite(row[key])]
        timing[f"max_abs_{key}"] = max(values, default=None)
    receipt = {
        "registered_attempts": len(attempts),
        "attempt_counts": attempt_counts,
        "exclusion_reasons": reasons,
        "trace_inputs": inputs,
        "horizons_ms": horizons,
        "timing": timing,
        "evaluation_error": evaluation_error,
        "held_references_verified": sum(a["held_reference_verified"] for a in attempts),
        "paired_contrasts": len(comparisons),
        "no_resolved_movement_labels": 0
        if observations.empty
        else int(observations.no_resolved_movement.sum()),
        "probe_manifest_sha256": sha256_file(probe_manifest),
    }
    save_json(output / "configuration_suggestions.json", {"runs": suggestions, "horizon_offsets": timing})
    save_json(output / "report.json", receipt)
    lines = [
        "# Contact probe readback",
        "",
        f"Registered attempts: {len(attempts)}. Terminal results: {attempt_counts}.",
        f"Verified held references: {receipt['held_references_verified']}. Paired contrasts: {len(comparisons)}.",
        f"Exclusions: {reasons}. Evaluation error: {evaluation_error}.",
        "",
        "| Horizon from decision | Registered | Audited | Valid | Matched |",
        "|---:|---:|---:|---:|---:|",
    ]
    for ms, counts in horizons.items():
        lines.append(
            f"| {ms} ms | {counts['registered']} | {counts['evaluated']} | {counts['valid']} | {counts['matched']} |"
        )
    lines.extend(
        [
            "",
            f"Maximum absolute timing errors (valid labels, ms): {timing}.",
            "",
            f"Support and intervention evidence: {dict(Counter(r['field_observation_status'] for r in inputs))}.",
            "",
            "Raw source and arrival, decision, host write, per-axis receipt end and position receive appear in `time_alignment.csv`.",
            "`paired_responses.csv` reports matched open minus hold and close minus hold. `attempts.csv` retains all registrations.",
            "paired_mean_* and paired_sd_* use complete triplets in the same regrasp. SD is unavailable for fewer than two independent grasps.",
        ]
    )
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--suggest-only",
        action="store_true",
        help="diagnose an existing run or BenchTrace without a probe profile",
    )
    parser.add_argument("--zero-interval-ns", metavar=("START", "END"), type=int, nargs=2)
    parser.add_argument("--settled-interval-ns", metavar=("START", "END"), type=int, nargs=2)
    args = parser.parse_args()
    if args.suggest_only:
        if len(args.runs) != 1:
            parser.error("Choose one BenchTrace, so operator intervals use the same monotonic clock")
        for interval in (args.zero_interval_ns, args.settled_interval_ns):
            if interval is not None and not 0 <= interval[0] < interval[1]:
                parser.error("Intervals must be ordered nonnegative host-monotonic nanoseconds")
        stream = args.runs[0].resolve()
        if (stream / "stream").is_dir():
            stream = stream / "stream"
        elif (stream / "trace").is_dir():
            stream = stream / "trace"
        if args.output.resolve().is_relative_to(stream):
            parser.error("Keep the derived suggestions outside the original trace")
        receipt = validate_trace(stream, require_complete=False)
        if not receipt["valid"]:
            parser.error("Trace integrity failed: " + "; ".join(receipt["errors"]))
        result = recommend_configuration(
            stream,
            json_lines(stream / CONTROL_FILE),
            json_lines(stream / RAW_FILE),
            zero_interval=args.zero_interval_ns,
            settled_interval=args.settled_interval_ns,
        )
        args.output.mkdir(parents=True, exist_ok=False)
        save_json(args.output / "configuration_suggestions.json", result)
        print(args.output / "configuration_suggestions.json")
        return
    if args.zero_interval_ns is not None or args.settled_interval_ns is not None:
        parser.error("Use marked stationary intervals with --suggest-only")
    receipt = generate_report(args.runs, args.output)
    print(
        json.dumps(
            {
                key: receipt[key]
                for key in ("registered_attempts", "attempt_counts", "horizons_ms", "evaluation_error")
            }
        )
    )


if __name__ == "__main__":
    main()
