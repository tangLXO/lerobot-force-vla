"""Separate paired V, later D placements, actual D20 force stream and the failed read-only recheck."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from fv04_bench import ROOT, revision, save_json
from fv04_observed import read
from fv04_regrasp_report import emit
from fv04_static_data import loaded_recheck

from lerobot.force_student.fv04_online import successful_write
from lerobot.force_student.pilot_data import sha256_file

PREDICTION = "a892db3de1863a7cf2a88d63418fd505afa6b218"


def placement(root, d, v, out):
    """The paired panel stays unchanged. Classify loading order within separately observed placements."""
    prereg = "research/tasks/FV-04-TRAIN-EVAL/next/B_FIRST_LOAD.md"
    raw = subprocess.check_output(["git", "show", PREDICTION + ":" + prereg], cwd=ROOT, env=os.environ.copy())
    if (ROOT / prereg).read_bytes().replace(b"\r\n", b"\n") != raw:
        raise ValueError("Changed interpretation")
    prior_time = subprocess.check_output(
        ["git", "show", "-s", "--format=%cI", PREDICTION], cwd=ROOT, env=os.environ.copy(), text=True
    ).strip()
    operator = read(root / "teacher25b/dev-B/onsite.json")
    if pd.Timestamp(prior_time) >= pd.Timestamp(operator["when_registered"]):
        raise ValueError("Check the prospective chronology")
    frames = []
    for family, source in (("V", v), ("D", d)):
        z = source.copy()
        z["episode"] = z.placement if family == "D" else "V-" + z.slot
        if family == "V":
            z = z.sort_values("ordinal")
        z["source"] = family
        z["within_placement"] = z.groupby("episode").cumcount() + 1
        z["target_exposure"] = z.groupby(["episode", "target_N"]).cumcount() + 1
        z["first_three"] = z.target_N.eq(3) & z.target_exposure.eq(1)
        for key in ["station", "touch_interpolated_deg"]:
            z["next_" + key] = z.groupby("episode")[key].shift(-1)
        frames.append(z)
    f = pd.concat(frames, ignore_index=True)
    f["shift_deg"] = f.next_touch_interpolated_deg - f.touch_interpolated_deg
    f["drop_observed"] = (f.impulse_drop20_N >= 1) & (f.dip_left_N >= 0.8) & (f.dip_right_N >= 0.8)
    if f.station.duplicated().any():
        raise ValueError("Repeated window")
    panel = f.loc[
        f.slot.eq("B"),
        [
            "source",
            "episode",
            "station",
            "within_placement",
            "group",
            "target_N",
            "target_exposure",
            "first_three",
            "touch_interpolated_deg",
            "impulse_drop20_N",
            "dip_begin_ms",
            "dip_end_ms",
            "dip_left_N",
            "dip_right_N",
            "drop_observed",
            "approx_dip_motion_deg",
            "next_station",
            "shift_deg",
            "band",
            "complete",
            "passed",
        ],
    ]
    emit(panel, out / "b_order.csv")
    first = panel[panel.first_three]
    if set(first.station) != {"V13", "D03", "D20"} or set(f.loc[f.drop_observed, "station"]) != set(
        first.station
    ):
        raise ValueError("New event changes interpretation")
    test = first.set_index("station").loc["D20"]
    prediction = {
        "preregistered": PREDICTION,
        "registered": prior_time,
        "before_placement": True,
        "text_sha256": hashlib.sha256(raw).hexdigest(),
        "D19_drop_N": float(panel[panel.station == "D19"].iloc[0].impulse_drop20_N),
        "D20_touch_deg": float(test.touch_interpolated_deg),
        "D20_angle_in_descriptive_range": bool(-246 <= test.touch_interpolated_deg <= -243.5),
        "D20_bilateral_drop": bool(test.drop_observed),
        "D20_drop_N": float(test.impulse_drop20_N),
        "D20_drop_duration_ms": float(test.dip_end_ms - test.dip_begin_ms),
        "D21_first_touch_deg": None,
        "D21_shift_deg": None,
        "D22_first_touch_deg": None,
        "full_pattern": "not evaluable, D21 stopped before actuation and D22 not attempted",
    }
    save_json(out / "first_load.json", prediction)
    # These conditional rows expose the influence of the first 3 N visit, not an alternate score.
    series = []
    cells = ["group", "slot", "target_N"]
    for tag, subset in [
        ("all_started", f),
        ("startup_zero_penalty_band_only", f),
        ("scored_complete_only", f[f.complete]),
        ("complete_except_first_B_3N", f[f.complete & ~(f.slot.eq("B") & f.first_three)]),
    ]:
        stats = subset.groupby(cells).agg(
            n=("station", "size"),
            observed=("band", "count"),
            passed=("passed", "sum"),
            band=("band", "mean"),
            mae_N=("mae_N", "mean"),
            build=("build_ms", "median"),
        )
        if tag == "startup_zero_penalty_band_only":
            # D14 never made contact. Keep the missing-count field and do not impute other metrics.
            stats["band"] *= stats.observed / stats.n
        if len(stats) != 20:
            raise ValueError("Unequal set of cells")
        a = stats.groupby(level="group")[["n", "observed", "passed"]].sum()
        means = stats.groupby(level="group")[["band", "mae_N", "build"]].mean()
        rows = a.join(means).reset_index()
        rows["relative_to_teacher_pp"] = (rows.band - means.at["I-P 2/25", "band"]) * 100
        series.append(rows.assign(subset=tag))
    emit(pd.concat(series, ignore_index=True), out / "sensitivity.csv")
    return prediction


def stop_evidence(root, out):
    """Reconcile the scored interval with all measured force, then trace the correction through both readbacks."""
    correction = loaded_recheck(root)
    p = root / "teacher25b/dev-B/D20"
    q = root / "teacher25c/dev-B/D21"
    e = read(p / "physical-01/execution.json")
    m = e["score"]
    t = m["primary"]["start_ns"]
    end = m["primary"]["end_ns"]

    def records(key):
        f = p / "physical-01/trace" / key
        if sha256_file(f) != e["stream_sha256"][key]:
            raise ValueError("Changed trace")
        return list(map(json.loads, f.read_bytes().splitlines()))

    control = records("control.jsonl")
    samples = [a for a in records("raw_force.jsonl") if t < a["timestamp_ns"] <= end]
    fresh = [a for a in samples if a["arrival_timestamp_ns"] <= end]
    ts = np.array([a["timestamp_ns"] - t for a in fresh])
    b = np.array([[a["values"][k + ".normal_force"] for k in ("left", "right")] for a in fresh])
    dt = np.diff(ts)
    f = b.mean(axis=1)
    if (
        not all(a["is_valid"] for a in samples)
        or np.any(dt <= 0)
        or np.any(dt > 10_000_000)
        or not e["shutdown"]["transport_closed"]
        or e["window_pass"]
        or e["force_pass"]
    ):
        raise ValueError("Timing or cessation mismatch")
    (i,) = np.flatnonzero(f < 0.1)
    trigger = fresh[i]
    cutoff = trigger["arrival_timestamp_ns"]
    writes = [
        r for r in control if r.get("feedback_stage") == "force_feedback" and successful_write(r) is not None
    ]
    first = next(r for r in writes if r["decision_anchor_ns"] >= cutoff)
    if (
        len(writes) != 149
        or first["tick_id"] != 28
        or trigger["sequence"] != 237
        or trigger["sequence"] in [r["force_sequence"] for r in writes]
    ):
        raise ValueError("Unmatched low pair")
    coverage = float(dt[:i].sum() / (end - t))
    if abs(coverage - m["primary"]["coverage"]) > 1e-10:
        raise ValueError("Coverage differs")
    raw_abs = np.abs(f[:-1] - 3)
    reason = e["shutdown"]["fault_disposition"]
    if reason["reason"] != "fv04_supported_window_end" or reason["send_start_ns"] < end:
        raise ValueError("Different shutdown trigger")
    brief = {
        "scored_complete": False,
        "official_in_band": m["primary"]["in_band"],
        "scored_coverage": coverage,
        "scored_mae_N": m["primary"]["observed_mae_N"],
        "acquired_by_source_time": len(samples),
        "arrived_inside_window": len(fresh),
        "max_interval_ms": float(dt.max() / 1e6),
        "observations_before_low": int(i),
        "observations_after_low": int(len(f) - 1 - i),
        "stop_reason": reason["reason"],
        "disable_transmit_started_after_end_ms": (reason["send_start_ns"] - end) / 1e6,
        "raw_only_first_in_band_ms": float(ts[np.flatnonzero(raw_abs <= 0.25)[0]] / 1e6),
        "raw_only_final_second_sample_mean_N": float(f[ts > 2e9].mean()),
        "raw_only_peak_bilateral_mean_N": float(f.max()),
        "low_sequence": trigger["sequence"],
        "low_time_ms": float(ts[i] / 1e6),
        "low_arrival_ms": (cutoff - t) / 1e6,
        "left_N": float(b[i, 0]),
        "right_N": float(b[i, 1]),
        "mean_N": float(f[i]),
        "actual_peak_left": float(b[:, 0].max()),
        "actual_peak_right": float(b[:, 1].max()),
        "raw_only_uncut_fraction": float(dt[raw_abs <= 0.25].sum() / (end - t)),
        "raw_only_uncut_mae_N": float(np.average(raw_abs, weights=dt)),
        "raw_only_uncut_coverage": float(dt.sum() / (end - t)),
        "sent_before_score_cut": sum(int(r["send_end_ns"] < cutoff) for r in writes),
        "sent_after_score_cut": sum(int(r["send_end_ns"] >= cutoff) for r in writes),
        "next_delta_deg": first["q_sent_deg"] - first["q_prev_sent_deg"],
        "next_sent_ms": (first["send_end_ns"] - t) * 1e-6,
        "command_source": first["gripper_action_source"],
        "last_receipt": sha256_file(p / "physical-01/execution.json"),
    }
    save_json(out / "d20_score.json", brief)
    rows = []
    for name, file in [("D20_shutdown", p / "post-stop.json"), ("D21_read_only", q / "open-passive.json")]:
        z = read(file)
        forces = z["raw_force"]
        angle = [
            j["position_deg"] for a in z["angle_batches"] for j in a["feedback"] if j["name"] == "gripper"
        ]
        batches = z["angle_batches"]
        axes = {
            "shoulder_pan",
            "shoulder_lift",
            "elbow_flex",
            "wrist_flex",
            "wrist_yaw",
            "wrist_roll",
            "gripper",
        }
        if not (
            z["final_disabled_observed"]
            and z["angle_resources_released"]
            and z["force_resources_released"]
            and not z["motor_commands"]
            and len(batches) >= 2
            and all(
                len(a["feedback"]) == 7 and {j["name"] for j in a["feedback"]} == axes
                for a in (batches[0], batches[-1])
            )
            and all([j["name"] for j in a["feedback"]] == ["gripper"] for a in batches[1:-1])
            and not z["force_overflow"]
            and not z["cleanup_errors"]
            and all(j["status_code"] == 0 for a in z["angle_batches"] for j in a["feedback"])
            and all(a["is_valid"] for a in forces)
        ):
            raise ValueError("Unverified readback")
        force = np.array([[s["values"][k + ".normal_force"] for k in ("left", "right")] for s in forces])
        if name == "D20_shutdown":
            first_read = forces[0]["timestamp_ns"]
        rows.append(
            {
                "stage": name,
                "pairs": len(force),
                "left_N": np.mean(force[:, 0]),
                "right_N": np.mean(force[:, 1]),
                "mean_N": force.mean(),
                "minimum_mean_N": force.mean(1).min(),
                "maximum_mean_N": force.mean(1).max(),
                "angle_reads": len(angle),
                "all_axis_checks": 2,
                "angle_start_deg": angle[0],
                "angle_end_deg": angle[-1],
                "angle_min_deg": min(angle),
                "angle_max_deg": max(angle),
                "elapsed_s": (forces[0]["timestamp_ns"] - first_read) * 1e-9,
                "disabled": True,
                "resources_released": True,
                "read_commands": 0,
                "sha256": sha256_file(file),
            }
        )
    emit(pd.DataFrame(rows), out / "post_stop.csv")
    if abs(rows[-1]["mean_N"] - correction["mean_N"]) > 1e-10:
        raise ValueError("Final read and correction disagree")
    save_json(
        out / "status.json",
        {
            "test_status": "operator_paused",
            "observed_disabled": True,
            "unloaded": False,
            "D20_automatic_return": False,
            "D21_read_only": True,
            "D22_started": False,
            "supersedes_unload_claim_only": True,
            "correction_sha256": sha256_file(q.parent / "operator-correction.json"),
        },
    )


def strata(root, d, out):
    actions = pd.read_csv(root / "real-fits/actions.csv")
    table = actions[(actions.predictor == "best") & (actions.uid != "ALL")].copy()
    source = d[d.split.eq("dev") & d.passed][["station", "grasp_uid", "slot", "target_N"]]
    z = table.merge(source, left_on="uid", right_on="grasp_uid", validate="many_to_one")
    if len(z) != len(table) or len(source) != 5:
        raise ValueError("Missing input or action")
    z["regime"] = z.group.str.split("/").str[0]
    per_window = z.groupby(["regime", "method", "phase", "slot", "station", "target_N"], as_index=False).agg(
        measured=("rows", "first"),
        seeds=("train_seed", "size"),
        mean_mae_deg=("mae_deg", "mean"),
        min_mae_deg=("mae_deg", "min"),
        max_mae_deg=("mae_deg", "max"),
        sign_over001=("sign_above001", "mean"),
    )
    emit(per_window, out / "by_window.csv")
    allwin = per_window[per_window.phase == "ALL"]
    wt = allwin.groupby(["regime", "method"]).mean_mae_deg.mean().rename("per_grip")
    alt = (
        allwin.groupby(["regime", "method", "slot"])
        .mean_mae_deg.mean()
        .groupby(level=[0, 1])
        .mean()
        .rename("per_placement")
    )
    emit(pd.concat([wt, alt], axis=1).reset_index(), out / "weighting.csv")
    pivot = z.pivot(index=["regime", "station", "phase", "train_seed"], columns="method", values="mae_deg")
    pivot["history_minus_summary"] = pivot["MLP-History"] - pivot["MLP-Summary"]
    pivot["late_minus_early"] = pivot["GRU-Late"] - pivot["GRU-Early"]
    emit(pivot.reset_index(), out / "per_visit_delta.csv")
    regimes = z.groupby(["regime", "method", "phase"], as_index=False).agg(
        mean_mae_deg=("mae_deg", "mean"), mean_sign_over001=("sign_above001", "mean")
    )
    emit(regimes, out / "per_stage.csv")


def assemble(root, out):
    out.mkdir(parents=True, exist_ok=False)
    d = pd.read_csv(root / "part-teacher-review/teacher_windows.csv")
    v = pd.read_csv(root / "reconcile-v2/pair2/fixed_position_attempts.csv")
    if len(d) != 22 or len(v) != 48 or int(d.accepted.sum()) != 3123 or d.labels.sum() != 2825:
        raise ValueError("Wrong denominator")
    prediction = placement(root, d, v, out)
    stop_evidence(root, out)
    strata(root, d, out)
    save_json(
        out / "check.json",
        {
            "code": revision(),
            "d_source": sha256_file(root / "part-teacher-review/teacher_windows.csv"),
            "files": {f.name: sha256_file(f) for f in sorted(out.glob("*")) if f.is_file()},
        },
    )
    print(prediction)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    assemble(**vars(p.parse_args()))
