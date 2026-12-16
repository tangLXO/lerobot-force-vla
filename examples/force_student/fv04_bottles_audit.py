"""Verify bilateral raw and command evidence without connecting to a sensor or a robot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import ROOT, revision, save_json
from fv04_bench_audit import read_stream, rescore
from fv04_bottles import (
    CALIBRATE,
    METHODS,
    SIMULATED,
    START,
    TARGETS,
    TUNE,
    WEIGHTS,
    allocation,
    key_digest,
    scope,
)
from fv04_evaluate import checkpoint
from fv04_observed import passive, read
from fv04_owner import audit_inputs
from fv04_station_compare import ip_at_observations
from fv04_station_model import station_model
from fv04_station_study import summarize
from fv04_transfer import events

from lerobot.force_control.trace import validate_trace
from lerobot.force_student.fv04 import CONTRACT
from lerobot.force_student.fv04_ds42 import DS_RUN, DS_SOURCE, Q_PROFILE, SOURCE_IP, check_q_policy
from lerobot.force_student.fv04_online import successful_write
from lerobot.force_student.fv04_scoring import Window, first_interruption, native_limits
from lerobot.force_student.fv04_station import digest as contract_digest
from lerobot.force_student.inference import load_inference
from lerobot.force_student.pilot_data import sha256_file


def replay_adaptive(rows, raw, info):
    """Reconstruct every estimate from the arrived native samples, actual angles and prior writes."""
    from types import SimpleNamespace

    from stage7_contact import local_slope

    from lerobot.force_control.teacher import TeacherProposal
    from lerobot.force_control.types import ControlPhase
    from lerobot.force_rl.adaptive_ip import AdaptiveIP, AdaptiveIPConfig
    from lerobot.force_student.fv04_online import History

    solver = AdaptiveIP(AdaptiveIPConfig(**info["adaptive"]), local_slope)
    hist = History()
    count = 0
    for row in rows:
        if "fv04" not in row:
            continue
        hist.observe(row)
        t = row["decision_anchor_ns"]
        if row.get("adaptive_ip") is not None:
            prefix = [a for a in raw if t - 200_000_000 < a[1] <= t and a[2] <= t]
            b = hist.batch(row, prefix)
            ob = SimpleNamespace(
                history=np.column_stack((b.force[0], b.force_mask[0])),
                timestamps_ns=b.force_time_ns[0],
                arrival_timestamps_ns=b.force_arrival_ns[0],
            )
            x = SimpleNamespace(
                now_ns=t,
                joint_received_ns=row["feedback_received_ns"],
                q_measured_deg=row["q_measured_deg"],
                q_prev_sent_deg=row["q_prev_sent_deg"],
                dt_control_s=row["dt_control_s"],
            )
            # The estimator reads the measured inputs above. Recompute the unscaled I-P action separately.
            prop = TeacherProposal(
                revision=0,
                phase=ControlPhase.FORCE_TRACK,
                next_phase=ControlPhase.FORCE_TRACK,
                inputs=x,
                command_enabled=True,
                target_N=info["target_N"],
                target_version=0,
                error_N=info["target_N"] - row["force_mean_N"],
                delta_i_deg=0.0,
                delta_p_deg=0.0,
                delta_raw_deg=0.0,
                u_raw_deg_s=0.0,
                q_candidate_deg=x.q_prev_sent_deg,
            )
            tmp = {"close_sign": row["close_sign"]}
            solver.propose(tmp, prop, ob)
            check = {**tmp["adaptive_ip"], "new_estimate": solver.estimated_at == t}
            if check != row["adaptive_ip"]:
                raise ValueError("Adaptive estimate differs from its causal inputs")
            count += 1
        write = successful_write(row)
        if write is not None and row["phase"] != "FAULT":
            hist.commit(row)
            solver.commit(write, row["q_sent_deg"])
    return count


def signed_ip(rows, info, gains=None):
    """Check the reset-seeded physical formula. Compare scaled and unscaled actions after effective limits."""
    resets = [r for r in rows if r.get("feedback_stage") == "reset" and successful_write(r) is not None]
    active = [
        r for r in rows if r.get("feedback_stage") == "force_feedback" and successful_write(r) is not None
    ]
    if not active:
        return {"ip_verified": 0}
    if len(resets) != 1:
        raise ValueError("No unique reset")
    k = info["teacher"]
    kp, ki = k["kp_deg_per_N"], k["ki_deg_per_N_s"]
    if (kp, ki) != (
        tuple(gains) if gains is not None else ((2.5, 12) if info["method"] == CALIBRATE else (2.0, 50))
    ):
        raise ValueError("Wrong gains")
    is_adapt = info["method"] == "adaptive"
    mode = "adaptive_ip" if is_adapt else "fixed_ip"
    pre = resets[0]
    f = np.asarray([q["force_mean_N"] for q in active])
    dt = np.asarray([q["dt_control_s"] for q in active])
    if info.get("supported", {}).get("cycle") is not None:
        targets = np.asarray([q["force_target_effective_N"] for q in active])
        if k["integral_deadband_N"] != 0.03 or k["p_force_filter_tau_s"] != 0.0:
            raise ValueError("Changed comparator dynamics")
        step = k["setpoint_gain_deg_per_N"] * np.diff(targets, prepend=info["target_N"])
        np.testing.assert_allclose([q["delta_setpoint_deg"] for q in active], step, rtol=0, atol=1e-10)
        nominal = ip_at_observations(f, dt, pre["force_mean_N"], targets, kp, ki) + step
    else:
        nominal = ip_at_observations(f, dt, pre["force_mean_N"], info["target_N"], kp, ki)
    if not all(
        r["controller_algorithm"] == mode
        and r["gripper_action_source"] == mode
        and not r["teacher_active"]
        and not r.get("student_prediction")
        and r["close_sign"] == 1
        for r in active
    ):
        raise ValueError("Hidden controller")
    if is_adapt:
        adapt = [r["adaptive_ip"] for r in active]
        mult = np.asarray([r["multiplier"] for r in adapt])
        usable = np.asarray([r["usable"] for r in adapt], dtype=bool)
        params = info["adaptive"]
        estimates = 0
        last = None
        for q, a in zip(active, adapt, strict=True):
            if a["new_estimate"]:
                estimates += 1
                last = q["decision_anchor_ns"]
            valid = last is not None and q["decision_anchor_ns"] - last <= params["expiry_ms"] * 1e6
            if valid != a["usable"]:
                raise ValueError("Unexpected expiry")
            allowed = (
                np.clip(
                    params["reference_n_per_deg"] / a["slope_n_per_deg"],
                    params["min_multiplier"],
                    params["max_multiplier"],
                )
                if valid
                else 1.0
            )
            if not np.isclose(allowed, a["multiplier"], atol=1e-10, rtol=0):
                raise ValueError("Unexpected multiplier")
    else:
        mult = np.ones(len(active))
        usable = np.zeros(len(active), dtype=bool)
        estimates = 0
    proposals = np.asarray([r["delta_raw_deg"] for r in active])
    np.testing.assert_allclose(proposals, nominal * mult, atol=1e-10, rtol=0)
    delta, lower, upper, actual, before = check_limited_writes(active, pre, info, proposals)
    changed = (np.abs(actual - np.clip(before + nominal, lower, upper)) > 1e-4) & (abs(mult - 1) > 1e-10)
    return {
        "ip_verified": len(active),
        "estimates": estimates,
        "usable": int(usable.sum()),
        "scaled": int((abs(mult - 1) > 1e-10).sum()),
        "changed_after_limits": int(changed.sum()),
        "fallback": int((~usable).sum()) if is_adapt else 0,
        "min_multiplier": mult.min(),
        "max_multiplier": mult.max(),
        "formula_diff_deg": abs(proposals - nominal * mult).max(),
        "wire_error_deg": delta.max(),
    }


def check_limited_writes(active, pre, info, proposals):
    """Reconstruct each reference from the last success, measured angle and active Safety limits."""
    dt = np.asarray([q["dt_control_s"] for q in active])
    before = np.asarray([r["q_prev_sent_deg"] for r in active])
    measured = np.asarray([r["q_measured_deg"] for r in active])
    actual = np.asarray([r["q_sent_deg"] for r in active])
    np.testing.assert_array_equal(before, np.r_[pre["q_sent_deg"], actual[:-1]])
    np.testing.assert_allclose(before + proposals, [r["q_candidate_deg"] for r in active], atol=1e-10, rtol=0)
    safety = info["safety"]
    if safety["acceleration_limit_deg_s2"] is not None or any(r["safety_override"] for r in active):
        raise ValueError("Unexpected limits")
    lower = np.maximum(
        np.maximum(
            before - safety["max_open_speed_deg_s"] * dt, measured - safety["max_relative_target_deg"]
        ),
        safety["soft_q_min_deg"],
    )
    upper = np.minimum(
        np.minimum(
            before + safety["max_close_speed_deg_s"] * dt, measured + safety["max_relative_target_deg"]
        ),
        safety["soft_q_max_deg"],
    )
    effective = np.clip(before + proposals, lower, upper)
    np.testing.assert_allclose(effective, [r["q_after_safety_deg"] for r in active], rtol=0, atol=1e-9)
    delta = np.abs(effective - actual)
    if np.any(delta > 0.0001):
        raise ValueError("Unexplained difference in submitted position")
    return delta, lower, upper, actual, before


def ds_writes(rows, info, net):
    """Predictions are not submissions. Only evaluate commands backed by a successful axis receipt."""
    active = [
        r for r in rows if r.get("feedback_stage") == "force_feedback" and successful_write(r) is not None
    ]
    if not active:
        return {"submitted_verified": 0}
    resets = [r for r in rows if r.get("feedback_stage") == "reset" and successful_write(r) is not None]
    if len(resets) != 1 or not all(
        r["close_sign"] == 1
        and r.get("gripper_action_source") == r.get("controller_algorithm") == "student"
        and not r["teacher_active"]
        and not r.get("adaptive_ip")
        and r.get("student_prediction")
        and all(r["student_prediction"].get(k) == v for k, v in net.identity.items())
        and r["student_prediction"]["target_N"] == info["target_N"]
        and r["delta_i_deg"] == r["delta_p_deg"] == r["delta_setpoint_deg"] == 0
        for r in active
    ):
        raise ValueError("Wrong DS42 source or reset")
    proposals = np.asarray([r["student_prediction"]["delta_close_deg"] for r in active])
    delta, *_ = check_limited_writes(active, resets[0], info, proposals)
    return {"submitted_verified": len(active), "wire_error_deg": float(delta.max())}


def feedback_summary(rows, raw, guard, v):
    """Separate control grant, first accepted action, later readbacks and any scoring cutoff."""
    s = v["score"]
    q = s["primary"]
    start, end = q["start_ns"], q["end_ns"]

    def ms(t):
        return None if start is None or t is None else (t - start) / 1e6

    first = next((r for r in rows if r["tick_id"] == s["first_tick"]), None)
    force = next((r for r in raw if r[1] == s["diagnostic"]["first_force_ns"]), None)
    cut, _ = first_interruption(rows, raw, guard, start, end, s["reset_ns"])
    cut = cut if end is not None and cut is not None and cut < end else None
    writes = [
        r["send_end_ns"]
        for r in rows
        if r.get("feedback_stage") == "force_feedback" and successful_write(r) is not None
    ]
    return {
        "source": s["first_source"],
        "grant_ms": ms(s["control_granted_ns"]),
        "reset_ms": ms(s["reset_ns"]),
        "first_submit_ms": ms(s["first_submit_ns"]),
        "first_delta_deg": first["q_sent_deg"] - first["q_prev_sent_deg"] if first else None,
        "first_sent_deg": first["q_sent_deg"] if first else None,
        "first_read_deg": s["first_read_deg"],
        "first_angle_ms": ms(s["first_angle_ns"]),
        "next_force_ms": ms(s["diagnostic"]["first_force_ns"]),
        "next_left_N": force[3] if force else None,
        "next_right_N": force[4] if force else None,
        "overshoot_N": q["overshoot_N"],
        "score_cut_ms": ms(cut),
        "submitted_after_cut": sum(t >= cut for t in writes) if cut is not None else 0,
        "shutdown_ms": ms((v.get("shutdown") or {}).get("completed_ns")),
    }


def window_checks(root, d, slot, target, method, cycle, *, physical, development=False):
    v = read(d / "execution.json")
    info = v["controller"]
    gains = None
    paired = development == Q_PROFILE
    if paired:
        from fv04_regrasp import GAP, ONSET, STIFF

        check_q_policy(method, info)
        gains = SOURCE_IP
        slope, start = STIFF[slot], ONSET[slot] - GAP[cycle]
        tune = contract_digest([Q_PROFILE, DS_RUN, SOURCE_IP])
        if (
            target not in (2.0, 3.0)
            or info["fixture_contact"] != ONSET[slot]
            or info["tune_sha256"] != tune
            or info["required_band"] != 0.8
            or info["minimum_coverage"] != 0.95
            or Window(**info["score"])
            != Window(target, 3_000_000_000, 400_000_000, 0.25, 10_000_000, 0.1, 40_000_000)
        ):
            raise ValueError("Different Q conditions")
    elif development == "demonstration":
        from fv04_regrasp import STIFF

        from lerobot.force_student.fv04_station import DEMO_LAW, DEMO_PROFILE, RETURN_LIMITS, digest

        gains = DEMO_LAW
        slope, start, tune = STIFF[slot], RETURN_LIMITS["goal_deg"], digest([DEMO_PROFILE, DEMO_LAW])
        if (
            method != "fixed"
            or target not in (2.0, 3.0)
            or info["profile"] != DEMO_PROFILE
            or info["adaptive"] is not None
            or info["adaptive_sha256"] is not None
            or info["policy"]["method"] != "fixed_ip"
        ):
            raise ValueError("Unexpected demonstration source")
    elif development:
        from fv04_regrasp import CAL_DIGEST, GAP, ONSET, PAIRS, SERIES, STIFF, TUNE_DIGEST

        slope, start, tune = STIFF[slot], ONSET[slot] - GAP[cycle], TUNE_DIGEST
        gains = PAIRS.get(method)
        if info["profile"] != SERIES or info["adaptive_sha256"] != (
            CAL_DIGEST if method == "adaptive" else None
        ):
            raise ValueError("Unverified development contract")
    else:
        slope, start, tune = SIMULATED[slot], START[cycle], TUNE
    if (
        v["physical"] != physical
        or info["revision"] != v["code"]
        or info != read(d / "preflight.json")
        or info["slot"] != slot
        or info["target_N"] != target
        or info["method"] != method
        or info["score"]["target_n"] != target
        or info["teacher"]["force_target_N"] != target
        or info["fixture_slope"] != slope
        or info["fixture_start"] != start
        or info["runtime"]["object_id"] != "development_bottle_" + slot
        or info["runtime"]["joint_names"] != ["gripper"]
        or info["runtime"]["control_hz"] != 50
        or info["supported"]["duration_ns"] != 3_000_000_000
        or info["policy"]["sha256"] != v["identity"]["sha256"]
        or (method in ("fixed", "adaptive") and info["tune_sha256"] != tune)
    ):
        raise ValueError("Unverified role, position, threshold or target")
    if physical:
        rows, raw, manifest = events(d / "trace")
        full = [json.loads(line) for line in (d / "trace/raw_force.jsonl").read_bytes().splitlines()]
        guard = native_limits(manifest["metadata"], full)
    else:
        rows, raw, guard, v = read_stream(d)
        manifest = read(d / "trace/manifest.json")
    cfg = manifest["metadata"]["config"]
    s = v["score"]
    window = Window(**info["score"])
    if (
        s != rescore(rows, raw, guard, v)
        or s["evidence_errors"]
        or any(sha256_file(d / "trace" / file) != sig for file, sig in v["stream_sha256"].items())
        or not validate_trace(d / "trace", require_complete=False)["valid"]
        or cfg["teacher"] != info["teacher"]
        or cfg["safety"] != info["safety"]
        or cfg["runtime"] != info["runtime"]
        or s["window"] != info["score"]
        or bool(
            s["complete"]
            and v["validation"]["valid"]
            and s["primary"]["coverage"] >= info["minimum_coverage"]
            and not v.get("failure")
        )
        != v["window_pass"]
        or bool(
            v["window_pass"]
            and s["primary"]["settled_ns"]
            and s["primary"]["in_band"] >= info["required_band"]
        )
        != v["force_pass"]
    ):
        raise ValueError("Recomputed decision or score mismatch")
    details = {"ip_verified": 0, "student_verified": 0}
    if method in WEIGHTS or (paired and method == "DS"):
        if paired:
            _, _, net = station_model(root, DS_SOURCE)
            if (
                info["policy"] != net.identity
                or any(v["identity"].get(k) != val for k, val in net.identity.items())
                or manifest["metadata"].get("fv04_comparison") is not None
                or not cfg["student"]
                or cfg["student"]["checkpoint_sha256"] != net.identity["sha256"]
            ):
                raise ValueError("Mismatched D-Summary weights")
            details.update(ds_writes(rows, info, net))
        else:
            weight, digest = checkpoint(root / "aligned_clock/aligned/open_b", method + "_s42", "best")
            if digest != WEIGHTS[method][1] or digest != info["policy"]["sha256"]:
                raise ValueError("Mismatched student identity")
            net = load_inference(weight, history_contract=CONTRACT)
        details["student_verified"] = len(audit_inputs(rows, raw, net))
        if (
            details["student_verified"] != v["replay_equal"]
            or manifest["metadata"]["student_checkpoint"] != net.identity
        ):
            raise ValueError("Mismatched prediction ledger")
    else:
        if (
            manifest["metadata"]["fv04_comparison"] != info["policy"]
            or cfg["student"] is not None
            or (paired and manifest["metadata"].get("student_checkpoint") is not None)
        ):
            raise ValueError("Classical role not separate")
        details.update(signed_ip(rows, info, gains))
        if paired:
            details["submitted_verified"] = details["ip_verified"]
        if method == "adaptive":
            details["estimator_replayed"] = replay_adaptive(rows, raw, info)
            if v["window_pass"] and details["estimator_replayed"] != s["accepted"]:
                raise ValueError("Incomplete estimator history")
    policy = manifest["metadata"]["fv04_supported"]
    bridge = policy["startup_bridge"]
    if bridge["to_exclusive"] - bridge["from_sequence"] != bridge["checked"]:
        raise ValueError("Incorrect initial native count")
    if v["window_pass"]:
        check = summarize(raw, s["primary"]["start_ns"], window)
        np.testing.assert_allclose(check["band"], s["primary"]["in_band"], atol=1e-10)
        if s["accepted"] != details["ip_verified"] + details["student_verified"] or s["intervention"]:
            raise ValueError("Different control opportunities")
        if paired and s["accepted"] != details["submitted_verified"]:
            raise ValueError("Different number of accepted Q commands")
    q = s["primary"]
    if paired:
        details.update(feedback_summary(rows, raw, guard, v))
    return {
        "name": d.parent.name if physical else d.name,
        "physical": physical,
        "group": method,
        "slot": slot,
        "goal_N": target,
        "version": v["code"],
        "sha256": v["identity"]["sha256"],
        "safety_digest": key_digest(info["safety"]),
        "score_digest": key_digest(info["score"]),
        "count": len(rows),
        "raw": len(raw),
        "bridge": bridge["checked"],
        "accepted": s["accepted"],
        "clipped": s["clips"],
        "status": s["status"],
        "complete": v["window_pass"],
        "passed": v["force_pass"],
        "mae_N": q["observed_mae_N"],
        "band": q["in_band"],
        "coverage": q["coverage"],
        "diagnostic_N": s["diagnostic"]["observed_mae_N"],
        "peak_left": q["peak_left_N"],
        "peak_right": q["peak_right_N"],
        "max_gap_ms": q["longest_gap_ns"] * 1e-6 if q["longest_gap_ns"] is not None else None,
        "build_ms": s["build_ms"],
        "reason": v.get("failure") or "|".join(s["failures"]),
        "receipt": sha256_file(d / "execution.json"),
        **v["stream_sha256"],
        **details,
    }


def before_and_after(d):
    a = read(d / "approval.json")
    h = read(d / "physical-consumed.json")
    pre = read(d / "open-passive.json")
    post = read(d / "post-stop.json")
    left, right = passive(pre), passive(post)
    v = read(d / "physical-01/execution.json")
    mock = read(d / "isolated-mock/execution.json")
    scope(a, v["controller"], mock, d.name[4], d.name)
    for k, source in [
        ("approval", "approval.json"),
        ("mock", "isolated-mock/execution.json"),
        ("passive", "open-passive.json"),
        ("contract", "physical-01/preflight.json"),
    ]:
        if h[k] != sha256_file(d / source):
            raise ValueError("Unmatched scope reference")
    if h["authority_id"] != a["authority_id"] or a["station_path"] != d.resolve().as_posix():
        raise ValueError("Unbound site")
    outcome = {
        "attempt": d.name,
        "code": v["code"],
        "slot": a["slot"],
        "goal_N": a["target_N"],
        "pre_and_post_disabled": True,
        "before_q": left["gripper_last_deg"],
        "after_q": right["gripper_last_deg"],
        "pre": h["passive"],
        "post": sha256_file(d / "post-stop.json"),
        "approval": h["approval"],
        "token": sha256_file(d / "physical-consumed.json"),
        "receipt": sha256_file(d / "physical-01/execution.json"),
        "post_samples": len(post["raw_force"]),
        "post_mean_N": float(
            np.mean(
                [
                    0.5 * (r["values"]["left.normal_force"] + r["values"]["right.normal_force"])
                    for r in post["raw_force"]
                ]
            )
        ),
    }
    if not (d / "owner-claimed.json").exists():
        if (
            d.name != "cal-B-02"
            or v.get("failure") != "KeyError('error')"
            or (d / "physical-01/trace").exists()
            or "error" in pre
            or v["window_pass"]
            or v["force_pass"]
        ):
            raise ValueError("Unknown missing claim")
        return {**outcome, "started": False, "state": "refused_optional_key_before_connect"}
    claim = read(d / "owner-claimed.json")
    if (
        claim["authority_id"] != a["authority_id"]
        or claim["approval"] != h["approval"]
        or not v["shutdown"]["transport_closed"]
        or not v["shutdown"]["fault_disposition"]["disabled_feedback_observed"]
    ):
        raise ValueError("Unverified claim, closure or stopped state")
    return {**outcome, "started": True, "state": v["outcome"]}


def regress(rows, raw):
    """Use the latest force available at each distinct joint receipt, without extrapolating an angle."""
    t = np.array(raw, dtype=float)
    seq, times, arr, left, right = t.T
    f = (left + right) * 0.5
    first = int(np.flatnonzero(f >= 0.1)[0])
    touch = times[first]
    joints = pd.DataFrame(
        [
            (r["joint_receive_timestamp_ns"], r["q_measured_deg"])
            for r in rows
            if r.get("feedback_valid") and r.get("joint_receive_timestamp_ns")
        ],
        columns=["stamp", "q"],
    ).drop_duplicates("stamp")
    clock = joints.stamp.to_numpy()
    if (np.diff(clock) <= 0).any():
        raise ValueError("Unordered physical angles")
    j = int(np.searchsorted(clock, touch))
    if not 0 < j < len(joints):
        raise ValueError("Unbracketed edge")
    q = joints.q.to_numpy()
    force = []
    for tic in clock:
        a = np.flatnonzero((times <= tic) & (arr <= tic) & (tic - times <= 7_600_000))
        force.append(f[a[-1]] if len(a) else np.nan)
    force = np.asarray(force)
    summary = {
        "touch_seq": int(seq[first]),
        "touch_deg": np.interp(touch, clock, q),
        "touch_available_deg": np.interp(arr[first], clock, q),
        "q_lower_deg": q[j - 1],
        "q_upper_deg": q[j],
        "offset_left_ms": (clock[j - 1] - touch) * 1e-6,
        "offset_right_ms": (clock[j] - touch) * 1e-6,
    }
    records = []
    for low, high in ((0.3, 2.3), (0.5, 2.5), (0.7, 2.7), (1.0, 2.3)):
        start = np.flatnonzero(force >= low)
        finish = np.flatnonzero(force >= high)
        rec = {"low_N": low, "high_N": high, "observed": False, "posthoc": low == 1.0}
        if len(start) and len(finish) and start[0] < finish[0]:
            selected = slice(start[0], finish[0] + 1)
            u, y, c = q[selected], force[selected], clock[selected]
            seen = np.isfinite(y)
            u, y, c = u[seen], y[seen], c[seen]
            dq, df = u[:, None] - u, y[:, None] - y
            ok = np.tril(abs(dq) >= 0.30 * np.ptp(u), k=-1) & (abs(dq) > 0)
            if ok.any() and u[-1] != u[0]:
                rec.update(
                    n=len(c),
                    pairs=int(ok.sum()),
                    observed=True,
                    start_N=y[0],
                    end_N=y[-1],
                    elapsed_ms=(c[-1] - c[0]) * 1e-6,
                    net_deg=u[-1] - u[0],
                    span_deg=float(np.ptp(u)),
                    start_deg=u[0],
                    end_deg=u[-1],
                    chord=(y[-1] - y[0]) / (u[-1] - u[0]),
                    median_N_per_deg=np.median(df[ok] / dq[ok]),
                    worst_readback_change_N=float(np.diff(y).min()),
                )
        records.append(rec)
    return summary, records


def fall(rows, raw, zero):
    """Largest 8-sample decline during each window, also show both fingers and the earlier command."""
    a = np.array([s for s in raw if s[1] > zero and s[2] <= zero + 3_000_000_000])
    f = a[:, 3:].mean(1)
    drop = np.where(np.diff(a[:, 0], n=1) == 1, 0, 1)
    valid = np.convolve(drop, np.ones(8), mode="valid") == 0
    i = int(np.argmax(np.where(valid, f[:-8] - f[8:], -np.inf)))
    j = i + 8
    if not valid[i]:
        raise ValueError("Untraceable fall")
    feedback = [r for r in rows if r.get("feedback_stage") == "force_feedback" and successful_write(r)]
    before = [r for r in feedback if r["decision_anchor_ns"] <= a[i, 2]]
    after = [r for r in feedback if r["decision_anchor_ns"] >= a[i, 2]]
    first = after[0] if after else None
    return {
        "seq_from": int(a[i, 0]),
        "seq_to": int(a[j, 0]),
        "start_ms": (a[i, 1] - zero) * 1e-6,
        "end_ms": (a[j, 1] - zero) * 1e-6,
        "period_ms": (a[j, 1] - a[i, 1]) * 1e-6,
        "from_left_N": a[i, 3],
        "from_right_N": a[i, 4],
        "to_left_N": a[j, 3],
        "to_right_N": a[j, 4],
        "from_N": f[i],
        "to_N": f[j],
        "fall_N": f[i] - f[j],
        "max_gap_ms": float(np.diff(a[i : j + 1, 1]).max() * 1e-6),
        "previous_tick": before[-1]["tick_id"] if before else None,
        "previous_q": before[-1]["q_measured_deg"] if before else None,
        "next_tick": first["tick_id"] if first else None,
        "next_q": first["q_measured_deg"] if first else None,
        "next_selected_N": first["force_mean_N"] if first else None,
        "next_delta_deg": first["q_sent_deg"] - first["q_prev_sent_deg"] if first else None,
        "next_commit_ms": (first["commit_check_ns"] - zero) * 1e-6 if first else None,
    }


def prefix(rows, records, score):
    planned = next((r["decision_anchor_ns"] for r in rows if r.get("feedback_stage") == "pre_contact"), None)
    events_before = [r for r in records if planned is None or r["arrival_timestamp_ns"] <= planned]
    if not events_before or not all(
        v["is_valid"] and v["timestamp_ns"] <= v["arrival_timestamp_ns"] for v in events_before
    ):
        raise ValueError("Incomplete initial subscription")
    if any(
        b["sequence"] != a["sequence"] + 1 for a, b in zip(events_before, events_before[1:], strict=False)
    ):
        raise ValueError("Unwitnessed prefix")
    peaks = max(
        max(abs(q["values"][side + ".normal_force"]) for side in ("left", "right")) for q in events_before
    )
    touch = next(
        (
            v["arrival_timestamp_ns"]
            for v in records
            if v["is_valid"]
            and (v["values"]["left.normal_force"] + v["values"]["right.normal_force"]) * 0.5 >= 0.1
        ),
        None,
    )
    if (
        peaks >= 0.1
        or score["contact_available_ns"] != touch
        or (touch is not None and score["primary"]["end_ns"] != touch + 3_000_000_000)
    ):
        raise ValueError("Inconsistent first touch")
    return {
        "before_first_approach": len(events_before),
        "max_abs_finger_N": peaks,
        "onset_confirmed": touch is not None,
        "duration_s": 3.0 if touch is not None else None,
    }


def physical_cases(root, out, writer):
    ledger = []
    calibration = []
    surface = []
    slopes = []
    falls = []
    start = []
    for token in sorted((root / "bottles").glob("cal-*/physical-consumed.json")):
        d = token.parent
        outcome = before_and_after(d)
        ledger.append(outcome)
        if outcome["started"]:
            a = window_checks(root, d / "physical-01", outcome["slot"], 3.0, CALIBRATE, 1, physical=True)
            calibration.append(a)
    for src in ("field", "bottles"):
        for d in sorted((root / src).glob("*/physical-01/trace")):
            rows, raw, _ = events(d)
            key = d.parent.parent.name
            v = read(d.parent / "execution.json")
            s = v["score"]
            full = [json.loads(line) for line in (d / "raw_force.jsonl").read_bytes().splitlines()]
            start.append({"label": key, **prefix(rows, full, s)})
            if not v["window_pass"]:
                continue
            tag = {
                "label": key,
                "origin": "field" if src == "field" else "calibration",
                "slot": v["controller"].get("slot", "A"),
            }
            edge, rs = regress(rows, raw)
            zero = s["primary"]["start_ns"]
            metrics = summarize(raw, zero, Window(**s["window"]))
            surface.append({**tag, **edge, **metrics})
            slopes.extend([{**tag, **r} for r in rs])
            falls.append({**tag, **fall(rows, raw, zero)})
    for name, records in [
        ("calibration_attempts", ledger),
        ("calibration_feedback", calibration),
        ("measured_edges", surface),
        ("measured_slopes", slopes),
        ("measured_falls", falls),
        ("measured_prefix", start),
    ]:
        writer(pd.DataFrame(records), out / f"{name}.csv")
    return {
        "access": len(ledger),
        "movement": sum(r["started"] for r in ledger),
        "complete": sum(r["complete"] for r in calibration),
        "force_pass": sum(r["passed"] for r in calibration),
    }


def fake_schedule(root, out, writer):
    d = root / "bottles/schedule-01"
    batch = allocation()
    plan = read(d / "planned.json")
    if (
        plan["scope"] != "in_memory_only"
        or plan["targets"] != TARGETS
        or plan["slope_assumptions"] != SIMULATED
        or plan["attempts"] != batch.to_dict("records")
        or key_digest(plan["weights"]) != key_digest(WEIGHTS)
    ):
        raise ValueError("Different software plan")
    ledger = []
    summaries = []
    for line in batch.itertuples():
        run = d / line.attempt
        r = window_checks(
            root, run, line.object_slot, TARGETS[line.target_slot], line.method, line.cycle, physical=False
        )
        if r["version"] != plan["code"]:
            raise ValueError("Changed code during comparison")
        ledger.append({"attempt": line.attempt, "receipt": r["receipt"]})
        summaries.append(dict(**r, cycle=line.cycle, block=line.block, position=line.position))
        if line.number in (32, 48):
            proof = read(d / f"through_{line.number}.json")
            if proof["receipts"] != ledger or proof["plan"] != sha256_file(d / "planned.json"):
                raise ValueError("Unverified intermediate receipt")
    df = pd.DataFrame(summaries)
    if (
        df.safety_digest.nunique() != 1
        or df.groupby("block").score_digest.nunique().ne(1).any()
        or set(df.group) != set(METHODS)
        or df.groupby("block").group.nunique().ne(4).any()
    ):
        raise ValueError("Unequal safety, methods or score")
    writer(df, out / "bottles_fake.csv")
    info = []
    for k in (32, 48):
        for name, g in df.iloc[:k].groupby("group"):
            info.append(
                {
                    "through": k,
                    "group": name,
                    "n": len(g),
                    "complete": g.complete.sum(),
                    "passed": g.passed.sum(),
                    "band": g.band.mean(),
                    "mean_mae_N": g.mae_N.mean(),
                    "submitted": g.accepted.sum(),
                    "new_estimates": g.estimates.sum(),
                    "usable": g.usable.sum(),
                    "changed": g.changed_after_limits.sum(),
                    "fallback": g.fallback.sum(),
                    "peak_N": max(g.peak_right.max(), g.peak_left.max()),
                    "gap_fail": int((g.max_gap_ms > 10).sum()),
                }
            )
    writer(pd.DataFrame(info), out / "bottles_mock_summary.csv")
    preflights = []
    for p in sorted((root / "bottles").glob("cal-*/isolated-mock")):
        preflights.append(
            window_checks(root, p, p.parent.name[4], 3.0, CALIBRATE, 1, physical=False)
            | {"name": p.parent.name}
        )
    writer(pd.DataFrame(preflights), out / "bottles_calibration_fake.csv")
    return {
        "attempts": len(df),
        "complete": int(df.complete.sum()),
        "passed": int(df.passed.sum()),
        "preflight": len(preflights),
    }


def export(root, out, writer):
    return {"calibration": physical_cases(root, out, writer), "host": fake_schedule(root, out, writer)}


if __name__ == "__main__":
    from fv04_report import csv

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=False)
    data = export(a.root, a.out, csv)
    save_json(a.out / "results.json", {"code": revision(), **data})
    print(data)
