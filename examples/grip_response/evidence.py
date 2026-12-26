"""Analysis of successful writes, causal observations and independent matched trials."""

import math
import struct
from itertools import combinations

import numpy as np

from .sequence import absolute

MS = 1_000_000
KS = (1, 2, 3, 4, 5, 7, 8, 10, 11, 14, 15, 20, 25, 28)
HS = (0, 40, 100, 200, 400)


def wire(deg):
    return math.degrees(struct.unpack("<f", struct.pack("<f", math.radians(deg)))[0])


def packet(row):
    frames = [
        bytes.fromhex(e["data_hex"])
        for e in row["device_io_evidence"]["events"]
        if e["kind"] == "command_attempt"
    ]
    if len(frames) != 1 or len(frames[0]) != 30 or int.from_bytes(frames[0][13:17], "little") != 0x307:
        raise ValueError("not one ID7 FORCE_POS command")
    pos, vel, drive = struct.unpack("<fHH", frames[0][21:29])
    return math.degrees(pos), vel, drive


def write(row):
    receipts = row.get("per_joint_results", [])
    if len(receipts) != 1 or row.get("send_status") != "submitted":
        return None
    r = receipts[0]
    if r["name"] != "gripper" or r["status"] != "success" or r["submitted_deg"] != row["q_sent_deg"]:
        return None
    return r["write_completed_ns"]


def audit(rows, arm, delta, codes):
    """Report the first contaminated interval. Never substitute a requested for a submitted goal."""
    wave = [r for r in rows if "wave_tick" in r]
    if not wave or wave[0]["wave_tick"] != 0:
        return {"issue": "no_trigger", "cut_ms": 0}
    start = wave[0]
    prev = next((r for r in reversed(rows) if r["tick_id"] < start["tick_id"] and write(r) is not None), None)
    t0 = write(start)
    if not prev or t0 is None:
        return {"issue": "missing_receipt", "cut_ms": 0}
    base = prev["q_sent_deg"]
    sign = start["close_sign"]
    res = {
        "t0": t0,
        "q0": base,
        "actual_delta": sign * (start["q_sent_deg"] - base),
        "width_ms": None,
        "issue": "",
        "cut_ms": 601,
        "n_wave": len(wave),
    }
    if arm == "P" and len(wave) > 1 and write(wave[1]) is not None:
        res["width_ms"] = (write(wave[1]) - t0) / MS
        res["return_error_deg"] = wave[1]["q_sent_deg"] - base
    last = prev
    for i, row in enumerate(wave):
        stamp = write(row)
        wanted = absolute(base, sign, delta, arm, i)
        why = ""
        if stamp is None or row["wave_tick"] != i or row["tick_id"] != last["tick_id"] + 1:
            why = "missed_write"
        elif (
            row["prev_successful_tick_id"] != last["tick_id"] or row["q_prev_sent_deg"] != last["q_sent_deg"]
        ):
            why = "broken_reference"
        elif not 0 < stamp - write(last) <= 30 * MS:
            why = "late_or_gap"
        elif (
            row["safety_override"]
            or row["clip_flags"]
            or row.get("failure_reason")
            or row["gripper_action_source"] != "grip_response"
            or row["teacher_active"]
            or any(
                row[k] != 0 for k in ("delta_i_deg", "delta_p_deg", "delta_setpoint_deg", "delta_contact_deg")
            )
        ):
            why = "override"
        elif not math.isclose(row["q_after_safety_deg"], wanted, rel_tol=0, abs_tol=1e-9):
            why = "rewritten"
        elif codes is not None:
            try:
                decoded = packet(row)
            except (ValueError, KeyError, struct.error):
                decoded = None
            if decoded != (row["q_sent_deg"], *codes) or row["q_sent_deg"] != wire(wanted):
                why = "wire"
        elif not math.isclose(row["q_sent_deg"], wanted, rel_tol=0, abs_tol=1e-9):
            why = "target"
        if why:
            cut = (row["decision_anchor_ns"] - t0) / MS
            if why in ("late_or_gap", "missed_write"):
                cut = min(cut, (write(last) - t0) / MS + 20)
            res.update(issue=why, cut_ms=max(cut, 0), issue_tick=i)
            return res
        last = row
    after = next((r for r in rows if r["tick_id"] > last["tick_id"]), None)
    if not after or after.get("response_phase") != "return" or after["decision_anchor_ns"] < t0 + 600 * MS:
        res.update(issue="short_or_interrupted", cut_ms=(write(last) - t0) / MS)
    return res


def causal(source, arrival, seq, valid, at, max_age):
    """Indices into original rows. Choose max(source,seq) among already available valid observations."""
    source, arrival, seq, valid, at = map(np.asarray, (source, arrival, seq, valid, at))
    candidates = np.flatnonzero(valid)
    if not len(candidates):
        return np.full(at.shape, -1, dtype=int)
    order = candidates[np.lexsort((seq[candidates], source[candidates]))]
    times = np.maximum(source[order], arrival[order])
    release = np.argsort(times)
    end = np.searchsorted(times[release], at, side="right") - 1
    idx = order[np.maximum.accumulate(release)[np.maximum(end, 0)]]
    return np.where((end >= 0) & (at - source[idx] <= max_age), idx, -1)


def band(controls, floor, quantile=0.9):
    """Blank-vs-blank drift. The independent count is the number of blocks."""
    if len(controls) < 2:
        return np.full_like(controls[0], np.nan, dtype=float)
    diffs = np.array([np.abs(x - y) for x, y in combinations(controls, 2)])
    return np.maximum(floor, np.nanquantile(diffs, quantile, axis=0))


def onset(times, effect, noise, fresh, max_gap):
    """Three distinct consecutive observations per contributing trial; no counting repeated holds."""
    count = 0
    prev = None
    sign = 0
    for i, t in enumerate(times):
        v = effect[i]
        if not np.isfinite(v) or not np.isfinite(noise[i]) or abs(v) <= noise[i] or t < 0:
            count = 0
            continue
        if count and (
            np.sign(v) != sign
            or t - times[prev] > max_gap
            or not np.array_equal(np.isfinite(fresh[:, i]), np.isfinite(fresh[:, prev]))
        ):
            count = 0
        if count and not np.all((fresh[:, i] > fresh[:, prev]) | ~np.isfinite(fresh[:, i])):
            continue
        if not np.any(np.isfinite(fresh[:, i])):
            count = 0
            continue
        if count == 0:
            first = t
        count += 1
        prev = i
        sign = np.sign(v)
        if count >= 3:
            return float(first), float(t)
    return None, None


def ridge(x, y, blocks):
    """Leave whole matched blocks out. Intercept and scaling fitted on the training fold only."""
    out = np.full_like(y, np.nan, dtype=float)
    for b in np.unique(blocks):
        train = blocks != b
        if not train.any():
            continue
        mean = x[train].mean(0)
        z = (x - mean) / np.maximum(1e-8, x[train].std(0))
        a = z[train]
        mu = y[train].mean(0)
        w = np.linalg.solve(a.T @ a + np.eye(x.shape[1]) * 3, a.T @ (y[train] - mu))
        out[~train] = z[~train] @ w + mu
    return out
