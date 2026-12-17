"""Rebuild the 104 permitted physical episodes. Training roles never come from a directory scan."""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from lerobot.force_student.fv04_online import History, digest, successful_write
from lerobot.force_student.fv05_live import live_features

from ..fv05_data import WIRE, Episode
from ..fv05_reward import RandomUtility
from ..fv05_reward_v3 import confirm_time, score_grasp
from .common import (
    FIRST,
    HORIZONS,
    LATER,
    MS,
    ROLES,
    SECOND,
    STUDY,
    archive,
    bound,
    fingerprint,
    load_arrays,
    original,
    paths,
    read,
    save,
    sha,
    table,
)

# Digest of concatenated, numbered record SHA-256 strings. Reject copies from other batches
# (including a later successful F099 or a frozen trial with a colliding station number).
SOURCES = (
    ("B23-04", 3, 8, "49f714ebd64569d02982b27c3b40a90d4c4fb1a7f8971cf93ff5d9daa842edb0"),
    (FIRST, 1, 33, "328c895af7c6e17bfb3f802ec7a039e18b4e00015723658ab424c71a31a603c8"),
    (SECOND, 34, 98, "700d97075a4ed06a092b924f9a41d6aeca555b3d848038896252fea2cec4a716"),
)


def inventory(config: dict) -> list[dict]:
    """Resolve only the three explicitly registered physical ranges."""
    root, legacy, _ = paths(config)
    result = []
    for key, first, last, expected in SOURCES:
        base = legacy if key == "B23-04" else root / key
        rows = []
        for n in range(first, last + 1):
            folder = base / f"F{n:03}"
            record = read(folder / "record.json")
            slot = record["slot"]
            a = read(bound(folder / "audit.json", record["audit"]))
            group = 0 if key == "B23-04" else (n + 3) // 4
            expected_role = "AR" if not group else "A"
            if not (
                record["evidence"] == "physical"
                and record["reason"] == "timed"
                and a["backend"] == "b601"
                and a["actual_end"] == "timed"
                and a["complete"]
                and a["unloaded"]
                and not a["intervention"]
                and not a["lost_contact"]
                and a["number"] == n == slot["number"]
                and a["visible"] == slot["learn"] == expected_role
                and a["version"] == slot["version"]
                and a["block"] == slot["block"]
                and a["sign"] == slot["sign"]
                and a["sign"] in ("+", "-")
            ):
                raise ValueError(f"Unqualified source: {folder}")
            p = record["placement"]
            rows.append(
                {
                    "site": key,
                    "station": folder.name,
                    "uid": a["uid"],
                    "group": group,
                    "pair": a["block"],
                    "split": "train" if group <= 19 else "dev" if group <= 22 else "test",
                    "fold": group % 5 if group <= 19 else -1,
                    "placement": p["placement_id"],
                    "repositioned": p["repositioned"],
                    "object": p["unit_id"],
                    "version": a["version"],
                    "parent": a["parent"],
                    "visible": a["visible"],
                    "v3b_role": "historical_reuse",
                    "sign": a["sign"],
                    "passed": a["passed"],
                    "accepted": a["accepted"],
                    "folder": str(folder),
                    "record": sha(folder / "record.json"),
                    "audit": record["audit"],
                    "episode": record["episode"],
                    "control": a["control_sha256"],
                    "raw": a["raw_sha256"],
                    "execution": a["sha256"],
                }
            )
        if hashlib.sha256("".join(r["record"] for r in rows).encode("ascii")).hexdigest() != expected:
            raise ValueError(f"Different approved trial set in {key}")
        result.extend(rows)
    if len({r["uid"] for r in result}) != 104 or sum(r["accepted"] for r in result) != 250240:
        raise ValueError("Incomplete or duplicated physical inventory")
    return result


def future_targets(ts, arrivals, force, sequences, anchors, writes, current, limit, max_gap_ns):
    """First bilateral observation at/after each write+h. Do not interpolate a missing frame.

    limit is the earliest next external input (including another pulse tick), invalidated
    command, target change or stop. Nothing after this time can qualify an earlier label.
    """
    if (
        np.any(ts > arrivals)
        or np.any(np.diff(ts) <= 0)
        or np.any(np.diff(arrivals) < 0)
        or np.any(writes < anchors)
        or not np.isfinite(force).all()
    ):
        raise ValueError("Invalid force/decision clock")
    start = np.searchsorted(arrivals, anchors, side="right") - 1
    if np.any(start < 0) or not np.allclose(force[start], current, atol=2e-6, rtol=1e-7):
        raise ValueError("The last available finger pair differs from the decision input")
    targets = writes[:, None] + np.asarray(HORIZONS) * MS
    ix = np.searchsorted(ts, targets)
    j = ix.clip(max=len(ts) - 1)
    gap = np.r_[0, np.cumsum((np.diff(ts) > max_gap_ns) | (np.diff(sequences) != 1))]
    # Allow up to two nominal 400 Hz periods, independently at each horizon.
    ok = (
        (ix < len(ts))
        & (arrivals[j] < limit[:, None])
        & (arrivals[j] <= targets + 5 * MS)
        & (gap[j] == gap[start, None])
    )
    future = force[j] - current[:, None, :]
    return np.where(ok[:, :, None], future, np.nan).astype("f4"), ok, (ts[j] - writes[:, None]) / MS


def read_force(trace: Path, uid: str):
    """Keep the original sequence, capture and arrival times of valid bilateral pairs."""
    raw = []
    with (trace / "raw_force.jsonl").open("rb") as stream:
        for line in stream:
            r = json.loads(line)
            if r["run_uid"] != uid:
                raise ValueError("Mixed raw captures")
            if r["is_valid"]:
                values = r["values"]
                raw.append(
                    (
                        r["sequence"],
                        r["timestamp_ns"],
                        r["arrival_timestamp_ns"],
                        values["left.normal_force"],
                        values["right.normal_force"],
                    )
                )
    return raw


def histories(trace: Path, uid: str, raw):
    """Recreate the same available observations as Owner. Never commit the current action early."""
    history = History()
    ts = [r[1] for r in raw]
    with (trace / "control.jsonl").open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            if row["run_uid"] != uid:
                raise ValueError("Mixed control captures")
            if "fv04" not in row:
                continue
            if history.identity and row["target_version"] != history.identity[-1]:
                history.target_edge(row["target_version"])
            history.observe(row)
            if row.get("student_prediction") and row.get("feedback_stage") == "force_feedback":
                t = row["decision_anchor_ns"]
                recent = [
                    s for s in raw[bisect_right(ts, t - 200 * MS) : bisect_right(ts, t)] if s[1] <= s[2] <= t
                ]
                yield row, history.batch(row, recent)
            if row["phase"] != "FAULT":
                history.commit(row)


def rebuild(trace, ep, raw):
    """Check every Owner input and successfully submitted action against the source."""
    xs, receipt = [], []
    for row, batch in histories(trace, ep.uid, raw):
        p = row["student_prediction"]
        write = successful_write(row)
        if write is None:
            raise ValueError("Unexpected incomplete feedback inside an approved full trial")
        x = live_features(batch)
        if (
            p["sha256"] != ep.parent
            or digest(x) != p["feature_sha256"]
            or not row["force_timestamp_ns"]
            <= row["force_arrival_timestamp_ns"]
            <= row["decision_anchor_ns"]
            <= write
            or row["joint_receive_timestamp_ns"] > row["decision_anchor_ns"]
            or row["gripper_action_source"] != "student"
            or row["force_target_effective_N"] != p["target_N"]
        ):
            raise ValueError(f"History or policy provenance mismatch {ep.uid} {row['tick_id']}")
        v = p["fv05"]
        xs.append(x[0])
        sign = row["close_sign"]
        before = sign * row["q_prev_sent_deg"]
        sent = sign * row["q_sent_deg"] - before
        after = sign * row["q_after_safety_deg"] - before
        ok = (
            not row["safety_override"]
            and not row["clip_flags"]
            and abs(sent - v["proposal_deg"]) <= WIRE
            and abs(after - v["proposal_deg"]) <= WIRE
        )
        receipt.append(
            (
                row["tick_id"],
                row["decision_anchor_ns"],
                write,
                before,
                sent,
                after,
                v["mean_deg"],
                v["perturb_deg"],
                v["proposal_deg"],
                ok,
                row["force_timestamp_ns"],
                row["force_arrival_timestamp_ns"],
                sign * row["q_measured_deg"],
                row["force_left_N"],
                row["force_right_N"],
                row["joint_receive_timestamp_ns"],
            )
        )
    names = (
        "tick",
        "anchor",
        "write",
        "before",
        "sent",
        "safe",
        "mean",
        "perturb",
        "proposal",
        "clean",
        "force_ns",
        "arrival_ns",
        "measured",
        "left",
        "right",
        "position_ns",
    )
    data = {k: np.asarray(col) for k, col in zip(names, zip(*receipt, strict=True), strict=True)}
    data["x"] = np.asarray(xs)
    for key in ("x", "anchor", "write", "before", "sent", "mean", "perturb", "proposal"):
        if not np.array_equal(data[key], getattr(ep, key)):
            raise ValueError(f"Raw replay discrepancy in {key} for {ep.uid}")
    return data


def temporal_labels(data, ep, raw):
    """Build event-local and natural returns, stage-local diagnostics and horizon masks."""
    seq, ts, arrival, left, right = map(np.asarray, zip(*raw, strict=True))
    force = np.column_stack((left, right))
    u = ep.utility
    if not (
        np.array_equal(u.source, ts)
        and np.array_equal(u.arrival, arrival)
        and np.array_equal(u.force, force.mean(axis=1))
    ):
        raise ValueError("Mean force archive does not match the two native channels")
    data["event"] = ep.event_ids
    data["remaining"] = ep.remaining.astype("f4")
    program = u.cycle if isinstance(u, RandomUtility) else None
    return annotate(data, seq, ts, arrival, force, u.edges, program, u.max_gap_ns, bursts=ep.bursts)


def annotate(data, seq, ts, arrival, force, edges, program, gap, *, bursts=()):
    """Also used for new full single-target grasps, including those without any exploration."""
    x, act, write, anchor = (data[k] for k in ("x", "perturb", "write", "anchor"))
    current = np.column_stack((data["left"], data["right"]))
    n = len(act)
    event = data["event"]
    stage = np.searchsorted(edges[1:-1], anchor, side="right")
    age = (anchor - edges[stage]) / MS
    # Relative to what the controller already knows. Never use the actual future edge as context.
    dwell = np.asarray(program.dwell_s if program is not None else [5, 5, 8], dtype=float)
    scheduled = edges[0] + np.cumsum(np.rint(dwell * 1000 * MS).astype("i8"))
    origin = edges[stage].copy()
    origin[(stage == 0) & (anchor > write[0])] = write[0]
    data["reward_age"] = np.where(np.arange(n) == 0, 0, anchor - origin) / (1000 * MS)
    data["duration"] = (scheduled[stage] - origin) / (1000 * MS)
    data["initial_error"] = x[np.searchsorted(anchor, edges[:-1]), 9][stage]
    end = edges[stage + 1]
    external = (event >= 0) | ~data["clean"]
    # A later tick of the same pulse is another external action for single-action F.
    next_write = np.minimum.accumulate(np.where(external, write, end[-1])[::-1])[::-1]
    next_write = np.minimum(np.r_[next_write[1:], end[-1]], end)
    last = np.maximum.accumulate(np.where(external, write, anchor[0] - 1000 * MS))
    recovery = ~external & (anchor - last <= 400 * MS)
    natural = ~external & ~recovery
    future, mask, elapsed = future_targets(ts, arrival, force, seq, anchor, write, current, next_write, gap)
    mask &= data["clean"][:, None]
    future[~mask] = np.nan
    scores = score_grasp(ts, arrival, force.mean(1), edges, anchor, write, x, program=program, max_gap_ns=gap)
    diagnostics = []
    for k, part in enumerate(scores):
        lo, hi = edges[k : k + 2]
        goal = float(x[np.searchsorted(anchor, lo), 8])
        seen = (ts > lo) & (arrival <= hi)
        t, f = ts[seen], force[seen].mean(1)
        hit = confirm_time(t, f, goal, max_gap_ns=gap)
        dt = np.maximum(0, t[1:] - np.maximum(t[:-1], hi - 2000 * MS))
        err = abs(f[:-1] - goal)
        diagnostics.append(
            dict(
                stage=k,
                target_N=goal,
                edge_ns=int(lo),
                end_ns=int(hi),
                utility=part.score,
                **part.parts,
                sum_delta=float(part.increments.sum()),
                t10_ms=None if hit is None else (hit - lo) / MS,
                capped_ms=3000 if hit is None else min(3000, (hit - lo) / MS),
                late_mae_N=float(dt @ err / dt.sum()),
                late_band03=float(dt @ (err <= 0.03) / dt.sum()),
                peak_left_N=float(force[seen, 0].max()),
                peak_right_N=float(force[seen, 1].max()),
                overshoot_N=part.directional_peak_N,
            )
        )
    # Values are supervised only at observed anchors. A nine-tick pulse is one option.
    starts = np.flatnonzero((event >= 0) & (np.r_[-1, event[:-1]] != event))
    planned = np.full(n, -1, dtype=np.int64)
    if bursts:
        for i in starts:
            burst = bursts[event[i]]
            if burst.stage != stage[i] or burst.sign * act[i] <= 0:
                raise ValueError("Wrong planned pulse identity")
            planned[i] = edges[stage[i]] + burst.offset_ms * MS
    span = np.zeros(n, dtype=np.int16)
    span[natural] = 1
    until = next_write.copy()
    for i in starts:
        rows = np.flatnonzero(event == event[i])
        if (
            not np.all(data["clean"][rows])
            or np.any(np.diff(rows) != 1)
            or stage[rows[-1]] != stage[i]
            or np.any(act[rows] * act[i] <= 0)
        ):
            continue
        span[i] = len(rows)
        until[i] = next_write[rows[-1]]
    # Use the earlier of planned onset and submitted action for event credit.
    # This also retains the original 980 ms endpoint on the G13P2 counterexample.
    future_start = np.minimum.accumulate(np.where(event >= 0, np.arange(n), n)[::-1])[::-1]
    following = np.minimum(np.arange(n) + np.maximum(span, 1), n)
    planned_bound = np.r_[planned, -1][np.r_[future_start, n][following]]
    until = np.where(planned_bound >= 0, np.minimum(until, planned_bound), until)
    data["planned_ns"] = planned
    g = np.full(n, np.nan)
    g1 = np.full(n, np.nan)
    whole = np.full(n, np.nan)
    for i in np.flatnonzero((span > 0) & (until - write >= 400 * MS)):
        part = scores[stage[i]]
        g[i] = part.window(int(write[i]), int(write[i] + 400 * MS))
        if span[i] > 1:
            whole[i] = part.window(int(write[i]), int(until[i]))
        if until[i] - write[i] >= 1000 * MS:
            g1[i] = part.window(int(write[i]), int(write[i] + 1000 * MS))
    data.update(
        natural=natural,
        recovery=recovery,
        steady=(age >= 1000) & (abs(x[:, 9]) <= 0.03) & natural,
        stage=stage,
        age_ms=age,
        edge=edges[stage],
        end=end,
        until=until,
        span=span,
        direction=np.sign(x[np.searchsorted(anchor, edges[:-1]), 9])[stage],
        f_label=future,
        f_valid=mask,
        f_ms=elapsed,
        g=g,
        g1=g1,
        whole=whole,
        increment=np.concatenate([p.increments for p in scores]),
    )
    return diagnostics


def source_files(row):
    """Hash all six physical files used to reconstruct one grasp."""
    folder = Path(row["folder"])
    physical = folder / "physical-01"
    trace = physical / "trace"
    for path, label in (
        (folder / "record.json", "record"),
        (folder / "audit.json", "audit"),
        (folder / "episode.pt", "episode"),
        (physical / "execution.json", "execution"),
        (trace / "control.jsonl", "control"),
        (trace / "raw_force.jsonl", "raw"),
    ):
        bound(path, row[label])
    return folder, trace


def prepare_one(args):
    """Build or reuse the content-addressed cache for one complete grasp."""
    i, row, out, revision = args
    folder, trace = source_files(row)
    data_path = out / f"{row['uid']}.npz"
    meta = data_path.with_suffix(".json")
    key = fingerprint([revision, row])
    if data_path.exists() and meta.exists():
        doc = read(meta)
        if doc["key"] == key and sha(data_path) == doc["sha256"]:
            return doc
    ep = Episode.restore(torch.load(folder / "episode.pt", map_location="cpu", weights_only=True))
    info = read(trace.parent / "execution.json")
    if not (
        ep.uid == row["uid"]
        and ep.parent == row["parent"] == info["identity"]["sha256"]
        and ep.visible == row["visible"]
        and ep.evidence == "physical"
        and ep.end_reason == "timed"
        and len(ep.x) == row["accepted"]
        and ep.pair == row["pair"]
        and ep.clock.usable.all()
        and info["physical"]
        and info["window_pass"]
        and not info.get("failure")
    ):
        raise ValueError(f"Invalid physical provenance {folder}")
    raw = read_force(trace, ep.uid)
    data = rebuild(trace, ep, raw)
    stages = temporal_labels(data, ep, raw)
    data["grasp"] = np.full(len(ep.x), i, dtype="i4")
    archive(data_path, **data)
    doc = {
        "key": key,
        "sha256": sha(data_path),
        "stages": stages,
        "code": info["code"],
        "raw_pairs": len(raw),
        "max_gap_ns": ep.utility.max_gap_ns,
        "clean": int(data["clean"].sum()),
        "probe": int((data["event"] >= 0).sum()),
        "recovery": int(data["recovery"].sum()),
        "natural": int(data["natural"].sum()),
        "steady": int(data["steady"].sum()),
        "f_counts": data["f_valid"].sum(axis=0).tolist(),
        "values": int(np.isfinite(data["g"]).sum()),
    }
    save(meta, doc)
    return doc


def build(config: dict) -> Path:
    """A cache hit still checks the approved raw sources. Failed builds are restartable per UID."""
    root, _, out = paths(config)
    if (out / "manifest.json").exists():
        raise FileExistsError("A completed corpus is immutable. Use a different run ID.")
    original(config)
    rows = inventory(config)
    revision = sha(Path(__file__))
    cache = out / "samples"
    cache.mkdir(parents=True, exist_ok=True)
    entries, stages = [], []
    jobs = [(i, r, cache, revision) for i, r in enumerate(rows)]
    with ProcessPoolExecutor(max_workers=config["workers"]) as workers:
        for i, doc in enumerate(workers.map(prepare_one, jobs)):
            row = rows[i]
            stages.extend(dict(uid=row["uid"], split=row["split"], **s) for s in doc["stages"])
            entries.append({**row, **{k: v for k, v in doc.items() if k != "stages"}})
            if i % 10 == 0 or i + 1 == len(rows):
                print(f"Raw -> verified samples {i + 1}/{len(rows)}", flush=True)
    excluded = []
    for key, trial, name in (
        (FIRST, "F034", "interrupted"),
        (SECOND, "F099", "interrupted"),
        (LATER, "F099", "audit"),
        (LATER, "F100", "audit"),
    ):
        p = root / key / trial / (name + ".json")
        if p.is_file():
            a = read(p)
            excluded.append(
                {
                    "site": key,
                    "station": trial,
                    "uid": a["uid"],
                    "hash": sha(p),
                    "reason": "outside_104" if name == "audit" else "incomplete",
                    "failures": a["failed"],
                    "accepted": a["accepted"],
                }
            )
    manifest = {
        "study": STUDY,
        "source_sha256": revision,
        "entries": entries,
        "excluded": excluded,
        "s0": sha(original(config)[0]),
        "retention": sha(original(config)[1]),
        "grouping": "B23 together, G1-19 train, G20-22 dev, G23-25 temporal test. Fixed B.",
        "authorization": "v3b reuse: B23-04 F003-008 and original v3a F001-098 only",
    }
    save(out / "manifest.json", manifest)
    table(out / "splits.csv", rows)
    table(out / "stages.csv", stages)
    return out


def dataset(out: Path):
    """Join immutable per-grasp records without crossing any split boundary."""
    manifest = read(out / "manifest.json")
    rows = manifest["entries"]
    if manifest["study"] != STUDY or len(rows) != 104:
        raise ValueError("Unexpected training corpus")
    chunks = [load_arrays(bound(out / "samples" / (r["uid"] + ".npz"), r["sha256"])) for r in rows]
    data = {k: np.concatenate([a[k] for a in chunks]) for k in chunks[0]}
    for key in ("fold", "group", "split"):
        data[key] = np.array([ROLES.index(r[key]) if key == "split" else r[key] for r in rows])[data["grasp"]]
    return data, rows
