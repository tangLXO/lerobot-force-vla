"""Read old Owner logs into the degree/decision adapter. The historical ledger has no training visibility."""

from __future__ import annotations

import argparse
import json
import shutil
from bisect import bisect_right
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import TASK, save_json
from fv04_bench_audit import rescore
from fv04_bottles_audit import signed_ip
from fv04_data import load_cache
from fv04_evaluate import checkpoint
from fv04_station_model import station_model
from fv04_transfer import events

from lerobot.force_rl.fv05_data import MS, Episode, band_intervals, partition
from lerobot.force_student.fv04 import CONTRACT
from lerobot.force_student.fv04_ds42 import DS_ID, DS_SOURCE, SOURCE_IP, check_q_policy
from lerobot.force_student.fv04_online import History, digest, successful_write
from lerobot.force_student.fv04_scoring import first_interruption, native_limits, qualified, read_window
from lerobot.force_student.fv05_online import replay_features
from lerobot.force_student.inference import load_inference
from lerobot.force_student.pilot_data import sha256_file


def baseline(root, out):
    """Verify the D train split against the original checkpoint. Never refit normalization."""
    model, sha, actor = station_model(root, DS_SOURCE)
    data = root / "teacher-through-D20/data" / DS_SOURCE
    x, _, meta, receipt = load_cache(data)
    run = json.loads((model.parent / "run.json").read_bytes())
    train = meta[meta.split == "train"]
    if (
        sha != DS_ID["sha256"]
        or receipt["fingerprint"] != actor.origin["fingerprint"]
        or len(train) != 2080
        or len(set(train.grasp_uid)) != 14
        or set(train.grasp_uid) != set(run["training_uids"])
        or set(train.grasp_uid).intersection(run["dev_uids"])
    ):
        raise ValueError("S0 is not tied to the D14 training split")
    shutil.copyfile(model, out / "S0.pt")
    if sha256_file(out / "S0.pt") != sha:
        raise ValueError("S0 changed during copy")
    np.savez(
        out / "retention.npz",
        x=x[train.index],
        build=train.phase.eq("loading").to_numpy(),
        uid=train.grasp_uid.to_numpy(dtype=str),
    )
    save_json(
        out / "S0.json",
        {
            "identity": actor.identity,
            "origin": actor.origin,
            "source": str(model),
            "data": str(data),
            "train": run["training_uids"],
            "rows": len(train),
            "retention": sha256_file(out / "retention.npz"),
            "trainable": sum(p.numel() for p in actor.net.parameters()),
            "unmasked": sum(p.numel() for p in actor.net.parameters())
            - 128 * int((actor.net.gate == 0).sum()),
        },
    )
    return actor


def recording(path):
    """Read-only integrity and independent FV04 scoring, including failed prefixes."""
    info = json.loads((path / "execution.json").read_bytes())
    rows, raw, manifest = events(path / "trace")
    full = [json.loads(line) for line in (path / "trace/raw_force.jsonl").read_bytes().splitlines()]
    guard = native_limits(manifest["metadata"], full)
    score = rescore(rows, raw, guard, info)
    if (
        not info["physical"]
        or info["score"] != score
        or score["evidence_errors"]
        or info["controller"] != json.loads((path / "preflight.json").read_bytes())
        or any(sha256_file(path / "trace" / f) != s for f, s in info["stream_sha256"].items())
    ):
        raise ValueError(f"Unverified historical run {path}")
    return rows, raw, guard, info


def student_stream(rows, raw, info, policy, *, offset=None):
    """Only a verified, previously submitted command enters history. Preserve a rejected final proposal."""
    score = info["score"]
    window = read_window(score["window"])
    h = History()
    xs, active = [], []
    times = [s[1] for s in raw]
    if any(a > b for a, b in zip(times, times[1:], strict=False)):
        raise ValueError("Nonmonotonic raw timestamps")
    checked = 0
    if info["controller"]["policy"] != policy.identity:
        raise ValueError("Changed policy identity")
    for row in rows:
        if "fv04" not in row:
            continue
        if "program" in score["window"] and h.identity and row["target_version"] != h.identity[-1]:
            h.target_edge(row["target_version"])
        h.observe(row)
        p = row.get("student_prediction")
        if p:
            t = row["decision_anchor_ns"]
            prefix = [
                s
                for s in raw[bisect_right(times, t - 200 * MS) : bisect_right(times, t)]
                if s[1] <= s[2] <= t
            ]
            x = replay_features(policy, h.batch(row, prefix))
            mean = float(policy.net.predict(x)[0])
            noise = offset(p, row, x, mean) if offset else 0.0
            if (
                digest(x) != p["feature_sha256"]
                or abs(mean + noise - p["delta_close_deg"]) > 1e-7
                or any(p.get(k) != v for k, v in policy.identity.items())
            ):
                raise ValueError("The exact deployment input or action did not replay")
            checked += 1
            if qualified(row, policy.net.method, policy.identity["sha256"], window, score["reset_ns"]):
                xs.append(x[0])
                active.append(row)
        if row["phase"] != "FAULT":
            h.commit(row)
    if len(active) != score["accepted"] or checked != info["replay_equal"]:
        raise ValueError("Missing decisions or different submission count")
    return np.asarray(xs), active, checked


def reconstruct(path, station, policy):
    rows, raw, guard, info = recording(path)
    cfg, s = info["controller"], info["score"]
    if station.startswith("Q"):
        close = json.loads((path.parent / "closed.json").read_bytes())
        if sha256_file(path / "execution.json") != close["receipt"]:
            raise ValueError("Q receipt changed")
        check_q_policy(cfg["method"], cfg)
    q = s["primary"]
    start, end = q["start_ns"], q["end_ns"]
    cutoff, _ = first_interruption(rows, raw, guard, start, end, s["reset_ns"])
    stop = min(end, cutoff if cutoff is not None else max(r[2] for r in raw))
    _, ts, arr, left, right = map(np.asarray, zip(*raw, strict=True))
    band = band_intervals(ts, arr, np.column_stack((left, right)), cfg["target_N"], start, stop)
    residual = band.after_ms(start) - q["in_band"] * 3000
    if abs(residual) > 1e-7:
        raise ValueError("Independent score mismatch")
    meta = {
        "station": station,
        "uid": rows[0]["run_uid"],
        "method": cfg["method"],
        "target_N": cfg["target_N"],
        "slot": cfg["slot"],
        "version": info["code"],
        "model": info["identity"]["sha256"],
        "raw": len(raw),
        "accepted": s["accepted"],
        "complete": info["window_pass"],
        "passed": info["force_pass"],
        "score_ms": band.after_ms(start),
        "score_diff_ms": residual,
        "stop_ms": (stop - start) / MS,
        "failures": "|".join(s["failures"]),
        "intervention": s["intervention"],
        "build_ms": s["build_ms"],
        "mae_N": q["observed_mae_N"],
        "peak_L": q["peak_left_N"],
        "peak_R": q["peak_right_N"],
        "overshoot": q["overshoot_N"],
        "train_visible": "",
        "receipt": sha256_file(path / "execution.json"),
        "control_sha": sha256_file(path / "trace/control.jsonl"),
        "force_sha": sha256_file(path / "trace/raw_force.jsonl"),
        "source": str(path),
    }
    if policy is None:
        verified = signed_ip(rows, cfg, SOURCE_IP)
        meta.update(
            ip_diff_deg=float(verified["formula_diff_deg"]),
            after_cut=sum(
                r.get("feedback_stage") == "force_feedback" and (successful_write(r) or -1) >= stop
                for r in rows
            ),
        )
        return meta, None
    x, active, checked = student_stream(rows, raw, info, policy)

    def col(k):
        return np.array([r[k] for r in active])

    t = col("decision_anchor_ns")
    before = col("q_prev_sent_deg")
    sent = (col("q_sent_deg") - before) * col("close_sign")
    a = col("delta_student_deg")
    clock = partition(t, stop, band, known_end=bool(s["complete"]))
    episode = Episode(
        meta["uid"],
        "historical",
        "",
        cfg["slot"],
        "",
        0,
        meta["model"],
        0,
        start,
        stop,
        s["status"],
        x,
        t,
        np.array([successful_write(r) for r in active]),
        before,
        a,
        np.zeros_like(a),
        a,
        sent,
        band,
        clock,
    )
    meta.update(
        predictions=checked,
        unknown=sum(r.get("send_status") == "unknown" for r in rows),
        transition_eligible=episode.valid_count,
        bootstrap=int((clock.successor_ns != -1).sum()),
        reward_ms=clock.reward.sum() * 3000,
        prefix_ms=float(band.cumulative(t[0])) / MS,
        clock_error_ms=episode.score_ms - clock.reward.sum() * 3000 - float(band.cumulative(t[0])) / MS,
        wire_abs_max_deg=float(np.max(abs(a - sent))),
    )
    return meta, episode


def prepare(root, out):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    s0 = baseline(root, out)
    actors = {}
    ledger = []
    episodes = []
    jobs = []
    for r in pd.read_csv(TASK / "pair/fixed_position_attempts.csv").itertuples():
        if not r.method.startswith("MLP"):
            continue
        site = "fixed-B-02" if r.ordinal <= 6 else "fixed-B-04" if r.ordinal <= 24 else "fixed-A-02"
        path = root / "bottles" / site / r.station / "physical-01"
        if sha256_file(path / "execution.json") != r.receipt:
            raise ValueError(f"V ledger changed at {r.station}")
        if r.method not in actors:
            weights, _ = checkpoint(root / "aligned_clock/aligned/open_b", r.method + "_s42", "best")
            actors[r.method] = load_inference(weights, history_contract=CONTRACT)
        jobs.append((path, r.station, actors[r.method]))
    for i in range(1, 8):
        site = (
            "q42-site-20261216-1344"
            if i == 1
            else "q42-fixed-01/Q02-08-A"
            if i <= 5
            else "q42-fixed-02/Q06-08-A"
        )
        jobs.append((root / site / f"Q{i:02}" / "physical-01", f"Q{i:02}", s0 if i in (1, 4, 6, 7) else None))
    for path, station, actor in jobs:
        record, episode = reconstruct(path, station, actor)
        print(station, record["method"], record["accepted"], record["score_ms"], flush=True)
        ledger.append(record)
        if episode:
            episodes.append(episode.state())
    if len(episodes) != 28 or len({r["uid"] for r in ledger}) != 31:
        raise ValueError("Incomplete historical index")
    pd.DataFrame(ledger).to_csv(out / "history.csv", index=False)
    torch.save(episodes, out / "history.pt")
    save_json(out / "index.json", {p.name: sha256_file(p) for p in out.iterdir() if p.is_file()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    prepare(args.root, args.out)
