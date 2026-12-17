"""Reconcile approved raw files, stage clocks, signed contrasts and template support."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from ..fv05_data import Episode
from ..fv05_reward import RandomUtility
from ..fv05_reward_v3 import confirm_time, score_grasp
from .advantage import PHASES, admission, compatible
from .common import HORIZONS, LATER, MS, ROLES, SECOND, bound, load_arrays, paths, read, save, sha, table
from .data import dataset, inventory, source_files
from .learning import event_lengths
from .natural import action_support


def reference_reversal(d, rows, scores, root):
    """Recalculate the historical G13 contrast directly from the original two force streams."""
    parent_dir = root / SECOND / "training" / "A52"
    update = read(parent_dir / "update.json")["before_replay"]
    anchors = scores["ix"][scores["pairs"][:, :2].astype(int)]
    results = []
    for name in ("G13P1-build", "G13P2-build"):
        indices = [index for index, row in enumerate(rows) if row.get("pair") == name]
        if len(indices) != 2:
            raise ValueError("Missing original G13 pair")
        initial = [np.flatnonzero(d["grasp"] == k)[0] for k in indices]
        trigger = [np.flatnonzero((d["grasp"] == k) & (d["event"] == 0))[0] for k in indices]
        a, b = trigger
        trigger_ns = d["write"][trigger] - d["edge"][trigger]
        early = np.diff(d["x"][initial, :4], axis=0)[0]
        onset = np.diff(d["x"][trigger, :4], axis=0)[0]
        ok = bool(compatible(early, onset, np.diff(trigger_ns)[0]))
        hits = np.flatnonzero((anchors == [a, b]).all(1))
        item = {
            "block": name,
            "uids": [rows[k]["uid"] for k in indices],
            "initial_abs_difference": abs(early).tolist(),
            "trigger_abs_difference": abs(onset).tolist(),
            "admitted": ok,
            "matched_rows": len(hits),
        }
        if not ok:
            if name not in update["excluded"] or len(hits):
                raise ValueError("Unmatched pair cannot enter the rank audit")
            item["excluded"] = update["excluded"][name]
        else:
            record = update["pairs"][name]
            lo = int(trigger_ns.max())
            hi = int(min(d["until"][trigger] - d["edge"][trigger]))
            if len(hits) != 1 or (lo, hi) != (record["start_ns"], record["end_ns"]):
                raise ValueError("Different trigger-time origin or cutoff")
            short, common = [], []
            for k in indices:
                r = rows[k]
                src = bound(Path(r["folder"]) / "episode.pt", r["episode"])
                ep = Episode.restore(torch.load(src, weights_only=True, map_location="cpu"))
                u = ep.utility
                scores_local = score_grasp(
                    u.source,
                    u.arrival,
                    u.force,
                    u.edges,
                    ep.anchor,
                    ep.write,
                    ep.x,
                    program=u.cycle if isinstance(u, RandomUtility) else None,
                    max_gap_ns=u.max_gap_ns,
                )
                edge = int(u.edges[0])
                short.append(scores_local[0].window(edge + lo, edge + lo + 400 * MS))
                common.append(scores_local[0].window(edge + lo, edge + hi))
            np.testing.assert_allclose(
                [short, common], [record["short_400ms"], record["returns"]], rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(
                np.r_[short, common], scores["pairs"][hits[0], 2:6], rtol=0, atol=1e-12
            )
            item.update(
                start_ms=lo / MS,
                end_ms=hi / MS,
                short=short,
                common=common,
                delta400=short[0] - short[1],
                delta_full=common[0] - common[1],
                reversal=(short[0] - short[1]) * (common[0] - common[1]) < 0,
            )
            if not item["reversal"]:
                raise ValueError("The physical short-to-long reversal was not recovered")
        results.append(item)
    return results


def _clock_review(d, rows, out):
    starts = np.flatnonzero(np.r_[True, (np.diff(d["grasp"]) != 0) | (np.diff(d["stage"]) != 0)])
    costs = np.add.reduceat(d["increment"], starts)
    with (out / "stages.csv").open(encoding="utf-8-sig", newline="") as f:
        stage_rows = list(csv.DictReader(f))
    discrepancies = []
    for t, value, r in zip(starts, costs, stage_rows, strict=True):
        if rows[d["grasp"][t]]["uid"] != r["uid"] or d["stage"][t] != int(r["stage"]):
            raise ValueError("A stage crossed a grasp")
        discrepancies.append(abs(value - float(r["utility"])))
    first = []
    for k, row in enumerate(rows):
        r = starts[np.flatnonzero(d["grasp"][starts] == k)[0]]
        onset, write, end = (int(d[key][r]) for key in ("edge", "write", "end"))
        src = bound(Path(row["folder"]) / "episode.pt", row["episode"])
        u = Episode.restore(torch.load(src, weights_only=True, map_location="cpu")).utility
        stamps = []
        for when in (onset, write):
            mask = (u.source > when) & (u.arrival <= end)
            hit = confirm_time(u.source[mask], u.force[mask], float(d["x"][r, 8]), max_gap_ns=u.max_gap_ns)
            stamps.append(None if hit is None else (hit - when) / MS)
        first.append(
            {
                "uid": row["uid"],
                "goal": d["x"][r, 8],
                "onset_ns": onset,
                "first_write_ns": write,
                "delay_ms": (write - onset) / MS,
                "contact_T10_ms": stamps[0],
                "write_T10_ms": stamps[1],
            }
        )
    table(out / "two_clocks.csv", first)
    if max(discrepancies) > 1e-10:
        raise ValueError("The tick sum does not recover the stage utility")
    return {
        "stage_count": len(starts),
        "max_abs_utility_discrepancy": max(discrepancies),
        "onset_to_write_median_ms": float(np.median([r["delay_ms"] for r in first])),
    }


def audit(cfg):
    """Check source hashes again and write a traceable denominator for every reported diagnostic."""
    root, _, out = paths(cfg)
    d, rows = dataset(out)
    allowed = inventory(cfg)
    if allowed != [{k: r[k] for k in allowed[0]} for r in rows]:
        raise ValueError("The sample cache does not match the allowed historical set")
    for r in rows:
        source_files(r)
    release = root / LATER / "training" / "A100" / "release.json"
    other = read(release)
    bound(release.parent / "candidate.pt", other["sha256"])
    manifest = read(out / "manifest.json")
    if {r["uid"] for r in rows}.intersection(e["uid"] for e in manifest["excluded"]) or any(
        r["parent"] == other["sha256"] for r in rows
    ):
        raise ValueError("Excluded training data leaked across runs")
    scores = load_arrays(out / "scores.npz")
    spans = event_lengths(d, scores)
    ix = scores["ix"]
    comparisons = []
    for j, pair in enumerate(scores["pairs"]):
        a, b = pair[:2].astype(int)
        if (scores["act"][a] == 0) == (scores["act"][b] == 0):
            continue
        pulse, normal = (a, b) if scores["act"][a] else (b, a)
        sign = 1 if pulse == a else -1
        delta = [
            float(sign * (pair[k] - pair[k + 1])) if np.isfinite(pair[k] - pair[k + 1]) else None
            for k in (2, 4, 6)
        ]
        if scores["eligible"][pulse] and any(v is not None and v < -1e-9 for v in delta):
            raise ValueError("Directly adverse probe received credit")
        r = rows[d["grasp"][ix[pulse]]]
        comparisons.append(
            {
                "split": r["split"],
                "phase": PHASES[scores["phase"][pulse]],
                "group": r["group"],
                "pulse_uid": r["uid"],
                "pulse_tick": d["tick"][ix[pulse]],
                "normal_uid": rows[d["grasp"][ix[normal]]]["uid"],
                "normal_tick": d["tick"][ix[normal]],
                "target_N": d["x"][ix[pulse], 8],
                "pulse_sign": int(scores["act"][pulse]),
                "delta400": delta[0],
                "delta_full": delta[1],
                "delta1000": delta[2],
                "pair_prediction": sign * scores["gaps"][j],
                "at_probe_delta_q": scores["delta_q"][pulse],
                "at_probe_epsilon": scores["margin"][pulse],
                "pulse_credit": bool(scores["eligible"][pulse]),
                "normal_credit": bool(scores["eligible"][normal]),
            }
        )
    if comparisons:
        table(out / "relative_to_normal.csv", comparisons)
    if not np.array_equal(ix, np.flatnonzero(np.isfinite(d["g"]))):
        raise ValueError("Changed label identity")
    overlap = (
        (d["force_ns"] <= d["arrival_ns"])
        & (d["arrival_ns"] <= d["anchor"])
        & (d["position_ns"] <= d["anchor"])
        & (d["anchor"] <= d["write"])
    )
    if not overlap.all() or not ((d["natural"].astype(int) + d["recovery"] + (d["event"] >= 0)) == 1).all():
        raise ValueError("Inconsistent clocks or action role")
    n = []
    evidence = []
    for j, name in enumerate(ROLES):
        m = d["split"] == j
        entries = [r for r in rows if r["split"] == name]
        qrows = m[ix] & scores["eligible"]
        active = ix[qrows]
        size = spans[active]
        expanded = np.repeat(active, size) + np.arange(size.sum()) - np.repeat(np.cumsum(size) - size, size)
        n.append(
            {
                "split": name,
                "grasps": len(entries),
                "groups": len({r["group"] for r in entries}),
                "passed": sum(bool(r["passed"]) for r in entries),
                "accepted": int(m.sum()),
                "natural": int(d["natural"][m].sum()),
                "recovery": int(d["recovery"][m].sum()),
                "pulse": int((d["event"][m] >= 0).sum()),
                "steady": int(d["steady"][m].sum()),
                "return_anchors": int(m[ix].sum()),
                "eligible": int(qrows.sum()),
                "high": int((qrows & (scores["u"] >= 0.75)).sum()),
                "normal_events": int((qrows & (scores["act"] == 0)).sum()),
                "condition_decisions_with_overlap": int(spans[ix[qrows]].sum()),
                "condition_unique_ticks": len(np.unique(expanded)),
                "condition_grasps": len(np.unique(d["grasp"][active])),
                "condition_event_lengths": sorted(set(map(int, size))),
                "paired_final_placement": sum(r["placement"] == rows[-1]["placement"] for r in entries),
            }
        )
        for h, ms in enumerate(HORIZONS):
            mask = m & d["f_valid"][:, h]
            observed = d["f_ms"][mask, h]
            if (observed < ms).any() or (observed > ms + 5).any():
                raise ValueError("Future force horizon mismatch")
            evidence.append(
                {
                    "split": name,
                    "ms": ms,
                    "valid": int(mask.sum()),
                    "total": int(m.sum()),
                    "actual_median_ms": float(np.median(observed)),
                    "actual_max_ms": float(observed.max()),
                }
            )
    table(out / "denominators.csv", n)
    table(out / "time_alignment.csv", evidence)
    comparisons = []
    for factor in (0.5, 1.0, 2.0):
        u, valid = admission(
            scores["q"],
            scores["support"],
            factor * scores["eps"],
            scores["act"],
            scores["credit"],
            scores["conflict"],
        )
        if factor == 1 and not np.array_equal(valid, scores["eligible"]):
            raise ValueError("The admission rule changed")
        for k, phase in enumerate(PHASES):
            mask = valid & (scores["phase"] == k) & (d["split"][ix] == 0)
            comparisons.append(
                {
                    "epsilon_scale": factor,
                    "phase": phase,
                    "event_count": int(mask.sum()),
                    "u_ge_075": int((mask & (u >= 0.75)).sum()),
                }
            )
    table(out / "uncertainty.csv", comparisons)
    natural = action_support(d, rows, out, seed=cfg["seed"])
    result = {
        "manifest": sha(out / "manifest.json"),
        "score_sha256": sha(out / "scores.npz"),
        "sources_rechecked": len(rows) * 6,
        "unique_uids": len({r["uid"] for r in rows}),
        "accepted": int(overlap.sum()),
        "clean": int(d["clean"].sum()),
        "n_raw": sum(r["raw_pairs"] for r in rows),
        "denominators": n,
        "alignment": evidence,
        "natural": natural,
        "future_valid": d["f_valid"].sum(0).tolist(),
        "clock": _clock_review(d, rows, out),
        "reversal": reference_reversal(d, rows, scores, root),
        "excluded": manifest["excluded"],
        "a100_excluded": {
            "version": other["version"],
            "site": LATER,
            "actor": other["sha256"],
            "release": sha(release),
            "use": "source_reference_only",
        },
    }
    save(out / "audit.json", result)
    return result
