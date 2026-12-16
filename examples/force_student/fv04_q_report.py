"""Offline Q scorecards. All positions stay in the ledger, including failed and unstarted trials."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean

from fv04_bench import ROOT, save_json
from fv04_bottles_audit import window_checks
from fv04_observed import read
from fv04_regrasp import handoff, registered_order
from fv04_unload import review_opening

from lerobot.force_student.fv04_ds42 import Q_MODE, Q_PROFILE, Q_PURPOSE
from lerobot.force_student.fv04_station import check_q_batch, digest, read_bound
from lerobot.force_student.pilot_data import sha256_file


def table(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def templates(frozen, lock):
    """Leave physical facts blank. The file name and missing fields prevent treating this as a grant."""
    places = [
        {"station": r["station"], "session": "", "unit_id": "", "load_history": ""} for r in lock["order"]
    ]
    table(frozen / "schedule.csv", [{**r, **p} for r, p in zip(lock["order"], places, strict=True)])
    save_json(
        frozen / "site.template.json",
        {
            "purpose": Q_PURPOSE,
            "mode": Q_MODE,
            "code": lock["code"],
            "lock": sha256_file(frozen / "lock.json"),
            "opening_rehearsal": sha256_file(frozen / "opening.json"),
            "rehearsal_check": sha256_file(frozen / "reviewed.json"),
            "path": "",
            "authority_id": "",
            "authorization_source": "",
            "opening_authorization": "",
            "through": None,
            "prior_unloaded": None,
            "site_ready": None,
            "placements": places,
        },
    )


def paired_rows(rows):
    """Keep a missing partner distinct from a measured zero or a failed window."""
    pairs = []
    for i in range(0, len(rows), 2):
        block = rows[i : i + 2]
        a = block[0]
        members = {r["method"]: r for r in block}
        if any((r["pair"], r["slot"], r["target_N"]) != (a["pair"], a["slot"], a["target_N"]) for r in block):
            raise ValueError("Different conditions in one pair")
        both = len(members) == 2 and all(r.get("assessed") for r in block)
        full = both and all(r["complete"] for r in block)
        item = {
            "pair": a["pair"],
            "slot": a["slot"],
            "target_N": a["target_N"],
            "DS": members.get("DS", {}).get("station"),
            "T": members.get("T", {}).get("station"),
            "both_scored": both,
            "both_complete": full,
            "both_unloaded": all(r.get("unloaded") is True for r in block)
            if a["physical"] and full
            else None,
        }
        for key in ("band", "passed", "overshoot_N", "interrupted"):
            ds, t = (members.get(k, {}).get(key) for k in ("DS", "T"))
            item["DS_minus_T_" + key] = ds - t if both and None not in (ds, t) else None
        pairs.append(item)
    return pairs


def write_results(out, rows, *, physical, code):
    """Never merge a supplemental practice window into the original outcomes."""
    if not rows or any(r["physical"] != physical for r in rows):
        raise ValueError("Empty or mixed evidence")
    out.mkdir(parents=True, exist_ok=False)
    for row in rows:
        row["assessed"] = row.get("band") is not None
        row["takeover"] = (
            row["assessed"] and (row.get("accepted") or 0) > 0 and row.get("first_submit_ms") is not None
        )
        row["interrupted"] = bool(row.get("started") and not row.get("complete"))
        row["not_started"] = not row.get("started")
        row["anomaly"] = bool(
            row.get("audit_error")
            or row.get("stopped")
            or row["interrupted"]
            or (physical and row.get("intervention") is True)
        )
    pairs = paired_rows(rows)
    table(out / "attempts.csv", rows)
    table(out / "pairs.csv", pairs)
    groups = {}
    for method in ("DS", "T"):
        group = [r for r in rows if r["method"] == method]
        counts = {
            k: sum(bool(r.get(k)) for r in group)
            for k in ("started", "takeover", "complete", "passed", "interrupted", "anomaly", "not_started")
        }
        groups[method] = {
            "allocated": len(group),
            **counts,
            "unloaded_verified": sum(r.get("unloaded") is True for r in group) if physical else None,
            "accepted": sum(r.get("accepted", 0) for r in group if r["assessed"]),
            "verified": sum(r.get("submitted_verified", 0) for r in group if r["assessed"]),
            "band_scored_mean": mean(r["band"] for r in group if r["assessed"])
            if any(r["assessed"] for r in group)
            else None,
        }
    conditions = []
    for slot, goal in sorted({(r["slot"], r["target_N"]) for r in pairs}):
        group = [r for r in pairs if (r["slot"], r["target_N"]) == (slot, goal)]
        rec = {
            "slot": slot,
            "target_N": goal,
            "planned_pairs": len(group),
            "both_complete": sum(r["both_complete"] for r in group),
            "missing_scores": sum(not r["both_scored"] for r in group),
        }
        for key in (k for k in pairs[0] if k.startswith("DS_minus_T_")):
            values = [r[key] for r in group if r[key] is not None]
            rec[key] = mean(values) if values else None
        conditions.append(rec)
    table(out / "conditions.csv", conditions)
    summary = {
        "code": code,
        "physical": physical,
        "groups": groups,
        "pairs": len(pairs),
        "complete_pairs": sum(r["both_complete"] for r in pairs),
        "unscored_pairs": sum(not r["both_scored"] for r in pairs),
    }
    if physical:
        active = [r for r in rows if r.get("ready_ns") and r.get("observed_ns")]
        if active:
            hours = (active[-1]["observed_ns"] - active[0]["ready_ns"]) / 3.6e12
            summary["verified_pairs_per_hour"] = (
                sum(bool(r["both_unloaded"]) for r in pairs) / hours if hours > 0 else None
            )
        first = next((r for r in rows if r["method"] == "DS" and r["takeover"]), None)
        summary["first_DS_ready_to_submit_s"] = first.get("ready_to_submit_s") if first else None
    save_json(out / "summary.json", summary)
    print(summary, flush=True)


def field_snapshot(site, out):
    """Read only existing files, even if the batch ended before the first action."""
    batch = read(site / "onsite.json")
    lock = read_bound(site, batch, "lock.json", "lock")
    check_q_batch(batch, lock)
    if batch["path"] != site.resolve().as_posix() or batch["code"] != lock["code"]:
        raise ValueError("Mismatched Q site")
    rows = []
    for item, placement in zip(registered_order(lock)[: batch["through"]], batch["placements"], strict=True):
        d = site / item["station"]
        path = d / "physical-01"
        result = {
            **item,
            **{k: placement[k] for k in ("session", "unit_id", "load_history")},
            "physical": True,
            "started": (d / "local-ready.json").is_file(),
            "claimed": (d / "owner-claimed.json").is_file(),
            "stopped": (d / "STOP").exists(),
            "unloaded": None,
        }
        rows.append(result)
        if not d.exists():
            continue
        try:
            click = read(d / "local-ready.json")
            result["ready_ns"] = click["when"]
            if "presented_ns" in click:
                result["setup_and_operator_s"] = (click["when"] - click["presented_ns"]) / 1e9
            v = read(path / "execution.json")
            if v["code"] != lock["code"] or not v["physical"]:
                raise ValueError("Wrong version or fixture")
            result.update(
                window_checks(
                    ROOT / "outputs/fv04",
                    path,
                    item["slot"],
                    item["target_N"],
                    item["method"],
                    item["cycle"],
                    physical=True,
                    development=Q_PROFILE,
                )
            )
            submit = v["score"]["first_submit_ns"]
            result["ready_to_submit_s"] = (submit - click["when"]) / 1e9 if submit else None
            closed = read(d / "closed.json")
            if (
                closed["item"] != item
                or closed["receipt"] != result["receipt"]
                or closed["batch_sha256"] != digest(batch)
            ):
                raise ValueError("Closure mismatch")
            result["stopped"] |= not closed["reviewed"]
            result["post_stop_N"] = closed["after_N"]
            if (d / "observed.json").is_file():
                obs = read(d / "observed.json")
                result.update(intervention=obs["intervention"], operator_unloaded=obs["unloaded"])
                if obs["unloaded"] and obs["normal"] and obs["intervention"] is False and closed["reviewed"]:
                    result.update(handoff(d, item, batch))
                    result.update(review_opening(d))
                    result["unloaded"] = True
                else:
                    result["stopped"] = True
        except (ValueError, KeyError, TypeError, OSError, AssertionError) as exc:
            result["audit_error"] = str(exc)
    write_results(out, rows, physical=True, code=lock["code"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    field_snapshot(args.site, args.out)
