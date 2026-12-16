"""Verify FV05 public measurement extracts using only Python's standard library."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from itertools import groupby, pairwise
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
A = "A_real_20_all"
R = "R_real_200_all"
NS = 1_000_000_000
MS = 1_000_000


def require(valid, where):
    """Fail even with Python optimization enabled."""
    if not valid:
        raise ValueError(f"Evidence mismatch: {where}")


def near(a, b, where):
    """Compare raw time integrals with unrounded published values."""
    require(math.isclose(a, float(b), rel_tol=0, abs_tol=1e-7), f"{where} ({a} vs {b})")


def read(path):
    """Read one compact summary, accepting a spreadsheet-compatible UTF-8 BOM."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def groups(batch, name):
    """Hold at most one grasp from each numeric stream in memory."""
    with gzip.open(HERE / batch / (name + ".csv.gz"), "rt", encoding="utf8", newline="") as f:
        for n, items in groupby(csv.DictReader(f), key=lambda row: int(row["n"])):
            yield n, list(items)


def integrate(data, start, end, goal):
    """Match source/arrival cutoffs, exclude unbracketed tails, and clip the last two seconds."""
    take = [
        (t, (left + right) / 2) for t, (arrival, left, right) in data.items() if start < t <= arrival <= end
    ]
    require(len(take) >= 2, "missing observations")
    wide = tail = tight = 0
    absolute = signed = 0.0
    first = confirmed = None
    prev = start
    for i, (t, val) in enumerate(take):
        if t - prev > 10 * MS:
            first = None
        prev = t
        dt = take[i + 1][0] - t if i + 1 < len(take) else 0
        if dt > 10 * MS:
            dt = 0
        err = abs(val - goal)
        if err <= 0.25:
            wide += dt
            first = t if first is None else first
            if confirmed is None and t - first >= 400 * MS:
                confirmed = (t - start) / MS
        else:
            first = None
        w = max(0, t + dt - max(t, end - 2 * NS))
        tail += w
        absolute += w * err
        signed += w * (val - goal)
        tight += w * (err <= 0.03)
    return (
        wide,
        confirmed,
        absolute / tail if tail else None,
        tight / tail if tail else None,
        signed / tail if tail else None,
    )


def check_writes(row, cmds, data):
    """Cross-check causal input joins and actual writes. Never create a command."""
    prev = -1
    changes = 0
    for c in cmds:
        t = int(c["t_ns"])
        src, arr = int(c["force_t_ns"]), int(c["arrival_ns"])
        require(prev < t <= int(c["write_ns"]) and src <= arr <= t, "decision timestamps")
        prev = t
        require(data[src] == (arr, float(c["left_N"]), float(c["right_N"])), "force join")
        proposal = float(c["proposal_deg"])
        require(abs(proposal - float(c["sent_deg"])) < 0.0001, "submitted action")
        if row["version"] == "T":
            require(c["source"] == "fixed_ip" and not c["net_deg"] and not c["probe_deg"], "I-P identity")
        else:
            require(c["source"] == "student", "learned action source")
            offset = float(c["probe_deg"])
            near(float(c["net_deg"]) + offset, proposal, "mean plus probe")
            changes += int(offset != 0)
    require(len(cmds) == int(row["accepted"]) and changes == int(row["probe_labels"]), "writes/probes")
    require(row["visible"] or changes == 0, "frozen intervention")
    return changes


def verify_batch(batch, count):
    """Recompute physical outcomes by grasp without inventing a missing force segment."""
    folder = TASK / batch
    receipts = json.loads((folder / "evidence.json").read_bytes())["records"]
    grasps = read(folder / "grasps.csv")
    parts = read(folder / "plateaus.csv")
    sources = read(HERE / batch / "sources.csv")
    require(len(grasps) == count and len({r["uid"] for r in grasps}) == count, "grasp count and identity")
    streams = zip(
        groups(batch, "force"),
        groups(batch, "actions"),
        groups(batch, "open"),
        grasps,
        sources,
        receipts,
        strict=True,
    )
    output = []
    success = complete = commands = observations = probes = 0
    for number, ((fn, samples), (an, acts), (on, opened), row, s, ref) in enumerate(streams, 1):
        require(fn == an == on == number == int(row["number"]) == int(s["n"]) == ref["n"], "trial order")
        require(row["uid"] == ref["run"] and row["sha256"] == ref["policy"], "policy binding")
        require(
            s["execution_sha256"] == ref["receipt"] and s["opening_sha256"] == ref["opening"],
            "receipt binding",
        )
        data = {
            int(z["t_ns"]): (int(z["arrival_ns"]), float(z["left_N"]), float(z["right_N"])) for z in samples
        }
        require(len(data) == len(samples) and all(t < u for t, u in pairwise(data)), "force clock")
        require(
            all(t <= arrival and math.isfinite(left + right) for t, (arrival, left, right) in data.items()),
            "force arrivals",
        )
        probes += check_writes(row, acts, data)
        observations += len(data)
        commands += len(acts)
        values = [(float(z["left_N"]) + float(z["right_N"])) / 2 for z in opened]
        require(
            row["disabled"] == row["unloaded"] == "True" and len(values) == int(s["unloaded_samples"]),
            "unload",
        )
        near(fmean(values), row["unload_N"], "unload mean")
        near(max(map(abs, values)), s["peak_unloaded_N"], "unload peak")
        require(row["lost_contact"] == row["intervention"] == "False", "lost contact or intervention")
        good = row["complete"] == "True"
        series = [p for p in parts if int(p["number"]) == number]
        cuts = [int(p["anchor_ns"]) - int(series[0]["anchor_ns"]) for p in series] + [18 * NS]
        require(len(series) == (3 if good else 2) and cuts[0] == 0, "grouping")
        if not good:
            require(
                batch == "field"
                and number == 1
                and row["actual_end"] == "decision_expired"
                and row["pass_all"] == "False"
                and not row["late_mae_N"]
                and not row["first3_ms"],
                "keep first failure",
            )
        hits = 0
        values = []
        eligible = 0
        for stage, p in enumerate(series):
            goal = float(row["initial_N"]) if stage != 1 else 5 - float(row["initial_N"])
            lo, hi = cuts[stage : stage + 2]
            used = [c for c in acts if int(c["stage"]) == stage]
            require(
                int(p["stage"]) == stage
                and float(p["target_N"]) == goal
                and len(used) == int(p["submitted"]),
                "stage",
            )
            require(
                all(lo <= int(c["t_ns"]) < hi and float(c["target_N"]) == goal for c in used), "force target"
            )
            if stage:
                require(
                    lo == int(used[0]["t_ns"]) and 0 <= lo - 5 * stage * NS <= 40 * MS, "effective switch"
                )
            if p["stage_complete"] != "True":
                require(not good and stage == 1 and not p["late_mae_N"], "partial segment")
                continue
            wide, confirmed, mae, rate, bias = integrate(data, lo, hi, goal)
            near(wide / (hi - lo), p["band25"], "wide fraction")
            near(mae, p["late_mae_N"], "last two seconds MAE")
            near(rate, p["late_band03"], "precision occupancy")
            near(bias, p["late_bias_N"], "signed error")
            if confirmed is not None:
                near(confirmed, p["confirmed_ms"], "400ms confirmation")
            else:
                require(not p["confirmed_ms"], "missing confirmation")
            hits += int(confirmed is not None and wide / (hi - lo) >= 0.8)
            eligible += wide
            values.append((mae, rate, bias))
        if not good:
            continue
        require(row["actual_end"] == "timed" and (hits == 3) == (row["pass_all"] == "True"), "pass")
        complete += 1
        success += int(hits == 3)
        first3 = integrate(data, 0, 3 * NS, float(row["initial_N"]))[0] / MS
        metrics = dict(
            zip(
                ("late_mae_N", "late_band03", "late_bias_N"),
                map(fmean, zip(*values, strict=True)),
                strict=True,
            )
        )
        metrics.update(first3_ms=first3, submitted_protocol_ms=eligible / MS)
        for k, v in metrics.items():
            near(v, row[k], f"{batch} #{number} {k}")
        output.append(
            {
                "version": row["version"],
                "block": row["block"],
                "number": number,
                "passed": int(hits == 3),
                **metrics,
            }
        )
    print(
        batch,
        f"complete={complete}/{count} pass={success} force_samples={observations} submitted={commands} probes={probes}",
    )
    return output


METRICS = ("late_mae_N", "late_band03", "late_bias_N", "first3_ms", "submitted_protocol_ms")


def verify_tables(batch, rows):
    """Recalculate same-block contrasts, summaries and leave-one-block-out sensitivity."""
    folder = TASK / batch
    retest = batch == "frozen24"
    indexed = {r["number"]: r for r in rows}
    table = read(folder / ("methods.csv" if retest else "frozen.csv"))
    require(len(table) == (6 if retest else 8), "summary layout")
    for item in table:
        group = [
            r
            for r in rows
            if r["version"] == item["version"] and (retest or r["block"].split("-")[0] == item["block"])
        ]
        require(len(group) == int(item["n"]) == (4 if retest else 2), "independent attempts per version")
        require(
            sum(r["passed"] for r in group) == int(item["passes" if retest else "passed"]), "passed count"
        )
        require(
            [int(i) for i in item["ids"].replace(",", " ").split()] == [r["number"] for r in group],
            "group membership",
        )
        for k in METRICS:
            near(fmean(r[k] for r in group), item[k], f"aggregate {k}")
        if retest:
            print(
                f"{item['version']:>16}  MAE {float(item['late_mae_N']):.5f} N  tight {float(item['late_band03']):.2%}  first3 {float(item['first3_ms']):.2f} ms"
            )
    pairs = read(folder / "contrasts.csv")
    require(len(pairs) == (40 if retest else 20), "contrast count")
    changes = defaultdict(dict)
    for pair in pairs:
        left = indexed[int(pair["first_n"])]
        right = indexed[int(pair["second_n"])]
        block = left["block"]
        require(block == right["block"] == pair["block"], "unmatched block")
        key = left["version"], right["version"]
        if retest:
            require(key == (pair["policy"], pair["control"]), "policy order")
        else:
            require("-".join(v[0] for v in key) == pair["contrast"], "contrast label")
        delta = {k: left[k] - right[k] for k in METRICS}
        for k, d in delta.items():
            near(d, pair[k], f"{block} difference {k}")
        require(block not in changes[key], "duplicate comparison")
        changes[key][block] = delta
    if retest:
        for pair in read(folder / "effects.csv"):
            key = pair["policy"], pair["control"]
            group = changes[key]
            require(len(group) == 4, "paired sample size")
            for k in METRICS:
                near(fmean(d[k] for d in group.values()), pair[k], "mean paired effect")
            require(sum(d["late_mae_N"] < 0 for d in group.values()) == int(pair["better_mae"]), "MAE wins")
            require(
                sum(d["late_band03"] > 0 for d in group.values()) == int(pair["better_band"]), "band wins"
            )
        omitted = read(folder / "leave_one_block.csv")
        require(len(omitted) == 40, "leave-one-block set")
        for test in omitted:
            group = changes[test["policy"], test["control"]]
            require(test["omitted"] in group, "omitted block")
            for key, metric in (
                ("delta_mae_N", "late_mae_N"),
                ("delta_band", "late_band03"),
                ("delta_ms", "first3_ms"),
            ):
                near(
                    fmean(d[metric] for name, d in group.items() if name != test["omitted"]),
                    test[key],
                    "omit one",
                )
        for new, old in ((A, "A6"), (R, "R6")):
            diffs = changes[new, old]
            print(
                f"{new} vs {old}  MAE wins {sum(d['late_mae_N'] < 0 for d in diffs.values())}/4, precision wins {sum(d['late_band03'] > 0 for d in diffs.values())}/4"
            )
        plateaus = read(folder / "plateaus.csv")
        for item in table:
            for target in (2, 3):
                sample = [
                    float(p["late_mae_N"])
                    for p in plateaus
                    if p["version"] == item["version"] and float(p["target_N"]) == target
                ]
                require(len(sample) == 6, "six intervals per target")
                near(fmean(sample), item[f"mae_{target}_N"], "target-specific error")


def verify_files():
    """Bind all compressed numeric extracts and key tables, normalizing only text line endings."""
    checks = json.loads((HERE / "checksums.json").read_bytes())
    for name, sha in checks.items():
        content = (TASK / name).read_bytes()
        if not name.endswith(".gz"):
            content = content.replace(b"\r\n", b"\n")
        require(hashlib.sha256(content).hexdigest() == sha, name)


if __name__ == "__main__":
    verify_files()
    for label, n in (("field", 32), ("frozen24", 24)):
        verify_tables(label, verify_batch(label, n))
    print("OK: 56 attempts, 60 paired contrasts, 40 leave-one-block checks.")
