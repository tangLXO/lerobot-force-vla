"""Recompute FV05 v3b's screening results from portable numeric extracts using only Python."""

from __future__ import annotations

import bisect
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev

DATA = Path(__file__).resolve().parent / "evidence"
MS = 1_000_000
END = 5000 * MS
METRICS = ("t10_ms", "late_mae_N", "late_std_N", "overshoot_N", "band03", "band10")
MODELS = ("S0", "v3b")
EXPECTED = {
    "S0": "eb993a49f04c43075ea9788cd06504e06aa759b399603471ce66faf236f1b31f",
    "v3b": "6a532dc9f349d7fb82ebc4a726c719f4466984f0242a3fb2575af7275cf8006a",
}


def require(ok, label):
    """Check an invariant even when Python optimization is enabled."""
    if not ok:
        raise ValueError(label)


def close(a, b, label, eps=1e-8):
    """Compare one measurement within rounding tolerance."""
    require(math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=eps), f"{label} {a} != {b}")


def records(file):
    """Read plain or compressed CSV without writing to the checkout."""
    src = DATA / file
    reader = gzip.open if src.suffix == ".gz" else open
    with reader(src, "rt", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def grouped(file):
    """Group a time-ordered stream by the public trial index."""
    groups = defaultdict(list)
    for row in records(file + ".csv.gz"):
        groups[int(row["n"])].append(row)
    return groups


def verify_sources():
    """Check the file inventory, split denominators and training selection."""
    checks = json.loads((DATA / "checksums.json").read_bytes())
    require(
        set(checks)
        == {
            p.relative_to(DATA).as_posix()
            for p in DATA.rglob("*")
            if p.is_file() and p.name != "checksums.json"
        },
        "Unexpected inventory",
    )
    for name, h in checks.items():
        raw = (DATA / name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == h, f"Changed file {name}")
    manifest = json.loads((DATA / "offline/export.json").read_bytes())
    counts = list(records("offline/denominators.csv"))
    require(
        {right["split"]: int(right["grasps"]) for right in counts} == {"train": 82, "dev": 12, "test": 10},
        "Historical split",
    )
    require(
        sum(int(right["accepted"]) for right in counts) == manifest["timing"]["n"] == 250240, "History total"
    )
    curve = list(records("offline/train_metrics.csv"))
    best = min(curve, key=lambda x: float(x["dev_objective"]))
    chosen = manifest["selection"]
    require(
        int(best["epoch"]) == chosen["epoch"] == 32 and int(best["steps"]) == chosen["steps"] == 12224,
        "Selected epoch changed",
    )
    require(len(curve) == 42 and int(curve[-1]["steps"]) == 16044 and chosen["level"] == 0, "Training budget")
    require(
        manifest["timing"]["sha256"] == EXPECTED["v3b"] and not chosen["selection_used_tail"], "Wrong version"
    )
    print("History: 104 grasps, 250240 accepted actions, epoch 32 of 42, q=0")


def timed_samples(rows):
    """Check sequence and host clock order before scoring."""
    values = []
    for i, z in enumerate(rows):
        t, a, seq = (int(z[k]) for k in ("sample_ns", "arrival_ns", "seq"))
        if i:
            require(seq == values[-1][0] + 1 and t > values[-1][1] and a >= values[-1][2], "Force ordering")
        require(t <= a, "Arrival before acquisition")
        values.append((seq, t, a, float(z["left_N"]), float(z["right_N"])))
    return values


def check_feedback(trial, samples, acts):
    """Match each decision to the observed force pair and submitted action."""
    n = int(trial["number"])
    require(len(acts) == int(trial["feedback"]) == int(trial["replay_equal"]), f"Command count {n}")
    by_seq = {s[0]: s[1:] for s in samples}
    latencies = []
    last = -(10**12)
    for x in acts:
        sample, arrival, decision, write, end = (
            int(x[k]) for k in ("sample_ns", "arrival_ns", "decision_ns", "write_ns", "end_ns")
        )
        require(last < decision <= write <= end and sample <= arrival <= decision, f"Action timing {n}")
        t, a, left, right = by_seq[int(x["seq"])]
        require(
            (t, a, left, right) == (sample, arrival, float(x["left_N"]), float(x["right_N"])),
            f"Observation {n}",
        )
        require(float(x["goal_N"]) == float(trial["goal"]), "Target mismatch")
        close(x["predicted_deg"], x["sent_deg"], f"Applied action {n}", 1e-4)
        last = end
        latencies.append((end - decision) / MS)
    close(max(latencies), trial["max_commit_ms"], "Commit maximum")
    require(sum(t > 20 for t in latencies) == int(trial["over20ms"]), "Timing count")


def score(trial, samples):
    """Use the contact-availability clock, witnessed intervals and independent sustained entry."""
    goal = float(trial["goal"])
    points = [(t, left, right) for _, t, a, left, right in samples if 0 < t <= a <= END]
    require(points, "Missing force samples")
    require(
        (trial["contact_loss"] == "True") == any((left + right) / 2 < 0.1 for t, left, right in points),
        "Contact loss",
    )
    if trial["window"] != "True":
        require(
            trial["number"] == "3"
            and trial["terminal"] == "contact_guard"
            and trial["force_pass"] == "False"
            and all(not trial[k] for k in METRICS),
            "Incomplete window",
        )
        return {}
    require(trial["terminal"] == "timed" and trial["contact_loss"] == "False", "Unexpected endpoint")
    previous = 0
    settled = start = entered = None
    total = inside = late = loss = tight = 0
    tail = []
    for i, (t, left, right) in enumerate(points):
        y = (left + right) / 2
        error = abs(y - goal)
        if t - previous > 15 * MS or error > 0.1:
            start = None
        previous = t
        if t >= END - 2000 * MS:
            tail.append(y)
        if error <= 0.1:
            if entered is None:
                entered = t
            if start is None:
                start = t
            if settled is None and t - start >= 400 * MS:
                settled = t
        if i + 1 == len(points):
            continue
        following = points[i + 1][0]
        if following - t > 15 * MS:
            continue
        total += following - t
        inside += (following - t) * (error <= 0.1)
        dt = max(0, following - max(t, END - 2000 * MS))
        late += dt
        tight += dt * (error <= 0.03)
        loss += dt * error
    require(total / END >= 0.95 and late >= 1985 * MS and settled is not None, "Insufficient window")
    result = {
        "band10": inside / END,
        "late_mae_N": loss / late,
        "band03": tight / late,
        "late_std_N": pstdev(tail),
        "overshoot_N": max(0, max((left + right) / 2 for t, left, right in points) - goal),
        "t10_ms": settled / MS,
        "left_peak_N": max(left for t, left, right in points),
        "right_peak_N": max(right for t, left, right in points),
    }
    for k, v in result.items():
        close(v, trial[k], f"Trial {trial['number']} {k}")
    require((trial["force_pass"] == "True") == (result["band10"] >= 0.8), "Force pass")
    result["entry_ms"] = entered / MS
    return result


def check_open(rows):
    """Verify coverage and bilateral force limits after an automatic opening."""
    require(len(rows) >= 380, "Not enough post-open measurements")
    times = [int(x["dt_ns"]) for x in rows]
    require(
        times[0] == 0 and times[-1] >= 1450 * MS and sum(t > times[-1] - 1000 * MS for t in times) >= 380,
        "Insufficient open duration or density",
    )
    require(all(a < b for a, b in zip(times, times[1:], strict=False)), "Open clock discontinuity")
    require(all(abs(float(x[k])) < 0.1 for x in rows for k in ("left_N", "right_N")), "Bilateral unload")


def compare(trials, measured):
    """Compare matched holds separately from the cross-placement pair."""
    pairs = defaultdict(dict)
    for n, t in trials.items():
        pairs[t["pair"]][t["model"]] = n
    require(len(pairs) == 12 and all(set(p) == set(MODELS) for p in pairs.values()), "Invalid pairing")
    both, fixed = [], []
    for key, p in sorted(pairs.items()):
        a, b = (p[m] for m in MODELS)
        if not measured[a] or not measured[b]:
            continue
        both.append((a, b))
        if (
            trials[a]["group"] == trials[b]["group"] == "fixed_" + key[0]
            and trials[a]["auto_opened"] == trials[b]["auto_opened"] == "True"
        ):
            fixed.append((a, b))
    require(len(both) == 11 and len(fixed) == 10, "Unexpected analysis population")
    for name, members in (("fixed", fixed), ("all_complete", both)):
        print(name, len(members), "pairs | S0 | v3b | v3b - S0")
        for k in (*METRICS, "entry_ms"):
            left = mean(measured[a][k] for a, _ in members)
            right = mean(measured[b][k] for _, b in members)
            print(f"  {k:14} {left:.7f} {right:.7f} {right - left:+.7f}")
    for slot in ("A", "B"):
        for goal in (2, 3):
            matches = [(a, b) for a, b in fixed if trials[a]["pair"].startswith(f"{slot}-{goal}-")]
            print(
                slot,
                goal,
                len(matches),
                "paired changes",
                {
                    k: round(mean(measured[b][k] - measured[a][k] for a, b in matches), 6)
                    for k in ("t10_ms", "late_mae_N", "overshoot_N")
                },
            )


def forecast(trials, samples, acts):
    """Cross-check masked target times against native forces and actual submission clocks."""
    lookup = {}
    valid = set()
    for n, t in trials.items():
        if t["window"] != "True":
            continue
        raw = samples[n]
        ts = [s[1] for s in raw]
        for x in acts[n]:
            tick = int(x["tick"])
            w = int(x["write_ns"])
            if w + 400 * MS <= END:
                valid.add((n, tick))
            for h in (50, 100, 200):
                target = w + h * MS
                idx = bisect.bisect_left(ts, target)
                if idx >= len(ts):
                    continue
                _, when, arr, left, right = raw[idx]
                if arr >= END or arr - target > 5 * MS:
                    continue
                start = bisect.bisect_left(ts, int(x["sample_ns"]))
                if any(ts[j] - ts[j - 1] > 15 * MS for j in range(start + 1, idx + 1)):
                    continue
                lookup[n, tick, h] = ((when - w) / MS, left - float(x["left_N"]), right - float(x["right_N"]))
    scores = defaultdict(list)
    for x in records("predictions.csv.gz"):
        n, tick, h = (int(x[k]) for k in ("number", "tick", "h"))
        latency, left, right = lookup.pop((n, tick, h))
        close(latency, x["actual_ms"], "Prediction delay")
        for side, true in (("left", left), ("right", right)):
            y = float(x["true_" + side])
            close(y, true, "Future change", 1e-6)
            scores[h, "constant"].append(abs(y))
            for method in ("full", "zero_input"):
                scores[h, method].append(abs(y - float(x[method + "_" + side])))
    require(not lookup, "Dropped valid force targets")
    for h in (50, 100, 200):
        print(
            "Force",
            h,
            "ms",
            len(scores[h, "full"]) // 2,
            "labels",
            {m: round(mean(scores[h, m]), 7) for m in ("full", "zero_input", "constant")},
        )
    mae = defaultdict(list)
    for x in records("returns.csv.gz"):
        valid.remove((int(x["number"]), int(x["tick"])))
        for k in ("V", "Q", "center"):
            mae[k].append(abs(float(x[k]) - float(x["observed_G"])))
    require(not valid and len(mae["V"]) == 5267, "Mismatched return windows")
    print("Local return errors", {k: round(mean(v), 7) for k, v in mae.items()})


def main():
    """Verify and print both screening populations and auxiliary predictions."""
    verify_sources()
    rows = list(records("trials.csv"))
    trials = {int(t["number"]): t for t in rows}
    require(len(rows) == len(trials) == len({x["uid_sha256"] for x in rows}) == 24, "Duplicate trial or UID")
    require(set(trials) == set(range(1, 25)), "Missing trial")
    expected = Counter(
        (slot, goal, model) for slot in "AB" for goal in (2.0, 3.0) for model in MODELS for _ in range(3)
    )
    require(
        Counter((x["slot"], float(x["goal"]), x["model"]) for x in rows) == expected, "Unbalanced schedule"
    )
    acts, forces, opens = map(grouped, ("actions", "forces", "unloads"))
    require(
        set(acts) == set(forces) == set(trials) and set(opens) == set(trials) - {1, 3},
        "Missing physical streams",
    )
    samples = {n: timed_samples(group) for n, group in forces.items()}
    measured = {}
    for n, t in trials.items():
        require(t["role"] == "screen" and t["sha256"] == EXPECTED[t["model"]], "Policy mismatch")
        require(t["disabled"] == t["closed"] == "True" and t["intervention"] == "False", "Closure")
        require(t["clips"] == t["override"] == "0", "Unexpected override")
        check_feedback(t, samples[n], acts[n])
        measured[n] = score(t, samples[n])
        require((t["auto_opened"] == "True") == (n in opens), "Open receipt")
        if n in opens:
            check_open(opens[n])
    for m in MODELS:
        a = [right for right in rows if right["model"] == m]
        print(
            m,
            "attempts",
            len(a),
            "force pass",
            sum(right["force_pass"] == "True" for right in a),
            "force pass + automatic return",
            sum(right["force_pass"] == right["auto_opened"] == "True" for right in a),
        )
    print(
        "Accepted",
        sum(map(len, acts.values())),
        "windows",
        sum(map(bool, measured.values())),
        "unloads",
        len(opens),
    )
    compare(trials, measured)
    forecast(trials, samples, acts)


if __name__ == "__main__":
    main()
