"""Count exact exposures of frozen diagnostic starts from completed optimizer traces."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from score_study import FROZEN_SHA, PAIR, digest, write_csv


def recover_trace(directory, update):
    """Read only the segments referenced by the completed gates, including their resume boundaries."""
    records = []
    hashes = {}
    for stop in (50, 300, 500):
        if stop > update:
            break
        gate_path = directory / f"gate_{stop}.json"
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        assert (
            gate["passed"]
            and gate["step"] == gate["real_updates"] == stop
            and gate["samples_seen"] == 2 * stop
        )
        trace = directory / Path(gate["trace"]).name
        hashes[trace.name] = digest(trace)
        with trace.open(encoding="utf-8") as f:
            segment = [json.loads(line) for line in f if line.strip()]
        assert [r["step"] for r in segment] == list(range(len(records) + 1, stop + 1))
        assert all(len(r["windows"]) == 2 for r in segment)
        records.extend(segment)
    assert len(records) == update
    return records, hashes


def main(args):
    """Pair the observed optimization sequence with the 64 preselected source windows."""
    protocol_path = PAIR / "protocol.json"
    assert digest(protocol_path) == FROZEN_SHA
    prot = json.loads(protocol_path.read_text(encoding="utf-8"))
    train = {
        uid: values for uid, values in prot["starts_by_run"].items() if uid not in prot["held_out_run_uids"]
    }
    details = []
    audits = {}
    matched = {}
    for updates in args.updates:
        sequences = {}
        for arm in ("A6", "A7"):
            records, hashes = recover_trace(args.training / arm / "paired_receipts", updates)
            seen = defaultdict(Counter)
            seq = []
            for row in records:
                for uid, frame in row["windows"]:
                    assert uid in train
                    seen[uid][int(frame)] += 1
                    seq.append((uid, int(frame)))
            sequences[arm] = seq
            hit, overlap = 0, 0
            for uid, candidates in train.items():
                drawn = np.array(list(seen[uid]), dtype=int)
                assert len(drawn) > 0
                for frame in candidates:
                    nearest = int(np.abs(drawn - frame).min())
                    exact = seen[uid][frame]
                    hit += int(exact > 0)
                    overlap += int(0 < nearest < 50)
                    details.append(
                        {
                            "condition": arm,
                            "updates": updates,
                            "uid": uid,
                            "frame": frame,
                            "exact_origin_draws": exact,
                            "nearest_train_origin_distance_frames": nearest,
                            "max_overlapping_target_slots": max(0, 50 - nearest),
                        }
                    )
            audits[f"{arm}_{updates}"] = {
                "total_draws": len(seq),
                "unique_drawn_starts": len(set(seq)),
                "diagnostic_origins": 64,
                "exact_seen": hit,
                "same_run_other_start": 64 - hit,
                "not_exact_but_overlapping_neighbor": overlap,
                "no_target_slot_overlap": 64 - hit - overlap,
                "trace_sha256": hashes,
            }
        assert sequences["A6"] == sequences["A7"]
        matched[str(updates)] = True
    result = {"protocol_sha256": FROZEN_SHA, "same_batch_order": matched, "groups": audits}
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "training_origin_exposure.csv", details)
    (args.output / "training_exposure.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    score_path = args.output / "training_origin_metrics.csv"
    if score_path.is_file():
        lookup = {(r["condition"], r["updates"], r["uid"], r["frame"]): r for r in details}
        summary = defaultdict(list)
        with score_path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["condition"] not in ("A6", "A7") or int(row["updates"]) not in args.updates:
                    continue
                entry = lookup[row["condition"], int(row["updates"]), row["uid"], int(row["frame"])]
                key = (
                    row["condition"],
                    int(row["updates"]),
                    int(row["denoise"]),
                    bool(entry["exact_origin_draws"]),
                )
                summary[key].append((row["uid"], float(row["six_mae_deg"])))
        summaries = []
        for (arm, step, denoise, seen), pairs in sorted(summary.items()):
            by_run = defaultdict(list)
            for uid, val in pairs:
                by_run[uid].append(val)
            summaries.append(
                {
                    "condition": arm,
                    "updates": step,
                    "denoise": denoise,
                    "exact_seen": seen,
                    "origins": len(pairs),
                    "runs": len(by_run),
                    "mean_origin_mae_deg": float(np.mean([x for _, x in pairs])),
                    "equal_represented_run_mean_mae_deg": float(
                        np.mean([np.mean(v) for v in by_run.values()])
                    ),
                }
            )
        write_csv(args.output / "training_exposure_scores.csv", summaries)
    print(
        {
            key: (row["exact_seen"], row["same_run_other_start"], row["not_exact_but_overlapping_neighbor"])
            for key, row in audits.items()
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=PAIR / "training")
    parser.add_argument("--output", type=Path, default=PAIR / "score/results")
    parser.add_argument("--updates", nargs="+", type=int, choices=(300, 500), default=[300, 500])
    main(parser.parse_args())
