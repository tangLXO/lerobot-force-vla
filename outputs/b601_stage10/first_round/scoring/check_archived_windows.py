"""Compare the eight archived per-reset summaries to fixed windows on their existing aligned arrays."""

import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[3] / "force_rl/matched_repeat_20261110_01"


def digest(path):
    """Identify a published input by its exact bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixed_window(native, start):
    """Apply the archived zero-order native-force integration inside the specified endpoints."""
    selected = (native["raw_t"] >= start) & (native["raw_t"] <= 45)
    t = native["raw_t"][selected]
    dt = np.diff(t, append=t[-1])
    duration = np.where(native["raw_valid"][selected] & (dt <= 0.025), dt, 0.0)
    return float(np.average(abs(native["raw_mean"][selected] - 1), weights=duration))


def main():
    """Check rounded regression anchors and retain the disqualified third pair."""
    reference = ROOT / "partial_summary.json"
    archived = json.loads(reference.read_bytes())
    runs = {}
    for run in archived["runs"]:
        runs[run["run_id"]] = []
        for step in run["ones"]:
            path = ROOT / "source_data" / f"{step['run_id']}_1_{step['repeat']}.npz"
            with np.load(path, allow_pickle=False) as native:
                record = {
                    "path": str(path.relative_to(ROOT)),
                    "sha256": digest(path),
                    "full_mae_n": fixed_window(native, 0),
                    "tail_mae_n": fixed_window(native, 40),
                }
            runs[run["run_id"]].append(record)
    pairs = []
    for pair in archived["paired_differences"]:
        members = [r for r in archived["runs"] if r["pair"] == pair["pair"]]
        sac, ip = [
            next(r["run_id"] for r in members if r["controller"] == name) for name in ("balanced_B", "I-P")
        ]
        result = {
            "pair": pair["pair"],
            "sac": sac,
            "ip": ip,
            "eligible": pair["all_initial_gates"],
            "archived_delta_full_n": pair["delta_mean_1N_mae_B_minus_IP_N"],
        }
        for name in ("full_mae_n", "tail_mae_n"):
            result["fixed_delta_" + name] = mean(r[name] for r in runs[sac]) - mean(r[name] for r in runs[ip])
        pairs.append(result)
    approximate = {1: -0.0148, 2: 0.0084, 4: 0.0146}
    for result in pairs:
        number = result["pair"]
        if result["eligible"] != (number in approximate):
            raise ValueError(f"Recorded gate eligibility changed for pair {number}")
        if number in approximate:
            anchor = approximate[number]
            if abs(result["archived_delta_full_n"] - anchor) > 0.00005:
                raise ValueError(f"Archived regression anchor changed for pair {number}")
            result["rounded_archived_anchor_n"] = anchor
            result["fixed_minus_archived_n"] = (
                result["fixed_delta_full_mae_n"] - result["archived_delta_full_n"]
            )
            if abs(result["fixed_minus_archived_n"]) > 0.0001:
                raise ValueError(f"Strict-window difference exceeded 0.0001 N for pair {number}")
    return {"source": str(reference), "summary_sha256": digest(reference), "runs": runs, "pairs": pairs}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, ensure_ascii=False, allow_nan=False))
