"""Check the stored 9R evidence and aggregate frozen trial-level data without picking test winners."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
STUDY = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
PHASES = ("single", "multi")
METHODS = ("R0", "R1", "R2", "R3", "R4")
SCALE = STUDY["plant"]["max_increment_deg"]


def read(path):
    """Read a UTF-8 trial table without converting blanks into zeroes."""
    with path.open(encoding="utf-8", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def write_json(filename, data):
    """Store a JSON evidence receipt in the run directory."""
    (ROOT / filename).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(filename, rows):
    """Store all supplied metric rows in their original order."""
    if rows:
        with (ROOT / filename).open("w", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(
                csv_file, fieldnames=list(dict.fromkeys(key for row in rows for key in row))
            )
            writer.writeheader()
            writer.writerows(rows)


def stats(rows):
    """Summarize trials with observed durations and full failure denominators."""

    def summary(key, fn=np.mean):
        values = [float(row[key]) for row in rows if row.get(key, "") != ""]
        return float(fn(values)) if values else None

    def count(key):
        return sum(row[key] == "True" for row in rows)

    n = len(rows)
    return {
        "n": n,
        "mae_N": summary("mae_N"),
        "mae_observed_N": summary("observed_mae_N"),
        "worst_overshoot_N": summary("max_overshoot_N", np.max),
        "worst_finger_N": max(summary("native_left_peak_N", np.max), summary("native_right_peak_N", np.max)),
        "build_median_s": summary("build_s", np.median),
        "build_observed_n": sum(bool(row["build_s"]) for row in rows),
        "recovery_median_s": summary("recovery_s", np.median),
        "recovery_observed_n": sum(bool(row["recovery_s"]) for row in rows),
        "recovery_durable_median_s": (
            float(np.median([float(row["recovery_s"]) for row in rows if row["durable_recovery"] == "True"]))
            if count("durable_recovery")
            else None
        ),
        "pulse_trials": sum(row["pulse"] != "0" for row in rows),
        "pre_stable": count("pre_stable"),
        "eligible_departures": count("eligible_departure"),
        "durable_returns": count("durable_recovery"),
        "post_pulse_mae_N": summary("pulse_mae_N"),
        "target_switch_mae_N": summary("switch_mae_N"),
        "switch_median_s": summary("switch_s", np.median),
        "in_band": summary("in_band"),
        "reversals": summary("reversals"),
        "total_variation_deg": summary("total_variation_deg"),
        "command_travel_deg": summary("travel_deg"),
        "failed": count("failed"),
        "failure_rate": count("failed") / n,
        "protection": count("protection"),
        "reward_sum": summary("reward_sum"),
    }


def group_metrics():
    """Summarize registered panels and pair each SAC trial with its matching BC."""
    details, aggregate, paired, pulse_directions = [], [], [], []
    for phase in PHASES:
        path = ROOT / phase / "frozen_trials.csv"
        if not path.is_file():
            continue
        rows = read(path)
        grouped, pooled = defaultdict(list), defaultdict(list)
        for row in rows:
            m, panel, step = row["method"], row["panel"], int(row["interactions"])
            grouped[m, panel, step, row["training_seed"]].append(row)
            pooled[m, panel, step].append(row)
        for (m, panel, step, seed), trials in grouped.items():
            keys = {"phase": phase, "panel": panel, "method": m, "interactions": step, "training_seed": seed}
            details.append(dict(**keys, **stats(trials)))
            if m not in ("R3", "R4"):
                continue
            bc = {r["case"]: r for r in grouped["R2", panel, 0, seed]}
            assert len(bc) == len(trials) == len({r["case"] for r in trials})
            for row in trials:
                baseline = bc[row["case"]]
                assert row["pulse"] == baseline["pulse"]
                paired.append(
                    dict(
                        **keys,
                        case=row["case"],
                        pulse=row["pulse"],
                        delta_mae_N=float(row["mae_N"]) - float(baseline["mae_N"]),
                        delta_pulse_mae_N=None
                        if not row["pulse_mae_N"]
                        else float(row["pulse_mae_N"]) - float(baseline["pulse_mae_N"]),
                        delta_in_band=float(row["in_band"]) - float(baseline["in_band"]),
                        delta_failure=int(row["failed"] == "True") - int(baseline["failed"] == "True"),
                    )
                )
        for (m, panel, step), trials in pooled.items():
            final = m in METHODS[:3] or step == STUDY["phases"][phase]["checkpoint_submissions"][-1]
            aggregate.append(
                dict(phase=phase, panel=panel, method=m, interactions=step, final=final, **stats(trials))
            )
            if final:
                for pulse in ("-1", "0", "1"):
                    subset = [r for r in trials if r["pulse"] == pulse]
                    pulse_directions.append(
                        dict(phase=phase, panel=panel, method=m, pulse=pulse, **stats(subset))
                    )
    write_csv("frozen_per_seed_summary.csv", details)
    write_csv("frozen_summary.csv", aggregate)
    write_csv("frozen_paired_to_bc.csv", paired)
    write_csv("frozen_by_disturbance.csv", pulse_directions)
    return aggregate, details


def replay_checks():
    """Verify every stored transition against its decision, receipt, and termination contract."""
    output = []
    for phase in PHASES:
        task = STUDY["phases"][phase]
        for seed in STUDY["seeds"]:
            for method in METHODS[-2:]:
                run = ROOT / phase / f"seed_{seed}" / method
                if not (run / "replay.npz").is_file():
                    continue
                with np.load(run / "replay.npz") as tape:
                    state, next_state = tape["state"], tape["next_state"]
                    stamps, flags, ep = tape["clocks_ns"], tape["flags"], tape["episode_tick"]
                    term, truncated, clipped = flags.T
                    start, receipt, end, following, raw, arrival = stamps.T
                    applied = tape["submitted_action_norm"][:, 0] * SCALE
                    proposal, goals = tape["proposed_deg"], tape["targets_N"]
                    reward, bootstrap = tape["reward"][:, 0], tape["bootstrap"][:, 0]
                    same_episode = ep[:-1, 0] == ep[1:, 0]
                    changed = (~term) & (goals[:, 0] != goals[:, 1])
                    valid_checks = {
                        "planned_interaction_count": len(applied) == task["checkpoint_submissions"][-1],
                        "decision_equals_reward_end": (following[~term] == end[~term]).all(),
                        "strict_receipt_order": (
                            (start < receipt) & (receipt < raw) & (raw < arrival) & (arrival <= end)
                        ).all(),
                        "continuing_period_20ms": ((end - start)[~term] == 20_000_000).all(),
                        "no_cross_reset_link": np.array_equal(
                            state[1:][same_episode], next_state[:-1][same_episode]
                        ),
                        "matching_target_switch": np.array_equal(
                            changed, (~term) & (ep[:, 1] == STUDY["switch_tick"] - 1)
                        ),
                        "goal_matches_current_and_successor_input": (
                            np.array_equal(state[:, 2] * 4, goals[:, 0])
                            and np.array_equal(next_state[~term, 2] * 4, goals[~term, 1])
                        ),
                        "terminal_and_truncation": ((bootstrap == (~term)) & ~(term & truncated)).all(),
                        "terminal_stops_at_available_raw": (
                            (following[term] == -1)
                            & (arrival[term] == end[term])
                            & (reward[term] == STUDY["reward"]["failure"])
                        ).all(),
                        "actual_action_in_support": (np.abs(applied) <= SCALE + 1e-6).all(),
                        "version_matches": tape["reward_version"].item() == STUDY["reward"]["version"],
                        "finite_states_rewards": np.isfinite(state).all()
                        and np.isfinite(next_state).all()
                        and np.isfinite(reward).all(),
                    }
                    if not all(valid_checks.values()):
                        raise ValueError(f"Unmet replay contract {run}: {valid_checks}")
                    last = int(ep[-1, 1])
                    output.append(
                        {
                            "phase": phase,
                            "method": method,
                            "seed": seed,
                            "rows": len(applied),
                            "terminal": int(term.sum()),
                            "nominal_horizon_truncated": int(truncated.sum()),
                            "budget_cut_mid_episode": bool(
                                last < STUDY["plant"]["ticks"] - 1 and not term[-1]
                            ),
                            "projection_flags": int(clipped.sum()),
                            "actual_projection_over_1e-6": int((np.abs(applied - proposal) > 1e-6).sum()),
                            "max_abs_submitted_minus_proposed_deg": float(np.abs(applied - proposal).max()),
                            "goal_switch_rows": int(changed.sum()),
                            "checks": {k: bool(v) for k, v in valid_checks.items()},
                        }
                    )
    write_json("replay_integrity.json", output)
    return output


def main():
    """Regenerate the comparison tables from the original trials and replay files."""
    receipts = replay_checks()
    table, _ = group_metrics()
    print(f"Replay evidence: {len(receipts)} runs, {sum(row['rows'] for row in receipts)} actual submissions")
    for row in table:
        if row["final"] and row["panel"] in (
            "single_frozen",
            "new_contact",
            "new_contact_and_force",
            "stress",
        ):
            print(
                row["phase"],
                row["panel"],
                row["method"],
                f"MAE={row['mae_N']:.4f}",
                f"failure={row['failed']}/{row['n']}",
                f"pulse_recovered={row['durable_returns']}/{row['eligible_departures']}",
            )


if __name__ == "__main__":
    main()
