"""Measure trajectory fit, training exposure and replan effects on the existing B601 split."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from score_b601_arm_plan import AXES, fk, load_end_chain, orientation_error_deg, save_csv

ROOT = Path(__file__).resolve().parents[2]


def array_table(root):
    tab = pq.read_table(next((root / "data").rglob("*.parquet")), columns=["action", "observation.state"])
    return [np.array(tab[k].to_pylist())[:, :6] for k in tab.column_names]


def strong_window(actions, frame):
    a = actions[frame : frame + 50, :3]
    return len(a) == 50 and np.quantile(np.abs(a - a[0]), 0.9, axis=0).max() >= 3.0


def training_coverage(annotations, corpus, stage3, out):
    with (stage3 / "arm/all_history_rel/draws.csv").open() as f:
        draws = Counter((row["uid"], int(row["frame"])) for row in csv.DictReader(f))
    rows = []
    for note in annotations:
        if note["split"] != "train":
            continue
        uid = note["run_uid"]
        targets, _ = array_table(corpus / note["root"])
        contact, air, air_end, release = [
            int(note[k])
            for k in ("teacher_hold_on", "air_start", "air_stop_exclusive", "teacher_effective_open")
        ]
        groups = [
            ("approach", [0, contact]),
            ("contact_to_air", [contact, air]),
            ("confirmed_air", [air, air_end]),
            ("air_to_release", [air_end, release]),
            ("after_release", [release, len(targets)]),
        ]
        for phase, (start, end) in groups:
            full = list(range(start, end))
            chosen = [i for i in full if (uid, i) in draws]
            all_high = [i for i in full if strong_window(targets, i)]
            high = set(all_high).intersection(chosen)
            rows.append(
                {
                    "uid": uid,
                    "phase_proxy": phase,
                    "start": start,
                    "stop": end,
                    "source_frames": len(full),
                    "distinct_drawn": len(chosen),
                    "draws": sum(draws[uid, i] for i in chosen),
                    "high_motion_source_frames": len(all_high),
                    "distinct_high_drawn": len(high),
                    "high_draws": sum(draws[uid, i] for i in high),
                    "complete_drawn_inside_phase": sum(i + 50 <= end for i in chosen),
                }
            )
    save_csv(out / "training_phase_coverage.csv", rows)
    return rows


def metrics(truth, q, anchors, first, chain, indices, fixed):
    gt = truth[indices]
    a = q[indices]
    goal, rotation = fk(gt, chain)
    xyz, other_rotation = fk(a, chain)
    delta = a - first[indices]
    true_shape = gt - truth[anchors[indices]]
    command = gt - fixed[indices]
    move = np.abs(true_shape) > 0.5
    mae = np.abs(a - gt)

    def ratio(a, b):
        return float(a / b) if b else None

    pos = np.linalg.norm(xyz - goal, axis=1) * 1000
    rot = orientation_error_deg(other_rotation, rotation)
    summary = {
        "frames": len(gt),
        "mae_deg": float(mae.mean()),
        "fk_mean_mm": float(pos.mean()),
        "fk_p95_mm": float(np.quantile(pos, 0.95)),
        "orientation_mean_deg": float(rot.mean()),
        "orientation_p95_deg": float(np.quantile(rot, 0.95)),
        "within_direction": ratio(((np.sign(delta) == np.sign(true_shape)) & move).sum(), move.sum()),
        "mean_plan_age_slots": float(np.mean(indices - anchors[indices])),
    }
    axes = []
    for j, name in enumerate(AXES):
        active = move[:, j]
        source = np.abs(command[:, j]) > 0.5
        axes.append(
            {
                "axis": name,
                "mae_deg": mae[:, j].mean(),
                "within_direction": ratio(
                    ((np.sign(delta[:, j]) == np.sign(true_shape[:, j])) & active).sum(), active.sum()
                ),
                "active_slots": int(active.sum()),
                "amplitude": ratio(np.abs(delta[:, j]).sum(), np.abs(true_shape[:, j]).sum()),
                "source_direction": ratio(
                    ((np.sign(a[:, j] - fixed[indices, j]) == np.sign(command[:, j])) & source).sum(),
                    source.sum(),
                ),
            }
        )
    return summary, axes


def score(args):
    stage3 = ROOT / "outputs/b601_algorithm_stage3"
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    annotations_dir = args.runs / "pi0-b601-history-learning-20261201"
    with (annotations_dir / "annotations.csv").open(encoding="utf-8-sig") as f:
        annotations = list(csv.DictReader(f))
    coverage = training_coverage(annotations, args.corpus, stage3, out)
    phases = json.loads(
        (args.runs / "b601-offline-batch1-20261201/arm/phase_protocol.json").read_text(encoding="utf-8")
    )
    async_origins = json.loads((stage3 / "async/origins.json").read_text())
    chain = load_end_chain(stage3 / "arm/B601-DM.urdf")
    stages, axrows, boundaries = [], [], []
    for note in annotations:
        if note["split"] != "held_out":
            continue
        uid = note["run"]
        gt, state = array_table(args.corpus / note["root"])
        n = len(gt)
        region = phases[uid]["windows"].copy()
        region["placement"] = region.pop("descent") or phases[uid]["supplement"]["placement_adjust"]
        for variant, steps in [
            ("frozen_v100", 10),
            ("all_expert_abs", 2),
            ("all_history_rel", 2),
            ("all_history_rel", 10),
            ("all_history_rel_shape", 2),
            ("hold_source", 2),
        ]:
            model = "all_history_rel" if variant == "hold_source" else variant
            with np.load(stage3 / "arm" / model / f"held_{uid}.npz") as z:
                frame_axis = np.arange(n)
                grids = {
                    "grid50": np.arange(0, n, 50),
                    "dense_zero_latency": np.unique(np.r_[np.arange(0, n, 50), async_origins[uid]["2"]]),
                }
                for strategy, sources in grids.items():
                    origin = sources[np.searchsorted(sources, frame_axis, side="right") - 1]
                    loc = np.searchsorted(z["frame"], origin)
                    np.testing.assert_array_equal(z["frame"][loc], origin)
                    anchor = state[origin]
                    pred = z[f"pred_{steps}"][loc, frame_axis - origin, :6]
                    first = z[f"pred_{steps}"][loc, 0, :6]
                    if variant == "hold_source":
                        pred, first = anchor, anchor
                    for name, (start, stop) in region.items():
                        idx = np.arange(start, stop)
                        base = {
                            "uid": uid,
                            "model": variant,
                            "denoise": steps,
                            "strategy": strategy,
                            "phase": name,
                            "placement_interpretation": (
                                "visible_descent" if uid.startswith("7816") else "alignment_occluded_support"
                            )
                            if name == "placement"
                            else "",
                        }
                        stat, axes = metrics(gt, pred, origin, first, chain, idx, anchor)
                        stages.append({**base, **stat})
                        axrows.extend({**base, **axis} for axis in axes)
                        changes = idx[(idx > 0) & np.isin(idx, sources)]
                        if len(changes):
                            jump = pred[changes] - pred[changes - 1]
                            true = gt[changes] - gt[changes - 1]
                            boundaries.append(
                                {
                                    **base,
                                    "switches": len(changes),
                                    "worst_switch_axis_deg": float(np.abs(jump).max()),
                                    "worst_excess_step_deg": float(np.abs(jump - true).max()),
                                }
                            )
    save_csv(out / "phases.csv", stages)
    save_csv(out / "phase_axes.csv", axrows)
    save_csv(out / "phase_switches.csv", boundaries)
    summary = {}
    for phase in {r["phase_proxy"] for r in coverage}:
        rs = [r for r in coverage if r["phase_proxy"] == phase]
        summary[phase] = {
            k: sum(r[k] for r in rs)
            for k in (
                "source_frames",
                "distinct_drawn",
                "draws",
                "high_motion_source_frames",
                "distinct_high_drawn",
                "high_draws",
                "complete_drawn_inside_phase",
            )
        }
    (out / "training_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=Path.home() / "work/force-vla/runs")
    cli.add_argument("--corpus", type=Path, default=Path.home() / "work/force-vla/data/b601_demos")
    cli.add_argument("--output", type=Path, default=ROOT / "outputs/b601_system_stage4/arm")
    score(cli.parse_args())
