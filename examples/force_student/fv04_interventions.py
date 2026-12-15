"""Post-hoc matched diagnostics. These transforms are never enabled in deployment or on the locked suite."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import ROOT, revision, save_json
from fv04_data import load_cache
from fv04_evaluate import checkpoint, record
from stage8_feedback_protocol import SETTINGS, scenarios

from lerobot.force_student.fv04 import METHODS, N_STATE, TARGET, features, load_policy


def action_basis(x, y, meta):
    """Can a memoryless function of the summary reconstruct the accepted Teacher increments?"""
    use = meta.split.eq("train").to_numpy()
    regular = use & (meta.tick_id.to_numpy() > 0)
    err = x[:, 9]
    diff = x[:, 13:15].mean(1)
    estimate = np.clip(
        36.0 * 0.02 * np.where(abs(err) > 0.03, err, 0) - 1.25 * diff,
        -SETTINGS.max_increment_deg,
        SETTINGS.max_increment_deg,
    )
    return {
        "rows": int(regular.sum()),
        "maximum_error_deg": float(abs(estimate[regular] - y[regular]).max()),
        "mae_deg": float(abs(estimate[regular] - y[regular]).mean()),
        "initial_mae_deg": float(abs(estimate[use & ~regular] - y[use & ~regular]).mean()),
    }


def matched(cases):
    groups = defaultdict(list)
    for i, c in enumerate(cases):
        groups[c.target_n, c.seed, c.pulse_sign].append(i)
    return np.array(list(groups.values()))


class Intervention:
    """Preserve the scenario and all action bounds. No true plant parameter enters a prediction."""

    def __init__(self, kind, bounds):
        self.kind = kind
        self.bounds = bounds
        self.changes = []
        self.differences = []

    def stats(self, rows):
        """Discard all queries belonging to already stopped instances of the vectorized plant."""
        valid = np.arange(len(self.changes))[:, None] < rows.accepted_steps.to_numpy()
        affected = valid & np.stack(self.changes)
        diff = np.stack(self.differences)
        return {
            "actual_decisions": int(valid.sum()),
            "interventions": int(affected.sum()),
            "changed_outputs": int((affected & (diff > 1e-5)).sum()),
            "action_abs_change_deg": float(diff[affected].mean()) if affected.any() else None,
        }

    def __call__(self, net, cases):
        groups = matched(cases)

        def propose(b):
            x = features(b)
            alt = x.copy()
            if self.kind == "bound_lead":
                alt[:, 3] = np.clip(alt[:, 3], *self.bounds)
            elif self.kind == "remove_lead":
                alt[:, 3] = 0.0
            elif self.kind == "no_previous_force":
                alt[:, 13:16] = 0.0
            elif self.kind == "reverse_bins":
                alt[:, N_STATE:] = x[:, N_STATE:].reshape(len(x), 8, 7)[:, ::-1].reshape(len(x), -1)
            elif self.kind == "matched_history":
                # Same target, disturbance and noise. Only change the eight ordered slots;
                # leave instantaneous and summary features untouched. Use a nearby measured state.
                z = x[groups, :4]
                scales = np.array([0.10, 0.10, 2.0, 0.30])
                distance = np.max(abs(z[:, :, None, :] - z[:, None, :, :]) / scales, axis=-1)
                diagonal = np.arange(groups.shape[1])
                distance[:, diagonal, diagonal] = np.inf
                ok = distance.min(-1) <= 1.0
                src = np.take_along_axis(groups, distance.argmin(-1), axis=1)
                alt[groups[ok], N_STATE:] = x[src[ok], N_STATE:]
            else:
                raise ValueError("Unknown perturbation")
            pred = net.predict(alt)
            diff = abs(pred - net.predict(x))
            self.changes.append((alt != x).any(1))
            self.differences.append(diff)
            return pred

        return propose


def gate_checks(base, methods, seeds, x):
    """Targets change at fixed physical inputs only for this offline structural diagnostic."""
    rows = []
    v = x.copy()
    v[:, [TARGET, TARGET + 1]] += 0.5
    with torch.inference_mode():
        for method in methods:
            for seed in seeds:
                path, _ = checkpoint(base, f"{method}_s{seed}", "best")
                model, _, _ = load_policy(path)
                if model.history is not None:
                    a = model.context(model.normalize(torch.from_numpy(x)))
                    b = model.context(model.normalize(torch.from_numpy(v)))
                    difference = float((a - b).abs().mean())
                    if (method == "GRU-Late") != (difference == 0.0):
                        raise ValueError("Target mixing ablation is inactive or leaks")
                else:
                    difference = None
                rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "n": len(x),
                        "mean_context_change": difference,
                        "action_response_deg": float(abs(model.predict(v) - model.predict(x)).mean()),
                    }
                )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    p.add_argument("--source", choices=["sim", "adaptive", "recovery", "family"], default="sim")
    p.add_argument("--experiment", default="shared")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument(
        "--kinds",
        nargs="+",
        default=["bound_lead", "remove_lead", "reverse_bins", "matched_history", "no_previous_force"],
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    base = args.root / args.experiment / args.source
    out = base / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    x, y, meta, receipt = load_cache(args.root / "data" / args.source)
    train = meta.split.eq("train").to_numpy()
    bounds = [float(x[train, 3].min()), float(x[train, 3].max())]
    info = {
        "version": revision(),
        "source": args.source,
        "bounds": bounds,
        "data": receipt["fingerprint"],
        "fixed_basis": action_basis(x, y, meta),
        "target_intervention": gate_checks(base, METHODS, args.seeds, x[~train]),
    }
    save_json(out / "input.json", info)
    for kind in args.kinds:
        summary = []
        for method in METHODS:
            if kind in ("reverse_bins", "matched_history") and method in ("MLP-Current", "MLP-Summary"):
                continue
            if kind == "no_previous_force" and method == "MLP-Current":
                continue
            for seed in args.seeds:
                diagnostic = Intervention(kind, bounds)
                rows = record(
                    args.root,
                    out / kind,
                    scenarios("evaluation"),
                    base,
                    method,
                    seed,
                    transform=diagnostic,
                    role="diagnostic_" + kind,
                )
                summary.append(
                    {
                        "method": method,
                        "seed": seed,
                        "kind": kind,
                        "mae_N": rows.mae_planned_penalized_N.mean(),
                        **diagnostic.stats(rows),
                        "trips": int(rows.protection.sum()),
                        "build": int(rows.pre_stable.sum()),
                        "recovered": int(rows.recovered.sum()),
                        "travel": rows.command_travel_deg.mean(),
                    }
                )
        pd.DataFrame(summary).to_csv(out / f"{kind}.csv", index=False)


if __name__ == "__main__":
    main()
