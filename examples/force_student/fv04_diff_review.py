"""How much of the action fit comes from the last decision? Read saved D evidence only."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_action_queries import perturbations
from fv04_bench import revision, save_json
from fv04_crossed import BASE, SEEDS, SOURCE
from fv04_ip_diagnosis import trace_inputs
from fv04_regrasp_report import emit
from fv04_report import training
from fv04_train import action_metrics

from lerobot.force_student.fv04 import ABLATIONS, METHODS, load_policy
from lerobot.force_student.pilot_data import sha256_file

OLD = METHODS[:3]
MLP = OLD + ABLATIONS
MODES = ("actual", "balanced")
EPOCHS = ("budget", "best", "last")
PAIRS = [
    ("MLP-Delta", "MLP-Summary"),
    ("MLP-NoDiff", "MLP-Summary"),
    ("MLP-HistoryNoDiff", "MLP-History"),
    ("MLP-HistoryNoDiff", "MLP-NoDiff"),
    ("MLP-History", "MLP-Summary"),
]
RUN = "039d6dba11e571d18d7997accac56a511a270a60"


def combined(folder, out, file):
    a = pd.read_csv(folder / file)
    b = pd.read_csv(out / file)
    joined = pd.concat([a[a.method.isin(OLD)], b[b.method.isin(ABLATIONS)]], ignore_index=True)
    joined["sampling"] = joined.group.str.split("/").str[0].str.replace("diff_", "")
    if set(joined.sampling) != set(MODES):
        raise ValueError("Sampling identity")
    return joined


def verify_matched(root, data, out):
    tasks = [("diff_" + mode, SOURCE, ABLATIONS, SEEDS) for mode in MODES]
    runs = training(data, out, {"sources": {SOURCE: BASE}, "policies": []}, tasks, demonstrations=True)
    if len(runs) != 30 or not runs.fit_commits.eq(RUN).all() or not runs.reload_commit.eq(RUN).all():
        raise ValueError("Missing scheduled runs")
    home = root / "real-fits"
    curves = combined(home, out, "learning.csv")
    roster = combined(home, out, "runs.csv")
    inputs = combined(home, out, "actions.csv")
    if (
        len(roster) != 60
        or not roster.data_sha256.eq(BASE).all()
        or not roster.budget_updates.eq(1700).all()
        or roster.groupby("train_seed").initial_sha256.nunique().max() != 1
        or curves.groupby(["train_seed", "sampling", "epoch"]).order_sha256.nunique().max() != 1
        or not roster.filter(regex="_max_reload_deg$").eq(0).all().all()
    ):
        raise ValueError("Pair, order or reload discrepancy")
    prior = pd.read_csv(root / "d-mlp-all/models.csv").set_index(["model", "seed"])
    compared = []
    for r in roster[roster.sampling.eq("actual")].itertuples():
        early = root / "teacher-mlp-ablation" / f"s{r.train_seed}" / (r.method + ".pt")
        now = data / r.root / "budget.pt"
        sig = prior.loc[(r.method, r.train_seed), "sha256"]
        if sha256_file(early) != sig or sha256_file(now) != r.budget_sha256:
            raise ValueError("Unexpected budget version")
        before = torch.load(early, map_location="cpu", weights_only=True)
        model = torch.load(now, map_location="cpu", weights_only=True)
        if not before["fit_only"] or before["config"] != model["run"]["config"]:
            raise ValueError("Different configuration")

        def equal(v, u):
            return set(v) == set(u) and all(torch.equal(v[k], u[k]) for k in v)

        if (
            not equal(before["model"], model["model"])
            or not torch.equal(before["shuffle_rng"], model["shuffle_rng"])
            or not torch.equal(before["torch_rng"], model["torch_rng"])
            or set(before["optimizer"]["state"]) != set(model["optimizer"]["state"])
            or not all(
                equal(s, model["optimizer"]["state"][i]) for i, s in before["optimizer"]["state"].items()
            )
        ):
            raise ValueError("Ablation result not reproduced")
        compared.append(
            {
                "method": r.method,
                "seed": r.train_seed,
                "prior": sig,
                "retrained": r.budget_sha256,
                "equal_tensors": len(model["model"]),
                "equal_optimizer_states": len(model["optimizer"]["state"]),
                "equal_rng": True,
            }
        )
    emit(pd.DataFrame(compared), out / "same_budget.csv")
    return roster, inputs


def statistics(inputs, out):
    # All eligible decisions are counted once for the sign statistic. Grasp MAE is separately equal-weighted.
    keys = ["sampling", "method", "train_seed", "predictor", "phase"]
    primary = (
        inputs[inputs.uid.ne("ALL")]
        .groupby(keys, as_index=False)
        .agg(mae=("mae_deg", "mean"), visits=("uid", "nunique"), worst_grasp=("mae_deg", "max"))
    )
    overall = inputs[inputs.uid.eq("ALL")][
        keys + ["sign_above001", "rows", "above001", "mae_deg", "pred_abs_deg", "label_abs_deg"]
    ]
    v = primary.merge(overall, on=keys, validate="one_to_one")
    if len(v) != 60 * 3 * 3 or not v.visits.eq(5).all():
        raise ValueError("Missing development stage")
    emit(v, out / "per_seed.csv")
    summary = v.groupby(["sampling", "method", "predictor", "phase"], as_index=False).agg(
        mae=("mae", "mean"),
        minimum=("mae", "min"),
        maximum=("mae", "max"),
        sign_above001=("sign_above001", "mean"),
        signed_count=("above001", "first"),
        rows=("rows", "first"),
        pooled_mae=("mae_deg", "mean"),
        pred_abs_deg=("pred_abs_deg", "mean"),
        label_abs_deg=("label_abs_deg", "mean"),
    )
    emit(summary, out / "performance.csv")
    paired = []
    for table, extra in (
        (v.assign(uid="equal_grasps"), ["uid"]),
        (inputs[inputs.uid.ne("ALL")].rename(columns={"mae_deg": "mae"}), ["uid"]),
    ):
        p = table.pivot(index=[k for k in keys if k != "method"] + extra, columns="method", values="mae")
        for a, b in PAIRS:
            paired.append((p[a] - p[b]).rename("difference").reset_index().assign(contrast=a + " minus " + b))
    diff = pd.concat(paired, ignore_index=True)
    emit(diff, out / "differences.csv")
    avg = diff.groupby(["sampling", "predictor", "phase", "uid", "contrast"], as_index=False).agg(
        delta=("difference", "mean"),
        minimum=("difference", "min"),
        maximum=("difference", "max"),
        negative=("difference", lambda v: int(v.lt(0).sum())),
        seeds=("train_seed", "nunique"),
    )
    if not avg.seeds.eq(5).all():
        raise ValueError("Unpaired weights")
    emit(avg, out / "paired.csv")
    print(
        summary.query("predictor=='best' and phase=='ALL'").pivot(
            index="method", columns="sampling", values="mae"
        )
    )


def queries(roster, root, data, out):
    x, t, sources = trace_inputs(root, root / "reconcile-v2/pair2", True)
    active = t.source.eq("D").to_numpy()
    t = t.loc[active].reset_index(drop=True)
    x = x[active]
    if len(t) != 3123 or set(t[~t.eligible].station) != {"D03", "D20"}:
        raise ValueError("Unexpected observations")
    prev = perturbations(x)
    signals = t.delta_deg.to_numpy()
    corrections = []
    details = []
    for r in roster.itertuples():
        for var in EPOCHS:
            path = data / r.root / (var + ".pt")
            if sha256_file(path) != getattr(r, var + "_sha256"):
                raise ValueError("Changed checkpoint")
            net, _, origin = load_policy(path)
            if net.method != r.method or origin["fingerprint"] != BASE:
                raise ValueError("Unrelated policy")
            out_signal = net.predict(x)
            key = {"sampling": r.sampling, "method": r.method, "train_seed": r.train_seed, "predictor": var}
            if var == "best":
                contrasts = {k: net.predict(inputs) - out_signal for k, inputs in prev.items()}
                np.testing.assert_array_equal(contrasts["coordinate_plus_one"], 0)
                if "History" not in r.method:
                    np.testing.assert_array_equal(contrasts["ordered_reversed"], 0)
                if r.method in ("MLP-Current", "MLP-NoDiff", "MLP-HistoryNoDiff"):
                    np.testing.assert_array_equal(contrasts["previous_force_hidden"], 0)
                for (split, valid), idx in t.groupby(["split", "eligible"]).indices.items():
                    details.append(
                        {
                            **key,
                            "split": split,
                            "qualified": valid,
                            **action_metrics(signals[idx], out_signal[idx]),
                            **{name: float(np.abs(v[idx]).mean()) for name, v in contrasts.items()},
                        }
                    )
            for station in ("D03", "D20"):
                include = np.flatnonzero(t.station.eq(station))
                pos = include[signals[include].argmax()]
                if signals[pos] < 6 or len(include) != 149:
                    raise ValueError("Changed excursion")
                row = t.iloc[pos]
                corrections.append(
                    {
                        **key,
                        "station": station,
                        "tick": row.tick,
                        "reference": signals[pos],
                        "predicted": out_signal[pos],
                        "error": abs(signals[pos] - out_signal[pos]),
                        "mae": abs(signals[include] - out_signal[include]).mean(),
                    }
                )
    emit(pd.DataFrame(details), out / "dependencies.csv")
    z = pd.DataFrame(corrections)
    emit(z, out / "corrections.csv")
    grouped = z.groupby(["sampling", "method", "predictor", "station"], as_index=False).agg(
        reference=("reference", "first"),
        mean=("predicted", "mean"),
        min_pred=("predicted", "min"),
        max_pred=("predicted", "max"),
        abs_error=("error", "mean"),
        whole_record_mae=("mae", "mean"),
    )
    emit(grouped, out / "pulses.csv")
    return len(sources)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=False)
    data = a.root / "teacher-through-D20"
    roster, actions = verify_matched(a.root, data, a.out)
    statistics(actions, a.out)
    n = queries(roster, a.root, data, a.out)
    runs = roster[roster.method.isin(ABLATIONS)]
    save_json(
        a.out / "verification.json",
        {
            "registered_and_fitted": RUN,
            "analysis": revision(),
            "source": BASE,
            "new_fits": len(runs),
            "updates": int(runs.last_updates.sum()),
            "new_checkpoints": len(runs) * 3,
            "old_comparators": len(roster) - len(runs),
            "max_reload_deg": float(runs.filter(regex="_max_reload_deg$").max().max()),
            "registered_raw_sources": n,
            "used_for_action_queries": "D-only, 3123 accepted submissions",
            "sha256": {p.name: sha256_file(p) for p in sorted(a.out.glob("*.csv"))},
        },
    )


if __name__ == "__main__":
    main()
