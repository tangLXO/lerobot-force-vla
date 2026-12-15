"""Reconcile frozen FV04 evidence and export small paired analysis tables, without running any policies."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import CFG, ROOT, TASK, revision, save_json
from fv04_data import load_cache
from fv04_locked import PLAN, SEEDS, model_digest
from stage8_feedback_protocol import SETTINGS

from lerobot.force_student.fv04 import METHODS, NORMALIZATION, load_policy
from lerobot.force_student.fv04_scoring import Window, score_attempt
from lerobot.force_student.pilot_data import sha256_file

MAE = "mae_planned_penalized_N"
KEYS = ["case", "profile", "family", "contact", "target_N", "force_set", "pulse", "seed"]
KEY_RUN = ["suite", "group", "variant", "method"]
EXPERIMENTS = (
    list(PLAN)
    + [
        ("main", "pilot", METHODS, (42,)),
        ("shared", "pilot", METHODS[2:], (42,)),
        ("shared", "workspace", METHODS, SEEDS),
        ("shared", "archive", METHODS, SEEDS),
    ]
    + [("relative", s, METHODS, SEEDS) for s in ("sim", "workspace", "archive")]
)
BASE = "classics/none"
PRIMARY = "main/sim"
PUBLIC = "public"
LOCKED = "sealed"
MSTAT = [
    "early_planned_N",
    MAE,
    "hold_planned_N",
    "in_band_fraction_planned",
    "command_travel_deg",
    "command_reversals",
    "max_overshoot_N",
    "pre_stable",
    "protection",
]
PRIMARY_COMPARISONS = [
    ("MLP-History", "MLP-Summary"),
    ("GRU-Late", "GRU-Early"),
    ("MLP-Summary", "adaptive"),
    ("MLP-Summary", "MLP-Current"),
    ("GRU-Late", "MLP-History"),
    ("MLP-Summary", "fixed"),
    ("adaptive", "fixed"),
    ("GRU-Late", "adaptive"),
    ("GRU-Early", "adaptive"),
]


def read(path):
    return json.loads(path.read_bytes())


def csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = frame.copy()
    for col in frame.columns:
        if isinstance(col, str) and col.endswith("_ns") and pd.api.types.is_numeric_dtype(frame[col]):
            frame[col] = frame[col].astype("Int64")
    frame.to_csv(path, index=False, lineterminator="\n", float_format="%.15g")


def verify_pin(root):
    """Use the actual recorded A, allowing unrelated later additions to the working branch."""
    release = read(TASK / "RELEASE.json")
    ledger = root / "sealed"
    run = read(ledger / "opened.json")
    done = read(ledger / "done.json")
    commit = run["commit"]

    def frozen_file(name):
        return subprocess.check_output(["git", "show", f"{commit}:{name}"], cwd=ROOT, env=os.environ.copy())

    if (
        release != read(ledger / "release.json")
        or json.loads(frozen_file("research/tasks/FV-04-TRAIN-EVAL/RELEASE.json")) != release
        or done["registered"] != sha256_file(ledger / "release.json")
        or run["release_sha256"] != done["registered"]
        or sha256_file(ledger / "suite.json") != release["expanded_sha256"]
        or len(done["results"]) != 111
        or len(release["policies"]) != 111
    ):
        raise ValueError("Mismatched sealed manifests")
    for name, digest in release["files_sha256_lf"].items():
        if hashlib.sha256(frozen_file(name).replace(b"\r\n", b"\n")).hexdigest() != digest:
            raise ValueError("Code changed at freeze: " + name)
    for name, digest in release["classics"]["sha256"].items():
        if sha256_file(root / name) != digest:
            raise ValueError("Changed classic calibration or tuning")
    for item, ref in zip(release["policies"], done["results"], strict=True):
        name = item["method"] if item["seed"] is None else f"{item['method']}_s{item['seed']}"
        base = ledger / "results" / item["experiment"] / item["source"]
        path = base / (name + ".json")
        receipt = read(path)
        if (
            ref["receipt"] != path.relative_to(root).as_posix()
            or sha256_file(path) != ref["sha256"]
            or receipt["policy_sha256"] != item["origin"]
            or receipt["revision"] != commit
            or receipt["n"] != 960
            or receipt["role"] != release["session_id"]
        ):
            raise ValueError("Unregistered comparison " + str(path))
    return release


def training(root, out, release, extra=(), *, demonstrations=False):
    runs, curves, offline, diagnostic, source_coverage = [], [], [], [], []
    baselines = {}
    roster = {d["origin"]: d for d in release["policies"] if d["seed"] is not None}
    recorded_sources = {}
    stationary = "supported_teacher_25"
    if demonstrations:
        if release["policies"] or not extra or any(source != stationary for _, source, _, _ in extra):
            raise ValueError("Separate the existing ledger from the new stationary series")
        tasks = list(extra)
    else:
        tasks = EXPERIMENTS + list(extra)
    for exp, source, methods, seeds in tasks:
        home = root / "aligned_clock" if exp == "aligned" else root
        data_key = ("aligned_clock/" if exp == "aligned" else "") + source
        x, _, labels, receipt = load_cache(home / "data" / source)
        selected = labels.split.eq("dev").to_numpy()
        if data_key not in recorded_sources:
            counts = pd.read_csv(home / "data" / source / "coverage.csv")
            recorded_sources[data_key] = receipt["fingerprint"]
            source_coverage.append(
                counts.assign(source=data_key, code=receipt["code"], fingerprint=receipt["fingerprint"])
            )
        if source in release["sources"] and receipt["fingerprint"] != release["sources"][source]:
            raise ValueError("Training cache not frozen")
        for method in methods:
            for seed in seeds:
                folder = home / exp / source / f"{method}_s{seed}"
                s = read(folder / "summary.json")
                run = read(folder / "run.json")
                reload = read(folder / "reload.json")
                curve = read(folder / "curve.json")
                params = run["config"]
                key = {"group": f"{exp}/{source}", "method": method, "train_seed": seed}
                exposures = math.ceil(s["training_rows"] / params["batch"])
                if (
                    s["fingerprint"] != receipt["fingerprint"]
                    or s["method"] != method
                    or s["seed"] != seed
                    or s["source"] != source
                    or s["training_rows"] != (~selected).sum()
                    or s["dev_rows"] != selected.sum()
                    or s["stop"] != "plateau_after_reduction"
                    or s["last"]["epoch"] < s["reduced_at"] + 25
                    or set(run["training_uids"]) & set(run["dev_uids"])
                    or s["last"]["epoch"] * exposures != s["last"]["updates"]
                    or min(c["change_l2"] for c in curve) <= 0
                    or any(c["updates"] != exposures * c["epoch"] for c in curve)
                    or s["best"]["key"] != min(c["key"] for c in curve)
                ):
                    raise ValueError("Inconsistent run " + str(folder))
                row = {
                    **key,
                    "training_rows": s["training_rows"],
                    "dev_rows": s["dev_rows"],
                    "training_grasps": len(run["training_uids"]),
                    "dev_grasps": len(run["dev_uids"]),
                    "parameters": s["parameters"],
                    "normalization": params.get("normalization", NORMALIZATION),
                    "sampler": params["sampling"],
                    "batch": params["batch"],
                    "lr": params["lr"],
                    "wd": params["wd"],
                    "reduced_epoch": s["reduced_at"],
                    "stop": s["stop"],
                    "training_seconds": s["seconds"],
                    "fit_commits": "|".join(s["versions"]),
                    "reload_commit": reload["reload_version"],
                    "data_sha256": s["fingerprint"],
                    "initial_sha256": s["initial_sha256"],
                    "engine_sha256": run["engine"],
                    "root": folder.relative_to(root).as_posix(),
                    "curve_sha256": sha256_file(folder / "curve.json"),
                    "device": run["device"],
                    "torch": run["torch"],
                    "python": run["python"],
                }
                for variant in ("best", "last", "budget"):
                    path = folder / (variant + ".pt")
                    snap = s[variant]
                    proof = reload["checkpoints"][variant]
                    net, _, origin = load_policy(path)
                    # Count structural zeros separately. AdamW may still move a masked column via decay.
                    dense = sum(p.numel() for p in net.parameters() if p.requires_grad)
                    if dense != s["parameters"]:
                        raise ValueError("Unexpected policy parameter count")
                    masked = int((net.gate == 0).sum()) * net.action[0].out_features
                    if method == "GRU-Late":
                        masked += 3 * net.history.hidden_size
                    row["structurally_unmasked_parameters"] = dense - masked
                    state = torch.load(path, weights_only=True, map_location="cpu")
                    diff = abs(state["before_reload"].numpy() - net.predict(x[selected])).max()
                    if (
                        snap["sha256"] != sha256_file(path)
                        or proof["sha256"] != snap["sha256"]
                        or proof["max_abs_deg"] != 0
                        or diff != 0
                        or proof["rows"] != int(selected.sum())
                        or origin["fingerprint"] != s["fingerprint"]
                        or origin["updates"] != snap["updates"]
                        or not all(
                            k in state for k in ("optimizer", "shuffle_rng", "torch_rng", "python_rng")
                        )
                    ):
                        raise ValueError("Checkpoint reload mismatch " + str(path))
                    if (
                        variant == "best"
                        and exp != "relative"
                        and source
                        not in (
                            "pilot",
                            "workspace",
                            "archive",
                            "open_fixed",
                            "open_adaptive",
                            "open_b",
                            stationary,
                        )
                    ):
                        pin = roster.pop(snap["sha256"])
                        if pin["model_sha256"] != model_digest(net):
                            raise ValueError("Frozen model tensor mismatch")
                    for field in (
                        "epoch",
                        "updates",
                        "dev_mae_N",
                        "dev_grasp_mae_deg",
                        "dev_action_mae_deg",
                        "train_mae_deg",
                        "changed_parameters",
                        "change_l2",
                        "sha256",
                    ):
                        row[variant + "_" + field] = snap.get(field)
                    row[variant + "_max_reload_deg"] = float(diff)
                runs.append(row)
                curves.extend([{**key, **{k: v for k, v in t.items() if k != "key"}} for t in curve])
                if source in ("pilot", "archive", stationary):
                    table = pd.read_csv(folder / "actions.csv")
                    offline.append(table[table.predictor.isin(["budget", "last", "best"])].assign(**key))
                    for pred in ("mean", "median", "zero"):
                        block = table[table.predictor == pred]
                        if (source, pred) not in baselines:
                            baselines[source, pred] = block
                            offline.append(
                                block.assign(group=source + "_baseline", method=pred, train_seed=0)
                            )
                        else:
                            pd.testing.assert_frame_equal(block, baselines[source, pred])
    if roster or len(runs) != (0 if demonstrations else 192) + sum(len(m) * len(k) for _, _, m, k in extra):
        raise ValueError("Missing registered models or pilot results")
    for home in (root, root / "aligned_clock"):
        for path in sorted((home / "data").glob("*_fit.json")):
            j = read(path)
            diagnostic.extend(
                [
                    {**v, "file": path.relative_to(root).as_posix(), "code": j["revision"]}
                    for v in j["results"]
                ]
            )
    csv(pd.DataFrame(diagnostic), out / "fit_checks.csv")
    csv(pd.DataFrame(runs), out / "runs.csv")
    csv(pd.DataFrame(curves), out / "learning.csv")
    actions = pd.concat(offline, ignore_index=True)
    if demonstrations:
        csv(actions, out / "actions.csv")
    else:
        for src in ("pilot", "archive"):
            csv(actions[actions.group.str.contains(src)], out / f"{src}_actions.csv")
        for name in ("episodes.csv", "segments.csv"):
            csv(pd.read_csv(root / "data/archive" / name), out / ("archive_" + name))
    csv(pd.concat(source_coverage, ignore_index=True), out / "coverage.csv")
    return pd.DataFrame(runs)


def confirm_arrays(frame, path):
    """Recheck masked trial denominators from post-action measurements and actual bounded changes."""
    with np.load(path, allow_pickle=False) as a:
        n = len(frame)
        raw = a["raw"]
        measured = raw[:, 7::8, :].mean(axis=-1).T
        np.testing.assert_array_equal(measured, a["measured"])
        hit = raw.max(2) > SETTINGS.finger_limit_n
        stop = np.where(hit.any(1), hit.argmax(1) + 1, 2000)
        active = np.arange(250)[:, None] < ((stop + 7) // 8)
        valid = np.arange(1, 251)[:, None] <= stop // 8
        target = frame.target_N.to_numpy()
        np.testing.assert_array_equal(frame.protection, hit.any(1))
        np.testing.assert_array_equal(frame.valid_ticks, valid.sum(0))
        np.testing.assert_array_equal(frame.accepted_steps, active.sum(0))
        np.testing.assert_array_equal(a["active"].astype(bool), active)
        previous = a["previous"]
        proposed = a["proposal"]
        limit = SETTINGS.max_increment_deg

        def executed(proposal):
            return (
                np.clip(
                    previous + np.clip(proposal, -limit, limit),
                    SETTINGS.lower_angle_deg,
                    SETTINGS.upper_angle_deg,
                )
                - previous
            ) * active

        delta = a["delta"]
        np.testing.assert_allclose(delta, executed(proposed), atol=1e-10)
        np.testing.assert_allclose(np.abs(delta).sum(0), frame.command_travel_deg, atol=1e-8)
        err = np.abs(measured.astype(float) - target)
        penalized = np.where(valid, err, SETTINGS.finger_limit_n)
        np.testing.assert_allclose(penalized.mean(0), frame[MAE], rtol=5e-6, atol=1e-6)
        np.testing.assert_allclose(penalized[50:].mean(0), frame.hold_planned_N, atol=1e-7)
        np.testing.assert_allclose(
            ((err <= CFG["band_N"]) & valid).mean(0), frame.in_band_fraction_planned, atol=1e-7
        )
        if n not in (216, 960):
            raise ValueError("Wrong trial count")
        frame["early_planned_N"] = penalized[:50].mean(0)
        frame["late_signed_bias_N"] = np.where(hit.any(1), np.nan, (measured[-25:] - target).mean(0))
        frame["initial_deg"] = a["angle_pre"][0]
        frame["initial_left_N"] = a["left_pre"][0]
        frame["initial_right_N"] = a["right_pre"][0]
        if frame.method.iloc[0] == "adaptive":
            factor = a["factor"]
            changes = active & (abs(factor - 1) > 1e-10)
            np.testing.assert_array_equal(frame.multiplier_changes, changes.sum(0))
            np.testing.assert_array_equal(frame.valid_estimates, (a["new_slope"] * active).sum(0))
            np.testing.assert_array_equal(frame.fallback, (active & ~a["usable"].astype(bool)).sum(0))
            frame["changed_after_limits"] = (
                (abs(executed(proposed / factor) - delta) > 1e-10) & changes
            ).sum(0)


def trials(root, local, runs):
    origins = {}
    for row in runs.itertuples():
        for v in ("best", "budget", "last"):
            origins[row.group, row.method, row.train_seed, v] = getattr(row, v + "_sha256")
    classic = read(root / "classical_run.json")
    if classic["sha256"] != sha256_file(root / "classical.csv"):
        raise ValueError("Classical run digest")
    groups = []
    audit = []
    d = pd.read_csv(root / "classical.csv")
    for method, g in d.groupby("method"):
        g = g.copy().reset_index(drop=True)
        artifact = root / f"{method}.npz"
        confirm_arrays(g, artifact)
        audit.append(
            {
                "file": "classical.csv",
                "method": method,
                "revision": classic["revision"],
                "table_sha256": classic["sha256"],
                "trace_sha256": sha256_file(artifact),
                "n": len(g),
            }
        )
        groups.append(
            g.assign(
                group=BASE,
                train_seed=0,
                suite=PUBLIC,
                variant="best",
                policy_sha256=sha256_file(root / "classics.json"),
                revision=classic["revision"],
            )
        )
    for sealed, paths in [
        (False, root.glob("*/*/legacy/*/*.csv")),
        (True, root.glob("sealed/results/*/*/*.csv")),
    ]:
        for p in sorted(paths):
            meta = read(p.with_suffix(".json"))
            artifact = p.with_suffix(".npz")
            exp, source = p.parts[-3:-1] if sealed else p.parts[-5:-3]
            group = f"{exp}/{source}"
            if meta["trace_sha256"] != sha256_file(artifact) or meta["table_sha256"] != sha256_file(p):
                raise ValueError(f"Trajectory digest {p}")
            g = pd.read_csv(p)
            seed = int(g.train_seed.fillna(0).iloc[0])
            method = g.method.iloc[0]
            variant = g.variant.iloc[0]
            expected = (
                sha256_file(root / "classics.json") if seed == 0 else origins[group, method, seed, variant]
            )
            if (
                not g.policy_sha256.eq(expected).all()
                or meta["policy_sha256"] != expected
                or len(g) != (960 if sealed else 216)
                or g["case"].tolist() != list(range(len(g)))
                or (sealed and variant != "best")
                or g.variant.nunique() != 1
                or g.method.nunique() != 1
            ):
                raise ValueError("Wrong trial identity " + str(p))
            confirm_arrays(g, artifact)
            audit.append({"file": p.relative_to(root).as_posix(), "method": method, **meta})
            groups.append(
                g.assign(
                    group=group,
                    train_seed=seed,
                    suite=LOCKED if sealed else PUBLIC,
                    revision=meta["revision"],
                )
            )
    all_rows = pd.concat(groups, ignore_index=True)
    for suite, subset in all_rows.groupby("suite"):
        compared = KEYS[1:] + ["initial_deg", "initial_left_N", "initial_right_N"]
        if not subset.groupby("case")[compared].nunique().eq(1).all().all():
            raise ValueError(f"Unpaired start in {suite}")
    if all_rows.duplicated(KEY_RUN + ["train_seed", "case"]).any():
        raise ValueError("Duplicate paired outcome")
    all_rows["peak_finger_N"] = all_rows[["peak_left_N", "peak_right_N"]].max(axis=1)
    all_rows["nominal_pulse"] = ~all_rows.pulse_attempt
    all_rows["unqualified_unstable"] = all_rows.pulse_attempt & ~all_rows.pre_stable
    all_rows["no_departure"] = all_rows.pulse_attempt & all_rows.pre_stable & ~all_rows.departed
    all_rows["not_recovered"] = all_rows.eligible_departure & ~all_rows.recovered
    all_rows["pulse_failure"] = all_rows.pulse_attempt & (
        ~all_rows.pre_stable
        | all_rows.protection
        | ~all_rows.end_stable
        | (all_rows.departed & ~all_rows.recovered)
    )
    all_rows["coverage"] = all_rows.valid_ticks / all_rows.planned_ticks
    all_rows["intersection"] = (
        np.where(all_rows.contact == "train", "seen_contact", "new_contact") + "/" + all_rows.force_set
    )
    all_rows["trajectory_id"] = (
        all_rows.group
        + "/"
        + all_rows.method
        + "/"
        + all_rows.train_seed.astype(str)
        + "/"
        + all_rows.variant
        + "/"
        + all_rows.suite
    )
    local.mkdir(exist_ok=True, parents=True)
    all_rows.to_parquet(local / "all_trials.parquet", index=False, compression="zstd")
    return all_rows, pd.DataFrame(audit)


def summarize(d, keys):
    return d.groupby(keys, as_index=False, sort=True, dropna=False).agg(
        trials=("case", "size"),
        conditions=("case", "nunique"),
        profiles=("profile", "nunique"),
        complete=("completed", "sum"),
        protection=("protection", "sum"),
        build=("build_ok", "sum"),
        stable_before_pulse=("pre_stable", "sum"),
        stable_at_end=("end_stable", "sum"),
        lost_ticks=("penalty_ticks", "sum"),
        coverage=("coverage", "mean"),
        planned_mae_N=(MAE, "mean"),
        observed_mae_N=("mae_observed_N", "mean"),
        early_mae_N=("early_planned_N", "mean"),
        hold_mae_N=("hold_planned_N", "mean"),
        observed_hold_N=("hold_observed_N", "mean"),
        band_fraction=("in_band_fraction_planned", "mean"),
        build_entry_median_s=("build_entry_s", "median"),
        build_confirm_median_s=("build_confirm_s", "median"),
        mean_overshoot_N=("max_overshoot_N", "mean"),
        peak_finger_N=("peak_finger_N", "max"),
        peak_left_N=("peak_left_N", "max"),
        peak_right_N=("peak_right_N", "max"),
        no_pulse=("nominal_pulse", "sum"),
        true_pulse=("pulse_attempt", "sum"),
        unstable=("unqualified_unstable", "sum"),
        no_departure=("no_departure", "sum"),
        eligible=("eligible_departure", "sum"),
        recovered=("recovered", "sum"),
        no_recovery=("not_recovered", "sum"),
        relapsed=("relapsed_after_return", "sum"),
        pulse_failed=("pulse_failure", "sum"),
        median_return_s=("return_confirm_after_end_s", "median"),
        reversals=("command_reversals", "mean"),
        travel_deg=("command_travel_deg", "mean"),
        saturation_count=("clips", "sum"),
        max_proposal_deg=("peak_proposed_deg", "max"),
        max_sent_deg=("peak_accepted_deg", "max"),
        late_bias_N=("late_signed_bias_N", "mean"),
    )


def differences(g, base, pairs, seeds, suite, group, tag):
    """Uncertainty over whole contacts, conditional on this training bank. Keep seed dispersion visible."""
    results = []
    by_contact = []
    index = ["profile", "case"]
    left = g[g.train_seed.isin(seeds)]
    complete = left.pivot_table(index=index, columns=["method", "train_seed"], values=MSTAT).astype(float)
    classic = base.pivot_table(index=index, columns="method", values=MSTAT).astype(float)
    if complete.isna().any().any() or not complete.index.equals(classic.index):
        raise ValueError("Unmatched strategy comparisons")

    def vals(method, metric):
        if method in ("adaptive", "fixed"):
            return np.repeat(classic[metric, method].to_numpy()[:, None], len(seeds), axis=1)
        return complete[metric, method].loc[:, list(seeds)].to_numpy()

    for first, second in pairs:
        if first == "adaptive" and group != PRIMARY:
            continue
        summary = {
            "suite": suite,
            "group": group,
            "bank": tag,
            "first": first,
            "second": second,
            "n": len(complete),
        }
        matrix = {}
        for metric in MSTAT:
            delta = vals(first, metric) - vals(second, metric)
            matrix[metric] = delta.mean(axis=1)
            summary[metric] = float(delta.mean())
            if metric == MAE:
                per_seed = delta.mean(axis=0)
                summary.update({f"s{seed}": value for seed, value in zip(seeds, per_seed, strict=True)})
                summary.update(
                    min_seed=per_seed.min(), max_seed=per_seed.max(), std_seed=per_seed.std(ddof=1)
                )
        profile = pd.DataFrame(matrix, index=complete.index).groupby("profile").mean()
        vec = profile[MAE].to_numpy()
        rng = np.random.default_rng(20261215)
        sample = rng.choice(vec, size=(20_000, len(vec)), replace=True).mean(1)
        lower, upper = np.quantile(sample, [0.025, 0.975])
        key = {k: summary[k] for k in ("suite", "group", "bank", "first", "second")}
        summary.update(
            contacts=len(vec),
            wins=int((vec < 0).sum()),
            losses=int((vec > 0).sum()),
            min_contact_N=vec.min(),
            max_contact_N=vec.max(),
            ci_low_N=lower,
            ci_high_N=upper,
        )
        results.append(summary)
        by_contact.append(profile.reset_index().assign(**key))
    return results, by_contact


def simulation(d, audit, out, local):
    csv(audit, out / "evaluations.csv")
    keys = KEY_RUN + ["train_seed"]
    csv(summarize(d, keys), out / "all_seeds.csv")
    selected = d[(d.variant == "best") & (d.train_seed < 45)]
    csv(summarize(selected, KEY_RUN), out / "means.csv")
    base = selected[selected.group.isin([BASE, PRIMARY, "shared/sim", "shared/recovery"])]
    detail = []
    for col in ("intersection", "target_N", "pulse", "family", "profile"):
        item = summarize(base, KEY_RUN + [col]).rename(columns={col: "value"})
        detail.append(item.assign(factor=col))
    csv(pd.concat(detail, ignore_index=True), out / "conditions.csv")
    csv(summarize(base, KEY_RUN + ["target_N", "contact", "pulse"]), out / "crossed.csv")
    inner = d[(d.group.isin([PRIMARY, BASE])) & (d.variant == "best") & (d.train_seed < 45)].copy()
    inner["controller"] = inner.method + np.where(
        inner.train_seed.eq(0), "", "_s" + inner.train_seed.astype(str)
    )
    paired = inner.pivot(index=["suite", *KEYS], columns="controller", values=MAE)
    if paired.isna().any().any() or paired.shape != (1176, 17):
        raise ValueError("Bad compact paired outcome matrix")
    csv(paired.reset_index(), out / "paired_trials.csv")
    slim = inner.drop(
        columns=["initial_left_N", "initial_right_N", "initial_deg", "controller", "trajectory_id"]
    )
    slim.to_parquet(local / "primary.parquet", index=False, compression="zstd")
    csv(slim, local / "primary.csv")
    # Compact results-only artifact. Raw traces, all weights and recording frames stay outside Git.
    slim.to_csv(
        out / "primary_trials.csv.gz",
        index=False,
        lineterminator="\n",
        float_format="%.15g",
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
    )
    delta, profiles = [], []
    for suite, block in d[d.variant == "best"].groupby("suite"):
        classic = block[block.group == BASE]
        for group, part in block.groupby("group"):
            if group == BASE or group.endswith("/pilot"):
                continue
            arms = (
                PRIMARY_COMPARISONS
                if group != "diff/sim"
                else [
                    ("MLP-HistoryNoDiff", "MLP-NoDiff"),
                    ("MLP-NoDiff", "adaptive"),
                    ("MLP-Delta", "adaptive"),
                ]
            )
            banks = [(SEEDS, "42-44")]
            if group == PRIMARY:
                banks += [((45, 46), "45-46"), ((42, 43, 44, 45, 46), "42-46")]
            for seeds, tag in banks:
                summary, table = differences(part, classic, arms, seeds, suite, group, tag)
                delta.extend(summary)
                profiles.extend(table)
    csv(pd.DataFrame(delta), out / "paired_differences.csv")
    csv(pd.concat(profiles), out / "by_contact.csv")
    adaptive = (
        d[d.method == "adaptive"]
        .groupby("suite", as_index=False)[
            [
                "adaptive_ticks",
                "valid_estimates",
                "usable_estimates",
                "multiplier_changes",
                "changed_after_limits",
                "fallback",
            ]
        ]
        .sum()
    )
    csv(adaptive, out / "adaptive.csv")
    failed = d[(d.protection) & (d.variant == "best") & (~d.group.str.endswith("/pilot"))]
    csv(
        failed[
            [
                "suite",
                "group",
                "method",
                "train_seed",
                *KEYS,
                "stop_source_ns",
                "trigger_left_N",
                "trigger_right_N",
                "accepted_steps",
                "valid_ticks",
                "penalty_ticks",
                MAE,
                "mae_observed_N",
            ]
        ],
        out / "stops.csv",
    )
    return adaptive


def controls(root, out):
    proof = []
    receipts = []
    seen = set()
    for version in ("owner_v3", "ages_v1_recheck", "ages_v3"):
        directory = root / version
        tests = read(directory / "all.json")
        expected = 187 if version == "owner_v3" else 20
        if len(tests) != expected:
            raise ValueError("Missing Owner trials")
        for v in tests:
            m = v["identity"]["method"]
            case = v["case"]
            path = directory
            if v["position_age_ms"] is not None:
                path = path / f"age_{v['position_age_ms']:g}"
            path = path / m / case
            ident = v["identity"]
            uid = ident["evidence"]["run_uid"]
            if (
                uid in seen
                or not v["software_only"]
                or not v["shutdown"]["transport_closed"]
                or v != read(path / "result.json")
                or v["raw_sha256"] != sha256_file(path / "raw.csv")
                or v["control_sha256"] != sha256_file(path / "control.jsonl")
            ):
                raise ValueError("Unbound, repeated or incomplete FK receipt")
            seen.add(uid)
            score = v["score"]
            raw = list(
                pd.read_csv(path / "raw.csv", float_precision="round_trip").itertuples(index=False, name=None)
            )
            rows = [json.loads(line) for line in (path / "control.jsonl").read_bytes().splitlines()]
            current = score_attempt(rows, raw, Window(**score["window"]), ident, events=score["events"])
            if current != score or score["evidence_errors"]:
                raise ValueError("Rescore mismatch " + str(path))
            if version == "owner_v3":
                normal = ("normal", "seven_axes", "consumed_grant")
                after = (
                    "missing_support",
                    "missing_intent",
                    "missing_release_permission",
                    "circular_support",
                    "driver_reverses_release",
                    "wrong_arm_scope",
                    "withdraw_release",
                    "loss_of_support",
                )
                if score["complete"] != (case in normal + after):
                    raise ValueError("Unexpected bounded window " + str(path))
                if case in after and (score["within_window_fault"] or not score["failures"]):
                    raise ValueError("Missing release fault")
                if case in ("normal", "seven_axes", "consumed_grant") and (
                    score["failures"]
                    or score["accepted"] != 99
                    or (m in METHODS and v["input_agreement"] != 99)
                ):
                    raise ValueError("Nominal path lost a receipt")
                if (
                    case
                    in (
                        "no_submit",
                        "unknown",
                        "late_return",
                        "late_write",
                        "expired_before_write",
                        "partial_arm",
                        "shadow",
                        "revoked",
                    )
                    and score["first_submit_ns"] is not None
                ):
                    raise ValueError("False positive submission")
                if case in ("withdraw_release", "loss_of_support") and (
                    score["events"].get("withdrawal_status") == "submitted"
                    or score["events"]["after_withdrawal_deg"] != score["events"]["before_withdrawal_deg"]
                ):
                    raise ValueError("Kept opening after withdrawal")
            if version == "ages_v3" and not score["complete"]:
                raise ValueError("Failed shared scaling regression")
            if version == "ages_v1_recheck" and (not score["complete"]) != (
                m == "MLP-History" and v["position_age_ms"] < 5
            ):
                raise ValueError("Historical age failure not reproduced")
            adaptive = [r["adaptive_ip"] for r in rows if r.get("adaptive_ip")]
            row = {
                "version": version,
                "run_uid": uid,
                "revision": v["revision"],
                "method": m,
                "fixture": case,
                "sha256": ident["sha256"],
                "position_age_ms": v["position_age_ms"],
                "status": score["status"],
                "student_inputs_checked": v["input_agreement"],
                "valid_submission_count": score["accepted"],
                "clips": score["clips"],
                "window_complete": score["complete"],
                "explicit_intervention": score["intervention"],
                "window_fault": score["within_window_fault"],
                "failure": " | ".join(score["failures"]),
                "first_tick": score["first_tick"],
                "first_source": score["first_source"],
                "build_ms": score["build_ms"],
                "first_angle_ns": score["first_angle_ns"],
                "first_read_deg": score["first_read_deg"],
                "first_force_ns": score["diagnostic"]["first_force_ns"],
                "release_sent_ns": score["events"].get("release_submitted_ns"),
                "shutdown": v["shutdown"]["transport_closed"],
                "raw_sha256": v["raw_sha256"],
                "control_sha256": v["control_sha256"],
                "runtime_p99_ms": v["runtime_ms_p50_p95_p99"][-1],
                "result_sha256": sha256_file(path / "result.json"),
                "position_calls": (v["injection"] or {}).get("position_calls"),
                "receipt": (v["injection"] or {}).get("submit_status"),
                "adaptive_estimates": sum(a["new_estimate"] for a in adaptive),
                "adaptive_changes": sum(abs(a["multiplier"] - 1) > 1e-10 for a in adaptive),
                "adaptive_fallback": sum(not a["usable"] for a in adaptive),
            }
            for name in (
                "contact_ns",
                "contact_available_ns",
                "target_effective_ns",
                "authorized_ns",
                "reset_decision_ns",
                "reset_ns",
                "control_granted_ns",
                "first_submit_ns",
            ):
                row[name] = score[name]
            for name in ("primary", "diagnostic"):
                for k in (
                    "start_ns",
                    "end_ns",
                    "coverage",
                    "in_band",
                    "observed_mae_N",
                    "peak_left_N",
                    "peak_right_N",
                    "longest_gap_ns",
                    "excursions",
                    "recoveries",
                ):
                    row[name + "_" + k] = score[name][k]
            proof.append(row)
            if version == "owner_v3" and case in (
                "normal",
                "unknown",
                "late_write",
                "expired_before_write",
                "interrupted",
                "no_submit",
                "seven_axes",
                "shadow",
            ):
                for step in rows:
                    if step["tick_id"] not in (9, 10, 11):
                        continue
                    grip = next((v for v in step.get("per_joint_results", []) if v["name"] == "gripper"), {})
                    receipts.append(
                        {
                            "method": m,
                            "fixture": case,
                            "run_uid": uid,
                            "candidate_source": step.get("gripper_action_source"),
                            "tick": step["tick_id"],
                            "role": step.get("feedback_stage"),
                            "t_ns": step["decision_anchor_ns"],
                            "measured_deg": step.get("q_measured_deg"),
                            "left_N": step.get("force_left_N"),
                            "right_N": step.get("force_right_N"),
                            "native_seq": step.get("force_sequence"),
                            "previous": step.get("q_prev_sent_deg"),
                            "predicted": (step.get("student_prediction") or {}).get("delta_close_deg"),
                            "candidate_deg": step.get("q_candidate_deg"),
                            "limited_deg": step.get("q_after_safety_deg"),
                            "actual_wire_deg": step.get("q_sent_deg"),
                            "status": step.get("send_status"),
                            "entered_ns": grip.get("write_entered_ns"),
                            "write_done_ns": grip.get("write_completed_ns"),
                            "deadline_ns": grip.get("write_deadline_ns"),
                            "send_end_ns": step.get("send_end_ns"),
                            "control_sha256": row["control_sha256"],
                        }
                    )
    csv(pd.DataFrame(proof), out / "owner.csv")
    csv(pd.DataFrame(receipts), out / "owner_receipts.csv")
    realtime = []
    for v in read(root / "host-v1/all.json"):
        uid = v["identity"]["evidence"]["run_uid"]
        if uid in seen or not v["software_only"] or not v["shutdown"]["transport_closed"]:
            raise ValueError("Wrong wall-clock identity")
        seen.add(uid)
        m = v["method"]
        rep = 1 + sum(row["method"] == m for row in realtime)
        folder = root / "host-v1" / f"{m}-{rep:02}"
        if not v["qualified_window"] or any(
            sha256_file(folder / f) != h for f, h in v["stream_sha256"].items()
        ):
            raise ValueError("Unverified real-time evidence")
        score = v["score"]
        p = score["primary"]
        realtime.append(
            {
                "method": m,
                "rep": rep,
                "code": v["revision"],
                "run_uid": uid,
                "input_replay": v["replay_equal"],
                "native": v["native"],
                "submitted": score["accepted"],
                "framed": score["complete"],
                "build_ms": score["build_ms"],
                "band_fraction": p["in_band"],
                "gap_ms": p["longest_gap_ns"] * 1e-6,
                "first_source": score["first_source"],
                "first_submit_ns": score["first_submit_ns"],
                "first_angle_ns": score["first_angle_ns"],
                "first_force_ns": score["diagnostic"]["first_force_ns"],
                "primary_coverage": p["coverage"],
                "diagnostic_mae_N": score["diagnostic"]["observed_mae_N"],
                "weight": v["identity"]["sha256"],
                "terminal_record": str(v["last_fault"]),
                "shutdown": v["shutdown"]["transport_closed"],
                **v["stream_sha256"],
                **dict(
                    zip(
                        ("p50_ms", "p95_ms", "p99_ms", "max_ms"),
                        v["decision_to_commit_ms_p50_p95_p99_max"],
                        strict=True,
                    )
                ),
            }
        )
    if len(realtime) != 15:
        raise ValueError("Missing wall-clock runs")
    csv(pd.DataFrame(realtime), out / "host.csv")
    identity = read(root / "identity-v4.json")
    if sum(r["n"] for r in identity["runs"]) != 2735 or any(
        v["n"] != v["equal"] or v["max_error"] != 0 or len(v["negative_schema_checks"]) != 9
        for v in identity["runs"]
    ):
        raise ValueError("Pilot observation parity")
    save_json(out / "recording_checks.json", identity)
    revised = read(root / "identity-v5.json")
    if (
        len(revised["runs"]) != 10
        or revised["fingerprint"] != identity["fingerprint"]
        or any(
            len(v["negative_schema_checks"]) != 18 or v["max_error"] != 0 or v["n"] != v["equal"]
            for v in revised["runs"]
        )
        or [r["control_sha256"] for r in identity["runs"]] != [r["control_sha256"] for r in revised["runs"]]
    ):
        raise ValueError("Transition audit evidence missing")
    save_json(out / "recording_boundary_checks.json", revised)
    return len(proof), len(realtime)


def diagnostics(root, out, local, runs):
    identities = runs.set_index(["group", "method", "train_seed"]).best_sha256
    sources = {}
    targets = []
    metrics = []
    summary = []
    for group in ("main/sim", "shared/sim", "shared/adaptive"):
        folder = root / group / "diagnostics"
        doc = read(folder / "input.json")
        if doc["data"] != runs.loc[runs.group.eq(group), "data_sha256"].iloc[0]:
            raise ValueError("Input metadata does not match training")
        sources[group] = {k: v for k, v in doc.items() if k != "target_intervention"}
        targets.extend([{"group": group, **item} for item in doc["target_intervention"]])
        for p in sorted(folder.glob("*.csv")):
            frame = pd.read_csv(p)
            for record in frame.to_dict("records"):
                name = f"{record['method']}_s{record['seed']}"
                q = folder / p.stem / (name + ".csv")
                a = q.with_suffix(".npz")
                m = read(q.with_suffix(".json"))
                d = pd.read_csv(q)
                expected = identities[group, record["method"], record["seed"]]
                if (
                    sha256_file(a) != m["trace_sha256"]
                    or sha256_file(q) != m["table_sha256"]
                    or record["kind"] != p.stem
                    or len(d) != 216
                    or m["role"] != "diagnostic_" + p.stem
                    or m["revision"] != doc["version"]
                    or m["policy_sha256"] != expected
                    or not d.policy_sha256.eq(expected).all()
                    or record["trips"] != d.protection.sum()
                    or not np.isclose(record["mae_N"], d[MAE].mean())
                    or d.accepted_steps.sum() != record["actual_decisions"]
                ):
                    raise ValueError("Changed intervention evidence " + str(q))
                confirm_arrays(d, a)
                metrics.append(d.assign(group=group, intervention=p.stem))
                summary.append({"group": group, **record, "file": q.relative_to(root).as_posix(), **m})
    frame = pd.DataFrame(summary)
    if len(frame) != 120 or frame.duplicated(["group", "method", "seed", "kind"]).any():
        raise ValueError("Incomplete ablations")
    csv(frame, out / "interventions.csv")
    csv(pd.DataFrame(targets), out / "target_response.csv")
    save_json(out / "intervention_basis.json", sources)
    for name in ("lead.csv", "clock_intervention.csv", "clock.json"):
        (out / name).write_bytes((root / "issues_v1" / name).read_bytes())
    data = pd.concat(metrics, ignore_index=True)
    data.to_parquet(local / "interventions.parquet", index=False, compression="zstd")
    return len(data)


def extended(root, out, local, runs):
    outer = root / "workspace"
    folder = outer / "comparison"
    index = read(folder / "index.json")
    metadata = read(outer / "tuning.json")
    if len(metadata["trials"]) != 128 or len(index["results"]) != 37:
        raise ValueError("Incomplete extension")
    for name in ("fixed", "adaptive"):
        subset = [x for x in metadata["trials"] if x["method"] == name]
        if len(subset) != 64 or metadata[name] != min(subset, key=lambda r: r["objective"]):
            raise ValueError("Wrong gains")
    path = folder / "trials.csv"
    if index["trials_sha256"] != sha256_file(path):
        raise ValueError("Changed extension results")
    d = pd.read_csv(path, float_precision="round_trip")
    d["name"] = d.source + "_" + d.method + "_" + d.train_seed.astype(str)
    inputs = ["contact", "goal_N", "initial_N", "noise_seed", "pulse", "opening", "position_age_ms", "cold"]
    origins = runs.set_index(["group", "method", "train_seed"]).best_sha256
    if (
        len(d) != 864 * 37
        or d.name.nunique() != 37
        or d.duplicated(["name", "case"]).any()
        or not d.groupby("case")[inputs].nunique().eq(1).all().all()
        or d["case"].nunique() != 864
        or set(d.name) != {x["name"] for x in index["results"]}
    ):
        raise ValueError("Unequal paired conditions")
    for item in index["results"]:
        f = folder / (item["name"] + ".npz")
        g = d[d.name.eq(item["name"])].sort_values("case")
        x = g.iloc[0]
        src = {"pilot": "pilot", "workspace": "workspace", "shared_sim": "sim"}.get(x.source)
        if src:
            bank = "main" if src == "pilot" and x.method in METHODS[:2] else "shared"
            h = origins[f"{bank}/{src}", x.method, x.train_seed]
        else:
            h = sha256_file(outer / "tuning.json")
        if (
            item["weight"] != h
            or sha256_file(f) != item["sha256"]
            or not g.policy_sha256.eq(h).all()
            or g["case"].tolist() != list(range(864))
        ):
            raise ValueError("Lost extension origin")
        with np.load(f, allow_pickle=False) as tape:
            raw = tape["raw"]
            left_right = raw.max(2)
            tripped = left_right > 6.0
            limit = np.where(tripped.any(1), tripped.argmax(1) + 1, 1200)
            valid = np.arange(1, 1201)[None, :] <= limit[:, None]
            active = np.arange(150)[:, None] < ((limit + 7) // 8)
            error = abs(raw.mean(2) - g.goal_N.to_numpy()[:, None])
            inside = (error <= 0.25) & valid
            # 1.80 s pulse onset is excluded from pre-pulse build confirmation.
            length = np.where(
                inside,
                np.arange(1, 1201) - np.maximum.accumulate(np.where(inside, 0, np.arange(1, 1201)), axis=1),
                0,
            )
            built = (length[:, :719] >= 161).any(1)
            np.testing.assert_array_equal(tripped.any(1), g.stops)
            np.testing.assert_array_equal(built, g.built)
            np.testing.assert_array_equal(inside[:, -161:].all(1), g.end_stable)
            np.testing.assert_allclose(np.where(valid, error, 6.0).mean(1), g.mae_N)
            np.testing.assert_allclose(inside.mean(1), g.band)
            np.testing.assert_allclose(valid.mean(1), g.coverage)
            np.testing.assert_allclose(np.where(valid, left_right, 0).max(1), g.peak_finger_N)
            prev = np.vstack([g.opening.to_numpy(), tape["reference"][:-1]])
            angle = tape["angle"]
            proposed = tape["proposed"]
            box = np.clip(prev + np.clip(proposed, -0.16, 0.16), angle - 1.0, angle + 1.0)
            sent = np.clip(prev + np.clip(box - prev, -0.16, 0.16), -270, -100)
            np.testing.assert_allclose(tape["delta"], (sent - prev) * active, atol=1e-10)
            np.testing.assert_allclose(abs(tape["delta"]).sum(0), g.travel_deg)
            np.testing.assert_array_equal(((abs(proposed - tape["delta"]) > 1e-8) & active).sum(0), g.clips)
            if not np.allclose(tape["reference"] - tape["delta"], prev):
                raise ValueError("Discontinuous submitted reference")
            d.loc[g.index, "observed_N"] = np.where(valid, error, 0).sum(1) / valid.sum(1)
    d.to_parquet(local / "workspace.parquet", index=False, compression="zstd")
    save_json(out / "workspace_index.json", index)
    save_json(out / "workspace_tuning.json", metadata)

    def reduce(frame, extra):
        return frame.groupby(["source", "method", *extra], as_index=False).agg(
            n=("case", "size"),
            stops=("stops", "sum"),
            built=("built", "sum"),
            stable=("end_stable", "sum"),
            planned=("mae_N", "mean"),
            observed=("observed_N", "mean"),
            early=("early_N", "mean"),
            hold=("hold_N", "mean"),
            tail=("tail_N", "mean"),
            confirmation_s=("confirm_s", "median"),
            coverage=("coverage", "mean"),
            band=("band", "mean"),
            tight=("tight_band", "mean"),
            max_finger_N=("peak_finger_N", "max"),
            clips=("clips", "sum"),
            travel=("travel_deg", "mean"),
            estimates=("new_estimates", "sum"),
            usable=("usable", "sum"),
            changed=("changes", "sum"),
            decisions=("active_decisions", "sum"),
        )

    for field in ("ALL", "train_seed"):
        csv(reduce(d, [] if field == "ALL" else [field]), out / f"workspace_{field}.csv")
    breakdown = []
    for field in ("contact", "goal_N", "initial_N", "cold", "pulse", "position_age_ms"):
        breakdown.append(reduce(d, [field]).rename(columns={field: "value"}).assign(factor=field))
    csv(pd.concat(breakdown), out / "workspace_conditions.csv")
    paired = d.pivot(index=["case", *inputs], columns="name", values="mae_N")
    if paired.isna().any().any():
        raise ValueError("Missing pair")
    csv(paired.reset_index(), out / "workspace_paired.csv")
    return len(d)


def crossed_factors(root, out, local, runs):
    """Check original control inputs, action bounds, protection and paired nuisance changes."""
    from fv04_factorial import FACTORS, KEYS as BASE_KEYS

    joined = []
    registry = []
    roster = runs.set_index(["group", "method", "train_seed"]).best_sha256
    for bank, size in (("core", 37), ("archive", 15), ("relative", 45)):
        folder = root / f"factor_{bank}"
        info = read(folder / "index.json")
        if len(info["arms"]) != size or info["units_per_arm"] != 3456:
            raise ValueError("Missing stress-test policies")
        for item in info["arms"]:
            p = folder / (item["name"] + ".csv")
            t = p.with_suffix(".npz")
            df = pd.read_csv(p, float_precision="round_trip")
            first = df.iloc[0]
            src = first.source
            arm = first.method
            seed = first.train_seed
            if src == "classic":
                origin = sha256_file(root / "workspace/tuning.json")
            elif src.startswith("relative_"):
                origin = roster["relative/" + src.split("_", 1)[1], arm, seed]
            else:
                group = ("main/" if src == "pilot" and arm in METHODS[:2] else "shared/") + src
                origin = roster[group, arm, seed]
            if (
                sha256_file(p) != item["table"]
                or sha256_file(t) != item["tape"]
                or item["weight"] != origin
                or not df.policy_sha256.eq(origin).all()
                or not df.method.eq(arm).all()
                or not df.train_seed.eq(seed).all()
                or not df.source.eq(src).all()
                or df["case"].tolist() != list(range(3456))
                or df.duplicated(BASE_KEYS + FACTORS).any()
                or item["name"] != f"{src}_{arm}_{seed}"
                or item["revision"] != info["revision"]
            ):
                raise ValueError("Corrupt factorial arm " + str(p))
            with np.load(t, allow_pickle=False) as a:
                raw = a["raw"]
                hit = (raw > 6.0).any(2)
                stops = np.where(hit.any(1), hit.argmax(1) + 1, 1200)
                valid = np.arange(1, 1201)[None, :] <= stops[:, None]
                active = np.arange(150)[:, None] < ((stops + 7) // 8)
                np.testing.assert_array_equal(hit.any(1), df.stops)
                err = abs(raw.mean(2) - df.goal_N.to_numpy()[:, None])
                np.testing.assert_allclose(np.where(valid, err, 6.0).mean(1), df.mae_N)
                inside = (err <= 0.25) & valid
                count = np.arange(1, 1201) - np.maximum.accumulate(
                    np.where(inside, 0, np.arange(1, 1201)), axis=1
                )
                np.testing.assert_array_equal(count[:, :719].max(1) >= 161, df.built)
                np.testing.assert_array_equal(count[:, -1] >= 161, df.end_stable)
                delta = a["delta"]
                prev = np.vstack([df.opening.to_numpy(), a["reference"][:-1]])
                c = np.clip(prev + np.clip(a["proposed"], -0.16, 0.16), a["angle"] - 1, a["angle"] + 1)
                sent = np.clip(prev + np.clip(c - prev, -0.16, 0.16), -270, -100)
                np.testing.assert_allclose(delta, (sent - prev) * active, atol=1e-10)
                np.testing.assert_allclose(np.abs(delta).sum(0), df.travel_deg)
                df["observed_N"] = np.where(valid, err, 0.0).sum(1) / valid.sum(1)
                df["first_delta_deg"] = delta[0]
                df["first_proposed_deg"] = a["proposed"][0]
                df["loss_below_01"] = np.where(valid, raw.mean(2) < 0.10, False).any(1)
            joined.append(df.assign(arm=item["name"]))
            registry.append({"file": p.relative_to(root).as_posix(), **item})
    all_rows = pd.concat(joined, ignore_index=True)
    if (
        all_rows.arm.nunique() != 97
        or not all_rows.groupby("case")[BASE_KEYS + FACTORS].nunique().eq(1).all().all()
        or (all_rows.changed_after_limits > all_rows.changes).any()
    ):
        raise ValueError("Unpaired conditions or invalid adaptation")
    all_rows.to_parquet(local / "factorial.parquet", index=False, compression="zstd")
    csv(pd.DataFrame(registry), out / "factor_files.csv")
    keys = ["source", "method"]

    def summarize_factor(keys):
        return all_rows.groupby(keys, as_index=False).agg(
            n=("case", "size"),
            stops=("stops", "sum"),
            complete=("complete", "sum"),
            built=("built", "sum"),
            end_stable=("end_stable", "sum"),
            planned_mae_N=("mae_N", "mean"),
            obs_mae_N=("observed_N", "mean"),
            early_mae_N=("early_N", "mean"),
            hold_mae_N=("hold_N", "mean"),
            tail_mae_N=("tail_N", "mean"),
            band=("band", "mean"),
            first_proposal_deg=("first_proposed_deg", "mean"),
            first_delta_deg=("first_delta_deg", "mean"),
            below_01_any=("loss_below_01", "sum"),
            peak_N=("peak_finger_N", "max"),
            travel_deg=("travel_deg", "mean"),
            clips=("clips", "sum"),
            decisions=("active_decisions", "sum"),
            estimates=("new_estimates", "sum"),
            usable=("usable", "sum"),
            changes=("changes", "sum"),
            realized=("changed_after_limits", "sum"),
        )

    csv(summarize_factor(keys), out / "factor_means.csv")
    csv(summarize_factor(keys + ["train_seed"]), out / "factor_seeds.csv")
    csv(summarize_factor(keys + ["opening", "goal_N"]), out / "factor_opening_force.csv")
    parts = []
    for k in ["cold", "position_age_ms", "initial_N", "contact", "pulse", "opening", "goal_N"]:
        parts.append(summarize_factor(keys + [k]).rename(columns={k: "value"}).assign(factor=k))
    csv(pd.concat(parts, ignore_index=True), out / "factor_conditions.csv")
    paired = []
    for var in FACTORS:
        fixed = BASE_KEYS + [k for k in FACTORS if k != var]
        values = sorted(all_rows[var].unique())
        per_arm = keys + ["train_seed"]
        for level in values[1:]:
            matched = all_rows[all_rows[var].isin([values[0], level])]
            coords = per_arm + fixed
            a = matched[matched[var] == values[0]].set_index(coords).sort_index()
            b = matched[matched[var] == level].set_index(coords).sort_index()
            if not a.index.equals(b.index):
                raise ValueError("Lost factorial match")
            diff = b[
                ["mae_N", "stops", "built", "end_stable", "first_delta_deg", "first_proposed_deg", "tail_N"]
            ].astype(float) - a[
                ["mae_N", "stops", "built", "end_stable", "first_delta_deg", "first_proposed_deg", "tail_N"]
            ].astype(float)
            diff = diff.assign(
                absolute=diff.mae_N.abs(),
                abs_action=diff.first_proposed_deg.abs(),
                lost=a.built & ~b.built,
                gained=b.built & ~a.built,
                abs_bounded=diff.first_delta_deg.abs(),
            )
            block = (
                diff.groupby(level=per_arm)
                .agg(
                    n=("mae_N", "size"),
                    signed_N=("mae_N", "mean"),
                    abs_N=("absolute", "mean"),
                    peak_N=("absolute", "max"),
                    late_N=("tail_N", "mean"),
                    stops_delta=("stops", "sum"),
                    built_delta=("built", "sum"),
                    lost=("lost", "sum"),
                    gained=("gained", "sum"),
                    stable_delta=("end_stable", "sum"),
                    first_proposal_change=("abs_action", "mean"),
                    first_accepted_change=("abs_bounded", "mean"),
                )
                .reset_index()
            )
            paired.append(block.assign(factor=var, low=values[0], high=level))
    matching = pd.concat(paired, ignore_index=True)
    csv(matching, out / "factor_differences.csv")
    # Do not attribute contour effects to quantization if the controls also change.
    controls = matching[(matching.source == "classic") & (matching.factor == "opening")]
    if len(controls) != 2 or controls.abs_N.max() > 1e-5 or controls.built_delta.abs().max():
        raise ValueError("Opening changes controls")
    return len(all_rows)


def offline_checks(root, out, runs):
    folder = root / "cross"
    receipt = read(folder / "cross.json")
    d = pd.read_csv(folder / "cross.csv", dtype={"date": str})
    if (
        receipt["table_sha256"] != sha256_file(folder / "cross.csv")
        or receipt["predictions_sha256"] != sha256_file(folder / "predictions.parquet")
        or len(d) != receipt["rows"]
        or d.uid.nunique() != 10
        or len(d[d.part == "all"]) != 950
        or not set(d.weight).issubset(runs.best_sha256)
    ):
        raise ValueError("Missing offline paired scores")
    pred = pd.read_parquet(folder / "predictions.parquet")
    expected = d[d.part.eq("all")].set_index(["weight", "uid"]).sort_index()
    agg = pred.assign(mae=(pred.late - pred.observed).abs()).groupby(["weight", "uid"]).mae.mean()
    if not expected.index.equals(agg.index):
        raise ValueError("Broken held-out recording pairing")
    np.testing.assert_allclose(agg, expected.mae_deg, rtol=2e-5, atol=2e-7)
    if not d[d.experiment == "relative"].angle_intervention_deg.eq(0).all():
        raise ValueError("Non-relative input")
    csv(d[d.part == "all"], out / "cross_recordings.csv")
    save_json(out / "cross_evidence.json", receipt)
    save_json(out / "angle_only.json", read(folder / "angle_only.json"))
    keys = ["experiment", "source", "method", "date", "object", "part"]
    table = d.groupby(keys, as_index=False).agg(
        runs=("uid", "nunique"),
        seed_count=("seed", "nunique"),
        cases=("rows", "sum"),
        mae_deg=("mae_deg", "mean"),
        mae_start_deg=("mae_start_deg", "mean"),
        mae_vs_zero=("zero_deg", "mean"),
        direction_above001=("sign_above001", "mean"),
        bias_deg=("signed_bias_deg", "mean"),
        peak_clock_effect=("clock_max_deg", "max"),
        clock_sign_changes=("clock_sign_changes", "sum"),
        average_angle_effect=("angle_intervention_deg", "mean"),
        formula_A_mae=("law_A_deg", "mean"),
        formula_B_mae=("law_B_deg", "mean"),
        model_to_A=("model_to_A_deg", "mean"),
    )
    csv(table, out / "cross_summary.csv")
    archive = []
    for item in runs[runs.group.str.endswith("/archive")].itertuples():
        scores = pd.read_csv(root / item.root / "dev_predictions.csv", float_precision="round_trip")
        if len(scores) != 3094 or scores.episode_uid.nunique() != 2 or scores["first"].sum() != 10:
            raise ValueError("Broken chronological recordings")
        for label, subset in [
            ("all", scores),
            ("first", scores[scores["first"]]),
            ("within_200ms", scores[scores.entry_write_in_history]),
            ("later", scores[~scores.entry_write_in_history]),
        ]:
            sub = subset.assign(mae=(subset.best - subset.delta_deg).abs(), zero=subset.delta_deg.abs())
            for unit in (["episode_uid"], ["episode_uid", "segment"]):
                b = sub.groupby(unit)[["mae", "zero"]].mean()
                archive.append(
                    {
                        "group": item.group,
                        "method": item.method,
                        "seed": item.train_seed,
                        "weight": item.best_sha256,
                        "part": label,
                        "aggregation": unit[-1],
                        "n": len(sub),
                        "units": len(b),
                        "mae_deg": b.mae.mean(),
                        "zero_deg": b.zero.mean(),
                    }
                )
    csv(pd.DataFrame(archive), out / "archive_stages.csv")
    return len(pred)


def matrix(root, out, runs=None, before=False):
    folders = ["matrix_archive", "matrix_sim"]
    if not before:
        folders += ["matrix_v2_archive", "matrix_v2_sim", "matrix_v2_workspace"]
    copies = {}
    receipts = []
    identifiers = set()
    for name in folders:
        directory = root / name
        proof = read(directory / "index.json")
        csv_path = directory / "measurements.csv"
        data = pd.read_csv(csv_path, float_precision="round_trip")
        if (
            len(data) != 240
            or proof["sha256"] != sha256_file(csv_path)
            or data.duplicated(["group", "method", "train_seed", "age_ms"]).any()
        ):
            raise ValueError("Invalid clock grid")
        old = "v2" not in name
        for row in data.itertuples():
            folder = root / row.path
            v = read(folder / "result.json")
            ident = v["identity"]
            score = v["score"]
            if (
                row.run_uid in identifiers
                or row.run_uid != ident["evidence"]["run_uid"]
                or v["input_agreement"] != row.checked
                or not v["software_only"]
                or v["position_age_ms"] != row.age_ms
                or row.submitted != score["accepted"]
                or not v["shutdown"]["transport_closed"]
                or ident["training_source"] != row.source
                or row.weight != ident["sha256"]
                or ident["seed"] != row.train_seed
                or ident["method"] != row.method
                or sha256_file(folder / "control.jsonl") != row.control_sha256
                or sha256_file(folder / "raw.csv") != row.raw_sha256
                or sha256_file(folder / "result.json") != row.receipt
            ):
                raise ValueError("Altered fake-device receipts")
            identifiers.add(row.run_uid)
            if (
                runs is not None
                and not (
                    (runs.best_sha256 == row.weight)
                    & (runs.group == row.group + "/" + row.source)
                    & (runs.train_seed == row.train_seed)
                    & (runs.method == row.method)
                ).any()
            ):
                raise ValueError("Unexpected Owner model")
            raw = list(
                pd.read_csv(folder / "raw.csv", float_precision="round_trip").itertuples(
                    index=False, name=None
                )
            )
            rows = [json.loads(line) for line in (folder / "control.jsonl").read_bytes().splitlines()]
            audited = score_attempt(rows, raw, Window(**score["window"]), ident, events=score["events"])
            if audited["evidence_errors"] or (audited != score and not (old and row.group == "relative")):
                raise ValueError("Bad rescore " + row.path)
            if old and row.group == "relative" and (row.submitted or row.status != "no_accepted_action"):
                raise ValueError("Misidentified scoring regression")
            key = (row.source, row.group, row.train_seed, row.method, row.age_ms)
            positions = [
                (
                    r["tick_id"],
                    r.get("q_measured_deg"),
                    r.get("q_candidate_deg"),
                    r.get("q_sent_deg"),
                    r.get("send_status"),
                    r.get("force_sequence"),
                    (r.get("student_prediction") or {}).get("delta_close_deg"),
                )
                for r in rows
            ]
            effect = (
                hashlib.sha256(json.dumps(positions).encode()).hexdigest(),
                row.raw_sha256,
                audited["accepted"],
                audited["status"],
                audited["primary"]["in_band"],
            )
            original = None
            if old:
                copies[key] = effect
            elif key in copies:
                original = copies[key] == effect
                if not original:
                    raise ValueError(
                        "Different simulated actuation or force after scoring change " + row.path
                    )
            receipts.append(
                {
                    **row._asdict(),
                    "file_set": name,
                    "verified_status": audited["status"],
                    "verified_accepted": audited["accepted"],
                    "verified_band": audited["primary"]["in_band"],
                    "verified_build_ms": audited["build_ms"],
                    "verified_complete": audited["complete"],
                    "projected_wire_sha256": effect[0],
                    "same_as_replay": original,
                }
            )
        print(name, "verified", len(data), flush=True)
    df = pd.DataFrame(receipts).drop(columns="Index")
    csv(df, out / ("matrix_original.csv" if before else "matrix.csv"))
    if not before:
        latest = df[df.file_set.str.startswith("matrix_v2")]
        if len(latest) != 720 or latest.same_as_replay.notna().sum() != 480:
            raise ValueError("Missing matched re-tests")
        csv(
            latest.groupby(["source", "group", "method"], as_index=False).agg(
                n=("run_uid", "size"),
                complete=("verified_complete", "sum"),
                received=("checked", "sum"),
                accepted=("verified_accepted", "sum"),
                built=("verified_build_ms", "count"),
                band=("verified_band", "mean"),
                diagnostic_N=("observed_mae_N", "mean"),
                peak_proposal_deg=("max_delta_deg", "max"),
                min_band=("verified_band", "min"),
                max_band=("verified_band", "max"),
            ),
            out / "matrix_means.csv",
        )
    return (
        df.groupby("file_set")[["checked", "submitted", "verified_accepted", "verified_complete"]]
        .sum()
        .to_dict("index")
    )


def field(root, out):
    d = root / "field/20261215-bottle-body-01"
    receipt = read(TASK / "field/field_receipt.json")
    if any(sha256_file(d / k) != h for k, h in receipt["originals"].items()):
        raise ValueError("Original physical evidence changed")
    guard = read(TASK / "field/guard.json")
    if (
        guard["sequence"] != receipt["first_low_reconstructed"]
        or guard["n_commands"] != 0
        or guard["source_control_sha256"] != receipt["originals"]["physical-01/trace/control.jsonl"]
    ):
        raise ValueError("Inconsistent read-only guard replay")
    checks = []
    from fv04_observed import audit
    from fv04_station_audit import timing

    paths = [q for q in sorted((root / "field").glob("*/*/execution.json")) if "draft" not in q.parent.name]
    trials = set()
    for path in paths:
        folder = path.parent
        session = folder.parent
        v = read(path)
        actual = folder.name == "physical-01"
        s = v["score"]
        if (
            v["physical"] != actual
            or v["identity"]["sha256"] != v["controller"]["policy"]["sha256"]
            or (v["identity"]["training_source"] == "pilot" and v["identity"]["sha256"] != receipt["weight"])
            or any(sha256_file(folder / "trace" / name) != sha for name, sha in v["stream_sha256"].items())
            or s["evidence_errors"]
        ):
            raise ValueError("Inconsistent attempted takeover")
        active = None
        if actual:
            if session in trials:
                raise ValueError("Duplicate physical session")
            trials.add(session)
            values = timing(session)
            active = values["movement_trials"]
            if active:
                verified = audit(root, session)
                original = read(session / "audited.json")
                if verified != {**original, "audit": revision()}:
                    raise ValueError("Unverified field audit")
                if session != d and original != read(
                    TASK / "field" / f"field_receipt_{session.name[-2:]}.json"
                ):
                    raise ValueError("Published and recorded field evidence differ")
            if session == d and (
                s["accepted"] or s["diagnostic"]["observed_mae_N"] is not None or v["window_pass"]
            ):
                raise ValueError("Invalid first handoff")
        checks.append(
            {
                "attempt_id": folder.relative_to(root / "field").as_posix(),
                "profile": v["controller"]["profile"],
                "motion_trials": active,
                "measured_mae_N": s["primary"]["observed_mae_N"],
                "longest_gap_ns": s["primary"]["longest_gap_ns"],
                "peak_left_N": s["primary"]["peak_left_N"],
                "peak_right_N": s["primary"]["peak_right_N"],
                "validated_complete_trace": v["validation"]["valid"],
                "reason": v.get("failure") or "|".join(s["failures"]),
                "kind": "hardware" if actual else "fake",
                "revision": v["code"],
                "weight": v["identity"]["sha256"],
                "controller": s["method"],
                "status": s["status"],
                "attempts": 1,
                "native": v["native"],
                "replay_equal": v["replay_equal"],
                "submissions": s["accepted"],
                "contact_ns": s["contact_ns"],
                "first_submit_ns": s["first_submit_ns"],
                "first_angle_ns": s["first_angle_ns"],
                "first_force_ns": s["diagnostic"]["first_force_ns"],
                "build_ms": s["build_ms"],
                "coverage": s["primary"]["coverage"],
                "band": s["primary"]["in_band"],
                "diagnostic_mae_N": s["diagnostic"]["observed_mae_N"],
                "window_pass": v["window_pass"],
                "force_pass": v["force_pass"],
                "receipt_sha256": sha256_file(folder / "execution.json"),
                **v["stream_sha256"],
            }
        )
    if trials != {q.parent for q in (root / "field").glob("*/physical-consumed.json")}:
        raise ValueError("Missing an attempted physical session")
    frame = pd.DataFrame(checks)
    csv(frame, out / "supported.csv")
    return (
        frame.groupby("kind")[["attempts", "motion_trials", "submissions", "window_pass", "force_pass"]]
        .sum()
        .to_dict("index")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local", type=Path, required=True)
    args = parser.parse_args()
    root, out, local = args.root, args.out, args.local
    torch.set_num_threads(1)
    if out.exists() or local.exists():
        raise FileExistsError("Choose unused report destinations")
    out.mkdir(parents=True)
    local.mkdir(parents=True)
    results = {
        "analysis_revision": revision(),
        "local_evidence_root": "outputs/fv04",
        "release": sha256_file(root / "sealed/release.json"),
    }

    def done(key, value):
        results[key] = value
        print(key, value, flush=True)

    release = verify_pin(root)
    done("sealed_code", read(root / "sealed/opened.json")["commit"])
    from fv04_fast_report import export as export_fast, training_sets

    runs = training(root, out, release, training_sets())
    done("fits", len(runs))
    done("updates", int(runs.last_updates.sum()))
    done("training_seconds_cumulative", float(runs.training_seconds.sum()))
    done("checkpoints", 3 * len(runs))
    done("max_reload_difference_deg", float(runs.filter(regex="_max_reload_deg$").max().max()))
    trial_table, audit = trials(root, local, runs)
    simulation(trial_table, audit, out, local)
    done("simulation", trial_table.groupby("suite").size().to_dict())
    done("new_trace_files", int(audit[audit.n == 960].trace_sha256.nunique()))
    done("diagnostic_interventions", diagnostics(root, out, local, runs))
    done("extension", extended(root, out, local, runs))
    done("factorial", crossed_factors(root, out, local, runs))
    done("recording_level_predictions", offline_checks(root, out, runs))
    done("owner_and_host", controls(root, out))
    done("age_recheck", matrix(root, out, runs))
    done("supported_receipts_physical_and_mock", field(root, out))
    from fv04_limits import limits as verify_second

    done("second_call_action_diagnostics", verify_second(root, out, local))
    from fv04_bench_audit import export as audit_starts

    done("startup", audit_starts(root, out, runs, csv))
    from fv04_age_probe import probe
    from fv04_station_audit import station_audit

    done("chronology", station_audit(root, out))
    done("timing_sensitivity", probe(root, out))
    done("open", export_fast(root, out, local, runs, csv))
    from fv04_bottles_audit import export as check_bottles
    from fv04_host_latency import reconcile as check_latency
    from fv04_station_compare import export as compare_station
    from fv04_transfer_report import export as export_transfer

    done("transfer", export_transfer(root, out, local, runs, csv))
    done("paired_latency", check_latency(root, out, csv))
    done("fields_complete", compare_station(root, out, csv))
    done("bottles", check_bottles(root, out, csv))
    results["large_results"] = {
        p.name: {"sha256": sha256_file(p), "bytes": p.stat().st_size}
        for p in sorted(local.glob("*"))
        if p.is_file()
    }
    results["tables_sha256_lf"] = {
        p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if p.suffix in (".csv", ".json")
        else sha256_file(p)
        for p in sorted(out.iterdir())
        if p.is_file()
    }
    save_json(out / "evidence.json", results)


if __name__ == "__main__":
    main()
