"""Rebuild the two development searches, independent handoffs and paired endpoint tables without I/O to devices."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from fv04_bench import ROOT, revision, save_json
from fv04_bottles_audit import window_checks
from fv04_observed import read
from fv04_regrasp import CAL_DIGEST, GOALS, PAIRS, TUNE_DIGEST, WEIGHTS, handoff, mock_ready, plan

from lerobot.force_student.fv04_scoring import first_interruption, native_limits
from lerobot.force_student.fv04_station import digest, verify_stage
from lerobot.force_student.pilot_data import sha256_file

MINIMUM = 0.10
BAND = 0.25
LIMIT = 14.709975
ARM = ("fixed", "adaptive", "MLP-Summary", "MLP-History")
PAIRED = (
    ("MLP-History", "MLP-Summary"),
    ("MLP-Summary", "adaptive"),
    ("MLP-History", "adaptive"),
    ("adaptive", "fixed"),
    ("MLP-Summary", "fixed"),
    ("MLP-History", "fixed"),
)
RETURN_CODE = "a90b41cf503161e99110d76d3c3518078ddfd154"
FROZEN = "7b02a2b9d3ccefb0d93a9513405413ae867da172"
SCHEDULE = ("case", "contact", "goal_N", "gap", "surface", "position_age_ms", "pulse", "noise_seed")


def emit(frame, file):
    """Canonical ordering of rows is set by the caller."""
    if not len(frame):
        raise ValueError("Empty result")
    frame.to_csv(
        file,
        index=False,
        lineterminator="\n",
        float_format="%.15g",
        compression={"method": "gzip", "mtime": 0} if file.name.endswith(".gz") else None,
    )


def verify_arrays(d, path):
    """Recompute the metrics on 1,199 bracketed intervals and separate window / full peaks."""
    n = len(d)
    with np.load(path, allow_pickle=False) as a:
        valid, covered, raw = a["valid"], a["recorded"], a["raw"].astype(float)
        target = d.goal_N.to_numpy()[:, None]
        if raw.shape != (n, 1200, 2) or not np.isfinite(raw).all() or (valid & ~covered).any():
            raise ValueError("Unverified sensor window")
        for mask in (valid, covered):
            if ((~mask[:, :-1]) & mask[:, 1:]).any():
                raise ValueError("Non-prefix score")
        known = valid[:, :-1] & valid[:, 1:]
        error = np.abs(raw.mean(2) - target)
        inside = valid & (error <= BAND)
        band = (known & inside[:, :-1]).sum(1) / 1200
        live = known.sum(1)
        accrual = np.where(known, error[:, :-1], LIMIT)
        sequence = np.arange(1, 1201)[None, :] * 0.0025 - 0.0002
        before = sequence < (1.8 - a["onset"][:, None] * 0.0025 - 0.0002)

        def sustained(where):
            prefix = np.column_stack((np.zeros(n, dtype=np.int32), np.cumsum(where, axis=1, dtype=np.int32)))
            return np.any(prefix[:, 161:] - prefix[:, :-161] == 161, axis=1)

        any400 = sustained(inside)
        early400 = sustained(inside & before)
        full_peak = np.where(covered, raw.max(2), 0).max(1)
        legal_peak = np.where(valid, raw.max(2), 0).max(1)
        d["peak_legal_N"] = legal_peak
        d["truncated"] = valid.sum(1) < covered.sum(1)
        d["n_paired_intervals"] = live
        d["stroke_actual_deg"] = np.abs(np.diff(a["q"], axis=1)).sum(1)
        d["n_reference_reversals"] = ((a["delta"][1:] * a["delta"][:-1]) < 0).sum(0)
        delta, eligible = a["delta"], a["active"]
        for name, val in {
            "band": band,
            "coverage": live / 1200,
            "mae_N": accrual.mean(1),
            "initial_N": accrual[:, :240].mean(1),
            "hold_N": accrual[:, 400:].mean(1),
            "observed_N": np.divide(
                np.where(known, error[:, :-1], 0).sum(1), live, out=np.full(n, np.nan), where=live > 0
            ),
            "peak_N": full_peak,
            "peak_delta_deg": np.abs(delta).max(0),
            "travel_deg": np.abs(delta).sum(0),
            "decisions": eligible.sum(0),
            "clips": (eligible & (np.abs(delta - a["proposed"]) > 1e-8)).sum(0),
        }.items():
            np.testing.assert_allclose(
                val, d[name], atol=2e-6, rtol=2e-7, equal_nan=True, err_msg=f"{path.name} {name}"
            )
        valid_force = (band >= 0.80) & (live >= 1140) & ~d.stops.to_numpy() & ~d.low_pair.to_numpy()
        for name, val in {
            "field_band_pass": any400 & valid_force,
            "built": early400,
            "any_settled": any400,
            "complete": ~(d.stops | d.low_pair),
            "passed": early400 & valid_force,
            "end_stable": inside[:, -161:].all(1),
        }.items():
            np.testing.assert_array_equal(val, d[name])
        if ((full_peak >= LIMIT) & ~d.stops).any() or (d.changed > d.multipliers).any():
            raise ValueError("Inconsistent sensor protection or gain changes")
        if "dynamic_transition" in a.files:
            np.testing.assert_array_equal(a["dynamic_transition"], d.trigger_raw)
        # Same weighting and control sequence can be repeated by different searches.
        key = hashlib.sha256()
        for field in ("raw", "valid", "recorded", "delta", "proposed", "active", "q", "reference"):
            key.update(np.ascontiguousarray(a[field]).tobytes())
        return key.hexdigest()


def audit_sim(root, out):
    """Recompute each assigned development panel against its immutable hashes and plant streams."""
    files = []
    tables = []
    axes = {}
    allkeys = {}
    for label, source, index, expected in (
        ("narrow", "response-dev", "complete.json", 58),
        ("joint", "response-guard-v2", "index.json", 78),
    ):
        base = root / "bottles" / source
        doc = read(base / index)
        if len(doc["receipts"]) != expected:
            raise ValueError("Missing scheduled policy")
        for name, sha in doc["files"].items():
            if sha != sha256_file(base / name):
                raise ValueError(f"Mismatch in {name}")
        gains = read(base / "gains.json")
        if label == "joint" and sha256_file(base / "gains.json") != TUNE_DIGEST:
            raise ValueError("Different tuning")
        if label == "narrow":
            if sha256_file(base / "adaptive.json") != CAL_DIGEST:
                raise ValueError("Different reference")
            shutil.copyfile(base / "age_queries.csv", out / "reference_observations.csv")
        keys = pd.DataFrame(gains["grid"])
        if len(keys) != 128:
            raise ValueError("Unbalanced search")
        for side, z in keys.groupby("method" if label == "narrow" else "group"):
            if len(z) != 64 or z[["kp", "ki"]].duplicated().any():
                raise ValueError("Duplicated search rows")
            winner = min(z.to_dict("records"), key=lambda q: q["key"])
            if [winner["kp"], winner["ki"]] != gains["selected"][side]:
                raise ValueError("Wrong ordering")
            if label == "joint" and tuple(gains["selected"][side]) != PAIRS[side]:
                raise ValueError("Different winner")
        emit(keys, out / (label + "_grid.csv"))
        for rec in doc["receipts"]:
            name = rec["name"]
            path = base / (name + ".csv")
            arr = base / (name + ".npz")
            weighted = rec.get("weight", rec.get("source"))
            sha1, sha2 = sha256_file(path), sha256_file(arr)
            if sha1 != rec.get("scores", rec.get("csv")) or sha2 != rec.get("arrays", rec.get("npz")):
                raise ValueError("Study files were changed")
            scenario = rec.get("scenario", "loading")
            frame = pd.read_csv(path)
            if (
                len(frame) != (432 if scenario == "loading" else 320)
                or not frame.group.eq(rec["group"]).all()
                or not frame.method.eq(rec["method"]).all()
                or not frame["seed" if "seed" in frame else "train_seed"].eq(rec["seed"]).all()
                or not frame["source_sha256" if "source_sha256" in frame else "source"].eq(weighted).all()
                or not frame.clock.eq("v2").all()
                or not frame.pulse.eq(0).all()
            ):
                raise ValueError("Mismatched source, settings or length")
            if (
                rec["group"] == "aligned/open_b"
                and rec["method"] in WEIGHTS
                and rec["seed"] == 42
                and WEIGHTS[rec["method"]][1] != weighted
            ):
                raise ValueError("Wrong frozen checkpoint")
            descriptors = frame[list(SCHEDULE)]
            if descriptors.duplicated().any():
                raise ValueError("Duplicate simulation settings")
            if scenario not in axes:
                axes[scenario] = descriptors
            pd.testing.assert_frame_equal(axes[scenario], descriptors)
            fingerprint = verify_arrays(frame, arr)
            repeated = allkeys.get(fingerprint)
            allkeys.setdefault(fingerprint, label + "/" + name)
            files.append(
                {
                    "experiment": label,
                    "code": gains["code"],
                    "path": source + "/" + name,
                    "source": weighted,
                    "n": len(frame),
                    "metric_csv": sha1,
                    "arrays": sha2,
                    "trajectory": fingerprint,
                    "duplicate_of": repeated,
                }
            )
            if "seed" in frame:
                frame = frame.rename(columns={"seed": "train_seed"})
            frame = frame.drop(columns=["source_sha256", "source"], errors="ignore")
            frame = frame.assign(
                experiment=label, scenario=scenario, receipt=label + "/" + name, repeat=repeated is not None
            )
            tables.append(frame)
            print(label, name, len(frame), "verified", flush=True)
    d = pd.concat(tables, ignore_index=True)
    emit(pd.DataFrame(files), out / "simulation_files.csv")
    emit(d, out / "simulation_trials.csv.gz")
    return d


def sim_tables(d, out):
    """Keep repeated streams and give common-noise differences within each panel."""

    def stats(data, by):
        return (
            data.groupby(by, dropna=False, sort=True)
            .agg(
                n=("case", "size"),
                contacts=("contact", "nunique"),
                stop=("stops", "sum"),
                low=("low_pair", "sum"),
                complete=("complete", "sum"),
                built=("built", "sum"),
                passed=("passed", "sum"),
                field_band_pass=("field_band_pass", "sum"),
                stable_end=("end_stable", "sum"),
                planned_N=("mae_N", "mean"),
                observed_N=("observed_N", "mean"),
                hold_N=("hold_N", "mean"),
                band=("band", "mean"),
                coverage=("coverage", "mean"),
                early_N=("initial_N", "mean"),
                entered_s=("first_entry_s", "median"),
                confirm_s=("built_s", "median"),
                peak_N=("peak_N", "max"),
                peak_scored_N=("peak_legal_N", "max"),
                triggered=("triggered", "sum"),
                clipped=("clips", "sum"),
                estimated=("estimates", "sum"),
                usable=("usable", "sum"),
                active_multiplier=("multipliers", "sum"),
                effective=("changed", "sum"),
                decisions=("decisions", "sum"),
                mean_deg=("travel_deg", "mean"),
                max_deg=("travel_deg", "max"),
                max_actual_travel_deg=("stroke_actual_deg", "max"),
                mean_reversals=("n_reference_reversals", "mean"),
                max_delta_deg=("peak_delta_deg", "max"),
                duplicated_windows=("repeat", "sum"),
            )
            .reset_index()
        )

    base = ["experiment", "scenario", "group", "method", "train_seed"]
    emit(stats(d, base), out / "simulation_summary.csv")
    emit(stats(d, base + ["goal_N", "kind"]), out / "simulation_conditions.csv")
    t = d.loc[
        (d.experiment == "joint")
        & ((d.method == "joint") | ((d.group == "aligned/open_b") & (d.train_seed == 42)))
    ].copy()
    t["role"] = t.method.where(t.method != "joint", t.group)
    if set(t.role) != set(ARM) or t.duplicated(["case", "scenario", "role"]).any():
        raise ValueError("Incomplete paired roles")
    wide = []
    for suite, x in t.groupby("scenario", sort=True):
        by = {k: g.set_index("case").sort_index() for k, g in x.groupby("role")}
        for arm_l, arm_r in PAIRED:
            left, right = by[arm_l], by[arm_r]
            pd.testing.assert_frame_equal(left[list(SCHEDULE)[1:]], right[list(SCHEDULE)[1:]])
            z = left[list(SCHEDULE)[1:]].assign(scenario=suite, left=arm_l, right=arm_r)
            for col in (
                "band",
                "mae_N",
                "peak_N",
                "passed",
                "field_band_pass",
                "travel_deg",
                "hold_N",
                "initial_N",
                "low_pair",
            ):
                z[col] = left[col].astype(float) - right[col].astype(float)
            wide.append(z.reset_index())
    diffs = pd.concat(wide, ignore_index=True)
    emit(diffs, out / "frozen_sim_pairs.csv.gz")
    summary = (
        diffs.groupby(["scenario", "left", "right"])
        .agg(
            cases=("case", "size"),
            profiles=("contact", "nunique"),
            band=("band", "mean"),
            planned_N=("mae_N", "mean"),
            hold_N=("hold_N", "mean"),
            initial_N=("initial_N", "mean"),
            mean_peak_N=("peak_N", "mean"),
            passes=("passed", "sum"),
            field_passes=("field_band_pass", "sum"),
            mean_travel_deg=("travel_deg", "mean"),
            low_pairs=("low_pair", "sum"),
            over5pp=("band", lambda a: (a >= 0.05).sum()),
            under5pp=("band", lambda a: (a <= -0.05).sum()),
        )
        .reset_index()
    )
    emit(summary, out / "frozen_sim_differences.csv")


def grouped(d):
    """Count every visit. Keep force, full evidence and joint endpoint denominators distinct."""
    return (
        d.groupby(["method", "slot", "target_N"], sort=True)
        .agg(
            attempts=("number", "size"),
            accepted=("accepted", "sum"),
            complete=("complete", "sum"),
            force_pass=("passed", "sum"),
            qualified=("qualified", "sum"),
            band=("band", "mean"),
            mean_observed_N=("mae_N", "mean"),
            evaluable=("mae_N", "count"),
            mean_feedback_N=("diagnostic_N", "mean"),
            high_left_N=("peak_left", "max"),
            high_right_N=("peak_right", "max"),
            coverage=("coverage", "mean"),
            changed=("changed_after_limits", "sum"),
            estimates=("estimates", "sum"),
            usable=("usable", "sum"),
            fallback=("fallback", "sum"),
            clips=("clipped", "sum"),
        )
        .reset_index()
    )


def pair_rows(d):
    """Pair by randomized four-way block and retain opposite outcomes and missing estimates."""
    rows = []
    for (slot, goal, cycle, block), z in d.groupby(["slot", "target_N", "cycle", "block"]):
        if z.method.duplicated().any():
            raise ValueError("Repeated role within block")
        g = z.set_index("method")
        for left, right in PAIRED:
            if left not in g.index or right not in g.index:
                continue
            arm_l, arm_r = g.loc[left], g.loc[right]
            rows.append(
                {
                    "block": block,
                    "cycle": cycle,
                    "slot": slot,
                    "goal_N": goal,
                    "left": left,
                    "right": right,
                    "left_id": arm_l.station,
                    "right_id": arm_r.station,
                    "band": arm_l.band - arm_r.band,
                    "observed_N": arm_l.mae_N - arm_r.mae_N,
                    "diagnostic_N": arm_l.diagnostic_N - arm_r.diagnostic_N,
                    "coverage": arm_l.coverage - arm_r.coverage,
                    "both_complete": arm_l.complete and arm_r.complete,
                    "force_pass_diff": int(arm_l.passed) - int(arm_r.passed),
                    "left_force_pass": arm_l.passed,
                    "right_force_pass": arm_r.passed,
                    "pass_diff": int(arm_l.qualified) - int(arm_r.qualified),
                    "left_pass": arm_l.qualified,
                    "right_pass": arm_r.qualified,
                }
            )
    return pd.DataFrame(rows)


def endpoint_tables(d, out, prefix):
    """Export trajectories by attempt, cell and block with the fixed five-point margin."""
    for f in [
        "clipped",
        "estimates",
        "usable",
        "changed_after_limits",
        "fallback",
        "diagnostic_N",
        "peak_left",
        "peak_right",
        "mae_N",
    ]:
        if f not in d:
            d[f] = np.nan
    emit(d, out / (prefix + "_attempts.csv"))
    emit(grouped(d), out / (prefix + "_cells.csv"))
    x = pair_rows(d)
    if len(x):
        emit(x, out / (prefix + "_paired.csv"))
        m = (
            x.groupby(["left", "right"])
            .agg(
                paired_blocks=("band", "size"),
                both_complete=("both_complete", "sum"),
                mean_band=("band", "mean"),
                median_band=("band", "median"),
                min_band=("band", "min"),
                max_band=("band", "max"),
                over5pp=("band", lambda a: (a >= 0.05).sum()),
                under5pp=("band", lambda a: (a <= -0.05).sum()),
                positive=("band", lambda a: (a > 0).sum()),
                mean_mae_wins=("observed_N", lambda a: (a < 0).sum()),
                force_left_only=("force_pass_diff", lambda a: (a > 0).sum()),
                force_right_only=("force_pass_diff", lambda a: (a < 0).sum()),
                pass_left_only=("pass_diff", lambda a: (a > 0).sum()),
                pass_right_only=("pass_diff", lambda a: (a < 0).sum()),
                observed_N=("observed_N", "mean"),
                observed_pairs=("observed_N", "count"),
                diagnostic_N=("diagnostic_N", "mean"),
            )
            .reset_index()
        )
        emit(m, out / (prefix + "_differences.csv"))


def audit_station(root, site, out, physical, *, version=FROZEN, run_name=None):
    """Reconcile the original and supplemental fixtures or the manually unloaded attempts."""
    lock = read(site / "lock.json")
    if (
        lock["code"] != version
        or lock["order"] != plan()
        or lock["targets"] != GOALS
        or digest(lock["weights"]) != digest(WEIGHTS)
        or digest(lock["methods"]) != digest(PAIRS)
    ):
        raise ValueError("Mismatched controls")
    batch = read(site / "onsite.json") if physical else None
    if physical and (
        batch["lock"] != sha256_file(site / "lock.json")
        or batch["code"] != lock["code"]
        or not batch["authorization_source"].strip()
    ):
        raise ValueError("Missing authorization")
    rows = []
    supplemental = []
    for row in lock["order"]:
        d = site / row["station"]
        if not d.exists():
            if not physical:
                raise ValueError("Missing initial software fixture")
            continue
        path = d / "physical-01" if physical else d
        file = path / "execution.json"
        ev = {
            "accepted": 0,
            "band": 0.0,
            "coverage": 0.0,
            "status": "not_started",
            "complete": False,
            "passed": False,
        }
        if file.exists():
            v = read(file)
            if v["code"] != lock["code"] or v["physical"] != physical:
                raise ValueError("Invalid result source")
            if "score" in v and not v["score"]["evidence_errors"]:
                ev = window_checks(
                    root,
                    path,
                    row["slot"],
                    row["target_N"],
                    row["method"],
                    row["cycle"],
                    physical=physical,
                    development=True,
                )
                s = v["score"]
                ev.update(
                    first_ms=(s["first_submit_ns"] - s["primary"]["start_ns"]) / 1e6
                    if s["first_submit_ns"]
                    else None,
                    settled_ms=s["build_ms"],
                    interrupted=s["within_window_fault"],
                    intervention_internal=s["intervention"],
                    diagnostic_coverage=s["diagnostic"]["coverage"],
                    diagnostic_left_N=s["diagnostic"]["peak_left_N"],
                    diagnostic_right_N=s["diagnostic"]["peak_right_N"],
                )
                if not s["accepted"]:
                    ev["band"] = 0.0
                    ev["diagnostic_N"] = ev["mae_N"] = np.nan
            else:
                ev.update(
                    reason=str(
                        v.get("failure") or v.get("trace_error") or v.get("score", {}).get("evidence_errors")
                    ),
                    receipt=sha256_file(file),
                )
        if not physical:
            ev["qualified"] = ev["passed"]
            chosen = mock_ready(site, row, read(d / "preflight.json"))
            ev["accepted_rehearsal"] = sha256_file(chosen)
            for proof in sorted(site.glob("supplement*/" + row["station"] + "/proof.json")):
                sub = window_checks(
                    root,
                    proof.parent,
                    row["slot"],
                    row["target_N"],
                    row["method"],
                    row["cycle"],
                    physical=False,
                    development=True,
                )
                if read(proof)["receipt"] != sub["receipt"]:
                    raise ValueError("Changed supplement")
                supplemental.append({**row, **sub, "series": proof.parent.parent.name})
        else:
            obs = read(d / "observed.json") if (d / "observed.json").exists() else {}
            closed = read(d / "closed.json") if (d / "closed.json").exists() else {}
            ok = all(
                closed.get(k) is True for k in ("closed", "disabled", "reviewed", "resources_released")
            ) and (
                obs.get("normal") is True and obs.get("unloaded") is True and obs.get("intervention") is False
            )
            if ok:
                handoff(d, row, batch)
            if "return_limits" in lock and ok:
                from fv04_unload import review_opening

                ev.update(review_opening(d))
            ev.update(
                qualified=bool(ev["passed"] and ok),
                normal=obs.get("normal"),
                intervention=obs.get("intervention"),
                unloaded=obs.get("unloaded"),
                disabled=closed.get("disabled"),
                after_N=closed.get("after_N"),
                operator_stop=closed.get("operator_stop"),
                before_deg=closed.get("before_deg"),
                active_claim=(d / "owner-claimed.json").exists(),
                post_received=(d / "post-stop.json").is_file(),
                local_decision=(d / "local-ready.json").is_file(),
                return_clicked=(d / "opening-01/request.json").is_file(),
                return_received=(d / "opening-01/closed.json").is_file(),
                stop_latched=(d / "STOP").exists(),
            )
        rows.append({**ev, **row})
    if not rows:
        return {}
    table = pd.DataFrame(rows)
    if physical and not (site / "STOP").exists():
        for stage in (32, 48):
            if len(rows) >= stage:
                verify_stage(site, stage)
    key = run_name or ("physical" if physical else "fixture")
    endpoint_tables(table, out, key)
    if supplemental:
        emit(pd.DataFrame(supplemental), out / (key + "_supplement.csv"))
    return {
        "version": lock["code"],
        "lock": sha256_file(site / "lock.json"),
        "attempts": len(table),
        "complete": int(table.complete.sum()),
        "force_pass": int(table.passed.sum()),
        "qualified": int(table.qualified.sum()),
        "submissions": int(table.accepted.sum()),
        "supplements_not_added": len(supplemental),
    }


def open_records(root, out, site, *, key="frozen-return-01", nominal=RETURN_CODE, prefix="opening"):
    """Verify separate Owner traces for the positioning fixtures and the first manual return."""
    from fv04_unload import MOCK_STARTS, RETURN_LIMITS, OpeningPosition, verify_return

    folder = root / "bottles" / key
    doc = read(folder / "opening.json")
    if doc["version"] != nominal:
        raise ValueError("Different return version")
    results = []
    for x, case in zip(doc["cases"], MOCK_STARTS, strict=True):
        d = folder / "opening" / x["name"]
        result = read(d / "return.json")
        if (
            not result["valid"]
            or result["physical"]
            or result["code"] != nominal
            or sha256_file(d / "return.json") != x["sha256"]
        ):
            raise ValueError("Unverified position rehearsal")
        ok = verify_return(d / "trace", OpeningPosition(measured_deg=case[0], **RETURN_LIMITS), False)
        if not ok["reached"] or any(result[k] != v for k, v in ok.items()):
            raise ValueError("Altered rehearsal")
        results.append({**x, **ok, "start_deg": case[0], "load_N": case[1], "k": case[2], "tau": case[3]})
    emit(pd.DataFrame(results), out / (prefix + "_mock.csv"))
    if site is not None:
        returns = []
        for row in plan():
            dest = site / row["station"] / "opening-01"
            if not dest.exists():
                continue
            motion = read(dest / "return.json") if (dest / "return.json").exists() else {}
            closed = read(dest / "closed.json") if (dest / "closed.json").exists() else {}
            end = closed.get("state", {})
            returns.append(
                {
                    **row,
                    "claimed": (dest / "owner-claimed.json").exists(),
                    "record": closed.get("motion"),
                    "independent_post": closed.get("after"),
                    "independent_pre": closed.get("before"),
                    "disabled": end.get("observed_seven_disabled"),
                    "observations": end.get("pairs"),
                    "residual_mean_N": end.get("mean_N"),
                    "observed_post_deg": end.get("deg"),
                    "last_measured_deg": motion.get("last_deg"),
                    "reached": motion.get("reached", False),
                    "confirmed": bool(end.get("observed_seven_disabled") and motion.get("valid")),
                    **{
                        k: motion.get(k)
                        for k in (
                            "submitted",
                            "control_ms",
                            "stroke_deg",
                            "last_wire_deg",
                            "largest_inward_step_deg",
                            "fault_rows",
                            "released",
                        )
                    },
                }
            )
        if returns:
            emit(pd.DataFrame(returns), out / "opening_physical.csv")
    return len(results)


def actual_response(d, score, row):
    """Retrospective only. Joint positions at touch are proxied by the next real control read."""
    trace = d / "physical-01/trace"
    control = [json.loads(line) for line in (trace / "control.jsonl").read_bytes().splitlines()]
    force = [json.loads(line) for line in (trace / "raw_force.jsonl").read_bytes().splitlines()]
    w = score["primary"]
    start, end = w["start_ns"], w["end_ns"]
    flags = [r for r in control if r.get("fv04_terminal_watch")]
    watch = flags[0]["fv04_terminal_watch"] if flags else {}
    values = [
        (
            x["sequence"],
            x["timestamp_ns"],
            x["arrival_timestamp_ns"],
            x["values"]["left.normal_force"],
            x["values"]["right.normal_force"],
        )
        for x in force
        if x["is_valid"]
    ]
    guard = native_limits(read(trace / "manifest.json")["metadata"], force)
    cut, _ = first_interruption(control, values, guard, start, end, score["reset_ns"])
    stop = min(end, cut if cut is not None else end)
    a = [x for x in force if x["is_valid"] and start < x["timestamp_ns"] <= x["arrival_timestamp_ns"] <= stop]
    ts = np.array([x["timestamp_ns"] for x in a], np.int64)
    lf, rf = (np.array([x["values"][key + ".normal_force"] for x in a]) for key in ("left", "right"))
    observed = (lf + rf) / 2
    n = len(a)
    if n < 2 or (np.diff(ts) <= 0).any():
        raise ValueError("No timed post-contact force")
    valid = [q for q in control if q["q_measured_deg"] is not None and q.get("joint_receive_timestamp_ns")]
    first = next(q for q in valid if q["joint_receive_timestamp_ns"] >= score["contact_available_ns"])
    proposed = [
        q
        for q in control
        if q.get("send_status") == "submitted"
        and q["q_sent_deg"] is not None
        and score["first_submit_ns"] <= q["send_end_ns"] <= end
    ]
    last = proposed[-1]
    travel = sum(abs(q["q_sent_deg"] - q["q_prev_sent_deg"]) for q in proposed)
    q_actual = np.array(
        [q["q_measured_deg"] for q in valid if start <= q["joint_receive_timestamp_ns"] <= end]
    )
    times = np.array([q["joint_receive_timestamp_ns"] for q in valid])
    angles = np.array([q["q_measured_deg"] for q in valid])
    i0 = 0
    largest = None
    for j in range(1, n):
        while ts[j] - ts[i0] > 20_000_000:
            i0 += 1
        if i0 < j:
            i = i0 + np.argmax(observed[i0:j])
            if largest is None or observed[i] - observed[j] > largest[0]:
                largest = (observed[i] - observed[j], i, j)
    delta, i, j = largest

    # Use sensor-timed intervals for stage diagnostics. Never interpolate over >10 ms.
    def stats(left, right):
        duration = np.maximum(0, np.minimum(ts[1:], right) - np.maximum(ts[:-1], left))
        duration[np.diff(ts) > score["window"]["max_gap_ns"]] = 0
        weight = duration.sum()
        err = np.abs(observed[:-1] - row["target_N"])
        return (
            np.dot(err, duration) / weight if weight else np.nan,
            weight / (right - left),
            duration[err <= score["window"]["band_n"]].sum() / (right - left),
        )

    movement = last["q_sent_deg"] - proposed[0]["q_prev_sent_deg"]
    if len(proposed) != score["accepted"]:
        raise ValueError("Not all qualified feedback decisions are represented")
    changes = [q for q in proposed if q.get("adaptive_ip", {}).get("new_estimate")]
    first_change = next(
        (q for q in proposed if abs(q.get("adaptive_ip", {}).get("multiplier", 1.0) - 1.0) > 1e-10), None
    )
    times_to_delta = np.array([(q["send_end_ns"] - q["decision_anchor_ns"]) / 1e6 for q in proposed])
    sides = np.where(
        observed[:-1] < row["target_N"] - score["window"]["band_n"],
        -1,
        np.where(observed[:-1] > row["target_N"] + score["window"]["band_n"], 1, 0),
    )
    wt = np.diff(ts)
    wt[wt > score["window"]["max_gap_ns"]] = 0
    below = wt[sides == -1].sum() / (end - start)
    above = wt[sides == 1].sum() / (end - start)
    np.testing.assert_allclose(
        [*stats(start, end), below + above],
        [w["observed_mae_N"], w["coverage"], w["in_band"], w["coverage"] - w["in_band"]],
        atol=1e-10,
        rtol=0,
    )
    metrics = {
        "touch_interpolated_deg": np.interp(score["contact_ns"], times, angles),
        "first_estimate_ms": ((changes[0]["decision_anchor_ns"] - start) / 1e6 if changes else None),
        "first_scaling_ms": (first_change["decision_anchor_ns"] - start) / 1e6
        if first_change is not None
        else None,
        "above": above,
        "below": below,
        "missing": 1 - w["coverage"],
        "decision_to_send_p50_ms": np.median(times_to_delta),
        "decision_to_send_p95_ms": np.quantile(times_to_delta, 0.95),
        "decision_to_send_max_ms": max(times_to_delta),
        "post_settle_departures": w["excursions"],
        "returned_to_band": w["recoveries"],
        "recovery_average_ms": np.mean(w["recovery_ms"]) if w["recovery_ms"] else None,
        "source_end_margin_ms": (end - stop) / 1e6,
        "touch_read_deg": first["q_measured_deg"],
        "touch_delay_ms": (first["joint_receive_timestamp_ns"] - score["contact_available_ns"]) / 1e6,
        "impulse_drop20_N": delta,
        "dip_begin_ms": (ts[i] - start) / 1e6,
        "dip_end_ms": (ts[j] - start) / 1e6,
        "dip_from_N": observed[i],
        "dip_to_N": observed[j],
        "dip_left_N": lf[i] - lf[j],
        "dip_right_N": rf[i] - rf[j],
        "dip_max_interval_ms": max(np.diff(ts[i : j + 1])) / 1e6,
        "approx_dip_motion_deg": np.interp(ts[j], times, angles) - np.interp(ts[i], times, angles),
        "travel_reference_deg": travel,
        "travel_measured_deg": np.abs(np.diff(q_actual)).sum(),
        "net_reference_deg": movement,
        "final_read_deg": q_actual[-1],
        "peak_mean_N": observed.max(),
        "left_minus_right_N": (lf - rf).mean(),
        "end_margin_ms": (end - last["send_end_ns"]) / 1e6,
        "watch": bool(watch),
        "watch_available_ms": watch.get("available_ns", np.nan) / 1e6,
        "examined_after_due": bool(watch and watch["examined_ns"] >= watch["scheduled_ns"]),
        "watch_after_scheduled_ms": (watch["examined_ns"] - watch["scheduled_ns"]) / 1e6 if watch else None,
        "student_unsubmitted_predictions": sum(
            1 for q in control if q.get("student_prediction") and q["send_status"] != "submitted"
        ),
        "student_submitted_predictions": sum(1 for q in proposed if q.get("student_prediction")),
        "teacher_rows": sum(int(r["teacher_active"]) for r in control),
        "teacher_labels": sum(int(r["label_valid"]) for r in control),
    }
    for prefix, lb, ub in [
        ("early", start, start + 600_000_000),
        ("middle", start + 600_000_000, end - 1_000_000_000),
        ("last", end - 1_000_000_000, end),
    ]:
        metrics[prefix + "_N"], metrics[prefix + "_coverage"], metrics[prefix + "_band"] = stats(lb, ub)
    return metrics


def cycle_metrics(d, row, index, checked):
    """Keep independent positioning and feedback outcomes separate, including the interrupted hold."""
    record = read(d / "physical-01/execution.json")
    score = record["score"]
    start = score["primary"]["start_ns"]
    closed = read(d / "closed.json")
    if row["number"] == 14:
        if (
            checked["complete"]
            or checked["passed"]
            or score["accepted"] != 148
            or not score["within_window_fault"]
            or (d / "opening-01").exists()
            or not closed["disabled"]
        ):
            raise ValueError("V14 failed hold must have no opening")
        return {
            **checked,
            **row,
            "ordinal": index,
            "primary_start_ns": start,
            "intervention_internal": score["intervention"],
            "first_ms": (score["first_submit_ns"] - start) / 1e6,
            "entry_ms": (score["primary"]["entry_ns"] - start) / 1e6,
            "settled_ms": score["build_ms"],
            "overshoot_N": score["primary"]["overshoot_N"],
            "longest_gap_ms": score["primary"]["longest_gap_ns"] / 1e6,
            "diagnostic_coverage": score["diagnostic"]["coverage"],
            "diagnostic_left_N": score["diagnostic"]["peak_left_N"],
            "diagnostic_right_N": score["diagnostic"]["peak_right_N"],
            "qualified": False,
            "before_deg": closed["before_deg"],
            "after_deg": closed["after_deg"],
            "after_N": closed["after_N"],
            "opening_verified": False,
            "opening_commanded": 0,
            "repositioned_between_cycles": False,
            "operator_per_row": False,
        }
    post = read(d / "opening-01/unload-after.json")
    end = read(d / "opening-01/return.json")
    opening = d / "opening-01/closed.json"
    allowed = opening.is_file()
    values = post["raw_force"]
    if (
        not checked["complete"]
        or checked["accepted"] != score["accepted"]
        or not post["final_disabled_observed"]
        or post["motor_commands"]
        or post["cleanup_errors"]
        or not post["angle_resources_released"]
        or not post["force_resources_released"]
        or not all(y["is_valid"] for y in values)
        or not end["valid"]
        or (row["number"] == 2) == allowed
        or not closed["disabled"]
        or not closed["closed"]
    ):
        raise ValueError("Mismatched handoff")
    n = values[-1]["timestamp_ns"]
    timing = {
        k.removesuffix("_ns") + "_ms": (score[k] - start) / 1e6 if score[k] else None
        for k in (
            "authorized_ns",
            "target_effective_ns",
            "contact_ns",
            "contact_available_ns",
            "control_granted_ns",
            "reset_ns",
            "reset_decision_ns",
            "first_submit_ns",
            "first_angle_ns",
        )
    }
    return {
        **checked,
        **row,
        **timing,
        "ordinal": index,
        "first_ms": timing["first_submit_ms"],
        "entry_ms": (score["primary"]["entry_ns"] - start) / 1e6 if score["primary"]["entry_ns"] else None,
        "settled_ms": score["build_ms"],
        "overshoot_N": score["primary"]["overshoot_N"],
        "longest_gap_ms": score["primary"]["longest_gap_ns"] / 1e6,
        "intervention_internal": score["intervention"],
        "primary_start_ns": start,
        "diagnostic_coverage": score["diagnostic"]["coverage"],
        "diagnostic_left_N": score["diagnostic"]["peak_left_N"],
        "diagnostic_right_N": score["diagnostic"]["peak_right_N"],
        "qualified": bool(checked["passed"] and allowed and not score["intervention"]),
        "before_deg": closed["before_deg"],
        "after_deg": closed["after_deg"],
        "after_N": closed["after_N"],
        "opening_verified": allowed,
        "opening_commanded": end["submitted"],
        "opening_elapsed_ms": end["control_ms"],
        "opening_read_deg": next(
            x["position_deg"] for x in post["angle_batches"][-1]["feedback"] if x["name"] == "gripper"
        ),
        "opening_post_sha256": sha256_file(d / "opening-01/unload-after.json"),
        "post_peak_l": max(abs(x["values"]["left.normal_force"]) for x in values),
        "post_peak_r": max(abs(x["values"]["right.normal_force"]) for x in values),
        "post_pairs": len(values),
        "post_final_second": sum(int(n - x["timestamp_ns"] < 1e9) for x in values),
        "repositioned_between_cycles": None if index in (1, 7, 25) else False,
        "operator_per_row": index == 1,
        "manual_initial_position": index in (7, 25),
    }


def access_checks(root, out):
    """Account separately for recorded passive-only stops. Do not count them as control windows."""
    from lerobot.force_student.fv04_station import V05_READ, V15_READS, check_return_read, check_start_read

    ledger = []
    base = root / "bottles"
    for name, digest_expected in {**V15_READS, "fixed-A": V05_READ}.items():
        slot = "A" if name == "fixed-A" else "B"
        old = base / name
        r = old / "V05/open-passive.json" if slot == "A" else old / "restart.json"
        fault = read(old / "fault.json")
        data = read(r)
        scope = read((base / "fixed-A-02" if slot == "A" else base / "fixed-B-04") / "onsite.json")
        item = scope["order"][0]
        if (
            not (old / "STOP").exists()
            or sha256_file(r) != digest_expected
            or list(old.glob("V??/physical*"))
            or list(old.glob("V??/owner-claimed.json"))
            or "missed fixed position" not in fault["error"]
        ):
            raise ValueError("Different pre-motion stop")
        try:
            check_return_read(data, data["settings_sha256"], ending=True)
        except ValueError as err:
            if "missed fixed position" not in str(err):
                raise
        else:
            raise ValueError("Expected rejected initial pose")
        got = check_start_read(data, data["settings_sha256"], scope, item)
        ledger.append(
            {
                "log": name,
                "slot": slot,
                "motor_commands": data["motor_commands"],
                "raw": digest_expected,
                "fault": sha256_file(old / "fault.json"),
                **got,
            }
        )
    emit(pd.DataFrame(ledger), out / "read_only_stops.csv")
    return len(ledger)


def duration_breakdown(data, out):
    """Separate development force, opening, late timing failures and fixed-window diagnostics."""
    metrics = []
    for k, v in data.groupby(["method", "slot", "target_N"], sort=True):
        for label, mask in [("all", v.number.notna()), ("uniform_block", ~v.block.isin([1, 4]))]:
            u = v[mask]
            if u.empty:
                continue
            metrics.append(
                {
                    "method": k[0],
                    "slot": k[1],
                    "goal_N": k[2],
                    "set": label,
                    "n": len(u),
                    "force_pass": int(u.passed.sum()),
                    "approved_return": int(u.opening_verified.sum()),
                    "qualified": int(u.qualified.sum()),
                    "controls": int(u.accepted.sum()),
                    "band": u.band.mean(),
                    "mae_obs_N": u.mae_N.mean(),
                    "early_600_N": u.early_N.mean(),
                    "last_1000_N": u.last_N.mean(),
                    "median_confirmation_ms": u.settled_ms.median(),
                    "median_first_ms": u.first_ms.median(),
                    "max_mean_peak_N": u.peak_mean_N.max(),
                    "max_single_N": max(u.peak_left.max(), u.peak_right.max()),
                    "mean_ref_deg": u.travel_reference_deg.mean(),
                    "mean_measured_deg": u.travel_measured_deg.mean(),
                    "max_drop_20ms_N": u.impulse_drop20_N.max(),
                }
            )
    emit(pd.DataFrame(metrics), out / "response_cells.csv")
    # All-pass, incomplete and position qualification use distinct denominators.
    combined = []
    for group, t in [
        ("all", data),
        ("uniform-in-block", data.loc[~data.block.isin([1, 4])]),
        ("A", data[data.slot == "A"]),
        ("B", data[data.slot == "B"]),
    ]:
        for name, cell in t.groupby("method"):
            combined.append(
                {
                    "scope": group,
                    "method": name,
                    "n": len(cell),
                    "passed": int(cell.passed.sum()),
                    "completed": int(cell.complete.sum()),
                    "accepted": int(cell.accepted.sum()),
                    "passed_both": int(cell.qualified.sum()),
                    "position_verified": int(cell.opening_verified.sum()),
                    "mean_band": cell.band.mean(),
                    "planned_missing": 1 - cell.coverage.mean(),
                    "observed_N": cell.mae_N.mean(),
                    "median_build_ms": cell.settled_ms.median(),
                    "first_submit_ms": cell.first_ms.median(),
                    "mean_early_N": cell.early_N.mean(),
                    "mean_late_N": cell.last_N.mean(),
                    "max_single_N": max(cell.peak_left.max(), cell.peak_right.max()),
                    "mean_peak_N": cell.peak_mean_N.mean(),
                    "mean_overshoot_N": cell.overshoot_N.mean(),
                    "max_drop20_N": cell.impulse_drop20_N.max(),
                    "mean_ref_deg": cell.travel_reference_deg.mean(),
                    "measured_deg": cell.travel_measured_deg.mean(),
                    "changed": int(cell.changed_after_limits.sum()),
                    "fallback": int(cell.fallback.sum()),
                    "estimated": int(cell.estimates.sum()),
                    "usable": int(cell.usable.sum()),
                }
            )
    emit(pd.DataFrame(combined), out / "field_endpoints.csv")


def cycle_report(root, out):
    """Join only observed visits in actual order, without inferring any unrecorded placement."""
    from fv04_cycles import active_site, completed_cycle_files, prior_six

    from lerobot.force_student.fv04_station import validate_recheck

    rootdir = root / "bottles"
    b = active_site(root, "B")
    a = active_site(root, "A")
    scope = read(b / "onsite.json")
    state = validate_recheck(b, scope)
    fields = prior_six(root) + completed_cycle_files(root, "B") + completed_cycle_files(root, "A")
    if len(fields) != 48 or {r["number"] for r in fields} != set(range(1, 49)):
        raise ValueError("Expected each of the 48 prespecified visits exactly once")
    if len({r["safety_digest"] for r in fields}) != 1:
        raise ValueError("Unequal safety conditions")
    for site, total in ((b, 24), (a, 32), (a, 48)):
        done = read(site / ("interim.json" if total == 32 else "completed.json"))
        segment = fields[:total]
        if (
            done["total"] != total
            or done["control"] != [z["receipt"] for z in segment]
            or done["opening"] != [z["opening_sha256"] for z in segment]
            or done["submissions"] != sum(z["accepted"] for z in segment)
            or done["independent_repositions"]
            or done["scope"] != digest(read(site / "onsite.json"))
            or done["receipts"]
            != [
                sha256_file(site / z["station"] / "reviewed.json")
                for z in segment[6 if total == 24 else 24 :]
            ]
        ):
            raise ValueError("Different cumulative receipts")
    records = []
    for i, z in enumerate(fields, 1):
        d = (
            rootdir / "onsite-return-01"
            if i == 1
            else rootdir / "fixed-B"
            if i == 2
            else rootdir / "fixed-B-02"
            if i <= 6
            else b
            if i <= 24
            else a
        ) / z["station"]
        row = plan()[z["number"] - 1]
        records.append(
            {
                **cycle_metrics(d, row, i, z),
                **actual_response(d, read(d / "physical-01/execution.json")["score"], row),
            }
        )
    d = pd.DataFrame(records)
    if d.ready_ns.duplicated().any() or not d.ready_ns.is_monotonic_increasing:
        raise ValueError("Real order changed")
    if (
        not (d.accepted == d.ip_verified + d.student_submitted_predictions).all()
        or not (
            d.student_verified == d.student_unsubmitted_predictions + d.student_submitted_predictions
        ).all()
        or d.loc[d.student_unsubmitted_predictions.ne(0), "station"].tolist() != ["V14"]
        or d.student_unsubmitted_predictions.sum() != 1
        or d.teacher_rows.sum()
        or d.teacher_labels.sum()
    ):
        raise ValueError("Mismatched force controller or unexpected Teacher samples")
    duration_breakdown(d, out)
    d["above_ms"] = 3000 * d.above
    d["below_ms"] = 3000 * d.below
    d["missing_ms"] = 3000 * d.missing
    emit(
        d.loc[
            d.method == "adaptive",
            [
                "station",
                "slot",
                "target_N",
                "accepted",
                "estimates",
                "first_estimate_ms",
                "usable",
                "fallback",
                "scaled",
                "changed_after_limits",
                "min_multiplier",
                "max_multiplier",
                "band",
                "above_ms",
                "below_ms",
                "missing_ms",
                "impulse_drop20_N",
                "travel_reference_deg",
            ],
        ],
        out / "adaptation.csv",
    )
    endpoint_tables(d, out, "fixed_position")
    endpoint_tables(d.query("block not in [1,4]").copy(), out, "intact_block_versions")
    endpoint_tables(d[~d.block.isin([1, 4, 2])].copy(), out, "no_manual_start_blocks")
    slices = []
    for label, series in [
        ("all", d),
        ("no_1_4", d[~d.block.isin([1, 4])]),
        ("no_1_2_4", d[~d.block.isin([1, 2, 4])]),
    ]:
        for key, g in series.groupby(["slot", "target_N"]):
            for left, right in PAIRED:
                z = g.pivot(
                    index="block",
                    columns="method",
                    values=[
                        "early_N",
                        "middle_N",
                        "last_N",
                        "band",
                        "mae_N",
                        "travel_reference_deg",
                        "diagnostic_N",
                        "below_ms",
                        "above_ms",
                        "missing_ms",
                    ],
                )
                delta = z.xs(left, axis=1, level="method") - z.xs(right, axis=1, level="method")
                slices.append(
                    {
                        "subset": label,
                        "slot": key[0],
                        "target_N": key[1],
                        "left": left,
                        "right": right,
                        "blocks": len(delta),
                        "band_wins": int((delta.band > 0).sum()),
                        "mae_wins": int((delta.mae_N < 0).sum()),
                        **delta.mean().to_dict(),
                    }
                )
    emit(pd.DataFrame(slices), out / "pairs_by_condition.csv")
    for code, s in d.groupby("slot"):
        endpoint_tables(s.copy(), out, "fixed_" + code)
    return {
        "versions": d.version.value_counts().to_dict(),
        "n": len(d),
        "blocks": int(d.block.nunique()),
        "bottles": 2,
        "manual_resets_after_V14": 1,
        "independent": False,
        "force_pass": int(d.passed.sum()),
        "opened": int(d.opening_verified.sum()),
        "qualified": int(d.qualified.sum()),
        "accepted": int(d.accepted.sum()),
        "return_accepted": int(d.opening_commanded.sum()),
        "restart": state,
        "manifest_b": sha256_file(b / "completed.json"),
        "interim": sha256_file(a / "interim.json"),
        "manifest_a": sha256_file(a / "completed.json"),
    }


def build(root, out, site=None):
    """Write only derived quantities and hashes to a new analysis directory."""
    out.mkdir(exist_ok=False, parents=True)
    d = audit_sim(root, out)
    sim_tables(d, out)
    overview = {
        "analysis": revision(),
        "tune": {"narrow": 128 * 72, "joint": 128 * (72 + 320)},
        "sim_n": len(d),
        "by_panel": d.groupby(["experiment", "scenario"]).size().reset_index(name="n").to_dict("records"),
        "repeated_exact_sets": int(d.repeat.sum()),
        "fixture": audit_station(root, root / "bottles/frozen-23", out, False),
    }
    old = root / "bottles/onsite-23-reopen"
    first = root / "bottles/onsite-23"
    if (
        not (first / "STOP").is_file()
        or list(first.glob("V??"))
        or not (old / "STOP").is_file()
        or len(list(old.glob("V??"))) != 4
    ):
        raise ValueError("Check prior series")
    overview["first_window_cancelled"] = True
    overview["manual_grasps"] = audit_station(root, old, out, True, run_name="manual")
    overview["new_fixture"] = audit_station(
        root, root / "bottles/frozen-return-01", out, False, run_name="auto_fixture", version=RETURN_CODE
    )
    overview["opening_mock"] = open_records(root, out, site)
    if site is not None:
        overview["physical"] = audit_station(root, site, out, True, version=RETURN_CODE)
    for n, ver in enumerate(
        (
            "d75cfbd0b1c8b2d52be349a6a5679bab826a6ecd",
            "6d8890253cd142e0f5e37f5fecff478f1a306cd1",
            "4ab3be16dc60d515f358be1608bd4003ab0078cb",
            "cef6132c2d7bf36eaa765a7e996c50314339a1d4",
            "01c12cc496ab405fd59e75c976bc4194052bfe0b",
        ),
        1,
    ):
        key = f"frozen-cycle-{n:02d}"
        prefix = f"rehearsal_{n:02d}"
        overview[prefix] = audit_station(
            root, root / "bottles" / key, out, False, version=ver, run_name=prefix
        )
        overview[prefix]["positions"] = open_records(
            root, out, None, key=key, nominal=ver, prefix=prefix + "_opening"
        )
    overview["without_motion"] = access_checks(root, out)
    overview["cycles"] = cycle_report(root, out)
    print(overview, flush=True)
    overview["files"] = {x.name: sha256_file(x) for x in sorted(out.iterdir())}
    save_json(out / "verification.json", overview)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--site", type=Path)
    a = p.parse_args()
    build(a.root, a.out, a.site)
