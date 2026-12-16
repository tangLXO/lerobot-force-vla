"""Offline audit of native submissions, time integrals and frozen comparisons only."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
site = here.parent / "F24-01"


def load(p):
    """Read a record without changing its source."""
    return json.loads(p.read_bytes())


def digest(p):
    """Hash a source file without editing it."""
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def bound(p, sha):
    """Check the stored identity before accepting this artifact."""
    assert digest(p) == sha, p
    return p


def pct(x, q):
    """Compute an observed percentile, preserving missing data."""
    return float(np.percentile(x, q)) if len(x) else None


def csvout(path, rows):
    """Write an audit table without materializing a synthetic row."""
    if rows:
        pd.DataFrame(rows).to_csv(here / path, index=False, encoding="utf-8-sig")


def item(n):
    """Locate the designated study slot."""
    return site / f"F{n:03}"


lock = load(site / "lock.json")
rows = []
witness = []
parts = []
signals = []
fs = []
A = "A_real_20_all"
R = "R_real_200_all"
order = ["T", "S0", "A6", A, "R6", R]
assert lock["study"] == "fv05.b23.frozen24.v1" and lock["template"] is None and not lock["configs"]
assert lock["design"] == "8f90aa0afc212b7ca11a5efd61accf6bd1f19c0ee3ae09d82b7756673e43a38e"
grant = load(site / "grant.json")
assert (
    not grant["exploration"]
    and not grant["training"]
    and grant["through"] == 24
    and grant["approved_order"] == lock["order"]
)
assert digest(site / "lock.json") == grant["lock"]
inputs = load(site / "input-checks.json")
reloads = load(bound(site / "reload.json", lock["reload"]))
for label, sha in lock["actors"].items():
    bound(site / "inputs" / (label + ".pt"), sha)
    assert (
        reloads[label]["sha256"] == sha
        and reloads[label]["max_delta_deg"] == 0
        and reloads[label]["n"] == 5391
    )
limit = int(sys.argv[1]) if len(sys.argv) > 1 else 24
assert 1 <= limit <= 24
review = load(site / "review-24.json") if (site / "review-24.json").is_file() else None
assert limit < 24 or review is not None
for n in range(1, limit + 1):
    station = item(n)
    if not (station / "record.json").exists():
        break
    r = load(station / "record.json")
    if review is not None:
        assert digest(station / "record.json") == review["records"][n - 1]
    a = load(bound(station / "audit.json", r["audit"]))
    real = station
    assert r["episode"] is None and not (station / "episode.pt").exists()
    assert a["visible"] == a["sign"] == "" and a["probe"] == "none" and not a.get("attributed", 0)
    assert (
        r["slot"]["version"] == a["version"] and r["slot"]["block"] == a["block"] and a["backend"] == "b601"
    )
    assert inputs[n - 1]["policy"] == a["parent"] and inputs[n - 1] == load(station / "recorded-inputs.json")
    assert not r["placement"]["repositioned"] and r["placement"]["placement_id"] == grant["fixed_placement"]
    assert load(station / "batch.json") == grant
    assert a["number"] == n and r["slot"] == lock["order"][n - 1]["plan"] and r["evidence"] == "physical"
    closed = load(real / "closed.json")
    phys = real / "physical-01"
    v = load(bound(phys / "execution.json", a["sha256"]))
    op = station / "opening-01"
    end = load(bound(op / "closed.json", r["opening"]))
    ret = load(bound(op / "return.json", end["motion"]))
    after = load(bound(op / "unload-after.json", end["after"]))
    assert ret["physical"] and ret["valid"] and ret["largest_inward_step_deg"] == 0
    assert (
        after["angle_resources_released"]
        and after["force_resources_released"]
        and v["shutdown"]["transport_closed"]
    )
    assert v["shutdown"]["fault_disposition"]["status"] == "submitted"
    assert v["shutdown"]["fault_disposition"]["hardware_ack"] == "unknown"
    assert v["shutdown"]["fault_disposition"]["hardware_stop_confirmed"] is False
    assert (
        end["state"]["observed_seven_disabled"]
        and after["final_disabled_observed"]
        and after["motor_commands"] == 0
    )
    assert (
        closed["disabled"]
        and closed["closed"]
        and closed["resources_released"]
        and a["unloaded"]
        and v["physical"]
    )
    assert a["parent"] == v["identity"]["sha256"] and a["uid"] == v["identity"]["evidence"]["run_uid"]
    assert not a["intervention"]
    for name, sha in v["stream_sha256"].items():
        bound(phys / "trace" / name, sha)
    q = v["score"]["primary"]
    assert not a["lost_contact"] and not a.get("external_recovery")
    raw = [json.loads(line) for line in (phys / "trace/raw_force.jsonl").open("rb")]
    t = np.array([z["timestamp_ns"] for z in raw])
    arr = np.array([z["arrival_timestamp_ns"] for z in raw])
    df = np.array([[s["values"][k + ".normal_force"] for k in ["left", "right"]] for s in raw])
    assert all(s["is_valid"] for s in raw) and np.isfinite(df).all() and (np.diff(t) > 0).all()
    raw.clear()
    f = df.mean(1)
    ct = [json.loads(line) for line in (phys / "trace/control.jsonl").open("rb")]
    cmds = [z for z in ct if z.get("feedback_stage") == "force_feedback" and z["send_status"] == "submitted"]
    assert len(cmds) == a["accepted"] and all(z["per_joint_results"][-1]["status"] == "success" for z in cmds)
    assert all(
        (z["gripper_action_source"] == "fixed_ip" and not z.get("student_prediction"))
        if a["method"] == "T"
        else (
            z["gripper_action_source"] == "student"
            and z["student_prediction"]["sha256"] == a["parent"]
            and not z["teacher_active"]
        )
        for z in cmds
    )
    if a["version"] != "T":
        assert lock["actors"][a["version"]] == a["parent"]
        assert all(
            z["student_prediction"]["fv05"]["version"] == a["version"]
            and not z["student_prediction"]["fv05"]["triggered"]
            for z in cmds
        )
    else:
        law = v["controller"]["teacher"]
        assert law["kp_deg_per_N"] == 2 and law["ki_deg_per_N_s"] == 25 and a["formula_error"] == 0
    assert all(
        not z["safety_override"] and abs(z["q_candidate_deg"] - z["q_after_safety_deg"]) < 1e-5 for z in cmds
    )
    assert v["controller"]["supported"]["exposure"] is None and a["actual_end"] == "timed" and a["complete"]
    assert all(not p.exists() for p in [real / "isolated-mock", real / "mock"])
    assert (phys / "trace/manifest.json").is_file()
    meta = load(phys / "trace/manifest.json")
    assert (
        meta["complete"]
        and not meta["metadata"]["config"]["dry_run"]
        and meta["metadata"]["config"]["allow_motion"]
    )
    if a["complete"]:
        assert (
            len(q["segments"]) == 3
            and v["validation"]["valid"]
            and closed["reviewed"]
            and v["score"]["complete"]
        )
        assert v["code"] == lock["code"] and not (real / "isolated-mock").exists()
        assert a["passed"] == v["force_pass"]
    start = q["start_ns"]
    inf = [x["student_prediction"]["inference_ms"] for x in ct if x.get("student_prediction")]
    feats = [
        x["student_prediction"]["features_ms"]
        for x in ct
        if (x.get("student_prediction") or {}).get("features_ms") is not None
    ]
    send = [(r0["commit_check_ns"] - r0["decision_anchor_ns"]) / 1e6 for r0 in cmds]
    mark = a.get("action_response") or {}
    row = {
        "number": n,
        "block": a["block"],
        "method": a["method"],
        "version": a["version"],
        "purpose": r["slot"]["purpose"],
        "run_code": v["code"],
        "lost_contact": a["lost_contact"],
        "intervention": a["intervention"],
        "primary_mae_N": a["mae_N"],
        "coverage": a["coverage"],
        "initial_N": a["target_N"],
        "visible": a["visible"],
        "sign": a["sign"],
        "complete": a["complete"],
        "pass_all": a["passed"],
        "formula_error": a.get("formula_error"),
        "actual_end": a["actual_end"],
        "accepted": a["accepted"],
        "probe": a.get("probe"),
        "probe_labels": a.get("attributed", 0),
        "uid": a["uid"],
        "sha256": a["parent"],
        "submitted_protocol_ms": a["score_ms"],
        "first3_ms": a.get("first_3s_ms"),
        "max_left_N": a["peak_left_N"],
        "max_right_N": a["peak_right_N"],
        "utility": a.get("utility"),
        "eligible": a.get("eligible", 0),
        "unloaded": a["unloaded"],
        "disabled": end["state"]["observed_seven_disabled"],
        "final_deg": end["state"]["deg"],
        "unload_N": end["state"]["mean_N"],
        "seconds": r["minutes"] * 60,
        "action_response_peak": mark.get("peak_error_N"),
        "action_response_recovered": mark.get("recovered"),
        "external_disturbance": None,
        "max_inference_ms": pct(inf, 100),
        "p99_inference_ms": pct(inf, 99),
        "max_features_ms": pct(feats, 100),
        "max_commit_ms": pct(send, 100),
        "p99_commit_ms": pct(send, 99),
    }
    per = []
    for i, seg in enumerate(q["segments"]):
        g = seg["target_N"]
        lo, hi = seg["start_ns"], seg["end_ns"]
        if len([z for z in cmds if z["target_version"] == i]) == 0:
            continue
        assert g == [a["target_N"], 5.0 - a["target_N"], a["target_N"]][i]
        interventions = [z for z in cmds if z["target_version"] == i]
        assert all(z["force_target_effective_N"] == g for z in interventions)
        if i:
            assert interventions[0]["decision_anchor_ns"] == lo
        active = (t > lo) & (t <= arr) & (arr <= hi)
        st = t[active]
        sf = f[active]
        dt = np.diff(st, append=st[-1])
        dt[dt > 10e6] = 0
        valid = abs(sf - g) <= 0.25
        if a["complete"]:
            assert abs(dt @ valid / (hi - lo) - seg["in_band"]) < 1e-8
        first = (st[valid][0] - lo) / 1e6 if valid.any() else None
        done = i < len(q["segments"]) - 1 or a["complete"]
        direction = 1 if i == 0 or g == 3 else -1
        err = sf - g
        lead = st < lo + 10**9
        last = np.maximum(0, np.minimum(st + dt, hi) - np.maximum(st, hi - 2000000000))
        wave = np.maximum(direction * err, 0.0)
        lag = np.maximum(-direction * err, 0.0)
        short = np.maximum(0, np.minimum(st + dt, lo + 10**9) - st) * 1e-9
        metric = {
            "number": n,
            "version": a["version"],
            "stage": i,
            "kind": ("接触" if i == 0 else ("升力" if direction > 0 else "降力")),
            "target_N": g,
            "stage_complete": done,
            "anchor_ns": lo,
            "stage_ms": (hi - lo) / 1e6 if done else None,
            "observed_until_ms": (st[-1] - lo) / 1e6,
            "submitted": len(interventions),
            "first5_submitted_deg": sum(z["q_sent_deg"] - z["q_prev_sent_deg"] for z in interventions[:5]),
            "measured_after5_deg": interventions[5]["q_measured_deg"] - interventions[0]["q_measured_deg"],
            "first_force_N": interventions[0]["force_mean_N"],
            "first5_ms": (interventions[5]["decision_anchor_ns"] - interventions[0]["decision_anchor_ns"])
            / 1e6,
            "first_in_ms": first,
            "confirmed_ms": (seg["settled_ns"] - lo) * 1e-6 if seg["settled_ns"] else None,
            "peak_over_first_s_N": float(wave[lead].max()),
            "over_area_first_s_Ns": float(wave @ short),
            "approach_area_first_s_Ns": float(lag @ short),
            "coverage": seg["coverage"],
            "band25": seg["in_band"],
            "late_mae_N": None,
            "late_band03": None,
            "late_bias_N": None,
            "late_sd_N": None,
            "late_max_error_N": None,
        }
        if done:
            metric.update(
                late_mae_N=float(last @ abs(err) / last.sum()),
                late_band03=float(last @ (abs(err) <= 0.03) / last.sum()),
                late_bias_N=float(last @ err / last.sum()),
                late_sd_N=float(np.sqrt(last @ ((err - last @ err / last.sum()) ** 2) / last.sum())),
                late_max_error_N=float(max(abs(err[last > 0]))),
            )
        if a["complete"]:
            actual = a["segments"][i]
            assert (
                abs(metric["late_mae_N"] - actual["late"]["mae_N"]) < 1e-8
                and abs(metric["late_band03"] - actual["late"]["within_003"]) < 1e-8
            )
            metric.update(
                rise_N_s=actual["directional_rise_N_s"],
                second_2_3_mae=actual["seconds_2_3"]["mae_N"],
                second_2_3_band=actual["seconds_2_3"]["within_003"],
                B=actual["build"],
                C=actual["quality"],
                S=actual["steady"],
                utility=actual["utility"],
            )
        # Exploratory precision statistic. Do not treat event samples as independent trials.
        first_tight = None
        first_confirmed = None
        for j in np.flatnonzero(abs(err) <= 0.03):
            if j and abs(err[j - 1]) <= 0.03 and st[j] - st[j - 1] <= 10e6:
                continue
            stop = np.searchsorted(st, st[j] + 400_000_000)
            if (
                stop < len(st)
                and np.max(abs(err[j : stop + 1])) <= 0.03
                and np.diff(st[j : stop + 1]).max() <= 10e6
            ):
                first_tight = float(st[j] - lo) / 1e6
                first_confirmed = float(st[stop] - lo) / 1e6
                break
        times = st[direction * err >= -(0.10 * (g if i == 0 else 1.0))]
        after1 = np.maximum(0, np.minimum(st + dt, hi) - np.maximum(st, lo + 1_000_000_000))
        metric.update(
            t90_ms=float(times[0] - lo) / 1e6 if len(times) else None,
            tight_begin_ms=first_tight,
            tight_confirmed_ms=first_confirmed,
            whole_mae_N=float(dt @ abs(err) / dt.sum()),
            post1_mae_N=float(after1 @ abs(err) / after1.sum()),
            post1_tight=float(after1 @ (abs(err) <= 0.03) / after1.sum()),
            late_valid_ms=float(last.sum() / 1e6),
            initial_target_delay_ms=(interventions[0]["decision_anchor_ns"] - lo) / 1e6,
            avg_abs_sent_deg=float(
                np.mean([abs(x["q_sent_deg"] - x["q_prev_sent_deg"]) for x in interventions])
            ),
            late_action_rms_deg=float(
                np.mean(
                    [
                        (x["q_sent_deg"] - x["q_prev_sent_deg"]) ** 2
                        for x in interventions
                        if x["decision_anchor_ns"] >= hi - 2_000_000_000
                    ]
                )
                ** 0.5
            ),
            after5_force_N=interventions[5]["force_mean_N"],
        )
        per.append(metric)
        parts.append(metric)
    if a["complete"]:
        for s in [
            "late_mae_N",
            "late_band03",
            "late_bias_N",
            "late_sd_N",
            "peak_over_first_s_N",
            "approach_area_first_s_Ns",
            "B",
            "C",
            "S",
        ]:
            row[s] = float(np.mean([z[s] for z in per]))
        row["in_band_1st_mae_N"] = per[0]["second_2_3_mae"]
        row["in_band_1st_precision"] = per[0]["second_2_3_band"]
        row["confirmed_ms"] = (
            float(np.mean([z["confirmed_ms"] for z in per]))
            if all(z["confirmed_ms"] is not None for z in per)
            else None
        )
        row["final_mae_N"] = per[-1]["late_mae_N"]
        row["final_band03"] = per[-1]["late_band03"]
    assert len(per) == 3 and all(p["stage_complete"] for p in per)
    assert abs(row["utility"] - np.mean([z["utility"] for z in per])) < 1e-8
    row.update(
        pass_segments=sum(z["confirmed_ms"] is not None and z["band25"] >= 0.80 for z in per),
        confirmed_count=sum(z["confirmed_ms"] is not None for z in per),
        precision_count=sum(z["tight_confirmed_ms"] is not None for z in per),
        uninterrupted_count=sum(z["late_max_error_N"] <= 0.03 for z in per),
        mae_2_N=float(np.mean([p["late_mae_N"] for p in per if p["target_N"] == 2.0])),
        mae_3_N=float(np.mean([p["late_mae_N"] for p in per if p["target_N"] == 3.0])),
        mean_after1_mae_N=float(np.mean([p["post1_mae_N"] for p in per])),
        first_goal_ms=per[0]["confirmed_ms"],
        contact_t90_ms=per[0]["t90_ms"],
        contact_peak_N=per[0]["peak_over_first_s_N"],
        contact_rise_N_s=per[0]["rise_N_s"],
        max_command_rounding_deg=max(
            abs(z["q_sent_deg"] - z["q_prev_sent_deg"] - z["delta_raw_deg"]) for z in cmds
        ),
        max_feedback_raw_deg=max(abs(z["delta_raw_deg"]) for z in cmds),
        late_action_rms_deg=float(np.mean([p["late_action_rms_deg"] for p in per])),
        raw_count=len(t),
        end_peak_N=end["state"]["max_abs_mean_N"],
        unload_pairs=end["state"]["pairs"],
    )
    assert row["pass_all"] == (row["pass_segments"] == 3)
    for j in per[1:]:
        kind = "up" if j["target_N"] == 3 else "down"
        for k in (
            "first5_submitted_deg",
            "measured_after5_deg",
            "first_force_N",
            "after5_force_N",
            "confirmed_ms",
            "peak_over_first_s_N",
        ):
            row[f"{kind}_{k}"] = j[k]
    rows.append(row)
    witness.append(
        {
            "n": n,
            "policy": a["parent"],
            "run": a["uid"],
            "directory": phys.as_posix(),
            "evidence": v["stream_sha256"],
            "record": digest(station / "record.json"),
            "receipt": a["sha256"],
            "opening": r["opening"],
        }
    )
    for z in cmds:
        pred = (z.get("student_prediction") or {}).get("fv05", {})
        actual = z["q_sent_deg"] - z["q_prev_sent_deg"]
        assert abs(actual - z["delta_raw_deg"]) < 0.0001
        if pred:
            assert abs(pred["mean_deg"] + pred["perturb_deg"] - pred["proposal_deg"]) < 1e-6
            if not a["visible"]:
                assert not pred["perturb_deg"]
        signals.append(
            {
                "n": n,
                "tick": z["tick_id"],
                "version": a["version"],
                "target": z["force_target_effective_N"],
                "stage": z["target_version"],
                "t_ms": (z["decision_anchor_ns"] - start) * 1e-6,
                "left_N": z["force_left_N"],
                "right_N": z["force_right_N"],
                "mean_N": z["force_mean_N"],
                "net_deg": pred.get("mean_deg"),
                "probe_deg": pred.get("perturb_deg"),
                "proposed_deg": z["delta_raw_deg"],
                "written_deg": actual,
                "q_sent_deg": z["q_sent_deg"],
                "q_measured_deg": z["q_measured_deg"],
                "source": z["gripper_action_source"],
                "decision_ns": z["decision_anchor_ns"],
                "write_ns": z["per_joint_results"][-1]["write_completed_ns"],
            }
        )
    use_native = (t > start) & (arr <= start + 18_000_000_000)
    assert use_native.sum() > 0 and np.all(t[use_native] <= arr[use_native])
    fs.append(
        {
            "n": n,
            "version": a["version"],
            "uid": a["uid"],
            "goal": row["initial_N"],
            "nt": np.round((t[use_native] - start) / 1e9, 6).tolist(),
            "raw": np.round(f[use_native], 6).tolist(),
            "valid_ms": row["submitted_protocol_ms"],
            "t": np.round([(z["decision_anchor_ns"] - start) / 1e9 for z in cmds], 4).tolist(),
            "target": [z["force_target_effective_N"] for z in cmds],
            "q": np.round([z["q_measured_deg"] for z in cmds], 5).tolist(),
            "s": np.round([z["q_sent_deg"] for z in cmds], 5).tolist(),
            "a": np.round([z["q_sent_deg"] - z["q_prev_sent_deg"] for z in cmds], 6).tolist(),
            "force": np.round([z["force_mean_N"] for z in cmds], 5).tolist(),
        }
    )
assert len({r["uid"] for r in rows}) == len(rows)
print(
    "Verified holds",
    len(rows),
    sum(x["complete"] for x in rows),
    sum(x["pass_all"] for x in rows),
    sum(x["accepted"] for x in rows),
    len(parts),
)

assert len(rows) == limit and len(parts) == 3 * limit
assert all(r["unloaded"] and not r["intervention"] for r in rows)
metrics = [
    "late_mae_N",
    "late_band03",
    "late_bias_N",
    "late_sd_N",
    "submitted_protocol_ms",
    "first3_ms",
    "peak_over_first_s_N",
    "approach_area_first_s_Ns",
    "first_goal_ms",
    "contact_peak_N",
    "contact_rise_N_s",
    "contact_t90_ms",
    "confirmed_ms",
    "up_confirmed_ms",
    "down_confirmed_ms",
    "up_peak_over_first_s_N",
    "down_peak_over_first_s_N",
    "mae_2_N",
    "mae_3_N",
    "mean_after1_mae_N",
    "primary_mae_N",
    "late_action_rms_deg",
    "up_first5_submitted_deg",
    "down_first5_submitted_deg",
    "up_measured_after5_deg",
    "down_measured_after5_deg",
    "B",
    "C",
    "S",
    "utility",
]
comparisons = [
    (A, "A6"),
    (R, "R6"),
    (A, "T"),
    (R, "T"),
    (A, "S0"),
    (R, "S0"),
    (A, R),
    ("A6", "T"),
    ("R6", "T"),
    ("S0", "T"),
]
contrasts = []
groups = {}
for r in rows:
    sub = groups.setdefault(r["block"], {})
    assert r["version"] not in sub
    sub[r["version"]] = r
for block, sub in groups.items():
    assert len({r["initial_N"] for r in sub.values()}) == 1
    for x, y in comparisons:
        if x not in sub or y not in sub:
            continue
        left, right = sub[x], sub[y]
        contrasts.append(
            dict(
                block=block,
                initial_N=left["initial_N"],
                policy=x,
                control=y,
                first_n=left["number"],
                second_n=right["number"],
                passed=int(left["pass_all"]) - int(right["pass_all"]),
                **{
                    k: left[k] - right[k] if left[k] is not None and right[k] is not None else None
                    for k in metrics
                },
            )
        )


def mean(sub, key):
    """Require all outcomes instead of dropping hard-to-settle trials."""
    if not sub or any(r[key] is None for r in sub):
        return None
    # A given force appears twice in one program and once in its reverse. Every plateau
    # at that force must have equal mass. The overall MAE still gives equal mass to grasps.
    if key in ("mae_2_N", "mae_3_N"):
        target = 2.0 if key == "mae_2_N" else 3.0
        return float(
            np.average([r[key] for r in sub], weights=[2 if r["initial_N"] == target else 1 for r in sub])
        )
    return float(np.mean([r[key] for r in sub]))


aggregate = []
for label in order:
    sub = [r for r in rows if r["version"] == label]
    if not sub:
        continue
    subset = [p for p in parts if p["version"] == label]
    for target in (2, 3):
        observations = [p["late_mae_N"] for p in subset if p["target_N"] == target]
        assert np.isclose(mean(sub, f"mae_{target}_N"), np.mean(observations), atol=1e-12, rtol=0)
    aggregate.append(
        dict(
            version=label,
            n=len(sub),
            ids=" ".join(str(r["number"]) for r in sub),
            n2=sum(r["initial_N"] == 2 for r in sub),
            passes=sum(r["pass_all"] for r in sub),
            segments=len(subset),
            settled=sum(r["confirmed_count"] for r in sub),
            tight_settled=sum(r["precision_count"] for r in sub),
            always_tight=sum(r["uninterrupted_count"] for r in sub),
            worst_contact_left_N=max(r["max_left_N"] for r in sub),
            worst_contact_right_N=max(r["max_right_N"] for r in sub),
            **{k: mean(sub, k) for k in metrics},
        )
    )
effects = []
for x, y in comparisons:
    pairs = [r for r in contrasts if r["policy"] == x and r["control"] == y]
    if not pairs:
        continue
    effects.append(
        dict(
            policy=x,
            control=y,
            blocks=len(pairs),
            better_mae=sum(r["late_mae_N"] < 0 for r in pairs),
            better_band=sum(r["late_band03"] > 0 for r in pairs),
            worst_delta_N=max(r["late_mae_N"] for r in pairs),
            best_delta_N=min(r["late_mae_N"] for r in pairs),
            **{k: mean(pairs, k) for k in metrics},
        )
    )
assert len(rows) < 24 or (len(contrasts) == 40 and all(s["n"] == 4 and s["n2"] == 2 for s in aggregate))
if review:
    assert not (site / "STOP").exists() and not (site / "fault.json").exists()
    assert review["code"] == lock["code"]
    assert review["totals"] == {
        "offered": 24,
        "complete": 24,
        "passed": sum(r["pass_all"] for r in rows),
        "unloaded": 24,
        "submissions": len(signals),
        "versions": dict.fromkeys(order, 4),
    }
for name, data in [
    ("plateaus", parts),
    ("grasps", rows),
    ("submissions", signals),
    ("contrasts", contrasts),
    ("methods", aggregate),
    ("effects", effects),
]:
    csvout(name + ".csv", data)
print(
    pd.DataFrame(aggregate)[
        [
            "version",
            "n",
            "passes",
            "late_mae_N",
            "late_band03",
            "late_bias_N",
            "late_sd_N",
            "first3_ms",
            "peak_over_first_s_N",
            "utility",
        ]
    ]
    .round(5)
    .to_string(index=False)
)
doc = {
    "site": site.as_posix(),
    "code": lock["code"],
    "lock": digest(site / "lock.json"),
    "complete": bool(review),
    "records": witness,
    "design": lock["design"],
    "actors": lock["actors"],
    "source": load(site / "weights.json")["source"],
    "reload": reloads,
    "review": review,
    "raw_count": sum(r["raw_count"] for r in rows),
    "executed": len(rows),
}
(here / "evidence.json").write_text(
    json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
)
(here / "visible.json").write_text(
    json.dumps(
        {
            "rows": rows,
            "parts": parts,
            "curves": fs,
            "versions": aggregate,
            "contrasts": contrasts,
            "effects": effects,
            "code": lock["code"],
            "acted": len(signals),
            "raw": doc["raw_count"],
            "complete": bool(review),
        },
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ),
    encoding="utf8",
)
