"""Offline audit of native submissions, time integrals and frozen comparisons only."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
site = here.parent / "B23-04"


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
timings = []
signals = []
versions = {}
pairs = []
probes = []
fs = []
limit = int(sys.argv[1]) if len(sys.argv) > 1 else 32
for n in range(1, limit + 1):
    station = item(n)
    if not (station / "record.json").exists():
        break
    r = load(station / "record.json")
    review = load(site / "review-32.json")
    assert digest(station / "record.json") == review["records"][n - 1]
    a = load(bound(station / "audit.json", r["audit"]))
    real = station if n != 1 else site.parent / "B23-02" / "F001"
    assert n != 1 or Path(r["original_station"]).as_posix().endswith("B23-02/F001")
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
    if a["version"] not in ("T", "S0"):
        pub = load(site / "releases" / a["version"] / "release.json")
        assert pub["sha256"] == a["parent"] and pub["evidence"] == "physical" and pub["published"]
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
    fs.append(
        {
            "n": n,
            "version": a["version"],
            "uid": a["uid"],
            "goal": row["initial_N"],
            "valid_ms": row["submitted_protocol_ms"],
            "t": np.round([(z["decision_anchor_ns"] - start) / 1e9 for z in cmds], 4).tolist(),
            "target": [z["force_target_effective_N"] for z in cmds],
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
for release in ["A6", "R6", "A10", "R10"]:
    dest = site / "releases" / release
    if not (dest / "release.json").exists():
        continue
    a = load(dest / "release.json")
    u = load(dest / "update.json")
    assert a["evidence"] == "physical"
    if a["published"]:
        assert digest(dest / "policy.pt") == a["sha256"] and u["reload_max_deg"] == 0
        assert (
            digest(dest / "update.json") == a["update_sha256"]
            and digest(dest / "reload.json") == u["reload_sha256"]
        )
        assert digest(dest / "resume.pt") == a["resume_sha256"]
        assert all(z["changed"] > 0 for z in u["change"].values())
    versions[release] = {
        "actual": a["actual"],
        "evidence": a["evidence"],
        "sha256": a["sha256"],
        "parent": a["parent"],
        "offered": a["offered"],
        "actor_steps": u["actor_steps"],
        "q_steps": u["q_steps"],
        "valid": u["new_valid"],
        "device": u.get("device"),
        "changed": u.get("changed_wire"),
        "wire": u.get("wire_n"),
        "max_delta_deg": u.get("max_wire_deg"),
        "max_reload_deg": u.get("reload_max_deg"),
        "total_changed": sum(c["changed"] for c in u.get("change", {}).values()),
        "ess": u.get("ess"),
        "non_equal": u.get("non_equal"),
        "seconds": u.get("seconds"),
        "layer_change": u.get("change", {}),
        "from_s0_rms_deg": u["from_s0_rms_deg"],
        "next_ranked": u.get("next_ranked"),
        "next_correct": u.get("next_correct"),
        "next_advantage_correct": u.get("next_advantage_correct"),
    }
    pairs += [dict(release=release, **z) for z in u.get("pairs", [])]
    print(release, versions[release]["valid"], u.get("actor_steps"), u.get("q_steps"), u.get("changed_wire"))
csvout("grasps.csv", rows)
csvout("plateaus.csv", parts)
csvout("submissions.csv", signals)
csvout("weights.csv", [{"version": k, **v} for k, v in versions.items()])
csvout("rwr_pairs.csv", pairs)
scores = [
    "late_mae_N",
    "late_band03",
    "late_sd_N",
    "confirmed_ms",
    "peak_over_first_s_N",
    "approach_area_first_s_Ns",
    "first3_ms",
    "utility",
    "submitted_protocol_ms",
    "late_bias_N",
    "B",
    "C",
    "S",
    "max_left_N",
    "max_right_N",
    "primary_mae_N",
]
table = pd.DataFrame(rows)
freeze = table[table.block.str.startswith("E")]
contrasts = []
for block, group in freeze.groupby("block"):
    if len(group) != 4:
        continue
    m = {v["method"]: v for v in group.to_dict(orient="records")}
    for a, b in [("A", "T"), ("R", "T"), ("A", "R"), ("A", "S"), ("R", "S")]:
        contrasts.append(
            dict(
                block=block,
                contrast=a + "-" + b,
                first_n=m[a]["number"],
                second_n=m[b]["number"],
                **{k: m[a][k] - m[b][k] for k in scores if pd.notna(m[a][k]) and pd.notna(m[b][k])},
            )
        )
csvout("contrasts.csv", contrasts)
if contrasts:
    print(
        freeze.groupby(["method", "version"])[["late_mae_N", "late_band03", "peak_over_first_s_N", "utility"]]
        .mean()
        .round(5)
        .to_string()
    )
(here / "evidence.json").write_text(
    json.dumps(
        {
            "site": site.as_posix(),
            "run": lock["code"],
            "open": digest(site / "F001-returned.json"),
            "records": witness,
            "versions": versions,
            "first": load(site / "first_pair.json"),
        },
        indent=1,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)
(here / "visible.json").write_text(
    json.dumps(
        {"rows": rows, "parts": parts, "curves": fs, "versions": versions, "contrasts": contrasts},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ),
    encoding="utf-8",
)
