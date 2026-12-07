"""Summarize the common preload of each real trial separately from its scored evaluation."""
import hashlib
import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def audit(slot):
    run = ROOT / "runs" / slot
    rawfile = run / "trace/raw_force.jsonl"
    control = run / "trace/control.jsonl"
    rows = [json.loads(l) for l in control.read_bytes().splitlines()]
    raw = [json.loads(l) for l in rawfile.read_bytes().splitlines()]
    good = [r for r in raw if r["is_valid"]]
    trial = read(run / "trial.json")
    receipt = read(run / "run_receipt.json")
    mf = read(run / "trace/manifest.json")
    assert mf["files"]["control.jsonl"]["sha256"] == digest(control)
    assert mf["files"]["raw_force.jsonl"]["sha256"] == digest(rawfile)
    assert trial["learner_enabled"] is False and mf["metadata"]["backend"] == "b601"
    target = trial["startup_preload_N"]
    observed = [r for r in rows if (r.get("rl") or {}).get("stage", "").startswith("evaluate_")]
    starts = read(ROOT / "../probe_matched_contact/probe.json")
    pre = [r for r in rows if r["phase"] == "FORCE_TRACK" and r["send_status"] == "submitted" and (r.get("rl") or {}).get("stage") == "ip"]
    lo = pre[0]["decision_anchor_ns"]
    hi = pre[-1]["decision_anchor_ns"]
    sides = ["left.normal_force", "right.normal_force"]
    area = duration = 0.0
    for a, b in itertools.pairwise(raw):
        if not (a["is_valid"] and b["is_valid"]) or not 0 < b["timestamp_ns"]-a["timestamp_ns"] <= 10_000_000:
            continue
        dt = max(0, min(hi, b["timestamp_ns"]) - max(lo, a["timestamp_ns"])) / 1e9
        duration += dt
        area += abs(sum(a["values"][k] for k in sides)/2 - target)*dt
    def candidate(r):
        if r["phase"] != "FORCE_TRACK" or r["send_status"] != "submitted" or r.get("clip_flags") or r.get("safety_override") or r.get("contact_alignment_pending"):
            return False
        vals = {"left_N":r["force_left_N"],"right_N":r["force_right_N"],"measured_close_deg":r["close_sign"]*r["q_measured_deg"],"lead_deg":r["close_sign"]*(r["q_sent_deg"]-r["q_measured_deg"])}
        return (abs(r["force_mean_N"]-target) <= min(starts["match_max_span"][k] for k in ("left_N","right_N"))/3 and
                all(starts["start_limits"][k][0] <= v <= starts["start_limits"][k][1] for k,v in vals.items()))
    spans = [list(group) for valid, group in itertools.groupby(rows,key=candidate) if valid]
    shutdown = receipt["shutdown"]
    metrics = mf["metadata"].get("rl_final",{}).get("rl",{})
    files = [run/"physical_observation.json",run/"trial.json",run/"run_receipt.json",
             run/"trace/manifest.json",ROOT/f"{slot}_before.json",ROOT/f"{slot}_reseat.json"]
    return dict(slot=slot,method=trial["method"],uid=mf["run_uid"],placement_observed=read(ROOT/f"{slot}_reseat.json"),
                passive_before=read(ROOT/f"{slot}_before.json")["analysis"]["phase_results"]["manual_unload_rest"]["terminal_half_median"],
                control_rows=len(rows),raw_count=len(raw),valid_raw=len(good),preload_submitted_ticks=len(pre),
                preload_native_mean_time_weighted_mae_N=area/duration if duration else None,
                preload_duration_s=duration,preload_elapsed_s=(hi-lo)/1e9,
                selected_preload_range_N=[min(r["force_mean_N"] for r in pre),max(r["force_mean_N"] for r in pre)],
                peak_abs_native_N_entire_record={side:max(abs(r["values"][side+".normal_force"]) for r in good) for side in ("left","right")},
                candidate_preload_sequences_ticks=[[g[0]["tick_id"],g[-1]["tick_id"]] for g in spans],
                max_candidate_settle_ms=max(((g[-1]["decision_anchor_ns"]-g[0]["decision_anchor_ns"])/1e6 for g in spans),default=0),
                evaluation_ticks=len(observed), observed_evaluation_indices=sorted({r["rl"]["evaluation_index"] for r in observed}),
                adaptive_usable_evaluation_ticks=sum((r.get("adaptive_ip") or {}).get("usable") is True for r in observed),
                adaptive_nonunit_multiplier_ticks=sum((r.get("adaptive_ip") or {}).get("multiplier",1.0)!=1.0 for r in observed),
                learning_updates=metrics.get("learner",{}).get("updates"), interaction_training_steps=metrics.get("interaction_steps"),
                receipt_outcome=receipt["outcome"],final_failure=rows[-1].get("failure_reason"),operator_error=receipt["operator_error"],run_error=receipt["error"],
                shutdown_disabled_status=shutdown["fault_disposition"].get("disabled_feedback_observed"),transport_closed=shutdown["transport_closed"],
                source_sha256={str(p.relative_to(ROOT)):digest(p) for p in files})


if __name__ == "__main__":
    data = [audit(s) for s in ("B1-G1","B1-G2","B1-G3")]
    (ROOT / "readback.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
