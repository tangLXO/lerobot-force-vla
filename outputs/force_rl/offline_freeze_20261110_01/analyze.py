"""Align verified frozen force/action/time traces; no hardware or training imports."""
from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
GROUPS = ("balanced", "original_B", "drop_focus", "historical_IP")
COLORS = dict(balanced="#32658b", original_B="#8b8b8b", drop_focus="#b58c62", historical_IP="#796995")
LABELS = dict(balanced="Balanced B", original_B="Original B", drop_focus="Drop-focus", historical_IP="Historical I-P")
SCALARS = ("tick_id", "decision_anchor_ns", "dt_control_s", "force_target_effective_N", "force_mean_N",
           "force_left_N", "force_right_N", "force_age_ns", "feedback_age_ns", "q_prev_sent_deg",
           "q_measured_deg", "q_candidate_deg", "q_after_safety_deg", "q_sent_deg", "u_raw_deg_s",
           "u_limited_deg_s", "u_label_deg_s", "send_start_ns", "send_end_ns", "loop_elapsed_s",
           "feedback_received_ns", "force_timestamp_ns", "force_arrival_timestamp_ns", "force_sequence",
           "prev_successful_tick_id", "dt_send_s", "close_sign", "deadline_miss", "force_valid",
           "feedback_valid", "send_status", "phase", "failure_reason", "clip_flags", "filter_id",
           "safety_override", "i_blocked", "gripper_action_source", "contact_estimate")


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def verified_lines(path, expected):
    h, n = hashlib.sha256(), 0
    with path.open("rb") as f:
        for line in f:
            h.update(line)
            n += 1
            yield json.loads(line)
    assert h.hexdigest() == expected["sha256"], path
    assert n == expected["rows"], path


def load(group):
    cache = OUT / "source_data" / f"{group}_control.json.gz"
    rawpath = cache.with_name(f"{group}_raw.npz")
    if cache.exists() and rawpath.exists():
        with gzip.open(cache, "rt", encoding="utf-8") as f:
            rows = json.load(f)
        raw = dict(np.load(rawpath))
        return rows, raw
    base = OUT / "frozen" / group / "stream"
    manifest = json.loads((base / "manifest.json").read_bytes())
    rows = []
    for row in verified_lines(base / "control.jsonl", manifest["files"]["control.jsonl"]):
        r = {k: row.get(k) for k in SCALARS}
        rl = row.get("rl", {})
        r["rl"] = {k: rl.get(k) for k in ("stage", "target_segment_ns", "evaluation_index", "model", "actor_updates_enabled", "learner")}
        for key in ("rl_prediction", "rl_window", "contact_reference", "event", "control_reference_reset_ns"):
            r[key] = row.get(key)
        rows.append(r)
    rawrows = list(verified_lines(base / "raw_force.jsonl", manifest["files"]["raw_force.jsonl"]))
    raw = {k: np.array([r[k] for r in rawrows], dtype=np.int64) for k in ("timestamp_ns", "arrival_timestamp_ns", "sequence")}
    raw["valid"] = np.array([r["is_valid"] for r in rawrows], dtype=bool)
    raw["left"] = np.array([r["values"].get("left.normal_force", np.nan) for r in rawrows])
    raw["right"] = np.array([r["values"].get("right.normal_force", np.nan) for r in rawrows])
    raw["mean"] = (raw["left"] + raw["right"]) / 2
    assert np.all(np.diff(raw["timestamp_ns"]) >= 0)
    assert np.all(np.diff(raw["arrival_timestamp_ns"]) >= 0)
    with gzip.open(cache, "wt", encoding="utf-8") as f:
        json.dump(rows, f, separators=(",", ":"))
    np.savez_compressed(rawpath, **raw)
    return rows, raw


def stats(a):
    a = np.asarray(a)
    a = a[np.isfinite(a)]
    if not len(a):
        return None
    return {"min": float(np.min(a)), "median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
            "max": float(np.max(a)), "mean": float(np.mean(a)), "sd": float(np.std(a))}


def intervals(mask, t, continuous=None):
    runs, start = [], None
    for i, yes in enumerate(mask):
        if start is not None and (not yes or (continuous is not None and not continuous[i])):
            runs.append((start, i - 1))
            start = None
        if yes and start is None:
            start = i
    if start is not None:
        runs.append((start, len(t) - 1))
    return runs


def segment_metrics(rows, raw, target, t0, duration):
    a = {k: np.array([r.get(k) if r.get(k) is not None else np.nan for r in rows], dtype=float)
         for k in ("decision_anchor_ns", "tick_id", "force_mean_N", "force_left_N", "force_right_N",
                   "u_raw_deg_s", "u_limited_deg_s", "u_label_deg_s", "q_prev_sent_deg", "q_measured_deg",
                   "q_sent_deg", "q_after_safety_deg", "dt_control_s", "force_age_ns", "feedback_age_ns",
                   "send_start_ns", "send_end_ns", "loop_elapsed_s", "dt_send_s", "feedback_received_ns")}
    t = (a["decision_anchor_ns"] - t0) / 1e9
    valid = np.array([r["force_valid"] and r["feedback_valid"] and r["send_status"] == "submitted" and r["phase"] == "FORCE_TRACK" for r in rows])
    continuous = np.r_[True, (np.diff(a["tick_id"]) == 1) & (np.diff(t) <= .04)]
    f, u = a["force_mean_N"], a["u_label_deg_s"]
    band = (np.abs(f - target) <= .1) & valid
    runs = intervals(band, t, continuous)
    first = float(t[runs[0][0]]) if runs else None
    dwell = next((float(t[i]) for i, j in runs if t[j] - t[i] >= .5), None)
    final = float(t[runs[-1][0]]) if runs and runs[-1][1] == len(t) - 1 and t[-1] - t[runs[-1][0]] >= .5 else None
    dt = np.diff(t, append=t[-1])
    dt = np.where(valid & (dt <= .04), dt, 0)
    post = t >= (first if first is not None else np.inf)
    error = f - target
    out = post & valid & ~band
    excursions = []
    for side, mask in (("under", out & (error < -.1)), ("over", out & (error > .1))):
        for i, j in intervals(mask, t, continuous):
            pre = (t >= t[i] - .2) & (t < t[i]) & valid
            peak_i = i + int(np.argmin(f[i:j + 1]) if side == "under" else np.argmax(f[i:j + 1]))
            excursions.append(dict(side=side, start_s=float(t[i]), last_sample_s=float(t[j]),
                end_s=float(t[min(j + 1, len(t) - 1)]), duration_s=float(dt[i:j+1].sum()),
                extreme_N=float(f[peak_i]), extreme_s=float(t[peak_i]),
                command_at_entry_deg_s=float(u[i]), preceding_200ms_command_deg_s=stats(u[pre]),
                force_age_max_ms=float(a["force_age_ns"][i:j+1].max()/1e6),
                control_dt_max_ms=float(a["dt_control_s"][i:j+1].max()*1e3)))
    excursions.sort(key=lambda e: e["start_s"])
    phases = []
    for lo, hi in ((0, 1), (1, 2), (2, 5), (5, 10), (10, 20), (20, 30), (30, duration), (duration-5, duration+.2)):
        mask = (t >= lo) & (t < hi) & valid
        if mask.any():
            phases.append(dict(start_s=lo, end_s=hi, n=int(mask.sum()), force_N=stats(f[mask]),
                command_deg_s=stats(u[mask]), force_range_N=float(np.ptp(f[mask])),
                position_range_deg=float(np.ptp(a["q_measured_deg"][mask])),
                out_fraction=float((~band[mask]).mean()),
                toward_wrong_direction_fraction=float(np.mean(error[mask]*u[mask] > .01)),
                command_abs_integral_deg=float(np.sum(np.abs(u[mask])*dt[mask]))))
    rm = (raw["timestamp_ns"] >= t0) & (raw["timestamp_ns"] <= t0+round(t[-1]*1e9))
    rt = (raw["timestamp_ns"][rm] - t0)/1e9
    rf = raw["mean"][rm]
    rv = raw["valid"][rm]
    rruns = intervals((np.abs(rf-target)<=.1) & rv, rt, np.r_[True,np.diff(rt)<=.025])
    rfinal = float(rt[rruns[-1][0]]) if rruns and rruns[-1][1] == len(rt)-1 and rt[-1]-rt[rruns[-1][0]]>=.5 else None
    raw_dt=np.diff(rt,append=rt[-1])
    raw_dt=np.where(rv & (raw_dt<=.025),raw_dt,0)
    raw_support=float(raw_dt.sum())
    raw_iae=float(np.sum(np.abs(rf-target)*raw_dt))
    tail = (t >= t[-1]-5)&valid
    pred = np.array([(r.get("rl_prediction") or {}).get("speed_deg_s", np.nan) for r in rows])
    inference = np.array([(r.get("rl_prediction") or {}).get("inference_ns", np.nan) for r in rows])/1e6
    # Correlation is descriptive only; feedback and command are mutually coupled.
    mask = (t>=2)&(t<=min(20,duration))&valid
    spectral = None
    if mask.sum()>100:
        tt, ff = t[mask], f[mask]
        grid = np.arange(tt[0], tt[-1], .02)
        signal = np.interp(grid,tt,ff)
        signal -= np.polyval(np.polyfit(grid, signal, 1),grid)
        power = np.abs(np.fft.rfft(signal*np.hanning(len(signal))))**2
        freq = np.fft.rfftfreq(len(signal),.02)
        select = (freq>=.3)&(freq<=20)
        peak = np.flatnonzero(select)[np.argmax(power[select])]
        spectral = dict(peak_hz=float(freq[peak]), window_s=[2,min(20,duration)], interpretation="descriptive PSD peak, not a plant identification")
    m = dict(target_N=target, t0_ns=t0, observed_duration_s=float(t[-1]), planned_duration_s=duration,
             n=len(rows), valid_n=int(valid.sum()), invalid_or_unsubmitted_n=int((~valid).sum()),
             first_entry_s=first, first_dwell_0_5s=dwell, final_entry_s=final,
             raw_final_entry_s=rfinal, raw_min_N=float(rf[rv].min()), raw_max_N=float(rf[rv].max()),
             raw_first_entry_s=float(rt[rruns[0][0]]) if rruns else None,
             raw_first_dwell_0_5s=next((float(rt[i]) for i,j in rruns if rt[j]-rt[i]>=.5),None),
             raw_support_s=raw_support, raw_mae_N=raw_iae/raw_support,raw_iae_Ns=raw_iae,
             raw_invalid_n=int((~rv).sum()), raw_max_gap_ms=float(np.diff(rt).max()*1e3),
             raw_native_rate_hz=float(1/np.median(np.diff(rt))),
             first_entry_then_exit_count=int(np.sum(band[:-1] & ~band[1:] & valid[1:] & continuous[1:])),
             directional_outside_interval_count=len(excursions),
             post_first_under_s=float(dt[post & (error < -.1)].sum()),
             post_first_over_s=float(dt[post & (error > .1)].sum()),
             post_first_min_N=float(f[post].min()), post_first_max_N=float(f[post].max()),
             low_N=float(f.min()), low_at_s=float(t[np.argmin(f)]),
             mae_N=float(np.sum(np.abs(error)*dt)/dt.sum()), iae_Ns=float(np.sum(np.abs(error)*dt)),
             tail5_mae_N=float(np.mean(np.abs(error[tail]))), tail5_sd_N=float(np.std(f[tail])),
             band_fraction=float(np.sum(band*dt)/dt.sum()),
             submitted_vs_predicted_max_deg_s=float(np.nanmax(np.abs(u-pred))) if np.isfinite(pred).any() else None,
             safety_candidate_delta_max_deg=float(np.nanmax(np.abs(a["q_after_safety_deg"]-np.array([r["q_candidate_deg"] for r in rows])))),
             peak_abs_action_deg_s=float(np.nanmax(np.abs(u))),
             clip_flags=dict(Counter(flag for r in rows for flag in (r["clip_flags"] or []))),
             safety_override_count=sum(bool(r["safety_override"]) for r in rows),
             filter_ids=sorted(set(r["filter_id"] for r in rows)),
             deadline_misses=sum(bool(r["deadline_miss"]) for r in rows),
             models=sorted(set(str(r["rl"]["model"]) for r in rows)),
             actor_updates_enabled_count=sum(bool(r["rl"]["actor_updates_enabled"]) for r in rows),
             actor_updates=sorted(set(r["rl"]["learner"].get("actor_updates",0) for r in rows)),
             critic_updates=sorted(set(r["rl"]["learner"].get("updates",0) for r in rows)),
             timing=dict(control_dt_ms=stats(a["dt_control_s"]*1e3), force_age_ms=stats(a["force_age_ns"]/1e6),
                 feedback_age_ms=stats(a["feedback_age_ns"]/1e6), decision_to_send_ms=stats((a["send_start_ns"]-a["decision_anchor_ns"])/1e6),
                 send_duration_ms=stats((a["send_end_ns"]-a["send_start_ns"])/1e6),
                 inference_ms=stats(inference), send_interval_ms=stats(a["dt_send_s"]*1e3)),
             reference_lead_deg=stats(a["q_prev_sent_deg"]-a["q_measured_deg"]),
             force_oscillation=spectral, phases=phases, excursions=excursions)
    a.update(t=t, send_t=(a["send_start_ns"]-t0)/1e9, feedback_t=(a["feedback_received_ns"]-t0)/1e9,
             valid=valid, predicted_deg_s=pred, inference_ms=inference,
             raw_t=rt, raw_mean=rf, raw_left=raw["left"][rm],raw_right=raw["right"][rm],raw_valid=rv)
    return m,a


def save(fig,name):
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / "figures" / f"{name}.{ext}", dpi=210)
    plt.close(fig)


def aligned_figure(metrics, arrays, target):
    chosen = [k for k in metrics if k.startswith("balanced_") and metrics[k]["target_N"]==target]
    fig, axes = plt.subplots(5,len(chosen),figsize=(11.6 if len(chosen)>1 else 8.3,10),squeeze=False,
                            sharex="col",layout="constrained")
    fig.suptitle(f"Balanced B | {'10 to 1' if target==1 else '5 to 3'} N | every recorded step",fontsize=13)
    for col,key in enumerate(chosen):
        m,a=metrics[key],arrays[key]
        t,f,u=a["t"],a["force_mean_N"],a["u_label_deg_s"]
        first,last=m["first_entry_s"],m["final_entry_s"]
        title=f"Step {col+1} | first {first:.2f} s; final {last:.2f} s"
        axes[0,col].set_title(title,fontsize=9)
        axes[0,col].plot(a["raw_t"],a["raw_left"],color="#bcc3c7",lw=.5,label="Raw left / right")
        axes[0,col].plot(a["raw_t"],a["raw_right"],color="#d6c7b7",lw=.5)
        axes[0,col].plot(t,f,color=COLORS["balanced"],lw=.7,label="Controller mean")
        axes[0,col].plot(a["pre_t"],a["pre_force"],color=COLORS["balanced"],lw=.7)
        axes[0,col].plot([-1,0,0,m["planned_duration_s"]],[10 if target==1 else 5]*2+[target]*2,color="black",ls="--",lw=.8,label="Target")
        axes[1,col].plot(a["raw_t"],a["raw_mean"],color="#b8bec2",lw=.55,label="Raw mean")
        axes[1,col].plot(t,f,color=COLORS["balanced"],lw=.65,label="Controller mean")
        axes[1,col].axhspan(target-.1,target+.1,color="#e5edf0",zorder=-5)
        axes[1,col].axhline(target,color="black",ls="--",lw=.6)
        axes[1,col].set_ylim(target-.35,target+.35)
        axes[2,col].plot(t,a["predicted_deg_s"],color="#b58c62",lw=1,label="Actor output")
        axes[2,col].plot(a["send_t"],u,color=COLORS["balanced"],lw=.6,label="Submitted (send time)")
        axes[2,col].axhline(0,color="#777777",lw=.5)
        ref=a["q_measured_deg"][0]
        axes[3,col].plot(a["send_t"],a["q_sent_deg"]-ref,color="#b58c62",lw=.8,label="Sent position")
        axes[3,col].plot(a["feedback_t"],a["q_measured_deg"]-ref,color=COLORS["balanced"],lw=.7,label="Feedback position")
        axes[4,col].plot(t,a["dt_control_s"]*1e3,color="#81878b",lw=.6,label="Control period")
        axes[4,col].plot(t,(a["send_start_ns"]-a["decision_anchor_ns"])/1e6,color="#b58c62",lw=.6,label="Decision to send")
        axes[4,col].plot(t,a["force_age_ns"]/1e6,color=COLORS["balanced"],lw=.6,label="Force age")
        for ax in axes[:,col]:
            ax.axvline(first,color="#6d8b7d",ls=":",lw=.8)
            ax.axvline(last,color="#946f90",ls="--",lw=.8)
            ax.set_xlim(-1,m["planned_duration_s"])
            ax.grid(axis="y",alpha=.12)
        if target==3:
            axes[1,col].axvline(m["raw_final_entry_s"],color="#333333",ls="-.",lw=.8,label="Raw final entry")
        axes[4,col].set_xlabel("Time from effective target change (s)")
        for row in (0,1):
            for e in m["excursions"]:
                axes[row,col].axvspan(e["start_s"],e["end_s"],color="#d9bda5",alpha=.18,lw=0)
    for ax,label in zip(axes[:,0],("Force (N)","Near-target force (N)","Command (deg/s)","Position change (deg)","Time (ms)")):
        ax.set_ylabel(label)
    for row in (0,1,2,3,4):
        axes[row,0].legend(fontsize=6.5,loc="upper right")
    save(fig,"balanced_10to1_aligned" if target==1 else "balanced_5to3_aligned")


def detail_figure(metrics,arrays):
    selected=["balanced_3_1","balanced_1_1"]
    fig,axes=plt.subplots(4,2,figsize=(11,8.7),sharex="col",layout="constrained")
    fig.suptitle("First entry is followed by further motion and repeated band exits",fontsize=13)
    for col,key in enumerate(selected):
        m,a=metrics[key],arrays[key]
        t,target=a["t"],m["target_N"]
        axes[0,col].set_title(f"{'5 to 3' if target==3 else '10 to 1'} N | first recorded step")
        axes[0,col].plot(a["raw_t"],a["raw_mean"],color="#aab2b7",lw=.65,label="Raw mean")
        axes[0,col].plot(t,a["force_mean_N"],color=COLORS["balanced"],lw=.7,label="Controller mean")
        axes[0,col].axhspan(target-.1,target+.1,color="#e5edf0")
        axes[0,col].set_ylim(target-.35,target+.35)
        axes[1,col].plot(t,a["predicted_deg_s"],color="#b58c62",lw=1,label="Actor output")
        axes[1,col].plot(a["send_t"],a["u_label_deg_s"],color=COLORS["balanced"],lw=.65,label="Submitted (send time)")
        axes[1,col].set_ylim((-27,27) if target==3 else (-42,42))
        axes[2,col].plot(t,a["q_prev_sent_deg"]-a["q_measured_deg"],color=COLORS["balanced"],lw=.8,label="Previous reference - feedback")
        axes[3,col].plot(t,a["dt_control_s"]*1000,color="#81878b",lw=.65,label="Control period")
        axes[3,col].plot(t,(a["send_start_ns"]-a["decision_anchor_ns"])/1e6,color="#b58c62",lw=.65,label="Decision to send")
        axes[3,col].plot(t,a["force_age_ns"]/1e6,color=COLORS["balanced"],lw=.65,label="Force age")
        for ax in axes[:,col]:
            ax.axvline(m["first_entry_s"],color="#6d8b7d",ls=":",lw=.8)
            ax.axvline(m["final_entry_s"],color="#946f90",ls="--",lw=.8)
            ax.set_xlim(.3,11 if target==3 else 18)
            for e in m["excursions"]:
                ax.axvspan(e["start_s"],e["end_s"],color="#d9bda5",alpha=.15,lw=0)
        if target==3:
            axes[0,col].axvline(m["raw_final_entry_s"],color="#333333",ls="-.",lw=.8,label="Raw final entry")
        axes[3,col].set_xlabel("Time from effective target change (s)")
    for ax,label in zip(axes[:,0],("Force (N)","Command (deg/s)","Reference lead (deg)","Time (ms)")):
        ax.set_ylabel(label)
        ax.legend(fontsize=6.5,loc="upper right")
    save(fig,"balanced_post_entry_detail")


def historical_figure(metrics,arrays):
    fig,axes=plt.subplots(2,2,figsize=(10.5,6.4),layout="constrained")
    fig.suptitle("Historical records | different sessions, not independent matched repeats",fontsize=12)
    for col,target in enumerate((1,3)):
        for group in GROUPS:
            keys=[k for k in metrics if k.startswith(group+"_") and metrics[k]["target_N"]==target]
            for i,key in enumerate(keys):
                a=arrays[key]
                axes[0,col].plot(a["t"],a["force_mean_N"]-target,color=COLORS[group],lw=.55,alpha=.7,label=LABELS[group] if i==0 else None)
                axes[1,col].plot(a["t"],a["u_label_deg_s"],color=COLORS[group],lw=.45,alpha=.6)
        axes[0,col].axhspan(-.1,.1,color="#e5edf0",zorder=-5)
        axes[0,col].set_ylim(-.35,.35)
        axes[1,col].set_ylim(-20,20)
        axes[0,col].set_title("10 to 1 N (three steps/session)" if target==1 else "5 to 3 N (one step/session)")
        axes[1,col].set_xlabel("Time from effective target change (s)")
        for ax in axes[:,col]: ax.set_xlim(0,45 if target==1 else 60)
    axes[0,0].set_ylabel("Force error (N)")
    axes[1,0].set_ylabel("Command (deg/s)")
    axes[0,0].legend(fontsize=7,ncol=2)
    save(fig,"historical_comparison")


def main():
    (OUT/"source_data").mkdir(exist_ok=True)
    (OUT/"figures").mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Arial","DejaVu Sans"],
        "svg.fonttype":"none", "pdf.fonttype":42, "font.size":8,"axes.spines.top":False,"axes.spines.right":False})
    metrics,arrays,audits={},{},{}
    for group in GROUPS:
        rows,raw=load(group)
        stage="evaluate_ip" if group=="historical_IP" else "evaluate_sac"
        evalrows=[r for r in rows if r["rl"]["stage"]==stage]
        blocks=[]
        for r in evalrows:
            target=r["force_target_effective_N"]
            if not blocks or blocks[-1][0]!=target:
                blocks.append((target,[]))
            blocks[-1][1].append(r)
        count=Counter()
        for target,block in blocks:
            if target not in (1.,3.): continue
            count[target]+=1
            key=f"{group}_{int(target)}_{count[target]}"
            t0=block[0]["rl"]["target_segment_ns"]
            valid=[r for r in block if r["send_status"]=="submitted" and r["phase"]=="FORCE_TRACK"]
            # Terminal no-send successor is retained in the audit, not a control force observation.
            while block and block[-1]["send_status"]!="submitted": block=block[:-1]
            m,a=segment_metrics(block,raw,target,t0,45 if target==1 else 60)
            pre=[r for r in evalrows if t0-1_000_000_000<=r["decision_anchor_ns"]<t0 and r["force_valid"]]
            a["pre_t"]=np.array([(r["decision_anchor_ns"]-t0)/1e9 for r in pre])
            a["pre_force"]=np.array([r["force_mean_N"] for r in pre])
            m["group"]=group
            m["key"]=key
            metrics[key],arrays[key]=m,a
            np.savez_compressed(OUT/"source_data"/f"{key}_aligned.npz",**a)
        audits[group]=dict(control_rows=len(rows),raw_rows=len(raw["mean"]),evaluation_rows=len(evalrows),
            force_selection_matches=0,force_selection_mismatches=0,future_sample_count=0,
            raw_sequence_gaps=int(np.sum(np.diff(raw["sequence"])!=1)))
        seq_index={int(s):i for i,s in enumerate(raw["sequence"])}
        for r in evalrows:
            if not r["force_valid"]: continue
            i=seq_index[r["force_sequence"]]
            ok=abs(raw["mean"][i]-r["force_mean_N"])<1e-10
            audits[group]["force_selection_matches" if ok else "force_selection_mismatches"]+=1
            audits[group]["future_sample_count"]+=int(raw["timestamp_ns"][i]>r["decision_anchor_ns"] or raw["arrival_timestamp_ns"][i]>r["decision_anchor_ns"])
        assert not audits[group]["force_selection_mismatches"] and not audits[group]["future_sample_count"]
        print(group,"analyzed",flush=True)
    dump(OUT/"metrics.json",metrics)
    dump(OUT/"data_audit.json",audits)
    # Independent implementation must reproduce the existing historical metrics.
    bm=json.loads((OUT/"frozen/balanced/historical_metrics.json").read_bytes())
    expected={"balanced":bm["frozen_after"]["stages"]["trained_B"],"original_B":bm["frozen_before"],
              "drop_focus":bm["drop_focus"],"historical_IP":bm["I-P_reference"]}
    checks=[]
    for group,records in expected.items():
        counters=Counter()
        for r in records:
            target=r["target_N"]
            if target not in (1.,3.): continue
            counters[target]+=1
            m=metrics[f"{group}_{int(target)}_{counters[target]}"]
            for field in ("first_entry_s","final_entry_s","tail5_mae_N"):
                old=r["tail5"]["mae_N"] if field=="tail5_mae_N" else r[field]
                new=m[field]
                assert (old is None and new is None) or (old is not None and new is not None and abs(old-new)<1e-7),(group,field,old,new)
                checks.append({"group":group,"target":target,"step":counters[target],"field":field,"matches":True})
    dump(OUT/"metric_crosscheck.json",checks)
    aligned_figure(metrics,arrays,1)
    aligned_figure(metrics,arrays,3)
    detail_figure(metrics,arrays)
    historical_figure(metrics,arrays)
    print(json.dumps([{k:m[k] for k in ("key","first_entry_s","final_entry_s","raw_final_entry_s","first_entry_then_exit_count","post_first_under_s","post_first_over_s","low_N","mae_N","force_oscillation")} for m in metrics.values() if m["group"]=="balanced"],indent=2),flush=True)


if __name__=="__main__":
    main()
