"""Replay frozen Actor on real causal windows; isolated input probes, not a plant simulation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from analyze import OUT, dump, load, stats
from lerobot.force_rl import learner, model, observations
from lerobot.force_rl.learner import load_policy
from lerobot.force_rl.model import ObservationBatch, collate
from lerobot.force_rl.observations import Observation


def main():
    torch.set_num_threads(1)
    index={r["path"]:r for r in json.loads((OUT/"frozen/source_index.json").read_bytes())}
    root=OUT.parents[2]
    for module in (learner,model,observations):
        p=Path(module.__file__).resolve()
        rel=p.relative_to(root).as_posix()
        assert hashlib.sha256(p.read_bytes()).hexdigest()==index[rel]["sha256"]
    policy=load_policy(OUT/"frozen/balanced/deployment.pt")
    actor,normalization,scale,metadata=policy
    actor.eval()
    assert not actor.config.actor_control_dt
    rows,raw=load("balanced")
    previous={r["tick_id"]:r["u_label_deg_s"] for r in rows}
    wanted=[r for r in rows if r["rl"]["stage"]=="evaluate_sac" and r["force_target_effective_N"] in (1,3)
            and r["send_status"]=="submitted" and r["phase"]=="FORCE_TRACK"]
    starts={}
    segments=[]
    for r in wanted:
        target=r["force_target_effective_N"]
        if not segments or (r["decision_anchor_ns"]-segments[-1][-1]["decision_anchor_ns"])/1e9>1:
            segments.append([])
        segments[-1].append(r)
    for i,segment in enumerate(segments):
        for r in segment: starts[r["tick_id"]]=(i,segment[0]["rl"]["target_segment_ns"])
    samples=[]
    window_checks=0
    for r in wanted:
        w=r["rl_window"];now=r["decision_anchor_ns"]
        lo=np.searchsorted(raw["timestamp_ns"],w["start_ns"],side="right")
        hi=np.searchsorted(raw["timestamp_ns"],now,side="right")
        ix=np.arange(lo,hi)
        ix=ix[raw["arrival_timestamp_ns"][ix]<=now]
        seq=raw["sequence"][ix]
        assert (len(ix),int(seq.min()),int(seq.max()))==(w["count"],w["first_seq"],w["last_seq"])
        hist=np.zeros((len(ix),5),dtype=np.float32)
        hist[:,:2]=np.column_stack((raw["left"][ix],raw["right"][ix]))
        hist[~raw["valid"][ix],:2]=0
        hist[1:,2]=np.diff(raw["timestamp_ns"][ix])/1e9
        hist[:,3]=(now-raw["timestamp_ns"][ix])/1e9
        hist[:,4]=raw["valid"][ix]
        latest=ix[np.flatnonzero(raw["valid"][ix])[-1]]
        assert abs(raw["mean"][latest]-r["force_mean_N"])<1e-10
        prev=previous[r["prev_successful_tick_id"]]
        assert prev is not None
        state=np.array([r["force_target_effective_N"],r["force_target_effective_N"]-r["force_mean_N"],
            r["close_sign"]*(r["q_prev_sent_deg"]-r["q_measured_deg"]),prev,r["dt_control_s"],
            (now-r["rl"]["target_segment_ns"])/1e9,1,w["covered_s"],w["valid_fraction"],0],dtype=np.float32)
        samples.append(Observation(hist,state))
        window_checks+=1
    mean=np.array(normalization.state_mean)
    std=np.array(normalization.state_scale)
    all_values=[]
    variants=("original","zero_rate","zero_reference_lead","zero_previous_action","direct_dt_40ms","rate_plus_0_5","rate_minus_0_5")
    with torch.inference_mode():
        for offset in range(0,len(samples),128):
            sub=samples[offset:offset+128]
            batch=collate(sub,normalization,"cpu")
            outputs={}
            for name in variants:
                state=batch.state.clone()
                if name=="zero_rate":state[:,0]=float(-mean[0]/std[0])
                if name=="zero_reference_lead":state[:,2]=float(-mean[2]/std[2])
                if name=="zero_previous_action":state[:,3]=float(-mean[3]/std[3])
                if name=="direct_dt_40ms":state[:,4]=float((.04-mean[4])/std[4])
                if name=="rate_plus_0_5":state[:,0]+=.5/std[0]
                if name=="rate_minus_0_5":state[:,0]-=.5/std[0]
                predicted=actor(ObservationBatch(batch.history,batch.mask,state)).numpy()
                outputs[name]=np.array([scale.denormalize(float(v)) for v in predicted])
            # Raw dt affects rate construction even when the Actor's direct dt feature is disabled.
            altered=[]
            for obs in sub:
                s=obs.state.copy();s[4]=.02
                altered.append(Observation(obs.history,s))
            b20=collate(altered,normalization,"cpu")
            outputs["raw_dt_20ms"]=np.array([scale.denormalize(float(v)) for v in actor(b20).numpy()])
            rate=(batch.state[:,0].numpy()*std[0]+mean[0])
            for j,r in enumerate(wanted[offset:offset+len(sub)]):
                segment,t0=starts[r["tick_id"]]
                all_values.append(dict(tick_id=r["tick_id"],segment=segment,t_s=(r["decision_anchor_ns"]-t0)/1e9,
                    target_N=r["force_target_effective_N"],force_N=r["force_mean_N"],
                    logged_deg_s=r["rl_prediction"]["speed_deg_s"],force_rate_N_s=float(rate[j]),
                    reference_lead_deg=float(sub[j].state[2]),previous_action_deg_s=float(sub[j].state[3]),
                    **{name:float(values[j]) for name,values in outputs.items()}))
            if offset%1024==0:print(f"replayed {min(offset+128,len(samples))}/{len(samples)}",flush=True)
    error=np.array([r["original"]-r["logged_deg_s"] for r in all_values])
    assert np.max(np.abs(error))<.002,stats(np.abs(error))
    report=dict(replayed_windows=window_checks,prediction_error_abs_deg_s=stats(np.abs(error)),
        actor_control_dt=actor.config.actor_control_dt,actor_target_age=actor.config.actor_target_age,
        relative_force_rate=normalization.relative_force_rate,
        direct_dt_intervention_max_difference_deg_s=max(abs(r["original"]-r["direct_dt_40ms"]) for r in all_values),
        interpretation="Single-input action sensitivity on recorded observations. Counterfactual outputs do not predict closed-loop force or prove that a feature should be removed.",
        windows={})
    for segment in range(len(segments)):
        for lo,hi in ((1,3),(3,10),(10,17),(20,40)):
            rr=[r for r in all_values if r["segment"]==segment and lo<=r["t_s"]<hi]
            if not rr:continue
            report["windows"][f"segment{segment}_{lo}_{hi}"]={
                "n":len(rr),"target_N":rr[0]["target_N"],"force_rate_N_s":stats([r["force_rate_N_s"] for r in rr]),
                "rate_slope_deg_per_N":stats([r["rate_plus_0_5"]-r["rate_minus_0_5"] for r in rr]),
                "outputs":{name:stats([r[name] for r in rr]) for name in (*variants,"raw_dt_20ms")},
                "output_changes":{name:stats([r[name]-r["original"] for r in rr]) for name in (*variants[1:],"raw_dt_20ms")}}
    dump(OUT/"actor_probe_summary.json",report)
    dump(OUT/"source_data/actor_probe_rows.json",all_values)
    print(json.dumps({k:v for k,v in report.items() if k!="windows"},indent=2),flush=True)


if __name__=="__main__":
    main()
