"""Frozen-GRU diagnostics on real training and Teacher windows. Run with project uv environment."""
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
FIRST = OUT.parents[1]/"b601-offline-batch1-20261201"/"gru"
REPO = Path(os.environ.get("B601_REPO", "C:/Users/BEAR/Desktop/lerobot-force-vla"))
OLD = REPO.parent / "force-vla-cerebellum-offline-20261111"
sys.path[:0] = [str(REPO/"src"), str(OLD)]
from lerobot.force_student.causal import CausalRegressionInference, FEATURES, ObservationHistory, OwnerObservationContext, observation_packet
from lerobot.force_student.data import student_decision
from run_causal_history import build
from run_offline import load_data


def read(p):
    return json.loads(p.read_bytes())


def csv_read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT/name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ctrl(path):
    with path.open("rb") as f:
        return list(map(json.loads, f))


def observation(source, run, tick, config, row, frame="", obj="bottle"):
    return dict(source=source, run=run, frame=frame, tick=tick, obj=obj, target=row["force_target_effective_N"],
        kp=config["kp_deg_per_N"], ki=config["ki_deg_per_N_s"], contact_N=row["contact_force_threshold_N"],
        force=row["force_mean_N"], left=row["force_left_N"], right=row["force_right_N"],
        error=row["force_target_effective_N"]-row["force_mean_N"], dt=row["dt_control_s"],
        lead=row["close_sign"]*(row["q_prev_sent_deg"]-row["q_measured_deg"]), gain_group=f'{config["kp_deg_per_N"]:g}/{config["ki_deg_per_N_s"]:g}',
        truth=row["close_sign"]*(row["q_sent_deg"]-row["q_prev_sent_deg"]),
        under=row["force_target_effective_N"]-row["force_mean_N"]>.5, core_air=False,
        t0=False, indiff=False, trend=None, A=None, B=None)


def dataset(model):
    inputs, metadata, source_proof = [], [], {}
    protocol = read(REPO/"outputs/student_closed_loop_20261117/paired_finetune/protocol.json")
    orig = Path(protocol["initialization"])
    assert sha(orig) == protocol["initial_sha256"]
    assert torch.load(orig, map_location="cpu", weights_only=True)["normalization"] == model.normalization
    _, episodes = load_data()
    for e, ep in episodes:
        root = Path(e["root"])
        path = root/e["input_evidence"]["control"]["path"]
        source_proof[str(path)] = sha(path)
        assert source_proof[str(path)] == e["input_evidence"]["control"]["sha256"]
        rows = ctrl(path)
        conf = read(root/"meta"/"teacher_episodes"/(e["episode_uid"]+".json"))["provenance"]["run_config"]["teacher"]
        x, _, _ = build([(e,ep)], {e["episode_uid"]: rows}, model.normalization)
        ix = np.flatnonzero(ep["supervised"])
        np.testing.assert_allclose(ep["label"][ix],[rows[i]["u_label_deg_s"] for i in ix], rtol=1e-6, atol=1e-5)
        assert len(x) == len(ix)
        for j,i in enumerate(ix):
            inputs.append(x[j].numpy())
            metadata.append(observation("base", rows[i]["run_uid"][:8], rows[i]["tick_id"], conf, rows[i],obj=e["object_id"]))
    for stream in map(Path, protocol["training_runs"]):
        path = stream/"control.jsonl"
        source_proof[str(path)] = sha(path)
        assert source_proof[str(path)] == protocol["input_hashes"][str(path)]
        conf = read(stream.parents[2]/"protocol.json")["teacher"]
        rows = ctrl(path)
        hist = ObservationHistory(model.normalization)
        ctx = OwnerObservationContext(rows[0]["run_uid"], "same_recorded_coordinates", 60_000_000)
        for row in rows:
            w,_ = hist.observe(observation_packet(row, ctx, "fixed_training_checkpoint"))
            if student_decision(row) and row.get("label_valid") and row.get("teacher_active"):
                assert w is not None and row["send_status"]=="submitted"
                inputs.append(w)
                metadata.append(observation("finetune", row["run_uid"][:8], row["tick_id"], conf,row))
            hist.finish(row)
    first = read(FIRST/"receipt.json")
    first_ticks={(r["run"],int(r["tick"])):r for r in csv_read(FIRST/"ticks.csv")}
    norm=model.normalization
    for run in first["runs"]:
        root=Path(run["root"])
        manpath,=root.glob("meta/teacher_episodes/*.json")
        man=read(manpath)
        cfg=man["provenance"]["run_config"]["teacher"]
        assert not cfg["p_force_filter_tau_s"] and cfg["integral_deadband_N"]==.03
        path=root/man["files"]["control"]["path"]
        source_proof[str(path)]=sha(path)
        assert source_proof[str(path)]==run["control_sha256"]
        window=deque(maxlen=20)
        for row in ctrl(path):
            window.append(row)
            if row.get("gripper_action_source")!="teacher":
                continue
            rec=first_ticks[run["run"],row["tick_id"]]
            a=observation("dev",run["run"],row["tick_id"],cfg,row,int(rec["frame"]),
                obj="plush" if rec["object"]=="small_plush_toy" else "bottle")
            a.update(core_air=rec["core_air"]=="True",t0=rec["first_200ms"]=="True",trend=float(rec["trend_N"]))
            assert not row["clip_flags"] and not row["p_filter_active"] and not row["i_blocked"] and row["delta_setpoint_deg"]==0
            for gain,kp,ki in [("A",2.5,12),("B",2,25)]:
                a[gain]=ki*a["dt"]*a["error"]*float(abs(a["error"])>.03)-kp*a["trend"]
            expected=a["A"] if a["kp"]==2.5 else a["B"]
            assert abs(expected-a["truth"]) < 1.5e-5
            obs=[]
            for r in window:
                m=r["force_mean_N"]
                obs.append([r["force_left_N"],r["force_right_N"],m,r["force_target_effective_N"],
                    r["force_target_effective_N"]-m,r["close_sign"]*(r["q_prev_sent_deg"]-r["q_measured_deg"]),
                    r["dt_control_s"],(r["decision_anchor_ns"]-r["force_timestamp_ns"])/1e9,float(m>=r["contact_force_threshold_N"])])
            w=np.ones((20,10),np.float32)
            w[:,:9]=(np.asarray(obs)-norm["feature_mean"])/norm["feature_scale"]
            assert hashlib.sha256(w.tobytes()).hexdigest()==rec["window_sha256"]
            inputs.append(w)
            a["original_gru"]=float(rec["gru_delta_deg"])
            metadata.append(a)
    sources=Counter(a["source"] for a in metadata)
    assert sources==dict(base=9584,finetune=611,dev=2735)
    return np.stack(inputs),metadata,source_proof


def signs(x):
    return np.where(x>.02,1,np.where(x<-.02,-1,0))


def prediction(model, x):
    with torch.inference_mode():
        y=torch.cat([model.model(t) for t in torch.from_numpy(x).split(192)]).numpy().reshape(-1)
    return y*model.normalization["action_scale_deg_s"]+model.normalization["action_mean_deg_s"]


def physical(x,norm):
    return x[:,:,:9].astype(np.float64)*norm["feature_scale"]+norm["feature_mean"]


def stats(values):
    return dict(zip(("min","p05","median","p95","max"),map(float,np.percentile(values,[0,5,50,95,100]))))


def audit_history(x, m, model):
    dt=np.array([r["dt"] for r in m])
    truth=np.array([r["truth"] for r in m])
    bylen={}
    for keep in [1,5,10,20]:
        z=x.copy()
        z[:,:20-keep,:]=0
        bylen[keep]=prediction(model,z)*dt
    dev=[i for i,r in enumerate(m) if r["source"]=="dev"]
    np.testing.assert_allclose(bylen[20][dev],[m[i]["original_gru"] for i in dev],rtol=2e-5,atol=5e-5)
    values=physical(x,model.normalization)
    masks=x[:,:,-1].astype(bool)
    cov=defaultdict(list)
    for i,r in enumerate(m):
        r["nvalid"]=int(masks[i].sum())
        r["full"]=r["nvalid"]==20
        for k,v in bylen.items():
            r["pred"+str(k)]=v[i]
        r["opposite20"]=int(signs(r["truth"])*signs(r["pred20"])==-1)
        r["opposite1"]=int(signs(r["truth"])*signs(r["pred1"])==-1)
        r["span_s"]=sum(values[i,-r["nvalid"]+1:,6]) if r["nvalid"]>1 else 0.
        r["imbalance_N"]=r["left"]-r["right"]
        r["zlead"]=float(x[i,-1,5])
        if r["trend"] is None and r["nvalid"]>=2:
            r["trend"]=float(values[i,-1,2]-values[i,-2,2])
        cov[r["source"], r["obj"], r["target"],r["gain_group"]].append(i)
    rows=[]
    for group,indices in cov.items():
        for phase, selected in [("all",indices),("under",[i for i in indices if m[i]["under"]])]:
            if not selected:continue
            for name in ("lead","error","imbalance_N","trend","nvalid","span_s","contact_N"):
                vv=[m[i][name] for i in selected if m[i][name] is not None]
                if vv: rows.append(dict(source=group[0],obj=group[1],target=group[2],gain=group[3],phase=phase,
                        runs=len({m[i]["run"] for i in selected}),feature=name,n=len(vv),**stats(vv)))
    write("coverage.csv",rows)
    groupmap={}
    for stage in ("base","finetune","dev"):
        groupmap[stage]=np.array([r["source"]==stage for r in m])
    for run in {r["run"] for r in m if r["source"]=="dev"}:
        groupmap["run:"+run]=np.array([r["source"]=="dev" and r["run"]==run for r in m])
    for tag,fn in {"plush5B_under":lambda a:a["obj"]=="plush" and a["target"]==5 and a["kp"]==2 and a["under"],
            "plush2_air_under":lambda a:a["obj"]=="plush" and a["target"]==2 and a["core_air"] and a["under"],
            "plush5A_under":lambda a:a["obj"]=="plush" and a["target"]==5 and a["kp"]==2.5 and a["under"],
            "bottle5A_under":lambda a:a["obj"]=="bottle" and a["target"]==5 and a["kp"]==2.5 and a["under"],
            "bottle5B_under":lambda a:a["obj"]=="bottle" and a["target"]==5 and a["kp"]==2 and a["under"]}.items():
        groupmap[tag]=np.array([r["source"]=="dev" and fn(r) for r in m])
    hist=[]
    for group,mask in groupmap.items():
        for keep,y in bylen.items():
            ind=np.where(mask)[0]
            pred,ytrue=y[ind],truth[ind]
            hist.append(dict(group=group,keep=keep,n=len(ind),mae=float(np.mean(abs(pred-ytrue))),
                zero_mae=float(np.mean(abs(ytrue))),mean_prediction=float(np.mean(pred)),mean_teacher=float(np.mean(ytrue)),
                rms_change_vs_full=float(np.sqrt(np.mean((pred-bylen[20][ind])**2))),
                material_opposite=int(sum(signs(pred)*signs(ytrue)==-1)),both_moving=int(sum((signs(pred)!=0)&(signs(ytrue)!=0))),
                n_changed_sign_from_full=int(sum(signs(pred)*signs(bylen[20][ind])==-1))))
    write("history_sensitivity.csv",hist)
    return values,groupmap


def nearest(values,m,groupmap):
    # Fixed physical tolerances for complete 20-step observed histories. Max ratio across channels.
    true=np.array([r["truth"] for r in m])
    run=np.array([r["run"] for r in m])
    source=np.array([r["source"] for r in m])
    target=np.array([r["target"] for r in m])
    obj=np.array([r["obj"] for r in m])
    kp=np.array([r["kp"] for r in m])
    full=np.array([r["full"] for r in m])
    z=torch.tensor(values,dtype=torch.float64)
    physical_channels=[(z[:,:,2],.25),(z[:,:,0]-z[:,:,1],.25),(z[:,:,5],1.),(z[:,:,6],.002),(z[:,:,7],.002)]
    use=np.where(source=="dev")[0]
    output=[]
    for begin in range(0,len(use),48):
        ix=use[begin:begin+48]
        dist=torch.zeros((len(ix),len(m)),dtype=torch.float64)
        for array,scale in physical_channels:
            rms=torch.cdist(array[ix],array)/np.sqrt(20)
            dist=torch.maximum(dist,rms/scale)
        for array,scale in [(z[:,-1,2],.25), (z[:,-1,2]-z[:,-2,2],.1), (z[:,-1,5],1.)]:
            dist=torch.maximum(dist,abs(array[ix,None]-array[None,:])/scale)
        # Binary contact can disagree at two boundary rows under the primary tolerance.
        contacts=torch.cdist(z[ix,:,8],z[:,:,8]).square()
        dist=torch.maximum(dist,contacts/2)
        dist=dist.numpy()
        for k,i in enumerate(ix):
            same=(run!=run[i]) & full & (target==target[i])
            for pair,mask in [("train",source!="dev"),("dev_same_gain_other_object",(source=="dev")&(kp==kp[i])&(obj!=obj[i])),
                    ("dev_same_object_other_gain",(source=="dev")&(kp!=kp[i])&(obj==obj[i])),
                    ("dev_same_object_same_gain",(source=="dev")&(kp==kp[i])&(obj==obj[i]))]:
                possible=np.where(same&mask)[0]
                record=dict(run=run[i],frame=m[i]["frame"],group=pair,under=m[i]["under"],teacher_deg=true[i],
                    other_run=None,other_tick=None,other_source=None,other_teacher_deg=None,distance=None,
                    matches_at_1=0, matches_at_2=0, matched_opposite_at_1=0, matched_opposite_at_2=0,
                    nearest_opposite=None)
                if len(possible):
                    d=dist[k,possible]
                    j=possible[np.argmin(d)]
                    record.update(other_run=run[j],other_tick=m[j]["tick"],other_source=source[j],other_teacher_deg=true[j],
                        distance=float(dist[k,j]),nearest_opposite=int(signs(true[i])*signs(true[j])==-1))
                    for cut in (1,2):
                        choices=possible[d<=cut+1e-10]
                        record["matches_at_"+str(cut)]=len(choices)
                        record["matched_opposite_at_"+str(cut)]=int(np.sum(signs(true[i])*signs(true[choices])==-1))
                output.append(record)
    write("nearest_per_tick.csv",output)
    bykey={(r["run"],r["frame"],r["group"]):r for r in output}
    summary=[]
    for g,mask in groupmap.items():
        ix=np.flatnonzero(mask&(source=="dev"))
        if not len(ix):continue
        for typ in {r["group"] for r in output}:
            rows=[bykey[run[i],m[i]["frame"],typ] for i in ix]
            for cutoff in (1,2):
                matches=[r for r in rows if r["matches_at_"+str(cutoff)]>0]
                summary.append(dict(group=g,reference=typ,cutoff=cutoff,n=len(rows),matched_queries=len(matches),
                    nearest_opposite=sum(r["nearest_opposite"] for r in matches),any_opposite=sum(r["matched_opposite_at_"+str(cutoff)]>0 for r in matches),
                    n_unique_reference_runs=len({r["other_run"] for r in matches}),
                    median_distance=float(np.median([r["distance"] for r in rows if r["distance"] is not None])) if any(r["distance"] is not None for r in rows) else None))
    write("matched_summary.csv",summary)


def channel_probe(x, values,m,groups,model):
    """Intervene on one family of values with all 20 rows and the current force mean held fixed."""
    training=np.array([r["source"]!="dev" for r in m])
    dev=~training
    valid=x[:,:,-1].astype(bool)
    train=values[training][valid[training]]
    tlast=values[training,-1]
    norm=model.normalization
    dt=np.array([r["dt"] for r in m])
    native=np.array([r["pred20"] for r in m])
    limit={}
    results=[]
    for typ,donor in [("any_valid_train_row",train),("labeled_decision_train_row",tlast)]:
        limit[typ]={}
        for family in ("lead","imbalance"):
            col=donor[:,5] if family=="lead" else donor[:,0]-donor[:,1]
            lo,hi=map(float,(col.min(),col.max()))
            limit[typ][family]=[lo,hi]
            z=x[dev].copy()
            real=values[dev]
            if family=="lead":
                original=real[:,:,5]
                clipped=np.clip(original,lo,hi)
                z[:,:,5]=(clipped-norm["feature_mean"][5])/norm["feature_scale"][5]
            else:
                original=real[:,:,0]-real[:,:,1]
                clipped=np.clip(original,lo,hi)
                middle=(real[:,:,0]+real[:,:,1])/2
                for ch,sign in [(0,1),(1,-1)]:
                    z[:,:,ch]=(middle+sign*clipped/2-norm["feature_mean"][ch])/norm["feature_scale"][ch]
            changed=abs(clipped-original)>1e-6
            pred=prediction(model,z)*dt[dev]
            for name,mask in groups.items():
                select=mask[dev]
                if not np.any(select):continue
                tt=np.array([r["truth"] for r in m])[dev][select]
                fullp=native[dev][select]
                yp=pred[select]
                results.append(dict(group=name,source_envelope=typ,family=family,n=len(tt),lo=lo,hi=hi,
                    history_perturbed=int(np.sum(changed[select].any(1))),current_perturbed=int(np.sum(changed[select,-1])),
                    original_mae=float(np.mean(abs(fullp-tt))),clamped_mae=float(np.mean(abs(yp-tt))),
                    original_opposite=int(sum(signs(fullp)*signs(tt)==-1)),clamped_opposite=int(sum(signs(yp)*signs(tt)==-1)),
                    mean_signed_change=float(np.mean(yp-fullp))))
    write("single_channel_probe.csv",results)
    gains=[]
    for g,mask in groups.items():
        ids=np.flatnonzero(mask&dev)
        if not len(ids):continue
        for subset,ix in [("all",ids),("gru_opposite",np.array([i for i in ids if m[i]["opposite20"]],dtype=int))]:
            if not len(ix):continue
            a,b,y=[np.array([m[i][k] for i in ix]) for k in ("A","B","pred20")]
            gains.append(dict(group=g,subset=subset,n=len(ix),A_vs_B_opposite=int(sum(signs(a)*signs(b)==-1)),
                A_and_B_both_oppose_GRU=int(sum((signs(a)*signs(y)==-1)&(signs(b)*signs(y)==-1))),
                mean_abs_gain_difference=float(np.mean(abs(a-b))),mae_to_A=float(np.mean(abs(y-a))),
                mae_to_B=float(np.mean(abs(y-b))),mean_A=float(a.mean()),mean_B=float(b.mean()),mean_GRU=float(y.mean())))
    write("same_input_gains.csv",gains)
    return limit


def main():
    torch.set_num_threads(1)
    model=CausalRegressionInference(REPO/"models/force_student/force_feedback_20261117/force.pt")
    assert model.identity["sha256"]==read(FIRST/"receipt.json")["checkpoint"]["sha256"]
    x,m,proof=dataset(model)
    vals,groups=audit_history(x,m,model)
    limits=channel_probe(x,vals,m,groups,model)
    nearest(vals,m,groups)
    cols=("source","run","frame","tick","obj","target","gain_group","contact_N","nvalid","full","span_s","dt","force",
        "left","right","imbalance_N","lead","zlead","trend","error","under","core_air","t0","truth","A","B",
        "pred20","pred10","pred5","pred1","opposite20","opposite1")
    write("windows.csv",[{k:r[k] for k in cols} for r in m])
    rec=dict(checkpoint=model.identity["sha256"], features=FEATURES, cp_normalization=model.normalization,
        input_sha256=proof, first_ticks_sha256=sha(FIRST/"ticks.csv"), counts=dict(Counter(r["source"] for r in m)),
        train_envelopes=limits,
        run_ids={s:sorted({r["run"] for r in m if r["source"]==s}) for s in ("base","finetune","dev")},
        full_by_source={s:sum(r["full"] for r in m if r["source"]==s) for s in ("base","finetune","dev")},
        max_dev_diff_deg=max(abs(r["original_gru"]-r["pred20"]) for r in m if r["source"]=="dev"),
        gain_formula_max_diff=max(abs((r["A"] if r["kp"]==2.5 else r["B"])-r["truth"]) for r in m if r["source"]=="dev"))
    (OUT/"receipt.json").write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8")
    print(rec["counts"],rec["full_by_source"])


if __name__=="__main__":
    main()
