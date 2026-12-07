from pathlib import Path
import argparse
import collections, hashlib, json
import numpy as np
import torch
from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.data import _encode
from lerobot.force_rl.learner import load_policy
from lerobot.force_rl.model import collate
from lerobot.sensors import SensorSample

def stats(vals):
    if not vals: return {"n":0}
    f,u,p=np.array(vals).T
    delta=p-u
    return {"n":len(f),"measured_N_p50":float(np.median(f)),"ip_median_deg_s":float(np.median(u)),
            "bc_median_deg_s":float(np.median(p)),"ip_mean_deg_s":float(u.mean()),"bc_mean_deg_s":float(p.mean()),
            "signed_bc_minus_ip_mean_deg_s":float(delta.mean()),"signed_bc_minus_ip_p50_deg_s":float(np.median(delta)),
            "mae_deg_s":float(np.abs(delta).mean()),"absolute_error_p95_deg_s":float(np.quantile(np.abs(delta),.95)),
            "ip_closing_fraction":float((u>0).mean()),"bc_closing_fraction":float((p>0).mean())}
from relative_trial import relative, BASE, OUT, CK
out=OUT
bc=BASE
cfg=RLConfig.load(bc/"config.json")
data=json.loads((bc/"data_report.json").read_bytes())
train=sorted(set(uid for ep in data["episodes"] for uid in ep["run_uids"]))
args=argparse.ArgumentParser()
args.add_argument('--sac',action='store_true')
sac=args.parse_args().sac
ck=OUT/'OFFLINE_ONLY_relative_sac.pt' if sac else CK
model,norm,scale,contract=load_policy(ck)
model.eval()
assert scale==cfg.action
torch.set_num_threads(2)
root=Path("outputs/force_teacher_tuning")
candidates=["11698e2eb1f1426fb14fe93a7a48cebf"]
used=set()
result={"scope":"Offline deterministic teacher-forced evaluation of newly trained BC on archived hardware traces, using actual I-P previous submitted actions. Selected run explicitly identifies bottle. Each logged trajectory verified by run UID; trajectories are not independent at tick level.","source":"complete B601 stream manifest with matching control and native Raw Force SHA256, byte/row counts and run_uid","selection":"Same confirmed archived bottle I-P stream as ip20_policy400 independent BC comparison, with the experimental relative-force adapter. Post-alignment native 0.4 s observation, target held at 5 N and I-P commanded continuously for at least a window; directions closing-positive. Comparison label is the reconstructed submitted speed verified against the recorded label. Control traces have no required camera-frame alignment; tick markers used only for querying model on logged control decisions.","checkpoint":str(ck.resolve()),"checkpoint_sha256":hashlib.sha256(ck.read_bytes()).hexdigest(),"train_run_uids":train,"train_episode_uids":[x["episode_uid"] for x in data["episodes"]],"runs":[]}
if sac:
    from relative_trial import peer
    from lerobot.force_rl.learner import SACLearner
    _, original_replay, _, _=SACLearner.load(peer.REAL)
    sac_train_anchors={t.action_ns for t in original_replay._rows[:int(.75*len(original_replay))]}
    result["scope"]="Archived I-P decisions compared to deterministic 12k-Actor SAC predictions. The I-P prefix is in the same recorded session as SAC Replay; temporal disjointness of the selected anchors does not provide a new-session evaluation."
    result["sac_training_source"]=str(peer.REAL)
bins=[("all",lambda f: True),("within_0.10_N",lambda f:abs(f-5)<=0.1),("within_0.03_N",lambda f:abs(f-5)<=.03),("4.90_to_below_5",lambda f:4.9<=f<5),("5_to_5.10",lambda f:5<=f<=5.1),("less_than_4.90",lambda f:f<4.9),("above_5.10",lambda f:f>5.1)]
for folder in candidates:
    p=root/folder/"run/stream"
    m=json.loads((p/"manifest.json").read_bytes()); uid=m["run_uid"]; conf=m["metadata"]["config"]
    entry={"trace":str(p.resolve()),"run_uid":uid,"object_id":conf['runtime']['object_id']}
    result["runs"].append(entry)
    if uid in train:entry["excluded"]="training run_uid"; continue
    if uid in used:raise ValueError("duplicate run")
    used.add(uid)
    assert m["complete"] and conf["backend"]=="b601" and conf["runtime"]["control_hz"]==50
    def verified(name,consumer):
        evidence=m['files'][name]
        sha=hashlib.sha256()
        n=sz=0
        with (p/name).open('rb') as source:
            for line in source:
                sha.update(line); sz+=len(line); n+=1; row=json.loads(line); assert row['run_uid']==uid
                consumer(row)
        assert sha.hexdigest()==evidence["sha256"] and sz==evidence["size_bytes"] and n==evidence["rows"]
        return n
    rows=[]
    entry["control_rows"]=verified("control.jsonl",rows.append)
    def teacher(r):
        return r.get("phase")=="FORCE_TRACK" and r.get("controller_algorithm")=="ip" and r.get("gripper_action_source") in (None,"teacher") and r.get("force_target_effective_N")==5
    last=max((i for i,r in enumerate(rows) if teacher(r)),default=-1)
    if last<0:
        entry["excluded"]="no 5 N I-P FORCE_TRACK decisions"; continue
    rows=rows[:last+1]
    latest=max(r["decision_anchor_ns"] for r in rows)
    raw=[]
    def add_raw(row):
        if row["arrival_timestamp_ns"]<=latest:
            raw.append(SensorSample(timestamp_ns=row["timestamp_ns"],sequence=row["sequence"],arrival_timestamp_ns=row["arrival_timestamp_ns"],values=row["values"] or {},is_valid=row["is_valid"],status=row["status"],error=row["error"]))
    entry["raw_rows"]=verified("raw_force.jsonl",add_raw)
    assert all(a.sequence<b.sequence for a,b in zip(raw,raw[1:]))
    ticks,_=_encode(rows,dict.fromkeys(r["tick_id"] for r in rows),tuple(raw),cfg.observation,cfg.action)
    start=None; selected=[]; prev=None
    for r,t in zip(rows,ticks,strict=True):
        if not teacher(r):
            start=None; prev=None; continue
        if start is None or r.get("control_reference_reset_ns") is not None or (prev and r["tick_id"]!=prev+1):
            start=t.anchor_ns
        prev=r["tick_id"]
        if t.anchor_ns-start>=round(cfg.observation.window_s*1e9) and t.speed_deg_s is not None:
            selected.append(t)
    if sac:
        overlap=sum(t.anchor_ns in sac_train_anchors for t in selected)
        entry["overlapping_sac_train_anchors"]=overlap
        assert overlap==0
    vals=[]
    with torch.no_grad():
        for i in range(0,len(selected),128):
            batch=selected[i:i+128]
            predicted=model(collate([relative(t.observation) for t in batch],norm,'cpu')).tolist()
            vals.extend((t.measured_force_N,t.speed_deg_s,scale.denormalize(a)) for t,a in zip(batch,predicted,strict=True))
    entry["groups"]={name:stats([v for v in vals if selector(v[0])]) for name,selector in bins}
    if sac:
        entry["groups"]={name:{k.replace("bc","sac"):v for k,v in metrics.items()} for name,metrics in entry["groups"].items()}
    print(folder,{k:v for k,v in entry["groups"]["within_0.10_N"].items() if k in ("n","ip_median_deg_s","bc_median_deg_s","mae_deg_s","signed_bc_minus_ip_mean_deg_s")},flush=True)
    del rows,raw,ticks,selected,batch
(out/("sac_ip_eval.json" if sac else "ip_eval.json")).write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")



