"""Freeze fit diagnostics using only submitted training commands, geometry and training annotations."""
import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    default=Path(__file__).resolve().parents[3]
    cli=argparse.ArgumentParser()
    cli.add_argument("--project",type=Path,default=default)
    cli.add_argument("--corpus",type=Path,default=Path.home()/"work/force-vla/data/b601_demos")
    args=cli.parse_args()
    output=Path(__file__).resolve().parent
    src=args.project/"outputs"
    native=src/"b601_stage5_native/data"
    old=src/"b601_algorithm_stage3/arm"
    index=src/"model_development_20261126/teacher_pilot_index.json"
    sys.path.insert(0,str(args.project/"examples/force_teacher"))
    from score_b601_arm_plan import fk,load_end_chain
    chain=load_end_chain(old/"B601-DM.urdf")
    stats=json.loads((native/"action_stats.json").read_text(encoding="utf8"))
    paired=src/"b601_stage5_paired500"
    p5=json.loads((paired/"protocol.json").read_text(encoding="utf8"))
    scale=np.array(p5["fixed_axis_scales_deg"][:3])
    with (native/"windows.csv").open(encoding="utf-8-sig") as stream:
        eligible={(r["run_uid"],int(r["frame_index"])):r["phase"] for r in csv.DictReader(stream)
                  if r["split"]=="train" and r["high_motion"]=="1" and int(r["frame_index"])%25==0}
    annotations=Path.home()/"work/force-vla/runs/pi0-b601-history-learning-20261201/annotations.csv"
    with annotations.open(encoding="utf-8-sig") as stream:
        notes={r["run_uid"]:r for r in csv.DictReader(stream) if r["split"]=="train"}
    candidates=[]
    for e in json.loads(index.read_text(encoding="utf-8-sig"))["episodes"]:
        uid=e["run_uid"]
        if uid not in stats["training_uids"]:
            continue
        assert uid in notes
        qfile,=list((args.corpus/e["root"].removeprefix("outputs/")/"data").glob("*/*.parquet"))
        q=np.array(pq.read_table(qfile,columns=["action"])["action"].to_pylist())[:,:6]
        xyz=fk(q,chain)[0]*1000
        note=notes[uid]
        for t in range(0,len(q)-49,25):
            if (uid,t) not in eligible: continue
            xyz_delta=xyz[t+49]-xyz[t]
            dq=q[t+49]-q[t]
            # Select sustained motions, excluding clips whose net displacement is negligible.
            if np.max(abs(dq[:3]))<3 or np.linalg.norm(xyz_delta)<15: continue
            candidates.append(dict(uid=uid,frame=t,phase=eligible[(uid,t)],net_deg=dq.tolist(),
                    xyz_net_mm=xyz_delta.tolist(),strength=float(np.abs((q[t:t+50,:3]-q[t,:3])/scale).mean()),
                    near_air_start=abs(t+25-int(note["air_start"]))<=75 and t>=int(note["teacher_hold_on"]),
                    confirmed_air=t>=int(note["air_start"]) and t+50<=int(note["air_stop_exclusive"]),
                    near_lowering=int(note["air_stop_exclusive"])-25<=t<int(note["teacher_effective_open"])))
    chosen=[]
    def pick(name, check):
        subset=[c for c in candidates if check(c) and all(c["uid"]!=k["uid"] for k in chosen)]
        assert subset,name
        # Pick the median movement magnitude, not the largest or a model-selected example.
        subset.sort(key=lambda c:(c["strength"],c["uid"],c["frame"]))
        item=dict(subset[(len(subset)-1)//2],role=name,candidate_count=len(subset))
        chosen.append(item)
    pick("lift",lambda c:c["near_air_start"] and c["xyz_net_mm"][2]>=20)
    pick("air_lateral",lambda c:c["confirmed_air"] and np.linalg.norm(c["xyz_net_mm"][:2])>abs(c["xyz_net_mm"][2]))
    pick("lowering",lambda c:c["near_lowering"] and c["xyz_net_mm"][2]<-15)
    pick("approach",lambda c:c["phase"]=="approach")
    pick("withdraw",lambda c:c["phase"]=="after_release")
    pan_sign=np.sign(chosen[1]["net_deg"][0])
    pick("opposite_pan",lambda c:c["net_deg"][0]*pan_sign<-3)
    assert len(set(c["uid"] for c in chosen))==6
    # Emit immutable independent values, insensitive to math-library differences on the training machine.
    noise_ids=[18011,18023,18043]
    noises=np.stack([np.random.default_rng(s).standard_normal((50,32)).astype("<f4") for s in noise_ids])
    with (output/"fit_noise.npy").open("wb") as stream: np.save(stream,noises)
    for file in [args.project/"examples/force_teacher/score_b601_arm_plan.py",old/"B601-DM.urdf"]:
        shutil.copyfile(file,output/file.name)
    shutil.copyfile(paired/"protocol.json",output/"paired_protocol.json")
    shutil.copyfile(paired/p5["noise_artifact"],output/"paired_noise.npy")
    shutil.copyfile(paired/"training/A6/paired_receipts/saved_500.json",output/"A6_saved_500.json")
    prior_metrics={}
    with (paired/"score/results/arm_metrics.csv").open(encoding="utf8") as stream:
        for r in csv.DictReader(stream):
            if (r["condition"],r["updates"],r["denoise"],r["split"]) != ("A6","500","10","dev"):
                continue
            if r["subset"]=="all": prior_metrics.setdefault(r["uid"],{})["mae"]=float(r["six_mae_deg"])
            if r["subset"]=="high_motion": prior_metrics.setdefault(r["uid"],{})["amplitude"]=float(r["proximal_amplitude_ratio"])
    assert len(prior_metrics)==2 and all(len(v)==2 for v in prior_metrics.values())
    (output/"previous500_metrics.json").write_text(json.dumps(prior_metrics,indent=2)+"\n",encoding="utf8")
    info={"protocol":"stage6-fit-v1","windows":chosen,"single":[[chosen[0]["uid"],chosen[0]["frame"]]],
          "six":[[c["uid"],c["frame"]] for c in chosen],"stats_source_sha":sha(native/"action_stats.json"),
          "window_manifest_sha":sha(native/"windows.csv"),"index_sha":sha(index),"annotations_sha":sha(annotations),
          "geometry_sha":sha(output/"B601-DM.urdf"),"fk_sha":sha(output/"score_b601_arm_plan.py"),
          "noise_seeds":noise_ids,"noise_sha":sha(output/"fit_noise.npy"),
          "train_updates_cap_per_arm":1000,"checkpoints":[0,100,300,500,1000],
          "save_incremental":[300,500,1000],"training":dict(seed=417,batch_size=2,accumulation=1,horizon=1000),
          "normalization":"frozen original A6 full 8-run training view stats",
          "shape_scale_deg":scale.tolist(),"gate":{"denoise_steps":10,"per_window":"median across three untrained evaluation noise arrays",
          "angle_mae":"strictly below source-hold", "amplitude":[0.7,1.3],"shape_max":0.50,
          "proximal_active_direction_min":0.75,"fk_mm":"strictly below source-hold","within_motion_threshold_deg":0.5,
          "six_required":5,"lift_always_required":True,"early_stop_at":500},
          "extension":{"parent_update":500,"learning_rate_constant":2.5e-6,"checkpoints":[1000,2000],"batch_size":2,
          "gate_at_1000":"when both runs improve six-axis MAE AND both high-motion proximal amplitudes shrink versus A6-500, stop",
          "primary_comparison":"same accepted Stage 5 development grid, 10-step, original frozen noise; per-recording values"}}
    (output/"fit_protocol.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print([(w["role"],w["uid"][:8],w["frame"]) for w in chosen])


if __name__=="__main__": main()

