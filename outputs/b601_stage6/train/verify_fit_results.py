"""Independently recompute fit gates from saved physical-degree predictions and Teacher frames."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from score_b601_arm_plan import fk,load_end_chain


def measured(out, protocol, arm, root, corpus, index, chain):
    items=protocol[arm]
    scale=np.asarray(protocol["shape_scale_deg"])
    exact=[]
    for uid,start in items:
        episode=index[uid]
        file,=list((corpus/episode["root"].removeprefix("outputs/")/"data").glob("*/*.parquet"))
        table=pq.read_table(file,columns=["action","observation.state"])
        target=np.array(table["action"].to_pylist(),np.float32)[start:start+50,:6]
        anchor=np.array(table["observation.state"].to_pylist(),np.float32)[start]
        exact.append((target,anchor))
    final=json.loads((root/arm/"diagnostics/final.json").read_text())
    steps=[i for i in protocol["checkpoints"] if i<=final["step"]]
    curve=[]
    for s in steps:
        folder=root/arm/"diagnostics"/f"step_{s:06d}"
        online=json.loads((folder/"score.json").read_text())
        with np.load(folder/"fit.npz",allow_pickle=False) as package:
            assert [(str(uid),int(t)) for uid,t in zip(package["uids"],package["frames"],strict=True)]==[tuple(x) for x in items]
            predictions=package["pred_10"].astype(float)
            assert predictions.shape==(3,len(items),50,6) and np.isfinite(predictions).all()
            for k,(target,anchor) in enumerate(exact):
                np.testing.assert_array_equal(package["target"][k],target)
                np.testing.assert_array_equal(package["anchor"][k],anchor)
        window_rows=[]
        for j,(uid,t) in enumerate(items):
            teacher,anchor=exact[j]
            teacher=teacher.astype(float);anchor=anchor.astype(float)
            ref_delta=teacher-teacher[0]
            active=np.abs(ref_delta[:,:3])>0.5
            denom=np.abs(ref_delta[:,:3]/scale).sum()
            txyz,_=fk(teacher,chain);oxyz,_=fk(anchor,chain)
            ref_mae=np.abs(teacher-anchor[:6]).mean()
            ref_fk=np.linalg.norm(txyz-oxyz,axis=-1).mean()*1000
            seeds=[]
            for pred in predictions[:,j]:
                delta=pred-pred[0];pxyz,_=fk(pred,chain)
                seeds.append([np.abs(pred-teacher).mean(),np.abs(delta[:,:3]/scale).sum()/denom,
                              np.abs((delta[:,:3]-ref_delta[:,:3])/scale).sum()/denom,
                              (np.sign(delta[:,:3][active])==np.sign(ref_delta[:,:3][active])).mean(),
                              np.linalg.norm(pxyz-txyz,axis=-1).mean()*1000])
            mae,amp,shape,direction,fkmm=np.median(seeds,axis=0)
            per_seed_pass=sum(m<ref_mae and .7<=a<=1.3 and e<=.5 and d>=.75 and pos<ref_fk
                              for m,a,e,d,pos in seeds)
            failed=[name for name,ok in [("MAE",mae<ref_mae),("amplitude",.7<=amp<=1.3),
                ("shape",shape<=.5),("direction",direction>=.75),("FK",fkmm<ref_fk)] if not ok]
            # Descriptive decomposition only; the preregistered median-L1 gate stays unchanged.
            excursions=(predictions[:,j,:,:3]-predictions[:,j,:1,:3])/scale
            truth=ref_delta[:,:3]/scale
            average=excursions.mean(0)
            energy=np.square(truth).sum()
            mean_bias=np.square(average-truth).sum()/energy
            noise_variation=np.square(excursions-average).sum()/(3*energy)
            squared_error=np.square(excursions-truth).sum()/(3*energy)
            np.testing.assert_allclose(mean_bias+noise_variation,squared_error,atol=1e-10)
            rec=dict(arm=arm,step=s,uid=uid,source=t,role=protocol["windows"][j]["role"],
                     mae=float(mae),amplitude=float(amp),shape=float(shape),direction=float(direction),
                     fk_mm=float(fkmm),hold_mae=float(ref_mae),hold_fk_mm=float(ref_fk),
                     passed=not failed,failed=failed,individual_noise_passes=int(per_seed_pass),noise_shape_minmax=[float(np.min(np.asarray(seeds)[:,2])),float(np.max(np.asarray(seeds)[:,2]))],
                     mean_signed_motion_gain=float(np.vdot(average,truth)/energy),
                     squared_mean_bias_vs_static=float(mean_bias),squared_seed_variation_vs_static=float(noise_variation))
            vs=online["by_window"][j]
            for key in ["mae","amplitude","shape","direction","fk_mm","hold_mae","hold_fk_mm"]:
                np.testing.assert_allclose(rec[key],vs[key],rtol=4e-6,atol=4e-6)
            assert rec["passed"]==vs["passed"]
            window_rows.append(rec)
        gate=window_rows[0]["passed"] and sum(r["passed"] for r in window_rows)>=(1 if arm=="single" else 5)
        assert gate==online["passed"]
        curve.extend(window_rows)
    out.extend(curve)
    rows=[json.loads(x) for x in (root/arm/"diagnostics/training_from_0.jsonl").read_text().splitlines()]
    assert len(rows)==final["step"] and all(r["step"]==k for k,r in enumerate(rows,1))
    appearances={}
    for row in rows:
        assert len(row["windows"])==2
        for w in row["windows"]:
            assert w in items
            appearances[str(tuple(w))]=appearances.get(str(tuple(w)),0)+1
    return {"arm":arm,"step":final["step"],"windows_verified":len(items),"noise_count":3,
            "window_exposures":appearances,"loss_first100":float(np.mean([r["loss"] for r in rows[:100]])),
            "loss_last100":float(np.mean([r["loss"] for r in rows[-100:]])),"passed":final["passed"]}


def main():
    here=Path(__file__).resolve().parent
    cli=argparse.ArgumentParser()
    cli.add_argument("--root",type=Path,default=here.parent/"training")
    cli.add_argument("--corpus",type=Path,default=Path.home()/"work/force-vla/data/b601_demos")
    cli.add_argument("--index",type=Path,default=here.parents[2]/"outputs/model_development_20261126/teacher_pilot_index.json")
    cli.add_argument("--arms",nargs="+",choices=["single","six"],default=["single","six"])
    args=cli.parse_args()
    p=json.loads((here/"fit_protocol.json").read_text())
    ix={r["run_uid"]:r for r in json.loads(args.index.read_text(encoding="utf-8-sig"))["episodes"]}
    chain=load_end_chain(here/"B601-DM.urdf");rows=[]
    checks=[measured(rows,p,arm,args.root,args.corpus,ix,chain) for arm in args.arms]
    output=args.root.parent/"task2_review";output.mkdir(exist_ok=True)
    (output/"checks.json").write_text(json.dumps(checks,indent=2,allow_nan=False)+"\n",encoding="utf8")
    with (output/"window_curve.csv").open("w",encoding="utf8",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    print(json.dumps(checks,ensure_ascii=False))


if __name__=="__main__":main()

