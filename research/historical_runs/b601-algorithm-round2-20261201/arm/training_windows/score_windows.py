"""Compare fixed candidate movement windows without using test outcomes to select frames."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
ARM=HERE.parent
RUNS=ARM.parents[1]
DATA=RUNS.parent/"data/b601_demos"


def getjson(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,rows[0]); w.writeheader(); w.writerows(rows)


def describe(values):
    a=np.array(values)
    leave=np.array([np.median(np.delete(a,k)) for k in range(len(a))])
    return {"median":float(np.median(a)),"min":float(a.min()),"max":float(a.max()),
            "loo_median_min":float(leave.min()),"loo_median_max":float(leave.max())}


def main():
    spec=getjson(HERE/"selection.json")
    inf=getjson(HERE/"inference.json")
    assert inf["selection_sha256"]==hashlib.sha256((HERE/"selection.json").read_bytes()).hexdigest()
    assert inf["head_sha256"]==getjson(ARM/"audit.json")["identity"]["trained_head_sha"]
    trace={(v["uid"],v["frame"]) for v in inf["records"]}
    settings=getjson(ARM/"audit.json")
    mean=np.array(settings["action_mean_deg"])
    std=np.array(settings["action_std_deg"])
    axis_names=["shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_yaw","wrist_roll"]
    phase_rows={}
    with (RUNS/"pi0-b601-history-learning-20261201/annotations.csv").open(encoding="utf-8-sig") as f:
        phase_rows={r["run_uid"]:r for r in csv.DictReader(f)}
    windows=[]; per_axis=[]
    with np.load(HERE/"train_predictions.npz",allow_pickle=False) as inferred:
        for e in spec["entries"]:
            uid=e["run_uid"]; t=e["frame"]; short=uid[:8]; key=f"{short}_{t}"
            tab=pq.read_table(next((DATA/e["root"]/"data").rglob("*.parquet")),columns=["action","observation.state"])
            y=np.float32(tab["action"].slice(t,50).to_pylist()); x=np.float32(tab["observation.state"][t].as_py())
            assert y.shape==(50,7)
            if e["split"]=="train":
                assert (uid,t) in trace
                pred=inferred["degrees_"+key]
                np.testing.assert_array_equal(y,inferred["teacher_"+key])
                np.testing.assert_array_equal(x,inferred["measured_"+key])
                norm=inferred["normalized_"+key]
                np.testing.assert_array_equal(pred,norm*std.astype("float32")+mean.astype("float32"))
            else:
                with np.load(RUNS/"b601-execution-replay-20261201"/f"joint_{short}.npz",allow_pickle=False) as queue:
                    assert np.all(queue["source_frame"][t:t+50]==t)
                    pred=queue["current"][t:t+50]
            assert np.isfinite(pred).all()
            gt=y.astype(float); model=pred.astype(float)
            target_exc=gt-gt[0]; model_exc=model-model[0]
            norm_truth=target_exc/std; norm_model=model_exc/std
            ann=phase_rows[uid]; contact=int(ann["teacher_hold_on"]); opened=int(ann["teacher_effective_open"])
            phase=("before_contact" if t+49<contact else "cross_contact" if t<contact else
                   "after_release" if t>=opened else "cross_release" if t+49>=opened else "within_hold")
            common={a:e[a] for a in ("run_uid","episode_uid","split","intensity","schedule_step","frame","draw","rank_one_based","eligible_in_run")}
            common["window_relation_to_contact"]=phase
            metrics={}
            for dims,lbl in ((3,"prox3"),(6,"arm6")):
                dy=norm_truth[:,:dims]; dm=norm_model[:,:dims]
                scale=np.abs(dy).sum()
                assert scale>0
                metrics[f"{lbl}_excursion_ratio"]=float(np.abs(dm).sum()/scale)
                metrics[f"{lbl}_shape_error_vs_no_motion"]=float(np.abs(dm-dy).sum()/scale)
                active=np.abs(target_exc[:,:dims])>.5
                metrics[f"{lbl}_active_axis_ticks"]=int(active.sum())
                metrics[f"{lbl}_correct_direction_fraction"]=float((np.sign(dm[active])==np.sign(dy[active])).mean())
            for method,value in (("model",model),("train_mean",mean),("keep_measured",x)):
                metrics[f"arm6_{method}_mae_deg"]=float(np.abs((gt-value)[:,:6]).mean())
            windows.append({**common,**metrics})
            for j,name in enumerate(axis_names):
                denom=np.abs(target_exc[:,j]).sum()
                per_axis.append({**common,"axis":name,"teacher_mean_abs_exc_deg":float(np.abs(target_exc[:,j]).mean()),
                                 "model_mean_abs_exc_deg":float(np.abs(model_exc[:,j]).mean()),
                                 "excursion_ratio":float(np.abs(model_exc[:,j]).sum()/denom) if denom>0 else None,
                                 "model_mae_deg":float(np.abs(model[:,j]-gt[:,j]).mean()),
                                 "training_mean_mae_deg":float(np.abs(mean[j]-gt[:,j]).mean())})
    assert len(windows)==20 and len(per_axis)==120
    per_run=[]
    for uid in sorted(set(r["run_uid"] for r in windows)):
        rows=[r for r in windows if r["run_uid"]==uid]
        assert {r["intensity"] for r in rows}=={"median","upper90"}
        fields=("prox3_excursion_ratio","arm6_excursion_ratio","prox3_shape_error_vs_no_motion",
                "arm6_model_mae_deg","arm6_train_mean_mae_deg","arm6_keep_measured_mae_deg")
        per_run.append({"run_uid":uid,"split":rows[0]["split"],
                        **{f:float(np.mean([r[f] for r in rows])) for f in fields}})
    summary={"job":inf["job"],"device":inf["device"],"selection_sha256":inf["selection_sha256"],
             "frozen_inference_output_sha256":hashlib.sha256((HERE/"train_predictions.npz").read_bytes()).hexdigest()}
    for split in ("train","held"):
        selected=[r for r in windows if r["split"]==split]
        groups=[r for r in per_run if r["split"]==split]
        summary[split]={"runs":len(groups),"windows":len(selected),
            "eligible":sum(c["eligible"] for c in spec["counts"] if c["split"]==split),
            "complete_candidates":sum(c["complete"] for c in spec["counts"] if c["split"]==split),
            "ratio_window_min":min(r["prox3_excursion_ratio"] for r in selected),
            "ratio_window_max":max(r["prox3_excursion_ratio"] for r in selected),
            "ratio_by_intensity":{tag:float(np.median([r["prox3_excursion_ratio"] for r in selected if r["intensity"]==tag])) for tag in ("median","upper90")},
            "windows_model_beats_mean_mae":sum(r["arm6_model_mae_deg"]<r["arm6_train_mean_mae_deg"] for r in selected),
            "windows_model_beats_keep_mae":sum(r["arm6_model_mae_deg"]<r["arm6_keep_measured_mae_deg"] for r in selected),
            "window_phase_counts":{v:sum(r["window_relation_to_contact"]==v for r in selected) for v in sorted({r["window_relation_to_contact"] for r in selected})},
            "run_average_descriptions":{field:describe([r[field] for r in groups]) for field in per_run[0] if field not in ("run_uid","split")}}
    dump(HERE/"windows.csv",windows); dump(HERE/"axes.csv",per_axis); dump(HERE/"per_run.csv",per_run)
    (HERE/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    for split in ("train","held"):
        print(split,json.dumps(summary[split],indent=2))


if __name__=="__main__":
    main()
