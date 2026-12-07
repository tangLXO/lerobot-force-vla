"""Freeze matched-intensity windows from Teacher commands and the original training schedule only."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from safetensors.numpy import load_file

HERE=Path(__file__).resolve().parent
ARM=HERE.parent
RUNS=ARM.parents[1]
DATA=RUNS.parent/"data/b601_demos"


def main():
    raw=ARM/"server/teacher_pilot_index.json"
    index=json.loads(raw.read_text(encoding="utf8"))["episodes"]
    sched=RUNS/"pi0-b601-release-sampling-20261201/sampling.csv"
    with sched.open(encoding="utf-8-sig") as f:
        draws=[r for r in csv.DictReader(f) if r["arm"]=="new"]
    assert len(draws)==512
    snapshot=next((ARM/"server/pi0-b601-tactile-20261127-7a21/training-v2/checkpoints/000016/pretrained_model").glob("policy_preprocessor_step*.safetensors"))
    scale=load_file(snapshot)["action.std"].astype(float)
    entries=[]; counts=[]
    for e in index:
        uid=e["run_uid"]
        path=next((DATA/e["root"]/"data").rglob("*.parquet"))
        goal=np.float32(pq.read_table(path,columns=["action"])["action"].to_pylist())
        scheduled=[r for r in draws if r["run_uid"]==uid]
        if scheduled:
            candidates=[(int(r["frame"]),int(r["step"]),r["draw"],int(r["valid_steps"])) for r in scheduled]
            split="train"
        else:
            candidates=[(t,0,"recorded_refill",min(len(goal)-t,50)) for t in range(0,len(goal),50)]
            split="held"
        ranking=[]
        for t,step,draw,n in candidates:
            if n!=50:
                continue
            y=goal[t:t+50,:3].astype(float)
            delta=y-y[0]
            p90=np.percentile(np.abs(delta),90,axis=0)
            if max(p90)<3:
                continue
            score=np.sqrt(np.mean((delta/scale[:3])**2))
            ranking.append(dict(run_uid=uid,episode_uid=e["episode_uid"],root=e["root"],split=split,
                                frame=t,schedule_step=step,draw=draw,motion_score=float(score)))
        ranking.sort(key=lambda r:(r["motion_score"],r["frame"]))
        assert len(ranking)>=3
        counts.append({"run_uid":uid,"split":split,"candidates":len(candidates),"complete":sum(v[3]==50 for v in candidates),
                       "eligible":len(ranking)})
        rank_ids=[int(np.floor((len(ranking)-1)*q+0.5)) for q in (.5,.9)]
        assert rank_ids[0]!=rank_ids[1]
        for rank,tag in zip(rank_ids,("median","upper90"),strict=True):
            entries.append({**ranking[rank],"intensity":tag,"rank_one_based":rank+1,"eligible_in_run":len(ranking)})
    assert len(entries)==20 and sum(x["split"]=="train" for x in entries)==16
    spec={"select_before_loading_predictions":True,"training_sampling_sha256":hashlib.sha256(sched.read_bytes()).hexdigest(),
          "stats_file_sha256":hashlib.sha256(snapshot.read_bytes()).hexdigest(),
          "eligibility":"original 512 distinct new-arm anchors, all 50 targets genuine, 90th percentile of absolute within-window displacement from first goal >=3 degrees on at least one of shoulder pan, shoulder lift, elbow flex; identical eligibility on existing held refill grid",
          "selection":"per run nearest order rank for 50th and 90th percentile, ordered by RMS of within-chunk target displacement / training axis std across 50 times and first 3 axes, then ascending frame; no model scores accessed",
          "primary":"per selected window sum (|model[t]-model[0]| / action.std) across t and first 3 axes divided by same quantity for Teacher; same control's excursion is 0 for constant training mean. Secondary six-axis absolute error for model and constants, pooled direction on pairs with |Teacher[t]-Teacher[0]|>0.5 degrees; per-run mean of two selected ratios, median and range by 8 and 2 runs; descriptive leave-one-run-out median range, no population interval.",
          "counts":counts,"entries":entries}
    (HERE/"selection.json").write_text(json.dumps(spec,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print([(r["run_uid"][:8],r["eligible"],r["candidates"]) for r in counts])


if __name__=="__main__":
    main()
