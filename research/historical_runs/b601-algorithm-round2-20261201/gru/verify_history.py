"""Independent point checks for the nearest metrics, historical oracle and frozen outputs."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import history_audit as h


def norm(v):
    return np.sqrt(np.mean(v**2, axis=1))


def main():
    torch.set_num_threads(1)
    model=h.CausalRegressionInference(h.REPO/"models/force_student/force_feedback_20261117/force.pt")
    x,m,_=h.dataset(model)
    n=model.normalization
    v=x[:,:,:9].astype(np.float64)*n["feature_scale"]+n["feature_mean"]
    valid=x[:,:,-1].astype(bool)
    targets=np.array([r["target"] for r in m])
    assert np.max(abs(v[:,:,3]-targets[:,None])[valid])<1e-5
    # Separate raw-cached indexing oracle for all initial supervised windows.
    _,eps=h.load_data()
    at=0
    for _,ep in eps:
        for i in np.flatnonzero(ep["supervised"]):
            start=int(ep["history_start"][i])
            t=np.arange(i-19,i+1)
            good=t>=start-1
            f=ep["features"][np.maximum(t,0)][:,[0,1,2,3,4,7,8,9,11]]
            manual=np.zeros((20,10),dtype=np.float32)
            manual[good,:9]=((f-n["feature_mean"])/n["feature_scale"])[good]
            manual[good,9]=1
            np.testing.assert_array_equal(x[at],manual)
            at+=1
    assert at==9584
    exported={(a["source"],a["run"],int(a["tick"])):a for a in h.csv_read(h.OUT/"windows.csv")}
    nearest={(a["run"],a["frame"],a["group"]):a for a in h.csv_read(h.OUT/"nearest_per_tick.csv")}
    selected=[i for i,r in enumerate(m) if r["source"]=="dev" and (r["frame"] in (400,490,725,780,845,1411) or i%137==0)]
    assert selected
    groups=0
    for ix in selected:
        r=m[ix]
        record=exported[r["source"],r["run"],r["tick"]]
        for k in (1,5,10,20):
            w=x[ix].copy()
            w[:20-k]=0
            y,_=model._forward(w)
            np.testing.assert_allclose(y*r["dt"],float(record["pred"+str(k)]),rtol=3e-5,atol=5e-5)
        supp=valid.all(axis=1)&(targets==targets[ix])
        dv=v-v[ix]
        distances=np.maximum.reduce([norm(dv[:,:,2])/.25,norm(dv[:,:,0]-dv[:,:,1])/.25,
            norm(dv[:,:,5]),norm(dv[:,:,6])/.002,norm(dv[:,:,7])/.002,
            abs(dv[:,-1,2])/.25,abs(dv[:,-1,2]-dv[:,-2,2])/.1, abs(dv[:,-1,5]),
            np.sum(dv[:,:,8]**2,axis=1)/2])
        for group in ("train","dev_same_object_other_gain","dev_same_gain_other_object","dev_same_object_same_gain"):
            check=nearest[r["run"],str(r["frame"]),group]
            allowed=[]
            for j,a in enumerate(m):
                if not supp[j] or a["run"]==r["run"]:continue
                if group=="train":
                    use=a["source"]!="dev"
                else:
                    sameobj=a["obj"]==r["obj"]
                    samegain=a["gain_group"]==r["gain_group"]
                    use=(a["source"]=="dev" and (sameobj,samegain)=={
                        "dev_same_object_other_gain":(True,False),"dev_same_gain_other_object":(False,True),
                        "dev_same_object_same_gain":(True,True)}[group])
                if use:allowed.append(j)
            if allowed:
                dist=distances[allowed]
                np.testing.assert_allclose(float(check["distance"]), min(dist),rtol=1e-7,atol=1e-7)
                assert int(check["matches_at_1"])==sum(dist<=1+1e-10)
                assert int(check["matches_at_2"])==sum(dist<=2+1e-10)
            else:
                assert check["distance"]==""
            groups+=1
    s=h.read(h.OUT/"receipt.json")
    assert s["counts"]==dict(base=9584,finetune=611,dev=2735)
    assert all(Path(p).is_file() and h.sha(Path(p))==digest for p,digest in s["input_sha256"].items())
    ans=dict(initial_training_windows_bit_exact=at,verified_constant_effective_target_in_all_valid_rows=True,
            directly_checked_dev_windows=len(selected),single_window_horizon_checks=len(selected)*4,
            independently_checked_nearest_queries=groups,all_source_hashes_match=True)
    (h.OUT/"verification.json").write_text(json.dumps(ans,indent=2)+"\n",encoding="utf-8")
    print(ans)


if __name__=="__main__":
    main()
