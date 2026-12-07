"""Compare fresh model outputs before unit conversion with saved queues and three offline references."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from audit import HELD, HERE, P, QUEUE, RUNS, PreTrainedConfig, getjson, hash_file, make_pre_post_processors, save_rows


def run():
    cfg = PreTrainedConfig.from_pretrained(P, cli_overrides=["--device=cpu"])
    _, post = make_pre_post_processors(cfg,pretrained_path=P,preprocessor_overrides={"device_processor":{"device":"cpu"}})
    data = getjson(HERE/"audit.json")
    mean = np.float32(data["action_mean_deg"])
    std = np.float32(data["action_std_deg"])
    source = HERE.parent/"network/audit-V100-1890785.npz"
    batch1 = RUNS/"b601-offline-batch1-20261201/arm"
    with (batch1/"aligned_frames.csv").open(encoding="utf-8-sig") as f:
        records=list(csv.DictReader(f))
    gpu_rows, probes, references=[],[],[]
    schedule={"7816e7b8":[350,450],"9d6d8602":[400,550]}
    for run_id, origins in schedule.items():
        uid=next(uid for uid in HELD if uid.startswith(run_id))
        rows=[r for r in records if r["run"]==run_id]
        joints=[j.split(".")[0] for j in cfg.action_feature_names[:6]]
        def take(field):
            return np.array([[float(r[f"{axis}_{field}_deg"]) for axis in joints] for r in rows])
        goal,base,model=take("teacher"),take("source_measured"),take("model")
        air=np.array([r["confirmed_air"]=="True" for r in rows])
        phase=np.array([r["phase"] for r in rows])
        origin=np.array([int(r["source_frame"]) for r in rows])
        with np.load(source,allow_pickle=False) as gpu, np.load(QUEUE/f"joint_{run_id}.npz",allow_pickle=False) as archive:
            assert str(archive["run_uid"])==uid
            assert np.array_equal(archive["current"][:,:6], model)
            for t in origins:
                tag=f"{run_id}_{t}"
                z,actual=gpu["normalized_"+tag],gpu["degrees_"+tag]
                local=post(torch.tensor(z)[None])[0].numpy()
                ar=archive["current"][t:t+50]
                assert np.array_equal(ar,actual)
                assert np.array_equal(local,actual)
                assert np.array_equal(z*std+mean,actual)
                gpu_rows.append({"run":run_id,"anchor":t,"rows":len(z),"axes":z.shape[1],
                                  "post_gpu_vs_cpu_max_deg":float(abs(local-actual).max()),
                                  "post_gpu_vs_archive_max_deg":float(abs(actual-ar).max()),
                                  "raw_vs_inverse_norm_max":float(abs(z-(ar-mean)/std).max())})
                for axis in ["shoulder_lift","elbow_flex"]:
                    j=joints.index(axis)
                    end=t+50
                    idx=np.arange(t,end)
                    distance=goal[idx,j]-base[idx,j]
                    moving=(np.abs(goal[idx,j]-goal[origin[idx],j])>.5)&(np.abs(distance)>.5)
                    mask=(phase[idx]=="lift")&moving
                    if t in (350,400):
                        mask=(idx>= (350 if t==350 else 419)) & (idx< (360 if t==350 else 429))
                    if not mask.any():
                        continue
                    target_z=(goal[idx,j]-mean[j])/std[j]
                    base_z=(base[idx,j]-mean[j])/std[j]
                    raw_delta=z[:,j]-base_z
                    correct_delta=target_z-base_z
                    direct=np.sign(raw_delta[mask])==np.sign(correct_delta[mask])
                    probes.append({"run":run_id,"anchor":t,"axis":axis,"phase":"lift" if t in (450,550) else "worst_approach_10",
                                   "n":int(sum(mask)),"direction_correct":int(direct.sum()),
                                   "teacher_z_median":float(np.median(target_z[mask])),"raw_model_z_median":float(np.median(z[mask,j])),
                                   "source_measured_in_action_z":float(base_z[0]),
                                   "teacher_disp_from_source_z_median":float(np.median(correct_delta[mask])),
                                   "model_disp_from_source_z_median":float(np.median(raw_delta[mask])),
                                   "mean_error_deg":float(np.mean(np.abs(actual[mask,j]-goal[idx[mask],j])))})
        mot=(np.abs(goal-goal[origin])>.5)&(np.abs(goal-base)>.5)
        for scope,selected in (("all",np.ones(len(rows),dtype=bool)),("lift",phase=="lift"),("confirmed_air",air),("transport",phase=="transport")):
            for j,axis in enumerate(joints):
                mask=selected if scope=="all" else selected&mot[:,j]
                if not mask.any():
                    continue
                pred_in_chunk=(model-model[origin])[mask,j]
                demo_in_chunk=(goal-goal[origin])[mask,j]
                valid=np.abs(demo_in_chunk)>.5
                references.append({"run":run_id,"axis":axis,"scope":scope,"n":int(mask.sum()),
                                   "model_mae_deg":np.abs(model[mask,j]-goal[mask,j]).mean(),
                                   "source_measured_mae_deg":np.abs(base[mask,j]-goal[mask,j]).mean(),
                                   "training_mean_mae_deg":np.abs(mean[j]-goal[mask,j]).mean(),
                                   "model_to_training_mean_mae_deg":np.abs(model[mask,j]-mean[j]).mean(),
                                   "within_chunk_n_abs_teacher_move_over_0p5":int(valid.sum()),
                                   "within_chunk_direction_pct":float(100*(np.sign(pred_in_chunk[valid])==np.sign(demo_in_chunk[valid])).mean()) if valid.any() else None,
                                   "within_chunk_abs_excursion_ratio":float(np.abs(pred_in_chunk[valid]).sum()/np.abs(demo_in_chunk[valid]).sum()) if valid.any() else None})
    save_rows(HERE/"gpu_chunks.csv",gpu_rows)
    save_rows(HERE/"gpu_failure_before_post.csv",probes)
    save_rows(HERE/"references.csv",references)
    proof={"server_artifact":str(source),"server_sha256":hash_file(source),"anchors":len(gpu_rows),
           "joint_targets":sum(r["rows"]*r["axes"] for r in gpu_rows),"all_cpu_post_and_saved_targets_bitwise_equal":True}
    (HERE/"gpu_checks.json").write_text(json.dumps(proof,indent=2)+"\n",encoding="utf8")
    print(proof)


if __name__=="__main__":
    run()
