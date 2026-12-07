"""Check matched real updates, schedules, windows and the six recovery gates."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path

def load(path):
    return json.loads(path.read_text(encoding="utf8"))
def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s.strip()]

def verify(root):
    protocol=load(root/"protocol.json")
    train_windows={(uid,int(i)) for uid in protocol["starts_by_run"] if uid not in protocol["held_out_run_uids"] for i in protocol["starts_by_run"][uid]}
    groups={}
    result={}
    for arm in ("A6","A7"):
        output=root/"training"/arm
        pair=output/"paired_receipts"
        rows=[]
        for end in (50,300,500):
            gate=load(pair/f"gate_{end}.json")
            assert gate["passed"] and gate["real_updates"]==end==gate["scheduler_progress"]
            assert gate["samples_seen"]==2*end and gate["training_micro_batches"]==end
            part=lines(pair/gate["trace"])
            assert part[0]["step"]==len(rows)+1 and part[-1]["step"]==end
            rows.extend(part)
        assert [x["step"] for x in rows]==list(range(1,501))
        assert all(len(x["windows"])==2 for x in rows)
        exact=collections.Counter((u,int(f)) for x in rows for u,f in x["windows"])
        groups[arm]=rows
        result[arm]={"real_updates":500, "windows_seen":sum(exact.values()),"unique_starts":len(exact),
                     "fixed_train_windows":len(train_windows),"fixed_train_starts_seen":len(set(exact) & train_windows),
                     "fixed_train_starts_seen_at_300":len({(u,int(f)) for x in rows[:300] for u,f in x["windows"]} & train_windows),
                     "first_50_arm_flow_mean":sum(x["arm6_mean_flow_loss"] for x in rows[:50])/50,
                     "last_50_arm_flow_mean":sum(x["arm6_mean_flow_loss"] for x in rows[-50:])/50}
        result[arm]["eval_receipts"]={}
        for n in (300,500):
            destination=root/"predictions"/arm/f"step_{n:06}"
            prediction=load(destination/"receipt.json")
            assert prediction["passed"] and prediction["optimizer_updates"]==0 and len(prediction["packages"])==10
            for file,sha in prediction["packages"].items():
                assert hashlib.sha256((destination/file).read_bytes()).hexdigest()==sha
            result[arm]["eval_receipts"][str(n)]=prediction["noise_sha256"]
    assert [x["windows"] for x in groups["A6"]]==[x["windows"] for x in groups["A7"]]
    assert [x["lr_after"] for x in groups["A6"]]==[x["lr_after"] for x in groups["A7"]]
    assert result["A6"]["eval_receipts"]==result["A7"]["eval_receipts"]
    manifest=root.parent/"b601_stage5_native"/"data"/"windows.csv"
    with manifest.open(encoding="utf-8-sig",newline="") as stream:
        windows={(r["run_uid"],int(r["frame_index"])):r for r in csv.DictReader(stream) if r["split"]=="train"}
    available=collections.defaultdict(set)
    covered=collections.defaultdict(set)
    phase=collections.Counter()
    high_motion=0
    for (uid,frame) in windows:
        available[uid].update(range(frame,frame+50))
    for row in groups["A6"]:
        for uid,frame in row["windows"]:
            start=windows[uid,int(frame)]
            phase[start["phase"]]+=1
            high_motion+=int(start["high_motion"])
            covered[uid].update(range(frame,frame+50))
    result["exposure"]={"source_phase_counts":dict(phase),"high_motion_starts":high_motion,
                        "available_starts":len(windows),"available_target_frames":sum(map(len,available.values())),
                        "covered_target_frames":sum(map(len,covered.values()))}
    result["matched_window_order"]=True
    result["matched_learning_rate_curve"]=True
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    data=verify(args.root.resolve())
    (args.root/"job"/"paired_acceptance.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")

