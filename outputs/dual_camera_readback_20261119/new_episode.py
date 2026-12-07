"""Audit the single current-Teacher bottle-transfer episode after commit."""
import json
from pathlib import Path

import numpy as np
import torch

from readback import OUT, loader, picture, read, sheet

root = Path("outputs/teacher_bottle_transfer_20261119")
manifest, = (root / "meta/teacher_episodes").glob("*.json")
m = read(manifest)
assert m["complete"] and m["episode_index"] == 0
controls = {}
keys = ("tick_id", "decision_anchor_ns", "tracking_tag", "hybrid_transition", "force_mean_N",
        "delta_contact_deg", "delta_i_deg", "delta_p_deg", "delta_raw_deg", "q_candidate_deg",
        "q_prev_sent_deg", "q_sent_deg", "q_measured_deg", "force_target_effective_N",
        "contact_force_threshold_N", "send_status", "submitted_action", "prev_successful_tick_id")
with (root / m["files"]["control"]["path"]).open(encoding="utf8") as source:
    for line in source:
        c = json.loads(line)
        controls[c["tick_id"]] = {k:c.get(k) for k in keys}
        controls[c["tick_id"]]["axis_success"] = [j["status"] for j in c.get("per_joint_results", [])]
frames = [json.loads(line) for line in (root / m["files"]["frames"]["path"]).read_text(encoding="utf8").splitlines()]
assert len(frames) == m["frame_count"]
events = []
ticks = [controls[f["control_tick_id"]] for f in frames]
actions = []
for i, (f, c) in enumerate(zip(frames,ticks,strict=True)):
    assert f["frame_index"]==i and f["decision_anchor_ns"]==c["decision_anchor_ns"]
    assert c["axis_success"]==["success"]*7 and c["send_status"]=="submitted"
    assert all(v["timestamp_ns"]<=v["arrival_timestamp_ns"]<=f["decision_anchor_ns"] for v in f["cameras"].values())
    a=[c["submitted_action"][n+".pos"] for n in m["joint_names"]]
    assert a==f["action_deg"]
    actions.append(a)
    if c["tracking_tag"]=="contact_reference_reset" or c["hybrid_transition"]:
        events.append(i)
actions=np.asarray(actions,dtype=np.float32)
targets={0,len(frames)-1,*np.linspace(0,len(frames)-1,9,dtype=int)}
for i in events:
    targets.update(j for j in [i-1,i,i+1,i+15,i+35] if 0<=j<len(frames))
shots={}
seen=set()
torch.set_num_threads(2)
for b in loader(root,[0]):
    ix=b["frame_index"].numpy()
    rows=ix[:,None]+np.arange(b["action"].shape[1])
    valid=rows<len(frames)
    assert np.array_equal(b["action_is_pad"].numpy(),~valid)
    assert np.array_equal(b["action"].numpy()[valid],actions[rows[valid]])
    for pos,i in enumerate(ix.tolist()):
        assert i not in seen and int(b["episode_index"][pos])==0
        seen.add(i)
        assert np.array_equal(b["observation.tactile"][pos].numpy(),np.float32(frames[i]["tactile_N"]))
        if i in targets:
            shots[i]=picture(b,pos,f"frame {i}  tick {ticks[i]['tick_id']}")
assert len(seen)==len(frames)
for n in range(0,len(shots),9):
    sheet([shots[i] for i in sorted(shots)[n:n+9]],f"new_episode_{n//9}.jpg")
out=[]
for i in sorted(targets):
    f=frames[i]
    out.append(dict(frame=int(i),time_s=i/m["config"]["fps"],**ticks[i],age_ms={
        k:(f["decision_anchor_ns"]-v["timestamp_ns"])/1e6 for k,v in f["cameras"].items()}))
(OUT/"new_events.json").write_text(json.dumps(out,indent=2),encoding="utf8")
print("frames",len(frames),"events",events,"task result",m["task_result"])
