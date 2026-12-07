"""Read one committed trial and report feedback metrics and paired video frames."""
import json
import sys
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

base = Path(__file__).resolve().parent
root = base / sys.argv[1]
manifest, = (root / "meta/teacher_episodes").glob("*.json")
meta = json.loads(manifest.read_text(encoding="utf8"))
assert meta["complete"]
cfg = meta["provenance"]["run_config"]["teacher"]
target = cfg["force_target_N"]
frames = [json.loads(line) for line in (root / meta["files"]["frames"]["path"]).read_text(encoding="utf8").splitlines()]
ticks = {f["control_tick_id"]: i for i,f in enumerate(frames)}
events = []
us = []
with (root / meta["files"]["control"]["path"]).open(encoding="utf8") as stream:
    for line in stream:
        r = json.loads(line)
        if r.get("parameter_update"):
            us.append(r["tick_id"])
        if r["tick_id"] not in ticks:
            continue
        i = ticks[r["tick_id"]]
        f = frames[i]
        assert r["decision_anchor_ns"] == f["decision_anchor_ns"]
        assert r["send_status"] == "submitted" and all(j["status"]=="success" for j in r["per_joint_results"])
        assert f["action_deg"] == [r["submitted_action"][n+".pos"] for n in meta["joint_names"]]
        if r.get("hybrid_transition") or r.get("tracking_tag")=="contact_reference_reset":
            events.append((i,r["tick_id"],r["hybrid_transition"],r.get("tracking_tag"),r["delta_i_deg"],r["delta_p_deg"]))
file, = (root/"data").rglob("*.parquet")
np.testing.assert_array_equal(np.array(pq.read_table(file,columns=["action"])["action"].to_pylist()),np.float32([f["action_deg"] for f in frames]))
anchors = np.array([f["decision_anchor_ns"] for f in frames], dtype=np.int64)
force = np.array([f["tactile_N"] for f in frames]).mean(axis=1)
print(meta["episode_uid"],meta["task_result"],len(frames),target,cfg["kp_deg_per_N"],cfg["ki_deg_per_N_s"],"updates",us,"events",events)
points = list(np.linspace(0,len(frames)-1,12,dtype=int))
reset = next((e[0] for e in events if e[3]=="contact_reference_reset"),None)
release = next((e[0] for e in events if reset is not None and e[0]>reset and e[2]=="FORCE_TRACK->FOLLOW_WAIT_CLEAR"),None)
if reset is not None and release is not None:
    rawfile, = (root/"raw/sensors/gripper_force").glob("*.parquet")
    raw=pq.read_table(rawfile,columns=["timestamp_ns","values","is_valid"]).to_pylist()
    raw=[r["values"] for r in raw if r["is_valid"] and anchors[reset]<=r["timestamp_ns"]<=anchors[release]]
    peak=[max(v[k] for v in raw) for k in ("left.normal_force","right.normal_force")]
    start=None
    stable=None
    for j in range(reset,release):
        if abs(force[j]-target)>0.5:
            start=None
        elif start is None:
            start=j
        elif anchors[j]-anchors[start]>=500_000_000:
            stable=(anchors[start]-anchors[reset])/1e9
            break
    clear=next((i for i in range(release,len(frames)) if force[i]<cfg["contact_force_threshold_N"]),None)
    print("overshoot N, settling s, raw peaks N, unload frame:",max(0,float(force[reset:release].max()-target)),stable,peak,clear)
    points+=list(np.linspace(reset,release,10,dtype=int))+[reset+1,min(release+25,len(frames)-1)]
if len(sys.argv)==4:
    lift,land=map(int,sys.argv[2:4])
    errors=np.abs(force[lift:land]-target)
    weights=np.diff(anchors[lift:land+1])
    print("transport MAE, band %",np.average(errors,weights=weights),100*np.average(errors<=0.5,weights=weights))
points=sorted(set(points))
out=Image.new("RGB",(640,100*((len(points)+1)//2)))
draw=ImageDraw.Draw(out)
for camera_no,key in enumerate(("front","wrist")):
    vf,=(root/("videos/observation.images."+key)).rglob("*.mp4")
    count=0
    with av.open(str(vf)) as video:
        for i,frame in enumerate(video.decode(video=0)):
            count+=1
            if i in points:
                row,col=divmod(points.index(i),2)
                x=col*320+camera_no*160
                out.paste(frame.to_image().resize((160,84)),(x,row*100+16))
                draw.text((x,row*100),f"{i} {key}",fill="white")
    assert count==len(frames)
out.save(base/(root.name+"_views.jpg"))
