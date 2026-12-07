"""Replay-only, authenticated loopback RPC. Use the LeRobot observation/action RPC methods."""
import hashlib
import io
import json
import os
import queue
import secrets
import socket
import sys
import threading
import time
from concurrent import futures
from pathlib import Path

import grpc
import numpy as np
import torch
from lerobot.transport import services_pb2 as pb, services_pb2_grpc as rpc

HERE = Path.cwd()
JOB = os.environ["SLURM_JOB_ID"]
TAG = sys.argv[1]
GPU = torch.cuda.get_device_name(0)
print("Allocated", socket.gethostname(), GPU, TAG, flush=True)
if TAG.upper() not in GPU.upper():
    (HERE / f"device-{JOB}.json").write_text(json.dumps(dict(requested=TAG, actual=GPU, node=socket.gethostname())))
    raise SystemExit(3)

from comparison import setup, load_base, apply_tensors, tensor_hash, OUT, PROCESSORS, HELD
from evaluate import observed_inputs
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.collate import lerobot_collate_fn
from safetensors.torch import load_file

top, train, held, pre = setup()
policy = load_base(top.policy)
heads = load_file(OUT / "new_heads.safetensors")
signature = tensor_hash(heads)
assert signature == json.loads((OUT/"new_train.json").read_text())["final_parameter_sha"]
apply_tensors(policy, heads)
policy.eval()
_, post = make_pre_post_processors(top.policy, pretrained_path=PROCESSORS)
noise = torch.randn(1,50,top.policy.max_action_dim,generator=torch.Generator().manual_seed(417)).cuda()
FRAMES = ((350,450), (400,550))
observations = {}
for i, uid in enumerate(HELD):
    j = held.run_uids.index(uid)
    base = held.ends[j-1] if j else 0
    for f in FRAMES[i]:
        raw = lerobot_collate_fn([held[base+f]])
        info = {"task":np.array(raw["task"][0]), "state":raw["observation.state"][0].numpy(),
                "tactile":raw["observation.tactile"][0].numpy()}
        assert int(raw["frame_index"][0]) == f
        for cam in ("front","wrist"):
            img = raw["observation.images."+cam][0].permute(1,2,0).numpy()
            assert img.dtype == np.uint8 and img.shape == (480,640,3)
            info[cam] = np.ascontiguousarray(img)
        buf = io.BytesIO()
        np.savez(buf, **info)
        data = buf.getvalue()
        (HERE / f"obs-{TAG}-{uid[:8]}-{f}.npz").write_bytes(data)
        observations[hashlib.sha256(data).digest()] = (uid[:8], f)
torch.set_num_threads(1)

def predict(payload, steps):
    with np.load(io.BytesIO(payload),allow_pickle=False) as z:
        raw = {"task":[str(z["task"])], "observation.state":torch.from_numpy(z["state"]).unsqueeze(0),
               "observation.tactile":torch.from_numpy(z["tactile"]).unsqueeze(0)}
        for cam in ("front","wrist"):
            raw["observation.images."+cam] = torch.from_numpy(z[cam]).permute(2,0,1).contiguous().unsqueeze(0)
    with torch.inference_mode():
        batch=observed_inputs(raw,pre)
        actions, modes = policy.predict_action_and_mode_chunk(batch,num_steps=steps,noise=noise.clone())
        normalized=actions[0].detach().cpu().float().numpy().copy()
        degrees=post(actions)[0].detach().cpu().float().numpy()
        mode=modes[0].detach().cpu().float().numpy()
        torch.cuda.synchronize()
    assert normalized.shape==degrees.shape==(50,7) and mode.shape==(50,)
    assert all(np.isfinite(v).all() for v in (normalized,degrees,mode))
    return normalized,degrees,mode

audit = {}
for infile in sorted(HERE.glob(f"obs-{TAG}-*.npz")):
    inp = infile.read_bytes()
    uid, f = observations[hashlib.sha256(inp).digest()]
    for steps in (2,10):
        norm, angles, mode = predict(inp,steps)
        if steps==10:
            audit[f"normalized_{uid}_{f}"]=norm
            audit[f"degrees_{uid}_{f}"]=angles
            audit[f"mode_{uid}_{f}"]=mode
np.savez(HERE/f"audit-{TAG}-{JOB}.npz",**audit)
if TAG=="H100":
    # Keep on-card timings if the workstation or its campus connection is unavailable at allocation.
    times=[]
    fixed_inputs=[p.read_bytes() for p in sorted(HERE.glob(f"obs-{TAG}-*.npz"))]
    for repeat in range(3):
        for inp in fixed_inputs[::1 if repeat%2==0 else -1]:
            uid,f=observations[hashlib.sha256(inp).digest()]
            for n in (2,10):
                torch.cuda.synchronize()
                start=time.perf_counter_ns()
                predict(inp,n)
                times.append(dict(repeat=repeat,uid=uid,frame=f,steps=n,ms=(time.perf_counter_ns()-start)/1e6))
    (HERE/f"server-only-{TAG}-{JOB}.json").write_text(json.dumps(dict(device=GPU,signature=signature,requests=times)))
inbox=queue.Queue(maxsize=1)
stop=threading.Event()
token=secrets.token_hex(24)

class Bench(rpc.AsyncInferenceServicer):
    def meta(self,ctx):
        m=dict(ctx.invocation_metadata())
        if not secrets.compare_digest(m.get("bench-auth",""),token):
            ctx.abort(grpc.StatusCode.PERMISSION_DENIED,"authentication required")
        return m
    def Ready(self,req,ctx):
        meta=self.meta(ctx)
        if meta.get("bench-done")=="yes":
            stop.set()
        return pb.Empty()
    def SendObservations(self,request_iterator,ctx):
        m=self.meta(ctx)
        chunks=[]
        size=0
        for msg in request_iterator:
            size+=len(msg.data)
            if size>3_000_000:
                ctx.abort(grpc.StatusCode.INVALID_ARGUMENT,"too large")
            chunks.append(msg.data)
        raw=b"".join(chunks)
        key=hashlib.sha256(raw).digest()
        if key not in observations or m["bench-steps"] not in ("0","2","10"):
            ctx.abort(grpc.StatusCode.INVALID_ARGUMENT,"unknown test input")
        inbox.put((raw,m,observations[key]),timeout=5)
        return pb.Empty()
    def GetActions(self,req,ctx):
        self.meta(ctx)
        raw,m,(uid,f)=inbox.get(timeout=60)
        steps=int(m["bench-steps"])
        start=time.perf_counter_ns()
        if steps:
            _,angles,mode=predict(raw,steps)
            if steps==10:
                np.testing.assert_allclose(angles,audit[f"degrees_{uid}_{f}"],rtol=1e-5,atol=5e-4)
        else:
            angles,mode=np.zeros((50,7),np.float32),np.zeros(50,np.float32)
        elapsed=(time.perf_counter_ns()-start)/1e6
        data={"seq":int(m["bench-seq"]),"source_ns":int(m["bench-source"]),"server_ms":elapsed,
              "angles":angles.tolist(),"p_hold":mode.tolist(),"run":uid,"frame":f}
        return pb.Actions(data=json.dumps(data,allow_nan=False).encode())

server=grpc.server(futures.ThreadPoolExecutor(max_workers=4))
rpc.add_AsyncInferenceServicer_to_server(Bench(),server)
port=server.add_insecure_port("127.0.0.1:0")
server.start()
path=HERE / f"ready-{JOB}.json"
tmp=path.with_suffix(".tmp")
tmp.write_text(json.dumps(dict(node=socket.gethostname().split(".")[0],gpu=GPU,port=port,job=JOB,token=token,
                              node_public_key=Path("/etc/ssh/ssh_host_ed25519_key.pub").read_text().strip(),
                              signature=signature)))
tmp.replace(path)
print("READY", JOB, flush=True)
finished=stop.wait(480)
server.stop(2).wait(3)
print("Completed" if finished else "Idle timed out",flush=True)
if not finished: raise SystemExit(4)

