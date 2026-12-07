"""Time two real RPCs through an SSH tunnel, with a device-free 50 Hz consumer.

Usage: python client.py JOB MODEL_TAG ; IDs are the experiment's Slurm jobs.
"""
import csv
import json
import queue
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import grpc
import numpy as np
from lerobot.transport import services_pb2 as pb, services_pb2_grpc as rpc
from lerobot.transport.utils import send_bytes_in_chunks

HERE=Path(__file__).resolve().parent
REMOTE="work/force-vla/runs/b601-algorithm-round2-20261201/network/"
JOB,TAG=sys.argv[1:]
PERIOD=20_000_000
TTL=200_000_000
clock=time.perf_counter_ns


def run_command(args):
    result=subprocess.run(args,capture_output=True,timeout=45)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[:350])
    return result.stdout


def main():
    ready=json.loads(run_command(["ssh","-o","BatchMode=yes","cluster-login","cat "+REMOTE+"ready-"+JOB+".json"]))
    assert ready["job"]==JOB and TAG in ready["gpu"]
    opts=["-o","BatchMode=yes","-o","ExitOnForwardFailure=yes","-o","ConnectTimeout=10"]
    ctl=[("bench-auth",ready["token"])]
    with socket.socket() as probe:
        probe.bind(("127.0.0.1",0))
        port=probe.getsockname()[1]
    node=ready["node"]
    known_hosts=None
    host_args=[node]
    if node!="fat01":
        # The scheduled job attests this node's public key via the authenticated shared store.
        # Pin it for this one forwarded connection. Do not change the account's host keys.
        alg, key, *_=ready["node_public_key"].split()
        assert alg=="ssh-ed25519" and node.replace("-","").isalnum()
        with tempfile.NamedTemporaryFile("w",encoding="ascii",delete=False) as f:
            f.write(f"{node} {alg} {key}\n")
            known_hosts=Path(f.name)
        host_args=["-J","cluster-login","-o",f"UserKnownHostsFile={known_hosts.as_posix()}",
                   "-o","HostKeyAlgorithms=ssh-ed25519","-o","StrictHostKeyChecking=yes","CLUSTER_USER@"+node]
    tunnel=subprocess.Popen(["ssh","-NT",*opts,"-L",f"127.0.0.1:{port}:127.0.0.1:{ready['port']}",*host_args],
                            stdin=subprocess.DEVNULL)
    try:
        ch=grpc.insecure_channel(f"127.0.0.1:{port}")
        grpc.channel_ready_future(ch).result(timeout=24)
        stub=rpc.AsyncInferenceStub(ch)
        stub.Ready(pb.Empty(),metadata=ctl,timeout=8)
        run_command(["scp","-q","cluster-login:"+REMOTE+"obs-"+TAG+"-*.npz",str(HERE)])
        run_command(["scp","-q","cluster-login:"+REMOTE+"audit-"+TAG+"-"+JOB+".npz",str(HERE)])
        inputs=[(p.stem.split("-")[2],int(p.stem.split("-")[3]),p.read_bytes()) for p in sorted(HERE.glob(f"obs-{TAG}-*.npz"))]
        assert len(inputs)==4
        qs=queue.Queue()
        done=threading.Event()
        grid0=clock()
        def owner():
            next_tick=grid0+PERIOD
            while not done.is_set():
                delay=(next_tick-clock())/1e9
                if delay>0:
                    done.wait(delay)
                now=clock()
                while True:
                    try: reply, receipt, out=qs.get_nowait()
                    except queue.Empty: break
                    epoch=reply["source_ns"]
                    slot=(now-epoch)//PERIOD
                    out.put(dict(consumer_ns=now,enqueue_ns=receipt,chosen_slot=int(slot) if slot<50 else None,
                                 admitted=bool(0<=now-epoch<=TTL and slot<50)))
                next_tick+=max(1,(now-next_tick)//PERIOD+1)*PERIOD
        worker=threading.Thread(target=owner,daemon=True)
        worker.start()
        rows=[]
        seq=0
        for repeat in range(3):
            order=inputs if repeat%2==0 else list(reversed(inputs))
            for uid,f,payload in order:
                for steps in ((0,2,10) if repeat%2==0 else (10,2,0)):
                    seq+=1
                    anchor=clock()
                    meta=ctl+[("bench-source",str(anchor)),("bench-seq",str(seq)),("bench-steps",str(steps))]
                    pending=stub.GetActions.future(pb.Empty(),metadata=ctl,timeout=30)
                    stub.SendObservations(send_bytes_in_chunks(payload,pb.Observation,silent=True),metadata=meta,timeout=30)
                    upload_ack=clock()
                    received=pending.result(timeout=30)
                    returned=clock()
                    reply=json.loads(received.data)
                    assert (reply["seq"],reply["source_ns"],reply["run"],reply["frame"])==(seq,anchor,uid,f)
                    assert len(reply["angles"])==50 and len(reply["p_hold"])==50
                    enqueued=clock()
                    outcome=queue.Queue(1)
                    qs.put((reply,enqueued,outcome))
                    receipt=outcome.get(timeout=3)
                    result=dict(seq=seq,repeat=repeat,uid=uid,frame=f,steps=steps,input_bytes=len(payload),
                                output_bytes=len(received.data),source_ns=anchor,send_ack_ns=upload_ack,returned_ns=returned,
                                **receipt,upload_ack_ms=(upload_ack-anchor)/1e6,roundtrip_ms=(returned-anchor)/1e6,
                                server_ms=reply["server_ms"],consumer_age_ms=(receipt["consumer_ns"]-anchor)/1e6)
                    rows.append(result)
        done.set()
        worker.join(timeout=1)
        stub.Ready(pb.Empty(),metadata=ctl+[("bench-done","yes")],timeout=8)
        ch.close()
    finally:
        tunnel.terminate()
        tunnel.wait(timeout=8)
        if known_hosts is not None:
            known_hosts.unlink(missing_ok=True)
    with (HERE/f"requests-{TAG}.csv").open("w",encoding="utf-8-sig",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary={}
    for steps in (0,2,10):
        sub=[r for r in rows if r["steps"]==steps]
        fields={}
        for k in ("upload_ack_ms","server_ms","roundtrip_ms","consumer_age_ms"):
            fields[k]=dict(zip(("min","p50","p95","max"),np.percentile([r[k] for r in sub],[0,50,95,100])))
        summary[str(steps)]=dict(n=len(sub),admitted=sum(r["admitted"] for r in sub),**fields)
    with np.load(HERE/f"audit-{TAG}-{JOB}.npz") as audit:
        for uid,f,_ in inputs:
            with np.load(HERE.parents[1]/"b601-execution-replay-20261201"/f"joint_{uid}.npz") as saved:
                reference=saved["current"][f:f+50]
                diff=float(abs(reference-audit[f"degrees_{uid}_{f}"]).max())
                print("saved physical queue difference",uid,f,diff)
                summary.setdefault("queue_max_abs_deg",{})[f"{uid}_{f}"]=diff
    result=dict(job=JOB,node=node,gpu=ready["gpu"],signature=ready["signature"],steps=summary)
    (HERE/f"results-{TAG}.json").write_text(json.dumps(result,indent=2)+"\n")
    if TAG == "H100":
        run_command(["scp","-q","cluster-login:"+REMOTE+"server-only-"+TAG+"-"+JOB+".json",str(HERE)])
    subprocess.run([sys.executable,"-B",str(HERE/"summarize.py")],check=True)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()

