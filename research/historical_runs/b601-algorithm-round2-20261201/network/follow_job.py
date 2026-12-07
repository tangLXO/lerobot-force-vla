"""Watch this benchmark allocation and consume the first ready session on the workstation."""
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOB, TAG = sys.argv[1:]
assert JOB.isdigit() and TAG in ("V100","H100")
REMOTE = "work/force-vla/runs/b601-algorithm-round2-20261201/network"
terminal = {"CANCELLED","FAILED","TIMEOUT","NODE_FAIL","OUT_OF_MEMORY","COMPLETED","PREEMPTED"}
last = None
while True:
    cmd=(f"cd {REMOTE} && if test -s device-{JOB}.json; then cat device-{JOB}.json; "
         f"elif test -s ready-{JOB}.json; then echo READY; "
         f"else sacct -X -j {JOB} -nP -o State,NodeList,ExitCode; fi")
    try:
        check=subprocess.run(["ssh","-o","BatchMode=yes","-o","ConnectTimeout=8","cluster-login",cmd],capture_output=True,timeout=20)
        state=check.stdout.decode(errors="replace").strip() if check.returncode==0 else "SSH query unavailable"
    except subprocess.TimeoutExpired:
        state="SSH status timeout"
    if state != last:
        print(datetime.now().astimezone().isoformat(timespec="seconds"),state,flush=True)
        last=state
        # Never save the service token.
        with (HERE/f"status-{JOB}.txt").open("a",encoding="utf8") as stream:
            stream.write(datetime.now().astimezone().isoformat(timespec="seconds")+" "+state+"\n")
    if state.startswith("{"):
        mismatch=json.loads(state)
        assert mismatch["requested"]==TAG and TAG not in mismatch["actual"].upper()
        (HERE/f"device-{JOB}.json").write_text(json.dumps(mismatch,indent=2)+"\n")
        break
    if state=="READY":
        subprocess.run([sys.executable,"-B",str(HERE/"client.py"),JOB,TAG],check=True)
        break
    if state.split("|")[0].split(" ")[0] in terminal:
        raise RuntimeError(state)
    time.sleep(25)

