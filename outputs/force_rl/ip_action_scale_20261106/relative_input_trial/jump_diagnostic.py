"""Inspect the 10 -> 1 N transition at equal starting force in the identified simulator."""
from collections import deque,Counter
import json
import numpy as np
import torch
from lerobot.force_rl.data import prepare_data
from lerobot.force_rl.model import collate
from lerobot.force_rl.learner import load_policy
from lerobot.force_rl.config import RLConfig
from relative_trial import BASE,CK,OUT,relative,peer,write_json

def jump(path,adapter,initial):
    actor,norm,scale,_=load_policy(path)
    plant=json.loads(peer.PLANT.read_bytes())
    coeff=plant["force_polynomial"]; ref=plant["reference_q_deg"]
    q0=ref+next(z.real for z in np.roots([coeff[3],coeff[2],coeff[1],coeff[0]-initial]) if abs(z.imag)<1e-6)
    q=qref=q0
    alpha_sub=1-(1-plant["alpha_20ms"])**(1/8)
    history=deque([initial]*160,maxlen=160)
    speed=0.; low=0
    result=[]
    for tick in range(100):
        obs=adapter(peer.observation(history,1.,qref-q,speed,tick*.02))
        with torch.inference_mode():speed=scale.denormalize(actor(collate([obs],norm,"cpu")).item())
        before=history[-1]
        qref+=.02*speed
        for _ in range(8):
            q+=alpha_sub*(qref-q)
            history.append(max(0.,float(np.polynomial.polynomial.polyval(q-ref,coeff))))
        low=low+1 if history[-1]<.1 else 0
        result.append({"tick":tick,"before_N":before,"speed_deg_s":speed,"after_N":history[-1],"consecutive_low":low})
        if low>=8 or history[-1]>14.709975 or not -270<=qref<=0:break
    return result

def main():
    torch.set_num_threads(1)
    report=json.loads((BASE/"data_report.json").read_bytes())
    cfg=RLConfig.load(BASE/"config.json")
    roots=list(dict.fromkeys(x["root"] for x in report["episodes"]))
    data=prepare_data(roots,observation_config=cfg.observation,action_scale=cfg.action)
    error=np.array([t.observation.state[1] for t in data.train if t.speed_deg_s is not None])
    samples={"count":len(error),"error_min_N":float(error.min()),"error_max_N":float(error.max()),"percentiles":dict(zip(("p01","p50","p99"),np.quantile(error,[.01,.5,.99]).tolist())),"count_error_le_minus8":int(sum(error<=-8))}
    out={"diagnostic":"Step to 1 N, matched settled starting forces. No exploration/Safety changes. Identified bottle simulator only.","training_supervised_error_N":samples,"jump_trials":{}}
    for label,path,adapter in (("absolute",BASE/"best.pt",lambda o:o),("relative",CK,relative)):
        for initial in (7.,10.):
            t=jump(path,adapter,initial)
            out["jump_trials"][f"{label}_initial_{initial:g}N"]=t
            print(label,initial,len(t),t[0],min(x["speed_deg_s"] for x in t),t[-1],flush=True)
    write_json(OUT/"jump_diagnostic.json",out)
    print(samples,flush=True)

if __name__=="__main__":main()

