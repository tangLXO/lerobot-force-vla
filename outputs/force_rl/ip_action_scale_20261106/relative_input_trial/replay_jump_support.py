from pathlib import Path
import sys,json
from collections import Counter
from dataclasses import asdict
import numpy as np
from lerobot.force_rl.learner import SACLearner
from relative_trial import peer,OUT,write_json

def summary(rows):
    e=np.array([x.observation.state[1] for x in rows])
    t=np.array([x.observation.state[0] for x in rows])
    a=np.array([x.action*3000 for x in rows])
    f=np.array([bool(x.fault_kind) for x in rows])
    result={"count":len(e),"error_min_max":(float(e.min()),float(e.max()))}
    for name,lo,hi in [('e_le_minus8',-np.inf,-8),('e_minus8_minus6',-8,-6),('e_minus6_minus4',-6,-4),('e_below_minus1.612',-np.inf,-1.612068)]:
        use=(e<=hi)&(e>lo)
        result[name]={'count':int(use.sum()),'targets':{str(k):int(v) for k,v in Counter(t[use]).items()},'fault_count':int(f[use].sum())}
        if use.sum():result[name]['recorded_deg_s_p0_p50_p100']=np.quantile(a[use],[0,.5,1.]).tolist()
    return result

_,replay,_,_=SACLearner.load(peer.REAL)
split=int(.75*len(replay))
out={'sha256':peer.digest(peer.REAL),'source':'existing real RL Replay with original observations and actions','train':summary(replay._rows[:split]),'heldout':summary(replay._rows[split+25:])}
write_json(OUT/'replay_jump_support.json',out)
print(out)

