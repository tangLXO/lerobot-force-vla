"""Compare old and current Critic on the identical held-out windows and score support."""
import json
import numpy as np
import torch

from diagnose import q_preferences
from observed_windows import OUT, PRIOR, RUN, load_windows
from lerobot.force_rl.learner import SACLearner

def main():
    torch.set_num_threads(1)
    windows = load_windows()
    chosen = [(o,r,a,t) for o,r,a,t in windows if r["rl"]["stage"]=="evaluate_sac"
              and ((o.state[0]==5 and t>=25.) or (a==5 and o.state[0]==3 and t>=25.)
                   or (a==10 and o.state[0]==1 and 1.8<=t<=2.1))]
    obs, logs, starts, ages = zip(*chosen, strict=True)
    u = np.array([r["u_label_deg_s"] for r in logs])
    current, replay, _, _ = SACLearner.load(RUN / "rl/last.pt", device="cpu")
    result = {}
    z = np.stack([o.state for o in obs])
    index = {"5N": (z[:,0]==5), "5to3_tail": (z[:,0]==3), "10to1_before_min": (z[:,0]==1)}
    for ck in (RUN, PRIOR):
        state = torch.load(ck / "rl/last.pt", weights_only=True, mmap=True)
        current.critic.load_state_dict(state["critic"])
        current.normalization = type(current.normalization)(**state["normalization"])
        q = q_preferences(obs, u, current)
        result[str(state["updates"])] = {
            k: {"q_center_mean":float(q[m,1].mean()), "q_around_actor_mean":float(q[m,0].mean()),
                "closing_at_zero_fraction":float((q[m,1]>0).mean()),
                "opening_around_actor_fraction":float((q[m,0]<0).mean())} for k,m in index.items()}
    steady = np.asarray([(r.observation.state[1], r.action*3000, r.reward) for r in replay._rows
                       if r.observation.state[0]==5 and .06<=r.observation.state[1]<=.10
                       and abs(r.observation.state[2])<.10 and r.observation.state[5]>2])
    result["replay_5N_shortfall_0p06_to_0p10"] = {"n":len(steady),
           "proposal_p05_p50_p95":np.quantile(steady[:,1],[.05,.5,.95]).tolist(),
           "proposals_over_plus2":int((steady[:,1]>2).sum()),
           "proposals_under_minus2":int((steady[:,1]<-2).sum())}
    (OUT / "critic_history.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)

if __name__ == "__main__":
    main()

