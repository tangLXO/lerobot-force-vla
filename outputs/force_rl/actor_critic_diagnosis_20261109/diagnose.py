"""Match real observations and locate changes in the frozen policy and the near-final critic."""
import json

import numpy as np
import torch

from observed_windows import OUT, PRIOR, RUN, infer, load_windows
from lerobot.force_rl.learner import SACLearner, load_policy
from lerobot.force_rl.model import collate
from lerobot.force_rl.observations import Observation


def median(x):
    return float(np.median(x))


def rollup(v):
    return {"mean": float(v.mean()), "median": median(v), "p05": float(np.quantile(v, .05)),
            "p95": float(np.quantile(v, .95)), "min": float(v.min()), "max": float(v.max())}


@torch.inference_mode()
def q_preferences(obs, speeds, learner):
    values = []
    for i in range(0, len(obs), 128):
        batch = collate(obs[i:i + 128], learner.normalization, learner.device)
        v = torch.as_tensor(speeds[i:i + 128], dtype=torch.float32, device=learner.device)
        q = lambda a: learner.critic(batch, a / 3000).amin(0).cpu().numpy()
        values.extend(np.column_stack([q(v + 2) - q(v - 2), q(torch.ones_like(v) * 2) - q(torch.ones_like(v) * -2)]))
    return np.array(values)


def synthetic(force_error, lead=0., rate=0., target=5.):
    ages = np.arange(159, -1, -1) * .0025
    history = np.ones((160, 5), dtype=np.float32)
    history[:, :2] = (target - force_error - rate * ages)[:, None]
    history[:, 2] = .0025
    history[0, 2] = 0.
    history[:, 3] = ages
    state = np.array([target, force_error, lead, 0., .02, 10., 1., .3975, 1., 0.], dtype=np.float32)
    return Observation(history, state)


def summarize(data, indices):
    (obs, rows, source, age, values, q, s) = data
    out = {"n": len(indices)}
    for name in ("force", "lead", "send", "prior", "frozen", "resumed", "bc", "q_delta", "q_center"):
        out[name] = rollup(values[name][indices])
    out["previous_speed"] = rollup(s[indices, 3])
    out["critic_prefers_closing"] = float(np.mean(q[indices, 0] > 0.))
    return out


def main():
    torch.set_num_threads(1)
    all_windows = load_windows()
    windows = [(o, r, a, t) for o, r, a, t in all_windows if r["rl"]["stage"] == "evaluate_sac"]
    obs, rows, source, age = zip(*windows, strict=True)
    source, age = np.array(source), np.array(age)
    model_files = {"prior": PRIOR / "rl/actor_00025600.pt", "frozen": RUN / "rl/actor_00036700.pt",
                   "resumed": RUN / "rl/resumed_actor.pt", "bc": RUN / "rl/bc.pt"}
    models = {name: load_policy(path) for name, path in model_files.items()}
    for m in models.values():
        assert m[2] == models["frozen"][2]
    pred = {k: infer(obs, v) for k, v in models.items()}
    logged = np.array([r["rl_prediction"]["speed_deg_s"] for r in rows])
    match = float(np.max(abs(logged - pred["frozen"])))
    assert match < .001, match
    learner, replay, _, _ = SACLearner.load(RUN / "rl/last.pt", device="cuda")
    q = q_preferences(obs, logged, learner)
    state = np.stack([o.state for o in obs])
    target, lead = state[:, 0], state[:, 2]
    force = np.array([r["force_mean_N"] for r in rows])
    send = np.array([r["u_label_deg_s"] for r in rows])
    values = {**pred, "force": force, "lead": lead, "send": send, "q_delta": q[:, 0], "q_center": q[:, 1]}
    data = (obs, rows, source, age, values, q, state)
    report = {"exact_action_match_deg_s": match, "frozen_obs_count": len(obs),
              "last_critic_updates": learner.updates, "actor_updates": learner.actor_updates,
              "hold_5": {}, "declines": {}, "synthetic_hold": []}
    for start in (3., 7.):
        i = np.flatnonzero((source == start) & (target == 5.) & (age > 25))
        report["hold_5"][str(start)] = summarize(data, i)
    for start, end in [(5., 3.), (10., 1.)]:
        i = np.flatnonzero((source == start) & (target == end))
        z = i[force[i].argmin()]
        turn = i[np.flatnonzero((send[i] >= 0) & (age[i] > .03))[0]]
        enter = i[np.flatnonzero(abs(force[i] - end) <= .1)[0]]
        stage = {}
        stage["min"] = {k: float(values[k][z]) for k in values} | {"t_s": float(age[z])}
        stage["first_nonnegative"] = {k: float(values[k][turn]) for k in values} | {"t_s": float(age[turn])}
        stage["first_entry"] = {k: float(values[k][enter]) for k in values} | {"t_s": float(age[enter])}
        late = i[age[i] >= 25]
        stage["last_5s"] = summarize(data, late)
        stage["late_events"] = [
            {"t": float(age[j]), "force": float(force[j]), "lead": float(lead[j]), "speed": float(send[j]),
             "q_pref": float(q[j, 0]), "old": float(pred["prior"][j])}
            for j in i if 24.5 <= age[j] and (abs(force[j]-end) > .15 or abs(send[j]) > 10.)
        ][:35]
        report["declines"][f"{start:g}to{end:g}"] = stage
    synthetic_rows = [(g, e, l, v) for g in (1., 3., 5., 10.) for e in (-.1, -.08, 0., .08, .1)
                      for l, v in ((0., 0.), (-.15, -1.), (.15, 1.))]
    sobs = [synthetic(e, l, v, g) for g, e, l, v in synthetic_rows]
    sv = {k: infer(sobs, model) for k, model in models.items()}
    sq = q_preferences(sobs, sv["frozen"], learner)
    for i, (g, e, l, v) in enumerate(synthetic_rows):
        report["synthetic_hold"].append(
            {"target":g,"error":e,"lead":l,"rate":v,
             **{k:float(x[i]) for k,x in sv.items()}, "q_delta":float(sq[i,0]),"q_center":float(sq[i,1])})
    (OUT / "diagnosis.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("verified", len(obs), "frozen action windows; max delta", match, flush=True)


if __name__ == "__main__":
    main()
