"""Matched offline rollout on the same stages and held-out real action-window probes."""
import json
import sys
from dataclasses import replace

import numpy as np
import torch

from diagnose import q_preferences
from observed_windows import OUT, RUN, infer, load_windows
import compare_closed_loop as runner
from compare_closed_loop import ClosedLoop, Plant, score_step
from lerobot.force_control.config import TeacherConfig
from lerobot.force_control.teacher import ForceTeacher
from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.learner import SACLearner, load_policy
from lerobot.force_rl.model import collate


@torch.inference_mode()
def simulate(plant, policies, schedule, hold, initial, device):
    models = {k: ClosedLoop(plant, initial, .008) for k in ("I-P", *policies)}
    teacher_cfg = TeacherConfig(**dict(runner.IP_CONFIG["teacher"], force_target_N=initial))
    teachers = {name: ForceTeacher(teacher_cfg, close_sign=1) for name in models}
    for name, teacher in teachers.items():
        teacher.arm()
        teacher.start(models[name].inputs().now_ns, models[name].q, force_N=initial)
    tracks = {name: [] for name in models}
    fault = {}
    before = initial
    for target in schedule:
        history = {name: [[], [], []] for name in models if name not in fault}
        for teacher in teachers.values():
            teacher.set_target(target)
        for step in range(round(hold / runner.DT)):
            t = step * runner.DT
            for name, loop in models.items():
                if name in fault:
                    continue
                inp = loop.inputs()
                proposal = teachers[name].propose(inp)
                if name == "I-P":
                    speed = proposal.u_raw_deg_s
                else:
                    actor, norm, scale, _ = policies[name]
                    action = actor(collate([loop.observation(target, t)], norm, device)).item()
                    speed = scale.denormalize(action)
                    delta = speed * runner.DT
                    proposal = replace(proposal, q_candidate_deg=loop.reference + delta,
                                       u_raw_deg_s=speed, delta_raw_deg=delta,
                                       delta_i_deg=0., delta_p_deg=0., delta_student_deg=delta)
                history[name][0].append(t)
                history[name][1].append(loop.force)
                history[name][2].append(speed)
                error, new_ref = loop.advance(inp, proposal)
                if error:
                    fault[name] = {"target": target, "time_s": t, "reason": error}
                elif name == "I-P":
                    teachers[name].commit(proposal, q_sent_deg=new_ref, software_success=True)
        for name, values in history.items():
            if not values[0]:
                continue
            t, f, u = map(np.array, values)
            entry = score_step(t, f, target, u)
            outside = np.flatnonzero(abs(f - target) > .1)
            final = int(outside[-1]+1) if len(outside) else 0
            entry["final_entry"] = float(t[final]) if final < len(t) and t[-1] - t[final] >= .5 else None
            entry["tail_mean_N"] = float(np.mean(f[t >= t[-1] - 5.]))
            tracks[name].append({"previous_target": before, "target": target, **entry})
        print(f"simulated {before:g}->{target:g} N", flush=True)
        before = target
    return {"segments": tracks, "faults": fault}


def replay_probe(paths):
    windows = load_windows()
    subsets = {
        "real_frozen_5N_tail": [(o,r) for o,r,a,t in windows
                               if r["rl"]["stage"]=="evaluate_sac" and o.state[0]==5 and t>=25],
        "real_IP_5N_tail": [(o,r) for o,r,a,t in windows
                           if r["rl"]["stage"]=="evaluate_ip" and o.state[0]==5 and t>=25],
        "real_5to3_tail": [(o,r) for o,r,a,t in windows
                           if r["rl"]["stage"]=="evaluate_sac" and a==5 and o.state[0]==3 and t>=25],
        "real_10to1_1p8_2p1s": [(o,r) for o,r,a,t in windows
                                if r["rl"]["stage"]=="evaluate_sac" and a==10 and o.state[0]==1 and 1.8<=t<=2.1],
    }
    learner, replay, _, _ = SACLearner.load(RUN / "rl/last.pt", device="cuda")
    del replay
    critic_files = {"near_final": None, "sac_same_update": OUT / "sac_same_update_critic.pt",
                    "critic_calibrated": OUT / "critic_calibrated_critic.pt"}
    results = {}
    for group, pairs in subsets.items():
        obs, rows = zip(*pairs, strict=True)
        y = np.array([r["u_label_deg_s"] for r in rows])
        prior = infer(obs, load_policy(paths["frozen_36700"]))
        entry = {"n": len(obs), "logged_mean_speed": float(y.mean()),
                 "models": {}, "critics": {}}
        for name, file in paths.items():
            action = infer(obs, load_policy(file))
            entry["models"][name] = {"mean_speed":float(action.mean()),
                                     "delta_vs_frozen":float((action-prior).mean()),
                                     "abs_speed_p95":float(np.quantile(abs(action),.95))}
        for name, file in critic_files.items():
            if file is not None:
                learner.critic.load_state_dict(torch.load(file, weights_only=True))
            else:
                # Other groups may follow after swapping the diagnostic critic.
                source = torch.load(RUN / "rl/last.pt", weights_only=True, mmap=True)
                learner.critic.load_state_dict(source["critic"])
                del source
            pair = q_preferences(obs, prior, learner)
            entry["critics"][name] = {"plus2_minus_minus2_mean":float(pair[:,0].mean()),
                                      "closing_preference_fraction":float(np.mean(pair[:,0]>0.))}
        results[group] = entry
    return results


def main():
    torch.set_num_threads(1)
    config = RLConfig.load(RUN / "rl/config.json")
    runner.CFG = config
    runner.IP_CONFIG = json.loads((RUN / "stream/manifest.json").read_bytes())["metadata"]["config"]
    primary = Plant(**json.loads((OUT / "plant.json").read_bytes())["plant"])
    secondary_info = json.loads((OUT.parent / "closure_resolution_20261105/plant_identification.json").read_bytes())
    secondary = Plant(**{k: secondary_info[k] for k in vars(primary)})
    paths = {"frozen_36700": RUN / "rl/actor_00036700.pt"}
    paths.update({k: OUT / (k + "_policy.pt") for k in ("sac_same_update", "actor_centered", "critic_calibrated")})
    models = {k: load_policy(path, device="cuda") for k, path in paths.items()}
    assert all(model[2] == config.action for model in models.values())
    out = OUT / "offline_closed_loop.json"
    report = {"schedule": config.session.evaluation_targets_N, "hold_s": config.session.evaluation_hold_s}
    report["same_grasp_model_full"] = simulate(primary, models, config.session.evaluation_targets_N,
                                               config.session.evaluation_hold_s, 5., "cuda")
    out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    report["historical_model_5to3"] = simulate(secondary, models, (3.,), config.session.evaluation_hold_s, 5., "cuda")
    report["historical_model_10to1"] = simulate(secondary, models, (1.,), config.session.evaluation_hold_s, 10., "cuda")
    report["real_window_action_only"] = replay_probe(paths)
    out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
