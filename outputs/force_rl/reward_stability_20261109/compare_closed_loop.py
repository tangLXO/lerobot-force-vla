"""Same-step closed-loop comparison using two identified bottle approximations."""
import json
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from trace_audit import IP, OUT, ROOT, RUN, timing, verified
from lerobot.force_control.config import SafetyConfig, TeacherConfig
from lerobot.force_control.safety import SafetySupervisor
from lerobot.force_control.teacher import ForceTeacher
from lerobot.force_control.types import ControlInputs, ForceObservation
from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.learner import load_policy
from lerobot.force_rl.model import collate
from lerobot.force_rl.observations import Observation

DT = .02
NATIVE_DT = .0025
CFG = RLConfig.load(RUN / "rl/config.json")
IP_CONFIG = json.loads((IP[0] / "stream/manifest.json").read_bytes())["metadata"]["config"]
TARGETS = CFG.session.evaluation_targets_N
HOLD = CFG.session.evaluation_hold_s


@dataclass
class Plant:
    alpha_20ms: float
    reference_q_deg: float
    force_polynomial: list[float]
    q_range_train: list[float]

    def force(self, q):
        return np.maximum(0, np.polynomial.polynomial.polyval(q - self.reference_q_deg, self.force_polynomial))

    def position_for_force(self, force):
        lo, hi = self.q_range_train[0] - 1., self.q_range_train[1] + 1.
        assert self.force(lo) <= force <= self.force(hi), (force, self.force(lo), self.force(hi))
        for _ in range(64):
            mid = (lo + hi) / 2
            if self.force(mid) < force:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    def alpha(self, dt):
        return -np.expm1(np.log1p(-self.alpha_20ms) * dt / DT)


def fit_current_grasp():
    train = []
    for row in verified(RUN / "stream/control.jsonl"):
        if (row.get("rl", {}).get("stage") == "train" and row["phase"] == "FORCE_TRACK"
                and row["send_status"] == "submitted" and row["force_valid"]):
            train.append(row)
    q, f, ref, t = (np.array([row[k] for row in train]) for k in
                    ("q_measured_deg", "force_mean_N", "q_sent_deg", "decision_anchor_ns"))
    offset = float(np.mean(q))
    p = np.polynomial.polynomial.polyfit(q - offset, f, 3)
    lead = ref[:-1] - q[:-1]
    regular = (np.diff(t) < 30_000_000) & (abs(lead) > .015)
    alpha = np.dot(lead[regular], np.diff(q)[regular]) / np.dot(lead[regular], lead[regular])
    plant = Plant(float(alpha), offset, p.tolist(), [float(q.min()), float(q.max())])
    fit = {"rows": len(train), "fit_force_mae_N": float(abs(plant.force(q) - f).mean()),
           "fit_one_tick_q_mae_deg": float(abs(np.diff(q)[regular] - alpha * lead[regular]).mean())}
    return plant, fit


def score_step(t, f, target, speed):
    tail = t >= max(0, t[-1] - 5)
    e = f - target
    return {
        **timing(t, f, target),
        "tail_mae_N": float(np.mean(abs(e[tail]))),
        "tail_sd_N": float(np.std(f[tail])),
        "tail_inside_fraction": float(np.mean(abs(e[tail]) <= .1)),
        "peak_abs_speed_deg_s": float(np.max(abs(speed))),
        "min_N": float(f.min()), "max_N": float(f.max()),
    }


def step_windows(run, wanted, policy=None):
    rows = []
    for r in verified(run / "stream/control.jsonl"):
        if r["phase"] != "FORCE_TRACK" or r["send_status"] != "submitted" or not r["force_valid"]:
            continue
        if policy and r.get("rl", {}).get("model") != policy:
            continue
        rows.append(r)
    targets = [r["force_target_effective_N"] for r in rows]
    for a, b in wanted:
        idx = next((i for i in range(25, len(rows)) if targets[i - 1:i + 1] == [a, b]), None)
        if idx is None:
            continue
        end = next((i for i in range(idx + 1, len(rows)) if targets[i] != b), len(rows))
        yield f"{a:g}to{b:g}", rows[idx - 25:idx], rows[idx:min(idx + 250, end)]


def check_real_replay(plant, previous, rows):
    f0 = float(np.mean([r["force_mean_N"] for r in previous]))
    q0 = float(np.mean([r["q_measured_deg"] for r in previous]))
    calibration_offset = plant.position_for_force(f0) - q0
    q = rows[0]["q_measured_deg"]
    fhat = []
    for i, row in enumerate(rows):
        fhat.append(plant.force(q + calibration_offset))
        if i < len(rows) - 1:
            dt = (rows[i + 1]["decision_anchor_ns"] - row["decision_anchor_ns"]) * 1e-9
            first = (row["send_end_ns"] - row["decision_anchor_ns"]) * 1e-9
            assert 0 <= first < dt
            q += plant.alpha(first) * (row["q_prev_sent_deg"] - q)
            q += plant.alpha(dt - first) * (row["q_sent_deg"] - q)
    f = np.array([r["force_mean_N"] for r in rows])
    t = (np.array([r["decision_anchor_ns"] for r in rows]) - rows[0]["decision_anchor_ns"]) * 1e-9
    target = rows[0]["force_target_effective_N"]
    h = np.asarray(fhat)
    return {"command_replay_force_mae_N": float(np.mean(abs(h - f))),
            "command_replay_force_mae_first_s_N": float(np.mean(abs(h[t < 1] - f[t < 1]))),
            "recorded": timing(t, f, target), "command_replay": timing(t, h, target)}


class ClosedLoop:
    def __init__(self, plant, initial, latency_s):
        self.plant = plant
        self.q = self.reference = plant.position_for_force(initial)
        self.force = initial
        self.previous = 0.
        self.latency_s = latency_s
        # Native samples are uniformly timed, as in the historical plant probe.
        self.history = deque([initial] * 161, maxlen=161)
        self.tick = 0
        self.min_native = initial
        self.alpha_pairs = []
        for native in range(8):
            before = np.clip(latency_s - native * NATIVE_DT, 0, NATIVE_DT)
            self.alpha_pairs.append((plant.alpha(before), plant.alpha(NATIVE_DT - before)))
        self.low_ticks = 0
        self.safety = SafetySupervisor(SafetyConfig(**IP_CONFIG["safety"]), close_sign=1)
        self.safety.reset_motion_reference(self.q, self.inputs().now_ns)

    def inputs(self):
        ns = 1_000_000_000 + self.tick * 20_000_000
        sample = ForceObservation(self.force, self.force, ns, ns, self.tick * 8)
        return ControlInputs(ns, DT, self.q, self.reference, sample, ns, self.tick)

    def observation(self, target, age):
        history = np.ones((161, 5), dtype=np.float32)
        history[:, :2] = np.asarray(self.history)[:, None]
        history[0, 2] = 0.
        history[1:, 2] = NATIVE_DT
        history[:, 3] = np.arange(160, -1, -1) * NATIVE_DT
        state = np.array([target, target - self.force, self.reference - self.q, self.previous,
                          DT, age, 1., .4, 1., 0.], dtype=np.float32)
        return Observation(history, state)

    def advance(self, inputs, proposal):
        # The same original safety settings apply to every peer.
        decision = self.safety.apply(inputs, proposal)
        if decision.fault_reason:
            return decision.fault_reason, None
        new_ref = decision.q_after_safety_deg
        self.safety.commit(self.reference, new_ref, DT, software_success=True)
        self.previous = (new_ref - self.reference) / DT
        for old_alpha, new_alpha in self.alpha_pairs:
            self.q += old_alpha * (self.reference - self.q)
            self.q += new_alpha * (new_ref - self.q)
            self.force = float(self.plant.force(self.q))
            self.history.append(self.force)
            self.min_native = min(self.min_native, self.force)
        self.reference = new_ref
        self.tick += 1
        self.low_ticks = self.low_ticks + 1 if self.force < CFG.session.contact_loss_threshold_N else 0
        if self.low_ticks * DT >= CFG.session.contact_loss_s:
            return "contact_loss", new_ref
        return None, new_ref


@torch.inference_mode()
def closed_loop(plants, policies):
    cases = {}
    # Closed-loop sequence as recorded, plus independent starts at 5 and 10 N.
    schedules = {"full": (5., tuple(TARGETS), HOLD),
                 "5to3": (5., (3.,), HOLD), "10to1": (10., (1.,), HOLD)}
    for plant_name, plant in plants.items():
        for case, (initial, schedule, hold) in schedules.items():
            for latency in (.008,):
                models = {name: ClosedLoop(plant, initial, latency) for name in ("I-P", *policies)}
                teacher_cfg = dict(IP_CONFIG["teacher"], force_target_N=initial)
                teacher = ForceTeacher(TeacherConfig(**teacher_cfg), close_sign=1)
                teacher.arm()
                teacher.start(models["I-P"].inputs().now_ns, models["I-P"].q, force_N=initial)
                controllers = {name: ForceTeacher(TeacherConfig(**teacher_cfg), close_sign=1) for name in policies}
                for name, controller in controllers.items():
                    controller.arm()
                    controller.start(models[name].inputs().now_ns, models[name].q, force_N=initial)
                fault = {}
                tracks = {name: [] for name in models}
                previous_target = initial
                for target in schedule:
                    teacher.set_target(target)
                    traces = {name: [[], [], []] for name in models if name not in fault}
                    for i in range(round(hold / DT)):
                        for name, loop in models.items():
                            if name in fault:
                                continue
                            inp = loop.inputs()
                            if name == "I-P":
                                proposal = teacher.propose(inp)
                                speed = proposal.u_raw_deg_s
                            else:
                                actor, norm, scale, _ = policies[name]
                                obs = loop.observation(target, i * DT)
                                action = actor(collate([obs], norm, "cpu")).item()
                                speed = scale.denormalize(action)
                                delta = speed * DT
                                proposal = replace(controllers[name].propose(inp), target_N=target,
                                                   q_candidate_deg=loop.reference + delta,
                                                   u_raw_deg_s=speed, delta_raw_deg=delta, delta_i_deg=0.,
                                                   delta_p_deg=0., delta_student_deg=delta)
                            traces[name][0].append(i * DT)
                            traces[name][1].append(loop.force)
                            traces[name][2].append(speed)
                            reason, new_ref = loop.advance(inp, proposal)
                            if name == "I-P" and reason is None:
                                teacher.commit(proposal, q_sent_deg=new_ref, software_success=True)
                            if reason:
                                fault[name] = {"target": target, "time_in_step_s": i * DT, "reason": reason}
                    print((plant_name, case, previous_target, target), flush=True)
                    for name, (times, forces, speeds) in traces.items():
                        if times:
                            score = score_step(np.array(times), np.array(forces), target, np.array(speeds))
                            tracks[name].append({"previous_target": previous_target, "target": target, **score})
                    previous_target = target
                key = f"{plant_name}/{case}/{latency}"
                cases[key] = {"faults": fault, "segments": tracks}
                print(key, fault, flush=True)
    return cases


def main():
    torch.set_num_threads(1)
    recent, fit = fit_current_grasp()
    hist = json.loads((ROOT / "closure_resolution_20261105/plant_identification.json").read_bytes())
    historical = Plant(**{key: hist[key] for key in vars(recent)})
    plants = {"recent": recent, "historical": historical}
    recorded = {}
    for run, names, policy in ((RUN, [(5., 3.), (10., 1.)], "sac:25600"),
                               (IP[0], [(5., 3.)], None), (IP[1], [(10., 1.)], None)):
        for step, previous, rows in step_windows(run, names, policy):
            recorded[f"{'sac:25600' if policy else 'I-P'}/{step}"] = {
                name: check_real_replay(plant, previous, rows) for name, plant in plants.items()}
    files = {"sac:25600": RUN / "rl/actor_00025600.pt"}
    files.update({p.stem.removesuffix("_policy"): p for p in OUT.glob("continued_*_policy.pt") if "_500_" not in p.name})
    policies = {name: load_policy(path) for name, path in files.items()}
    assert all(value[2] == CFG.action for value in policies.values())
    report = {"steps": list(TARGETS), "hold_s": HOLD, "plant": {k: vars(v) for k, v in plants.items()},
              "recent_plant_fit": fit, "logged_command_replay": recorded,
              "policies": {k: str(v) for k, v in files.items()}}
    output = OUT / "closed_loop.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    report["closed_loop"] = closed_loop(plants, policies)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()



