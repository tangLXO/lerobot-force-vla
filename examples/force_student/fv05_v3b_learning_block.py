"""One v3b-only attended learning block. Separate preparation never connects a device."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import torch
from fv04_bench import revision
from fv04_regrasp import exclusive, unchanged
from fv05_field import SupervisedStop
from fv05_v3b_auto import run_slots
from fv05_v3b_screen import finish_preparation, rehearse_inputs, settings_check, verify_ready
from fv05_v3b_supervised import Supervisor

from lerobot.force_control.config import SafetyConfig
from lerobot.force_control.safety import SafetySupervisor
from lerobot.force_rl.fv05_v3b.common import STUDY, bound, read, sha
from lerobot.force_rl.fv05_v3b.continual import fit_fresh, verified_parent
from lerobot.force_rl.fv05_v3b.data import histories, read_force
from lerobot.force_rl.fv05_v3b.deployment import encode, observation, verify
from lerobot.force_student.fv05_online_v3b import JointDeployment
from lerobot.force_student.fv05_screen import CALIBRATION, LIMITS, SETTINGS, check_batch
from lerobot.force_student.fv05_screen_fixed import FIXED
from lerobot.force_student.fv05_v3b_learning import (
    ADAPT,
    CAPTURE,
    EVALUATE,
    PARENT,
    PARENT_DIR,
    ROOT,
    STAGED,
    follow_order,
    source_end,
    verify_child,
)
from lerobot.robots.rebot_b601_follower.control_protocol import B601JointCommandProfile

CODE = Path(__file__).resolve().parents[2]
SETUP = CODE / "configs/fv05_v3b/checked.json"
ENTRY = Path(__file__).resolve().with_name("fv05_v3b_learn_run.py")


def prepare(phase):
    code = revision()
    unchanged(code)
    settings_check()
    source_end()
    old, _, _ = verified_parent(read(SETUP), PARENT_DIR)
    if old["sha256"] != PARENT:
        raise ValueError("Different approved v3b parent")
    child = None if phase == CAPTURE else verify_child()
    design = follow_order(phase, child)
    base = ROOT / phase
    base.mkdir(parents=True, exist_ok=False)
    (base / "models").mkdir()
    shutil.copyfile(bound(PARENT_DIR / "candidate.pt", PARENT), base / "models/parent.pt")
    if child:
        shutil.copyfile(bound(STAGED / "candidate.pt", child), base / "models/child.pt")
    mocks = rehearse_inputs(base, design)
    lock = {
        "purpose": ADAPT,
        "mode": FIXED,
        "study": STUDY,
        "code": code,
        "order": design,
        "fixtures": mocks,
        "parent": PARENT,
        "child": child,
        "settings_sha256": SETTINGS,
        "calibration_sha256": CALIBRATION,
        "phase": phase,
        "return_limits": LIMITS,
        "plan": sha(base / "plan.csv"),
        "admission": None if not child else sha(STAGED / "admission.json"),
    }
    finish_preparation(base, lock)


class PhaseStop(SupervisedStop):
    def check_site_stop(self):
        if (ROOT / "STOP").exists() or (ROOT / "fault.json").exists():
            self.request_local_stop("operator_stop_file")
        return super().check_site_stop()


class Study(Supervisor):
    def channel(self, site):
        with self.lock:
            self.guard()
            self.active = PhaseStop(site.parent, site, self.abort)
            self.guard()
            return self.active

    def phase(self, phase):
        self.guard()
        base = ROOT / phase
        lock = verify_ready(base)
        directive = read(ROOT / "direction.json")
        if (
            phase == CAPTURE
            and not 0 < time.perf_counter_ns() - directive["issued_ns"] < 300_000_000_000
            or any(base.glob("V3B-*"))
            or any((base / f).exists() for f in ("completed.json", "fault.json", "onsite.json"))
        ):
            raise ValueError("Expired or consumed once-only study")
        exclusive(base / "direction.json", directive)
        if sha(base / "direction.json") != sha(ROOT / "direction.json"):
            raise ValueError("Direction was reserialized differently")
        batch = {
            "purpose": ADAPT,
            "mode": FIXED,
            "path": base.resolve().as_posix(),
            "authority_id": uuid.uuid4().hex,
            "code": lock["code"],
            "through": 4,
            "lock": sha(base / "lock.json"),
            "direction": sha(base / "direction.json"),
            "fixed_slot": "A",
            "numbers": [1, 2, 3, 4],
            "origin": source_end(),
            "authorization_source": directive["user_instruction"],
            "opening_authorization": "每抓正常计时结束并独立核实失能后，向外回开一次。保护停机后不得自动恢复。",
            "opening_rehearsal": sha(base / "opening.json"),
        }
        check_batch(base, batch, lock)
        exclusive(base / "onsite.json", batch)
        result = run_slots(self, base, "A", lock, batch)
        self.guard()
        exclusive(base / "completed.json", result)
        return result


def folders():
    return [ROOT / CAPTURE / item["station"] / "physical-01" for item in follow_order(CAPTURE)]


def replay_fresh():
    """Verify actual policy input construction and Safety encoding on every fresh feedback state."""
    cfg = read(SETUP)
    _, _, policy = verified_parent(cfg, STAGED)
    count = changed = overrides = 0
    max_deg = 0.0
    max_ms = 0.0
    for path in folders():
        site = path.parent
        hold = read(path / "execution.json")
        win = hold["controller"]
        profile = B601JointCommandProfile(**win["gripper_profile"])
        guard = SafetySupervisor(SafetyConfig(**win["safety"]), 1)
        regs = read(site / "post-stop.json")["mapping"]["registers"]
        mapping = {v["register_id"]: v["value"] for v in regs if v["name"] == "gripper"}
        uid = hold["identity"]["evidence"]["run_uid"]
        raw = read_force(path / "trace", uid)
        n = 0
        for row, batch in histories(path / "trace", uid, raw):
            x = observation(row)
            start = time.perf_counter_ns()
            y = float(policy.predict(JointDeployment.single_features(batch))[0])
            wire, clip = encode(x, y, 3.0, profile, tuple(mapping[i] for i in (21, 22, 23)), guard)
            elapsed = (time.perf_counter_ns() - start) * 1e-6
            if not wire or not -270 <= x.q_prev_sent_deg + y <= LIMITS["goal_deg"] + LIMITS["max_travel_deg"]:
                raise ValueError("Updated policy exceeds the existing return profile")
            delta = abs(y - row["student_prediction"]["delta_close_deg"])
            max_deg = max(max_deg, delta)
            max_ms = max(max_ms, elapsed)
            count += 1
            changed += int(delta > 1e-6)
            overrides += int(clip)
            n += 1
        if n != hold["score"]["accepted"]:
            raise ValueError("Missing actions in fresh policy replay")
    return {
        "n": count,
        "changed": changed,
        "overrides": overrides,
        "max_change_deg": max_deg,
        "max_ms": max_ms,
        "physical_io": False,
    }


def compute(stage):
    """A fresh process does not share state with the hardware Owner."""
    cfg = read(SETUP)
    if stage == "train":
        fit_fresh(cfg, PARENT_DIR, STAGED, folders(), mock=False)
    elif stage == "cpu":
        checked = verify(cfg, STAGED)
        child = verify_child()
        fresh = replay_fresh()
        development = read(STAGED / "fixed_dev.json")
        eligible = bool(
            checked["ok"]
            and checked["wire"]["mismatch"] == 0
            and checked["latency_overruns"] == 0
            and fresh["changed"]
            and not fresh["overrides"]
            and fresh["max_ms"] < 20
        )
        exclusive(
            STAGED / "admission.json",
            {
                "eligible": eligible,
                "fixed_dev_improved": development["lower_loss"],
                "parent": PARENT,
                "child": child,
                "cpu_pid": os.getpid(),
                "fresh": fresh,
                "reload": sha(STAGED / "reload.json"),
                "development": sha(STAGED / "fixed_dev.json"),
                "purpose": "isolated frozen retest only",
                "deployed_as_default": False,
            },
        )
    else:
        raise ValueError("Unregistered computation")


def experiment(app):
    """Do not switch within a hold. A failed check leaves the original version in place."""
    initial = app.phase(CAPTURE)
    for stage, message in (
        ("train", "用四次已卸载的新交互联合训练，原始筛选数据隔离。"),
        ("cpu", "独立 CPU 重载与动作编码核验。保持瓶子原位并远离夹点。"),
    ):
        app.guard()
        app.notify("夹爪失能，抓间更新", message)
        with (ROOT / (stage + ".log")).open("xb") as log:
            subprocess.run(
                [sys.executable, "-B", "-u", str(ENTRY), stage],
                cwd=CODE,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        app.guard()
    admission = read(STAGED / "admission.json")
    if not admission["eligible"]:
        return {
            "acquisition": initial,
            "admission": admission,
            "message": "新权重未通过部署检查。保持原版，未复测。",
        }
    app.notify("独立复测准备", "失能期间预演原版与更新版。无需移动瓶子。")
    prepare(EVALUATE)
    app.guard()
    retest = app.phase(EVALUATE)
    return {
        "acquisition": initial,
        "retest": retest,
        "admission": admission,
        "message": "四次学习与四次独立复测已结束，已核实失能与双指空载。未替换默认权重。",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "collect", "train", "cpu"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "prepare":
        prepare(CAPTURE)
    elif args.action == "collect":
        if not (ROOT / "direction.json").is_file() or any((ROOT / CAPTURE).glob("V3B-*")):
            raise ValueError("New field permission required for a single unused block")
        Study(ROOT).display("A 瓶 3 N  ·  v3b 自主学习与复测  ·  最多 8 抓", experiment)
    else:
        compute(args.action)
