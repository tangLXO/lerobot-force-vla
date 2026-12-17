"""Stationary 01-A collection. No transport is opened by planning or rehearsal."""

from __future__ import annotations

import random
import re
import secrets
import time
import uuid
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from fv04_bench import ROOT, revision
from fv04_cycles import Supervisor
from fv04_regrasp import STATION_PROBE, STATION_PROBE_SHA, attended_hold, exclusive, read, verify_operator
from fv04_supported import session
from fv04_unload import config as opening_config, local_return_request, outward_once, read_rows, run_motion

from lerobot.force_control.tuning import read_settings
from lerobot.force_student.fv01a import CALIBRATION, profile, windows
from lerobot.force_student.fv04_online import ClassicalFeedback
from lerobot.force_student.fv04_station import RETURN_LIMITS, digest, opening_manifest, return_limits
from lerobot.force_student.pilot_data import sha256_file

SETTINGS = Path.home() / "Desktop/lerobot-force-vla/b601_capture_parameters.json"
OUTPUT = ROOT / "outputs/01-A"
PROBE = STATION_PROBE


def targets(low, high, count, seed):
    """Sample on the 0.1 N grid in balanced 1 N strata. Only the last is closed."""
    if not (0 < low <= high and low == round(low, 1) and high == round(high, 1)):
        raise ValueError("请按 0.1 N 设置正数目标范围")
    if type(count) is not int or count < 1:
        raise ValueError("采集次数须为正整数")
    start, end = round(low * 10), round(high * 10)
    bins = max(1, (end - start + 9) // 10)
    rng = random.Random(seed)
    order = list(range(bins))
    rng.shuffle(order)
    values = []
    for i in range(count):
        j = order[i % bins]
        values.append(rng.randint(start + j * 10, end if j == bins - 1 else start + j * 10 + 9) / 10)
    rng.shuffle(values)
    return values


def source_digest():
    """Distinguish local edits from the Git base revision."""
    names = [
        *ROOT.glob("examples/force_student/fv01a*.py"),
        PROBE,
        *(
            ROOT / "examples/force_student" / f"fv04_{name}.py"
            for name in (
                "approach",
                "bench",
                "cycles",
                "host",
                "regrasp",
                "regrasp_ui",
                "supported",
                "teacher_entry",
                "unload",
            )
        ),
        *ROOT.glob("src/lerobot/force_control/*.py"),
        *(
            ROOT / "src/lerobot/force_student" / f"{name}.py"
            for name in ("fv01a", "fv04_online", "fv04_scoring", "fv04_station", "fv05_station")
        ),
        ROOT / "src/lerobot/scripts/lerobot_force_teacher.py",
    ]
    return digest({p.relative_to(ROOT).as_posix(): sha256_file(p) for p in names})


def plan_batch(
    *,
    dataset,
    object_name,
    placement,
    count,
    kp,
    ki,
    continuous,
    low=1.0,
    high=8.0,
    seed=None,
    open_deg=RETURN_LIMITS["goal_deg"],
    return_speed=RETURN_LIMITS["speed_deg_s"],
    hold_s=3.0,
    interval_s=1.0,
    tuning=None,
    enabled=None,
    physical=False,
    settings=SETTINGS,
    output=OUTPUT,
):
    dataset = dataset.strip()
    if (
        not re.fullmatch(r"[\w.-]+", dataset)
        or dataset.endswith(".")
        or Path(dataset).is_reserved()
        or not object_name.strip()
        or not placement.strip()
    ):
        raise ValueError("数据集名仅用中文、字母、数字、下划线、点或短横线。物体和摆位必填")
    if not isinstance(continuous, bool) or not isinstance(physical, bool):
        raise ValueError("请选择运行方式")
    batch = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:12]
    backend = "b601" if physical else "fake"
    base = (output / backend / dataset / batch).resolve()
    seed = secrets.randbits(48) if seed is None else int(seed)
    settings = settings.resolve()
    plan = {
        "purpose": "01-A",
        "batch": batch,
        "backend": backend,
        "dataset": dataset,
        "object": object_name.strip(),
        "placement": placement.strip(),
        "kp": float(kp),
        "ki": float(ki),
        "low": low,
        "high": high,
        "count": count,
        "continuous": continuous,
        "seed": seed,
        "code": revision(),
        "source_sha256": source_digest(),
        "settings": str(settings),
        "settings_sha256": sha256_file(settings),
        "return_limits": {
            **RETURN_LIMITS,
            "goal_deg": -abs(float(open_deg)),
            "speed_deg_s": float(return_speed),
        },
        "first_position": return_limits(-abs(float(open_deg))),
        "hold_s": float(hold_s),
        "interval_s": float(interval_s),
        "tuning": {k: str(v) for k, v in (tuning or {}).items()},
        "enabled": dict(read_settings(settings)[1] if enabled is None else enabled),
    }
    # Reject an invalid range before sizing the list, even when a bad endpoint wouldn't be sampled.
    cfg = profile(settings, base, plan, {"target_N": low})
    plan.update(safety=digest(asdict(cfg.safety)), calibration_sha256=CALIBRATION)
    plan["order"] = [
        {"station": f"G{i:04}", "number": i, "slot": plan["placement"], "method": "fixed_ip", "target_N": t}
        for i, t in enumerate(targets(low, high, count, seed), 1)
    ]
    if sha256_file(PROBE) != STATION_PROBE_SHA:
        raise ValueError("只读核验程序校验失败")
    base.mkdir(parents=True, exist_ok=False)
    exclusive(base / "lock.json", plan)
    return Capture(base, plan)


def setup(plan, item, folder):
    cfg = profile(Path(plan["settings"]), folder, plan, item)
    score, guard = windows(cfg, plan)
    agent = ClassicalFeedback(cfg.teacher)
    info = dict(
        revision=plan["code"],
        source_sha256=plan["source_sha256"],
        profile="01-A",
        batch=plan["batch"],
        dataset=plan["dataset"],
        **item,
        policy=agent.identity,
        settings_sha256=plan["settings_sha256"],
        calibration_sha256=CALIBRATION,
        runtime=asdict(cfg.runtime),
        safety=asdict(cfg.safety),
        teacher=asdict(cfg.teacher),
        gripper_profile=asdict(cfg.b601.control.profiles[0]),
        score=asdict(score),
        supported=asdict(guard),
        minimum_coverage=0.95,
        required_band=0.80,
        return_limits=plan["return_limits"],
        fixture_start=guard.start_deg,
        fixture_contact=guard.start_deg + 10.5,
        fixture_slope=0.65,
    )
    return cfg, agent, score, guard, info


class Capture(Supervisor):
    """Use the original stop channel across a fixed placement, including between Owners."""

    def __init__(self, base, plan):
        super().__init__(Path(plan["settings"]).parent, ROOT, base, base, plan)
        self.index = 0
        self.physical = plan["backend"] == "b601"
        self.plan_hash = sha256_file(base / "lock.json")

    def verify(self):
        self.guard()
        if (
            self.plan_hash != sha256_file(self.base / "lock.json")
            or self.batch != read(self.base / "lock.json")
            or self.physical != (self.batch["backend"] == "b601")
            or self.batch["code"] != revision()
            or self.batch["source_sha256"] != source_digest()
        ):
            raise ValueError("计划或代码已变化，请重新生成")

    def fake_cycle(self, d):
        self.state = "mock"
        dest = d / "mock-01"
        dest.mkdir()
        cfg, agent, score, guard, info = setup(self.batch, self.row, dest)
        live = self.channel()
        result = session(cfg, agent, score, guard, info, physical=False, live=live)
        self.guard()
        if (
            not result["window_pass"]
            or result.get("last_fault")
            not in (["fv04_supported_window_end"], ["RuntimeError('fv04_supported_window_end')"])
            or result.get("trace_error")
            or not getattr(live, "resources_released", False)
            or not (live.shutdown or {}).get("transport_closed")
        ):
            raise RuntimeError(
                result.get("failure")
                or result.get("trace_error")
                or f"假设备控力窗未通过 {result.get('last_fault')} {result['outcome']}"
            )
        rows = read_rows(cfg.trace_root, "control.jsonl")
        end = next(r for r in reversed(rows) if r.get("feedback_valid") and r.get("force_valid"))
        start = end["q_measured_deg"]
        opening = d / "opening-01"
        opening.mkdir()
        ret, move, _ = opening_config(self.desktop, ROOT, opening, start, physical=False, station=(cfg, info))
        motion = run_motion(
            ret,
            move,
            self.channel(),
            opening,
            mock=(start, end["force_mean_N"], info["fixture_slope"], 0.042),
        )
        self.guard()
        if not motion["valid"]:
            raise RuntimeError(
                "假设备回位未核实 "
                + str(motion.get("error") or motion.get("audit_error") or motion.get("faults"))
            )
        return dest / "execution.json", sha256_file(opening / "return.json")

    def attended(self, d, click, check, rehearsal):
        plan, item = self.batch, self.row
        self.verify()
        station = setup(plan, item, d / "physical-01")
        auth = {
            "purpose": "01-A",
            "authority_id": uuid.uuid4().hex,
            "path": self.base.as_posix(),
            "lock": self.plan_hash,
            "code": plan["code"],
            "through": plan["count"],
            "opening_rehearsal": rehearsal,
            "authorization_source": "01-A local operator",
            "opening_authorization": "normal timed stop only",
        }
        if item["number"] == 1:
            auth.update(first=1, first_position=plan["first_position"])
        exclusive(d / "onsite.json", auth)
        ready = {
            "id": uuid.uuid4().hex,
            "item": item,
            "decision": "01-A",
            "when": time.perf_counter_ns(),
            "click_ns": click,
            "safety_confirmed": True,
            "first_position": item["number"] == 1,
            "site": self.base.as_posix(),
            "batch": auth["authority_id"],
            "scope": digest(auth),
            "onsite": sha256_file(d / "onsite.json"),
        }
        exclusive(d / "local-ready.json", ready)
        verify_operator(ready, item, self.base)
        self.state = "hold"
        held = attended_hold(
            self.desktop,
            ROOT,
            self.base,
            item,
            ready,
            self.notify,
            self.channel(),
            auth,
            PROBE,
            check,
            station,
            supervisor=self,
        )
        self.guard()
        if not (held["reviewed"] and held["disabled"] and held["closed"]):
            outcome = read(d / "physical-01/execution.json")
            reason = outcome.get("failure") or outcome.get("trace_error") or outcome.get("last_fault")
            raise RuntimeError(f"未核实正常停机与失能，禁止自动回开或续抓。{reason}")
        self.state = "opening"
        request = local_return_request(self.base, item, auth)
        request.update(trigger="01-A", limits=plan["return_limits"])
        outward_once(
            self.desktop,
            ROOT,
            self.base,
            d,
            held,
            request,
            self.notify,
            self.channel(),
            station=(station[0], station[-1]),
        )
        return opening_manifest(d)

    def collect(self, *, confirmed=False):
        if self.physical and confirmed is not True:
            raise ValueError("未确认本次工位、力区、承托、停机权限和回开许可")
        click = time.perf_counter_ns()
        while self.index < self.batch["count"]:
            self.verify()
            self.row = self.batch["order"][self.index]
            d = self.base / self.row["station"]
            d.mkdir(exist_ok=False)
            record = {
                "batch": self.batch["batch"],
                "item": self.row,
                "status": "failed",
                "started_ns": time.perf_counter_ns(),
                "backend": self.batch["backend"],
            }
            try:
                self.notify(
                    "phase",
                    f"第 {self.index + 1}/{self.batch['count']} 抓   ·   {self.row['target_N']:.1f} N   ·   假设备校验",
                )
                mock = d
                if self.physical:
                    mock = self.base.parents[2] / "rehearsal" / self.base.name / d.name
                    mock.mkdir(parents=True, exist_ok=False)
                check, opening = self.fake_cycle(mock)
                if self.physical:
                    self.live = None  # Never present rehearsal telemetry as physical feedback.
                    opening = self.attended(d, click, check, opening)
                self.guard()
                record.update(status="complete", opening=opening)
            except BaseException as exc:
                record.update(reason=repr(exc), stage=self.state, stop_requested=self.abort.is_set())
                self.stop()
                raise
            finally:
                record["ended_ns"] = time.perf_counter_ns()
                exclusive(d / "result.json", record)
                self.index += 1
            self.live = None
            self.notify("phase", f"第 {self.index} 抓已保存，回位与卸载已核验")
            if not self.batch["continuous"]:
                break
            if self.index < self.batch["count"] and self.abort.wait(self.batch["interval_s"]):
                self.guard()
