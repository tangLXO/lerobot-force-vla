"""Stationary 01-A collection. Planning opens no transports."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import random
import re
import secrets
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from queue import SimpleQueue

from lerobot.force_control.trace import CONTROL_FILE, RAW_FILE
from lerobot.force_control.tuning import read_settings
from lerobot.force_student.fv01a import NS, GripperSequence, position_limits, profile, shutdown_confirmed
from lerobot.scripts.lerobot_force_teacher import run

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = Path.home() / "Desktop/lerobot-force-vla/b601_capture_parameters.json"
if not SETTINGS.is_file():
    SETTINGS = ROOT / "b601_capture_parameters.json"
OUTPUT = ROOT / "outputs/01-A"


def sha256_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def targets(low, high, count, seed, per_grasp=1):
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
    if type(per_grasp) is not int or per_grasp < 1:
        raise ValueError("每抓目标力个数须为正整数")
    strata = [order[i % bins] for i in range(count * per_grasp)]
    if per_grasp > 1:
        rng.shuffle(strata)
    values = []
    used = set()
    previous = None
    for i, j in enumerate(strata):
        if i % per_grasp == 0:
            used.clear()
        choices = range(start + j * 10, (end + 1) if j == bins - 1 else start + j * 10 + 10)
        available = [v for v in choices if v not in used]
        if not available:
            available = [v for v in choices if v != previous]
        previous = rng.choice(available or choices)
        used.add(previous)
        values.append(previous / 10)
    if per_grasp == 1:
        rng.shuffle(values)  # Preserve the original seed-to-list mapping.
    return values


def format_goals(item):
    return " → ".join(f"{v:.1f}" for v in item.get("targets_N", [item["target_N"]]))


def plan_batch(
    *,
    dataset,
    object_name,
    placement,
    count,
    kp,
    ki,
    low=1.0,
    high=8.0,
    seed=None,
    open_deg=-252.0,
    return_speed=20.0,
    hold_s=3.0,
    targets_per_grasp=1,
    interval_s=1.0,
    tuning=None,
    enabled=None,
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
    batch = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:12]
    if not math.isfinite(hold_s) or hold_s <= 0 or not math.isfinite(interval_s) or interval_s < 0:
        raise ValueError("每段控力时长须为正数，抓间隔须为非负数")
    if not (math.isfinite(low) and math.isfinite(high)):
        raise ValueError("目标范围须为有限数值")
    base = (output / "b601" / dataset / batch).resolve()
    seed = secrets.randbits(48) if seed is None else int(seed)
    settings = settings.resolve()
    limits = position_limits(-abs(float(open_deg)), float(return_speed))
    plan = {
        "purpose": "01-A",
        "batch": batch,
        "backend": "b601",
        "dataset": dataset,
        "object": object_name.strip(),
        "placement": placement.strip(),
        "kp": float(kp),
        "ki": float(ki),
        "low": low,
        "high": high,
        "count": count,
        "targets_per_grasp": targets_per_grasp,
        "seed": seed,
        "settings": str(settings),
        "settings_sha256": sha256_file(settings),
        "return_limits": limits,
        "hold_s": float(hold_s),
        "interval_s": float(interval_s),
        "tuning": {k: str(v) for k, v in (tuning or {}).items()},
        "enabled": dict(read_settings(settings)[1] if enabled is None else enabled),
    }
    installed = read_settings(settings)[0]
    if high > float(installed["target_max_N"]):
        raise ValueError("目标力超过配置上限")
    values = targets(low, high, count, seed, targets_per_grasp)
    plan["order"] = []
    for i in range(1, count + 1):
        goals = values[(i - 1) * targets_per_grasp : i * targets_per_grasp]
        item = {
            "station": f"G{i:04}",
            "number": i,
            "target_N": goals[0],
        }
        if targets_per_grasp > 1:
            item["targets_N"] = goals
        plan["order"].append(item)
    cfg, calibration = profile(settings, base, plan)
    plan["calibration_sha256"] = calibration.sha256
    return Capture(base, plan, cfg, calibration)


class Capture:
    """One batch, one live Teacher, one trace. Only this supervisor touches grasp files."""

    def __init__(self, base, plan, cfg, calibration):
        self.base, self.batch, self.cfg, self.calibration = base, plan, cfg, calibration
        self.stop = threading.Event()
        self.abort = threading.Event()
        self.events = SimpleQueue()
        self.stream_ticks = False
        self.latest = self.shutdown = None
        self.resources_released = False
        self.saved = 0
        self.offsets = {CONTROL_FILE: 0, RAW_FILE: 0}
        self.sequence = GripperSequence(plan, self.stop)
        base.mkdir(parents=True, exist_ok=False)
        write(base / "lock.json", plan)
        self.plan_hash = sha256_file(base / "lock.json")

    def cancel(self):
        self.abort.set()
        self.stop.set()

    def guard(self):
        if self.abort.is_set():
            raise RuntimeError("已请求停止采集")

    def verify(self):
        self.guard()
        lock = self.base / "lock.json"
        self.calibration.require_unchanged()
        if (
            sha256_file(lock) != self.plan_hash
            or json.loads(lock.read_bytes()) != self.batch
            or self.cfg.backend != self.batch["backend"]
            or sha256_file(Path(self.batch["settings"])) != self.batch["settings_sha256"]
        ):
            raise ValueError("采集计划或参数文件已变化，请重新生成列表")

    def announce(self):
        item = self.batch["order"][self.saved]
        self.events.put(f"第 {self.saved + 1}/{self.batch['count']} 抓 · {format_goals(item)} N")

    def record(self, item, **fields):
        folder = self.base / item["station"]
        folder.mkdir(exist_ok=False)
        write(
            folder / "result.json",
            {
                "batch": self.batch["batch"],
                "item": item,
                "plan_sha256": self.plan_hash,
                "ended_ns": time.perf_counter_ns(),
                **fields,
            },
        )

    def save_if_ready(self, row, trace):
        """Flush through the confirmed return before permitting another approach."""
        if row.get("grasp_stage") != "interval" or row["grasp_number"] <= self.saved:
            return False
        if row["phase"] != "POSITION_HOLD" or row["send_status"] != "submitted":
            raise RuntimeError(row.get("failure_reason") or "回开提交状态未知")
        ends = trace.checkpoint(row["tick_id"], row["force_sequence"])
        streams = {}
        for name, end in ends.items():
            start = self.offsets[name]
            with (trace.root / name).open("rb") as stream:
                stream.seek(start)
                digest = hashlib.sha256()
                while stream.tell() < end:
                    chunk = stream.read(min(end - stream.tell(), 1024 * 1024))
                    if not chunk:
                        raise OSError(f"{name} 未写完整")
                    digest.update(chunk)
            streams[name] = {"start": start, "end": end, "sha256": digest.hexdigest()}
        self.guard()
        trace.check_health()
        self.record(
            self.batch["order"][self.saved],
            status="complete",
            run_uid=trace.run_uid,
            streams=streams,
            returned_tick=row["tick_id"],
            returned_deg=row["q_measured_deg"],
        )
        self.offsets = ends
        self.saved += 1
        self.events.put(f"第 {self.saved} 抓已回开并保存")
        if self.saved == self.batch["count"]:
            return True
        self.calibration.require_unchanged()
        self.announce()
        self.sequence.ready_ns = time.perf_counter_ns() + round(self.batch["interval_s"] * NS)
        return False

    def collect(self, *, confirmed=False):
        if confirmed is not True:
            raise ValueError("请确认本批现场、承托、力区和回开行程")
        # Collect cold imports once before either transport starts. Automatic
        # collection stays enabled, and no timing budget changes during motion.
        gc.collect(2)
        self.verify()
        self.announce()
        try:
            run(self.cfg, live=self, gripper_sequence=self.sequence)
            self.guard()
            if (
                self.saved != self.batch["count"]
                or not self.resources_released
                or not shutdown_confirmed(self.shutdown, self.cfg.backend)
            ):
                disposition = (self.shutdown or {}).get("fault_disposition") or {}
                reason = disposition.get("error") or disposition.get("reason")
                raise RuntimeError(
                    f"采集结束或停机状态未确认：{reason}，提交状态 {disposition.get('status')}"
                )
        except BaseException as exc:
            self.stop.set()
            details = {
                "status": "failed",
                "reason": repr(exc),
                "stage": self.sequence.stage,
                "stop_requested": self.abort.is_set(),
                "shutdown": self.shutdown,
            }
            write(self.base / "failure.json", details)
            if self.saved < self.batch["count"]:
                item = self.batch["order"][self.saved]
                if not (self.base / item["station"]).exists():
                    self.record(item, **details)
            raise
