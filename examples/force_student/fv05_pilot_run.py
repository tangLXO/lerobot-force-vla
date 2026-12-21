"""Supervised FV05 batches. Preparation uses only files, recorded inputs and fake return fixtures.

A new local confirmation is read from the foreground UI after the schedule has been locked.
The supervisor never sends a motor command. Each real attempt uses fv05_field.single.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path

import torch
from filelock import FileLock
from fv04_bench import revision
from fv04_regrasp import exclusive, pin_sources, unchanged
from fv04_unload import rehearse_returns, verify_fixtures
from fv05_between import ContinuousTraining
from fv05_checkpoint import stage_start
from fv05_field import single
from fv05_owner import assemble
from fv05_publish import install_inputs, verified_batch
from fv05_train_v3 import SOURCE, pinned_inputs, train
from supervisor_pipe import supervisor_read

from lerobot.force_rl.fv05_bursts import MAX_DEG, nominal_ticks
from lerobot.force_rl.fv05_continuous import CONTINUOUS, GROUP, Program, first_grasp
from lerobot.force_rl.fv05_data import Exposure
from lerobot.force_rl.fv05_learning_v3 import Options
from lerobot.force_rl.fv05_pilot import PILOT, pilot_plan
from lerobot.force_rl.fv05_release import bound, read_json
from lerobot.force_rl.fv05_retest import F24_LOCK, pilot_opening
from lerobot.force_student.fv04_ds42 import DS_ID, SOURCE_IP
from lerobot.force_student.fv04_station import digest, opening_manifest, return_limits
from lerobot.force_student.fv05_cycle import VERSION
from lerobot.force_student.fv05_station import (
    FIXED,
    PURPOSE,
    batch_return_limits,
    check_scope,
    observed_preflight,
    planned,
    validate_lock,
)
from lerobot.force_student.pilot_data import sha256_file

TREES = Path.home() / ".codex/worktrees"
FV04 = TREES / "fv04-train-eval/lerobot-force-vla/outputs/fv04"
HISTORY = TREES / "fv05-sac-rwr/lerobot-force-vla/outputs/fv05"


def check_stop(site):
    if (site / "STOP").exists() or not site.is_dir():
        raise InterruptedError("停止信号已锁定，本批不会继续。")


def configs(settings):
    shared = {
        k: settings[k]
        for k in (
            "scope",
            "batch",
            "q_ratio",
            "actor_interval",
            "r_steps",
            "seed",
            "actor_lr",
            "q_lr",
            "match_n",
            "match_deg",
            "match_ms",
        )
    }
    route = Program(**settings["program"]).route
    return {route: asdict(Options(route=route, steady=settings[route + "_steady"], **shared))}


def write_schedule(site, order, *, program=None, first=1):
    """Export the registered rows for inspection. Execution only uses the locked plan."""
    probes = (
        ["探针次数", "逐次探针（相对本段计划起点，方向及每拍峰值 × 拍数）"]
        if first <= len(order) and "bursts" in order[first - 1]
        else ["探针时机", "方向"]
    )
    coverage_columns = []
    coverage = []
    if first <= len(order) and program is not None and program.bursts is not None:
        feedback = nominal_ticks(program.dwell_s)
        planned_ticks = sum(event["ticks"] for event in order[first - 1]["bursts"])
        coverage_columns = [
            "每抓累计附加角度上限 (°)",
            "计划累计附加角度 (°)",
            "计划探针拍数",
            "名义反馈拍数",
            "计划探针占比 (%)",
            "目标探针占比 (%)",
        ]
        coverage = [
            program.bursts.get("budget_deg", MAX_DEG),
            program.burst_total_deg(),
            planned_ticks,
            feedback,
            100 * planned_ticks / feedback,
            program.bursts.get("coverage_pct", ""),
        ]
    with (site / "schedule.csv").open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        angles = ["起始开位 (°)", "本抓回开目标 (°)"] if program is not None else []
        writer.writerow(
            [
                "抓次",
                "配对",
                "权重",
                "目标力 (N)",
                "各段时长 (s)",
                *probes,
                "抓后更新",
                *angles,
                *coverage_columns,
            ]
        )
        for row in order:
            n, slot, cycle = row["number"], row["plan"], row["cycle"]
            if n < first:
                continue
            g = row["target_N"]
            if "bursts" in row:
                events = [
                    f"{'主探针 ' if i == 0 else ''}第{e['stage'] + 1}段 +{e['offset_ms']} ms "
                    f"{'闭向 +' if e['sign'] == 1 else '开向 -'}{e['amplitude']}° × {e['ticks']}拍"
                    for i, e in enumerate(row["bursts"])
                ]
                details = [len(events), " | ".join(events)]
            else:
                timing = {
                    "build": "首触建力",
                    "step": "第 2 段换力",
                    "return_step": "末段换力",
                    "hold": "末段稳态",
                }[cycle["probe"]]
                details = [timing, "闭向" if slot["sign"] == "+" else "开向"]
            writer.writerow(
                [
                    n,
                    (n + 1) // 2,
                    slot["version"],
                    " → ".join(map(str, cycle.get("goals", [g, 5 - g, g]))),
                    " → ".join(map(str, cycle.get("dwell_s", [5, 5, 8]))),
                    *details,
                    (program.version_at(n) if program else f"{slot['method']}{n}") if n % GROUP == 0 else "",
                    *([program.start_at(n), program.return_at(n)] if angles else []),
                    *coverage,
                ]
            )


def _exposure(program, half_width):
    if program.bursts is None:
        return Exposure(half_width, 5, 650, 0.04, 0.85)
    exposure = program.exposure()
    if exposure.half_width != half_width:
        raise ValueError("探针幅度与各段的最大峰值不一致。")
    return exposure


def _check_schedule_space(site, order):
    """Count the formatted order in each batch.json plus the lock and two batch-level copies."""
    payload = json.dumps({"approved_order": order}, ensure_ascii=False, indent=2, allow_nan=False)
    required = len(payload.encode()) * (len(order) + 3)
    if required > shutil.disk_usage(site).free:
        raise ValueError(f"仅本批排程回执已需约 {required / 2**20:.1f} MiB，磁盘空间不足。")


def prepare(desktop, site, settings):
    """No device reads or grant. Legacy checkpoints can require deterministic offline reconstruction."""
    code = revision()
    unchanged(code)
    pin_sources(desktop, FV04)
    pilot_opening(HISTORY)
    pins = pinned_inputs(SOURCE)
    opts = configs(settings)
    program = Program(**settings["program"])
    exposure = _exposure(program, settings["half_width"])
    # A copy of the approved order accompanies every attempt. Reject obviously
    # impossible allocations before materializing a very large mistyped count.
    min_bytes = len(json.dumps(asdict(program.slot(1)), ensure_ascii=False).encode())
    if program.total**2 * min_bytes > shutil.disk_usage(site).free:
        raise ValueError("当前磁盘连本批排程回执也无法容纳，请检查总抓数和剩余空间。")
    slots = program.slots()
    conditions = (
        {}
        if program.random
        else {k: {"bottle": "B", "target_N": v, "program": VERSION} for k, v in (("X", 2.0), ("Y", 3.0))}
    )
    order = [planned(s, conditions, program=program) for s in slots]
    _check_schedule_space(site, order)
    check_stop(site)
    install_inputs(SOURCE / "inputs", site)
    continuation = {}
    first = preview_number = 1
    actor_path = site / "inputs/S0.pt"
    if settings.get("selection"):
        start = stage_start(
            desktop / "outputs/fv05_v3/field",
            site,
            settings["selection"],
            program,
            opts,
            check=lambda: check_stop(site),
        )
        continuation = {"continuation": start}
        first = first_grasp(continuation)
        # If all four original records survived but publication did not, finish the update
        # only after Start. Replay the actual parent during disconnected preparation.
        preview_number = min(first, start["through"] + GROUP)
        actor_path = site / "inputs/start.pt"
        check_stop(site)
    preview = order[preview_number - 1]
    if first > 1:
        source = desktop / "outputs/fv05_v3/field" / start["source"] / "lock.json"
        order[: first - 1] = read_json(bound(source, start["source_lock"]))["order"][: first - 1]
        _check_schedule_space(site, order)
    _, agent, _, _, info = assemble(
        desktop,
        FV04,
        site / "preview",
        slots[preview_number - 1],
        bottle="B",
        target=preview["target_N"],
        actor_path=actor_path,
        version=preview["plan"]["version"],
        template=exposure,
        evidence="physical",
        cycle=preview["cycle"],
        program=asdict(program),
    )
    lock = {
        **continuation,
        "code": code,
        "study": CONTINUOUS,
        "program": asdict(program),
        "purpose": PURPOSE,
        "mode": FIXED,
        "physical": False,
        "history": HISTORY.resolve().as_posix(),
        "conditions": conditions,
        "order": order,
        "schedule": digest([row["plan"] for row in order]),
        "configs": opts,
        "template": asdict(exposure),
        "return_limits": batch_return_limits(program, settings.get("return_motion")),
        **({"return_motion": settings["return_motion"]} if "return_motion" in settings else {}),
        "first_position": return_limits(program.start_at(min(first, program.total))),
        "teacher": list(SOURCE_IP),
        "s0": DS_ID["sha256"],
        "retention": pins["inputs/retention.npz"],
        "settings_sha256": info["settings_sha256"],
        "calibration_sha256": info["calibration_sha256"],
        "safety": digest(info["safety"]),
    }
    validate_lock(lock)
    previous = read_json(bound(HISTORY / "F24-01/lock.json", F24_LOCK))
    if any(lock[k] != previous[k] for k in ("safety", "settings_sha256", "calibration_sha256", "retention")):
        raise ValueError("当前配置与原 B 瓶工位不一致")
    exclusive(site / "lock.json", lock)
    write_schedule(site, order, program=program, first=first)
    exclusive(site / "preview.json", observed_preflight(site / preview["station"], agent, info))
    check_stop(site)
    print("历史输入回放通过。正在用模拟设备检查本批回开行程…", flush=True)
    rehearse_returns(desktop, FV04, site)
    check_stop(site)
    return lock


def authorization(site, lock, decision, challenge):
    """Bind the live UI action to the exact displayed schedule, operator and independent return."""
    continuous = lock["study"] == CONTINUOUS
    first = first_grasp(lock)
    if "continuation" in lock and decision.get("start_sha256") != lock["continuation"]["sha256"]:
        raise ValueError("现场确认的起始权重已变化")
    randomized = continuous and lock["program"].get("random") is not None
    bursts = continuous and lock["program"].get("bursts") is not None
    if "first_position" in lock and decision.get("first_position") is not True:
        raise ValueError("首抓自动定位未确认，请关闭旧现场窗口，重新打开并核对起始开位。")
    travel = lock["return_limits"]["max_travel_deg"]
    if continuous and decision.get("return_stroke_deg", 26.0) != travel:
        raise ValueError("回开行程与确认不符，请重新打开现场训练窗口。")
    if decision.get("return_motion") != lock.get("return_motion"):
        raise ValueError("回开行程或超时与准备时不一致，请重新准备。")
    if (
        decision.get("action") != "start"
        or decision.get("challenge") != challenge
        or decision.get("lock") != sha256_file(site / "lock.json")
        or lock["study"] not in (PILOT, CONTINUOUS)
        or decision.get("study") != lock["study"]
        or decision.get("version_switch", False) is not continuous
        or (randomized and decision.get("range_confirmed") is not True)
        or (bursts and decision.get("bursts_confirmed") is not True)
        or read_json(site / "lock.json") != lock
        or not isinstance(decision.get("operator"), str)
        or not decision["operator"].strip()
        or not isinstance(decision.get("history"), str)
        or not decision["history"].strip()
        or any(decision.get(k) is not True for k in ("ready", "supervised", "return", "training"))
        or not 0 <= time.perf_counter_ns() - decision["when"] < 30_000_000_000
    ):
        raise ValueError("缺少与当前批次一致的现场启动或独立回开许可")
    check_stop(site)
    batch = uuid.uuid4().hex
    name = "原瓶 B"
    session = uuid.uuid4().hex
    fixed = uuid.uuid4().hex
    grant = {
        "study": lock["study"],
        **({"program": lock["program"]} if continuous else {}),
        "purpose": PURPOSE,
        "mode": FIXED,
        "code": lock["code"],
        "path": site.resolve().as_posix(),
        "authority_id": batch,
        "session": session,
        "lock": decision["lock"],
        "opening_rehearsal": verify_fixtures(site),
        "approved_order": lock["order"][first - 1 :],
        "approved_configs": digest(lock["configs"]),
        "approved_exposure": lock["template"],
        "first": first,
        "through": len(lock["order"]),
        "unit_id": name,
        "units": {"B": [name]},
        "fixed_placement": fixed,
        "independent_reposition": False,
        "authorization_source": "现场面板 " + decision["operator"],
        "opening_authorization": "本批每次正常结束后独立受监控回开",
        "prior_unloaded": decision["ready"],
        "site_ready": decision["ready"],
        "independent_support": decision["ready"],
        "stationary_arm": decision["ready"],
        "hands_clear": decision["supervised"],
        "stop_ready": decision["supervised"],
        "attended_fixed_authorized": decision["supervised"],
        "separate_return": decision["return"],
        **({"return_stroke_deg": travel} if continuous else {}),
        **({"return_motion": lock["return_motion"]} if "return_motion" in lock else {}),
        **({"first_position": lock["first_position"]} if "first_position" in lock else {}),
        "training": decision["training"],
        "exploration": decision["training"],
        "version_switch": continuous,
        **({"range_confirmed": True} if randomized else {}),
        **({"bursts_confirmed": True} if bursts else {}),
    }
    placements = [
        {
            "number": item["number"],
            "session": session,
            "unit_id": name,
            "bottle": "B",
            "target_N": item["target_N"],
            "grasp_point": "B opposing broad faces",
            "placement_id": fixed,
            "repositioned": False,
            "load_history": decision["history"] + f"；本次启动后此前 {item['number'] - first} 抓。",
        }
        for item in grant["approved_order"]
    ]
    if placements:
        check_scope(site, grant, lock, first)
    return grant, placements


def train_completed(site, lock, route):
    """Use only this route's four verified, closed and unloaded records."""
    slots = [s for s in pilot_plan() if s.learn == route]
    check_stop(site)
    bound(site / "inputs/S0.pt", lock["s0"])
    bound(site / "inputs/retention.npz", lock["retention"])
    eps, missing, sources = verified_batch(site, slots, "physical")
    if (
        missing
        or len(eps) != 4
        or any(e.parent != lock["s0"] or e.version != 0 or e.end_reason != "timed" for e in eps)
    ):
        raise ValueError("抓取、回开或父权重回执不完整")
    report = train(
        site / "inputs",
        site / "training" / route,
        Options(**lock["configs"][route]),
        eps,
        stop=lambda: (site / "STOP").exists(),
    )
    return {"sources": sources, "report": report}


def run_batch(desktop, site, lock, grant, placements, abort):
    """Run one authorized plan. The archived eight-position pilot stays S0-only."""
    if placements:
        check_scope(site, grant, lock, grant.get("first", 1))
    if lock["study"] == CONTINUOUS:
        return run_continuous(desktop, site, lock, grant, placements, abort)
    if len(placements) != 8 or lock["study"] != PILOT:
        raise ValueError("错误的现场排程")
    exclusive(site / "batch-001.json", {"grant": grant, "placements": placements})
    reports = {}
    for slot, p in zip(pilot_plan(), placements, strict=True):
        check_stop(site)
        n = slot.number
        print(
            f"第 {n}/8 抓  {slot.learn} 路  {p['target_N']:g} N 起始  {slot.sign}  正在核对实际开位与失能状态",
            flush=True,
        )
        single(desktop, FV04, site, lock, grant, slot, p, abort=abort)
        d = site / f"F{n:03}"
        record = read_json(d / "record.json")
        if (
            record["opening"] != opening_manifest(d)
            or record["reason"] != "timed"
            or record["slot"] != asdict(slot)
            or record["evidence"] != "physical"
        ):
            raise RuntimeError("未核实本抓结束和独立卸载，已停止。")
        check_stop(site)
        print(f"已完成 {n}/8 抓，已核实独立回开与空载。", flush=True)
        if n == max(s.number for s in pilot_plan() if s.learn == slot.learn):
            print(f"{slot.learn} 路 4 抓就绪，开始抓间训练。", flush=True)
            reports[slot.learn] = train_completed(site, lock, slot.learn)
    check_stop(site)
    exclusive(
        site / "summary.json",
        {
            "study": PILOT,
            "unloaded": 8,
            "runs": reports,
            "deployed": False,
            "records": [sha256_file(site / f"F{i:03}/record.json") for i in range(1, 9)],
        },
    )
    print("8 抓已完成，候选模型未部署。", flush=True)


def _burst_progress(planned_events, audit):
    events = audit["bursts"]
    if len(events) != len(planned_events) or any(
        any(actual.get(key) != value for key, value in plan.items())
        or type(actual.get("triggered")) is not bool
        or type(actual.get("complete")) is not bool
        or (actual["complete"] and not actual["triggered"])
        for actual, plan in zip(events, planned_events, strict=True)
    ):
        raise ValueError("多探针回执与计划不符，停止本批。")
    triggered = sum(e["triggered"] for e in events)
    completed = sum(e["complete"] for e in events)
    return f"探针计划 {len(events)} 次，已触发 {triggered} 次，已完整提交 {completed} 次。"


def _coverage_progress(coverage):
    def ratio(ticks, total, pct):
        return "无有效数据" if pct is None else f"{ticks}/{total} 拍（{pct:.2f}%）"

    planned = ratio(coverage["planned_ticks"], coverage["planned_feedback_ticks"], coverage["planned_pct"])
    feedback = coverage["feedback_ticks"]
    submitted = ratio(coverage["submitted_ticks"], feedback, coverage["submitted_pct"])
    attributed = ratio(coverage["attributed_ticks"], feedback, coverage["attributed_pct"])
    return f"接触后探针占比，计划 {planned}，实际提交 {submitted}，可归因 {attributed}。"


def run_continuous(desktop, site, lock, grant, placements, abort):
    """Update only after four independently verified returns. The next group uses that exact actor."""
    program = Program(**lock["program"])
    first = first_grasp(lock)
    if len(placements) != program.total - first + 1 or [p["number"] for p in placements] != list(
        range(first, program.total + 1)
    ):
        raise ValueError("排程与现场许可不一致")
    exclusive(site / "batch-001.json", {"grant": grant, "placements": placements})
    session = ContinuousTraining(site, lock, abort, evidence="physical")
    records = list(lock.get("continuation", {}).get("records", []))
    coverage = []
    if first > 1:
        print(f"已恢复 {first - 1} 抓，策略 {session.last_release}，原批次保持不变。", flush=True)
    if first > 1 and len(session.pending) == GROUP:
        print("上一组四抓已回开，先完成未发布的更新。", flush=True)
        session.update()
    for n, p in enumerate(placements, first):
        slot = program.slot(n)
        session.require_running()
        initial = p["target_N"]
        goals = program.cycle(n).goals if program.random is not None else [initial, 5 - initial, initial]
        description = "→".join(str(v) for v in goals)
        events = lock["order"][n - 1].get("bursts")
        probes = f"计划 {len(events)} 次探针，主探针 {slot.sign}" if events else f"探针 {slot.sign}"
        print(
            f"第 {n}/{program.total} 抓　{slot.version}　{description} N　{probes}　"
            f"起始 {program.start_at(n):g}°，回开 {program.return_at(n):g}°　正在核对开位和失能状态",
            flush=True,
        )
        single(desktop, FV04, site, lock, grant, slot, p, abort=abort, expected_parent=session.learner.parent)
        d = site / f"F{n:03}"
        record = read_json(d / "record.json")
        if (
            record["opening"] != opening_manifest(d)
            or record["reason"] != "timed"
            or record["slot"] != asdict(slot)
            or record["evidence"] != "physical"
            or read_json(d / "batch.json") != grant
        ):
            raise RuntimeError("本抓的完成、授权或卸载回执不匹配，停止本批。")
        audit = session.accept(slot, record)
        progress = _burst_progress(events, audit) if events else ""
        if events:
            progress += _coverage_progress(audit["probe_coverage"])
            coverage.append({"number": n, **audit["probe_coverage"]})
        records.append(sha256_file(d / "record.json"))
        print(
            f"已完成 {n}/{program.total} 抓　使用 {slot.version}，已核实独立回开与空载。{progress}",
            flush=True,
        )
        if n % GROUP == 0:
            session.update()
    session.require_running()
    summary = {**session.summary(), "records": records, "unloaded": len(records)}
    if coverage:
        summary["probe_coverage"] = coverage
    exclusive(site / "summary.json", summary)
    print(
        f"{program.total} 抓全部完成。本次更新 {len(session.updates)} 次，最后使用 {program.slot(program.total).version}。",
        flush=True,
    )


def read_command():
    """Read one line without buffering a subsequent stop command."""
    data = bytearray()
    while len(data) < 16384:
        b = supervisor_read(1)
        if not b:
            return b""
        if b == b"\n":
            return bytes(data)
        data.extend(b)
    raise ValueError("Invalid command")


def guard_pipe(site, abort):
    """Latch on a command, verified disconnection or read error, even if logging fails."""
    reason = "channel_error"
    detail = None
    try:
        reason = "stop_command" if supervisor_read(1) else "channel_closed"
    except OSError as exc:
        detail = repr(exc)
    finally:
        abort.set()
        (site / "STOP").touch(exist_ok=True)
        exclusive(
            site / "stop-source.json", {"reason": reason, "when": time.perf_counter_ns(), "error": detail}
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--desktop", type=Path, required=True)
    p.add_argument("--site", type=Path, required=True)
    p.add_argument("--settings", required=True)
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    desktop, site = args.desktop.resolve(), args.site.resolve()
    torch.set_num_threads(1)
    sys.setswitchinterval(0.003)
    site.mkdir(parents=True, exist_ok=False)
    with FileLock(str(desktop / "outputs/fv05_v3_station.lock"), timeout=0):
        try:
            print("无设备准备中，核对源代码、工位、所选起始权重和实录。", flush=True)
            lock = prepare(desktop, site, json.loads(args.settings))
            if args.prepare_only:
                print("无设备检查完成，未授权。", flush=True)
                return
            challenge = uuid.uuid4().hex
            print("READY", challenge, sha256_file(site / "lock.json"), flush=True)
            raw = read_command()
            if not raw or raw.strip() in (b"STOP", b"CLOSE"):
                print("已取消，本批未接入设备。", flush=True)
                return
            decision = json.loads(raw)
            abort = threading.Event()
            threading.Thread(target=guard_pipe, args=(site, abort), daemon=True).start()
            grant, placements = authorization(site, lock, decision, challenge)
            exclusive(site / "local-click.json", decision)
            exclusive(site / "grant.json", grant)
            run_batch(desktop, site, lock, grant, placements, abort)
        except BaseException as exc:
            (site / "STOP").touch(exist_ok=True)
            exclusive(
                site / "fault.json",
                {
                    "when": time.perf_counter_ns(),
                    "error": repr(exc),
                    "grant_created": (site / "grant.json").exists(),
                },
            )
            raise


if __name__ == "__main__":
    main()
