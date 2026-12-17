"""FV05 offline preparation and separately authorized supervised physical batches.

Preparing never connects to a transport or creates an authorization. Each independently placed
specimen needs local hands-clear confirmation. A score-only miss remains in the ledger. A stop,
incomplete evidence, unknown write or failed unload ends the batch without retry or auto-recovery.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
from fv04_approach import StopChannel, inspect_open
from fv04_bench import revision
from fv04_regrasp import (
    approval_for,
    exclusive,
    local_read,
    operator_record,
    pin_sources,
    stop_pending,
    unchanged,
    verify_operator,
)
from fv04_supported import session
from fv04_unload import (
    config as position_config,
    local_return_request,
    outward_once,
    rehearse_returns,
    run_motion,
    verify_fixtures,
)
from fv05_loop import record, train_after
from fv05_owner import assemble, rehearsal, verify
from fv05_publish import install_inputs
from fv05_sources import interrupted_hold

from lerobot.force_rl.fv05_continuous import CONTINUOUS, RandomCycle
from lerobot.force_rl.fv05_data import Exposure
from lerobot.force_rl.fv05_learning import Config
from lerobot.force_rl.fv05_pilot import PILOT
from lerobot.force_rl.fv05_plan import plan
from lerobot.force_rl.fv05_release import bound, read_json
from lerobot.force_rl.fv05_retest import RETEST, prior_opening, schedule, select_actor
from lerobot.force_student.fv04_ds42 import DS_ID, SOURCE_IP
from lerobot.force_student.fv04_station import RETURN_LIMITS, check_return_read, digest, opening_manifest
from lerobot.force_student.fv05_station import (
    FIXED,
    OBSERVED_OPEN,
    PROFILE,
    PURPOSE,
    check_scope,
    first_position_plan,
    observed_preflight,
    planned,
    recovered_first,
    validate_lock,
    verify_first_position,
    verify_placement,
)
from lerobot.force_student.pilot_data import sha256_file


def prepare(desktop, root, data, site, proposal):
    """One offline lock with no grant. Only the declared conditions are resolvable."""
    if not 1 <= proposal["through"] <= 336:
        raise ValueError("Invalid protocol prefix")
    unchanged(revision())
    pin_sources(desktop, root)
    site.mkdir(parents=True, exist_ok=False)
    install_inputs(data, site)
    order = [planned(s, proposal["conditions"]) for s in plan()[: proposal["through"]]]
    first = order[0]
    _, _, _, _, info = assemble(
        desktop,
        root,
        site / "preview",
        plan()[0],
        bottle=first["slot"],
        target=first["target_N"],
        actor_path=site / "inputs/S0.pt",
        version="S0",
        template=None,
        evidence="mock",
        cycle=first.get("cycle"),
    )
    lock = {
        "purpose": PURPOSE,
        "mode": proposal.get("mode", "attended_reposition"),
        "code": revision(),
        "physical": False,
        "schedule": digest([asdict(s) for s in plan()]),
        "order": order,
        "conditions": proposal["conditions"],
        "template": asdict(Exposure(**proposal["template"])),
        "configs": {k: asdict(Config(**proposal["configs"][k])) for k in ("A", "R")},
        "s0": DS_ID["sha256"],
        "teacher": list(SOURCE_IP),
        "return_limits": RETURN_LIMITS,
        "safety": digest(info["safety"]),
        "settings_sha256": info["settings_sha256"],
        "calibration_sha256": info["calibration_sha256"],
        "retention": sha256_file(site / "inputs/retention.npz"),
        "confirmation": proposal.get("confirmation"),
    }
    validate_lock(lock)
    exclusive(site / "lock.json", lock)
    rehearse_returns(desktop, root, site)
    template = {
        "purpose": PURPOSE,
        "mode": lock["mode"],
        "path": site.resolve().as_posix(),
        "code": lock["code"],
        "lock": sha256_file(site / "lock.json"),
        "opening_rehearsal": verify_fixtures(site),
        "first": None,
        "through": None,
        "approved_order": [],
        "approved_configs": None,
        "approved_exposure": None,
        "session": "",
        "units": {},
        "confirmation_units": {},
        "authority_id": "",
        "authorization_source": "",
        "opening_authorization": "",
        "prior_unloaded": None,
        "site_ready": None,
        "independent_support": None,
        "stationary_arm": None,
        "hands_clear": None,
        "stop_ready": None,
        "version_switch": None,
        "exploration": None,
        "separate_return": None,
    }
    exclusive(site / "grant.template.json", template)
    print("Offline preparation only. No authority.", sha256_file(site / "lock.json"))


def checkpoint(site, through, code):
    """Automatic 32/48 review. Never treat a force miss as an absent attempt."""
    evidence = []
    totals = {"offered": through, "complete": 0, "passed": 0, "unloaded": 0, "submissions": 0, "versions": {}}
    lock = read_json(site / "lock.json")
    for slot in schedule(lock)[:through]:
        d = site / f"F{slot.number:03}"
        entry = read_json(d / "record.json")
        a = read_json(bound(d / "audit.json", entry["audit"]))
        recovered = (
            slot.number == 1
            and entry.get("reason") == "decision_expired"
            and recovered_first(site) == OBSERVED_OPEN
        )
        if (
            entry["evidence"] != "physical"
            or entry["slot"] != asdict(slot)
            or entry["opening"] != opening_manifest(d)
            or (not a["complete"] and not recovered)
            or a["intervention"]
            or (a["actual_end"] != "timed" and not recovered)
            or a["unloaded"] is not True
        ):
            raise ValueError("Incomplete review")
        path, version = select_actor(site, lock, slot)
        if version != a["version"] or (path and sha256_file(path) != a["parent"]):
            raise ValueError("Actual deployment changed")
        folder = (Path(entry["original_station"]) if "original_station" in entry else d) / "physical-01"
        for name, sha in (
            ("execution.json", a["sha256"]),
            ("trace/control.jsonl", a["control_sha256"]),
            ("trace/raw_force.jsonl", a["raw_sha256"]),
        ):
            bound(folder / name, sha)
        evidence.append(sha256_file(d / "record.json"))
        totals["complete"] += int(a["complete"])
        totals["passed"] += int(a["passed"])
        totals["unloaded"] += 1
        totals["submissions"] += a["accepted"]
        totals["versions"][version] = totals["versions"].get(version, 0) + 1
    exclusive(
        site / f"review-{through}.json",
        {"through": through, "records": evidence, "code": code, "totals": totals},
    )


def placement_confirm(site, item, grant, placement):
    """Require contemporary local readiness after the isolated rehearsal, never a chat-per-grasp gate."""
    verify_placement(site, item, grant, placement)
    if grant["mode"] == FIXED:
        return {
            **operator_record(site, item),
            "decision": FIXED,
            "placement": placement,
            "scope": digest(grant),
            "batch": grant["authority_id"],
        }
    if not sys.stdin.isatty():
        raise ValueError("Local operator console required")
    print(
        f"第 {item['number']} 位，{item['slot']} 瓶 {item['target_N']} N，样件 {placement['unit_id']}。"
        f"本批停止文件为 {site / 'STOP'}。现场急停始终可用。",
        flush=True,
    )
    if input("确认已独立重摆、承托可靠、双手离开、急停就绪。按回车启动，其他输入停止。"):
        raise RuntimeError("Operator stop")
    return {**operator_record(site, item), "placement": placement}


def verify_start(clicked, item, site, grant):
    if grant["mode"] != FIXED:
        verify_operator(clicked, item, site)
        return
    if (
        clicked["decision"] != FIXED
        or clicked["item"] != item
        or clicked["site"] != site.resolve().as_posix()
        or clicked["scope"] != digest(grant)
        or clicked["batch"] != grant["authority_id"]
        or not 0 <= time.perf_counter_ns() - clicked["when"] < 30_000_000_000
    ):
        raise ValueError("Expired or mismatched fixed placement start")


def notify(stage, message):
    print(stage, message, flush=True)


class SupervisedStop(StopChannel):
    """Latch operator disconnection even if writing the STOP file failed."""

    def __init__(self, site, d, abort):
        super().__init__(d / "STOP", batch_stop=site / "STOP")
        self.abort = abort

    def check_site_stop(self):
        if self.abort is not None and self.abort.is_set():
            self.request_local_stop("operator_channel_lost")
        return super().check_site_stop()


def return_channel(site, d, live, closed):
    if (
        live.observed_stop_ns is not None
        or closed["operator_stop"]
        or not closed["reviewed"]
        or not closed["disabled"]
        or not closed["resources_released"]
        or not closed["closed"]
    ):
        raise RuntimeError("External stop or unverified handoff")
    channel = SupervisedStop(site, d, getattr(live, "abort", None))
    stop_pending(site, d, channel)
    return channel


def _fixed_condition(item, cycle):
    """Describe the realized target schedule separately from its pair identifier."""
    start = f"-open{float(item['start_deg'])}deg" if "start_deg" in item else ""
    if isinstance(cycle, RandomCycle):
        steps = "-".join(
            f"{goal}N_{duration}s" for goal, duration in zip(cycle.goals, cycle.dwell_s, strict=True)
        )
        return f"{item['slot']}-fixed-{steps}" + start
    return f"{item['slot']}-{item['target_N']:g}N-fixed" + ("-5-5-8" if cycle else "") + start


def position_first(desktop, root, probe, d, grant, info, abort):
    """Execute the first-grasp positioning once, using its own stop channel and no training samples."""
    site = d.parent
    live = SupervisedStop(site, d, abort)
    stop_pending(site, d, live)
    dest = d / "initial-01"
    dest.mkdir(exist_ok=False)
    limits = grant["first_position"]
    goal = limits["goal_deg"]
    path = d / "open-passive.json"
    original, state = local_read(probe, desktop, dest / "before.json")
    stop_pending(site, d, live)
    move = first_position_plan(original, info["settings_sha256"], info["safety"], limits)
    if inspect_open(original, info):
        raise ValueError("首抓定位前无法确认空载、开位或失能")
    receipt = {"scope": digest(grant), "before": sha256_file(dest / "before.json"), "moved": move is not None}
    if move is None:
        notify("initial", f"首抓已在设定开位 {goal:g}° ±1° 内，跳过定位。")
        pre = original
        exclusive(path, original)
    else:
        cfg, planned_move, profile = position_config(
            desktop, root, dest, move.measured_deg, physical=True, goal_deg=goal, first=True
        )
        if planned_move != move:
            raise ValueError("首抓定位与本批设定不一致")
        exclusive(dest / "profile.json", profile)
        exclusive(
            dest / "bound.json",
            {
                "before": receipt["before"],
                "approval": sha256_file(d / "approval.json"),
                "profile": sha256_file(dest / "profile.json"),
            },
        )
        unchanged(grant["code"])
        stop_pending(site, d, live)
        direction = "张开" if move.direction == -1 else "收拢"
        notify("initial", f"首抓自动定位，空载{direction} {move.measured_deg:.2f}° → {goal:g}°")
        motion = run_motion(cfg, move, live, dest)
        shutdown = motion.get("shutdown") or {}
        if not motion["released"] or not shutdown.get("transport_closed"):
            raise RuntimeError("首抓定位后资源关闭未确认，请现场核实。")
        if not motion["valid"] or live.observed_stop_ns is not None:
            reason = (
                motion.get("error")
                or motion.get("audit_error")
                or motion.get("faults")
                or motion.get("interruption")
            )
            raise RuntimeError(f"首抓定位中止，未开始抓取。{reason}")
        # A successful position ends its own Owner session. Never clear its stop event.
        handoff = SupervisedStop(site, d, abort)
        stop_pending(site, d, handoff)
        notify("initial", "定位结束，独立核对实际角度、双指空载和七轴失能。")
        pre, state = local_read(probe, desktop, path)
        stop_pending(site, d, handoff)
        receipt.update(
            owner=sha256_file(dest / "owner-claimed.json"), motion=sha256_file(dest / "return.json")
        )
    check_return_read(pre, info["settings_sha256"], ending=True, goal_deg=goal)
    receipt["after"] = sha256_file(path)
    exclusive(dest / "closed.json", receipt)
    verify_first_position(d, grant, info, pre)
    notify("initial", f"首抓起点核实通过，实测 {state['gripper_last_deg']:.2f}°，继续抓取。")
    return pre, state


def single(desktop, root, site, lock, grant, slot, placement, *, abort=None, expected_parent=None):
    """Execute one fresh granted slot and its separately authorized monitored return."""
    start = time.monotonic()
    n = slot.number
    item = check_scope(site, grant, lock, n)
    if lock.get("study") in (PILOT, CONTINUOUS) and (abort is None or abort.is_set()):
        raise ValueError("A connected pilot supervisor is required")
    unchanged(lock["code"])
    probe, _ = pin_sources(desktop, root)
    d = site / item["station"]
    d.mkdir(exist_ok=False)
    exclusive(d / "batch.json", grant)
    physical = d / "physical-01"
    path, version = select_actor(site, lock, slot)
    envelope = Exposure(**lock["template"]) if slot.learn else None
    parts = assemble(
        desktop,
        root,
        physical,
        slot,
        bottle=item["slot"],
        target=item["target_N"],
        actor_path=path,
        version=version,
        template=envelope,
        evidence="physical",
        cycle=item.get("cycle"),
        **({"program": lock["program"]} if lock.get("study") == CONTINUOUS else {}),
    )
    cfg, agent, w, g, info = parts
    if lock.get("study") == CONTINUOUS and (
        version != slot.version or agent.identity["sha256"] != expected_parent
    ):
        raise ValueError("抓前权重与当前训练进程不一致，未接入设备。")
    if (
        info["revision"] != lock["code"]
        or digest(info["safety"]) != lock["safety"]
        or info["settings_sha256"] != lock["settings_sha256"]
        or info["calibration_sha256"] != lock["calibration_sha256"]
    ):
        raise ValueError("Changed physical profile")
    if grant.get("recovered") == OBSERVED_OPEN or lock.get("study") in (RETEST, PILOT, CONTINUOUS):
        proof = d / "recorded-inputs.json"
        exclusive(proof, observed_preflight(d, agent, info))
        evidence_key = "observed"
        fixture_name = proof.name
    else:
        mock = d / "isolated-mock"
        fixture = rehearsal(mock, parts)
        replay, _ = verify(mock, parts, physical=False)
        if not fixture["window_pass"] or not replay["complete"]:
            raise RuntimeError("Failed isolated rehearsal before any transport")
        proof = mock / "execution.json"
        evidence_key = "mock"
        fixture_name = mock.name
    live = SupervisedStop(site, d, abort)
    clicked = placement_confirm(site, item, grant, placement)
    verify_start(clicked, item, site, grant)
    exclusive(d / "local-ready.json", clicked)
    approval = approval_for(grant, info, item, clicked, d, fixture_name)
    approval.update(
        profile=PROFILE, batch_sha256=sha256_file(d / "batch.json"), grasp_point=placement["grasp_point"]
    )
    exclusive(d / "approval.json", approval)
    stop_pending(site, d, live)
    unchanged(lock["code"])
    check_scope(site, grant, lock, n)
    gc.collect(2)
    if n == grant["first"] and lock.get("study") == CONTINUOUS and "first_position" in lock:
        pre, before = position_first(desktop, root, probe, d, grant, info, abort)
    else:
        pre, before = local_read(probe, desktop, d / "open-passive.json")
    check_return_read(pre, info["settings_sha256"], ending=True, goal_deg=item.get("start_deg"))
    if inspect_open(pre, info):
        raise ValueError("Unverified independent starting pose, force or disabled axes")
    verify_start(clicked, item, site, grant)
    stop_pending(site, d, live)
    physical.mkdir(exist_ok=False)
    exclusive(physical / "preflight.json", info)
    exclusive(
        d / "physical-consumed.json",
        {
            "approval": sha256_file(d / "approval.json"),
            "authority_id": clicked["id"],
            "passive": sha256_file(d / "open-passive.json"),
            evidence_key: sha256_file(proof),
            "contract": sha256_file(physical / "preflight.json"),
            "target": w.target_n,
            "session": physical.name,
            "purpose": PURPOSE,
        },
    )
    stop_pending(site, d, live)
    try:
        run = session(cfg, agent, w, g, info, physical=True, live=live)
    finally:
        if not getattr(live, "resources_released", False) or not (live.shutdown or {}).get(
            "transport_closed"
        ):
            raise RuntimeError("Stop at the site. Transport closure unconfirmed.")
        _, after = local_read(probe, desktop, d / "post-stop.json")
    disposition = (run.get("shutdown") or {}).get("fault_disposition") or {}
    disabled = bool(disposition.get("disabled_feedback_observed") and after["observed_seven_disabled"])
    safe = disabled and after["transport_released"] and live.resources_released
    stopped = live.observed_stop_ns is not None or (d / "STOP").exists() or (site / "STOP").exists()
    reviewed = bool(
        safe
        and not stopped
        and run["window_pass"]
        and run.get("last_fault")
        and all(
            r in ("fv04_supported_window_end", "RuntimeError('fv04_supported_window_end')")
            for r in run["last_fault"]
        )
        and not run.get("failure")
        and not run.get("trace_error")
        and not disposition.get("error")
        and not run["score"]["within_window_fault"]
        and run["validation"]["valid"]
        and not run["score"]["evidence_errors"]
        and not run["score"]["intervention"]
        and run["score"]["accepted"] > 0
    )
    closed = {
        "item": item,
        "version": run["code"],
        "closed": safe,
        "disabled": disabled,
        "reviewed": False,
        "before_deg": before["gripper_last_deg"],
        "after_deg": after["gripper_last_deg"],
        "after_N": after["mean_N"],
        "post": sha256_file(d / "post-stop.json"),
        "receipt": sha256_file(physical / "execution.json"),
        "resources_released": live.resources_released,
        "window": run["window_pass"],
        "force": run["force_pass"],
        "operator_stop": stopped,
        "batch_sha256": digest(grant),
    }
    try:
        a, episode = verify(physical, parts, physical=True)
        closed["reviewed"] = reviewed and a["complete"] and a["actual_end"] == "timed"
    finally:
        exclusive(d / "closed.json", closed)
    if not closed["reviewed"]:
        exclusive(d / "interrupted.json", a)
        raise RuntimeError(interrupted_hold(n, closed, run["score"]))
    # The timed hold sets the runtime stop event even on success. Retain all external
    # stop evidence and give the distinct outward Owner a fresh, single-use channel.
    channel = return_channel(site, d, live, closed)
    request = local_return_request(site, item, grant)
    request["trigger"] = "fv05_batch_return"
    outward_once(desktop, root, site, d, closed, request, notify, channel)
    opened = opening_manifest(d)
    a["unloaded"] = True
    if grant["mode"] == FIXED:
        # X and Y are scheduling positions here. Do not call them independent physical conditions.
        a["plan_condition"] = a["condition"]
        a["condition"] = _fixed_condition(item, g.cycle)
        if episode is not None:
            episode = replace(episode, condition=a["condition"])
    record(
        d,
        slot,
        "physical",
        a,
        episode,
        placement=placement,
        opening=opened,
        minutes=(time.monotonic() - start) / 60,
    )
    print(n, version, a["passed"], a["score_ms"], flush=True)


def attended(desktop, root, site, grant, placements):
    """Explicitly scoped batch only. Never clear a stop or silently replace a missing slot."""
    lock = read_json(site / "lock.json")
    first = grant["first"]
    if lock.get("study") in (PILOT, CONTINUOUS):
        raise ValueError("The v3a study requires its own paired training entry")
    check_scope(site, grant, lock, first)
    bound(site / "inputs/retention.npz", lock["retention"])
    retest = lock.get("study") == RETEST
    if retest:
        prior_opening(site)
    elif grant.get("recovered") == OBSERVED_OPEN:
        recovered_first(site)
    else:
        verify_fixtures(site)
    if (
        (grant["mode"] != FIXED and not sys.stdin.isatty())
        or len(placements) != grant["through"] - first + 1
        or [p["number"] for p in placements] != list(range(first, grant["through"] + 1))
    ):
        raise ValueError("Missing operator or mismatched placements")
    configs = {k: Config(**v) for k, v in lock["configs"].items()}
    exclusive(site / f"batch-{first:03}.json", {"grant": grant, "placements": placements})
    for p in placements:
        slot = schedule(lock)[p["number"] - 1]
        try:
            single(desktop, root, site, lock, grant, slot, p)
            if not retest:
                train_after(site, slot.number, configs, "physical")
            if slot.position in (32, 48) or (retest and slot.number == 24):
                checkpoint(site, slot.number, lock["code"])
        except BaseException as exc:
            (site / "STOP").touch(exist_ok=True)
            exclusive(
                site / "fault.json",
                {"number": slot.number, "error": repr(exc), "when": time.perf_counter_ns()},
            )
            raise


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--desktop", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--site", type=Path, required=True)
    sub = parser.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--data", type=Path, required=True)
    prep.add_argument("--proposal", type=Path, required=True)
    live_cmd = sub.add_parser("attended")
    live_cmd.add_argument("--grant", type=Path, required=True)
    live_cmd.add_argument("--placements", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.desktop, args.root, args.data, args.site, read_json(args.proposal))
    else:
        attended(args.desktop, args.root, args.site, read_json(args.grant), read_json(args.placements))
