"""Attended hardware verification for the single registered FV05 v3b candidate.

No actuation from the command line. The foreground panel supplies one fresh placement
confirmation and supervised normal return per independent attempt.
"""

from __future__ import annotations

import argparse
import gc
import shutil
import uuid
from pathlib import Path

import torch
from fv04_approach import inspect_open
from fv04_bench import revision
from fv04_regrasp import (
    approval_for,
    exclusive,
    local_read,
    operator_record,
    pin_sources,
    report_unload,
    stop_pending,
    unchanged,
    verify_operator,
)
from fv04_supported import session
from fv04_unload import local_return_request, outward_once, rehearse_returns, review_opening, verify_fixtures
from fv05_clock import clock_rehearsal
from fv05_v3b_field import assemble_screen, check_control, measures, schedule

from lerobot.force_rl.fv05_v3b.common import STUDY, bound, original, paths, read, save, sha, table
from lerobot.force_student.fv04_station import check_return_read, digest, opening_manifest, read_bound
from lerobot.force_student.fv05_screen import (
    CALIBRATION,
    LIMITS,
    OUTWARD,
    PURPOSE,
    SETTINGS,
    WEIGHTS,
    check_batch,
    check_lock,
    check_policy,
    mock_contract,
    order,
)
from lerobot.force_student.fv05_screen_fixed import FIXED, verify_decision

ROOT = Path(__file__).resolve().parents[2]
DESKTOP = Path.home() / "Desktop" / "lerobot-force-vla"
CAL_ROOT = Path.home() / ".codex/worktrees/fv04-train-eval/lerobot-force-vla/outputs/fv04"
FIELD = (DESKTOP / "outputs/fv05/v3b/field").resolve()


def site_path(name):
    if len(name) > 52 or not name.startswith("screen_") or not name.replace("_", "").isalnum():
        raise ValueError("Use a dedicated screening directory")
    site = (FIELD / name).resolve()
    if site.parent != FIELD:
        raise ValueError("Unexpected physical output location")
    return site


def policy_path(base, item):
    if "phase" in item["plan"]:
        return bound(base / "models" / (item["plan"]["version"] + ".pt"), item["plan"]["sha256"])
    model = item["method"]
    return bound(base / "models" / (model + ".pt"), WEIGHTS[model])


def settings_check():
    pin_sources(DESKTOP, CAL_ROOT)
    bound(DESKTOP / "b601_capture_parameters.json", SETTINGS)


def prepare(base, *, fixed=False):
    """Freeze all 24 inputs, rehearse them, and independently exercise seven outward moves."""
    code = revision()
    unchanged(code)
    settings_check()
    cfg = read(ROOT / "configs/fv05_v3b/checked.json")
    data = paths(cfg)[-1]
    release = data / "release"
    for source in ("reload.json", "all_ticks.json", "rehearsal.json"):
        r = read(release / source)
        if (
            r.get("sha256", r.get("candidate_sha256")) != WEIGHTS["v3b"]
            or not r.get("ok", True)
            or r.get("wire_mismatch", 0)
        ):
            raise ValueError("Unverified inference candidate")
    if (
        read(data / "FINAL.json")["sha256"] != WEIGHTS["v3b"]
        or read(release / "selection.json")["level"] != 0.0
    ):
        raise ValueError("The locked v3b candidate has changed")
    bound(release / "field_plan.csv", "8ec360316fa461fd8a4d16b0588e58fe6cb9f548deaf9bc5ffe08952c942048e")
    design = order(schedule(WEIGHTS), fixed=fixed)
    base.mkdir(parents=True, exist_ok=False)
    (base / "models").mkdir()
    for key, f in {"S0": original(cfg)[0], "v3b": release / "candidate.pt"}.items():
        shutil.copyfile(bound(f, WEIGHTS[key]), base / "models" / (key + ".pt"))
    mocks = rehearse_inputs(base, design)
    lock = {
        "purpose": PURPOSE,
        "study": STUDY,
        "code": code,
        "order": design,
        "fixtures": mocks,
        "weights": WEIGHTS,
        "settings_sha256": SETTINGS,
        "calibration_sha256": CALIBRATION,
        "return_limits": LIMITS,
        "plan": sha(base / "plan.csv"),
    }
    if fixed:
        lock["mode"] = FIXED
    finish_preparation(base, lock)


def rehearse_inputs(base, design):
    table(base / "plan.csv", [item["plan"] for item in design])
    mocks = []
    for item in design:
        number = item["number"]
        folder = base / "fixtures" / item["station"]
        plan = item["plan"]
        actor = policy_path(base, item)
        mock = assemble_screen(
            DESKTOP,
            folder,
            {**plan, "design_only": True},
            actor,
            physical=False,
            start_deg=LIMITS["goal_deg"],
        )
        control = assemble_screen(
            DESKTOP,
            base / item["station"] / "physical-01",
            plan,
            actor,
            physical=True,
            start_deg=LIMITS["goal_deg"],
        )[-1]
        check_policy(control, item)
        if mock_contract(control) != mock[-1]:
            raise ValueError("Different mock and physical control contract")
        v = clock_rehearsal(folder, mock)
        if v["physical"] or not v["window_pass"] or check_control(folder, v, plan) != v["replay_equal"]:
            raise ValueError("Unverified mock")
        mocks.append(sha(folder / "execution.json"))
        print("Screen fixture", number, v["replay_equal"], flush=True)
    return mocks


def finish_preparation(base, lock):
    check_lock(lock)
    exclusive(base / "lock.json", lock)
    rehearse_returns(DESKTOP, CAL_ROOT, base)
    verify_ready(base)
    print("Verified no-device site", base, flush=True)


def verify_ready(base):
    lock = read(base / "lock.json")
    check_lock(lock)
    unchanged(lock["code"])
    settings_check()
    bound(base / "plan.csv", lock["plan"])
    verify_fixtures(base)
    for i, row in enumerate(lock["order"]):
        policy_path(base, row)
        bound(base / "fixtures" / row["station"] / "execution.json", lock["fixtures"][i])
    if (base / "STOP").exists():
        raise ValueError("Stopped batch")
    return lock


def click_record(base, item):
    """Called only by the local human's start action after the site checklist is complete."""
    prior = None if item["number"] == 1 else sha(base / f"V3B-{item['number'] - 1:02}" / "observed.json")
    return {
        **operator_record(base, item),
        "previous": prior,
        "return_limits": LIMITS,
        "one_monitored_return": True,
        "repositioned": True,
        "role": "screen",
    }


def enroll(base, lock, click):
    if click["item"] != lock["order"][0] or (base / "onsite.json").exists():
        raise ValueError("A new attended screen must start exactly once")
    verify_operator(click, click["item"], base)
    batch = {
        "purpose": PURPOSE,
        "mode": "attended_reposition_each",
        "path": base.resolve().as_posix(),
        "authority_id": uuid.uuid4().hex,
        "code": lock["code"],
        "through": 24,
        "lock": sha(base / "lock.json"),
        "first_decision": click["id"],
        "authorization_source": "attended single-grasp confirmation from local-ready.json",
        "opening_authorization": "本抓点击仅含正常定时结束并确认失能后的一次受监护向外回开",
        "opening_rehearsal": sha(base / "opening.json"),
    }
    check_batch(base, batch, lock)
    exclusive(base / "onsite.json", batch)
    return batch


def next_item(base, lock):
    """No reuse, omission or automatic recovery after interruptions."""
    if (base / "STOP").exists() or (base / "finished.json").exists():
        raise ValueError("No further attempts in a stopped or completed batch")
    for i, item in enumerate(lock["order"]):
        site = base / item["station"]
        if not site.exists():
            if any((base / item2["station"]).exists() for item2 in lock["order"][i + 1 :]):
                raise ValueError("Missing station")
            return item
        observed = read(site / "observed.json")
        closed = read_bound(site, observed, "closed.json", "closed_sha256")
        if (
            (site / "STOP").exists()
            or observed["normal"] is not True
            or observed["unloaded"] is not True
            or observed["intervention"] is not False
            or closed["item"] != item
            or not closed["reviewed"]
            or observed["opening_sha256"] != sha(site / "opening-01" / "closed.json")
        ):
            raise ValueError("Unresolved placement")
    return None


def external_stop(live):
    """Inspect sticky field stops even after the runtime set its own termination event."""
    live.check_site_stop()
    abort = getattr(live, "abort", None)
    return bool(
        live.observed_stop_ns is not None
        or live.observed_reason is not None
        or (abort is not None and abort.is_set())
    )


def release_received(v, live, after):
    """Use the standard timed endpoint. Invalid or missing disposition never implies release."""
    shutdown = v.get("shutdown") or {}
    disposition = shutdown.get("fault_disposition") or {}
    disabled = bool(disposition.get("disabled_feedback_observed") and after["observed_seven_disabled"])
    closed = bool(
        disabled
        and after["transport_released"]
        and live.resources_released
        and shutdown.get("transport_closed")
    )
    reviewed = bool(
        closed
        and not external_stop(live)
        and disposition.get("reason") == "fv04_supported_window_end"
        and disposition.get("action") == "disable_gripper"
        and disposition.get("status") == "submitted"
        and v.get("window_pass")
        and v.get("last_fault")
        and all(
            f in ("fv04_supported_window_end", "RuntimeError('fv04_supported_window_end')")
            for f in v["last_fault"]
        )
        and not v.get("failure")
        and not v.get("trace_error")
        and not disposition.get("error")
        and v["score"]["complete"]
        and not v["score"]["within_window_fault"]
        and v["validation"]["valid"]
        and not v["score"]["evidence_errors"]
        and not v["score"]["intervention"]
        and v["score"]["accepted"] > 0
        and v["score"]["accepted"] == v["replay_equal"]
    )
    return disabled, closed, reviewed


def cycle(base, lock, click, channel, notify):
    """One authorized slot, exactly one hold and at most one supervised normal opening."""
    item = click["item"]
    fixed = lock.get("mode") == FIXED
    verify = verify_decision if fixed else verify_operator
    verify(click, item, base)
    if not fixed and next_item(base, lock) != item:
        raise ValueError("Not the next scheduled grasp")
    auth = enroll(base, lock, click) if not fixed and item["number"] == 1 else read(base / "onsite.json")
    check_batch(base, auth, lock)
    unchanged(lock["code"])
    probe, _ = pin_sources(DESKTOP, CAL_ROOT)
    site = base / item["station"]
    site.mkdir(exist_ok=False)
    live = channel(site)
    stop_pending(base, site, live)
    exclusive(site / "local-ready.json", click)
    physical = site / "physical-01"
    prepared = assemble_screen(
        DESKTOP, physical, item["plan"], policy_path(base, item), physical=True, start_deg=LIMITS["goal_deg"]
    )
    cfg, agent, w, g, info = prepared
    check_policy(info, item)
    fixture = base / "fixtures" / item["station"] / "execution.json"
    original_mock = bound(fixture, lock["fixtures"][item["number"] - 1])
    target = site / "isolated-mock" / "execution.json"
    target.parent.mkdir()
    shutil.copyfile(original_mock, target)
    if digest(read(target)["controller"]) != digest(mock_contract(info)):
        raise ValueError("Screening inputs have changed")
    approved = approval_for(auth, info, item, click, site, fixture.parent.name)
    approved.update(profile=STUDY, role=item["plan"]["role"], batch_sha256=digest(auth))
    exclusive(site / "approval.json", approved)
    verify(click, item, base)
    notify("只读预检", "检查七轴失能、双指空载和开位。请勿触碰。")
    gc.collect(2)
    stop_pending(base, site, live)
    pre, before = local_read(probe, DESKTOP, site / "open-passive.json")
    errors = inspect_open(pre, info)
    check_return_read(pre, SETTINGS, ending=True, goal_deg=LIMITS["goal_deg"])
    if errors:
        raise ValueError("被动检查未通过 " + str(errors))
    verify(click, item, base)
    stop_pending(base, site, live)
    physical.mkdir(exist_ok=False)
    exclusive(physical / "preflight.json", info)
    exclusive(
        site / "physical-consumed.json",
        {
            "approval": sha(site / "approval.json"),
            "authority_id": click["id"],
            "passive": sha(site / "open-passive.json"),
            "mock": sha(target),
            "contract": sha(physical / "preflight.json"),
            "target": w.target_n,
            "session": physical.name,
            "purpose": auth["purpose"],
        },
    )
    notify("抓持中", f"{item['slot']} 瓶  ·  {w.target_n:g} N  ·  接触后保持 5 秒。请远离夹点。")
    stop_pending(base, site, live)
    try:
        result = session(cfg, agent, w, g, info, physical=True, live=live)
    finally:
        if not getattr(live, "resources_released", False) or not (live.shutdown or {}).get(
            "transport_closed"
        ):
            raise RuntimeError("通信关闭未确认。请现场核查，不会自动重试。")
        notify("停后核验", "只读核对驱动状态。尚未回开，请勿触碰。")
        _, after = local_read(probe, DESKTOP, site / "post-stop.json")
    disabled, closed, reviewed = release_received(result, live, after)
    stopped = external_stop(live)
    outcome = {
        "item": item,
        "version": result["code"],
        "closed": closed,
        "disabled": disabled,
        "reviewed": reviewed and not stopped,
        "before_deg": before["gripper_last_deg"],
        "after_deg": after["gripper_last_deg"],
        "after_N": after["mean_N"],
        "post": sha(site / "post-stop.json"),
        "receipt": sha(physical / "execution.json"),
        "resources_released": live.resources_released,
        "window": result["window_pass"],
        "force": result["force_pass"],
        "operator_stop": stopped,
        "batch_sha256": digest(auth),
    }
    exclusive(site / "closed.json", outcome)
    if not outcome["reviewed"]:
        raise RuntimeError(f"本抓未正常收尾，停后读回 {after['mean_N']:.3f} N。未执行自动回开，请现场核查。")
    # Separate Owner and pre/post reads, while retaining the stop latch across the handoff.
    if external_stop(live):
        raise RuntimeError("现场已停止，禁止回开")
    outward = channel(site)
    stop_pending(base, site, outward)
    request = local_return_request(base, item, auth)
    request.update(trigger=OUTWARD, limits=LIMITS)
    if fixed:
        request.update(decision_id=click["id"], ordinal=click["ordinal"])
    else:
        request.update(click_id=click["id"])
    ended = outward_once(DESKTOP, CAL_ROOT, base, site, outcome, request, notify, outward)
    if external_stop(outward):
        raise RuntimeError("回开后收到现场停止请求")
    notify("复核结果", "回开已核验，正在检查提交、力与计分记录。")
    measurements = measures(physical, result, item["target_N"])
    writes = check_control(physical, result, item["plan"])
    measurements.update(
        verified_student_writes=writes,
        unloaded_N=ended["mean_N"],
        open_deg=ended["deg"],
        opening=opening_manifest(site),
    )
    exclusive(site / "metrics.json", measurements)
    return measurements


def observed(base, item):
    """Record an actual observation after independent empty-state verification."""
    if not report_unload(base, item, True, True, intervention=False):
        raise ValueError("Missing operator observation")
    review_opening(base / item["station"])
    return summarize(base)


def summarize(base):
    """Count every consumed or preflight-failed attempt, including an incomplete last slot."""
    lock = read(base / "lock.json")
    rows = []
    for item in lock["order"]:
        site = base / item["station"]
        if not site.exists():
            continue
        path = site / "physical-01" / "execution.json"
        data = read(site / "metrics.json") if (site / "metrics.json").exists() else {}
        execution = read(path) if path.exists() else {}
        reviewed = read(site / "observed.json") if (site / "observed.json").exists() else {}
        checked = read(site / "reviewed.json") if (site / "reviewed.json").exists() else {}
        ended = read(site / "closed.json") if (site / "closed.json").exists() else {}
        rows.append(
            {
                "number": item["number"],
                "pair": item["plan"]["pair"],
                "slot": item["slot"],
                "goal": item["target_N"],
                "model": item["method"],
                "role": item["plan"]["role"],
                "version": item["plan"].get("version"),
                "sha256": item["plan"]["sha256"],
                "physical": execution.get("physical"),
                "window": execution.get("window_pass"),
                "force_pass": execution.get("force_pass"),
                "started": (site / "owner-claimed.json").exists(),
                "reviewed": ended.get("reviewed"),
                "observed_unloaded": reviewed.get("unloaded"),
                "checked_unloaded": bool(checked.get("opening_sha256")),
                "placement": "fixed" if lock.get("mode") == FIXED else "repositioned",
                "fault": execution.get("failure"),
                "terminal": str(execution.get("last_fault", "")),
                "after_N": ended.get("after_N"),
                **data,
            }
        )
    if rows:
        table(base / "physical_trials.csv", rows, list(dict.fromkeys(k for r in rows for k in r)))
    stats = {
        "attempts": len(rows),
        "physical": sum(r["physical"] is True for r in rows),
        "confirmed_unloaded": sum(r["observed_unloaded"] is True for r in rows),
        "machine_checked_unloaded": sum(r["checked_unloaded"] for r in rows),
        "windows": sum(r.get("window") is True for r in rows),
        "stopped": (base / "STOP").exists(),
        "passes": sum(r["force_pass"] is True for r in rows),
    }
    save(base / "progress.json", stats)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "report", "panel"))
    parser.add_argument("name")
    options = parser.parse_args()
    torch.set_num_threads(1)
    base = site_path(options.name)
    if options.action == "prepare":
        prepare(base)
    elif options.action == "report":
        print(summarize(base))
    else:
        from fv05_v3b_attended import display

        display(base, verify_ready(base))


if __name__ == "__main__":
    main()
