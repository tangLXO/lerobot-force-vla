"""Prepare matched in-memory checks and bind a dedicated, attended 2/3 N development protocol."""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

from fv04_approach import StopChannel, inspect_open, monitored_profile, profile
from fv04_bench import ROOT, TASK, revision, save_json
from fv04_bottles import HISTORY, SUMMARY, WEIGHTS, allocation
from fv04_bottles_audit import window_checks
from fv04_evaluate import checkpoint
from fv04_observed import passive, read
from fv04_station_model import MODERATE
from fv04_supported import NS, session
from stage7_contact import local_slope

from lerobot.force_rl.adaptive_ip import AdaptiveIP
from lerobot.force_student.fv04 import CONTRACT, RELATIVE
from lerobot.force_student.fv04_online import ClassicalFeedback
from lerobot.force_student.fv04_station import (
    DEMO_LAW,
    DEMO_PROFILE,
    DEMO_PURPOSE,
    FIXED_PLACEMENT,
    RETURN_LIMITS,
    V14_STOP,
    check_cycle_decision,
    check_passive_density,
    check_start_read,
    demo_order,
    digest,
    opening_manifest,
    read_bound,
    stage_binding,
    verify_stage,
)
from lerobot.force_student.inference import load_inference
from lerobot.force_student.pilot_data import sha256_file

PASSIVE = "393ac83e43f177af2745aeeae8d541662e9357eec8a7cec16ebba76660d4a49e"
CAL_DIGEST = "d5fe6d6c16de92f02acd852bf3cb8a38d0e3f06166f86500d03a2acbd071802e"
TUNE_DIGEST = "b411ae2c036e236166f92b9ffe2c94656ba2186f81846414c15453c02a77974d"
GOALS = {"F1": 2.0, "F2": 3.0}
STIFF = {"A": 0.90, "B": 0.275}
ONSET = {"A": -242.0, "B": -246.0}
GAP = {1: 4.0, 2: 8.0, 3: 6.0}
SERIES = "bottles_field_23_v1"
SCOPE = "two_bottle_development"
PAIRS = {"fixed": (0.5, 18.0), "adaptive": (0.5, 12.0)}
ORDER_DIGEST = "53661debb4c4b3544993711ce4272ce9c762ca614934e59168422c72d07803a8"


def plan():
    order = allocation().to_dict("records")
    form = TASK / "next/evaluation.csv"
    if hashlib.sha256(form.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != ORDER_DIGEST:
        raise ValueError("Different pre-registered schedule")
    return [
        {
            "station": q["attempt"],
            "number": q["number"],
            "method": q["method"],
            "slot": q["object_slot"],
            "cycle": q["cycle"],
            "block": q["block"],
            "position": q["position"],
            "target_N": GOALS[q["target_slot"]],
        }
        for q in order
    ]


def pin_sources(desktop, root):
    probe = desktop / "outputs/b601_stage10/semantic_execution/field/passive_contact.py"
    gains = root / "bottles/response-guard-v2/gains.json"
    adapt = root / "bottles/response-dev/adaptive.json"
    if sha256_file(probe) != PASSIVE or sha256_file(gains) != TUNE_DIGEST or sha256_file(adapt) != CAL_DIGEST:
        raise ValueError("Calibration, tuning or independent verifier changed")
    selected = read(gains)["selected"]
    if (
        any(list(v) != selected[k] for k, v in PAIRS.items())
        or selected["reference"] != read(adapt)["reference_n_per_deg"]
    ):
        raise ValueError("Unexpected gain choice")
    return probe, adapt


def unchanged(code):
    files = (
        "fv04_attended.py",
        "fv04_teacher_station.py",
        "fv04_teacher_entry.py",
        "fv04_approach.py",
        "fv04_regrasp.py",
        "fv04_regrasp_ui.py",
        "fv04_unload.py",
        "fv04_cycles.py",
        "fv04_cycle_entry.py",
        "fv04_bottles_audit.py",
        "fv04_supported.py",
    )
    if subprocess.call(
        ["git", "ls-files", "--error-unmatch", "--", *["examples/force_student/" + s for s in files]],
        cwd=ROOT,
        env=os.environ.copy(),
        stdout=subprocess.DEVNULL,
    ):
        raise ValueError("Untracked local entry")
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if (
            filename
            and Path(filename).name in files
            and Path(filename).resolve().parent != ROOT / "examples/force_student"
        ):
            raise ValueError("Shadowed development module")
    if revision() != code or subprocess.call(
        [
            "git",
            "diff",
            "--quiet",
            "HEAD",
            "--",
            "src",
            "examples/force_student",
            "research/tasks/FV-04-TRAIN-EVAL/next",
        ],
        cwd=ROOT,
        env=os.environ.copy(),
    ):
        raise ValueError("Study version changed, do not switch versions during the study")


def assemble(desktop, root, folder, item):
    """Resolve one scheduled row. Constructing the config cannot open any port."""
    demo = item["station"].startswith("D")
    if (demo_order() if demo else plan())[item["number"] - 1] != item:
        raise ValueError("Condition changed")
    _, cal = pin_sources(desktop, root)
    method, slot, goal = item["method"], item["slot"], item["target_N"]
    base, _, w, g, info = profile(desktop, root, folder, teacher_limits=True, model=MODERATE)
    g, info = monitored_profile(g, info)
    w = replace(w, target_n=goal)
    g = replace(g, scoring_sha256=hashlib.sha256(json.dumps(asdict(w), sort_keys=True).encode()).hexdigest())
    obj = "development_bottle_" + slot
    runtime = replace(base.runtime, object_id=obj, contact_condition_id="supported_bottle_body_" + slot)
    teacher = replace(base.teacher, force_target_N=goal)
    student = None
    calibration = None
    if method in (SUMMARY, HISTORY):
        path, sha = checkpoint(root / "aligned_clock/aligned/open_b", f"{method}_s42", "best")
        epoch, expected = WEIGHTS[method]
        if sha != expected:
            raise ValueError("Unknown weights")
        student = replace(base.student, checkpoint=path, checkpoint_sha256=sha)
        ctrl = load_inference(path, history_contract=CONTRACT)
        p = ctrl.identity
        if (p["method"], p["seed"], p["training_source"], p["epoch"], p["sha256"], p["normalization"]) != (
            method,
            42,
            MODERATE,
            epoch,
            sha,
            RELATIVE,
        ):
            raise ValueError("Changed policy or scale")
    else:
        kp, ki = DEMO_LAW if demo else PAIRS[method]
        teacher = replace(teacher, kp_deg_per_N=kp, ki_deg_per_N_s=ki)
        estimator = None
        if method == "adaptive":
            estimator = AdaptiveIP.load(cal, hardware=True, estimate_slope=local_slope)
            calibration = asdict(estimator.config)
        ctrl = ClassicalFeedback(teacher, estimator)
    cfg = replace(base, runtime=runtime, teacher=teacher, student=student)
    cfg.validate()
    if (
        not cfg.b601.preflight_report(cfg.safety, runtime)["configuration_valid"]
        or cfg.safety != base.safety
        or not cfg.explicit_arm
    ):
        raise ValueError("Original profile not verified")
    info.update(
        profile=DEMO_PROFILE if demo else SERIES,
        slot=slot,
        method=method,
        target_N=goal,
        policy=ctrl.identity,
        teacher=asdict(teacher),
        runtime=asdict(runtime),
        score=asdict(w),
        supported=asdict(g),
        adaptive=calibration,
        tune_sha256=digest([DEMO_PROFILE, DEMO_LAW]) if demo else TUNE_DIGEST,
        adaptive_sha256=CAL_DIGEST if calibration else None,
        fixture_slope=STIFF[slot],
        fixture_contact=ONSET[slot],
        fixture_start=RETURN_LIMITS["goal_deg"] if demo else ONSET[slot] - GAP[item["cycle"]],
    )
    return cfg, ctrl, w, g, info


def fake(desktop, root, folder, item):
    folder.mkdir(parents=True, exist_ok=False)
    cfg, ctrl, w, g, info = assemble(desktop, root, folder, item)
    dry = replace(cfg, backend="fake", b601=None, sensors={}, dry_run=True, allow_motion=False)
    if dry.backend != "fake" or dry.b601 or not dry.dry_run or dry.allow_motion or dry.sensors:
        raise ValueError("The schedule rehearsal cannot use physical transports")
    save_json(folder / "preflight.json", info)
    v = session(dry, ctrl, w, g, info, physical=False)
    if v["physical"]:
        raise ValueError("Unexpected I/O")
    return v


def prepare(desktop, root, folder, *, workers=1):
    """Publish the exact order and an offline fixture for each condition. No automatic retries."""
    code = revision()
    unchanged(code)
    folder.mkdir(parents=True, exist_ok=False)
    doc = {
        "code": code,
        "purpose": SCOPE,
        "methods": PAIRS,
        "weights": WEIGHTS,
        "adaptive": CAL_DIGEST,
        "tune": TUNE_DIGEST,
        "order": plan(),
        "order_sha256": ORDER_DIGEST,
        "targets": GOALS,
        "independent_check": PASSIVE,
        "physical": False,
        "automatic_regrasp": False,
        "return_limits": RETURN_LIMITS,
        "series_allowed": FIXED_PLACEMENT,
        "preceding_stop": V14_STOP,
        "passive_duration_s": 1.5,
        "protocol_sha256": sha256_file(TASK / "next/REGRASP.md"),
    }
    save_json(folder / "lock.json", doc)
    if workers not in (1, 2, 3, 4):
        raise ValueError("Use one to four isolated mock workers")
    save_json(folder / "rehearsal-workers.json", {"workers": workers, "physical": False})
    pending = {}
    if workers > 1:
        # Each process has its own fake clock loop, plant, Owner, trace and model.
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for row in doc["order"]:
                name = row["station"]
                pending[name] = pool.submit(fake, desktop, root, folder / name, row)
    receipts = []
    for item in doc["order"]:
        if revision() != code:
            raise ValueError("Different implementation")
        dest = folder / item["station"]
        v = pending[item["station"]].result() if pending else fake(desktop, root, dest, item)
        receipts.append(
            {
                **item,
                "receipt": sha256_file(dest / "execution.json"),
                "contract": digest(v["controller"]),
                "window": v["window_pass"],
                "passed": v["force_pass"],
            }
        )
        print(
            "Mock",
            item["station"],
            item["slot"],
            item["target_N"],
            item["method"],
            v["window_pass"],
            v["force_pass"],
            flush=True,
        )
        if item["number"] in (32, 48):
            save_json(
                folder / f"through_{item['number']}.json",
                {"lock": sha256_file(folder / "lock.json"), "receipts": receipts},
            )
    unchanged(code)


def mock_ready(frozen, item, info):
    receipts = read(
        frozen / ("through_24.json" if info.get("profile") == DEMO_PROFILE else "through_48.json")
    )
    if receipts["lock"] != sha256_file(frozen / "lock.json"):
        raise ValueError("Practice register differs")
    key = digest(info)
    valid = [r for r in receipts["receipts"] if r["contract"] == key and r["window"]]
    if not valid:
        path = frozen / "supplement" / item["station"] / "execution.json"
        for trial in sorted(frozen.glob("supplement*/" + item["station"] + "/proof.json")):
            proof = read(trial)
            if proof["window"]:
                path = trial.parent / "execution.json"
                record = {**item, **proof}
                break
        else:
            raise ValueError("Missing same-condition rehearsal for " + item["station"])
    else:
        record = valid[0]
        path = frozen / record["station"] / "execution.json"
    if sha256_file(path) != record["receipt"]:
        raise ValueError("Modified fixture")
    mock = read(path)
    if (
        mock["physical"]
        or not mock["window_pass"]
        or digest(mock["controller"]) != key
        or mock["code"] != info["revision"]
        or any(item[k] != record[k] for k in ("slot", "target_N", "method"))
    ):
        raise ValueError("Mismatched rehearsal")
    return path


def exclusive(path, data):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def readiness(site, lock, operator):
    """Do not infer authorization or unloading from reaching a count."""
    doc = read(site / "onsite.json")
    if (
        doc.get("purpose") not in (SCOPE, DEMO_PURPOSE)
        or (doc["purpose"] == DEMO_PURPOSE and doc.get("mode") != FIXED_PLACEMENT)
        or doc["purpose"] != read(lock)["purpose"]
        or not doc.get("authorization_source", "").strip()
        or not doc.get("authority_id")
        or not doc.get("opening_authorization", "").strip()
        or doc.get("opening_rehearsal") != sha256_file(lock.parent / "opening.json")
        or doc.get("path") != site.resolve().as_posix()
        or doc.get("lock") != sha256_file(lock)
        or doc.get("code") != revision()
        or doc.get("through") not in ((24,) if doc["purpose"] == DEMO_PURPOSE else (32, 48))
        or (site / "STOP").exists()
        or not operator
        or sha256_file(site / "lock.json") != doc["lock"]
    ):
        raise ValueError("No active approval for this study, operator or revision")
    return doc


def next_row(site, limit):
    """A site may progress only over closed and explicitly unloaded rows, without holes or substitutions."""
    rows = plan()
    opening = (site / "lock.json").is_file() and "return_limits" in read(site / "lock.json")
    if limit not in (32, 48) or (site / "STOP").exists():
        raise ValueError("Stopped or unregistered series")
    for j, item in enumerate(rows[:limit]):
        d = site / item["station"]
        if not d.exists():
            if any((site / sub["station"]).exists() for sub in rows[j + 1 :]):
                raise ValueError("Hole in the attempt ledger")
            if j >= 32:
                verify_stage(site, 32)
            return item
        if not (d / "observed.json").is_file() or not (d / "closed.json").is_file():
            raise ValueError("An incomplete row may not be repeated or skipped")
        result = read(d / "closed.json")
        operator = read(d / "observed.json")
        if (
            result["item"] != item
            or not result["disabled"]
            or not result["closed"]
            or not result["reviewed"]
            or operator["closed_sha256"] != sha256_file(d / "closed.json")
            or operator["unloaded"] is not True
            or operator["normal"] is not True
            or operator["intervention"] is not False
            or (opening and operator.get("opening_sha256") != opening_manifest(d))
            or (d / "STOP").exists()
        ):
            raise ValueError("Unresolved stop or field observation")
    verify_stage(site, limit)
    return None


def local_read(probe, desktop, path):
    """Use the pinned, previously exercised read-only transport, each time with a new connection."""
    if sha256_file(probe) != PASSIVE or path.exists():
        raise ValueError("Different acquisition helper or old result")
    spec = importlib.util.spec_from_file_location("fv04_station_readonly", probe)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    argv = [
        str(probe),
        "--settings",
        str(desktop / "b601_capture_parameters.json"),
        "--stationary",
        "baseline",
        "--phase-seconds",
        "1.5",
        "1.5",
        "1.5",
        "--output",
        str(path),
    ]
    with patch.object(sys, "argv", argv):
        module.main()
    raw = read(path)
    check_passive_density(raw)
    state = passive(raw)
    if (
        not raw["raw_force"]
        or not all(p["is_valid"] for p in raw["raw_force"])
        or raw["settings_sha256"] != sha256_file(desktop / "b601_capture_parameters.json")
        or any(batch["error"] or batch["missing"] for batch in raw["angle_batches"])
    ):
        raise ValueError("Missing passive pairs")
    state["mean_N"] = sum(
        (r["values"]["left.normal_force"] + r["values"]["right.normal_force"]) * 0.5 for r in raw["raw_force"]
    ) / len(raw["raw_force"])
    return raw, state


def verify_operator(doc, item, site):
    if doc.get("decision") == FIXED_PLACEMENT:
        batch = read(site / "onsite.json")
        check_cycle_decision(site, batch, read_bound(site, batch, "lock.json", "lock"), doc, item)
    if (
        doc["item"] != item
        or doc.get("decision") not in ("explicit_local_click", FIXED_PLACEMENT)
        or not doc.get("id")
        or doc.get("site") != site.resolve().as_posix()
        or doc.get("safety_confirmed") is not True
        or not 0 <= time.perf_counter_ns() - doc["when"] < 30 * NS
    ):
        raise ValueError("A fresh, matching local readiness confirmation is required")


def operator_record(site, item):
    return {
        "id": uuid.uuid4().hex,
        "item": item,
        "site": site.resolve().as_posix(),
        "decision": "explicit_local_click",
        "safety_confirmed": True,
        "when": time.perf_counter_ns(),
    }


def approval_for(auth, info, item, clicked, site, fixture):
    return {
        "purpose": auth.get("purpose", SCOPE),
        "profile": DEMO_PROFILE if auth.get("purpose") == DEMO_PURPOSE else SERIES,
        "authority_id": clicked["id"],
        "batch": auth["authority_id"],
        "authorization_source": auth["authorization_source"],
        "operator_sha256": sha256_file(site / "local-ready.json"),
        "station_path": site.resolve().as_posix(),
        "station": item["station"],
        "slot": item["slot"],
        "method": item["method"],
        "target_N": item["target_N"],
        "contract_sha256": digest(info),
        "code": info["revision"],
        "batch_lock": auth["lock"],
        "number": item["number"],
        "fixture": fixture,
        "grasp_point": "A round body" if item["slot"] == "A" else "B opposing broad faces",
        **dict.fromkeys(
            (
                "independent_support",
                "hands_clear",
                "stop_ready",
                "stationary_arm",
                "single_attempt",
                "teacher_limits",
                "bottle_body",
                "unloaded_start",
                "intact_and_closed",
                "post_readback",
            ),
            True,
        ),
    }


def stop_pending(site, d, live: StopChannel):
    if live.check_site_stop() or live.stop.is_set() or (site / "STOP").exists() or (d / "STOP").exists():
        raise RuntimeError("Stop requested")


def annotate_force(exc, *, before, angle, force):
    """Attach already collected observations for operator display only, never infer an unload."""
    if all(type(v) in (int, float) and math.isfinite(v) for v in (angle, force)):
        source = "启动前只读" if before else "抓取停后读回"
        exc.add_note(f"现场读数  {source}均力 {force:.3f} N，实角 {angle:.2f}°。")


def check_start_with_observation(pre, settings, auth, item, state):
    """Preserve the original precheck exception while explaining the measured stop in the panel."""
    try:
        return check_start_read(pre, settings, auth, item)
    except ValueError as exc:
        annotate_force(exc, before=True, angle=state.get("gripper_last_deg"), force=state.get("mean_N"))
        raise


def one_attended(desktop, root, frozen, site, item, clicked, notify, live):
    """Exactly one currently scoped hold. No release, retry or internal loop."""
    verify_operator(clicked, item, site)
    auth = readiness(site, frozen / "lock.json", clicked)
    unchanged(auth["code"])
    if auth.get("mode") == FIXED_PLACEMENT:
        check_cycle_decision(site, auth, read(frozen / "lock.json"), clicked, item)
    elif next_row(site, auth["through"]) != item:
        raise ValueError("Wrong station or unresolved previous row")
    probe, _ = pin_sources(desktop, root)
    d = site / item["station"]
    if live.stop.is_set() or live.stopfile != d / "STOP" or live.batch_stop != site / "STOP":
        raise ValueError("Missing or stopped local station channel")
    d.mkdir(exist_ok=False)
    exclusive(d / "local-ready.json", clicked)
    physical = d / "physical-01"
    cfg, agent, w, g, info = assemble(desktop, root, physical, item)
    check = mock_ready(frozen, item, info)
    fixtures = read_bound(frozen, auth, "reviewed.json", "rehearsal_check")
    link = fixtures["rows"][item["number"] - 1]
    if link["station"] != item["station"] or link["ready"] != sha256_file(check):
        raise ValueError("Unreviewed fixture")
    (d / "isolated-mock").mkdir()
    with (d / "isolated-mock/execution.json").open("xb") as f:
        f.write(check.read_bytes())
    approved = approval_for(auth, info, item, clicked, d, check.parent.name)
    exclusive(d / "approval.json", approved)
    stop_pending(site, d, live)
    notify("read", "正在只读核验七轴状态和双指空载")
    gc.collect(2)
    stop_pending(site, d, live)
    pre, state = local_read(probe, desktop, d / "open-passive.json")
    errors = inspect_open(pre, info)
    if auth.get("mode") == FIXED_PLACEMENT:
        check_start_with_observation(pre, info["settings_sha256"], auth, item, state)
    if errors or not 0 < time.perf_counter_ns() - pre["raw_force"][-1]["arrival_timestamp_ns"] < 30 * NS:
        raise ValueError("Precheck did not confirm an unloaded and disabled start: " + str(errors))
    verify_operator(clicked, item, site)
    stop_pending(site, d, live)
    physical.mkdir(exist_ok=False)
    exclusive(physical / "preflight.json", info)
    token = {
        "approval": sha256_file(d / "approval.json"),
        "authority_id": clicked["id"],
        "passive": sha256_file(d / "open-passive.json"),
        "mock": sha256_file(d / "isolated-mock/execution.json"),
        "contract": sha256_file(physical / "preflight.json"),
        "target": w.target_n,
        "session": physical.name,
        "purpose": auth["purpose"],
    }
    exclusive(d / "physical-consumed.json", token)
    stop_pending(site, d, live)
    notify("active", "接近、接触与三秒计分中，请保持承托并远离夹点")
    try:
        v = session(cfg, agent, w, g, info, physical=True, live=live)
    finally:
        # If closure is not known do not contend for a transport. Let the site stop and resolve the fault.
        shutdown = live.shutdown or {}
        if not getattr(live, "resources_released", False) or not shutdown.get("transport_closed"):
            raise RuntimeError("Transport closure unconfirmed. Stop at the site now.")
        notify("post", "已请求停止，独立只读核验中，请勿触碰")
        _, after = local_read(probe, desktop, d / "post-stop.json")
    stopped = live.observed_stop_ns is not None or (d / "STOP").exists() or (site / "STOP").exists()
    disposition = (v.get("shutdown") or {}).get("fault_disposition") or {}
    confirmed = bool(disposition.get("disabled_feedback_observed") and after["observed_seven_disabled"])
    safe = (
        confirmed and after["transport_released"] and bool((v.get("shutdown") or {}).get("transport_closed"))
    )
    # Score is never a gate to the next row. A timing, protection or submission failure pauses the series.
    reviewed = bool(
        safe
        and not stopped
        and v["window_pass"]
        and v.get("last_fault")
        and all(
            reason in ("fv04_supported_window_end", "RuntimeError('fv04_supported_window_end')")
            for reason in v["last_fault"]
        )
        and not v.get("failure")
        and not v.get("trace_error")
        and not disposition.get("error")
        and not v["score"]["within_window_fault"]
        and v["validation"]["valid"]
        and not v["score"]["evidence_errors"]
        and not v["score"]["intervention"]
        and v["score"]["accepted"] > 0
    )
    result = {
        "item": item,
        "version": v["code"],
        "closed": safe,
        "disabled": confirmed,
        "reviewed": reviewed,
        "before_deg": state["gripper_last_deg"],
        "after_deg": after["gripper_last_deg"],
        "after_N": after["mean_N"],
        "post": sha256_file(d / "post-stop.json"),
        "receipt": sha256_file(physical / "execution.json"),
        "resources_released": live.resources_released,
        "window": v["window_pass"],
        "force": v["force_pass"],
        "operator_stop": stopped,
    }
    exclusive(d / "closed.json", result)
    return result


def report_unload(site, item, normal, unloaded, note="", *, intervention=None):
    folder = site / item["station"]
    result = read(folder / "closed.json")
    opening_sha = None
    opening_required = (site / "lock.json").is_file() and "return_limits" in read(site / "lock.json")
    if (
        normal is True
        and unloaded is True
        and intervention is False
        and result["reviewed"]
        and opening_required
        and (folder / "opening-01/closed.json").is_file()
    ):
        opening_sha = opening_manifest(folder)
    if result["item"] != item:
        raise ValueError("Unexpected row at handoff")
    exclusive(
        folder / "observed.json",
        {
            "closed_sha256": sha256_file(folder / "closed.json"),
            "normal": normal,
            "intervention": intervention,
            "opening_sha256": opening_sha,
            "unloaded": unloaded,
            "note": note,
            "operator_confirmed_ns": time.perf_counter_ns(),
        },
    )
    if (
        normal is not True
        or unloaded is not True
        or intervention is not False
        or (opening_required and not opening_sha)
        or (site / "STOP").exists()
        or (folder / "STOP").exists()
        or not all(result[k] is True for k in ("reviewed", "disabled", "closed"))
    ):
        (site / "STOP").touch()
        return False
    return True


def handoff(parent, item, batch, *, interrupted_hold=None):
    """Reconcile one actual decision, one claim, the matching trace and the independent readbacks."""
    token = read(parent / "physical-consumed.json")
    auth = read_bound(parent, token, "approval.json", "approval")
    click = read_bound(parent, auth, "local-ready.json", "operator_sha256")
    before = read_bound(parent, token, "open-passive.json", "passive")
    mock = read_bound(parent, token, "isolated-mock/execution.json", "mock")
    info = read_bound(parent, token, "physical-01/preflight.json", "contract")
    cycles = batch.get("mode") == FIXED_PLACEMENT
    obs = (
        read(parent / ("reviewed.json" if cycles else "observed.json"))
        if interrupted_hold is None
        else interrupted_hold
    )
    observed = obs["checked_ns" if cycles else "operator_confirmed_ns"]
    closed = read_bound(parent, obs, "closed.json", "closed_sha256")
    after = read_bound(parent, closed, "post-stop.json", "post")
    v = read_bound(parent, closed, "physical-01/execution.json", "receipt")
    claim = read(parent / "owner-claimed.json")
    manifest = read(parent / "physical-01/trace/manifest.json")
    meta = manifest["metadata"]
    learned = item["method"] in WEIGHTS
    ctx = meta["student_observation_context" if learned else "fv04_comparison_context"]
    grant = meta["student_grasp_permission" if learned else "fv04_comparison_permission"]
    state = passive(after)
    opened = passive(before)
    expected = approval_for(batch, info, item, click, parent, auth["fixture"])
    ended = v["shutdown"]
    stamp = ctx["stamp"]
    if (
        before["settings_sha256"] != after["settings_sha256"]
        or not all(p["is_valid"] for p in before["raw_force"] + after["raw_force"])
        or inspect_open(before, info)
        or not after["raw_force"]
        or not state["transport_released"]
        or closed["after_deg"] != state["gripper_last_deg"]
        or closed["before_deg"] != opened["gripper_last_deg"]
        or closed["after_N"]
        != sum(
            (s["values"]["left.normal_force"] + s["values"]["right.normal_force"]) * 0.5
            for s in after["raw_force"]
        )
        / len(after["raw_force"])
        or closed["operator_stop"]
        or not closed["resources_released"]
        or (
            not closed["reviewed"]
            and not (
                interrupted_hold is not None
                and not v["window_pass"]
                and cycles
                and closed["disabled"]
                and closed["closed"]
                and not obs["machine_verified"]
            )
        )
        or closed["window"] != v["window_pass"]
        or closed["force"] != v["force_pass"]
        or (
            not cycles
            and (obs["intervention"] is not False or obs["normal"] is not True or obs["unloaded"] is not True)
        )
        or (
            cycles
            and (
                (not obs["machine_verified"] and interrupted_hold is None)
                or obs["batch"] != batch["authority_id"]
                or click["batch_sha256"] != digest(batch)
            )
        )
        or not click["safety_confirmed"]
        or click["decision"] != (FIXED_PLACEMENT if cycles else "explicit_local_click")
        or click["item"] != item
        or click["site"] != batch["path"]
        or click["id"] != claim["authority_id"]
        or auth != expected
        or token["authority_id"] != click["id"]
        or token["approval"] != claim["approval"]
        or token["purpose"] != batch["purpose"]
        or token["target"] != item["target_N"]
        or token["session"] != "physical-01"
        or info["revision"] != batch["code"]
        or info != v["controller"]
        or info != mock["controller"]
        or not mock["window_pass"]
        or mock["physical"]
        or not v["physical"]
        or ctx["target"]["target_force_N"] != item["target_N"]
        or ctx["supported"] != info["supported"]
        or ctx["coordinate_token"] != info["calibration_sha256"]
        or ctx["checkpoint_sha256"] != info["policy"]["sha256"]
        or stamp["attempt"] != claim["attempt"]
        or stamp["attempt"]["object_id"] != info["runtime"]["object_id"]
        or grant["stamp"] != {**stamp, "producer": "station_operator"}
        or not grant["allowed"]
        or not stamp["is_valid"]
        or stamp["producer"] != "external_correct_goal"
        or meta["backend"] != "b601"
        or meta["cleanup_errors"]
        or not ended["transport_closed"]
        or not ended["fault_disposition"]["disabled_feedback_observed"]
        or not click["when"]
        < before["angle_batches"][0]["started_ns"]
        <= before["raw_force"][-1]["arrival_timestamp_ns"]
        < stamp["source_ns"]
        < manifest["created_ns"]
        or not stamp["source_ns"] - click["when"] < 30 * NS
        or not v["score"]["primary"]["end_ns"]
        <= ended["completed_ns"]
        < after["angle_batches"][0]["started_ns"]
        < observed
    ):
        raise ValueError("Unmatched operator, claim, timing, policy or physical evidence")
    return {
        "run_uid": manifest["run_uid"],
        "grasp_id": stamp["attempt"]["grasp"],
        "local_id": click["id"],
        "ready_ns": click["when"],
        "observed_ns": observed,
    }


def audit_batch(root, site, through, physical):
    """Recheck identity and source for every prior row before crossing the 32-attempt boundary."""
    if through not in (32, 48):
        raise ValueError("Unknown audit stage")
    rows = plan()[:through]
    lock = read(site / "lock.json")
    if lock["order"] != plan() or lock["code"] != revision():
        raise ValueError("Mismatched study version")
    controls = []
    for r in rows:
        parent = site / r["station"]
        path = parent / "physical-01" if physical else parent
        if not physical and "score" not in read(path / "execution.json"):
            initial = read(path / "execution.json")
            if (
                initial["physical"]
                or initial["window_pass"]
                or initial["controller"] != read(path / "preflight.json")
            ):
                raise ValueError("Invalid incomplete practice record")
            ev = {
                "receipt": sha256_file(path / "execution.json"),
                "complete": False,
                "accepted": 0,
                "changed_after_limits": 0,
            }
        else:
            ev = window_checks(
                root,
                path,
                r["slot"],
                r["target_N"],
                r["method"],
                r["cycle"],
                physical=physical,
                development=True,
            )
        if physical:
            ev.update(handoff(parent, r, read(site / "onsite.json")))
            if "return_limits" in lock:
                from fv04_unload import review_opening

                ev.update(review_opening(parent))
            info = read(parent / "closed.json")
            obs = read(parent / "observed.json")
            if (
                info["item"] != r
                or not info["disabled"]
                or not info["closed"]
                or not obs["unloaded"]
                or not obs["normal"]
            ):
                raise ValueError("Stopped or unconfirmed setup")
            if info["receipt"] != ev["receipt"] or info["post"] != sha256_file(parent / "post-stop.json"):
                raise ValueError("Changed site evidence")
        controls.append({**ev, **r})
    if physical and (
        any(len({a[k] for a in controls}) != through for k in ("run_uid", "grasp_id", "local_id"))
        or any(a["observed_ns"] >= b["ready_ns"] for a, b in zip(controls, controls[1:], strict=False))
    ):
        raise ValueError("Reused or out-of-order real attempt")
    return controls


def checkpoint_batch(root, site, through):
    rows = audit_batch(root, site, through, True)
    if (
        not all(r["complete"] and r["accepted"] > 0 for r in rows)
        or len({r["safety_digest"] for r in rows}) != 1
    ):
        raise ValueError("Feedback authority, timing or adaptive effectiveness requires review")
    result = {
        **stage_binding(site, through),
        "adaptive_effective_by_slot": {
            slot: int(
                sum(
                    a["changed_after_limits"] for a in rows if a["method"] == "adaptive" and a["slot"] == slot
                )
            )
            for slot in "AB"
        },
    }
    if result["controls"] != [r["receipt"] for r in rows] or result["accepted"] != sum(
        r["accepted"] for r in rows
    ):
        raise ValueError("Audit evidence changed")
    exclusive(site / ("interim.json" if through == 32 else "finished.json"), result)
    verify_stage(site, through)


def add_fixture(desktop, root, folder, station):
    """An additional offline check of the same state, never a retry of the physical action."""
    info = read(folder / "lock.json")
    unchanged(info["code"])
    item = next(i for i in info["order"] if i["station"] == station)
    if read(folder / station / "execution.json")["window_pass"]:
        raise ValueError("Rehearse only previously incomplete fixture windows")
    d = folder / "supplement" / station
    i = 1
    while d.exists():
        if (d / "proof.json").is_file() and read(d / "proof.json")["window"]:
            raise ValueError("Already has a supplemental window")
        i += 1
        d = folder / f"supplement{i:02d}" / station
    v = fake(desktop, root, d, item)
    if v["controller"] != read(folder / station / "preflight.json") and digest(v["controller"]) != digest(
        read(folder / station / "preflight.json")
    ):
        raise ValueError("Substitute rehearsal condition")
    exclusive(d / "proof.json", {"receipt": sha256_file(d / "execution.json"), "window": v["window_pass"]})
    if not v["window_pass"]:
        raise ValueError("Additional fixture did not complete")


def verify_ready(desktop, root, frozen, site):
    """No device access. Check all 48 associations before allowing the first local click."""
    approved = readiness(site, frozen / "lock.json", True)
    code = approved["code"]
    unchanged(code)
    identity = read(frozen / "lock.json")
    from fv04_unload import verify_fixtures

    if identity.get("return_limits") != RETURN_LIMITS or approved["opening_rehearsal"] != verify_fixtures(
        frozen
    ):
        raise ValueError("Different opening rehearsal")
    if (
        identity["order"] != plan()
        or identity["code"] != code
        or identity["order_sha256"] != ORDER_DIGEST
        or identity["protocol_sha256"] != sha256_file(TASK / "next/REGRASP.md")
        or identity["tune"] != TUNE_DIGEST
        or identity["adaptive"] != CAL_DIGEST
        or identity["targets"] != GOALS
        or digest(identity["weights"]) != digest(WEIGHTS)
        or digest(identity["methods"]) != digest(PAIRS)
        or approved["rehearsal_check"] != sha256_file(frozen / "reviewed.json")
    ):
        raise ValueError("Different batch schedule, profiles, calibration or scoring")
    pin_sources(desktop, root)
    links = []
    for item in identity["order"]:
        prior = read(frozen / item["station"] / "preflight.json")
        first = frozen / item["station"] / "execution.json"
        ready = mock_ready(frozen, item, prior)
        links.append({"station": item["station"], "first": sha256_file(first), "ready": sha256_file(ready)})
    if read(frozen / "reviewed.json") != {"code": code, "rows": links, "physical": False}:
        raise ValueError("Rehearsal associations changed")
    if approved.get("mode") == FIXED_PLACEMENT:
        return None
    return next_row(site, approved["through"])


def check_rehearsal(root, folder):
    results = audit_batch(root, folder, 48, False)
    links = []
    for r in results:
        d = folder / r["station"]
        info = read(d / "preflight.json")
        fixture = mock_ready(folder, r, info)
        if fixture.parent != d:
            ev = window_checks(
                root,
                fixture.parent,
                r["slot"],
                r["target_N"],
                r["method"],
                r["cycle"],
                physical=False,
                development=True,
            )
            if not ev["complete"]:
                raise ValueError("Missing complete supplemental rehearsal")
        links.append({"station": r["station"], "first": r["receipt"], "ready": sha256_file(fixture)})
    if not sum(a["changed_after_limits"] for a in results if a["method"] == "adaptive"):
        raise ValueError("Adaptive arm never affected the command")
    exclusive(folder / "reviewed.json", {"code": revision(), "rows": links, "physical": False})
    print("verified", len(links), "qualified initial", sum(r["complete"] for r in results), flush=True)
