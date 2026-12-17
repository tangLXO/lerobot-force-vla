"""One bounded, already-supported gripper session. Check and mock are offline. No blind approach motion."""

from __future__ import annotations

import argparse
import gc
import json
import time
import uuid
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import torch
from fv04_bench import ROOT, revision, save_json
from fv04_evaluate import checkpoint
from fv04_host import trace_evidence

from lerobot.force_control.async_plan import Attempt
from lerobot.force_control.fake_hardware import FakePlant
from lerobot.force_control.tuning import build_config, read_settings
from lerobot.force_student.fv04 import CONTRACT
from lerobot.force_student.fv04_online import ClassicalFeedback, Grasp, Permission, SupportedWindow
from lerobot.force_student.fv04_scoring import Window, force_passed
from lerobot.force_student.inference import load_inference
from lerobot.force_student.pilot_data import sha256_file
from lerobot.force_student.portable_feedback import FORCE_DEFINITION, PortableCondition, SourceStamp
from lerobot.robots.rebot_b601_follower.calibration import B601GripperCalibration
from lerobot.scripts import lerobot_force_teacher as runner

NS = 1_000_000_000
METHOD = "MLP-Summary"


def read(path):
    return json.loads(path.read_bytes())


def station(site, weights_root, trace):
    """Validate the anchored station profiles without connecting. Keep the original surface and pin the model."""
    field = site.parent.parent
    listed = read(site.parent / "inputs.json")["sha256"]
    doc = read(site)
    paths = {
        k: (site.parent / doc[k]).resolve()
        for k in ("settings", "probe_profile", "trial", "scoring_protocol", "adaptive_ip")
    }
    paths["site"] = site.resolve()
    for p in paths.values():
        name = "outputs/b601_stage10/semantic_execution/field/" + p.relative_to(field.resolve()).as_posix()
        if sha256_file(p) != listed[name]:
            raise ValueError("Unreviewed change to site evidence " + p.name)
    trial, probe, scoring = (read(paths[k]) for k in ("trial", "probe_profile", "scoring_protocol"))
    raw, enabled, calibration_path = read_settings(paths["settings"])
    ref = doc["verified_static_reference"]
    if (
        sha256_file(calibration_path) != ref["installed_motor_calibration_sha256"]
        or probe["source"] != "onsite_calibration"
        or doc["source"] != "onsite"
    ):
        raise ValueError("Station calibration does not match its physical record")
    cfg = build_config(
        raw, enabled, B601GripperCalibration.load(calibration_path), trace, initial_mode="approach"
    )
    sensor = cfg.sensors[cfg.runtime.force_instance]
    if (
        cfg.runtime.object_id != trial["object_id"]
        or cfg.runtime.contact_condition_id != trial["condition_id"]
        or probe["object_id"] != trial["object_id"]
        or probe["condition_id"] != trial["condition_id"]
        or cfg.teacher.force_target_N != trial["targets_N"][0]
        or cfg.teacher.force_target_N != probe["preload_N"]
        or scoring["window_s"] != 3.0
        or trial["target_hold_s"] != scoring["window_s"]
        or cfg.b601.port != ref["port"]
        or cfg.b601.baudrate != ref["baudrate"]
        or cfg.close_sign != ref["closing_sign"]
        or tuple(cfg.runtime.joint_names) != ("gripper",)
        or cfg.runtime.control_hz != 50
        or sensor.sample_rate_hz != 400
        or cfg.b601.control.fault_action != "disable_gripper"
        or cfg.b601.control.profiles[0].torque_ratio != 0.02
    ):
        raise ValueError("Station mismatch or unreviewed gripper parameters")
    path, sha = checkpoint(weights_root / "main/pilot", METHOD + "_s42", "best")
    net = load_inference(path, history_contract=CONTRACT)
    if (
        net.identity["training_source"] != "pilot"
        or net.identity["method"] != METHOD
        or net.identity["sha256"] != sha
        or net.identity["seed"] != 42
        or net.identity["epoch"] != 40
    ):
        raise ValueError("Unmatched real demonstration candidate")
    # Preserve every original limit, and intersect with the more restrictive probe and proposal ceilings.
    speed = trial["proposal_limit_deg_s"]
    safety = replace(
        cfg.safety,
        max_close_speed_deg_s=min(cfg.safety.max_close_speed_deg_s, speed),
        max_open_speed_deg_s=min(cfg.safety.max_open_speed_deg_s, speed),
        hard_force_limit_left_N=min(cfg.safety.hard_force_limit_left_N, probe["ceiling_left_N"]),
        hard_force_limit_right_N=min(cfg.safety.hard_force_limit_right_N, probe["ceiling_right_N"]),
        soft_q_min_deg=max(cfg.safety.soft_q_min_deg, probe["motor_angle_deg"][0]),
        soft_q_max_deg=min(cfg.safety.soft_q_max_deg, probe["motor_angle_deg"][1]),
    )
    teacher = replace(
        cfg.teacher, gripper_follow_speed_deg_s=min(cfg.teacher.gripper_follow_speed_deg_s, speed)
    )
    token = ref["installed_motor_calibration_sha256"]
    cfg = replace(
        cfg,
        teacher=teacher,
        safety=safety,
        duration_s=min(3.0, trial["max_run_s"], cfg.duration_s),
        student=runner.StudentDeploymentConfig(path, "student", CONTRACT, token, 60, False, sha),
    )
    cfg.validate()
    preflight = cfg.b601.preflight_report(safety, cfg.runtime)
    if not preflight["configuration_valid"]:
        raise ValueError(preflight["errors"])
    window = Window(
        teacher.force_target_N,
        round(NS * scoring["window_s"]),
        round(NS * scoring["dwell_s"]),
        scoring["error_band_n"],
        round(NS * scoring["max_gap_s"]),
        min(probe["match_max_span"][k] for k in ("left_N", "right_N")),
        round(cfg.runtime.tick_deadline_ms * 1e6),
    )
    protection = SupportedWindow(
        window.duration_ns, trial["contact_loss_threshold_N"], speed, sha256_file(paths["scoring_protocol"])
    )
    contract = {
        "scope": "supported, stationary gripper only; start with measured contact; one external target",
        "score": asdict(window),
        "supported": asdict(protection),
        "policy": net.identity,
        "reference": {k: sha256_file(p) for k, p in paths.items()},
        "minimum_coverage": scoring["minimum_coverage"],
        "required_band": scoring["required_in_band_fraction"],
        "runtime": asdict(cfg.runtime),
        "safety": asdict(safety),
        "preflight": preflight,
        "fixture_slope": read(paths["adaptive_ip"])["reference_n_per_deg"],
    }
    return cfg, net, window, protection, contract


def inspect_passive(record, contract):
    """No motion, retries, re-zeroing, parameter search or data-driven limit changes."""
    raw = record["raw_force"]
    batches = record["angle_batches"]
    issues = []
    if (
        not record.get("final_disabled_observed")
        or record.get("motor_commands") != 0
        or record.get("error")
        or record.get("cleanup_errors")
        or record.get("force_overflow") != 0
        or not record.get("angle_resources_released")
        or not record.get("force_resources_released")
        or record["settings_sha256"] != contract["reference"]["settings"]
        or len(batches) < 3
        or not raw
        or any(not s["is_valid"] for s in raw)
    ):
        issues.append("passive acquisition incomplete")
    q = []
    for batch in batches:
        if batch["error"] or batch["missing"] or any(j["status_code"] != 0 for j in batch["feedback"]):
            issues.append("disabled feedback not confirmed")
        q.extend(j["position_deg"] for j in batch["feedback"] if j["name"] == "gripper")
    if any(len(b["feedback"]) != 7 for b in (batches[0], batches[-1])):
        issues.append("seven-axis inventory incomplete")
    s = contract["safety"]
    if not q or not all(s["soft_q_min_deg"] < angle < s["soft_q_max_deg"] for angle in q):
        issues.append("outside supported angle")
    threshold = contract["supported"]["minimum_contact_n"]
    for side in ("left", "right"):
        if any(
            not threshold
            <= r["values"].get(side + ".normal_force", float("nan"))
            < s["hard_force_limit_" + side + "_N"]
            for r in raw
        ):
            issues.append(side + " contact outside observed bounds")
    m = record["analysis"]["phase_results"]["baseline"]
    return {
        "issues": sorted(set(issues)),
        "aligned": m["aligned_rows"],
        "summary": m["terminal_half_median"],
        "last_sensor_ns": raw[-1]["arrival_timestamp_ns"],
        "native": len(raw),
    }


@contextmanager
def cycle_timing(protection):
    """Defer automatic cyclic GC during one finite staircase only. Keep all timing checks."""
    defer = getattr(protection, "cycle", None) is not None and gc.isenabled()
    if defer:
        gc.disable()
    try:
        yield
    finally:
        if defer:
            gc.enable()


def session(cfg, net, window, protection, contract, *, physical=False, live=None):
    """Caller must supply contemporaneous placement and permission evidence before a physical run."""
    if physical:
        if live is None or cfg.backend != "b601" or cfg.dry_run or cfg.runtime.joint_names != ("gripper",):
            raise ValueError("Physical session needs a live stop channel and only the gripper")
        seam = nullcontext()
    else:
        cfg = replace(
            cfg,
            backend="fake",
            b601=None,
            sensors={},
            dry_run=True,
            allow_motion=False,
            fake_sample_rate_hz=400,
            fake_response_time_s=0.042,
        )

        def preloaded(**kw):
            slope = contract["fixture_slope"]
            # Fake devices only. Start either at a registered gap or at passive contact.
            if protection.approach_ns:
                kw.update(
                    position_deg=contract["fixture_start"],
                    contact_position_deg=contract["fixture_contact"],
                    stiffness_N_deg=slope,
                )
            else:
                kw.update(
                    position_deg=-235.30, contact_position_deg=-235.30 - 1.70 / slope, stiffness_N_deg=slope
                )
            return FakePlant(**kw)

        seam = patch.object(runner, "FakePlant", new=preloaded)
    cfg.validate()
    comparison = isinstance(net, ClassicalFeedback)
    if comparison != (cfg.student is None):
        raise ValueError("One explicit policy is required")
    identity = Attempt("fv04_supported_external", 1, uuid.uuid4().hex, 0, cfg.runtime.object_id)
    t = time.perf_counter_ns()
    # Budget the authorized approach, one whole program and the same startup reserve.
    from lerobot.force_student.fv05_online_v3b import JointWindow

    hold_ns = (
        protection.duration_ns
        if contract.get("profile") == "01-A"
        or getattr(protection, "cycle", None) is not None
        or isinstance(protection, JointWindow)
        else 3 * NS
    )
    stamp = SourceStamp(
        identity, 1, t, t + 9 * NS + hold_ns + (protection.approach_ns or 0), "external_correct_goal"
    )
    permission = Permission(
        replace(stamp, producer="station_operator" if physical else "software_fixture"), t, True
    )
    grasp = Grasp(
        PortableCondition("C0", "external", window.target_n, FORCE_DEFINITION),
        stamp,
        t,
        net.identity["sha256"],
        contract["calibration_sha256"] if comparison else cfg.student.coordinate_token,
        protection,
    )
    output = {
        "code": revision(),
        "identity": asdict(identity),
        "physical": physical,
        "outcome": "incomplete",
        "window_pass": False,
        "force_pass": False,
        "controller": contract,
    }
    try:
        with seam, cycle_timing(protection):
            result = runner.run(
                cfg,
                live=live,
                fv04_context=grasp,
                fv04_permission=permission,
                fv04_comparison=net if comparison else None,
            )
        output["shutdown"] = result["shutdown_evidence"]
    except BaseException as exc:
        output["failure"] = repr(exc)
        if live is not None:
            output["shutdown"] = getattr(live, "shutdown", None)
    finally:
        save_json(cfg.trace_root.parent / "execution.json", output)
    if (cfg.trace_root / "manifest.json").exists():
        try:
            output.update(trace_evidence(cfg.trace_root, net, window))
        except Exception as exc:
            output["trace_error"] = repr(exc)
    score = output.get("score") or {}
    q = score.get("primary", {})
    # Preserve shutdown, submission and force quality as distinct endpoints.
    output["window_pass"] = bool(
        score.get("complete")
        and output["validation"]["valid"]
        and q["coverage"] >= contract["minimum_coverage"]
        and not output.get("failure")
    )
    output["force_pass"] = bool(output["window_pass"] and force_passed(q, contract["required_band"]))
    output["outcome"] = score.get("status", "incomplete")
    save_json(cfg.trace_root.parent / "execution.json", output)
    print(
        "Physical" if physical else "Mock",
        output["outcome"],
        score.get("accepted"),
        q.get("in_band"),
        output.get("failure"),
        output.get("trace_error"),
        score.get("evidence_errors"),
        flush=True,
    )
    return output


def main():
    """This command prepares or simulates only. Live execution is a separate, permission-bound call."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    p.add_argument("--site", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--passive", type=Path, nargs="*", default=[])
    p.add_argument("--mock", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    cfg, net, window, protection, contract = station(args.site.resolve(), args.root, args.output / "trace")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"code": revision(), "contract": contract, "passive": []}
    for path in args.passive:
        observation = inspect_passive(read(path), contract)
        report["passive"].append({"sha256": sha256_file(path), **observation})
        print(path.name, observation["summary"], observation["issues"], flush=True)
    save_json(args.output / "preflight.json", report)
    if args.mock:
        result = session(cfg, net, window, protection, contract)
        if not result["window_pass"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
