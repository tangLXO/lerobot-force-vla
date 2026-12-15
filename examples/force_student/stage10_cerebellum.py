"""Run one independent supported-contact feedback trial or learning segment on the existing Owner."""

# Keep the same newton suffix as B601 profiles.
# ruff: noqa: N815

from __future__ import annotations

import argparse
import hashlib
import json
import math
import queue
import threading
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from stage7_contact import local_slope
from stage9b_probe import mock_setup, wait_for

from lerobot.force_control.contact_probe import PilotPreload
from lerobot.force_control.source_binding import require_source_tree
from lerobot.force_control.tuning import build_config, read_settings
from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.learner import SACConfig, save_policy
from lerobot.force_rl.model import ActionScale, Actor, ModelConfig, Normalization
from lerobot.force_rl.observations import HISTORY_FEATURES, STATE_FEATURES
from lerobot.force_rl.report import export_report
from lerobot.force_rl.session import RLSession
from lerobot.force_student.inference import load_inference
from lerobot.robots.rebot_b601_follower.calibration import B601GripperCalibration
from lerobot.scripts.lerobot_force_teacher import RLDeploymentConfig, StudentDeploymentConfig, run

ROOT = Path(__file__).resolve().parents[2]
EVALUATIONS = {
    "ip": "evaluate_ip",
    "adaptive-ip": "evaluate_adaptive_ip",
    "bc": "evaluate_bc",
    "student": "evaluate_student",
    "sac": "evaluate_sac",
}
TRAINING = {"train-sac", "train-residual"}
METHODS = (*EVALUATIONS, *sorted(TRAINING))
STUDENT_PROFILE = ROOT / "b601_student_default.json"


@dataclass(frozen=True)
class Trial:
    """Physical identity and settings the operator freezes before the first grasp."""

    session_id: str
    object_id: str
    condition_id: str
    grasp_point: str
    support: str
    target_min_N: float
    target_max_N: float
    targets_N: tuple[float, ...]
    target_hold_s: float
    max_run_s: float
    training_budget_s: float | None
    contact_loss_threshold_N: float
    contact_loss_s: float
    proposal_limit_deg_s: float | None
    residual_limit_deg_s: float | None

    def __post_init__(self):
        for identity in (self.session_id, self.object_id, self.condition_id, self.grasp_point, self.support):
            if not isinstance(identity, str) or not identity.strip() or identity == "unspecified":
                raise ValueError(
                    "Record the session, object, contact, grasp point and support before startup"
                )
        durations = [self.max_run_s, self.target_hold_s]
        if self.training_budget_s is not None:
            durations.append(self.training_budget_s)
        for value in durations:
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("Set positive, finite segment and run durations")
        if not isinstance(self.targets_N, (list, tuple)) or not self.targets_N:
            raise ValueError("Specify the ordered target schedule in newtons")

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if data.pop("schema", None) != "b601.cerebellum_trial/1":
            raise ValueError("Unsupported independent feedback trial profile")
        return cls(**data)


def write_json(path, data):
    path.write_text(
        json.dumps(data, default=str, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def student_profile(config):
    """Reuse the default real-data GRU and its existing inference and coordinate contract."""
    pinned = json.loads(STUDENT_PROFILE.read_text(encoding="utf-8"))
    if pinned.get("schema") != 1 or pinned.get("mode") != "student":
        raise ValueError("Unsupported pinned Student profile")
    calibration = config.b601.control.calibration_file if config.backend == "b601" else None
    coordinate = (
        "mock_stage10"
        if calibration is None
        else ("b601_calibration_sha256:" + hashlib.sha256(Path(calibration).read_bytes()).hexdigest())
    )
    return StudentDeploymentConfig(
        checkpoint=ROOT / pinned["checkpoint"],
        history_contract="causal_contact_observation_v1",
        coordinate_token=coordinate,
        history_max_gap_ms=config.safety.max_dt_s * 1000,
        isolated_forward=calibration is not None,
        checkpoint_sha256=pinned["sha256"],
    )


def effective_profile(args, base, trial):
    """Resolve the exact settings consumed by RLSession, using the original protection profile."""
    training = args.method in TRAINING
    residual = args.method in {"train-residual", "sac"}
    if training and trial.training_budget_s is None:
        raise ValueError("Choose a finite budget for this new interaction segment")
    if args.method == "train-residual" and trial.residual_limit_deg_s is None:
        raise ValueError("Confirm a residual speed limit from the contact diagnostic")
    if args.method == "adaptive-ip" and args.adaptive is None:
        raise ValueError("Choose the independently measured adaptive I-P calibration")
    if (args.method == "sac") != (args.checkpoint is not None):
        raise ValueError("Use a frozen deployment checkpoint with the sac method")
    if args.resume is not None and not training:
        raise ValueError("A training resume is only used for train-sac or train-residual")
    if (training or args.method in {"bc", "sac", "student"}) and trial.proposal_limit_deg_s is None:
        raise ValueError("Confirm the allowed learned proposal speed in the trial profile")
    if args.config is None:
        if base.backend == "b601" and (training or args.method in {"bc", "sac"}):
            raise ValueError(
                "Use --config with the original BC or deployment observation and action settings"
            )
        config = replace(
            RLConfig(),
            action=ActionScale(
                opening_deg_s=base.safety.max_open_speed_deg_s,
                closing_deg_s=base.safety.max_close_speed_deg_s,
            ),
        )
    else:
        config = RLConfig.load(args.config)
    if base.backend == "fake" and args.config is None:
        config = replace(
            config,
            action=replace(config.action, learning_scale_deg_s=1.0, policy_limit_deg_s=8.0),
            model=ModelConfig(gru_width=8, state_widths=(8,), actor_widths=(8,), critic_widths=(8,)),
            sac=SACConfig(batch_size=4, warmup_updates=2, exploration_std=0.15),
            session=replace(config.session, learner_device="cpu", replay_capacity=512),
        )
    config = replace(
        config,
        reward=replace(config.reward, interval_clock="decision_v3"),
        session=replace(
            config.session,
            frozen_only=not training,
            evaluation_targets_N=trial.targets_N,
            target_min_N=trial.target_min_N,
            target_max_N=trial.target_max_N,
            training_budget_s=trial.training_budget_s if training else config.session.training_budget_s,
            evaluation_rounds=1,
            evaluation_hold_s=trial.target_hold_s,
            target_hold_s=trial.target_hold_s,
            proposal_limit_deg_s=trial.proposal_limit_deg_s,
            residual_limit_deg_s=trial.residual_limit_deg_s if residual else None,
            contact_loss_threshold_N=trial.contact_loss_threshold_N,
            contact_loss_s=trial.contact_loss_s,
        ),
    )
    if trial.max_run_s <= (
        trial.training_budget_s if training else trial.target_hold_s * len(trial.targets_N)
    ):
        raise ValueError(
            "Leave time for the explicit approach and alignment before the trial or training block"
        )
    if base.duration_s is not None and base.backend == "b601" and trial.max_run_s > base.duration_s:
        raise ValueError("The trial runtime exceeds the reviewed B601 profile limit")
    profile = replace(
        base,
        duration_s=trial.max_run_s,
        initial_mode="approach",
        runtime=replace(base.runtime, object_id=trial.object_id, contact_condition_id=trial.condition_id),
        student=student_profile(base) if args.method == "student" else None,
        rl=RLDeploymentConfig(
            settings=args.output / "effective_settings.json",
            bc_checkpoint=args.bc,
            deployment_checkpoint=args.checkpoint,
            resume_checkpoint=args.resume,
            adaptive_settings=args.adaptive,
            legacy_deployment_sha256=args.legacy_sha256,
        ),
    )
    config.validate_profile(profile)
    return profile, config


class Operator:
    def __init__(self):
        self.stop = threading.Event()
        self.inbox = queue.Queue(maxsize=1)
        self.latest = self.result = self.error = self.shutdown = None
        self.last_request = None
        self.operator_aborted = False
        self.preload_waits = []

    def abort(self):
        self.operator_aborted = True
        self.stop.set()

    def post(self, command):
        self.inbox.put_nowait(("rl_command", command))

    def take(self):
        try:
            command = self.inbox.get_nowait()
        except queue.Empty:
            return None
        self.last_request = command[1]
        return command


def attempt_outcome(live, method, operator_error):
    if live.error or operator_error or not (live.result or {}).get("valid"):
        return "failed"
    if live.operator_aborted:
        return "operator_abort"
    status = ((live.result or {}).get("rl_final") or {}).get("rl") or {}
    if method in TRAINING and status.get("interaction_steps", 0) > 0:
        saved = status.get("saved") or {}
        if (
            saved.get("deployment_path")
            and not saved.get("interrupted")
            and saved.get("new_replay_transitions", 0) > 0
        ):
            return "training_segment_saved"
    if method in EVALUATIONS and status.get("evaluation_completed"):
        return "frozen_sequence_completed"
    return "planned_truncation" if live.last_request == "finish" else "window_ended_incomplete"


def ready(row):
    return row.get("phase") == "FORCE_TRACK" and not row.get("contact_alignment_pending")


def pilot_takeover(live, method, profile):
    """Use the common measured preload and the normal frozen shadow and takeover commands."""

    def request_after_preload(command, *, shadow_key=None):
        requested = time.perf_counter_ns()
        wait = {"command": command, "requested_ns": requested, "settled": False}
        live.preload_waits.append(wait)

        def settled(row):
            since = (row.get("rl") or {}).get("preload_since_ns")
            return since is not None and (
                row["decision_anchor_ns"] - max(since, requested) >= profile.settle_ms * 1_000_000
            )

        try:
            wait_for(live, settled, timeout_s=12)
            wait["settled"] = True
        finally:
            wait["ended_ns"] = time.perf_counter_ns()

        version = live.latest["command_version"]
        live.post(command)

        def acknowledged(row):
            if row.get("command_version") is None or row["command_version"] <= version:
                return False
            status = row.get("rl") or {}
            if error := status.get("request_error"):
                wait["rejected"] = error
                raise RuntimeError(f"{command} rejected by Owner: {error}")
            expected = "shadow" if shadow_key else command
            if status.get("requested_stage") != expected or (shadow_key and not status.get(shadow_key)):
                return False
            wait["observed_command_version"] = row["command_version"]
            wait["observed_tick_id"] = row["tick_id"]
            return True

        wait_for(live, acknowledged)

    if method in {"bc", "sac"}:
        key = "shadow_bc_verified" if method == "bc" else "shadow_deployment_verified"
        request_after_preload("shadow_bc" if method == "bc" else "shadow", shadow_key=key)
    request_after_preload(EVALUATIONS[method])


def console(live, worker, method, pilot_profile=None):
    training = method in TRAINING
    commands = {"finish": "finish", "disturb": "mark_disturbance"}
    if training:
        commands.update(shadow="shadow_bc", bc="bc", train="train", actor="enable_actor")
        commands["shadow-training"] = "shadow_training"
    else:
        commands.update(start=EVALUATIONS[method])
        if method in {"bc", "sac"}:
            commands["shadow"] = "shadow_bc" if method == "bc" else "shadow"
    prefix = "status, abort, " if pilot_profile is None else "status, abort, pilot-start, "
    print("Commands: " + prefix + ", ".join(commands), flush=True)
    inbox = queue.Queue()

    def read_input():
        while worker.is_alive():
            try:
                command = input("> ").strip().lower()
            except EOFError:
                command = "abort"
            if command == "abort":
                live.abort()
                return
            inbox.put(command)

    threading.Thread(target=read_input, daemon=True).start()
    while worker.is_alive() and not live.stop.is_set():
        try:
            command = inbox.get(timeout=0.1)
        except queue.Empty:
            continue
        row = live.latest or {}
        if command in {"start", "pilot-start"} and pilot_profile is not None and not training:
            pilot_takeover(live, method, pilot_profile)
        elif command == "status":
            keys = (
                "phase",
                "decision_anchor_ns",
                "contact_alignment_pending",
                "force_target_effective_N",
                "force_left_N",
                "force_right_N",
                "q_measured_deg",
                "q_prev_sent_deg",
                "q_sent_deg",
                "rl",
                "failure_reason",
            )
            print(json.dumps({key: row.get(key) for key in keys}, ensure_ascii=False, default=str))
        elif command in commands:
            if command not in {"finish", "disturb"} and not ready(row):
                print(
                    "Wait for the supported contact and the alignment submission before selecting feedback."
                )
                continue
            try:
                live.post(commands[command])
            except queue.Full:
                print("The previous Owner request is still queued. Check status.")
        elif command:
            print("Unknown command")


def exercise_mock(live, method):
    wait_for(live, ready)
    if method in TRAINING or method in {"bc", "sac"}:
        shadow = "shadow" if method == "sac" else "shadow_bc"
        live.post(shadow)
        key = "shadow_deployment_verified" if method == "sac" else "shadow_bc_verified"
        wait_for(live, lambda row: row.get("rl", {}).get(key))
    if method in TRAINING:
        if (live.latest or {}).get("rl", {}).get("training_shadow_required"):
            live.post("shadow_training")
            wait_for(live, lambda row: row.get("rl", {}).get("training_shadow_verified"))
        live.post("bc")
        wait_for(live, lambda row: row.get("rl", {}).get("bc_submitted"))
        live.post("train")
        wait_for(
            live,
            lambda row: row.get("rl", {}).get("requested_stage") == "train" and row["rl"].get("critic_ready"),
        )
        live.post("enable_actor")
        wait_for(
            live,
            lambda row: (
                row.get("rl", {}).get("actor_updates_enabled")
                and (row["rl"].get("learner") or {}).get("actor_updates", 0) > 0
            ),
        )
    else:
        live.post(EVALUATIONS[method])
        wait_for(live, lambda row: row.get("rl", {}).get("evaluation_index") == 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check", action="store_true", help="read and warm configured models without any device I/O"
    )
    mode.add_argument(
        "--hardware", action="store_true", help="require on-site confirmation before opening the Owner"
    )
    mode.add_argument(
        "--mock", action="store_true", help="software rehearsal on the existing in-memory gripper"
    )
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--settings", type=Path, help="reviewed B601 I-P settings")
    parser.add_argument(
        "--trial", type=Path, help="completed trial profile with operator-supplied force targets"
    )
    parser.add_argument("--pilot-site", type=Path, help="preregistered disturbance cues and recovery windows")
    parser.add_argument(
        "--config", type=Path, help="source RL settings matching the BC/deployment checkpoint"
    )
    parser.add_argument(
        "--bc", type=Path, help="supervised checkpoint, or the exact parent of a residual checkpoint"
    )
    parser.add_argument("--checkpoint", type=Path, help="frozen SAC deployment checkpoint")
    parser.add_argument("--legacy-sha256", help="reviewed SHA256 for a historical physical SAC diagnosis")
    parser.add_argument("--resume", type=Path, help="full Stage 10 training checkpoint")
    parser.add_argument("--adaptive", type=Path, help="adaptive I-P calibration from development contacts")
    parser.add_argument(
        "--output", type=Path, required=True, help="new directory for this independent trial or segment"
    )
    args = parser.parse_args()
    source = require_source_tree(ROOT)
    args.output = args.output.resolve()
    if args.output.exists():
        parser.error("Use a new output directory for each attempted grasp or training segment")
    try:
        if args.mock:
            base, mock_profile = mock_setup(args.output)
            base = replace(base, trace_root=args.output / "trace", startup_timeout_s=6, shutdown_timeout_s=6)
            trial = Trial(
                "mock",
                "mock_fixture",
                "supported",
                "mock",
                "mock",
                0.8,
                1.6,
                (1, 1.25, 1),
                0.6,
                12,
                3.0,
                0.2,
                0.15,
                8.0,
                1.0,
            )
        else:
            if args.settings is None or args.trial is None:
                parser.error("Use --settings and --trial for --check and --hardware")
            values, enabled, calibration_path = read_settings(args.settings)
            calibration = B601GripperCalibration.load(calibration_path)
            base = build_config(values, enabled, calibration, args.output / "trace", initial_mode="approach")
            trial = Trial.load(args.trial)
        pilot_evidence = {}
        pilot_profile = None
        if args.pilot_site is not None:
            from first_round_physical import check_disturbances, field_file
            from stage9b_probe import hardware_setup

            if args.method not in EVALUATIONS:
                raise ValueError("The first-round field plan is for frozen comparisons")
            source_bytes = args.pilot_site.read_bytes()
            site = json.loads(source_bytes.decode("utf-8-sig"))
            if args.hardware and site.get("source") != "onsite":
                raise ValueError("Hardware needs an on-site disturbance plan")
            check_disturbances(site, asdict(trial))
            if args.mock:
                pilot_profile = mock_profile
            elif args.hardware or site.get("disturbance_mode") == "target_steps_only":
                _, pilot_profile = hardware_setup(
                    args.settings, field_file(site, args.pilot_site.parent, "probe_profile"), args.output
                )
            pilot_evidence = {
                "preload_profile_source": pilot_profile.source if pilot_profile else None,
                "pilot_site_sha256": hashlib.sha256(source_bytes).hexdigest(),
                "pilot_slot": args.output.name,
                "disturbance_plan": site["disturbance_plan"],
                "pilot_input_sha256": {
                    key: hashlib.sha256(
                        field_file(site, args.pilot_site.parent, key).read_bytes()
                    ).hexdigest()
                    for key in ("settings", "probe_profile", "trial", "adaptive_ip", "scoring_protocol")
                    if site.get(key)
                },
            }
        profile, config = effective_profile(args, base, trial)
        if args.mock and args.bc is None and args.method in TRAINING | {"bc"}:
            args.output.mkdir(parents=True, exist_ok=False)
            args.bc = args.output / "mock_bc.pt"
            actor = Actor(
                config.model, action_scale=config.action if config.action.policy_limit_deg_s else None
            )
            actor.mean.weight.data.zero_()
            actor.mean.bias.data.zero_()
            save_policy(
                args.bc,
                actor,
                Normalization.identity(),
                config.action,
                observation_contract={
                    "schema": "force_rl_native_history_v1",
                    "source": "mock_only",
                    "observation": asdict(config.observation),
                    "history_features": HISTORY_FEATURES,
                    "state_features": STATE_FEATURES,
                },
            )
            profile = replace(profile, rl=replace(profile.rl, bc_checkpoint=args.bc))
        if args.method == "bc" and args.bc is None:
            raise ValueError("Use --bc to select the supervised checkpoint")
        session = RLSession(profile, preflight=True, config=config, adaptive_estimator=local_slope)
        student_sha = None
        if profile.student is not None:
            inference = load_inference(
                profile.student.checkpoint, history_contract=profile.student.history_contract
            )
            student_sha = inference.identity["sha256"]
            if student_sha != profile.student.checkpoint_sha256:
                raise ValueError("Pinned real-data GRU checkpoint SHA256 mismatch")
        if args.resume is not None and not args.resume.is_file():
            raise ValueError("Training resume checkpoint does not exist")
    except (TypeError, ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    plan = {
        "schema": "b601.cerebellum_receipt/1",
        "source": source,
        "backend": base.backend,
        "method": args.method,
        "trial": asdict(trial),
        "control_hz": 50,
        "native_force_hz": 400,
        "reward_version": config.reward.version,
        "interaction_contract": session.interaction_contract,
        "learner_enabled": not session.frozen,
        "bc_sha256": session.bc_digest,
        "student_sha256": student_sha,
        "deployment": None if session.deployment is None else session.deployment.version,
        "startup_preload_N": profile.teacher.force_target_N,
        **pilot_evidence,
    }
    if args.check:
        plan["effective_config"] = {"owner": asdict(profile), "rl": config.document()}
        if session.adaptive is not None:
            plan["effective_config"]["adaptive_ip"] = asdict(session.adaptive.config)
    print(json.dumps(plan, ensure_ascii=False, indent=2, default=str), flush=True)
    if args.check:
        return
    if (
        args.hardware
        and input("Confirm supported object, clearance, reviewed limits and stop. Type SUPPORT: ")
        != "SUPPORT"
    ):
        return
    args.output.mkdir(parents=True, exist_ok=args.mock and args.bc == args.output / "mock_bc.pt")
    config.save(profile.rl.settings)
    write_json(args.output / "trial.json", plan)
    live = Operator()

    def execute():
        try:
            preload = PilotPreload(pilot_profile, profile.safety.max_dt_s) if pilot_profile else None
            live.result = run(profile, live=live, adaptive_estimator=local_slope, pilot_preload=preload)
        except Exception as error:
            live.error = error

    worker = threading.Thread(target=execute, name="cerebellum-supervisor")
    supervisor_start_ns = time.perf_counter_ns()
    worker.start()
    operator_error = None
    try:
        if args.mock and pilot_profile is not None:
            pilot_takeover(live, args.method, pilot_profile)
        elif args.mock:
            exercise_mock(live, args.method)
        else:
            console(live, worker, args.method, pilot_profile)
        while worker.is_alive():
            worker.join(0.1)
    except KeyboardInterrupt:
        live.abort()
        while worker.is_alive():
            worker.join(0.1)
    except Exception as error:
        operator_error = repr(error)
        live.stop.set()
        while worker.is_alive():
            worker.join(0.1)
    outcome = attempt_outcome(live, args.method, operator_error)
    write_json(
        args.output / "run_receipt.json",
        {
            "outcome": outcome,
            "run": live.result,
            "error": None if live.error is None else repr(live.error),
            "operator_error": operator_error,
            "shutdown": live.shutdown,
            **(
                {"supervisor_start_ns": supervisor_start_ns, "preload_waits": live.preload_waits}
                if pilot_profile
                else {}
            ),
        },
    )
    if (profile.trace_root / "manifest.json").is_file():
        export_report([profile.trace_root], args.output / "report")
    if outcome == "failed":
        raise SystemExit(1)
    if outcome not in {"training_segment_saved", "frozen_sequence_completed"}:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
