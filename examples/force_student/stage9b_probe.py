"""Run a supported-contact diagnostic through the existing FORCE_POS Teacher bench."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import queue
import threading
import time
import uuid
from dataclasses import asdict, replace
from pathlib import Path

from lerobot.force_control.config import SafetyConfig, TeacherConfig
from lerobot.force_control.contact_probe import DIRECTIONS, ContactProbe, ContactProbeProfile, ProbeRequest
from lerobot.force_control.runtime import RuntimeConfig
from lerobot.force_control.source_binding import require_source_tree
from lerobot.force_control.tuning import build_config, read_settings
from lerobot.robots.rebot_b601_follower.calibration import B601GripperCalibration
from lerobot.scripts.lerobot_force_teacher import ForceTeacherRunConfig, run

ROOT = Path(__file__).resolve().parents[2]


class ProbeOperator:
    """Same live intent interface as the tuner, with a pre-submission registration journal."""

    def __init__(self, root, profile, close_sign, match_group):
        self.root = root
        self.contact_probe = ContactProbe(profile)
        self.close_sign = close_sign
        self.match_group = match_group
        self.stop = threading.Event()
        self.latest = None
        self.inbox = queue.Queue(maxsize=1)
        self.shutdown = None
        self.result = None
        self.error = None

    def take(self):
        try:
            return self.inbox.get_nowait()
        except queue.Empty:
            return None

    def post(self, kind, value=None):
        self.inbox.put_nowait((kind, value))

    def register(self, action):
        row = self.latest or {}
        probe = row.get("probe") or {}
        request_id = uuid.uuid4().hex
        now = time.perf_counter_ns()
        entry = {
            "request_id": request_id,
            "action": action,
            "known_at_ns": now,
            "match_group": self.match_group,
        }
        request = None
        if not probe.get("ready") or row.get("phase") != "POSITION_HOLD" or self.stop.is_set():
            entry["operator_rejection"] = "owner_not_ready"
        elif self.inbox.full():
            entry["operator_rejection"] = "owner_command_queue_busy"
        else:
            request = ProbeRequest.issue(
                self.contact_probe.profile,
                request_id=request_id,
                action=action,
                now_ns=now,
                base_deg=probe["q_base_deg"],
                close_sign=self.close_sign,
                match_group=self.match_group,
            )
            entry.update(asdict(request))
        with (self.root / "probe_requests.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
            file.flush()
            os.fsync(file.fileno())
        if request is None:
            raise RuntimeError(
                f"{entry['operator_rejection']}. Use status to check the preload and owner state."
            )
        self.post("contact_probe", request)
        return request_id


def mock_setup(root):
    """Numbers here describe only the existing synthetic plant and must never drive hardware."""
    profile = ContactProbeProfile(
        source="mock",
        calibration_id="existing_fake_plant",
        object_id="mock_fixture",
        condition_id="single_supported_mock",
        grasp_point="mock_joint",
        support="fixed mock fixture",
        preload_N=1.0,
        start_limits={
            "left_N": (0.97, 1.03),
            "right_N": (0.97, 1.03),
            "measured_close_deg": (1.97, 2.03),
            "trend_left_N_s": (-0.32, 0.32),
            "trend_right_N_s": (-0.32, 0.32),
            "lead_deg": (-0.02, 0.02),
        },
        match_max_span={
            "left_N": 0.025,
            "right_N": 0.025,
            "measured_close_deg": 0.025,
            "trend_left_N_s": 0.35,
            "trend_right_N_s": 0.35,
            "lead_deg": 0.018,
        },
        motor_angle_deg=(1.5, 2.5),
        ceiling_left_N=1.5,
        ceiling_right_N=1.5,
        step_deg=0.12,
        minimum_distinct_command_deg=0.08,
        receipt_tolerance_deg=0.00001,
        angle_resolution_deg=0.001,
        force_label_tolerance_ms=4,
        position_label_tolerance_ms=10,
        hold_ms=340,
        dispatch_ms=160,
        settle_ms=220,
        recovery_timeout_ms=1100,
    )
    config = ForceTeacherRunConfig(
        allow_motion=True,
        explicit_arm=True,
        close_sign=1,
        duration_s=15,
        teacher=TeacherConfig.fake(
            ki_deg_per_N_s=7.0,
            gripper_follow_speed_deg_s=5.0,
            contact_force_threshold_N=0.5,
        ),
        safety=SafetyConfig.fake(
            max_close_speed_deg_s=20.0,
            max_open_speed_deg_s=20.0,
            acceleration_limit_deg_s2=None,
        ),
        runtime=RuntimeConfig(
            object_id=profile.object_id,
            contact_condition_id=profile.condition_id,
        ),
        trace_root=root / "stream",
        fake_sample_rate_hz=400,
    )
    return config, profile


def hardware_setup(settings, profile_file, root):
    content = json.loads(profile_file.read_text(encoding="utf-8-sig"))
    if content.pop("schema", None) != "b601.contact_probe/1":
        raise ValueError("Unknown contact probe profile schema")
    profile = ContactProbeProfile(**content)
    profile.validate()
    if profile.source != "onsite_calibration":
        raise ValueError("B601 requires a site-calibrated profile")
    values, enabled, calibration_path = read_settings(settings)
    calibration = B601GripperCalibration.load(calibration_path)
    config = build_config(values, enabled, calibration, root / "stream", initial_mode="force")
    if config.runtime.control_hz != 50 or config.sensors[config.runtime.force_instance].sample_rate_hz != 400:
        raise ValueError("Confirm 50 Hz Owner and 400 Hz force acquisition in the saved settings")
    profile.check_controller(config.teacher, config.safety)
    config = replace(
        config,
        runtime=replace(
            config.runtime, object_id=profile.object_id, contact_condition_id=profile.condition_id
        ),
    )
    return config, profile


def nominal_probe_budget(config, profile):
    """Show nominal single-tick limits before startup; Safety still uses the measured dt."""
    safety = config.safety
    dt = 1 / config.runtime.control_hz
    rate_step = min(safety.max_open_speed_deg_s, safety.max_close_speed_deg_s) * dt
    acceleration_step = None
    if safety.acceleration_limit_deg_s2 is not None:
        acceleration_step = safety.acceleration_limit_deg_s2 * dt**2
    nominal_step = min(rate_step, acceleration_step) if acceleration_step is not None else rate_step
    return {
        "nominal_speed_step_limit_deg": rate_step,
        "nominal_acceleration_step_limit_from_rest_deg": acceleration_step,
        "chosen_step_fits_nominal_limits": profile.step_deg <= nominal_step,
        "minimum_decision_to_hold_deadline_ms": profile.hold_ms - profile.dispatch_ms,
    }


def wait_for(live, predicate, timeout_s=8):
    deadline = time.monotonic() + timeout_s
    while live.error is None and live.result is None and time.monotonic() < deadline:
        if predicate(live.latest or {}):
            return
        time.sleep(0.005)
    row = live.latest or {}
    raise RuntimeError(
        f"Expected Owner state was not reached: {live.error or row.get('probe_event') or row.get('probe')}"
    )


def exercise_three_directions(live):
    wait_for(live, lambda row: row.get("phase") == "FORCE_TRACK" and abs(row["force_mean_N"] - 1) < 0.002)
    register_triplet(live)


def register_triplet(live):
    """Use the normal preregistration, per-action readiness and recovery checks."""
    live.post("probe_lock")
    for action in ("hold", "open", "close"):
        wait_for(live, lambda row: row.get("probe", {}).get("ready"))
        request_id = live.register(action)
        wait_for(
            live, lambda row, request_id=request_id: row.get("probe", {}).get("request_id") == request_id
        )
        wait_for(live, lambda row: row.get("probe", {}).get("ready"))
    live.post("release_and_finish")


def site_triplet(live, *, rematch=False):
    """Wait for a settled, measured preload before the operator's hold/open/close sequence."""
    profile = live.contact_probe.profile
    stable_since = None
    starts = []

    def matches(values):
        # Leave a margin for the one-tick interval between dispatch and actual submission.
        return all(
            max([value, *(s[k] for s in starts)]) - min([value, *(s[k] for s in starts)])
            <= profile.match_max_span[k] * 0.75
            for k, value in values.items()
        )

    def stable(row):
        nonlocal stable_since
        q = row.get("q_measured_deg")
        sent = row.get("q_sent_deg")
        at = row.get("decision_anchor_ns")
        if any(v is None for v in (q, sent, at)) or row.get("phase") != "FORCE_TRACK":
            stable_since = None
            return False
        sign = live.close_sign
        values = {
            "left_N": row.get("force_left_N"),
            "right_N": row.get("force_right_N"),
            "measured_close_deg": sign * q,
            "lead_deg": sign * (sent - q),
        }
        low, high = profile.motor_angle_deg
        margin = profile.step_deg + profile.receipt_tolerance_deg
        if (
            row.get("send_status") != "submitted"
            or row.get("clip_flags")
            or row.get("safety_override")
            or not (low + margin <= sent <= high - margin)
            or not all(v is not None and live.contact_probe.in_start_band(k, v) for k, v in values.items())
            or (
                rematch
                and (
                    not matches(values)
                    or abs(row["force_mean_N"] - profile.preload_N)
                    > min(profile.match_max_span[k] for k in ("left_N", "right_N")) / 3
                )
            )
        ):
            stable_since = None
            return False
        if stable_since is None:
            stable_since = at
        return at - stable_since >= profile.settle_ms * 1_000_000

    if not rematch:
        wait_for(live, stable, timeout_s=12)
        register_triplet(live)
        return
    for action in ("hold", "open", "close"):
        if starts:
            live.post("resume")
        stable_since = None
        wait_for(live, stable, timeout_s=10)
        live.post("probe_lock")
        wait_for(live, lambda row: (p := row.get("probe") or {}).get("ready") and matches(p["start_state"]))
        request_id = live.register(action)

        def capture_origin(row, request_id=request_id):
            probe = row.get("probe") or {}
            if (
                probe.get("request_id") != request_id
                or probe.get("stage") != "hold"
                or row.get("send_status") != "submitted"
                or not probe.get("registered_start_state")
            ):
                return False
            starts.append(probe["registered_start_state"])
            return True

        wait_for(live, capture_origin)
        wait_for(live, lambda row: (row.get("probe") or {}).get("ready"))
    live.post("release_and_finish")


def console(live, worker):
    print(
        "Commands: status, lock, open, close, hold, triplet, matched-triplet, resume, release, abort. Ctrl+C also aborts.",
        flush=True,
    )
    inbox = queue.Queue()

    def read_input():
        while worker.is_alive():
            try:
                command = input("> ").strip().lower()
            except EOFError:
                command = "abort"
            if command == "abort":
                live.stop.set()
                inbox.put(command)
                return
            inbox.put(command)

    threading.Thread(target=read_input, daemon=True).start()
    while worker.is_alive():
        try:
            command = inbox.get(timeout=0.1)
        except queue.Empty:
            continue
        try:
            if command == "abort":
                live.stop.set()
                return
            if command in ("triplet", "matched-triplet"):
                try:
                    site_triplet(live, rematch=command == "matched-triplet")
                except Exception:
                    live.stop.set()
                    raise
                return
            if command in DIRECTIONS:
                print("Registered", live.register(command), flush=True)
            elif command == "status":
                row = live.latest or {}
                keys = (
                    "phase",
                    "force_left_N",
                    "force_right_N",
                    "q_measured_deg",
                    "q_sent_deg",
                    "probe",
                    "probe_event",
                    "probe_terminal",
                    "failure_reason",
                )
                print(json.dumps({key: row.get(key) for key in keys}, indent=2, ensure_ascii=False))
            elif command in ("lock", "resume", "release"):
                live.post(
                    {"lock": "probe_lock", "resume": "resume", "release": "release_and_finish"}[command]
                )
                if command == "release":
                    return
            elif command:
                print("Unknown command", flush=True)
        except (RuntimeError, OSError, queue.Full) as error:
            if command in ("triplet", "matched-triplet"):
                raise
            print(str(error) or type(error).__name__, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Only validate the site profile and settings")
    mode.add_argument(
        "--hardware", action="store_true", help="Use the B601 only after in-person confirmation"
    )
    mode.add_argument("--mock", action="store_true", help="Three short attempts on the existing fake plant")
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--session-id")
    parser.add_argument("--match-group", default="supported_preload")
    parser.add_argument("--split", choices=("dev", "train", "oracle_calibration"), default="dev")
    args = parser.parse_args()
    if not args.mock and (args.settings is None or args.profile is None):
        parser.error("Use --settings and --profile with --check/--hardware")
    if args.mock and args.split != "dev":
        parser.error("Mock traces are for development readback")
    if not args.match_group.strip():
        parser.error("Use a nonempty match group")
    source = require_source_tree(ROOT)
    try:
        config, profile = (
            mock_setup(args.output) if args.mock else hardware_setup(args.settings, args.profile, args.output)
        )
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    if args.check:
        print(
            json.dumps(
                {
                    "backend": config.backend,
                    "code_source": source,
                    "profile": asdict(profile),
                    "nominal_probe_budget": nominal_probe_budget(config, profile),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return
    # Check the report dependency before any motion; import the evaluator only after teardown.
    if importlib.util.find_spec("matplotlib") is None:
        parser.error("Use uv run --no-sync --with matplotlib to enable the automatic report")
    if args.hardware:
        if not args.session_id or not args.session_id.strip():
            parser.error("Use --session-id to identify this physical session")
        print(f"ID 7 FORCE_POS on {config.b601.port}. Object {profile.object_id}. Support {profile.support}.")
        print(json.dumps(nominal_probe_budget(config, profile), ensure_ascii=False))
        response = input(
            "Confirm the supported fixture, clearance, directions, reviewed limits and stop are ready. Type SUPPORT to arm Teacher: "
        )
        if response != "SUPPORT":
            return
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "probe_requests.jsonl").touch(exist_ok=False)
    (args.output / "session.json").write_text(
        json.dumps(
            {
                "schema": "b601.contact_probe.session/1",
                "backend": config.backend,
                "source": source,
                "session_id": args.session_id or f"mock-{uuid.uuid4().hex}",
                "split": args.split,
                "match_group": args.match_group,
                "profile": asdict(profile),
                "started_ns": time.perf_counter_ns(),
                "support_confirmation": "operator_confirmed_before_arm" if args.hardware else "mock_fixture",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    live = ProbeOperator(args.output, profile, config.close_sign, args.match_group)

    def execute():
        try:
            live.result = run(config, live=live)
        except Exception as error:
            live.error = error

    worker = threading.Thread(target=execute, name="probe-supervisor")
    worker.start()
    operator_error = None
    try:
        if args.mock:
            exercise_three_directions(live)
        else:
            console(live, worker)
        while worker.is_alive():
            worker.join(0.1)
    except (Exception, KeyboardInterrupt) as error:
        operator_error = repr(error)
        live.stop.set()
        while worker.is_alive():
            worker.join(0.1)
    (args.output / "run_receipt.json").write_text(
        json.dumps(
            {
                "runner": live.result,
                "run_error": None if live.error is None else repr(live.error),
                "operator_error": operator_error,
                "shutdown": live.shutdown,
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    from stage9b_probe_report import generate_report

    receipt = generate_report([args.output], args.output / "report")
    print(f"Report {args.output / 'report'} | {receipt['attempt_counts']}")
    if live.error or operator_error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
