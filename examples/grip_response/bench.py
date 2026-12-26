"""ID7 response batches using the normal tuner runner, Safety, Owner and BenchTrace."""

import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
import subprocess
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path

from lerobot.force_control.tuning import build_config, read_settings
from lerobot.robots.rebot_b601_follower.calibration import B601GripperCalibration
from lerobot.robots.rebot_b601_follower.readonly_transport import DEFAULT_B601_JOINTS, ReadonlyB601Transport
from lerobot.scripts.lerobot_force_teacher import run
from lerobot.sensors.x518 import X518Sensor

from .sequence import Sequence, pilot, schedule

DOC = Path("research/tasks/grip_response")


def dump(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, default=str, allow_nan=False)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def profile(settings, obj, root):
    values, enabled, calibration = read_settings(settings)
    source = json.loads((DOC / "profiles.json").read_text(encoding="utf8"))
    if sha(calibration) != source["calibration_sha256"] or sha(settings) != source["settings_sha256"]:
        raise ValueError("Review changed physical calibration or tuner setup before using this batch")
    pars = source[obj]
    values.update({key: str(v) for key, v in pars["teacher"].items()})
    values.update(target_N=str(source["target_N"]), object_id=obj, contact_condition_id="supported")
    cfg = build_config(values, enabled, B601GripperCalibration.load(calibration), root)
    cfg = replace(
        cfg,
        initial_mode="position",
        initial_position_deg=source["opening_deg"],
        initial_position_speed_deg_s=pars["open_speed_deg_s"],
    )
    cfg.validate()
    return cfg


def inspect(cfg):
    """One tuner-style query-only session, closed before handing ownership to the runner."""
    dev = ReadonlyB601Transport(cfg.b601.port, DEFAULT_B601_JOINTS[-1:], baudrate=cfg.b601.baudrate)
    sensor = X518Sensor(cfg.sensors["gripper_force"])
    feedback = []
    try:
        sensor.connect()
        lease = sensor.acquire_recorder()
        try:
            dev.open()
            mapping = dev.read_mapping(max_read_duration_s=cfg.b601.control.startup_budget_s)
            if not mapping.is_valid:
                raise RuntimeError(mapping.error)
            start = time.perf_counter_ns()
            for _ in range(20):
                batch = dev.read_feedback(max_read_duration_s=cfg.b601.control.feedback_max_age_s)
                if not batch.is_valid or lease.error:
                    raise RuntimeError(batch.error or lease.error)
                feedback.append(asdict(batch.feedback[0]))
                time.sleep(0.05)
            samples = sensor.read_window(start, time.perf_counter_ns())
            valid = [s for s in samples if s.is_valid]
            if len(valid) < 2 or lease.error:
                raise RuntimeError(lease.error or "No valid force interval")
            lr = [[s.values[f"{side}.normal_force"] for s in valid] for side in ("left", "right")]
            pmax = feedback[-1]["mapping_values"][0]
            return {
                "states": sorted({f["status_code"] for f in feedback}),
                "angle": [min(f["position_deg"] for f in feedback), max(f["position_deg"] for f in feedback)],
                "angle_bin": math.degrees(2 * pmax / 65535),
                "rate": (len(valid) - 1) * 1e9 / (valid[-1].timestamp_ns - valid[0].timestamp_ns),
                "invalid": len(samples) - len(valid),
                "zero": [sum(a) / len(a) for a in lr],
                "peak": [max(map(abs, a)) for a in lr],
                "settings": sensor.provenance["device_settings"],
                "feedback": feedback,
                "force": [asdict(s) for s in samples],
            }
        finally:
            try:
                dev.close()
            finally:
                sensor.release_recorder(lease)
    finally:
        if sensor.has_resources:
            sensor.disconnect()


class Live:
    """Supervisor status and operator stop only. The owner alone clocks the waveform."""

    def __init__(self, seq, stop_file):
        self.grip_response = seq
        self.stop = threading.Event()
        self.stop_file = stop_file
        self.shutdown = None
        self.last = None

    def take(self):
        if self.stop_file.exists() or (
            os.name == "nt" and ctypes.windll.user32.GetAsyncKeyState(27) & 0x8000
        ):
            self.stop.set()
        key = (self.latest.get("trial"), self.latest.get("response_phase"))
        if key != self.last:
            print(
                *key,
                self.latest["phase"],
                self.latest.get("q_measured_deg"),
                self.latest.get("force_mean_N"),
                flush=True,
            )
            self.last = key


def disabled(shutdown):
    r = (shutdown or {}).get("fault_disposition") or {}
    items = r.get("per_joint_results") or []
    if len(items) != 1:
        return False
    item = items[0]
    f = item.get("feedback") or {}
    return bool(
        shutdown["transport_closed"]
        and r["status"] == "submitted"
        and not r["error"]
        and r.get("disabled_feedback_observed")
        and item["name"] == "gripper"
        and item["status"] == "submitted"
        and f.get("status_code") == 0
        and not f.get("historical_only")
        and not f.get("rx_context", {}).get("inherited")
        and item["send_start_ns"] <= f["receive_timestamp_ns"] <= item["send_end_ns"]
    )


def collect(cfg, seq, folder):
    live = Live(seq, folder.parent / "STOP")
    if live.stop_file.exists():
        raise RuntimeError("Operator stop is present")
    gc.collect()
    try:
        result = run(cfg, live=live)
        dump(folder / "validation.json", result)
        # Runner cleanup also sets the shared stop event on normal quiescence.
        if seq.phase != "done" or live.latest.get("phase") == "FAULT":
            raise RuntimeError("Interrupted, do not restart automatically")
        if cfg.backend == "b601" and not disabled(live.shutdown):
            raise RuntimeError("ID7 disabled feedback not confirmed")
        print(
            "complete",
            seq.index,
            "valid",
            result["valid"],
            "errors",
            result.get("errors", [])[:4],
            flush=True,
        )
    finally:
        dump(folder / "shutdown.json", live.shutdown)
        print("disabled feedback", disabled(live.shutdown), "hardware ACK not inferred", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("check", "simulate", "inspect", "pilot", "formal"))
    ap.add_argument("obj", choices=("sponge", "bottle"))
    ap.add_argument("--settings", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--count", type=int, default=3)
    ap.add_argument("--delta", type=float)
    ap.add_argument(
        "--supervised", action="store_true", help="Operator, support, clear zone, limits and stop confirmed"
    )
    args = ap.parse_args()
    folder = args.out
    cfg = profile(args.settings, args.obj, folder / "stream")
    if args.mode == "check":
        print(cfg.teacher, cfg.safety, cfg.initial_position_deg, cfg.initial_position_speed_deg_s)
        return
    if args.mode == "inspect":
        folder.mkdir(exist_ok=False, parents=True)
        try:
            data = inspect(cfg)
        except Exception as exc:
            dump(folder / "readonly_error.json", {"error": repr(exc), "only_queries": True})
            raise
        dump(folder / "readonly.json", data)
        print({k: v for k, v in data.items() if k not in ("feedback", "force")})
        return
    sim = args.mode == "simulate"
    fractions = (0.35, 0.8)
    if args.mode == "formal":
        lock = json.loads((DOC / f"{args.obj}.json").read_text(encoding="utf8"))
        fractions = lock["fractions"]
        delta = lock["delta_deg"]
        trials = json.loads((DOC / "plan.json").read_text(encoding="utf8"))[args.obj]
        if trials != schedule(args.obj):
            raise ValueError("Randomization file and seed disagree")
    else:
        trials = pilot(args.obj)
        delta = 0.15 if sim else args.delta
    if args.start < 1 or args.count < 1 or args.start + args.count - 1 > len(trials):
        raise ValueError("Requested trials outside batch")
    trials = trials[args.start - 1 : args.start - 1 + args.count]
    if sim:
        cfg = replace(
            cfg,
            backend="fake",
            b601=None,
            sensors={},
            dry_run=True,
            allow_motion=False,
            initial_position_deg=-2,
            fake_sample_rate_hz=400,
            teacher=replace(cfg.teacher, gripper_follow_speed_deg_s=15, kp_deg_per_N=0.2, ki_deg_per_N_s=12),
            safety=replace(cfg.safety, q_max_deg=20, soft_q_max_deg=18),
        )
    elif not args.supervised or delta is None:
        ap.error("Requires the confirmed on-site conditions and pilot amplitude")
    seq = Sequence(
        trials, delta, cfg.initial_position_deg, cfg.initial_position_speed_deg_s, fractions=fractions
    )
    folder.mkdir(exist_ok=False, parents=True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dump(
        folder / "batch.json",
        {
            "commit": revision,
            "backend": cfg.backend,
            "obj": args.obj,
            "trials": trials,
            "delta_deg": delta,
            "fractions": fractions,
            "config": asdict(cfg),
            "settings_sha256": sha(args.settings),
            "calibration_sha256": sha(cfg.b601.control.calibration_file) if not sim else None,
        },
    )
    collect(cfg, seq, folder)


if __name__ == "__main__":
    main()
