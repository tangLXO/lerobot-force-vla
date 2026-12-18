"""Record a manually moved, disabled B601 gripper and X518 on one host-monotonic clock."""

import argparse
import bisect
import hashlib
import json
import math
import queue
import statistics
import time
from dataclasses import asdict
from pathlib import Path

from lerobot.force_control.tuning import parse_values, read_settings, sensor_config
from lerobot.robots.rebot_b601_follower.readonly_transport import ReadonlyB601Transport
from lerobot.sensors.x518 import X518Sensor

NS = 1_000_000_000
SIDES = ("left.normal_force", "right.normal_force")
PHASES = ("baseline", "manual_close_hold", "manual_unload_rest")


def read_disabled(device, names, result, batch_force=None):
    """Retain the complete query, including failed and partial packets."""
    batch = device.read_feedback(names=names, max_read_duration_s=0.1)
    result["angle_batches"].append(asdict(batch))
    if not batch.is_valid or not batch.feedback or any(f.status_code != 0 for f in batch.feedback):
        raise RuntimeError(f"Missing disabled feedback or enabled drive: {batch.error}")
    gripper = next(f for f in batch.feedback if f.name == "gripper")
    if batch_force is not None:
        batch_force.gripper = gripper
    return gripper


def drain(subscription, destination):
    """Consume all available native samples, preserving invalid attempts and arrival times."""
    while True:
        try:
            destination.append(asdict(subscription.get_nowait()))
        except queue.Empty:
            return


def record(
    device,
    sensor,
    durations,
    result,
    clock=time.perf_counter_ns,
    sleep=time.sleep,
    announce=print,
    *,
    batch_force=None,
):
    """Run read queries with one serial owner and a concurrent read-only sensor subscription."""
    sub = None
    sensor_scope = sensor if batch_force is None else batch_force
    if batch_force is not None:
        result["force_resource_scope"] = "batch_subscription"
    result.update(angle_batches=[], raw_force=[], cues=[], cleanup_errors=[])
    try:
        device.open()
        mapping = device.read_mapping()
        result["mapping"] = asdict(mapping)
        if not mapping.is_valid:
            raise RuntimeError(f"Read-only mapping unavailable: {mapping.error}")
        read_disabled(device, None, result, batch_force)
        sensor_scope.connect()
        sub = sensor.subscribe(sensor.config.resolve_recorder_queue_capacity())
        first = sub.get(timeout=1)
        result["raw_force"].append(asdict(first))
        if not first.is_valid:
            raise RuntimeError(f"Initial X518 sample invalid: {first.status}")
        for phase, duration in zip(result.get("phases", PHASES), durations, strict=True):
            # Every phase cue starts only after observing a fresh disabled ID7.
            read_disabled(device, ("gripper",), result, batch_force)
            start = clock()
            end = start + round(duration * NS)
            result["cues"].append({"phase": phase, "start_ns": start, "scheduled_end_ns": end})
            announce(f"{phase}: {duration:g} s | cue_ns={start}", flush=True)
            next_poll = start
            while clock() < end:
                read_disabled(device, ("gripper",), result, batch_force)
                drain(sub, result["raw_force"])
                if sub.overflow_count:
                    raise RuntimeError("X518 subscription overflow")
                latest = result["raw_force"][-1]
                if not latest["is_valid"] or clock() - latest["arrival_timestamp_ns"] > NS:
                    raise RuntimeError("Invalid or missing X518 acquisition")
                next_poll += 20_000_000
                delay_ns = min(next_poll, end) - clock()
                if delay_ns > 0:
                    sleep(delay_ns / NS)
                else:
                    next_poll = clock()
            result["cues"][-1]["actual_end_ns"] = clock()
        read_disabled(device, None, result, batch_force)
        result["final_disabled_observed"] = True
    except (Exception, KeyboardInterrupt) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        # Close each owner even if draining or releasing the other device fails.
        if sub is not None:
            try:
                sensor.unsubscribe(sub)
                drain(sub, result["raw_force"])
                result["force_overflow"] = sub.overflow_count
            except Exception as exc:
                result["cleanup_errors"].append(f"subscription: {exc}")
        for name, resource, close in (
            ("angle", device, device.close),
            ("force", sensor_scope, sensor_scope.disconnect),
        ):
            try:
                if resource.has_resources:
                    close()
            except Exception as exc:
                result["cleanup_errors"].append(f"{name}: {exc}")
            result[f"{name}_resources_released"] = not resource.has_resources


def aligned_summary(result, close_sign, max_lag_ms):
    """Join on measured and available clocks without interpolating across missing acquisitions."""
    raw = sorted(result["raw_force"], key=lambda r: (r["arrival_timestamp_ns"], r["sequence"]))
    arrivals = [r["arrival_timestamp_ns"] for r in raw]
    rows = []
    for batch in result["angle_batches"]:
        if batch["error"] is not None or batch["missing"] or batch["completed_ns"] > batch["deadline_ns"]:
            continue
        for f in batch["feedback"]:
            if f["name"] != "gripper" or f["status_code"] != 0:
                continue
            stamp = f["receive_timestamp_ns"]
            cue = next((c for c in result["cues"] if c["start_ns"] <= stamp < c["scheduled_end_ns"]), None)
            if cue is None:
                continue
            row = {
                "phase": cue["phase"],
                "angle_receive_ns": stamp,
                "angle_seq": f["receive_sequence"],
                "q_measured_deg": f["position_deg"],
                "q_close_deg": close_sign * f["position_deg"],
                "force_usable": False,
            }
            lo = bisect.bisect_left(arrivals, stamp - round(max_lag_ms * 1e6))
            hi = bisect.bisect_right(arrivals, stamp)
            eligible = [r for r in raw[lo:hi] if 0 <= stamp - r["timestamp_ns"] <= max_lag_ms * 1e6]
            latest = max(eligible, key=lambda r: (r["timestamp_ns"], r["sequence"]), default=None)
            if latest:
                row.update(
                    force_seq=latest["sequence"],
                    force_source_ns=latest["timestamp_ns"],
                    force_arrival_ns=latest["arrival_timestamp_ns"],
                    force_usable=latest["is_valid"],
                )
                if latest["is_valid"]:
                    row.update(left_N=latest["values"][SIDES[0]], right_N=latest["values"][SIDES[1]])
            rows.append(row)
    phases = {}
    quantities = ("q_close_deg", "left_N", "right_N")
    for cue in result["cues"]:
        phase_rows = [r for r in rows if r["phase"] == cue["phase"]]
        # Terminal half avoids the intended hand transition at the cue.
        mid = (cue["start_ns"] + cue["scheduled_end_ns"]) // 2
        settled = [r for r in phase_rows if r["angle_receive_ns"] >= mid and r["force_usable"]]
        phases[cue["phase"]] = {
            "disabled_angle_rows": len(phase_rows),
            "aligned_rows": sum(r["force_usable"] for r in phase_rows),
            "terminal_half_aligned_rows": len(settled),
            "terminal_half_median": {
                key: statistics.median(r[key] for r in settled) if settled else None for key in quantities
            },
        }
    contrasts = {}
    for reference, later in (("baseline", "manual_close_hold"), ("manual_close_hold", "manual_unload_rest")):
        if all(p in phases and phases[p]["terminal_half_aligned_rows"] for p in (reference, later)):
            contrasts[f"{later}_minus_{reference}"] = {
                k: phases[later]["terminal_half_median"][k] - phases[reference]["terminal_half_median"][k]
                for k in quantities
            }
    return {
        "max_force_age_ms": max_lag_ms,
        "phase_cues_are_not_observed_hand_events": True,
        "phase_results": phases,
        "paired_median_differences": contrasts,
        "aligned": rows,
    }


def main(*, batch_force=None):
    """Run an explicitly passive acquisition or inspect the prospective file configuration."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--settings", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--phase-seconds", type=float, nargs=3, default=[4, 8, 5])
    p.add_argument(
        "--stationary", choices=PHASES, help="Record only this operator-confirmed static condition"
    )
    p.add_argument(
        "--pair-max-age-ms", type=float, default=10, help="readback join tolerance, recorded in output"
    )
    args = p.parse_args()
    if not all(math.isfinite(v) and 0 < v <= 60 for v in args.phase_seconds):
        p.error("Supply three finite observation durations, each in (0, 60] seconds")
    if not math.isfinite(args.pair_max_age_ms) or args.pair_max_age_ms <= 0:
        p.error("Use a finite positive force alignment age")
    vals, enabled, _ = read_settings(args.settings)
    vals = parse_values(vals, enabled)
    cfg = sensor_config(vals)
    result = {
        "kind": "passive_operator_contact",
        "port": vals["port"],
        "baudrate": vals["baudrate"],
        "settings_sha256": hashlib.sha256(args.settings.read_bytes()).hexdigest(),
        "sensor": asdict(cfg),
        "close_sign": vals["close_sign"],
        "phase_seconds": args.phase_seconds,
        "motor_commands": 0,
    }
    if args.check:
        print(json.dumps(result, indent=2))
        return
    if args.stationary:
        result["phases"] = [args.stationary]
        result["phase_seconds"] = [args.phase_seconds[PHASES.index(args.stationary)]]
    if args.output is None:
        p.error("Supply a new --output JSON")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as outfile:
        device = ReadonlyB601Transport(vals["port"], baudrate=vals["baudrate"])
        sensor = X518Sensor(cfg) if batch_force is None else batch_force.sensor
        if sensor.config != cfg:
            raise ValueError("Readback sensor differs from the station configuration")
        record(device, sensor, result["phase_seconds"], result, batch_force=batch_force)
        result["analysis"] = aligned_summary(result, vals["close_sign"], args.pair_max_age_ms)
        json.dump(result, outfile, indent=2, allow_nan=False)
    print(json.dumps({key: val for key, val in result["analysis"].items() if key != "aligned"}, indent=2))
    if result.get("error") or result["cleanup_errors"] or not result.get("final_disabled_observed"):
        raise SystemExit(result.get("error") or "Read or cleanup incomplete")


if __name__ == "__main__":
    main()
