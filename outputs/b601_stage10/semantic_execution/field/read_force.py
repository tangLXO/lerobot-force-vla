"""Read this station's X518 channels using the saved B601 mapping. No motor or Owner connection."""

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from lerobot.force_control.tuning import parse_values, read_settings, sensor_config
from lerobot.sensors.x518 import X518Sensor
from lerobot.sensors.x518.diagnostics import summarize_capture


def main():
    """Save the mapped native samples and their timing from a short read-only interval."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", required=True, type=Path)
    parser.add_argument("--check", action="store_true", help="display the file-derived source map only")
    parser.add_argument("--duration-s", type=float, default=2)
    parser.add_argument("--output", type=Path, help="new evidence JSON for a live read")
    args = parser.parse_args()
    if not math.isfinite(args.duration_s) or not 0 < args.duration_s <= 10:
        parser.error("Use a diagnostic window in (0, 10] seconds")
    values, enabled, _ = read_settings(args.settings)
    config = sensor_config(parse_values(values, enabled))
    result = {
        "settings_sha256": hashlib.sha256(args.settings.read_bytes()).hexdigest(),
        "sensor_config": asdict(config),
        "physical_condition": "operator_to_annotate",
        "motor_opened": False,
    }
    if args.check:
        print(json.dumps(result, indent=2))
        return
    if args.output is None:
        parser.error("Supply a new --output file to retain attempted acquisition")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as out:
        rows = []
        result["samples"] = rows
        sensor = X518Sensor(config)
        subscription = None
        try:
            sensor.connect()
            subscription = sensor.subscribe(config.resolve_recorder_queue_capacity())
            start = time.perf_counter_ns()
            stop = start + round(args.duration_s * 1e9)
            result.update(start_ns=start, planned_end_ns=stop)
            while time.perf_counter_ns() < stop:
                sample = subscription.get(timeout=1.0)
                if start <= sample.timestamp_ns <= stop:
                    rows.append(asdict(sample))
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                if subscription is not None:
                    sensor.unsubscribe(subscription)
                if sensor.has_resources:
                    sensor.disconnect()
            except Exception as exc:
                result["cleanup_error"] = f"{type(exc).__name__}: {exc}"
            result["resources_released"] = not sensor.has_resources
            result["overflow"] = subscription.overflow_count if subscription is not None else None
            result["timing"] = summarize_capture(rows, target_hz=config.sample_rate_hz)
            result["force_N"] = {}
            for key in config.channels:
                data = [s["values"][key] for s in rows if s["is_valid"]]
                if data:
                    p05, median, p95 = map(float, np.percentile(data, [5, 50, 95]))
                    result["force_N"][key] = {
                        "p05": p05,
                        "median": median,
                        "p95": p95,
                        "min": min(data),
                        "max": max(data),
                    }
            json.dump(result, out, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in result.items() if k not in {"samples", "sensor_config"}}, indent=2))
    if (
        not result["force_N"]
        or "error" in result
        or "cleanup_error" in result
        or not result["resources_released"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
