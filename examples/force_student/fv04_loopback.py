"""Measure the process-start penalty on a local simulated X518. There is no robot or external host."""

import sys

# Only the comparison arm loads the training stack at module scope in the child.
if "--legacy-imports" in sys.argv[1:]:
    import fv04_approach  # noqa: F401


def main():
    import argparse
    import json
    import time
    from pathlib import Path

    from fv04_bench import revision

    from lerobot.sensors.x518 import X518ChannelConfig, X518Sensor, X518SensorConfig
    from tests.sensors.x518_fake_server import ModbusServer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--legacy-imports", action="store_true")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    code = revision()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8") as stream:
        for index in range(args.repeat):
            result = {
                "code": code,
                "legacy_imports": args.legacy_imports,
                "ordinal": index + 1,
                "hardware": False,
                "motor_commands": 0,
            }
            with ModbusServer() as server:
                config = X518SensorConfig(
                    host="127.0.0.1",
                    port=server.port,
                    expected_unit=None,
                    sample_rate_hz=400,
                    expected_sample_rate_hz=400,
                    acquisition_mode="process",
                    channels={
                        "left.normal_force": X518ChannelConfig(channel=2),
                        "right.normal_force": X518ChannelConfig(channel=1),
                    },
                )
                sensor = X518Sensor(config)
                t = time.perf_counter_ns()
                sub = None
                try:
                    sensor.connect()
                    ready = time.perf_counter_ns()
                    sub = sensor.subscribe(capacity=128)
                    first = sub.get(timeout=1)
                    if not (first.is_valid and t <= first.timestamp_ns <= first.arrival_timestamp_ns):
                        raise ValueError("Missing valid synthetic pair")
                    result.update(
                        ready_ms=(ready - t) / 1e6,
                        first_arrival_ms=(first.arrival_timestamp_ns - t) / 1e6,
                        publication_ms=(time.perf_counter_ns() - t) / 1e6,
                        first_sequence=first.sequence,
                    )
                except Exception as exc:
                    result["error"] = repr(exc)
                finally:
                    if sub is not None:
                        sensor.unsubscribe(sub)
                    if sensor.has_resources:
                        sensor.disconnect()
                    result["clean"] = not sensor.has_resources
            stream.write(json.dumps(result, sort_keys=True) + "\n")
            stream.flush()
            print(result, flush=True)


if __name__ == "__main__":
    main()
