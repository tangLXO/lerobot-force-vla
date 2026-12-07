"""Software-only checks for passive alignment, failure retention and independent teardown."""

import queue
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from passive_contact import NS, aligned_summary, record

from lerobot.sensors.sensor import SensorSample


@dataclass
class Feedback:
    """Decoded status packet from the disabled driver fixture."""

    name: str
    status_code: int
    receive_timestamp_ns: int
    receive_sequence: int
    position_deg: float


@dataclass
class Batch:
    """One bounded synthetic packet query."""

    started_ns: int
    completed_ns: int
    deadline_ns: int
    feedback: tuple
    missing: tuple = ()
    error: str | None = None

    @property
    def is_valid(self):
        """Return whether the fixture supplied a complete batch."""
        return self.error is None


@pytest.mark.parametrize("bad_status,bad_cleanup", [(False, False), (True, False), (False, True)])
def test_concurrent_read_only_interval(bad_status, bad_cleanup):
    """Reject mistimed force, preserve an enabled packet and clean up both resources."""
    stamp = 0
    seq = 0
    published = queue.Queue()

    def clock():
        return stamp

    def sleep(seconds):
        nonlocal stamp
        stamp += round(seconds * NS)

    def sample(q):
        return SensorSample(stamp, seq, {"left.normal_force": q, "right.normal_force": 2 * q})

    def feedback(*, names, max_read_duration_s):
        nonlocal seq
        seq += 1
        q = 1.0 if 100_000_000 <= stamp < 200_000_000 else 0.0
        published.put(sample(q))
        f = Feedback("gripper", int(bad_status and seq == 4), stamp, seq, q)
        return Batch(stamp, stamp, stamp + 100, (f,))

    device = SimpleNamespace(
        open=lambda: None,
        read_mapping=lambda: Batch(0, 0, 100, ()),
        read_feedback=feedback,
        has_resources=True,
    )
    device.close = lambda: setattr(device, "has_resources", False)
    sub = SimpleNamespace(get=published.get, get_nowait=published.get_nowait, overflow_count=0)

    def unsubscribe(_sub):
        if bad_cleanup:
            raise OSError("unsubscribe fixture")

    sensor = SimpleNamespace(
        connect=lambda: None,
        subscribe=lambda _: sub,
        unsubscribe=unsubscribe,
        has_resources=True,
        config=SimpleNamespace(resolve_recorder_queue_capacity=lambda: 100),
    )
    sensor.disconnect = lambda: setattr(sensor, "has_resources", False)
    result = {}
    record(device, sensor, [0.1, 0.1, 0.1], result, clock, sleep, lambda *_, **__: None)
    assert result["angle_resources_released"] and result["force_resources_released"]
    assert bool(result["cleanup_errors"]) == bad_cleanup
    if bad_status:
        assert "disabled feedback" in result["error"]
        assert result["angle_batches"][-1]["feedback"][0]["status_code"] == 1
        return
    report = aligned_summary(result, 1, max_lag_ms=10)
    contracted = report["paired_median_differences"]["manual_close_hold_minus_baseline"]
    assert contracted == {"q_close_deg": 1, "left_N": 1, "right_N": 2}
    assert report["paired_median_differences"]["manual_unload_rest_minus_manual_close_hold"]["left_N"] == -1
    # A future publication is preserved in Raw but cannot be used for a past encoder sample.
    late_stamp = result["cues"][1]["start_ns"] + 80_000_000
    for raw in result["raw_force"]:
        if raw["timestamp_ns"] == late_stamp:
            raw["arrival_timestamp_ns"] += 50_000_000
    aligned = aligned_summary(result, 1, 10)["aligned"]
    assert any(r["angle_receive_ns"] == late_stamp and not r["force_usable"] for r in aligned)
