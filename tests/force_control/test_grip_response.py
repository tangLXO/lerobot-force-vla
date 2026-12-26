"""Motor-free response checks."""

from collections import Counter
from itertools import permutations

import numpy as np
import pytest

from examples.grip_response.evidence import MS, audit, band, causal, onset, packet, ridge, wire
from examples.grip_response.sequence import Sequence, schedule
from lerobot.force_control.config import SafetyConfig, TeacherConfig
from lerobot.force_control.fake_hardware import FakeGripper, FakePlant
from lerobot.force_control.runtime import ForceRuntime
from lerobot.force_control.safety import SafetySupervisor
from lerobot.force_control.teacher import ForceTeacher
from lerobot.robots.rebot_b601_follower.control_protocol import encode_position
from tests.force_control.hardware_helpers import Clock, ManualSensor, MemoryTrace, profile


def execute(arm, sign=1, damage=None):
    clock = Clock()
    plant = FakePlant(close_sign=sign, response_time_s=0)
    gripper = FakeGripper(plant, clock=clock.perf_counter_ns)
    sensor = ManualSensor(plant)
    trace = MemoryTrace()
    ctrl = ForceTeacher(TeacherConfig.fake(gripper_follow_speed_deg_s=3, contact_force_threshold_N=0.1), sign)
    safety = SafetySupervisor(SafetyConfig.fake(acceleration_limit_deg_s2=None), sign)
    seq = Sequence([{"id": "t", "arm": arm, "stage": "early"}], 0.08, 0, 3)
    owner = ForceRuntime(gripper, sensor, ctrl, safety, trace, clock=clock.perf_counter_ns, grip_response=seq)
    owner.open()

    def step(force=0.0, dt=20):
        clock.now += dt * MS
        sensor._publish_sample(
            {"left.normal_force": force, "right.normal_force": force},
            clock.now,
            arrival_timestamp_ns=clock.now,
        )
        return owner.tick()

    try:
        owner.post("arm", version=0, epoch=0)
        step()
        owner.post(
            "start",
            version=1,
            epoch=0,
            value={"mode": "position", "position_deg": 0, "position_speed_deg_s": 3},
        )
        for _ in range(45):
            step()
        assert step(0.2)["phase"] == "FORCE_TRACK"
        assert step(0.25)["delta_i_deg"] > 0
        plant.target_deg -= sign * 0.15
        if damage == "clip":
            gripper.driver_clip = (-10, owner.last_sent + 0.04)
        first = step(0.4)
        assert first["wave_tick"] == 0 and abs(first["q_measured_deg"] - first["q0_deg"]) > 0.1
        if damage == "write":
            gripper.send_failure = True
        if damage == "stop":
            owner.request_stop()
        step(5.5 if damage == "force" else 0.7, 40 if damage == "gap" else 20)
        for i in range(35):
            step(0.8 if i % 2 else 1.5)
        return trace.rows
    finally:
        owner.close()


@pytest.mark.parametrize("arm", "CSP")
@pytest.mark.parametrize("sign", [-1, 1])
def test_wave(arm, sign):
    rows = execute(arm, sign)
    w = [r for r in rows if "wave_tick" in r]
    q0 = w[0]["q_prev_sent_deg"]
    assert len(w) == 30
    expected = {"C": [0] * 30, "S": [0.08] * 30, "P": [0.08] + [0] * 29}[arm]
    assert [sign * (r["q_sent_deg"] - q0) for r in w] == pytest.approx(expected)
    assert all(not r["teacher_active"] and not r["label_valid"] and r["phase"] == "POSITION_HOLD" for r in w)
    assert not audit(rows, arm, 0.08, None)["issue"]


@pytest.mark.parametrize("damage", ["write", "stop", "force", "clip", "gap"])
def test_bad_trials(damage):
    rows = execute("P", damage=damage)
    result = audit(rows, "P", 0.08, None)
    assert result["issue"] and result["cut_ms"] <= 40
    if damage in ("write", "stop", "force"):
        assert rows[-1]["phase"] == "FAULT" and not any(r.get("response_phase") == "return" for r in rows)


def test_quantization():
    q = -7.123456
    m = encode_position(7, q, q, profile(), (8, 14, 9))
    r = {"device_io_evidence": {"events": [{"kind": "command_attempt", "data_hex": m.packet.hex()}]}}
    assert packet(r)[0] == m.wire_position_deg == wire(q) != q


def test_order():
    for obj in ("sponge", "bottle"):
        plan = schedule(obj)
        assert len({t["id"] for t in plan}) == 54
        assert Counter(tuple(t["arm"] for t in plan[i : i + 3]) for i in range(0, 54, 3)) == dict.fromkeys(
            permutations("CSP"), 3
        )


def test_drift_and_delay():
    rng = np.random.default_rng(476)
    t = np.arange(0, 601, 2.5)
    drift = 0.01 * t + np.minimum(0.03 * t, 1)
    c = drift + rng.normal(0, 0.001, (6, len(t)))
    noise = band(c, 0.005)
    fresh = np.tile(t, (12, 1))
    assert onset(t, np.median(drift - c, axis=0), noise, fresh, 5) == (None, None)
    step = 0.2 * (t >= 32.5)
    p = step - 0.2 * (t >= 52.5)
    for y in (p, step):
        assert onset(t, np.median(drift + y - c, axis=0), noise, fresh, 5) == (32.5, 37.5)
    assert onset(t, step, noise, np.zeros_like(fresh), 5) == (None, None)
    assert onset(t, step, noise, fresh, 1) == (None, None)
    assert causal(
        [0, 19, 12, 21], [0, 23, 28, 29], [1, 2, 3, 4], [1, 1, 1, 0], [20, 41, 100], 30
    ).tolist() == [0, 1, -1]


def test_holdout():
    x = np.arange(12).reshape(-1, 1)
    blocks = np.repeat(np.arange(4), 3)
    y = x[:, 0] ** 2
    a = ridge(x, y, blocks)
    y[:3] = 1000
    assert np.allclose(ridge(x, y, blocks)[:3], a[:3])
