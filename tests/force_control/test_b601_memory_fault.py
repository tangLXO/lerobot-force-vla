"""No-motor fault disposition must be scoped, latched and explicit when unresolved."""

from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize(
    ("action", "names", "expected"),
    [
        ("disable_selected", ("shoulder_pan",), {"shoulder_pan"}),
        ("disable_gripper", (), {"gripper"}),
        ("disable_selected", ("shoulder_pan", "missing"), set()),
        (None, (), set()),
    ],
)
def test_memory_fault_latches_only_session_configured_disable(monkeypatch, action, names, expected):
    pytest.importorskip("pyarrow.parquet")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_teacher"))
    from b601_replay_owner import RecordedDevice

    from lerobot.force_control.fake_hardware import FakePlant
    from lerobot.robots.rebot_b601_follower.control_protocol import encode_disable

    times = iter((10, 11) if expected else (10,))
    device = RecordedDevice(FakePlant(), clock=lambda: next(times))
    device.config = SimpleNamespace(fault_action=action, fault_joint_names=names)
    device.maps = {"shoulder_pan": (1, ()), "gripper": (7, ())}
    device.fault_receipt = None
    device.bind_io_owner()
    receipt = device.emergency_stop("first_stop")
    assert receipt["packets_hex"] == {n: encode_disable(device.maps[n][0]).hex() for n in expected}
    assert receipt["status"] == ("submitted_to_memory" if expected else "not_attempted")
    assert receipt["hardware_ack"] == "unknown" and receipt["hardware_stop_confirmed"] is False
    assert device.emergency_stop("second_stop") is receipt and receipt["reason"] == "first_stop"
    device.clock = lambda: 20
    with pytest.raises(RuntimeError, match="latched"):
        device.send_joint_positions_partial({}, feedback_snapshot=None)
