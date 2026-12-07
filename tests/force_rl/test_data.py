"""BC supervision uses recorded successful references with independent masks."""

from pathlib import Path

import pytest

from lerobot.force_rl import data
from lerobot.force_rl.model import ActionScale
from lerobot.force_rl.observations import ObservationConfig
from lerobot.sensors import SensorSample

MS = 1_000_000


def _control(tick, speed, **overrides):
    anchor = (1000 + tick * 20) * MS
    return {
        "tick_id": tick,
        "run_uid": "run",
        "prev_successful_tick_id": tick - 1,
        "tick_start_ns": anchor - MS,
        "decision_anchor_ns": anchor,
        "feedback_received_ns": anchor - 2 * MS,
        "feedback_valid": True,
        "force_valid": True,
        "force_mean_N": 2.5,
        "contact_force_threshold_N": 0.5,
        "force_target_effective_N": 3,
        "q_prev_sent_deg": 0,
        "q_measured_deg": -1,
        "q_sent_deg": speed * 0.02,
        "close_sign": 1,
        "dt_control_s": 0.02,
        "joint_feedback_max_age_ms": 50,
        "force_max_age_ms": 50,
        "phase": "FORCE_TRACK",
        "phase_before": "FORCE_TRACK",
        "phase_after": "FORCE_TRACK",
        "send_status": "submitted",
        "label_valid": True,
        "action_label_valid": True,
        "u_label_deg_s": speed,
        **overrides,
    }


@pytest.mark.parametrize(
    ("scale", "reason"),
    [
        (ActionScale(opening_deg_s=5, closing_deg_s=5), "outside_action_scale"),
        (
            ActionScale(opening_deg_s=30, closing_deg_s=30, learning_scale_deg_s=2, policy_limit_deg_s=5),
            "outside_policy_speed_range",
        ),
    ],
)
def test_encode_retains_timeline_and_rejects_overrange_labels(scale, reason):
    rows = [
        _control(0, 3),
        _control(1, -2),
        _control(2, -10),
        _control(3, 0, force_target_effective_N=5),
        _control(4, 1, send_status="unknown", u_label_deg_s=None),
    ]
    raw = tuple(
        SensorSample(
            timestamp_ns=row["decision_anchor_ns"],
            sequence=index,
            values={"left.normal_force": 2, "right.normal_force": 3},
        )
        for index, row in enumerate(rows)
    )
    ticks, overrange = data._encode(
        rows,
        dict.fromkeys(range(len(rows))),
        raw,
        ObservationConfig(),
        scale,
    )
    assert len(ticks) == len(rows)
    assert [row.speed_deg_s for row in ticks] == [None, -2, None, 0, None]
    assert ticks[0].observation is None
    assert ticks[1].observation.window_count == 2
    assert ticks[2].observation is not None
    assert ticks[2].exclusion == (reason,)
    assert ticks[2].submitted_speed_deg_s == -10
    assert ticks[3].observation.window_count == 4
    assert ticks[3].observation.state[3] == -10
    assert ticks[3].observation.state[5] == 0
    assert ticks[4].submitted_speed_deg_s is None
    assert overrange[0]["otherwise_supervisable"]


def test_session_overlap_is_rejected_before_reading_native_windows(tmp_path, monkeypatch):
    roots = [tmp_path / "train", tmp_path / "val"]
    for root in roots:
        manifest = root / "meta" / "teacher_episodes"
        manifest.mkdir(parents=True)
        (manifest / f"{root.name}.json").touch()

    monkeypatch.setattr(data, "_episode_inputs", lambda *args: ({}, [{"run_uid": "shared-run"}], {}))

    def fail_to_open(*args):
        pytest.fail("Native windows were opened before validation of the split")

    monkeypatch.setattr(data, "_raw_samples", fail_to_open)
    with pytest.raises(ValueError, match="share run_uid"):
        data.prepare_data(
            [Path(roots[0])],
            [Path(roots[1])],
            action_scale=ActionScale(opening_deg_s=5, closing_deg_s=5),
        )
