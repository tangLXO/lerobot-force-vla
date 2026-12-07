from dataclasses import replace

import numpy as np
import pytest

from lerobot.force_student.multiscale_feedback import FeedbackBatch, encode_feedback, ordered_force_history


def observation():
    """Independent single-row observation with both future and late-arriving sensor values."""
    now = np.array([300_000_000], dtype=np.int64)
    t = now[:, None] + np.array([[-205, -199, -100, -30, -17, -2, -1, 1]]) * 1_000_000
    arrival = t + 100_000
    arrival[0, -2] = now[0] + 10
    force = np.array(
        [[[99, 99], [0.1, 0.2], [0.2, 0.3], [0.5, 1], [1, 2], [4, 2.75], [81, 82], [90, 92]]],
        dtype=np.float32,
    )
    kin_t = now[:, None] + np.array([[-210, -90, -50, -10, 10]]) * 1_000_000
    present = np.ones((1, 5), bool)
    return FeedbackBatch(
        anchor_ns=now,
        dt_s=np.array([0.02]),
        target_n=np.array([5.0]),
        mode_feedback=np.array([1.0]),
        measured_close_deg=np.array([3.0]),
        prev_command_close_deg=np.array([3.5]),
        prev_feedback_delta_deg=np.array([0.5]),
        force_now=force[:, 5],
        force=force,
        force_time_ns=t,
        force_arrival_ns=arrival,
        force_mask=np.ones(t.shape, bool),
        position=np.array([[99.0, 1.0, 2.0, 3.0, 80.0]]),
        position_time_ns=kin_t,
        position_mask=present,
        command=np.array([[90.0, 1.0, 3.0, 3.5, 70.0]]),
        command_delta=np.array([[10.0, 0.25, 2.0, 0.5, 90.0]]),
        command_time_ns=kin_t,
        command_mask=present,
        command_delta_mask=present,
        previous_anchor_ns=now - 20_000_000,
    )


def test_tactile_channels_and_branch_identity():
    batch = observation()
    fast = encode_feedback(batch, "S2")
    slow = encode_feedback(batch, "SLOW")
    dual = encode_feedback(batch, "S4")
    np.testing.assert_allclose(fast[0, 12:15], [4, 1, 1], atol=1e-7)
    np.testing.assert_array_equal(dual[:, :68], slow[:, :68])
    np.testing.assert_array_equal(dual[:, 68:71], fast[:, 12:15])
    reference = ordered_force_history(
        batch.force,
        batch.force_time_ns,
        batch.force_arrival_ns,
        batch.force_mask,
        batch.anchor_ns,
        batch.force_now,
    )
    assert reference.shape == (1, 24)
    np.testing.assert_array_equal(reference, dual[:, 12:36])
    np.testing.assert_array_equal(reference, encode_feedback(batch, "S3")[:, 12:36])
    # Only the measured force and receipts from the preceding 100 ms go into the original B2 encoder.
    b2 = encode_feedback(batch, "S5")
    assert b2.shape == (1, 23) and b2[0, -1] == 0
    np.testing.assert_allclose(b2[0, 19:22], [3.5, 1.75, 3.0])


@pytest.mark.parametrize("variant", ["S0", "S1", "S2", "S3", "S4", "S5", "SLOW"])
def test_future_and_out_of_window_invariance(variant):
    batch = observation()
    force = batch.force.copy()
    force[:, [0, 6, 7]] += 1000
    pos = batch.position.copy()
    cmd = batch.command.copy()
    delta = batch.command_delta.copy()
    for arr in [pos, cmd, delta]:
        arr[:, [0, -1]] += 999
    original = encode_feedback(batch, variant)
    changed = encode_feedback(
        replace(batch, force=force, position=pos, command=cmd, command_delta=delta), variant
    )
    np.testing.assert_array_equal(changed, original)
    if variant == "S0":
        all_force = replace(
            batch, force=batch.force + 500, force_now=batch.force_now - 100, force_mask=~batch.force_mask
        )
        np.testing.assert_array_equal(encode_feedback(all_force, variant), original)


def test_time_domain_and_empty_histories():
    batch = observation()
    offset = np.int64(2**58)
    shifted = replace(
        batch,
        **{
            name: getattr(batch, name) + offset
            for name in (
                "anchor_ns",
                "force_time_ns",
                "force_arrival_ns",
                "position_time_ns",
                "command_time_ns",
                "previous_anchor_ns",
            )
        },
    )
    for variant in ("S2", "S3", "S4", "S5"):
        np.testing.assert_array_equal(encode_feedback(shifted, variant), encode_feedback(batch, variant))
    empty = replace(
        batch,
        **{
            name: getattr(batch, name)[:, :0]
            for name in (
                "force",
                "force_time_ns",
                "force_arrival_ns",
                "force_mask",
                "position",
                "position_time_ns",
                "position_mask",
                "command",
                "command_delta",
                "command_time_ns",
                "command_mask",
                "command_delta_mask",
            )
        },
    )
    assert np.all(encode_feedback(empty, "S4")[:, 12:] == 0)
    invalid = replace(batch, force_now=np.array([[np.nan, np.nan]]))
    assert np.all(encode_feedback(invalid, "S4")[:, 12:36] == 0)
    assert np.all(encode_feedback(invalid, "S2")[:, 12:15] == 0)
