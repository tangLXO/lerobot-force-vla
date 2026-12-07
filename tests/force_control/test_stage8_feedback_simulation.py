from dataclasses import replace

import numpy as np

from lerobot.force_student.contact_simulation import (
    RAW_NS,
    SUBSTEPS,
    WARM_TICKS,
    ContactBatch,
    ContactProfile,
    SimSettings,
    Trial,
    contact_force,
)


def profile(**changes):
    base = ContactProfile("fixture", "firm", "train", 0.5, 0.2, 0.0, 0.5, 0.04, 4, 40.0, 0.0)
    return replace(base, **changes)


def test_unilateral_no_load_and_nonlinear_response():
    model = ContactBatch([Trial(profile(), 3.0, 0, 11)], initial_gap_deg=6)
    for _ in range(10):
        assert model.advance([0])["force"][0] == 0
    depths = np.array([-1.0, 0.0, 2.0, 4.0])
    force = contact_force(depths, depths, 0.5, 0.5, 0.0)
    assert force[0] == force[1] == 0 and force[3] > 2 * force[2] > 0
    np.testing.assert_allclose(contact_force(depths, depths, 1.0, 0.5, 0.0), 2 * force)


def test_actual_commands_change_next_state_with_hard_delay_and_finite_speed():
    case = Trial(profile(max_speed_deg_s=2.0), 3.0, 0, 11)
    closing, hold = ContactBatch([case]), ContactBatch([case])
    before = closing.observation()
    np.testing.assert_array_equal(before.force, hold.observation().force)
    x0 = closing.q.copy()
    changed = closing.advance([20.0])
    same = hold.advance([0])
    assert changed["clipped"][0]
    i = WARM_TICKS * SUBSTEPS
    np.testing.assert_array_equal(closing._q_hist[0, i + 1 : i + 5], np.repeat(x0[0], 4))
    assert 0 < closing._q_hist[0, i + 5] - x0[0] <= 0.005000001
    assert changed["force"][0] > same["force"][0]
    after = closing.observation()
    assert (after.command_time_ns[:, -1] < after.anchor_ns).all()
    np.testing.assert_allclose(
        after.command_delta[0, -1], closing.config.max_increment_deg, rtol=0, atol=1e-12
    )
    assert after.force_time_ns[0, -1] - before.force_time_ns[0, -1] == SUBSTEPS * RAW_NS
    assert np.max(after.force_arrival_ns - after.anchor_ns[:, None]) <= 0
    assert (np.diff(after.force_time_ns, axis=1) == RAW_NS).all()
    assert after.position_time_ns[0, -1] < after.force_time_ns[0, -1]


def test_signed_pulse_has_onset_offset_and_independent_noise():
    p = profile()
    model = ContactBatch([Trial(p, 3.0, sign, 17) for sign in (-1, 0, 1)])
    control = replace(SimSettings(), pulse_start_s=2.0, pulse_end_s=2.8)
    readings = np.asarray([model.advance([0.0, 0.0, 0.0])["force"] for _ in range(150)])
    np.testing.assert_array_equal(readings[:99, 0], readings[:99, 1])
    assert readings[100, 0] > readings[100, 1] > readings[100, 2]
    np.testing.assert_allclose(readings[140:, 0], readings[140:, 2])
    noisy = ContactBatch([Trial(profile(noise_n=0.02), 3.0, 0, s) for s in (11, 11, 17)], control)
    np.testing.assert_array_equal(noisy.observation().force[0], noisy.observation().force[1])
    assert not np.array_equal(noisy.observation().force[1], noisy.observation().force[2])


def test_relaxation_decreases_transient_force_at_fixed_deformation():
    p = profile(
        relaxation_fraction=0.35, relaxation_s=0.1, delay_samples=0, servo_s=0.002, max_speed_deg_s=1000.0
    )
    plant = ContactBatch([Trial(p, 3.0, 0, 0)])
    peak = plant.advance([2.0])["force"][0]
    for _ in range(60):
        last = plant.advance([0.0])
    assert peak > last["force"][0] > 0


def test_ip_reaches_band_and_recovers_on_a_benign_contact():
    plant = ContactBatch([Trial(profile(), 3.0, -1, 17), Trial(profile(), 3.0, 1, 17)])
    previous = None
    results = []
    for _ in range(plant.config.ticks):
        obs = plant.observation()
        value = obs.force_now.mean(1)
        rate = 0 if previous is None else value - previous
        error = 3.0 - value
        cmd = 18.0 * 0.02 * np.where(abs(error) > 0.03, error, 0.0) - 2 * rate
        previous = value.copy()
        results.append(plant.advance(cmd)["force"])
    f = np.asarray(results)
    assert np.max(abs(f[80:98] - 3)) < 0.35
    assert f[99, 0] > 3.35 and f[99, 1] < 2.65
    assert np.max(abs(f[-20:] - 3)) < 0.35 and np.all(plant.stop_tick == -1)
