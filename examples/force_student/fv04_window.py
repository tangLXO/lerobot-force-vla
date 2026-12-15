"""Supplemental FV04 scoring. The field integral and the original v2 columns remain separate."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fv04_bench import CFG
from fv04_disturbances import OFF
from fv04_fast import BAND, LIMIT
from fv04_panel import check

from lerobot.force_student.fv04_scoring import Window, _integrate

DT_MS = 2.5
WIDTH = 1200
DWELL = 160
PULSE_MS = 1800.0


def first(mask):
    return np.where(mask.any(1), mask.argmax(1), -1)


def count_reversals(delta):
    signs = np.sign(delta)
    at = np.maximum.accumulate(
        np.where(abs(delta) > CFG["action_sign_deadband_deg"], np.arange(len(delta))[:, None], -1), axis=0
    )
    last = np.where(at < 0, 0, np.take_along_axis(signs, at, axis=0))
    return (last[1:] * last[:-1] < 0).sum(0)


def site_check(raw, valid, target, band, confirmation):
    """Independent scalar implementation used by actual stationary scoring on the same native samples."""
    w = Window(float(target), 3_000_000_000, 400_000_000, BAND, 10_000_000, 0.10, 40_000_000)
    samples = [
        (j, t, t + 200_000, float(left), float(right))
        for j, (left, right) in enumerate(raw)
        if (t := (j + 1) * 2_500_000 - 200_000) > 0
    ]
    stop = int(valid.sum()) * 2_500_000
    r = _integrate(samples, 0, 3_000_000_000, stop, w)
    check(
        abs(r["in_band"] - band) < 1e-12
        and r["settled_ns"] == (None if confirmation < 0 else (confirmation + 1) * 2_500_000 - 200_000),
        "field integration",
    )


def score(table, tape, events, ramps, write_ns, *, spot=True):
    """Keep every trial, even if an event is not triggered, is not observed or is not recoverable."""
    raw = tape["raw"]
    n = len(raw)
    check(raw.shape == (n, WIDTH, 2) and len(table) == n, "wrong native clock")
    ix = np.arange(WIDTH)[None, :]
    elapsed = (ix + 1) * DT_MS - 0.2
    t = table.reset_index(drop=True)
    target = t.goal_N.to_numpy()
    force = raw.astype(float).mean(2)
    error = force - target[:, None]
    aligned = elapsed >= (t.first_decision_ms.to_numpy() + np.asarray(write_ns) * 1e-6 - 20 - 0.2)[:, None]
    recorded = tape["recorded"]
    low = ((force < 0.1) | ((raw.min(2) <= 0) & aligned)) & recorded
    valid = recorded & (ix <= np.where(low.any(1), low.argmax(1), WIDTH)[:, None])
    check(np.array_equal(valid, tape["valid"]) and np.array_equal(low.any(1), t.low_pair), "native cutoff")
    known = valid[:, :-1] & valid[:, 1:]
    good = (abs(error) <= BAND) & valid
    support = known.sum(1)
    in_count = (good[:, :-1] & known).sum(1)
    outside = known & ~good[:, :-1]
    ae = abs(error[:, :-1])
    penalized = np.where(known, ae, LIMIT)
    band = in_count / WIDTH
    check(
        np.allclose(t.band, band, rtol=0, atol=1e-12)
        and np.allclose(t.mae_N, penalized.mean(1), rtol=0, atol=1e-11),
        "v2 integral",
    )
    run = ix - np.maximum.accumulate(np.where(good, -1, ix), axis=1)
    confirmed = run > DWELL
    build = first(confirmed)
    complete = valid[:, -1] & ~t.stops.to_numpy() & ~t.low_pair.to_numpy()
    passed = complete & (support >= 0.95 * WIDTH) & (in_count >= 0.80 * WIDTH) & (build >= 0)
    check(np.array_equal(t.field_band_pass, passed) and np.array_equal(t.complete, complete), "site status")
    old_build = first(confirmed & (elapsed < (PULSE_MS - tape["onset"] * DT_MS - 0.2)[:, None]))
    check(np.array_equal(t.passed, passed & (old_build >= 0)), "original v2 status")
    if spot:
        for i in np.unique([0, n // 2, n - 1, *np.flatnonzero(~complete)[:1]]):
            site_check(raw[i], valid[i], target[i], band[i], build[i])

    event = np.asarray(events)
    post = np.isin(event, ["out", "in", "post_change", "post_sag"])
    pulse = np.isin(event, ["out", "in"])
    sag = np.isin(event, ["post_sag", "build_sag"])
    stamp = tape["dynamic_transition"]
    j0 = stamp - tape["onset"] - 1
    triggered = (stamp >= 0) & (j0 < WIDTH)
    seen = triggered & (j0 < valid.sum(1))
    j1 = j0 + np.where(pulse, OFF - stamp, np.where(sag, 48, ramps))
    before = seen & (j0 > DWELL) & confirmed[np.arange(n), np.clip(j0 - 1, 0, WIDTH - 1)]
    hit = (ix >= j0[:, None]) & (ix <= j1[:, None])
    left = seen & (hit & valid & ~good).any(1)
    eligible = before & left & post
    confirmed_again = first(confirmed & (ix >= j1[:, None] + DWELL))
    back = seen & (confirmed_again >= 0)
    relapse = back & ((ix > confirmed_again[:, None]) & valid & ~good).any(1)
    final = complete & confirmed[:, -1]
    restored = back & ~relapse & final
    loading = ~post & (event != "none")
    reloaded = loading & restored
    delay = (confirmed_again - j1) * DT_MS
    peak_start = np.maximum(0, np.where(valid, error, -np.inf).max(1))
    fall = np.zeros(n)
    for lag in range(1, 9):
        fall = np.maximum(fall, np.where(valid[:, lag:], force[:, :-lag] - force[:, lag:], 0).max(1))
    delta = tape["delta"]
    good_action = tape["active"]
    check(not np.any(delta[~good_action]), "unsubmitted delta")
    # Assign losses before the first post-change confirmation to the event that interrupted tracking.
    at = ix[:, :-1]
    event_phase = seen[:, None] & (at >= j0[:, None]) & ((at < confirmed_again[:, None]) | ~back[:, None])
    early = (at < build[:, None]) | (build[:, None] < 0)
    reload_loss = outside & event_phase & loading[:, None]
    recovery_loss = outside & event_phase & post[:, None]
    build_loss = outside & ~event_phase & early
    hold_loss = outside & ~event_phase & ~early
    high = error[:, :-1] > 0
    losses = {
        "build_low_ms": (build_loss & ~high).sum(1) * DT_MS,
        "build_high_ms": (build_loss & high).sum(1) * DT_MS,
        "reload_low_ms": (reload_loss & ~high).sum(1) * DT_MS,
        "reload_high_ms": (reload_loss & high).sum(1) * DT_MS,
        "recover_low_ms": (recovery_loss & ~high).sum(1) * DT_MS,
        "recover_high_ms": (recovery_loss & high).sum(1) * DT_MS,
        "hold_out_ms": hold_loss.sum(1) * DT_MS,
        "missing_ms": (WIDTH - support) * DT_MS,
    }
    check(np.allclose(sum(losses.values()) + in_count * DT_MS, 3000), "unassigned loss")
    # Stable-before and eligibility use only pre-event observations, with a separately audited return.
    detail = pd.DataFrame(
        {
            "window_pass": passed,
            "band_ms": in_count * DT_MS,
            "confirm_ms": np.where(build >= 0, (build + 1) * DT_MS - 0.2, np.nan),
            "terminal_mae_N": np.where(complete, ae[:, -160:].mean(1), np.nan),
            "terminal_plan_N": penalized[:, -160:].mean(1),
            "terminal_bias_N": np.where(complete, error[:, -161:-1].mean(1), np.nan),
            "early_plan_N": penalized[:, :240].mean(1),
            "pre_plan_N": penalized[:, 240:720].mean(1),
            "after_plan_N": penalized[:, 720:].mean(1),
            "overshoot_N": peak_start,
            "left_peak_N": np.where(recorded, raw[:, :, 0], 0).max(1),
            "right_peak_N": np.where(recorded, raw[:, :, 1], 0).max(1),
            "max_drop20_N": fall,
            "triggered": triggered,
            "event_scored": seen,
            "trigger_ms": np.where(triggered, (j0 + 1) * DT_MS - 0.2, np.nan),
            "pre_stable": before,
            "post_pre_stable": post & before,
            "post_not_stable": post & ~before,
            "no_exit": post & before & ~left & (valid.sum(1) > j1),
            "exit_censored": post & before & ~left & (valid.sum(1) <= j1),
            "eligible": eligible,
            "reconfirmed": eligible & back,
            "relapsed": eligible & relapse,
            "recovered": eligible & restored,
            "recovery_ms": np.where(eligible & restored, delay, np.nan),
            "reload": reloaded,
            "reload_ms": np.where(reloaded, delay, np.nan),
            "steady_end": final,
            "reversals": count_reversals(delta),
            "variation_deg": np.where(good_action[1:] & good_action[:-1], abs(np.diff(delta, axis=0)), 0).sum(
                0
            ),
            "plant_travel_deg": np.where(good_action[:-1].T, abs(np.diff(tape["q"], axis=1)), 0).sum(1),
            **losses,
        }
    )
    return pd.concat([t.drop(columns=t.columns.intersection(detail.columns)), detail], axis=1)
