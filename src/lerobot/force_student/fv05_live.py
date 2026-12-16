"""One unpadded 200 ms FV05 history, retaining the exact FV04 feature and weight contract."""

from __future__ import annotations

import numpy as np

from .fv04 import MAX_AGE_MS, N_STATE, WIDTH


def live_features(batch):
    """Specialize the training encoder to one already ordered native Owner history."""
    b = batch
    t = int(b.anchor_ns[0])
    dt = float(b.dt_s[0])
    goal = float(b.target_n[0])
    previous = int(b.previous_anchor_ns[0])
    if len(b.anchor_ns) != 1 or not 0 < dt <= 0.06 or not goal > 0 or previous >= t:
        raise ValueError("Bad single-decision input")
    f = b.force_now[0]
    q = float(b.measured_close_deg[0])
    u = float(b.prev_command_close_deg[0])
    x = np.zeros(WIDTH, dtype=np.float32)
    x[:5] = (f[0], f[1], q, u - q, dt)
    x[8:10] = (goal, goal - (f[0] + f[1]) / 2)
    bins = x[N_STATE:].reshape(8, 7)
    a = b.force_arrival_ns[0]
    ts = b.force_time_ns[0]
    if np.any(a > t) or np.any(a < ts):
        raise ValueError("Invalid or unavailable force pair")
    for j, (v, stamps, mask, reference, col, span) in enumerate(
        (
            (b.force[0], ts, b.force_mask[0], f, 0, 16),
            (b.position[0], b.position_time_ns[0], b.position_mask[0], (q,), 3, 19),
            (b.command[0], b.command_time_ns[0], b.command_mask[0], (u,), 5, 21),
        )
    ):
        if (
            not len(stamps)
            or not mask.all()
            or stamps[0] <= t - 200_000_000
            or stamps[-1] > t
            or t - stamps[-1] > MAX_AGE_MS[j] * 1_000_000
            or (stamps[1:] < stamps[:-1]).any()
        ):
            raise ValueError("Unordered, padded or stale live history")
        x[5 + j] = (t - stamps[-1]) * 1e-9
        values = v.reshape(len(stamps), -1)
        # The last bin contains age zero. Edges of all other bins are right-inclusive in age.
        ids = 7 - np.maximum(0, t - stamps - 1) // 25_000_000
        n = np.bincount(ids, minlength=8)
        denom = np.maximum(n, 1)
        for k, now in enumerate(reference):
            series = values[:, k]
            if abs(float(series[-1]) - now) > 2e-6 + 1e-7 * abs(now):
                raise ValueError("Current sample differs from the recorded history")
            bins[:, col + k] = np.bincount(ids, weights=series.astype(np.float64) - now, minlength=8) / denom
            if len(stamps) > 1:
                x[span + k] = series[-1] - series[0]
        bins[:, col + len(reference)] = n > 0
        x[span + len(reference)] = len(stamps) > 1
    force = b.force[0]
    i = int(ts.searchsorted(t - 20_000_000, side="right"))
    if len(ts) - i >= 2:
        x[10:12] = (force[-1].astype(float) - force[i]) * (20_000_000 / max(1, int(ts[-1] - ts[i])))
        x[12] = 1
    if t - previous <= 60_000_000:
        prev = np.flatnonzero((ts <= previous) & (a <= previous) & (ts >= previous - 50_000_000))
        if len(prev):
            x[13:15] = f - force[prev[-1]]
            x[15] = 1
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite live features")
    return x[None]
