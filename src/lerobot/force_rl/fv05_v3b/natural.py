"""Continuous, actually submitted actions from unperturbed intervals, for support diagnostics.

This audit is separate from the sign/template estimator. A neighbour from a different policy
is evidence of observational coverage only. It cannot supply an executed sham intervention.
"""

from __future__ import annotations

import numpy as np

from ..fv05_data import WIRE
from .advantage import PHASES, fit_ridge, matrices, mean_finite, nullable, phase_ids, value_context
from .common import MS, ROLES, table


def neighbours(d, ix, phase, train, held):
    """Pick one nearest training tick per other grasp before looking at a single return."""
    x = d["x"][ix].astype(float)
    # Fixed physical calipers: force, measured angle/lead, clocks, 20 ms bilateral trends.
    f = x[:, [0, 1, 2, 3, 4, 5, 6, 7, 10, 11]] / [0.25, 0.25, 0.5, 0.5, 0.01, 0.01, 0.01, 0.01, 0.2, 0.2]
    f = np.column_stack((f, x[:, 12] * 2, np.minimum(d["reward_age"][ix], 1) / 0.04))
    cell = np.rint(x[:, 8] * 10).astype(int) * 4 + phase
    group = d["grasp"][ix]
    queries = []
    for goal in np.unique(cell[held]):
        target = np.flatnonzero(held & (cell == goal))
        records = np.flatnonzero(train & (cell == goal))
        for g in np.unique(group[records]):
            candidates = records[group[records] == g]
            for pos in range(0, len(target), 128):
                now = target[pos : pos + 128]
                diff = abs(f[now, None] - f[candidates])
                dist = (diff**2).sum(2)
                dist[diff.max(2) > 1] = np.inf
                best = dist.argmin(1)
                valid = (dist[np.arange(len(now)), best] <= 3) & (group[now] != g)
                if valid.any():
                    queries.append(np.column_stack((now[valid], candidates[best[valid]])))
    return np.concatenate(queries) if queries else np.empty((0, 2), int)


def _design(d, ix):
    x = d["x"][ix].astype(float)
    e = x[:, 9]
    a = d["reward_age"][ix]
    early = np.clip(1 - a, 0, 0.4)
    late = (0.4 - early) / (d["duration"][ix] - 1)
    trend = x[:, 10:12].mean(1)
    inter = np.column_stack(
        (
            np.tanh(e[:, None] / [0.05, 0.20, 1]),
            np.tanh(trend / 0.1),
            np.tanh(x[:, 3] / 0.2),
            x[:, 8],
            early,
            late,
        )
    )
    # Do not include the parent proposal. On natural feedback it would disclose the action.
    states = np.column_stack(
        (
            x[:, :23],
            value_context(d)[ix],
            d["group"][ix],
            inter,
            abs(inter),
            early * abs(e),
            late * np.tanh(abs(e) / 0.03),
        )
    )
    return states, inter


def _fit(d, ix, x, interaction, train, held, seed):
    state, z = matrices(x, interaction, train)
    a = np.tanh(d["sent"][ix] / 0.15)
    g = d["g"][ix]
    groups = d["group"][ix]
    t, h = np.flatnonzero(train), np.flatnonzero(held)
    _, inv, count = np.unique(d["grasp"][ix[t]], return_counts=True, return_inverse=True)
    w = 1 / count[inv]
    w /= w.mean()
    rng = np.random.default_rng(seed)
    shuffled = a[t].copy()
    for group in np.unique(groups[t]):
        mask = groups[t] == group
        shuffled[mask] = rng.permutation(shuffled[mask])

    def qmat(j, action):
        return np.column_stack((state[j], z[j] * action[:, None], z[j] * action[:, None] ** 2))

    v = state[h] @ fit_ridge(state[t], g[t], w)
    actual = qmat(t, a[t])
    beta = fit_ridge(actual, g[t], w)
    q = qmat(h, a[h]) @ beta
    null = qmat(h, a[h]) @ fit_ridge(qmat(t, shuffled), g[t], w)
    # The leave-group spread is an exploratory scale for the predicted contrast.
    # Keep each alternative's actions at their witnessed value and reuse the identical query.
    jack = []
    for group in np.unique(groups[t]):
        keep = groups[t] != group
        jack.append(fit_ridge(actual[keep], g[t[keep]], w[keep]))
    return v, q, null, beta, np.array(jack), z


def action_support(d, rows, out, seed=42):
    """Record continuous OOF ranks and measured angle response, never create new labels."""
    ix = np.flatnonzero(d["natural"] & np.isfinite(d["g"]))
    split, fold = d["split"][ix], d["fold"][ix]
    phase = phase_ids(d)[ix]
    x, inter = _design(d, ix)
    t = split == 0
    act = d["sent"][ix]
    mean = d["mean"][ix]
    if (abs(act - mean) > WIRE).any():
        raise ValueError("A natural action differs from the unperturbed proposal")
    parent = np.array([r["parent"] for r in rows])[d["grasp"][ix]]
    pred = np.full((len(ix), 3), np.nan)
    low, high, std, rank, margin = np.full((5, len(ix)), np.nan)
    counts, same, better, tied = np.zeros((4, len(ix)), dtype=int)
    alternatives = []
    for f in [*np.unique(fold[t]), -1]:
        h = t & (fold == f) if f >= 0 else ~t
        fit = t & ~h
        v, q, null, beta, jack, z = _fit(d, ix, x, inter, fit, h, seed + int(f))
        pred[h] = np.column_stack((v, q, null))
        pairs = neighbours(d, ix, phase, fit, h)
        if not len(pairs):
            continue
        i, j = pairs.T
        if np.any(d["group"][ix[i]] == d["group"][ix[j]]):
            raise ValueError("An action neighbour crossed a held-out group")
        a, b = np.tanh(act[i] / 0.15), np.tanh(act[j] / 0.15)
        change = np.column_stack((z[i] * (a - b)[:, None], z[i] * (a * a - b * b)[:, None]))
        width = change.shape[1]
        gap = change @ beta[-width:]
        spread = change @ jack[:, -width:].T
        eps = np.sqrt(np.sum((spread - spread.mean(1, keepdims=True)) ** 2, 1) * (1 - 1 / len(jack)))
        np.add.at(counts, i, 1)
        np.add.at(same, i, (parent[i] == parent[j]).astype(int))
        np.add.at(better, i, (gap > eps).astype(int))
        np.add.at(tied, i, (abs(gap) <= eps).astype(int))
        np.fmin.at(low, i, act[j])
        np.fmax.at(high, i, act[j])
        sums = np.bincount(i, weights=act[j], minlength=len(ix))
        squares = np.bincount(i, weights=act[j] ** 2, minlength=len(ix))
        denom = np.maximum(counts, 1)
        m = h & (counts > 0)
        std[m] = np.sqrt(np.maximum(0, squares[m] / denom[m] - (sums[m] / denom[m]) ** 2))
        margin[m] = np.bincount(i, weights=eps, minlength=len(ix))[m] / denom[m]
        rank[m] = (better[m] + 0.5 * tied[m] + 0.5) / (counts[m] + 1)
        alternatives.append(len(pairs))

    following = np.minimum(ix + 1, len(d["x"]) - 1)
    dt = (d["position_ns"][following] - d["write"][ix]) / MS
    valid = (d["grasp"][ix] == d["grasp"][following]) & (dt > 0) & (dt <= 40)
    actual = np.where(valid, d["measured"][following] - d["measured"][ix], np.nan)
    inside = (mean >= low - WIRE) & (mean <= high + WIRE)
    report = []
    errors = abs(pred - d["g"][ix, None])
    goal = d["x"][ix, 8]
    available = counts > 0
    for s, split_name in enumerate(ROLES):
        for k, phase_name in enumerate(PHASES):
            for name, interest in [("all", np.ones(len(ix), bool)), ("2,3", np.isin(goal, [2.0, 3.0]))]:
                m = (split == s) & (phase == k) & interest
                sub = m & available
                report.append(
                    {
                        "split": split_name,
                        "phase": phase_name,
                        "goal": name,
                        "anchors": int(m.sum()),
                        "grasps": len(np.unique(d["grasp"][ix[m]])),
                        "groups": len(np.unique(d["group"][ix[m]])),
                        "with_neighbour": int(sub.sum()),
                        "other_grasps_mean": mean_finite(counts[sub]),
                        "same_parent": int((sub & (same > 0)).sum()),
                        "within_range": int((m & inside).sum()),
                        "mean_local_action_sd_deg": mean_finite(std[sub]),
                        "mean_abs_measured_delta_deg": mean_finite(abs(actual[m])),
                        "v_mae": mean_finite(errors[m, 0]),
                        "q_mae": mean_finite(errors[m, 1]),
                        "permuted_mae": mean_finite(errors[m, 2]),
                    }
                )
    table(out / "natural_summary.csv", report)
    fields = [
        "uid",
        "tick",
        "split",
        "phase",
        "goal_N",
        "actual_deg",
        "parent_deg",
        "angle_change_deg",
        "receive_after_write_ms",
        "other_grasps",
        "same_parent",
        "low_deg",
        "high_deg",
        "local_sd_deg",
        "within_range",
        "g400",
        "v",
        "q",
        "advantage",
        "delta_vs_normal",
        "epsilon_mean",
        "u",
        "observational_only",
    ]

    def records():
        for i, r in enumerate(ix):
            source = rows[d["grasp"][r]]
            yield dict(
                zip(
                    fields,
                    [
                        source["uid"],
                        d["tick"][r],
                        source["split"],
                        PHASES[phase[i]],
                        goal[i],
                        act[i],
                        mean[i],
                        nullable(actual[i]),
                        nullable(dt[i]) if valid[i] else None,
                        counts[i],
                        same[i],
                        nullable(low[i]),
                        nullable(high[i]),
                        nullable(std[i]),
                        inside[i],
                        d["g"][r],
                        pred[i, 0],
                        pred[i, 1],
                        pred[i, 1] - pred[i, 0],
                        0.0,
                        nullable(margin[i]),
                        nullable(rank[i]),
                        True,
                    ],
                    strict=True,
                )
            )

    table(out / "natural_actions.csv", records(), fields)
    return {
        "anchors": len(ix),
        "neighbours": sum(alternatives),
        "with_neighbours": int(available.sum()),
        "same_parent": int((same > 0).sum()),
        "new_training_labels": 0,
    }
