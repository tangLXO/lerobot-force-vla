"""Cross-fitted, *observational* comparison of observed feedback and signed pulses.

Only trigger-time features are regressed. An event contributes once, even if its template
lasts nine ticks. No evaluation policy, learned Actor output or future force is a feature.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..fv05_data import Episode
from ..fv05_reward import RandomUtility
from ..fv05_reward_v3 import score_grasp, steady_loss
from .common import MS, ROLES, archive, bound, save, table

OPTIONS = np.array([-1, 0, 1])
PHASES = ("contact", "up", "down", "hold")


def phase_ids(d):
    """Separate loading, signed goal steps and the post-transient plateau."""
    return np.where(d["reward_age"] >= 1, 3, np.where(d["stage"] == 0, 0, np.where(d["direction"] > 0, 1, 2)))


def value_context(d):
    """Known phase and horizon information, never the next goal or next probe."""
    age = d["reward_age"]
    return np.column_stack(
        (
            np.eye(4)[phase_ids(d)],
            np.minimum(age, 2) / 2,
            d["remaining"],
            np.minimum(1, np.maximum(0, (1 - age) / 0.4)),
            (age >= 0.6) & (age < 1),
            2 / (d["duration"] - 1),
            np.clip(d["initial_error"] / 4, -1.5, 1.5),
        )
    ).astype("f4")


def design(d, ix):
    """Construct a causal state and the option-dependent ridge basis."""
    x = d["x"][ix].astype(float)
    a = d["mean"][ix]
    e = x[:, 9]
    trend = x[:, 10:12].mean(1)
    age = d["reward_age"][ix]
    duration = d["duration"][ix]
    # Basis functions use the *known* integration weights of the 400 ms window.
    # The varying planned dwell matters: a second of precision is worth more on a 3 s stage
    # than on an 8 s one. No next timestamp, measured effect or observed future peak is used.
    early = np.clip(1 - age, 0, 0.4)
    late = (0.4 - early) / (duration - 1)
    cross = ((age >= 0.6) & (age < 1)).astype(float)
    initial = d["initial_error"][ix]
    overshoot = np.maximum(-np.sign(initial) * e, 0)
    gain = 1 - np.minimum(abs(e) / np.maximum(abs(initial), 0.25), 1)
    geometry = np.column_stack(
        (
            early * gain,
            early * np.minimum(1, overshoot / 0.25),
            cross * np.minimum(1, overshoot / 0.5),
            late,
            late * steady_loss(e),
            late * np.minimum(abs(e), 0.2),
            late * np.tanh(abs(trend) / 0.05),
            early * np.tanh(e / 0.15),
            early * np.minimum(abs(e), 0.4),
            cross * np.tanh(abs(trend) / 0.05),
            early * np.minimum(1, abs(e / np.maximum(abs(initial), 0.25))),
        )
    )
    phase = phase_ids(d)[ix]
    basis = np.column_stack(
        (
            np.tanh(e[:, None] / [0.05, 0.25, 1.0]),
            np.tanh(trend / 0.05),
            np.tanh(x[:, 3] / 0.2),
            np.tanh(a / 0.05),
            x[:, 8],
            np.tanh(x[:, 16:18].mean(1) / 0.2),
            np.minimum(age, 1),
        )
    )
    # Includes old behaviour version as a nuisance variable, never used by the actor.
    state = np.column_stack(
        (
            x[:, :23],
            value_context(d)[ix],
            d["group"][ix],
            a,
            abs(a),
            basis,
            abs(basis),
            geometry,
            np.minimum(age, 2),
            np.minimum(age, 2) ** 2,
            np.abs(e),
            e * trend,
            (age >= 0.6) & (age < 1),
            (age >= 1.0) & (age < 1.4),
            np.clip((age - 0.6) / 0.4, 0, 1),
            np.clip((age - 1) / 0.4, 0, 1),
            np.clip((age - 1.6) / 0.4, 0, 1),
        )
    )
    hot = np.eye(4)[phase]
    inter = (hot[:, :, None] * np.column_stack((np.ones(len(x)), basis))[:, None, :]).reshape(len(x), -1)
    return state, np.column_stack((inter, geometry, late * np.tanh(e / 0.05)))


def fit_ridge(x, g, w, degree=0.003):
    """Train-only diagonal penalty (no penalty on intercept)."""
    gram = x.T @ (x * w[:, None])
    penalty = w.sum() * degree
    gram.flat[:: len(gram) + 1] += penalty
    gram[0, 0] -= penalty
    return np.linalg.solve(gram, x.T @ (g * w))


def matrices(state, interaction, train):
    """Center and scale with only the current fitting groups."""

    def z(a):
        # Constant columns in a fold do not convey information.
        scale = a[train].std(0)
        return ((a - a[train].mean(0)) / np.where(scale > 1e-8, scale, np.inf)).clip(-6, 6)

    return np.column_stack((np.ones(len(state)), z(state))), np.column_stack(
        (
            z(interaction),
            np.ones(len(state)),
        )
    )


def predict(state, inter, g, action, group, grasp, train, hold, seed, *, bootstrap=0):
    """Predict all three actions at the identical state. Epsilon uses training clusters only."""
    rng = np.random.default_rng(seed)
    s, z = matrices(state, inter, train)
    t, h = np.flatnonzero(train), np.flatnonzero(hold)
    a = action[t]
    # Average by grasp and observed option. Dense adjacent normal windows must not drown pulses.
    _, inv, counts = np.unique(grasp[t] * 3 + a + 1, return_inverse=True, return_counts=True)
    w = 1 / counts[inv]
    w /= w.mean()

    def qmat(index, act):
        return np.column_stack((s[index], z[index] * act[:, None], z[index] * np.abs(act[:, None])))

    actual = qmat(t, a)
    test = np.concatenate([qmat(h, np.full(len(h), v)) for v in OPTIONS])
    v = s[h] @ fit_ridge(s[t], g[t], w)
    q = (test @ fit_ridge(actual, g[t], w)).reshape(3, -1).T
    fake = a.copy()
    for k in np.unique(group[t]):
        m = group[t] == k
        fake[m] = rng.permutation(a[m])
    shuffled = (test @ fit_ridge(qmat(t, fake), g[t], w)).reshape(3, -1).T
    eps = np.zeros((len(h), 3, 3))
    if bootstrap:
        ids = np.unique(group[t])
        # Grouped sufficient statistics avoid repeatedly re-reading overlapping windows.
        gram, moment, total = [], [], []
        for k in ids:
            m = group[t] == k
            gram.append(actual[m].T @ (actual[m] * w[m, None]))
            moment.append(actual[m].T @ (g[t][m] * w[m]))
            total.append(w[m].sum())
        n = len(ids)
        draws = rng.multinomial(n, np.ones(n) / n, size=bootstrap)
        size = actual.shape[1]
        priors = np.eye(size)
        priors[0, 0] = 0
        cov = (draws @ np.reshape(gram, (n, -1))).reshape(-1, size, size)
        cov += priors * (0.003 * (draws @ total))[:, None, None]
        betas = np.linalg.solve(cov, (draws @ moment)[..., None]).squeeze(-1)
        qb = (test @ betas.T).reshape(3, len(h), -1).transpose(1, 0, 2)
        eps = np.quantile(
            np.abs((qb - q[..., None])[:, :, None] - (qb - q[..., None])[:, None]), 0.90, axis=-1
        )
    return v, q, shuffled, eps


def match_features(d, ix):
    """Express pre-trigger discrepancies in units of the physical calipers."""
    x = d["x"][ix].astype(float)
    # Fixed physical calipers. No fit on future returns. Include trajectory, age and command lead.
    return np.column_stack(
        (
            x[:, :2] / 0.25,
            x[:, 3] / 0.5,
            np.tanh(x[:, 10:12] / 0.2),
            d["mean"][ix] / 0.25,
            x[:, 5] / 0.01,
            np.tanh(x[:, 16:18] / 0.5),
        )
    )


def cells(d, ix):
    # Same current N, direction/phase and pulse family. Legacy 5-tick and 9-tick never mix.
    """Match by exact target, phase and pulse family."""
    return np.rint(d["x"][ix, 8] * 10).astype(int) * 10 + phase_ids(d)[ix] + 4 * (d["group"][ix] == 0)


def support(d, ix, action, train, hold):
    """Count nearby distinct training grasps by option, never using a held-out outcome."""
    features = match_features(d, ix)
    key = cells(d, ix)
    grasp = d["grasp"][ix]
    n = np.zeros((len(ix), 3), dtype=np.int16)
    for c in np.unique(key[hold]):
        h = np.flatnonzero(hold & (key == c))
        for k in OPTIONS:
            t = np.flatnonzero(train & (key == c) & (action == k))
            for r in np.unique(grasp[t]):
                j = t[grasp[t] == r]
                for pos in range(0, len(h), 128):
                    a = h[pos : pos + 128]
                    delta = abs(features[a, None] - features[j])
                    close = ((delta.max(-1) <= 1) & ((delta**2).sum(-1) <= 3.0)).any(-1)
                    n[a, k + 1] += close
    return n[hold]


def midrank(q, counts, eps, action):
    """Tied midranks include the actor's own option. Unsupported rows have no quality."""
    j = np.arange(len(q))
    me = action + 1
    difference = q[j, me, None] - q
    tolerance = eps[j, me]
    present = counts > 0
    weights = (difference > tolerance) + 0.5 * (abs(difference) <= tolerance)
    u = (weights * present).sum(1) / np.maximum(present.sum(1), 1)
    ok = present[j, me] & present[:, 1] & (present.sum(1) >= 2)
    return np.where(ok, u, np.nan)


def compatible(initial, trigger, time_delta_ns):
    """Apply the historical force, angle and time tolerances at both ends of the history."""
    limits = np.asarray([0.25, 0.25, 0.5, 0.5])
    return (
        (abs(initial) <= limits).all(axis=-1)
        & (abs(trigger) <= limits).all(axis=-1)
        & (abs(time_delta_ns) <= 40 * MS)
    )


def matches(d, ix, action):
    """Measured pair contrasts, within a group. Nearest natural controls are observational.

    Never count the two directions or repeated triggers in overlapping states as independent
    replicates. Never treat the later same-sign pulses in an old pair as randomized controls.
    """
    feat = match_features(d, ix)
    key = cells(d, ix)
    group, grasp, ages = (d[k][ix] for k in ("group", "grasp", "age_ms"))
    x = d["x"][ix]
    first = np.r_[0, np.flatnonzero(np.diff(d["grasp"])) + 1]
    initial = d["x"][first[grasp], :4]
    write_age = d["write"][ix] - d["edge"][ix]
    planned = d["planned_ns"][ix]
    scheduled_age = planned - d["edge"][ix]
    pairs = []
    for i in np.flatnonzero(action != 0):
        js = np.flatnonzero(
            (group == group[i])
            & (grasp != grasp[i])
            & (key == key[i])
            & (action != action[i])
            & (abs(ages - ages[i]) <= 40)
        )
        if not len(js):
            continue
        delta = abs(feat[js] - feat[i])
        dist = np.square(delta).sum(1)
        both = (planned[i] >= 0) & (planned[js] >= 0)
        # Also match measured opening and approximate scheduled dwell, so G is on the same scale.
        ok = (
            (delta.max(1) <= 1)
            & (dist <= 3)
            & compatible(initial[js] - initial[i], x[js, :4] - x[i, :4], write_age[js] - write_age[i])
            & (~both | (scheduled_age[js] == scheduled_age[i]))
            & (abs(d["duration"][ix[js]] - d["duration"][ix[i]]) <= 0.10)
            & (abs(d["remaining"][ix[js]] - d["remaining"][ix[i]]) <= 0.025)
        )
        for alt in (0, -action[i]):
            good = np.flatnonzero(ok & (action[js] == alt))
            if good.size:
                j = js[good[np.argmin(dist[good])]]
                pairs.append(tuple(sorted((int(i), int(j)))))
    return np.asarray(sorted(set(pairs)), dtype=int).reshape(-1, 2)


def observed_pairs(d, ix, action, rows):
    """Recompute, on the same relative clock, all observed contrasts used to audit rankings."""
    pairs = matches(d, ix, action)
    scores = {}
    for k in np.unique(d["grasp"][ix[pairs]]):
        r = rows[k]
        if "folder" not in r:
            continue
        p = bound(Path(r["folder"]) / "episode.pt", r["episode"])
        e = Episode.restore(torch.load(p, map_location="cpu", weights_only=True))
        u = e.utility
        program = u.cycle if isinstance(u, RandomUtility) else None
        scores[k] = score_grasp(
            u.source,
            u.arrival,
            u.force,
            u.edges,
            e.anchor,
            e.write,
            e.x,
            program=program,
            max_gap_ns=u.max_gap_ns,
        )
    result = []
    for a, b in pairs:
        i, j = ix[[a, b]]
        ga, gb = d["grasp"][[i, j]]
        if ga not in scores or gb not in scores or rows[ga]["parent"] != rows[gb]["parent"]:
            continue
        if d["event"][i] == d["event"][j] == 0 and rows[ga]["pair"] != rows[gb]["pair"]:
            continue
        start = max(d["write"][[i, j]] - d["edge"][[i, j]])
        end = min(d["until"][[i, j]] - d["edge"][[i, j]])
        if not start < end:
            continue

        def values(horizon, start=start, end=end, i=i, j=j):
            if end - start < horizon:
                return [np.nan, np.nan]
            return [
                scores[d["grasp"][k]][d["stage"][k]].window(
                    int(d["edge"][k] + start), int(d["edge"][k] + start + horizon)
                )
                for k in (i, j)
            ]

        short = values(400 * MS)
        whole = values(end - start)
        one = values(1000 * MS)
        result.append((a, b, *short, *whole, *one, start / MS, end / MS))
    return np.array(result, dtype=float).reshape(-1, 10)


def contrasts(pairs, q, action):
    """Average two same-x contrasts. Never subtract predictions made at different states."""
    i, j = pairs[:, :2].T.astype(int)
    a, b = action[i] + 1, action[j] + 1
    return 0.5 * (q[i, a] - q[i, b] + q[j, a] - q[j, b])


def mean_finite(x):
    """Return missing for an entirely unobserved cell."""
    return float(np.nanmean(x)) if np.isfinite(x).any() else None


def goal_only(goal, g, act, train, hold):
    """Negative control using only the goal and option. Fall back to the training option mean."""
    t = np.rint(goal * 10).astype(int)
    out = np.zeros((int(hold.sum()), 3))
    for option in OPTIONS:
        m = train & (act == option)
        if not m.any():
            out[:, option + 1] = g[train].mean()
            continue
        totals = np.bincount(t[m], weights=g[m])
        counts = np.bincount(t[m])
        # Assign unseen goals a training-only prior, retaining the held-out row in the denominator.
        lookup = np.full(int(max(t[hold].max(), t[m].max())) + 1, g[m].mean())
        present = np.flatnonzero(counts)
        lookup[present] = totals[present] / counts[present]
        out[:, option + 1] = lookup[t[hold]]
    return out


def evaluate(pairs, phase, where, g, v, q, fake, act, group, target):
    """Report observed ordering, negative controls and held-group errors by phase."""
    stats = {}
    chosen = np.arange(len(g)), act + 1
    direction, random = contrasts(pairs, q, act), contrasts(pairs, fake, act)
    goal_gap = contrasts(pairs, target, act)
    i, j = pairs[:, :2].T.astype(int)
    delta = pairs[:, 2] - pairs[:, 3]
    for k, key in enumerate(PHASES):
        mask = where & (phase == k)
        valid = mask[i] & mask[j] & np.isfinite(delta) & (abs(delta) > 1e-9)
        y = g[mask]
        qerr = abs(q[chosen][mask] - y)
        verr = abs(v[mask] - y)
        serr = abs(fake[chosen][mask] - y)
        acc = mean_finite((direction[valid] * delta[valid] > 0).astype(float))
        null = mean_finite((random[valid] * delta[valid] > 0).astype(float))
        goal_acc = mean_finite((goal_gap[valid] * delta[valid] > 0).astype(float))
        n_groups = int(len(np.unique(group[i[valid]])))
        normal = valid & ((act[i] == 0) ^ (act[j] == 0))
        orientation = np.where(act[i[normal]] == 0, 1.0, -1.0)
        observed = delta[normal] * orientation
        selected = direction[normal] * orientation
        normal_groups = len(np.unique(group[i[normal]]))
        always = mean_finite((observed > 0).astype(float))
        scored = mean_finite((np.where(selected >= 0, 1.0, -1.0) * observed > 0).astype(float))
        gain = mean_finite(np.where(selected < 0, -observed, 0.0))
        # An unavailable or non-predictive comparison is never a positive-condition label.
        reliable = bool(
            acc is not None
            and n_groups > 1
            and acc > max(0.5, null, goal_acc)
            and qerr.mean() < min(verr.mean(), serr.mean())
        )
        stats[key] = {
            "events": int(mask.sum()),
            "matched": int(valid.sum()),
            "groups": n_groups,
            "normal_groups": normal_groups,
            "always_normal_direction": always,
            "direction_against_normal": scored,
            "selected_interventions": int((selected < 0).sum()),
            "mean_gain_vs_normal": gain,
            "allow_probe_credit": bool(reliable and normal_groups > 1 and scored > always and gain > 0),
            "allow_normal_credit": bool(
                reliable and normal_groups > 1 and always > 0.5 and observed.mean() > 0
            ),
            "goal_direction": goal_acc,
            "signed_gain": mean_finite(np.sign(direction[valid]) * delta[valid]),
            "normal_matches": int(np.sum(valid & ((act[i] == 0) | (act[j] == 0)))),
            "q_mae": mean_finite(qerr),
            "v_mae": mean_finite(verr),
            "shuffled_mae": mean_finite(serr),
            "direction": acc,
            "shuffled_direction": null,
            "reliable": reliable,
        }
    return stats


def adverse_evidence(pairs, n):
    """Exclude the measured loser directly. Opposite short and long signs exclude both."""
    conflict = np.zeros(n, bool)
    for item in pairs:
        a, b = item[:2].astype(int)
        for col in (2, 4, 6):
            gap = item[col] - item[col + 1]
            if np.isfinite(gap) and abs(gap) > 1e-9:
                conflict[b if gap > 0 else a] = True
    return conflict


def admission(q, counts, eps, act, permit, conflict):
    """Return observed-option ranks and conservative training eligibility at one tolerance."""
    rank = midrank(q, counts, eps, act)
    selected = np.arange(len(act)), act + 1
    # A nondominated normal action may teach preservation. A pulse must additionally
    # beat the normal option locally and outperform always-normal on separate groups.
    dominated = ((q - q[selected][:, None] > eps[selected]) & (counts > 0)).any(1)
    improvement = (act == 0) | (q[selected] - q[:, 1] > eps[selected][:, 1])
    return rank, permit & np.isfinite(rank) & ~conflict & ~dominated & improvement


def crossfit(d, rows, seed=42):
    """Five group folds within train. Labels in one fold never affect its predictor or thresholds."""
    ix = np.flatnonzero(np.isfinite(d["g"]))
    gr = d["grasp"][ix]
    groups = d["group"][ix]
    split = d["split"][ix]
    fold = d["fold"][ix]
    train = split == 0
    state, interaction = design(d, ix)
    phase = phase_ids(d)[ix]
    g = d["g"][ix]
    act = np.sign(d["perturb"][ix]).astype(int)
    goal = d["x"][ix, 8]
    pairs = observed_pairs(d, ix, act, rows)
    n = len(ix)
    q, fake, v = np.full((n, 3), np.nan), np.full((n, 3), np.nan), np.full(n, np.nan)
    eps = np.zeros((n, 3, 3))
    targets = np.full_like(q, np.nan)
    counts = np.zeros((n, 3), dtype=int)
    reliable = np.zeros(n, bool)
    credit = np.zeros(n, bool)
    checks = {}
    for outer in [*np.unique(fold[train]), -1]:
        hold = fold == outer if outer >= 0 else ~train
        fit = train & ~hold
        if not hold.any():
            continue
        if np.intersect1d(groups[fit], groups[hold]).size:
            raise ValueError("Split group across train and holdout")
        v[hold], q[hold], fake[hold], eps[hold] = predict(
            state, interaction, g, act, groups, gr, fit, hold, seed + int(outer), bootstrap=96
        )
        counts[hold] = support(d, ix, act, fit, hold)
        targets[hold] = goal_only(goal, g, act, fit, hold)
        if outer == -1:
            inner = evaluate(pairs, phase, fit, g, v, q, fake, act, groups, targets)
        else:
            # Reliability, like the ridge fit itself, must not learn from this fold's outcomes.
            vi, qi, si = np.full_like(v, np.nan), np.full_like(q, np.nan), np.full_like(fake, np.nan)
            ti = np.full_like(q, np.nan)
            for f in np.unique(fold[fit]):
                inn = fit & (fold == f)
                ti[inn] = goal_only(goal, g, act, fit & ~inn, inn)
                vi[inn], qi[inn], si[inn], _ = predict(
                    state, interaction, g, act, groups, gr, fit & ~inn, inn, seed + int(f)
                )
            inner = evaluate(pairs, phase, fit, g, vi, qi, si, act, groups, ti)
        reliable[hold] = np.asarray([inner[p]["reliable"] for p in PHASES])[phase[hold]]
        credit[hold] = np.where(
            act[hold] == 0,
            np.asarray([inner[p]["allow_normal_credit"] for p in PHASES])[phase[hold]],
            np.asarray([inner[p]["allow_probe_credit"] for p in PHASES])[phase[hold]],
        )
        checks[str(outer)] = inner
        print(f"Fold {outer}: {hold.sum()} queries, {reliable[hold].sum()} in rankable phases", flush=True)
    if not (np.isfinite(q).all() and np.isfinite(v).all()):
        raise ValueError("Missing OOF predictions")
    chosen = np.arange(n), act + 1
    diff = q[chosen] - q[:, 1]
    margin = eps[chosen][:, 1]
    conflict = adverse_evidence(pairs, n)
    rank, valid = admission(q, counts, eps, act, credit, conflict)
    gaps = contrasts(pairs, q, act)
    report = {
        name: evaluate(pairs, phase, split == i, g, v, q, fake, act, groups, targets)
        for i, name in enumerate(ROLES)
    }
    report["inner"] = checks
    result = {
        "ix": ix,
        "v": v,
        "q": q,
        "fake": fake,
        "goal_only": targets,
        "eps": eps,
        "delta_q": diff,
        "margin": margin,
        "act": act,
        "advantage": q[chosen] - v,
        "support": counts,
        "phase": phase,
        "u": rank,
        "eligible": valid,
        "conflict": conflict,
        "reliable": reliable,
        "credit": credit,
        "pairs": pairs,
        "gaps": gaps,
    }
    return result, report


def nullable(x):
    """Encode an unobserved scalar as an empty CSV field."""
    return float(x) if np.isfinite(x) else None


def export_scores(out, d, rows, scores, report):
    """Persist both rejected anchors and eligible events with their actual UIDs."""
    s = scores
    ix = s["ix"]
    archive(out / "scores.npz", **s)
    save(out / "ranking.json", report)
    events, oof = [], []
    for j, i in enumerate(ix):
        source = rows[d["grasp"][i]]
        outcome = (
            "unsupported"
            if not np.isfinite(s["u"][j])
            else "rank_unreliable"
            if not s["reliable"][j]
            else "conflict"
            if s["conflict"][j]
            else "no_advantage_over_default"
            if not s["credit"][j]
            else "eligible"
            if s["eligible"][j]
            else "dominated_or_uncertain"
        )
        key = {
            "uid": source["uid"],
            "tick": d["tick"][i],
            "split": source["split"],
            "fold": source["fold"],
            "phase": PHASES[s["phase"][j]],
            "goal_N": d["x"][i, 8],
            "option": s["act"][j],
        }
        events.append(
            dict(
                **key,
                stage=d["stage"][i],
                event=d["event"][i],
                ticks=d["span"][i],
                parent=source["parent"],
                edge_ns=d["edge"][i],
                anchor_ns=d["anchor"][i],
                write_ns=d["write"][i],
                planned_ns=d["planned_ns"][i],
                until_ns=d["until"][i],
                base=d["mean"][i],
                plan=d["proposal"][i],
                sent=d["sent"][i],
                g400=d["g"][i],
                full=nullable(d["whole"][i]),
                g1000=nullable(d["g1"][i]),
            )
        )
        q, support = s["q"][j], s["support"][j]
        oof.append(
            dict(
                **key,
                v=s["v"][j],
                q_minus=q[0],
                q_normal=q[1],
                q_plus=q[2],
                advantage=s["advantage"][j],
                delta_q=s["delta_q"][j],
                epsilon=s["margin"][j],
                support_minus=support[0],
                support_normal=support[1],
                support_plus=support[2],
                u=nullable(s["u"][j]),
                eligible=s["eligible"][j],
                reason=outcome,
            )
        )
    table(out / "events.csv", events)
    table(out / "oof_scores.csv", oof)
    matched = []
    for k, pair in enumerate(s["pairs"]):
        a, b = pair[:2].astype(int)
        matched.append(
            {
                "uid_a": events[a]["uid"],
                "tick_a": events[a]["tick"],
                "option_a": s["act"][a],
                "uid_b": events[b]["uid"],
                "tick_b": events[b]["tick"],
                "option_b": s["act"][b],
                "split": events[a]["split"],
                "start_ms": pair[8],
                "end_ms": pair[9],
                "delta400": nullable(pair[2] - pair[3]),
                "delta_full": nullable(pair[4] - pair[5]),
                "delta1000": nullable(pair[6] - pair[7]),
                "predicted": s["gaps"][k],
            }
        )
    if matched:
        table(out / "observed_pairs.csv", matched)
    coverage = []
    for name in ROLES:
        for k, phase in enumerate(PHASES):
            for action in OPTIONS:
                m = (s["act"] == action) & (s["phase"] == k) & (d["split"][ix] == ROLES.index(name))
                coverage.append(
                    {
                        "split": name,
                        "phase": phase,
                        "option": action,
                        "n": m.sum(),
                        "supported": np.isfinite(s["u"][m]).sum(),
                        "labels": s["eligible"][m].sum(),
                        "high": (s["eligible"][m] & (s["u"][m] >= 0.75)).sum(),
                        "conflicts": s["conflict"][m].sum(),
                    }
                )
    table(out / "coverage.csv", coverage)
