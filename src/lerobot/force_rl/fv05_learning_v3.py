"""FV05 v3a. Offline optimization of complete, independently verified physical training grasps.

The B23 adapter retains the original Episode and v2 clock. This module never grants a
version switch, launches a controller or alters a trace. Rewards are per stage.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from lerobot.force_student.fv04 import RELATIVE, load_policy, specification
from lerobot.force_student.fv04_ds42 import DS_ID
from lerobot.force_student.pilot_data import sha256_file

from .fv05_continuous import CONTINUOUS
from .fv05_data import MS, WIRE
from .fv05_learning import Config, Learner, frozen, layer_report, normalized_proposal, pair_weights
from .fv05_reward import RandomUtility, same_schedule
from .fv05_reward_v3 import confirm_time, score_grasp


@dataclass(frozen=True)
class Options:
    """Physical probe magnitude is not a learning parameter."""

    route: str
    scope: str = "B"
    seed: int = 42
    device: str = "cpu"
    batch: int = 64
    actor_lr: float = 1e-5
    q_lr: float = 1e-4
    q_ratio: float = 0.25
    actor_interval: int = 4
    r_steps: int = 64
    steady: float = 0.1
    q_scale: float = 0.4
    noise_scale: float = 0.4
    retention_scale: float = 0.4
    pair_aux: float = 0.5
    reward: str = "v3a"
    shuffle: bool = False
    equal: bool = False
    # Development matching thresholds. They have no effect on control or device protection.
    match_n: float = 0.25
    match_deg: float = 0.5
    match_ms: float = 40.0

    def __post_init__(self):
        """Reject non-finite settings, including values supplied outside the GUI."""
        if (
            self.scope not in ("A", "B", "C")
            or self.reward not in ("v2", "v3a")
            or any(type(i) is not int for i in (self.seed, self.batch, self.actor_interval, self.r_steps))
            or not 0 <= self.seed < 2**32
            or any(not math.isfinite(x) for x in vars(self).values() if isinstance(x, float))
            or min(self.retention_scale, self.noise_scale, self.q_scale) <= 0
            or min(self.match_deg, self.match_n, self.match_ms, self.steady) < 0
            or (self.equal and self.route != "R")
            or (self.shuffle and self.route != "A")
        ):
            raise ValueError("Invalid v3a optimizer settings")
        self.config()

    def config(self):
        """Keep the legacy architecture, loss units, temperatures and actor optimizer."""
        return Config(
            route=self.route,
            width=self.q_scale,
            device=self.device,
            seed=self.seed,
            batch=self.batch,
            q_lr=self.q_lr,
            actor_lr=self.actor_lr,
            actor_interval=self.actor_interval,
            q_per_transition=self.q_ratio,
            r_steps=self.r_steps,
            utility=True,
            stable_weight=2,
            retention=0.005 if self.route == "A" else 0.05,
            mc_mix=0.5 if self.route == "A" else 0,
            pair_aux=self.pair_aux,
            shuffle=self.shuffle,
            weight="equal" if self.equal else "return",
        )


def stages(e):
    """Keep each original measurement, write and effective boundary intact."""
    u = e.utility
    if u is None or not e.clock.usable.all() or e.end_reason != "timed":
        raise ValueError("Missing complete staircase evidence")
    return score_grasp(
        u.source,
        u.arrival,
        u.force,
        u.edges,
        e.anchor,
        e.write,
        e.x,
        program=u.cycle if isinstance(u, RandomUtility) else None,
        max_gap_ns=u.max_gap_ns,
    )


def diagnostics(e, scores):
    """Physical T10/T25 start at contact or retarget, independent of the first reward write."""
    u = e.utility
    rows = []
    for i, (part, interval) in enumerate(zip(scores, e.slices, strict=True)):
        lo, hi = u.edges[i : i + 2]
        goal = float(u.goals[i]) if isinstance(u, RandomUtility) else float(e.x[interval][0, 8])
        seen = (u.source > lo) & (u.arrival <= hi)
        t, f = u.source[seen], u.force[seen]
        row = {
            "stage": i,
            "target_N": goal,
            "utility_v3a": part.score,
            **part.parts,
            "directional_peak_N": part.directional_peak_N,
            "action_rms_deg": float(np.sqrt(np.mean(e.sent[interval] ** 2))),
        }
        for tag, band in (("T10", 0.10), ("T25", 0.25)):
            hit = confirm_time(t, f, goal, band, max_gap_ns=u.max_gap_ns)
            value = float((hit - lo) / MS) if hit is not None else None
            row[tag + "_ms"] = value
            row["cap3000_" + tag + "_ms"] = 3000 if value is None else min(3000, value)
        dt = np.maximum(0, t[1:] - np.maximum(t[:-1], hi - 2000 * MS))
        error = abs(f[:-1] - goal)
        row["late_mae_N"] = float(dt @ error / dt.sum())
        row["late_band03"] = float(dt @ (error <= 0.03) / dt.sum())
        rows.append(row)
    return rows


def match(group, scores, opt):
    """Compare opposite, unaltered primary interventions on shared witnessed support only."""
    if len(group) != 2:
        raise ValueError("missing partner")
    a, b = group
    if (
        a.uid == b.uid
        or a.sign * b.sign != -1
        or any(getattr(a, k) != getattr(b, k) for k in ("condition", "parent", "version", "visible", "pair"))
        or a.utility.probe != b.utility.probe
        or not same_schedule(a.utility, b.utility)
        or a.utility.probe < 0
        or bool(a.bursts) != bool(b.bursts)
        or a.burst_budget_deg != b.burst_budget_deg
        or (
            a.bursts
            and (replace(a.bursts[0], sign=-a.bursts[0].sign) != b.bursts[0] or a.bursts[1:] != b.bursts[1:])
        )
    ):
        raise ValueError("different parents, target sequence or primary event")
    k = a.utility.probe
    initial, starts, stops = [], [], []
    for e in group:
        take = np.flatnonzero(e.primary)
        ticks = e.bursts[0].ticks if e.bursts else 5
        if len(take) != ticks or np.any(np.diff(take) != 1) or np.any(abs(e.sent - e.proposal) > WIRE):
            raise ValueError("missing, altered or incomplete exploration")
        initial.append(e.x[[0, take[0]], :4])
        starts.append(int(e.write[take[0]] - e.utility.edges[k]))
        stop = int(np.diff(e.utility.edges)[k])
        if len(e.bursts) > 1 and e.bursts[1].stage == k:
            # The later intervention may affect every subsequent return on this plateau.
            stop = min(stop, e.bursts[1].offset_ms * MS)
        stops.append(stop)
    diff = np.abs(initial[0] - initial[1])
    if (diff > [opt.match_n, opt.match_n, opt.match_deg, opt.match_deg]).any() or abs(
        starts[1] - starts[0]
    ) > opt.match_ms * MS:
        raise ValueError("different initial or trigger state/time")
    lo, hi = max(starts), min(stops)
    if lo >= hi:
        raise ValueError("no common primary-event observation window")

    def values(end):
        return [
            scores[e.uid][k].window(int(e.utility.edges[k]) + lo, int(e.utility.edges[k]) + end)
            if opt.reward == "v3a"
            else e.utility.score_after(lo, end)
            for e in group
        ]

    length = min(hi, lo + 400 * MS)
    short = values(length) if opt.reward == "v3a" else None
    long = values(hi)
    return {
        "start_ns": lo,
        "end_ns": hi,
        "returns": long,
        "short_400ms": short,
        "flip": bool(short and (short[0] - short[1]) * (long[0] - long[1]) < 0),
        "max_initial_or_trigger_gap": diff.max(0).tolist(),
        "trigger_gap_ms": abs(starts[1] - starts[0]) / MS,
    }


def pairs(episodes, scores, opt):
    """Return complete pairs and the reason for every exclusion."""
    groups = defaultdict(list)
    for e in episodes:
        groups[e.pair].append(e)
    valid, excluded = [], {}
    for name, g in groups.items():
        try:
            details = match(g, scores, opt)
        except ValueError as exc:
            excluded[name] = str(exc)
            continue
        valid.append((g, details))
    return valid, excluded


def replay_masks(episodes, scope):
    """Require both signed interventions in a local bin for all B/C policy updates.

    Only the A reference uses every attributable probe. Recovery does not
    become exploration. A single-grasp pulse is not independent two-sided support.
    """
    x = np.concatenate([e.x for e in episodes])
    active = np.concatenate([e.attributed for e in episodes])
    recovery = np.zeros(len(x), bool)
    segment = np.empty(len(x), int)
    event = np.full(len(x), -1)
    signs = np.zeros(len(x))
    pos = first_event = 0
    grasps = np.empty(len(x), int)
    for i, e in enumerate(episodes):
        s = slice(pos, pos + len(e.x))
        stage = np.searchsorted(e.utility.edges[1:-1], e.anchor, side="right")
        segment[s] = stage + pos
        grasps[s] = i
        local = active[s]
        ids = e.event_ids
        signs[s] = np.sign(e.perturb)
        event[s][local] = ids[local] + first_event
        indices = np.flatnonzero(local)
        if len(indices):
            starts = indices[np.r_[True, np.diff(ids[indices]) != 0]]
            latest = np.searchsorted(e.write[starts], e.anchor, side="right") - 1
            j = starts[latest]
            ok = (latest >= 0) & (e.anchor - e.write[j] <= 400 * MS) & (stage == stage[j]) & e.clock.usable
            ok &= (abs(e.sent - e.proposal) <= WIRE) & (ids < 0)
            recovery[s] = ok
            event[s][ok] = first_event + ids[j[ok]]
        first_event += max(1, len(e.bursts))
        pos = s.stop
    # Bins use the effective goal, signed error magnitude, trend and command lead.
    trend = x[:, 10:12].mean(1)
    keys = np.column_stack(
        (
            x[:, 8],
            np.sign(x[:, 9]),
            np.digitize(abs(x[:, 9]), [0.1, 0.25, 0.5]),
            np.where(x[:, 12] > 0, np.digitize(trend, [-0.5, 0.5]), -1),
            np.digitize(x[:, 3], [-0.5, 0.5]),
        )
    )
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    support = np.isin(inv, np.intersect1d(inv[active & (signs > 0)], inv[active & (signs < 0)]))
    if any(e.bursts for e in episodes):
        # Two different signs in a single grasp do not constitute independent support.
        distinct = np.unique(np.column_stack((inv[active], grasps[active])), axis=0)
        counts = np.bincount(distinct[:, 0], minlength=inv.max() + 1)
        support &= counts[inv] >= 2
    allowed = active.copy() if scope == "A" else support & ((active | recovery) if scope == "B" else True)
    allowed &= np.concatenate([abs(e.sent - e.proposal) <= WIRE for e in episodes])
    entropy = allowed.copy()
    return {
        "behavior": active,
        "recovery": recovery,
        "supported": support,
        "policy": allowed,
        "entropy": entropy,
        "segment": segment,
        "event": event,
    }


def balanced(mask, group, size, rng):
    """Draw groups uniformly, then rows within groups. Use separate draws for Q and actor."""
    ids = np.flatnonzero(mask)
    if not len(ids) or not size:
        return np.empty(0, dtype=int)
    ids = ids[np.argsort(group[ids], kind="stable")]
    _, start, count = np.unique(group[ids], return_index=True, return_counts=True)
    which = rng.integers(len(count), size=size)
    return ids[start[which] + rng.integers(count[which])]


def minibatches(masks, batch, steps, rng):
    """Build separate, source-stratified Q and policy batches."""
    local = masks["behavior"] | masks["recovery"]

    def draw(mask, group, n):
        ids = balanced(mask, masks[group], n * steps, rng)
        return ids.reshape(steps, -1)

    n = batch // 4 if local.any() else 0
    q = np.hstack((draw(local, "event", n), draw(~local, "segment", batch - n)))
    policy = masks["policy"]
    # Reserve equal mass for each represented source. All rows are from distinct draws from Q.
    groups = [
        (policy & masks["behavior"], "event"),
        (policy & masks["recovery"], "event"),
        (policy & ~local, "segment"),
    ]
    groups = [(m, g) for m, g in groups if m.any()]
    actor = (
        np.hstack(
            [
                draw(m, g, batch // len(groups) + int(i < batch % len(groups)))
                for i, (m, g) in enumerate(groups)
            ]
        )
        if groups
        else np.empty((steps, 0), int)
    )
    return q, actor


class Trainer(Learner):
    """One opt-in lineage. Use original physical episodes without inheriting their optimizers."""

    def __init__(self, inputs: Path, opt: Options, *, source="physical"):
        """Use the original architecture and start with empty optimizer state."""
        if source not in ("mock", "physical"):
            raise ValueError("Invalid training source")
        super().__init__(inputs / "S0.pt", inputs / "retention.npz", opt.config(), source)
        self.source = source
        self.evidence = f"v3a_{source}_replay"
        self.options = opt
        self.sampling = np.random.default_rng(opt.seed)
        self.random_labels = np.random.default_rng(opt.seed + 2431)
        self.scores = {}

    def _sample(self, x, active):
        mean = self.actor(x)
        eps = torch.randn(mean.shape, generator=self.rng, device=self.device)
        ratio = self.options.noise_scale / self.options.q_scale
        u, logp = normalized_proposal(mean, self.options.noise_scale, self.log_sigma.exp(), eps, active)
        return u * ratio, torch.where(active, logp - math.log(ratio), 0.0)

    def _penalty(self):
        p = super()._penalty() * (self.cfg.width / self.options.retention_scale) ** 2
        if self.steady is not None:
            x, y = self.steady
            p = p + self.options.steady * ((self.actor(x) - y) / self.options.retention_scale).square().mean()
        return p

    def _anchors(self, eps):
        self.steady = None
        if not self.options.steady:
            return
        late = []
        for e in eps:
            idx = np.searchsorted(e.utility.edges[1:-1], e.anchor, side="right")
            keep = (e.anchor - e.utility.edges[idx] >= 1000 * MS) & ~e.attributed & (abs(e.x[:, 9]) <= 0.03)
            late.append(e.x[keep])
        x = np.concatenate(late)
        if len(x):
            buckets = [x[x[:, 8] == g] for g in np.unique(x[:, 8])]
            n = min(256, min(map(len, buckets)))
            fixed = self._tensor(
                np.concatenate([b[np.linspace(0, len(b) - 1, n, dtype=int)] for b in buckets])
            )
            self.steady = (fixed, self.s0(fixed))

    def _rwr_v3(self, valid, progress):
        if not valid:
            return {"skip": "no matched primary interventions"}
        xs, labels, weights = [], [], []
        for group, row in valid:
            w = pair_weights(row["returns"], self.cfg)
            row["weights"] = w.tolist()
            for e, v in zip(group, w, strict=True):
                xs.append(e.x[e.primary])
                labels.append(e.sent[e.primary])
                weights.extend([v / len(valid) / len(labels[-1])] * len(labels[-1]))
        x, y, w = map(self._tensor, (np.concatenate(xs), np.concatenate(labels), weights))
        for j in range(self.cfg.r_steps):
            fit = (w * ((self.actor(x) - y) / self.options.retention_scale).square()).sum()
            self._actor_step(fit + self._penalty())
            if j % 16 == 0 or j + 1 == self.cfg.r_steps:
                progress(j + 1, self.cfg.r_steps)
        return {"weighted_mse": float(fit.detach()), "labels": len(x)}

    def _aux(self, valid):
        if not valid or not self.cfg.pair_aux:
            return None
        xx, rem, a, m, idx, s, gaps = [], [], [], [], [], [], []
        for i, (group, row) in enumerate(valid):
            gap = row["returns"][0] - row["returns"][1]
            if abs(gap) < self.cfg.tie_utility:
                gap = 0.0
            if self.options.shuffle:
                gap *= self.random_labels.choice([-1, 1])
            gaps.append(gap)
            for j, e in enumerate(group):
                ix = e.primary
                xx.append(e.x[ix])
                rem.append(e.remaining[ix])
                a.append(e.sent[ix])
                m.append(e.mean[ix])
                idx.extend([i] * int(ix.sum()))
                s.extend([1 - 2 * j] * int(ix.sum()))
        state = self._state(self._tensor(np.concatenate(xx)), self._tensor(np.concatenate(rem)))
        return (
            torch.cat((state, state)),
            self._tensor(np.concatenate(a + m)) / self.cfg.width,
            torch.as_tensor(idx, device=self.device),
            self._tensor(s)[:, None],
            self._tensor(gaps)[:, None],
        )

    def _sac_v3(self, eps, new, progress):
        c = self.cfg
        masks = replay_masks(eps, self.options.scope)
        x = self._tensor(np.concatenate([e.x for e in eps]))
        state = self._state(x, self._tensor(np.concatenate([e.remaining for e in eps])))
        action = self._tensor(np.concatenate([e.sent for e in eps])) / c.width
        entropy = torch.as_tensor(masks["entropy"], device=self.device)
        # Match both objectives at one utility unit per stage, including v2 controls.
        pieces = (
            [s.increments for e in eps for s in self.scores[e.uid]]
            if self.options.reward == "v3a"
            else [e.clock.reward[part] * len(e.slices) for e in eps for part in e.slices]
        )
        r = np.concatenate(pieces)
        if c.shuffle:
            r = self.random_labels.permutation(r)
        cuts = np.cumsum(list(map(len, pieces)))
        cont = np.ones(len(r), bool)
        cont[cuts - 1] = False
        mc = np.concatenate([np.cumsum(p[::-1])[::-1] for p in np.split(r, cuts[:-1])])
        reward, physical = map(self._tensor, (r, mc))
        more = torch.as_tensor(cont, device=self.device)
        warm = c.warmup if not self.q_steps else 0
        count = round(sum(len(e.x) for e in new) * c.q_per_transition)
        if count < 1:
            return {"skip": "Q update budget rounds to zero"}
        qidx, aidx = minibatches(masks, c.batch, warm + count, self.sampling)
        valid, _ = pairs(eps, self.scores, self.options)
        aux = self._aux(valid)
        unique_events = np.unique(masks["event"][masks["behavior"]])
        do_actor = (
            len(unique_events) >= 2
            and bool(aidx.shape[1])
            and len([e for e in eps if e.attributed.any()]) >= 2
            and all(any(np.any(e.perturb[e.attributed] * sign > 0) for e in eps) for sign in (-1, 1))
        )
        novel = []
        used = []
        for j, (qi, ai) in enumerate(zip(qidx, aidx, strict=True)):
            idx = torch.as_tensor(qi, device=self.device)
            with torch.no_grad():
                future = idx[more[idx]] + 1
                u, lp = self._sample(x[future], entropy[future])
                y = reward[idx].clone()
                y[more[idx]] += self.target.minimum(state[future], u) - self.log_alpha.exp() * lp
                y = torch.lerp(y, physical[idx], c.mc_mix)
            td = (self.q(state[idx], action[idx]) - y[:, None]).square().mean()
            loss = td + c.pair_aux * self._contrast(aux) if aux is not None else td
            self.q_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.q.parameters(), 1.0, error_if_nonfinite=True)
            self.q_opt.step()
            self.q_steps += 1
            with torch.no_grad():
                torch._foreach_lerp_(list(self.target.parameters()), list(self.q.parameters()), c.polyak)
            if j % 100 == 0 or j + 1 == len(qidx):
                progress(j + 1, len(qidx))
            if not do_actor or j < warm or (j - warm + 1) % c.actor_interval:
                continue
            used.append(int(np.unique(ai).size))
            ix = torch.as_tensor(ai, device=self.device)
            self.q.requires_grad_(False)
            u, lp = self._sample(x[ix], entropy[ix])
            q = self.q.minimum(state[ix], u)
            self._actor_step((self.log_alpha.detach().exp() * lp - q).mean() + self._penalty())
            self.q.requires_grad_(True)
            temp = -(self.log_alpha * (lp.detach() + c.entropy)).mean()
            self.temp_opt.zero_grad(set_to_none=True)
            temp.backward()
            self.temp_opt.step()
            novel.append(float(((u.detach() - action[ix]).abs() > 1).float().mean()))
        detail = {k: int(masks[k].sum()) for k in ("behavior", "recovery", "supported", "policy", "entropy")}
        if not used:
            detail["skip"] = "insufficient two-sided support" if not do_actor else "no scheduled actor step"
        detail.update(
            events=len(unique_events),
            td_mse=float(td.detach()),
            warmup=warm,
            off_support=float(np.mean(novel)) if novel else None,
            sigma=float(self.log_sigma.detach().exp()),
            alpha=float(self.log_alpha.detach().exp()),
            q_unique=[int(np.unique(i).size) for i in qidx],
            actor_unique=used,
        )
        return detail

    @torch.no_grad()
    def rank(self, new):
        """First-action and summed-advantage diagnostics before seeing a new pair in replay."""
        if any(
            e.evidence != self.source
            or e.uid in {p.uid for p in self.experience}
            or self.cfg.route not in e.visible
            for e in new
        ):
            raise ValueError("Held-out pairs must be disjoint and route-specific")
        scores = {e.uid: stages(e) for e in new}
        good, bad = pairs(new, scores, self.options)
        results = {}
        for group, meta in good:
            row = {
                **meta,
                "target_N": float(group[0].x[group[0].primary][0, 8]),
                "stage": group[0].utility.probe,
                "first_q_correct": None,
                "advantage_correct": None,
            }
            if self.cfg.route == "A" and self.q_steps:
                q, adv = [], []
                for e in group:
                    mask = e.primary
                    state = self._state(self._tensor(e.x[mask]), self._tensor(e.remaining[mask]))
                    actual = self.q.minimum(state, self._tensor(e.sent[mask]) / self.cfg.width)
                    base = self.q.minimum(state, self._tensor(e.mean[mask]) / self.cfg.width)
                    q.append(float(actual[0]))
                    adv.append(float((actual - base).sum()))
                delta = meta["returns"][0] - meta["returns"][1]
                row.update(first_q=q, advantages=adv)
                if abs(delta) >= self.cfg.tie_utility:
                    row.update(
                        first_q_correct=(q[0] - q[1]) * delta > 0,
                        advantage_correct=(adv[0] - adv[1]) * delta > 0,
                    )
            results[group[0].pair] = row
        return {"pairs": results, "excluded": bad}

    def fit(self, new, progress):
        """No held-out or past-version optimizer state is ever read into a new lineage."""
        eps = self.experience + new
        if (
            not new
            or len({e.uid for e in eps}) != len(eps)
            or any(self.cfg.route not in e.visible or e.evidence != self.source or not e.sign for e in eps)
        ):
            raise ValueError("Foreign, duplicated or frozen grasp")
        self.scores.update({e.uid: stages(e) for e in new})
        self.old = frozen(self.actor)
        self._retention()
        self._anchors(eps)
        valid, bad = pairs(new, self.scores, self.options)
        a, q = self.a_steps, self.q_steps
        info = self._sac_v3(eps, new, progress) if self.cfg.route == "A" else self._rwr_v3(valid, progress)
        self.experience.extend(new)
        self.round += 1
        with torch.no_grad():
            x = torch.cat(self.d_groups)
            pred = self.actor(x)
            base = pred - self.s0(x)
            drift = pred - self.old(x)
        return dict(
            new=[e.uid for e in new],
            scores={e.uid: [z.score for z in self.scores[e.uid]] for e in new},
            observed={e.uid: diagnostics(e, self.scores[e.uid]) for e in new},
            paired={g[0].pair: meta for g, meta in valid},
            excluded=bad,
            actor_steps=self.a_steps - a,
            q_steps=self.q_steps - q,
            drift_parent_deg=float(drift.square().mean().sqrt()),
            drift_s0_deg=float(base.square().mean().sqrt()),
            change=layer_report(self.old, self.actor),
            **info,
        )

    def save_candidate(self, folder, check_x, *, continuous_lock=None, base_epoch=0):
        """Write a research candidate and verify its output after reloading."""
        if not self.a_steps:
            return None
        policy = folder / "candidate.pt"
        if len(self.experience) <= self.version:
            raise ValueError("Already exported this group")
        identity = {
            "source": f"fv05_{self.evidence}_{self.cfg.route}",
            "epoch": base_epoch + len(self.experience),
            "seed": self.cfg.seed,
            "updates": self.a_steps,
            "q_steps": self.q_steps,
            "parent": self.parent,
            "s0": DS_ID["sha256"],
            "config": asdict(self.options),
            "evidence": self.evidence,
            "retention": self.retention_hash,
            "training_uids": [e.uid for e in self.experience],
            "behavior_parents": [e.parent for e in self.experience],
            "research_only": True,
        }
        if continuous_lock is not None:
            identity.update(continuous_study=CONTINUOUS, lock_sha256=continuous_lock)
        with policy.open("xb") as stream:
            torch.save(
                {
                    "model": self.deployment().state_dict(),
                    "specification": specification("MLP-Summary", RELATIVE),
                    "provenance": identity,
                },
                stream,
            )
        sha = sha256_file(policy)
        loaded, _, origin = load_policy(policy)
        if origin != identity:
            raise ValueError("Candidate identity changed")
        np.testing.assert_array_equal(self.deployment().predict(check_x), loaded.predict(check_x))
        self.parent, self.version = sha, len(self.experience)
        return sha
