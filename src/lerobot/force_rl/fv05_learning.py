"""Finite-horizon full-network SAC and paired return-weighted regression for the FV04 actor."""

from __future__ import annotations

import copy
import math
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from lerobot.force_student.fv04 import RELATIVE, load_policy, specification
from lerobot.force_student.fv04_ds42 import DS_ID
from lerobot.force_student.pilot_data import sha256_file

from .fv05_data import MS, WIRE, Episode, matched


@dataclass(frozen=True)
class Config:
    """Optimization parameters, independent of any physical exploration grant."""

    route: str
    width: float
    seed: int = 42
    device: str = "cpu"
    actor_lr: float = 1e-5
    retention: float = 0.05
    q_per_transition: float = 0.5
    actor_interval: int = 4
    q_lr: float = 1e-4
    polyak: float = 0.005
    warmup: int = 32
    batch: int = 64
    entropy: float = 0.25
    alpha: float = 0.001
    shuffle: bool = False
    mc_mix: float = 0.0
    horizon_prior: bool = False
    focus: bool = False
    stratify_q: bool = False
    stable_weight: float = 1.0
    pair_aux: float = 0.0
    fixed_gap_ms: float = 0.0
    r_steps: int = 8
    utility: bool = False
    tau_utility: float = 0.03
    tie_utility: float = 0.003
    tau_ms: float = 30.0
    tie_ms: float = 10.0
    weight: str = "return"
    replay_pairs: int = 0
    max_shift: float = 0.5

    def __post_init__(self):
        """Validate both the optimization and evidence-control settings."""
        if (
            self.route not in ("A", "R")
            or self.device not in ("cuda", "cpu")
            or self.weight not in ("return", "equal", "reverse")
            or not (0 < self.polyak <= 1 and 0 <= self.mc_mix <= 1 and self.retention >= 0)
            or not (
                self.batch >= 4
                and self.actor_interval >= 1
                and self.r_steps > 0
                and self.q_per_transition > 0
            )
            or not (self.width > 0 and self.tau_ms > 0 and self.tie_ms >= 0 and self.max_shift > 0)
            or self.fixed_gap_ms < 0
            or not (self.tau_utility > 0 and self.tie_utility >= 0)
            or (self.utility and (self.horizon_prior or self.fixed_gap_ms))
            or self.pair_aux < 0
            or self.stable_weight <= 0
            or self.replay_pairs < 0
            or self.warmup < 0
            or min(self.actor_lr, self.q_lr, self.alpha) <= 0
            or any(not math.isfinite(v) for v in vars(self).values() if isinstance(v, (int, float)))
        ):
            raise ValueError("Invalid FV05 configuration")


def tensor(a):
    """Use the same CPU precision as the original feedback checkpoint."""
    return torch.as_tensor(a, dtype=torch.float32)


def draw(n, k, rng):
    """Sample replacement indices from the private training generator."""
    return torch.randint(n, (k,), generator=rng, device=rng.device)


def frozen(net):
    """Make a detached inference snapshot with independent storage."""
    return copy.deepcopy(net).requires_grad_(False).eval()


def clone_s0(path):
    """Start both routes from the exact original, with all six tensors enabled."""
    if sha256_file(path) != DS_ID["sha256"]:
        raise ValueError("Missing exact D-Summary S0")
    net, _, origin = load_policy(path)
    if (
        origin["epoch"] != 135
        or net.normalization != RELATIVE
        or net.method != "MLP-Summary"
        or sum(p.numel() for p in net.parameters()) != 26881
        or int(net.gate.sum()) != 22
    ):
        raise ValueError("Unexpected S0 architecture, mask or source")
    return net.train().requires_grad_(True)


def normalized_proposal(mean, width, sigma, eps, active):
    """Density in u=proposal/width. Translation can put u outside [-1,1]."""
    z = sigma * eps
    noise = torch.tanh(z)
    log_jac = 2 * (math.log(2) - z - functional.softplus(-2 * z))
    logp = -0.5 * (eps.square() + math.log(2 * math.pi)) - sigma.log() - log_jac
    return mean / width + torch.where(active, noise, 0.0), torch.where(active, logp, 0.0)


def pair_weights(returns, config):
    """Weight an identified pair, preserving unresolved ties."""
    dt = float(returns[0] - returns[1])
    if config.weight == "equal" or abs(dt) < (config.tie_utility if config.utility else config.tie_ms):
        return np.array([0.5, 0.5])
    logits = np.asarray(returns, dtype=float) / (config.tau_utility if config.utility else config.tau_ms)
    w = np.exp(logits - logits.max())
    w = w / w.sum()
    return w[::-1] if config.weight == "reverse" else w


def pair_list(episodes):
    """Keep unmatched and unusable partners visible in the update ledger."""
    groups = defaultdict(list)
    for e in episodes:
        groups[e.pair].append(e)
    good, bad = [], {}
    for uid, g in groups.items():
        if len(g) != 2:
            bad[uid] = "missing or duplicate partner"
            continue
        try:
            origin, returns = matched(*g)
        except ValueError as exc:
            bad[uid] = str(exc)
            continue
        good.append((g, origin, returns))
    return good, bad


def layer_report(old, actor):
    """Compare original trainable tensors and verify that masked inputs never move."""
    report = {}
    for (k, prev), (name, new) in zip(old.named_parameters(), actor.named_parameters(), strict=True):
        delta = new.detach() - prev.detach()
        if k != name or not torch.isfinite(delta).all():
            raise ValueError("Nonfinite or restructured actor")
        report[k] = {
            "n": delta.numel(),
            "changed": int(torch.count_nonzero(delta)),
            "l2": float(delta.norm()),
            "max": float(delta.abs().max()),
        }
    if not torch.equal(old.action[0].weight[:, old.gate == 0], actor.action[0].weight[:, actor.gate == 0]):
        raise ValueError("Masked input weights moved")
    return report


class Twin(nn.Module):
    """Independent Qs see only the allowed normalized features, remaining time and action."""

    def __init__(self, active, *, horizon_prior=False):
        """Initialize independent heads with no shared learned parameters."""
        super().__init__()
        self.horizon_prior = horizon_prior
        self.values = nn.ModuleList(
            nn.Sequential(
                nn.Linear(active + 2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)
            )
            for _ in range(2)
        )

    def forward(self, state, action):
        """Evaluate both values in normalized proposal coordinates."""
        v = torch.cat((state, action[:, None]), dim=1)
        values = torch.cat([q(v) for q in self.values], dim=1)
        # Known upper bound on *physical* return, with an unconstrained learned soft correction.
        return state[:, -1:] + 0.05 * values if self.horizon_prior else values

    def minimum(self, state, action):
        """Use the conservative value for the actor and soft target."""
        return self(state, action).amin(dim=1)


class Learner:
    """Single route, between grasps only. The inference instance never shares trainable tensors."""

    def __init__(self, s0: Path, retention: Path, config: Config, evidence: str):
        """Restore S0 and a train-only anchor set before creating any optimizer."""
        if evidence not in ("simulation", "mock", "physical"):
            raise ValueError("No learning from historical or frozen evaluation logs")
        self.cfg = config
        self.evidence = evidence
        self.device = torch.device(config.device)
        self.s0 = clone_s0(s0).to(self.device)
        self.s0.requires_grad_(False).eval()
        self.actor = copy.deepcopy(self.s0).train().requires_grad_(True)
        self.parent = DS_ID["sha256"]
        self.version = 0
        self.q_steps = self.a_steps = self.round = 0
        self.rng = torch.Generator(device=self.device).manual_seed(config.seed)
        self.shuffle_rng = torch.Generator(device=self.device).manual_seed(config.seed + 2431)
        self.experience = []
        self.retention_hash = sha256_file(retention)
        with np.load(retention, allow_pickle=False) as r:
            if len(set(r["uid"])) != 14 or len(r["x"]) != 2080 or int(r["build"].sum()) != 474:
                raise ValueError("Missing D train-only anchors")
            self.d_groups = [self._tensor(r["x"][m]) for m in (r["build"], ~r["build"])]
        params = list(self.actor.parameters())
        if config.route == "A":
            with torch.random.fork_rng():
                torch.manual_seed(config.seed)
                self.q = Twin(int(self.actor.gate.sum()), horizon_prior=config.horizon_prior).to(self.device)
            self.target = frozen(self.q)
            self.q_opt = torch.optim.Adam(self.q.parameters(), lr=config.q_lr)
            self.log_sigma = nn.Parameter(self._tensor(math.log(0.45)))
            self.log_alpha = nn.Parameter(self._tensor(math.log(config.alpha)))
            params.append(self.log_sigma)
            self.temp_opt = torch.optim.Adam([self.log_alpha], lr=config.q_lr)
        self.opt = torch.optim.Adam(params, lr=config.actor_lr)

    def _tensor(self, data):
        return torch.as_tensor(data, dtype=torch.float32, device=self.device)

    def deployment(self, *, previous=False):
        """The between-grasp learner may run on CUDA. Each control copy stays on CPU."""
        return frozen(self.old if previous else self.actor).cpu()

    def _retention(self):
        """Equal weight across available source and phase strata. Anchor to the frozen parent."""
        groups = list(self.d_groups)
        if self.experience:
            x = self._tensor(np.concatenate([e.x[e.clock.usable] for e in self.experience]))
            early = (
                self._tensor(
                    np.concatenate(
                        [
                            (
                                e.anchor
                                - (
                                    e.start
                                    if e.utility is None
                                    else e.utility.edges[
                                        np.searchsorted(e.utility.edges[1:-1], e.anchor, side="right")
                                    ]
                                )
                            )[e.clock.usable]
                            for e in self.experience
                        ]
                    )
                )
                < 600 * MS
            )
            groups.extend(x[m] for m in (early, ~early) if m.any())
        self.pool = [(x, self.old(x)) for x in groups]

    def _penalty(self):
        k = self.cfg.batch // len(self.pool)
        ids = [draw(len(x), k, self.rng) for x, _ in self.pool]
        x = torch.cat([g[0][i] for g, i in zip(self.pool, ids, strict=True)])
        y = torch.cat([g[1][i] for g, i in zip(self.pool, ids, strict=True)])
        error = ((self.actor(x) - y) / self.cfg.width).square()
        if self.cfg.stable_weight != 1:
            stable = x[:, 9].abs() <= 0.1
            error = error * torch.where(stable, self.cfg.stable_weight, 1.0)
        return error.mean() * self.cfg.retention

    def _actor_step(self, loss):
        if not torch.isfinite(loss):
            raise ValueError("Actor diverged")
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0, error_if_nonfinite=True)
        self.opt.step()
        self.a_steps += 1

    def _rwr(self, new):
        c = self.cfg
        pairs, missing = pair_list(new)
        report = {"new_pairs": len(pairs), "unpaired": missing, "history_pairs": 0}
        if not pairs:
            return {**report, "skipped": "no attributable matched pair"}
        if c.replay_pairs:
            prior, _ = pair_list(self.experience)
            for g, origin, returns in reversed(prior):
                if report["history_pairs"] >= c.replay_pairs:
                    break
                # Bound actual output drift on the original exploration states, not just version age.
                shift = max(
                    float(
                        np.max(
                            abs(
                                self.old(self._tensor(e.x[e.attributed])).cpu().numpy() - e.mean[e.attributed]
                            )
                        )
                    )
                    for e in g
                )
                if shift <= c.max_shift * c.width:
                    pairs.append((g, origin, returns))
                    report["history_pairs"] += 1
        counts = Counter(g[0].condition for g, _, _ in pairs)
        inputs, labels, weights, grab_weights, rows = [], [], [], [], []
        for g, origin, returns in pairs:
            effective = returns if not c.fixed_gap_ms else np.array([c.fixed_gap_ms * g[0].sign, 0.0])
            w = pair_weights(effective, c)
            pair_mass = 1 / (len(counts) * counts[g[0].condition])
            for e, v in zip(g, w, strict=True):
                mask = e.attributed
                inputs.append(e.x[mask])
                labels.append(e.sent[mask])
                grab_weights.append(pair_mass * v)
                weights.extend([pair_mass * v / mask.sum()] * mask.sum())
            rows.append(
                {
                    "pair": g[0].pair,
                    "parent": g[0].parent,
                    "version": g[0].version,
                    "condition": g[0].condition,
                    "uids": [e.uid for e in g],
                    "sign": [e.sign for e in g],
                    "common_ns": origin,
                    ("event_utilities" if c.utility else "returns_ms"): returns.tolist(),
                    "weights": w.tolist(),
                    "labels": [int(e.attributed.sum()) for e in g],
                }
            )
        x, y, w = (
            self._tensor(np.concatenate(inputs)),
            self._tensor(np.concatenate(labels)),
            self._tensor(weights),
        )
        if not torch.isclose(w.sum(), self._tensor(1.0)):
            raise ValueError("Imbalanced RWR weight mass")
        for _ in range(c.r_steps):
            fit = (w * ((self.actor(x) - y) / c.width).square()).sum()
            penalty = self._penalty()
            self._actor_step(fit + penalty)
        return {
            **report,
            "pairs": rows,
            "non_equal": sum(p["weights"][0] != 0.5 for p in rows),
            "ess": float(1 / np.square(grab_weights).sum()),
            "weighted_fit": float(fit.detach()),
            "penalty": float(penalty.detach()),
        }

    def _state(self, x, remaining):
        return torch.cat((self.s0.normalize(x)[:, self.s0.gate.bool()], remaining[:, None]), dim=1)

    def _sample(self, x, active):
        mean = self.actor(x)
        eps = torch.randn(mean.shape, generator=self.rng, device=self.device)
        return normalized_proposal(mean, self.cfg.width, self.log_sigma.exp(), eps, active)

    def _replay(self, episodes):
        """One index per decision. No wrap from a failure, hole or final state to another grasp."""
        x = self._tensor(np.concatenate([e.x for e in episodes]))
        remain = self._tensor(np.concatenate([e.remaining for e in episodes]))
        active = torch.from_numpy(np.concatenate([abs(e.perturb) > WIRE for e in episodes])).to(self.device)
        reward = self._tensor(np.concatenate([e.clock.reward for e in episodes]))
        proposal = self._tensor(np.concatenate([e.proposal for e in episodes])) / self.cfg.width
        use = torch.from_numpy(np.concatenate([e.clock.usable for e in episodes])).to(self.device)
        cont = torch.from_numpy(np.concatenate([e.clock.successor_ns != -1 for e in episodes])).to(
            self.device
        )
        ids = torch.where(use)[0]
        if self.cfg.shuffle:
            reward[ids] = reward[
                ids[torch.randperm(len(ids), generator=self.shuffle_rng, device=self.device)]
            ]
        physical = torch.zeros_like(reward)
        mc_valid = torch.zeros_like(use)
        if self.cfg.mc_mix:
            pos = 0
            for e in episodes:
                n = len(e.x)
                if e.clock.terminal[-1] and e.clock.usable.all():
                    for piece in e.slices:
                        dest = slice(pos + piece.start, pos + piece.stop)
                        physical[dest] = reward[dest].flip(0).cumsum(0).flip(0)
                    mc_valid[pos : pos + n] = True
                pos += n
        return x, self._state(x, remain), proposal, reward, active, cont, ids, physical, mc_valid

    def _pair_targets(self, episodes):
        """Auxiliary hypothesis: sum of action advantages tracks a matched return difference.

        Condition-matched disturbances are not necessarily identical. Subtract each trajectory's
        own behavior mean at the *same* state. Use only attributable actions, never future force
        as an actor input. The target is not a measured single-action causal effect.
        """
        if not self.cfg.pair_aux:
            return None
        good, _ = pair_list(episodes)
        if not good:
            return None
        x, a, m, t, ids, sign, targets = [], [], [], [], [], [], []
        for pair, (group, _, returns) in enumerate(good[-8:]):
            gap = (
                float(returns[0] - returns[1])
                if not self.cfg.fixed_gap_ms
                else self.cfg.fixed_gap_ms * group[0].sign
            )
            if abs(gap) < (self.cfg.tie_utility if self.cfg.utility else self.cfg.tie_ms):
                gap = 0.0
            if self.cfg.shuffle:
                gap *= 2 * int(draw(2, 1, self.shuffle_rng)[0]) - 1
            targets.append(gap / (3.0 if self.cfg.utility else 3000.0))
            for j, e in enumerate(group):
                mask = e.attributed
                x.append(e.x[mask])
                a.append(e.proposal[mask])
                m.append(e.mean[mask])
                t.append(e.remaining[mask])
                ids.extend([pair] * int(mask.sum()))
                sign.extend([1 - 2 * j] * int(mask.sum()))
        state = self._state(self._tensor(np.concatenate(x)), self._tensor(np.concatenate(t)))
        return (
            torch.cat((state, state)),
            self._tensor(np.concatenate(a + m)) / self.cfg.width,
            torch.as_tensor(ids, device=self.device),
            self._tensor(sign)[:, None],
            self._tensor(targets)[:, None],
        )

    def _contrast(self, aux):
        state, actions, index, sign, returns = aux
        actual, baseline = self.q(state, actions).chunk(2)
        # Supervise each Q independently. Cancellation is within an exploration pair only.
        predicted = actual.new_zeros((len(returns), 2)).index_add_(0, index, (actual - baseline) * sign)
        return functional.smooth_l1_loss(predicted, returns.expand_as(predicted), beta=0.02) * 0.02

    def _sac(self, new, steps):
        c = self.cfg
        x, state, u, reward, active, cont, ids, physical, mc_valid = self._replay(self.experience + new)
        build = ids[active[ids]]
        if not len(ids):
            return {"skipped": "empty replay"}
        aux = self._pair_targets(self.experience + new)
        warm = c.warmup if self.q_steps == 0 else 0
        count = steps if steps is not None else round(sum(e.valid_count for e in new) * c.q_per_transition)
        if not count:
            return {"skipped": "no new valid transitions"}
        actor_stats = []
        for j in range(warm + count):
            idx = ids[draw(len(ids), c.batch, self.rng)]
            if c.stratify_q and len(build):
                idx[: c.batch // 4] = build[draw(len(build), c.batch // 4, self.rng)]
            future = idx[cont[idx]] + 1
            with torch.no_grad():
                next_u, logp = self._sample(x[future], active[future])
                next_v = self.target.minimum(state[future], next_u) - self.log_alpha.exp() * logp
                y = reward[idx].clone()
                y[cont[idx]] += next_v
                if c.mc_mix:
                    y = torch.where(mc_valid[idx], torch.lerp(y, physical[idx], c.mc_mix), y)
            values = self.q(state[idx], u[idx])
            td = (values - y[:, None]).square().mean()
            loss = td + c.pair_aux * self._contrast(aux) if aux is not None else td
            self.q_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.q.parameters(), 1.0, error_if_nonfinite=True)
            self.q_opt.step()
            self.q_steps += 1
            with torch.no_grad():
                torch._foreach_lerp_(list(self.target.parameters()), list(self.q.parameters()), c.polyak)
            if j < warm or (j - warm + 1) % c.actor_interval:
                continue
            # Oversample witnessed exploration states in the actor. Q still learns complete trajectories.
            k = c.batch // 2 if len(build) else 0
            ix = torch.cat((build[draw(len(build), k, self.rng)], idx[: c.batch - k])) if k else idx
            self.q.requires_grad_(False)
            sampled, lp = self._sample(x[ix], active[ix])
            q = self.q.minimum(state[ix], sampled)
            penalty = self._penalty()
            # Outside observed exploration support keep the deterministic policy under retention.
            objective = self.log_alpha.exp().detach() * lp - q
            if c.focus:
                objective = objective * active[ix]
            self._actor_step(objective.mean() + penalty)
            self.q.requires_grad_(True)
            selected = active[ix]
            if selected.any():
                temp_loss = -(self.log_alpha * (lp[selected].detach() + c.entropy)).mean()
                self.temp_opt.zero_grad(set_to_none=True)
                temp_loss.backward()
                self.temp_opt.step()
            actor_stats.append(
                [
                    float(q.detach().mean()),
                    float(penalty.detach()),
                    float((abs(sampled.detach() - u[ix]) > 1).float().mean()),
                ]
            )
        return {
            "warmup": warm,
            "td_mse": float(td.detach()),
            "aux_grasps": 2 * len(aux[-1]) if aux is not None else 0,
            "alpha": float(self.log_alpha.detach().exp()),
            "sigma": float(self.log_sigma.detach().exp()),
            "soft_q": float(np.mean(actor_stats, axis=0)[0]) if actor_stats else None,
            "penalty": float(np.mean(actor_stats, axis=0)[1]) if actor_stats else None,
            "off_support": float(np.mean(actor_stats, axis=0)[2]) if actor_stats else None,
            "replay": len(ids),
            "explored": len(build),
            "action_max": float(u.abs().max()),
        }

    def update(self, new, *, steps=None):
        """One publication opportunity. No foreign routes, evaluation inputs or silent reuse."""
        before = time.perf_counter()
        old_ids = {e.uid for e in self.experience}
        if (
            not new
            or len({e.uid for e in new} - old_ids) != len(new)
            or any(
                e.parent != self.parent
                or (e.utility is not None) != self.cfg.utility
                or e.version != self.version
                or self.cfg.route not in e.visible
                or e.evidence != self.evidence
                or (e.visible == "AR") != (self.version == 0 and self.round == 0)
                for e in new
            )
        ):
            raise ValueError("Route, version, evidence, visibility or unique grasp mismatch")
        self.old = frozen(self.actor)
        self._retention()
        a, q = self.a_steps, self.q_steps
        stats = self._sac(new, steps) if self.cfg.route == "A" else self._rwr(new)
        self.experience.extend(new)
        self.round += 1
        probe = torch.cat(self.d_groups)
        with torch.no_grad():
            drift = self.actor(probe) - self.old(probe)
            total = self.actor(probe) - self.s0(probe)
        return dict(
            route=self.cfg.route,
            parent=self.parent,
            version=self.version,
            evidence=self.evidence,
            eligible=len(new),
            new_valid=sum(e.valid_count for e in new),
            actor_steps=self.a_steps - a,
            q_steps=self.q_steps - q,
            cumulative_actor=self.a_steps,
            cumulative_q=self.q_steps,
            seconds=time.perf_counter() - before,
            device=str(self.device),
            change=layer_report(self.old, self.actor),
            drift_rms_deg=float(drift.square().mean().sqrt()),
            from_s0_rms_deg=float(total.square().mean().sqrt()),
            **stats,
        )

    def export(self, path: Path, version: int):
        """Write a clean FV04 inference checkpoint. Never include an optimizer in a deployed policy."""
        if path.exists() or version <= self.version or not self.a_steps:
            raise ValueError("Stale publication or no actor update")
        identity = {
            "source": f"fv05_{self.evidence}_{self.cfg.route}",
            "epoch": version,
            "seed": self.cfg.seed,
            "updates": self.a_steps,
            "parent": self.parent,
            "s0": DS_ID["sha256"],
            "config": asdict(self.cfg),
            "evidence": self.evidence,
            "retention": self.retention_hash,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            torch.save(
                {
                    "model": self.deployment().state_dict(),
                    "specification": specification("MLP-Summary", RELATIVE),
                    "provenance": identity,
                },
                f,
            )
        self.parent = sha256_file(path)
        self.version = version
        return self.parent

    @torch.no_grad()
    def predict_batch(self, episodes):
        """Evaluate the past Q on the next entire batch before adding it to replay.

        Observed return is physical time, not a soft value label. Action ranking across two
        perturbed rollouts is a first-action proxy, not identification of a one-step effect.
        """
        if self.cfg.route != "A" or not self.q_steps or not episodes:
            return {}
        if {e.uid for e in episodes}.intersection(e.uid for e in self.experience):
            raise ValueError("Q diagnostic must precede training on those grasps")
        differences = []
        time_prior = []
        direction = []
        proxy = []
        support, distances, advantages = [], [], []
        prior = [e for e in self.experience if e.attributed.any()]
        if prior:
            px = self._tensor(np.concatenate([e.x[e.attributed] for e in prior]))
            pa = self._tensor(np.concatenate([e.proposal[e.attributed] for e in prior]))
            pz = self.s0.normalize(px)[:, self.s0.gate.bool()]
            pa = (pa - self.s0(px)) / self.cfg.width
        for e in episodes:
            if not (e.clock.terminal[-1] and e.clock.usable.all()):
                continue
            x = self._tensor(e.x)
            remaining = self._tensor(e.remaining)
            pred = (
                self.q.minimum(self._state(x, remaining), self._tensor(e.proposal) / self.cfg.width)
                .cpu()
                .numpy()
            )
            mc = np.zeros_like(e.clock.reward)
            for piece in e.slices:
                mc[piece] = np.cumsum(e.clock.reward[piece][::-1])[::-1]
            differences.append(float(np.mean(np.abs(pred - mc))))
            time_prior.append(float(np.mean(np.abs(remaining.cpu().numpy() - mc))))
            # Empirical support from *previous* grasps. Remove S0's state-dependent action scale
            # for this diagnostic only. Report distance as well as the local interval.
            if prior and e.attributed.any():
                current = x[e.attributed]
                z = self.s0.normalize(current)[:, self.s0.gate.bool()]
                distance, near = torch.cdist(z, pz).topk(min(16, len(pz)), largest=False)
                local = pa[near]
                now = (self._tensor(e.proposal[e.attributed]) - self.s0(current)) / self.cfg.width
                outside = (now < local.amin(1) - WIRE / self.cfg.width) | (
                    now > local.amax(1) + WIRE / self.cfg.width
                )
                support.append(float(outside.float().mean()))
                distances.append(float(distance[:, 0].mean()))
        for group, _origin, returns in pair_list(episodes)[0]:
            pred, contrasts = [], []
            for e in group:
                i = np.flatnonzero(e.attributed)[0]
                remaining = self._tensor([e.remaining[i]])
                state = self._state(self._tensor(e.x[i : i + 1]), remaining)
                pred.append(
                    float(self.q.minimum(state, self._tensor(e.proposal[i : i + 1]) / self.cfg.width))
                )
                mask = e.attributed
                states = self._state(self._tensor(e.x[mask]), self._tensor(e.remaining[mask]))
                actual = self.q.minimum(states, self._tensor(e.proposal[mask]) / self.cfg.width)
                mean = self.q.minimum(states, self._tensor(e.mean[mask]) / self.cfg.width)
                contrasts.append(float((actual - mean).sum()))
            if (
                abs(returns[0] - returns[1])
                >= (self.cfg.tie_utility if self.cfg.utility else self.cfg.tie_ms)
                and returns[0] != returns[1]
            ):
                advantages.append(int((contrasts[0] - contrasts[1]) * (returns[0] - returns[1]) > 0))
                proxy.append(int((pred[0] - pred[1]) * (returns[0] - returns[1]) > 0))
                direction.append(int(group[0].sign * (returns[0] - returns[1]) > 0))
        return {
            "next_q_mae": float(np.mean(differences)) if differences else None,
            "next_prior_mae": float(np.mean(time_prior)) if time_prior else None,
            "next_positive": sum(direction),
            "next_valid": len(differences),
            "next_correct": sum(proxy),
            "next_ranked": len(proxy),
            "next_advantage_correct": sum(advantages),
            "outside_prior_range": float(np.mean(support)) if support else None,
            "prior_distance": float(np.mean(distances)) if distances else None,
        }

    def checkpoint(self, path):
        """Everything needed to resume this route. Never deserialize executable modules."""
        state = {
            "schema": "fv05.training/1",
            "config": asdict(self.cfg),
            "evidence": self.evidence,
            "actor": self.actor.state_dict(),
            "opt": self.opt.state_dict(),
            "q_steps": self.q_steps,
            "a_steps": self.a_steps,
            "version": self.version,
            "parent": self.parent,
            "round": self.round,
            "retention": self.retention_hash,
            "rng": self.rng.get_state(),
            "shuffle_rng": self.shuffle_rng.get_state(),
            "experience": [e.state() for e in self.experience],
        }
        if self.cfg.route == "A":
            state.update(
                q=self.q.state_dict(),
                target=self.target.state_dict(),
                q_opt=self.q_opt.state_dict(),
                log_sigma=self.log_sigma.detach(),
                log_alpha=self.log_alpha.detach(),
                temp=self.temp_opt.state_dict(),
            )
        with Path(path).open("xb") as f:
            torch.save(state, f)

    @classmethod
    def resume(cls, path, *, s0, retention, policy, expected_sha):
        """Bind optimizer, actor, evidence kind, replay and normalization to a released version."""
        if sha256_file(path) != expected_sha:
            raise ValueError("Changed training state")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (
            state["schema"] != "fv05.training/1"
            or state["parent"] != sha256_file(policy)
            or state["retention"] != sha256_file(retention)
        ):
            raise ValueError("Changed weights or training split")
        learner = cls(s0, retention, Config(**state["config"]), state["evidence"])
        learner.actor.load_state_dict(state["actor"])
        deployed, _, _ = load_policy(policy)
        for k, v in learner.actor.state_dict().items():
            if not torch.equal(v.cpu(), deployed.state_dict()[k]):
                raise ValueError("Training actor differs from published policy")
        learner.opt.load_state_dict(state["opt"])
        learner.rng.set_state(state["rng"])
        learner.shuffle_rng.set_state(state["shuffle_rng"])
        for k in ("version", "parent", "round", "q_steps", "a_steps"):
            setattr(learner, k, state[k])
        if learner.cfg.route == "A":
            learner.q.load_state_dict(state["q"])
            learner.target.load_state_dict(state["target"])
            learner.q_opt.load_state_dict(state["q_opt"])
            with torch.no_grad():
                learner.log_alpha.copy_(state["log_alpha"])
                learner.log_sigma.copy_(state["log_sigma"])
            learner.temp_opt.load_state_dict(state["temp"])
        learner.experience = [Episode.restore(e) for e in state["experience"]]
        if any(
            learner.cfg.route not in e.visible or e.evidence != learner.evidence for e in learner.experience
        ):
            raise ValueError("Foreign replay")
        return learner
