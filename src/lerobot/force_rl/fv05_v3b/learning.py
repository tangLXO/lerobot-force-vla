"""One joint learner, group-aware offline labels and replayable optimizer checkpoints."""

from __future__ import annotations

import copy
import math
import os

import numpy as np
import torch
from torch.nn import functional

from lerobot.force_student.fv04 import load_policy
from lerobot.force_student.fv05_heads_v3b import JointFeedback, force_loss, value_loss

from .advantage import phase_ids, value_context
from .common import (
    HORIZONS,
    LEVELS,
    S0,
    STUDY,
    fingerprint,
    load_arrays,
    original,
    paths,
    read,
    save,
    sha,
    table,
)
from .data import dataset


def tensor(array):
    """Keep all trainable numerical inputs on CPU in float32."""
    return torch.as_tensor(array, dtype=torch.float32)


def predict(actor, x):
    """Limit peak memory during full replay inference."""
    return np.concatenate([actor.predict(a) for a in np.array_split(x, max(1, len(x) // 4096))])


def balanced(d, ix, mass):
    """First equalize opportunities in each target/group, then groups within target."""
    target = np.rint(10 * d["x"][ix, 8]).astype(int)
    _, inv = np.unique(np.column_stack((target, d["group"][ix])), axis=0, return_inverse=True)
    w = mass / np.bincount(inv, weights=mass)[inv]
    w /= np.bincount(target, weights=w)[target]
    return w / w.mean()


def event_mass(d):
    """Give each complete pulse the mass of one ordinary feedback observation."""
    probe = d["event"] >= 0
    mass = np.ones(len(probe))
    _, inv, counts = np.unique(
        np.column_stack((d["grasp"][probe], d["event"][probe])),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    mass[probe] = 1.0 / counts[inv]
    return mass


def choose_condition(u, eligible, request):
    """Thresholds are chosen before the label filter and never supplied from the observed rank."""
    return eligible & (u >= request) & (request > 0)


def event_lengths(d, scores):
    """Match natural feedback and a pulse over equally many real successful decisions."""
    span = d["span"].astype(int)
    start = scores["ix"][scores["eligible"] & (scores["act"] == 0)]
    size = np.where(d["group"][start] == 0, 5, 9)
    if not len(start):
        return span
    expanded = np.repeat(start, size)
    ticks = expanded + np.arange(len(expanded)) - np.repeat(np.cumsum(size) - size, size)
    if (
        ticks.max() >= len(span)
        or not d["natural"][ticks].all()
        or not d["clean"][ticks].all()
        or not np.array_equal(d["grasp"][ticks], d["grasp"][expanded])
        or not np.array_equal(d["stage"][ticks], d["stage"][expanded])
        or np.any(d["write"][ticks] >= d["until"][expanded])
    ):
        raise ValueError("A positive natural template needs a complete, unperturbed observed window")
    span[start] = size
    return span


class Corpus:
    """Frozen grasp and event index with training-only scales and samplers."""

    def __init__(self, cfg, d, top, scores, baseline, retention):
        """Build training samplers while leaving development and test identifiers separate."""
        self.d, self.top = d, top
        self.s = scores
        self.lengths = event_lengths(d, scores)
        self.x, self.y = tensor(d["x"]), tensor(d["sent"])
        self.behavior_mean = tensor(d["mean"])
        self.fx = tensor(d["f_label"])
        self.fok = torch.from_numpy(d["f_valid"])
        self.context = tensor(value_context(d))
        # Pulse sign and registered template width. Neither includes post-trigger corrections.
        self.option = tensor(
            np.column_stack(
                (
                    np.sign(d["perturb"]),
                    np.where(d["event"] >= 0, np.where(d["group"] == 0, 5, 9) / 9, 0),
                )
            )
        )
        self.base = baseline.eval().requires_grad_(False)
        self.ref = predict(self.base, d["x"])
        self.base_y = tensor(self.ref)
        self.keep = tensor(retention)
        self.keep_y = tensor(predict(self.base, retention))
        self.train = np.flatnonzero((d["split"] == 0) & d["clean"])
        self.anchors = np.flatnonzero((d["split"] == 0) & np.isfinite(d["g"]))
        self.steady = np.flatnonzero((d["split"] == 0) & d["steady"])
        self.unranked = np.flatnonzero((d["split"] == 0) & d["clean"] & (d["age_ms"] < 1000))
        self.val = np.flatnonzero((d["split"] == 1) & d["clean"])
        self.w = torch.zeros(len(self.x))
        self.w[self.train] = tensor(balanced(d, self.train, event_mass(d)[self.train]))
        self.g = tensor(d["g"])
        self.scale = {
            "action": float(np.std(d["sent"][self.train])),
            "f_center": np.nanmean(d["f_label"][self.train], axis=0).tolist(),
            "f_scale": np.nanstd(d["f_label"][self.train], axis=0).clip(1e-4).tolist(),
            "g_center": float(self.g[self.anchors].mean()),
            "g_scale": float(self.g[self.anchors].std()),
        }
        self.fcenter, self.fscale = tensor(self.scale["f_center"]), tensor(self.scale["f_scale"])
        self.gnorm = (self.g - self.scale["g_center"]) / self.scale["g_scale"]
        self.request = {}
        allowed = (d["split"][scores["ix"]] == 0) & scores["eligible"]
        for cutoff in np.unique(scores["u"][allowed]):
            ids = scores["ix"][allowed & (scores["u"] >= cutoff)]
            w = balanced(d, ids, np.ones(len(ids)))
            self.request[float(cutoff)] = ids, w / w.sum()
        if not self.train.size or not self.steady.size or not self.anchors.size:
            raise ValueError("No qualified historical actions, return anchors or steady observations")
        self.seed = cfg["seed"]

    @classmethod
    def load(cls, cfg):
        """Require aligned sample indices and verified S0 files before tensor creation."""
        out = paths(cfg)[-1]
        d, rows = dataset(out)
        policy, retention = original(cfg)
        s = load_arrays(out / "scores.npz")
        if not np.array_equal(s["ix"], np.flatnonzero(np.isfinite(d["g"]))):
            raise ValueError("Mismatched event indices")
        return cls(cfg, d, rows, s, load_policy(policy)[0], load_arrays(retention)["x"])

    def set_scales(self, scale):
        """Retain the original target units on later online updates."""
        self.scale = scale
        self.fcenter, self.fscale = tensor(scale["f_center"]), tensor(scale["f_scale"])
        self.gnorm = (self.g - scale["g_center"]) / scale["g_scale"]

    def positive(self, rng, size):
        # Explicit atom at q=.75; the rest is continuous. Draw a complete observed event per
        # accepted request. A natural point is one sample, not a synthetic sham trial.
        """Sample requests first and draw eligible complete observed windows second."""
        levels = np.asarray(sorted(self.request))
        q = rng.uniform(1e-6, 0.75, size=size)
        q[: size // 3] = 0.75
        j = np.searchsorted(levels, q)
        valid = j < len(levels)
        if not valid.any():
            return None
        start = np.empty(valid.sum(), dtype=int)
        q, j = q[valid], j[valid]
        for k in np.unique(j):
            ids, p = self.request[levels[k]]
            start[j == k] = rng.choice(ids, size=int((j == k).sum()), p=p)
        span = self.lengths[start]
        ix = np.repeat(start, span) + np.arange(span.sum()) - np.repeat(np.cumsum(span) - span, span)
        if not np.all(self.d["grasp"][ix] == np.repeat(self.d["grasp"][start], span)):
            raise ValueError("A pulse crossed a grasp")
        return ix, tensor(np.repeat(q, span)), tensor(np.repeat(1 / (len(span) * span), span)), len(span)


def optimizer(net, cfg):
    """Check that every trainable parameter has exactly one Adam owner."""
    groups = [
        {"params": list(net.actor.parameters()), "lr": cfg["actor_lr"]},
        {"params": [net.c] + ([] if net.local is None else [net.local]), "lr": cfg["condition_lr"]},
        {
            "params": list(net.force.parameters())
            + list(net.value.parameters())
            + list(net.quality.parameters()),
            "lr": cfg["head_lr"],
        },
    ]
    ids = [id(p) for group in groups for p in group["params"]]
    if len(set(ids)) != len(ids) or set(ids) != {id(p) for p in net.parameters() if p.requires_grad}:
        raise ValueError("All trainable parameters must be owned exactly once")
    return torch.optim.Adam(groups, weight_decay=0.0)


def steady_bias(drift, request, goals, scale):
    """Average squared mean residuals by observed target and requested condition."""
    if not (drift.shape == goals.shape == request.shape and drift.ndim == 1 and len(drift)):
        raise ValueError("Each steady decision needs one condition and target")
    # Every goal in this experiment is entered in tenths of a newton. The grouping is
    # training-only and does not introduce goal-specific parameters into the deployed policy.
    key = 2 * torch.round(goals * 10).long() + (request > 0).long()
    _, inv, count = torch.unique(key, return_inverse=True, return_counts=True)
    total = drift.new_zeros(len(count)).scatter_add(0, inv, drift)
    return (total / (count * scale)).square().mean()


def losses(net, c, ix, rng, cfg):
    """Return the raw terms, coefficients and observation counts of one joint update."""
    y = net(c.x[ix], 0.0)
    scale = c.scale["action"]
    fit = functional.smooth_l1_loss((y - c.y[ix]) / scale, torch.zeros_like(y), reduction="none")
    base = (fit * c.w[ix]).sum() / c.w[ix].sum()
    extra = c.positive(rng, max(32, len(ix) // 4))
    positive, relative, npos, ndec = None, None, 0, 0
    if extra is not None:
        a, q, w, npos = extra
        ndec = len(a)
        act = net(c.x[a], q)
        e = (act - c.y[a]) / scale
        positive = (functional.smooth_l1_loss(e, torch.zeros_like(e), reduction="none") * w).sum()
        if cfg.get("relative"):
            # This is the deviation actually committed relative to the recorded unperturbed
            # proposal. It is NOT a counterfactual label for the unobserved normal return.
            contrast = (act - net(c.x[a], 0.0)) - (c.y[a] - c.behavior_mean[a]).detach()
            relative = (
                functional.smooth_l1_loss(contrast / scale, torch.zeros_like(contrast), reduction="none") * w
            ).sum()
    # Retain both behaviour outside the rewarded subset and the original D teacher range.
    n = max(32, len(ix) // 4)
    ka, ks = rng.integers(0, len(c.keep), size=n), rng.choice(c.steady, n)
    request = tensor(rng.choice([0.0, 0.75], n))
    parent = functional.smooth_l1_loss(net(c.keep[ka], request) / scale, c.keep_y[ka] / scale)
    steady = functional.smooth_l1_loss(net(c.x[ks], request) / scale, c.base_y[ks] / scale)
    f = force_loss(net.predict_force(c.x[ix], c.y[ix]), c.fx[ix], c.fok[ix], c.fcenter, c.fscale)
    vix = rng.choice(c.anchors, n)
    if hasattr(c, "fresh_anchors"):
        vix[: n // 2] = rng.choice(c.fresh_anchors, n // 2)
    v, q = net.predict_values(c.x[vix], c.context[vix], c.option[vix])
    value = value_loss(v, q, c.gnorm[vix])
    raw = {
        "action": base if positive is None else (base + positive) / 2,
        "parent": parent,
        "steady": steady,
        "value": value,
    }
    if relative is not None:
        raw["relative"] = relative
        # A zero average offset does not prescribe any individual command. Separate the
        # default and high-condition populations to avoid cancellation between them.
        drift = net(c.x[ks], request) - c.base_y[ks]
        if cfg.get("per_goal_bias"):
            raw["bias"] = steady_bias(drift, request, c.x[ks, 8], scale)
        else:
            raw["bias"] = torch.stack(
                [(drift[request == q].mean() / scale).square() for q in (0.0, 0.75) if (request == q).any()]
            ).mean()
    if cfg.get("keep_transient"):
        # The old, late collection policies changed markedly during loading. The few matched
        # contact pulses could not rank alternatives. Preserve the already learned S0 response
        # on these inputs instead of letting out-of-support q requests drift across the board.
        kt = rng.choice(c.unranked, n)
        raw["transient"] = functional.smooth_l1_loss(net(c.x[kt], request) / scale, c.base_y[kt] / scale)
        if cfg.get("keep_unsupported"):
            # A q label from steady holding is not evidence for a transient adjustment.
            # Preserve the unconditional output on the measured transient states themselves.
            predicted = net(c.x[kt], 0.75)
            reference = net(c.x[kt], 0.0)
            raw["unsupported"] = functional.smooth_l1_loss(predicted / scale, reference / scale)
    if cfg.get("keep_clock"):
        # A few tenths of a millisecond of training variation leave the position-age slope
        # almost unconstrained. Preserve the previous sensitivity at measured states only.
        measured = c.x[ks].detach().requires_grad_(True)
        diff = (net(measured, request) - c.base(measured)).sum()
        slope = torch.autograd.grad(diff, measured, create_graph=True)[0][:, 4:8]
        raw["clock"] = (slope * 0.01 / scale).square().mean()
    if f is not None:
        raw["force"] = f
    weights = {
        "action": 1.0,
        "parent": cfg["keep_parent"],
        "steady": cfg["keep_steady"],
        "force": cfg["force_weight"],
        "value": cfg["value_weight"],
        "transient": cfg.get("keep_transient", 0.0),
        "clock": cfg.get("keep_clock", 0.0),
    }
    count = {
        "action": len(ix) + ndec,
        "positive_events": npos,
        "zero_branch": len(ix),
        "parent": n,
        "steady": n,
        "force": int(c.fok[ix].sum()) * 2,
        "value": len(vix),
    }
    if "transient" in raw:
        count["transient"] = n
    if "unsupported" in raw:
        count["unsupported"] = n
        weights["unsupported"] = cfg["keep_unsupported"]
    if "clock" in raw:
        count["clock"] = n
    if relative is not None:
        weights.update(relative=cfg["relative"], bias=cfg["bias"])
        count.update(relative=npos, bias=n)
    return raw, weights, count


def gradients(net, raw, weights, count, epoch, step):
    """Measure each objective on shared parameters before gradient clipping."""
    shared = (net.actor.action[0].weight, net.actor.action[0].bias)
    grads = {
        k: torch.cat([g.flatten() for g in torch.autograd.grad(v, shared, retain_graph=True)])
        for k, v in raw.items()
    }
    return [
        {
            "epoch": epoch,
            "step": step,
            "loss": k,
            "raw": float(raw[k].detach()),
            "coefficient": weights[k],
            "n": count[k],
            "norm": float(g.norm()),
            "weighted_norm": float(g.norm()) * weights[k],
            "cosine_action": float(functional.cosine_similarity(grads["action"], g, dim=0).clamp(-1, 1)),
        }
        for k, g in grads.items()
    ]


def atomic_checkpoint(path, doc):
    """Commit only a fully serialized trainer snapshot."""
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(doc, tmp)
    tmp.replace(path)


def parameter_delta(old, model):
    """Report per-tensor L2 displacement from the named initialization."""
    return {k: float((p.detach() - old[k]).norm()) for k, p in model.named_parameters()}


def _force_metrics(net, c, ids, detailed):
    x = c.x[ids]
    y = c.y[ids]
    tests = {"full": y}
    if detailed:
        rng = np.random.default_rng(c.seed)
        order = np.arange(len(x))
        # Keep target, phase and roughly comparable error when permuting submitted actions.
        key = 100 * np.rint(c.d["x"][ids, 8] * 10) + 10 * phase_ids(c.d)[ids]
        key += np.digitize(c.d["x"][ids, 9], [-0.5, -0.1, -0.03, 0.03, 0.1, 0.5])
        for k in np.unique(key):
            match = np.flatnonzero(key == k)
            order[match] = rng.permutation(match)
        tests.update(shuffled=y[order], zero=torch.full_like(y, float(net.actor.offset)))
    results = {}
    for mode, action in tests.items():
        p = torch.cat(
            [net.predict_force(xx, yy) for xx, yy in zip(x.split(4096), action.split(4096), strict=True)]
        )
        results[mode] = (p * c.fscale + c.fcenter).numpy()
    if detailed:
        results["constant"] = np.zeros_like(results["full"])
        results["trend"] = (
            x[:, None, 10:12].numpy() * x[:, None, 12:13].numpy() * (np.array(HORIZONS)[:, None] / 20)
        )
    metrics = {}
    matrix = []
    for j, h in enumerate(HORIZONS):
        mask = c.d["f_valid"][ids, j]
        label = c.d["f_label"][ids, j][mask]
        for finger, side in enumerate(("left", "right")):
            row = {"horizon_ms": h, "finger": side, "count": int(mask.sum()), "coverage": float(mask.mean())}
            for mode, prediction in results.items():
                row[mode] = float(np.mean(abs(prediction[mask, j, finger] - label[:, finger])))
            matrix.append(row)
            metrics[f"mae_{h}_{side}"] = row["full"]
    return metrics, matrix


@torch.no_grad()
def validate(net, c, split=1, *, detailed=False):
    """No changed action is assigned the outcome of the logged action."""
    d, s = c.d, c.s
    ids = np.flatnonzero((d["split"] == split) & d["clean"])
    x = c.x[ids]
    stats, matrix = _force_metrics(net, c, ids, detailed)
    va = np.flatnonzero((d["split"] == split) & np.isfinite(d["g"]))
    v, q = net.predict_values(c.x[va], c.context[va], c.option[va])
    stats["v_mae"] = float((v - c.gnorm[va]).abs().mean()) * c.scale["g_scale"]
    stats["q_mae"] = float((q - c.gnorm[va]).abs().mean()) * c.scale["g_scale"]
    high = s["ix"][(d["split"][s["ix"]] == split) & s["eligible"] & (s["u"] >= 0.75)]
    unsupported = (d["age_ms"][ids] < 1000) & (d["stage"][ids] == 0)
    acts = {
        level: torch.cat([net(z, level) for z in x.split(4096)]).numpy()
        for level in (LEVELS if detailed else (0.0, 0.75))
    }
    raw = acts[0.0]
    s0 = c.ref[ids]
    stats["action_mae"] = float(np.mean(abs(raw - d["sent"][ids])))
    stats["s0_mae"] = float(np.mean(abs(s0 - d["sent"][ids])))
    stats["high_count"] = len(high)
    stats["keep_d"] = float((net(c.keep, 0.75) - c.keep_y).abs().mean())
    stats["keep_steady"] = float(np.mean(abs(acts[0.75] - s0)[d["steady"][ids]]))
    stats["unsupported_contact_shift"] = float(np.mean(abs(acts[0.75] - raw)[unsupported]))
    stats["c_norm"] = float(net.c.norm())
    for level, act in acts.items():
        name = f"q{round(level * 100):02}"
        stats[name + "_shift"] = float(np.mean(abs(act - s0)))
        stats[name + "_signed"] = float(np.mean(act - s0))
        stats[name + "_from_zero"] = float(np.mean(abs(act - raw)))
        stats[name + "_high_mae"] = (
            float(np.mean(abs(act[np.searchsorted(ids, high)] - d["sent"][high]))) if len(high) else None
        )
    stats["s0_high_mae"] = float(np.mean(abs(c.ref[high] - d["sent"][high]))) if len(high) else None
    if len(high):
        span = c.lengths[high]
        expanded = np.repeat(high, span) + np.arange(span.sum()) - np.repeat(np.cumsum(span) - span, span)
        pos = np.searchsorted(ids, expanded)
        for label, series in [("s0", s0), *((f"q{round(p * 100):02}", a) for p, a in acts.items())]:
            error = abs(series[pos] - d["sent"][expanded])
            by_event = np.add.reduceat(error, np.cumsum(span) - span) / span
            stats[label + "_event_mae"] = float(by_event.mean())
            for kind, mask in [("pulse", d["event"][high] >= 0), ("normal", d["event"][high] < 0)]:
                stats[label + "_" + kind + "_mae"] = float(by_event[mask].mean()) if mask.any() else None
    # Development criterion in dimensionless units. S0-preservation terms are explicit.
    # This is for checkpoint choice, never a claim about closed-loop control.
    high_score = stats.get("q75_event_mae") if getattr(c, "event_metric", False) else stats["q75_high_mae"]
    action = stats["action_mae"] + (high_score or 0)
    drift = stats["keep_d"] + stats["keep_steady"] + stats["unsupported_contact_shift"]
    force = np.mean([row["full"] / c.scale["f_scale"][i // 2][i % 2] for i, row in enumerate(matrix)])
    val = 0.5 * (stats["v_mae"] + stats["q_mae"]) / c.scale["g_scale"]
    stats["dev_objective"] = float((action + drift) / c.scale["action"] + 0.5 * force + 0.25 * val)
    return stats, matrix


def architecture(c, history, local=False):
    """Initialize one trainable S0 copy and all training heads from the recorded seed."""
    torch.manual_seed(c.seed)
    return JointFeedback(c.base, c.context.shape[1], history=history, local=local)


def restore(c, cfg, state):
    """Recover independent policy, optimizer and random streams at an epoch boundary."""
    net = architecture(c, state["history"], state["config"].get("local", False))
    net.load_state_dict(state["network"], strict=True)
    opt = optimizer(net, cfg)
    # Adam may reuse CPU moment storage. A resumed step must not mutate the source snapshot.
    opt.load_state_dict(copy.deepcopy(state["optimizer"]))
    rng = np.random.default_rng()
    rng.bit_generator.state = state["random"]
    torch.set_rng_state(state["torch_random"])
    return net, opt, rng


def load_state(p):
    """Load tensors and primitives onto CPU without arbitrary object deserialization."""
    return torch.load(p, weights_only=True, map_location="cpu")


def train_epoch(net, opt, rng, c, cfg, epoch, steps, *, stop_after=None):
    """Use each accepted training decision once on the ordinary branch per epoch."""
    route = rng.permutation(c.train)
    net.train()
    grad_rows, trace = [], {}
    counts = {}
    for pos in range(0, len(route), cfg["batch"]):
        ix = route[pos : pos + cfg["batch"]]
        opt.zero_grad(set_to_none=True)
        raw, weights, count = losses(net, c, ix, rng, cfg)
        if pos == 0:
            grad_rows.extend(gradients(net, raw, weights, count, epoch, steps))
        loss = sum(weights[k] * v for k, v in raw.items())
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite joint loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        steps += 1
        for k, v in dict(**raw, total=loss, grad=norm).items():
            trace[k] = trace.get(k, 0.0) + float(v.detach())
        for k, v in count.items():
            counts[k] = counts.get(k, 0) + v
        if stop_after is not None and (pos // cfg["batch"] + 1) >= stop_after:
            break
    avg = {k: v / (pos // cfg["batch"] + 1) for k, v in trace.items()}
    avg.update({f"n_{k}": v for k, v in counts.items()})
    return steps, grad_rows, avg


def train(c, cfg, *, history=False, resume=False, name=None):
    """Resume only a complete epoch boundary, with one optimizer and disjoint training IDs."""
    out = paths(cfg)[-1]
    run = out / (name or ("history" if history else "summary"))
    if run.resolve().parent != out or run == out:
        raise ValueError("Unexpected checkpoint directory")
    run.mkdir(parents=True, exist_ok=True)
    inputs = {
        "manifest": sha(out / "manifest.json"),
        "labels": sha(out / "scores.npz"),
        "config": fingerprint(cfg),
    }
    c.event_metric = cfg.get("event_metric", False)
    latest = run / "last.pt"
    # Checkpoints are training records only, never published by this entrypoint.
    if latest.exists():
        if not resume:
            raise FileExistsError("Use --resume or a new run ID")
        state = load_state(latest)
        old_config = state["config"]
        extended = (
            cfg["max_epochs"] > old_config["max_epochs"]
            and cfg == {**old_config, "max_epochs": cfg["max_epochs"]}
            and state["hashes"] == {**inputs, "config": fingerprint(old_config)}
            and not (out / "release" / "selection.json").exists()
        )
        if (state["hashes"] != inputs and not extended) or state["history"] != history:
            raise ValueError("Different corpus, configuration or architecture on resume")
        net, opt, rng = restore(c, cfg, state)
        curve, grads = state["curve"], state["gradients"]
        start, steps, best, best_epoch = state["epoch"], state["steps"], state["best"], state["best_epoch"]
        if state["finished"] and not (extended and read(run / "result.json")["stop"] == "budget"):
            return read(run / "result.json")
    else:
        net = architecture(c, history, cfg.get("local", False))
        opt = optimizer(net, cfg)
        rng = np.random.default_rng(c.seed)
        curve, grads = [], []
        start, steps, best, best_epoch = 0, 0, math.inf, 0
        with torch.no_grad():
            a = c.x[c.train[:256]]
            if not all(torch.equal(net(a, level), c.base(a)) for level in LEVELS):
                raise ValueError("Initialization changed S0")
    initial = architecture(c, history, cfg.get("local", False)).state_dict()
    # architecture() seeds the CPU generator; restore checkpoint RNG after the audit copy.
    if start:
        torch.set_rng_state(state["torch_random"])
    for epoch in range(start + 1, cfg["max_epochs"] + 1):
        steps, gr, avg = train_epoch(net, opt, rng, c, cfg, epoch, steps)
        grads.extend(gr)
        net.eval()
        dev, _ = validate(net, c)
        objective = dev["dev_objective"]
        if not math.isfinite(objective):
            raise FloatingPointError("Nonfinite development criterion")
        changes = parameter_delta(initial, net)
        mask = net.actor.gate == 0
        if not torch.equal(initial["actor.action.0.weight"][:, mask], net.actor.action[0].weight[:, mask]):
            raise ValueError("A masked feature changed")
        curve.append(dict(epoch=epoch, steps=steps, **avg, **dev))
        improved = objective < best
        if improved:
            best, best_epoch = objective, epoch
        stop = (
            "plateau"
            if epoch >= cfg["min_epochs"] and epoch - best_epoch >= cfg["patience"]
            else ("budget" if epoch >= cfg["max_epochs"] else "")
        )
        print(
            f"{run.name} {epoch:02} steps={steps} dev={objective:.6f} "
            f"F100={dev['mae_100_left']:.5f} V={dev['v_mae']:.5f} Q={dev['q_mae']:.5f} "
            f"D={dev['keep_d']:.5f} q75shift={dev['q75_from_zero']:.5f} best={best_epoch}",
            flush=True,
        )
        state = {
            "study": STUDY,
            "epoch": epoch,
            "steps": steps,
            "history": history,
            "network": net.state_dict(),
            "config": cfg,
            "hashes": inputs,
            "parent": S0,
            "scales": c.scale,
            "train_uids": [e["uid"] for e in c.top if e["split"] == "train"],
            "folds": [(e["uid"], e["split"], e["fold"]) for e in c.top],
            "optimizer": opt.state_dict(),
            "random": rng.bit_generator.state,
            "torch_random": torch.get_rng_state(),
            "curve": curve,
            "gradients": grads,
            "best": best,
            "best_epoch": best_epoch,
            "finished": bool(stop),
        }
        if improved:
            atomic_checkpoint(run / "best.pt", state)
        if epoch in (1, 4, 8, 16, 32, 48):
            atomic_checkpoint(run / f"epoch{epoch:02}.pt", state)
        table(run / "train_metrics.csv", curve)
        table(run / "gradients.csv", grads)
        if stop:
            result = {
                "epochs": epoch,
                "steps": steps,
                "best": best,
                "best_epoch": best_epoch,
                "stop": stop,
                "changes": changes,
                "initial_exact": True,
                "masked_columns": int(mask.sum()),
                "best_sha256": sha(run / "best.pt"),
                "hashes": inputs,
            }
            save(run / "result.json", result)
        atomic_checkpoint(latest, state)
        if stop:
            return result
    raise ValueError("No optimizer updates")


def replay_resume(c, cfg, path):
    """Verify the next complete minibatch and update from two independent restored copies."""
    state = load_state(path)
    snapshots = []
    for _ in range(2):
        net, opt, rng = restore(c, cfg, state)
        _, _, logs = train_epoch(net, opt, rng, c, cfg, state["epoch"] + 1, state["steps"], stop_after=1)
        snapshots.append((copy.deepcopy(net.state_dict()), logs))
    delta = max(float((v - snapshots[1][0][k]).abs().max()) for k, v in snapshots[0][0].items())
    if delta or snapshots[0][1] != snapshots[1][1]:
        raise ArithmeticError("Resumed update is not reproducible")
    return {"repeated_next_step_max_abs": delta, "epoch": state["epoch"], "step": state["steps"]}
