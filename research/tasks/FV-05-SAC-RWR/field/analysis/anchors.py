"""Re-fit on real shared training grasps only. No plant model, evaluation, publication, or device."""

import csv
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from fv05_publish import verified_batch

from lerobot.force_rl.fv05_learning import Config, Learner
from lerobot.force_rl.fv05_plan import training_batches
from lerobot.force_rl.fv05_release import bound, read_json
from lerobot.force_student.fv04_ds42 import DS_ID
from lerobot.force_student.pilot_data import sha256_file

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
SITE = HERE.parent / "B23-04"
RES = HERE / "research_only"
RES.mkdir(exist_ok=True)
BASE = bound(SITE / "inputs/S0.pt", DS_ID["sha256"])
RET = bound(SITE / "inputs/retention.npz", read_json(SITE / "inputs/S0.json")["retention"])


def data(episodes):
    """Assemble the specified training states and phase masks."""
    xs, late, probe = [], [], []
    for e in episodes:
        stage = np.searchsorted(e.utility.edges[1:-1], e.anchor, side="right")
        xs.append(e.x)
        late.append((e.anchor - e.utility.edges[stage] >= 1_000_000_000) & e.clock.usable & ~e.attributed)
        probe.append(e.attributed)
    x = np.concatenate(xs)
    late = np.concatenate(late)
    return x, late, np.concatenate(probe)


class Steady(Learner):
    """Anchor small errors at each force with equal mass. Keep the original RNG stream unchanged."""

    def anchors(self, episodes, coefficient):
        """Select equally many real, steady, train-only observations from each force."""
        self.coefficient = coefficient
        x, late, probe = data(episodes)
        near = late & (abs(x[:, 9]) <= 0.03)
        # Equal size, deterministically spaced representative inputs per goal per fit.
        groups = [x[near & (x[:, 8] == g)] for g in [2, 3]]
        n = min(256, min(map(len, groups)))
        assert n > 0
        self.ax = self._tensor(np.concatenate([g[np.linspace(0, len(g) - 1, n, dtype=int)] for g in groups]))
        self.ay = self.s0(self.ax).detach()
        self.n_anchors = len(self.ax)

    def _penalty(self):
        loss = super()._penalty()
        if not self.coefficient:
            return loss
        anchor = ((self.actor(self.ax) - self.ay) / self.cfg.width).square().mean()
        return loss + self.coefficient * anchor


def metrics(x, late, pred, ref, probe):
    """Measure action drift and signed directions on recorded observations."""
    d = pred - ref
    steady = late & (abs(x[:, 9]) <= 0.03)
    low = late & (x[:, 9] >= 0.10)
    high = late & (x[:, 9] <= -0.10)
    assert np.isfinite(d).all() and steady.any() and probe.any()

    def rms(m):
        """Return root mean squared action difference in degrees."""
        return float(np.sqrt((d[m] ** 2).mean())) if m.any() else None

    def wrong(m, s):
        return int((pred[m] * s < -0.0001).sum())

    return {
        "steady_n": int(steady.sum()),
        "steady_rms": rms(steady),
        "median_2": float(np.median(d[steady & (x[:, 8] == 2)])),
        "median_3": float(np.median(d[steady & (x[:, 8] == 3)])),
        "probe_n": int(probe.sum()),
        "probe_rms": rms(probe),
        "probe_signed": float(d[probe].mean()),
        "probe_changed": int((abs(d[probe]) > 0.0001).sum()),
        "low_n": int(low.sum()),
        "low_open": wrong(low, 1),
        "high_n": int(high.sum()),
        "high_close": wrong(high, -1),
        "all_rms": rms(np.ones_like(steady)),
    }


@torch.no_grad()
def predict(net, x):
    """Compute action increments on fixed inputs without rolling a system forward."""
    return net(torch.as_tensor(x, dtype=torch.float32)).numpy().copy()


def train(route, episodes, mode, mult, fold):
    """Train and reload one diagnostic copy, isolated from deployed releases."""
    eligible = [e for e in episodes if e.pair != fold]
    val = episodes if fold == "all" else [e for e in episodes if e.pair == fold]
    if fold != "all":
        assert len(eligible) == 4 and len(val) == 2 and not {e.uid for e in val} & {e.uid for e in eligible}
    pub = SITE / "releases" / (route + "6")
    orig = read_json(bound(pub / "update.json", read_json(pub / "release.json")["update_sha256"]))
    config = Config(**orig["config"])
    if mode != "real":
        config = replace(config, shuffle=True) if route == "A" else replace(config, weight=mode)
    assert config.device == "cuda" and torch.cuda.is_available()
    model = Steady(BASE, RET, config, "physical")
    lam = mult * config.retention
    model.anchors(eligible, lam)
    meta = model.update(eligible)
    assert all(z["changed"] for z in meta["change"].values())
    if fold == "all":
        for key in ("actor_steps", "q_steps", "new_valid"):
            assert meta[key] == orig[key]
    x, late, probe = data(val)
    actor = model.deployment()
    pred = predict(actor, x)
    ref = predict(model.deployment(previous=True), x)
    assert np.max(abs(ref - np.concatenate([e.mean for e in val]))) < 1e-5
    key = f"{route}_{mode}_{mult}_{fold}"
    path = RES / (key + ".pt")
    torch.save(
        {
            "research_only": True,
            "actor": actor.state_dict(),
            "config": asdict(config),
            "coefficient": lam,
            "train": [e.uid for e in eligible],
            "held_out": [] if fold == "all" else [e.uid for e in val],
        },
        path,
    )
    check = model.deployment(previous=True)
    check.load_state_dict(torch.load(path, weights_only=True)["actor"], strict=True)
    np.testing.assert_array_equal(pred, predict(check, x))
    np.savez(
        RES / (key + ".npz"), prediction=pred, initial=ref, probe=probe, steady=late & (abs(x[:, 9]) <= 0.03)
    )
    reproduce = None
    if fold == "all" and mult == 0 and mode == "real":
        # Compare with the released, real-input policy. Identical weights imply zero drift.
        from lerobot.force_student.fv04 import CONTRACT
        from lerobot.force_student.inference import load_inference

        official = load_inference(
            bound(pub / "policy.pt", read_json(pub / "release.json")["sha256"]), history_contract=CONTRACT
        )
        reproduce = float(np.max(abs(predict(official.net, x) - pred)))
    row = dict(
        key=key,
        route=route,
        mode=mode,
        mult=mult,
        coefficient=lam,
        fold=fold,
        train=len(eligible),
        anchors=model.n_anchors if mult else 0,
        actor=meta["actor_steps"],
        q=meta["q_steps"],
        seconds=meta["seconds"],
        train_D_rms=meta["from_s0_rms_deg"],
        changed=sum(z["changed"] for z in meta["change"].values()),
        original_delta=reproduce,
        **metrics(x, late, pred, ref, probe),
        checkpoint_sha256=sha256_file(path),
    )
    (RES / (key + ".json")).write_text(
        json.dumps(
            {
                "record": row,
                "update": meta,
                "train": [e.uid for e in eligible],
                "check": [e.uid for e in val],
                "parameters": asdict(config),
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf8",
    )
    print(
        key,
        "steady,probe",
        round(row["steady_rms"], 7),
        round(row["probe_rms"], 7),
        "s",
        round(meta["seconds"], 2),
        "old",
        reproduce,
        flush=True,
    )
    return row


def run(route):
    """Run this route and save matched train-only diagnostics."""
    slots = training_batches(route)[6]
    assert [s.number for s in slots] == list(range(3, 9))
    episodes, missing, sources = verified_batch(SITE, slots, "physical")
    assert len(episodes) == 6 and not missing and all(e.visible == "AR" for e in episodes)
    assert sorted({e.pair for e in episodes}) == ["C1", "C2", "C3"]
    (RES / (route + "_provenance.json")).write_text(
        json.dumps(
            {
                "sources": sources,
                "device": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "s0": sha256_file(BASE),
                "retention": sha256_file(RET),
            },
            indent=2,
        ),
        encoding="utf8",
    )
    rows = []
    for fold in ("all", "C1", "C2", "C3"):
        modes = (
            ["real"]
            if fold != "all"
            else (["real", "shuffle"] if route == "A" else ["real", "equal", "reverse"])
        )
        for mode in modes:
            for mult in [0, 20, 200, 2000]:
                key = f"{route}_{mode}_{mult}_{fold}"
                result = RES / (key + ".json")
                if result.is_file():
                    row = read_json(result)["record"]
                    bound(RES / (key + ".pt"), row["checkpoint_sha256"])
                else:
                    row = train(route, episodes, mode, mult, fold)
                rows.append(row)
                with (HERE / f"anchors_{route}.csv").open("w", encoding="utf-8-sig", newline="") as f:
                    out = csv.DictWriter(f, fieldnames=list(rows[0]))
                    out.writeheader()
                    out.writerows(rows)


if __name__ == "__main__":
    assert sys.argv[1] in ("A", "R")
    run(sys.argv[1])
