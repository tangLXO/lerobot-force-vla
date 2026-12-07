"""Compare the learned Critic's preferences at real held-out I-P decisions."""
import json
import statistics

import torch

from evaluate import EXPERIMENT, FOLDERS, OUT, RELATIVE, digest, load_holdout, relative
from lerobot.force_rl.learner import SACLearner
from lerobot.force_rl.model import collate


POLICIES = {
    "abs_sac": (EXPERIMENT / "fresh_bc/offline_only.pt", False),
    "abs_cql5": (OUT / "raw_cql_reproduction/OFFLINE_ONLY_raw_cql5_sac.pt", False),
    "rel_sac": (RELATIVE / "OFFLINE_ONLY_relative_sac.pt", True),
    "rel_cql5": (RELATIVE / "cql5/OFFLINE_ONLY_relative_sac.pt", True),
}


@torch.inference_mode()
def probe(learner, ticks, is_relative):
    samples = []
    start = ticks[0].anchor_ns
    for offset in range(0, len(ticks), 128):
        group = ticks[offset : offset + 128]
        observations = [relative(t.observation) if is_relative else t.observation for t in group]
        batch = collate(observations, learner.normalization)
        actor = learner.actor(batch)
        recorded = torch.tensor([learner.action_scale.normalize(t.submitted_speed_deg_s) for t in group])
        speeds = [learner.action_scale.denormalize(a) for a in actor.tolist()]
        candidates = torch.stack((recorded, actor), dim=1)
        q = learner.critic(batch, candidates).amin(dim=0)
        for t, speed, gap in zip(group, speeds, (q[:, 1] - q[:, 0]).tolist(), strict=True):
            samples.append({
                "t": (t.anchor_ns - start) / 1e9,
                "actor_minus_ip_deg_s": speed - t.submitted_speed_deg_s,
                "estimated_minQ_actor_minus_minQ_ip": gap,
            })
    assert all(row["t"] >= 0 for row in samples)
    def stats(rows):
        gaps = [r["estimated_minQ_actor_minus_minQ_ip"] for r in rows]
        return {"ticks": len(rows), "median_estimated_Q_gap": statistics.median(gaps),
                "fraction_Q_prefers_actor": sum(g > 0 for g in gaps) / len(gaps),
                "mean_actor_minus_ip_deg_s": statistics.mean(r["actor_minus_ip_deg_s"] for r in rows)}
    return {"switch": samples[0], "first_second": stats([r for r in samples if r["t"] < 1]),
            "last_second": stats([r for r in samples if r["t"] > samples[-1]["t"] - 1])}


def main():
    torch.set_num_threads(2)
    holdouts = [load_holdout(f) for f in FOLDERS]
    result = {"scope": "min of the two trained Q heads, same causal states and actual I-P histories; these predictions are not observed returns", "policies": {}}
    for name, (path, is_relative) in POLICIES.items():
        if not path.is_file():
            result["policies"][name] = {"unavailable": str(path)}
            continue
        learner, _, contract, _ = SACLearner.load(path, device="cpu")
        assert learner.actor_updates == 12000 and learner.updates == 15000
        assert contract["schema"].startswith("experimental_relative") == is_relative
        learner.critic.eval()
        learner.actor.eval()
        result["policies"][name] = {"sha256": digest(path),
            "drops": {m["run_uid"]: probe(learner, ticks, is_relative) for m, ticks in holdouts}}
    (OUT / "critic_preferences.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
