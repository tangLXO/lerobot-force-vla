"""Read-only diagnostics for a force learner on raw Replay observations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict

import numpy as np
import torch

from lerobot.force_rl.learner import SACLearner
from lerobot.force_rl.model import collate
from lerobot.force_rl.replay import ReplayBuffer, Transition


def _force_rate(observation) -> float:
    """Use the same raw-window finite difference as relative_force_rate preprocessing."""
    history = observation.history
    dt = float(observation.state[4])
    valid = history[:, -1] == 1
    previous = np.flatnonzero(valid & (history[:, 3] >= dt))
    if not len(previous):
        return float("nan")
    latest = np.flatnonzero(valid)[-1]
    return float(
        (history[latest, :2].mean(dtype=np.float64) - history[previous[-1], :2].mean(dtype=np.float64)) / dt
    )


@torch.enable_grad()
def probe(learner: SACLearner, replay: ReplayBuffer | Sequence[Transition], *, batch_size: int = 128) -> dict:
    """Measure Q at the deterministic Actor action without changing weights, RNG, or Replay.

    Positive dQ/du favors increasing closing-positive physical speed. Its sign
    alone does not establish the optimal action for a moving object. Error and
    force-rate bins make those conditions visible. Bellman targets use a private
    copy of the learner RNG state, restored even if evaluation raises an error.
    """
    rows = list(replay._rows if isinstance(replay, ReplayBuffer) else replay)
    if not rows or batch_size <= 0:
        raise ValueError("A nonempty replay and positive batch size are required")
    scale = learner.action_scale
    lower = -float(scale.policy_limit_deg_s or scale.opening_deg_s)
    upper = float(scale.policy_limit_deg_s or scale.closing_deg_s)
    step = 3.0
    values = []
    rng = learner._torch_rng.get_state()
    try:
        for start in range(0, len(rows), batch_size):
            part = rows[start : start + batch_size]
            batch = collate([row.observation for row in part], learner.normalization, learner.device)
            with torch.no_grad():
                normalized = learner.actor(batch)
                magnitude = torch.where(normalized < 0, scale.opening_deg_s, scale.closing_deg_s)
                proposed_speed = normalized * magnitude
                recorded = torch.tensor(
                    [r.action for r in part], dtype=normalized.dtype, device=learner.device
                )
                q_recorded = learner.critic(batch, recorded).amin(0)
                targets, _, _ = learner._critic_targets(part)
            speed = proposed_speed.detach().requires_grad_(True)
            magnitude = torch.where(speed < 0, scale.opening_deg_s, scale.closing_deg_s)
            twin_q = learner.critic(batch, speed / magnitude)
            q = twin_q.amin(0)
            derivative = torch.autograd.grad(q.sum(), speed)[0]
            with torch.no_grad():
                plus = (speed + step).clamp(lower, upper)
                minus = (speed - step).clamp(lower, upper)
                positive_action = plus / torch.where(plus < 0, scale.opening_deg_s, scale.closing_deg_s)
                negative_action = minus / torch.where(minus < 0, scale.opening_deg_s, scale.closing_deg_s)
                local_delta = learner.critic(batch, positive_action).amin(0) - learner.critic(
                    batch, negative_action
                ).amin(0)
                columns = (
                    torch.stack(
                        (
                            speed,
                            derivative,
                            local_delta,
                            q,
                            q - q_recorded,
                            (twin_q[0] - twin_q[1]).abs(),
                            q_recorded.double() - targets,
                        ),
                        dim=1,
                    )
                    .cpu()
                    .numpy()
                )
            for row, stats in zip(part, columns, strict=True):
                target, error, age = (float(row.observation.state[i]) for i in (0, 1, 5))
                values.append(
                    [
                        target,
                        error,
                        age,
                        _force_rate(row.observation),
                        scale.denormalize(row.action),
                        row.reward,
                        *stats,
                    ]
                )
    finally:
        learner._torch_rng.set_state(rng)

    data = np.asarray(values, dtype=np.float64)
    target, error, age, rate, recorded, reward, speed, gradient, local_delta, q, gap, disagreement, td = (
        data.T
    )

    def summarize(mask):
        if not mask.any():
            return {"count": 0}
        return {
            "count": int(mask.sum()),
            "error_median_N": float(np.median(error[mask])),
            "force_rate_median_N_s": float(np.nanmedian(rate[mask]))
            if np.isfinite(rate[mask]).any()
            else None,
            "actor_speed_median_deg_s": float(np.median(speed[mask])),
            "recorded_proposal_median_deg_s": float(np.median(recorded[mask])),
            "actor_speed_p05_p95_deg_s": np.quantile(speed[mask], [0.05, 0.95]).tolist(),
            "actor_closing_fraction": float((speed[mask] > 0).mean()),
            "dQ_du_median_per_deg_s": float(np.median(gradient[mask])),
            "Q_gradient_closing_fraction": float((gradient[mask] > 0).mean()),
            "Q_at_actor_median": float(np.median(q[mask])),
            "Q_actor_minus_recorded_median": float(np.median(gap[mask])),
            "Q_plus3_minus_minus3_median": float(np.median(local_delta[mask])),
            "twin_Q_disagreement_median": float(np.median(disagreement[mask])),
            "bellman_residual_mean": float(np.mean(td[mask])),
            "bellman_mse": float(np.mean(td[mask] ** 2)),
            "mean_reward": float(np.mean(reward[mask])),
        }

    error_bins = {
        "over_more_than_0.2": error < -0.2,
        "over_0.1_to_0.2": (error >= -0.2) & (error < -0.1),
        "over_0.03_to_0.1": (error >= -0.1) & (error < -0.03),
        "within_0.03": abs(error) <= 0.03,
        "under_0.03_to_0.1": (error > 0.03) & (error <= 0.1),
        "under_0.1_to_0.2": (error > 0.1) & (error <= 0.2),
        "under_more_than_0.2": error > 0.2,
    }
    rate_bins = {
        "falling_below_minus0.5": rate < -0.5,
        "falling_minus0.5_to_minus0.1": (rate >= -0.5) & (rate < -0.1),
        "abs_rate_at_most_0.1": abs(rate) <= 0.1,
        "rising_0.1_to_0.5": (rate > 0.1) & (rate <= 0.5),
        "rising_above_0.5": rate > 0.5,
        "no_causal_previous_sample": ~np.isfinite(rate),
    }
    matrix = {}
    for value in np.unique(target):
        groups = {}
        for error_name, error_mask in error_bins.items():
            cells = {}
            for rate_name, rate_mask in rate_bins.items():
                mask = (target == value) & error_mask & rate_mask
                if mask.any():
                    cells[rate_name] = summarize(mask)
            if cells:
                groups[error_name] = cells
        matrix[str(float(value))] = groups
    steady = (age >= 0.5) & (abs(rate) <= 0.1)
    focus = {}
    for value in (1.0, 5.0):
        for name, mask in (
            ("small_underforce", (error > 0.03) & (error < 0.2)),
            ("small_overforce", (error < -0.03) & (error > -0.2)),
        ):
            focus[f"{value:g}N_{name}"] = summarize((target == value) & steady & mask)
    focus["10_to_1_early"] = summarize((target == 1) & (error < -7) & (age < 0.16))
    return {
        "critic_updates": learner.updates,
        "actor_updates": learner.actor_updates,
        "rows": len(rows),
        "reward_version": learner.reward_version,
        "action_scale": asdict(scale),
        "relative_force_rate": learner.normalization.relative_force_rate,
        "temperature": learner.temperature,
        "definitions": {
            "error": "target minus latest measured mean force, N",
            "rate": "raw-window mean-force finite difference over decision dt, N/s",
            "gradient": "derivative of min(Q1,Q2) at deterministic Actor speed, per deg/s",
            "focus": "age >= 0.5 s, abs(rate) <= 0.1 N/s, 0.03 < abs(error) < 0.2 N",
            "10_to_1_early": "target == 1 N, error < -7 N, target age < 0.16 s",
            "bellman": "min(Q1,Q2) at recorded proposal minus production stochastic Bellman target",
        },
        "all_rows": summarize(np.ones(len(rows), dtype=bool)),
        "focus": focus,
        "by_target_error_rate": matrix,
    }
