"""Sample variation and CPU replay latency for the offline teleop flow comparison."""

from __future__ import annotations

import time

import numpy as np
import torch

from .contact_ablation import EVENT_INDEX, EVENT_UID, ImmediateForceHistory
from .teleop_contract import TeleopContract, TeleopHistory
from .train_teleop import STAGES, sha, tensors

RANDOM_SEED = 20261118
RANDOM_DRAWS = 128
WARMUP = 1000
MEASUREMENTS = 10_000


@torch.inference_mode()
def random_diagnostics(model, *, norm, episodes, output):
    """Evaluate every held-out row on the same frozen set of Gaussian starts."""
    x, _ = tensors(episodes, norm, "cpu")
    generator = torch.Generator(device="cpu").manual_seed(RANDOM_SEED)
    starts = torch.randn(RANDOM_DRAWS, generator=generator, dtype=torch.float32)
    predictions = []
    for batch in x.split(32):
        state = model.encode(batch)
        context = state.repeat_interleave(RANDOM_DRAWS, dim=0)
        samples = model.sample(context, noise=starts.repeat(len(batch)))
        predictions.append(samples.reshape(len(batch), RANDOM_DRAWS).numpy())
    draws = np.concatenate(predictions).astype(np.float64) * norm["action_scale"] + norm["action_mean"]
    if not np.isfinite(draws).all():
        raise ValueError("nonfinite random-start prediction")

    index = np.concatenate([episode["indices"] for episode in episodes])
    uid = np.repeat([episode["uid"] for episode in episodes], [len(episode["y"]) for episode in episodes])
    label = np.concatenate([episode["y"] for episode in episodes])
    lead = np.concatenate([episode["lead"] for episode in episodes])
    groups = np.concatenate([episode["groups"] for episode in episodes])
    alignment = np.concatenate([episode["alignment"] for episode in episodes])
    precontact = np.concatenate([episode["precontact"] for episode in episodes])
    std = draws.std(axis=1)
    p05, p50, p95 = np.percentile(draws, [5, 50, 95], axis=1)
    closing = draws > lead[:, None]
    opening_expected = label < lead
    wrong = closing & opening_expected[:, None]
    absolute_error = np.abs(draws - label[:, None])
    masks = {
        "all": np.ones(len(index), dtype=bool),
        **{stage: groups == i for i, stage in enumerate(STAGES)},
        "alignment": alignment,
        "precontact": precontact,
    }
    stage_stats = {}
    for stage, mask in masks.items():
        if not mask.any():
            continue
        eligible_rows = int((mask & opening_expected).sum())
        total_eligible = eligible_rows * RANDOM_DRAWS
        wrong_count = int(wrong[mask].sum())
        stage_stats[stage] = {
            "n": int(mask.sum()),
            "sample_count": int(mask.sum()) * RANDOM_DRAWS,
            "mean_std_deg": float(std[mask].mean()),
            "max_std_deg": float(std[mask].max()),
            "mean_abs_error_deg": float(absolute_error[mask].mean()),
            "wrong_close_fraction": wrong_count / total_eligible if total_eligible else None,
            "wrong_close_eligible_rows": eligible_rows,
            "wrong_close_eligible_draws": total_eligible,
            "wrong_close_draws": wrong_count,
            "rows_with_wrong_close": int(wrong[mask].any(axis=1).sum()),
        }
    event_indices = np.flatnonzero((uid == EVENT_UID) & (index == EVENT_INDEX))
    event_stats = None
    if len(event_indices):
        (i,) = event_indices
        event_stats = {
            "episode_uid": EVENT_UID,
            "row_index": EVENT_INDEX,
            "closing_fraction": float(closing[i].mean()),
            "wrong_close_fraction": float(wrong[i].mean()),
            "std_deg": float(std[i]),
            "p05_deg": float(p05[i]),
            "p50_deg": float(p50[i]),
            "p95_deg": float(p95[i]),
        }
    np.savez_compressed(
        output,
        prediction=draws,
        starts=starts.numpy(),
        row_index=index,
        episode_uid=uid,
        label_deg=label,
        lead_deg=lead,
        mean_deg=draws.mean(axis=1),
        std_deg=std,
        p05_deg=p05,
        p50_deg=p50,
        p95_deg=p95,
        closing_fraction=closing.mean(axis=1),
        wrong_close_fraction=wrong.mean(axis=1),
        wrong_close_eligible=opening_expected,
    )
    return {
        "path": output.name,
        "sha256": sha(output),
        "seed": RANDOM_SEED,
        "draw_count": RANDOM_DRAWS,
        "stages": stage_stats,
        "event": event_stats,
    }


def _observe(history, previous, row):
    """Apply encode_rows' logged reference continuity check before observation."""
    if previous is None or (
        row.get("control_reference_reset_ns") is None
        and (
            previous.get("send_status") != "submitted"
            or previous.get("tick_id") != row.get("tick_id", -2) - 1
            or previous.get("run_uid") != row.get("run_uid")
            or previous.get("q_sent_deg") != row.get("q_prev_sent_deg")
        )
    ):
        history.reset()
    try:
        return history.observe(row)
    except ValueError:
        return None


def _latency(samples, scope):
    values = np.asarray(samples, dtype=np.float64) / 1e6
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return {
        "n": len(samples),
        "warmup_n": WARMUP,
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
        "max_ms": float(values.max()),
        "over_20ms_fraction": float((values > 20).mean()),
        "scope": scope,
    }


@torch.inference_mode()
def benchmark(model, *, arm, method, norm, episodes, raw_rows):
    """Time CPU batch-one inference and the chronological decoded-log path."""
    parameter = next(model.parameters())
    if torch.get_num_threads() != 1 or parameter.device.type != "cpu" or parameter.dtype != torch.float32:
        raise ValueError("latency benchmark requires single-thread CPU float32 inference")

    contract = TeleopContract("trend7", "measured_offset", history=5)
    history = (ImmediateForceHistory if arm == "D" else TeleopHistory)(contract)

    if method == "flow":

        def predict(x):
            return model.sample(model.encode(x))

    elif method == "regression":
        predict = model
    else:
        raise ValueError(f"unsupported inference method: {method}")

    # First verify the online-shaped observation path against the held-out windows.
    checked_windows = 0
    for episode in episodes:
        previous = None
        expected = dict(zip(episode["indices"], episode["x"], strict=True))
        for index, row in enumerate(raw_rows[episode["uid"]]):
            actual = _observe(history, previous, row)
            if index in expected:
                if not np.array_equal(actual, expected.pop(index)):
                    raise ValueError(f"latency replay window differs: {episode['uid']} row {index}")
                checked_windows += 1
            history.finish(row)
            previous = row
        if expected:
            raise ValueError(f"latency replay rows are missing from {episode['uid']}")
    if not checked_windows:
        raise ValueError("latency replay requires at least one held-out observation")

    x, _ = tensors(episodes, norm, "cpu")
    model_times = []
    for i in range(WARMUP + MEASUREMENTS):
        index = i % len(x)
        sample = x[index : index + 1]
        start = time.perf_counter_ns()
        predict(sample)
        elapsed = time.perf_counter_ns() - start
        if i >= WARMUP:
            model_times.append(elapsed)

    mean = np.asarray(norm["feature_mean"])
    scale = np.asarray(norm["feature_scale"])
    action_mean = norm["action_mean"]
    action_scale = norm["action_scale"]
    eligible = {episode["uid"]: set(episode["indices"]) for episode in episodes}

    def replay():
        while True:
            for episode in episodes:
                uid = episode["uid"]
                previous = None
                for index, row in enumerate(raw_rows[uid]):
                    if index in eligible[uid]:
                        start = time.perf_counter_ns()
                        window = _observe(history, previous, row)
                        window[:, :-1] = np.where(window[:, -1:] != 0, (window[:, :-1] - mean) / scale, 0)
                        value = predict(torch.from_numpy(window.astype(np.float32)).unsqueeze(0)).item()
                        contract.action(row, value * action_scale + action_mean)
                        history.finish(row)
                        yield time.perf_counter_ns() - start
                    else:
                        # Invalid/unscored rows still affect the next actual observation.
                        _observe(history, previous, row)
                        history.finish(row)
                    previous = row

    path_times = []
    timed_rows = replay()
    for i in range(WARMUP + MEASUREMENTS):
        elapsed = next(timed_rows)
        if i >= WARMUP:
            path_times.append(elapsed)

    path = _latency(path_times, "decoded observation through history, inference, and candidate conversion")
    path["verified_heldout_windows"] = checked_windows
    return {
        "model": _latency(model_times, "CPU float32, single-thread, batch-one model inference"),
        "path": path,
    }
