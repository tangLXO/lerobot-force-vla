"""Reconstruct logged causal observations and isolate age / previous-speed sensitivity."""

import json
import hashlib
from collections import Counter
from dataclasses import replace

import numpy as np
import torch

from age_probe import OUT, POLICY, REPO, predict
from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.data import _encode
from lerobot.force_rl.learner import load_policy
from lerobot.force_rl.model import collate
from lerobot.sensors import SensorSample

RUN = REPO / "outputs/force_teacher_tuning/ec5ad5a5e4934fef8e0980716d9454d5/run"


def describe(values):
    values = np.asarray(values, dtype=float)
    return {
        "count": len(values),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "p05": float(np.quantile(values, 0.05)),
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def changed(obs, index, value):
    state = obs.state.copy()
    state[index] = value
    return replace(obs, state=state)


def main():
    torch.set_num_threads(1)
    actor, norm, scale, _ = load_policy(POLICY)
    config = RLConfig.load(RUN / "rl/config.json")
    rows = [json.loads(s) for s in (RUN / "stream/control.jsonl").open(encoding="utf8")]
    raw = []
    for s in (RUN / "stream/raw_force.jsonl").open(encoding="utf8"):
        r = json.loads(s)
        raw.append(
            SensorSample(
                timestamp_ns=r["timestamp_ns"],
                arrival_timestamp_ns=r["arrival_timestamp_ns"],
                sequence=r["sequence"],
                values=r["values"] or {},
                is_valid=r["is_valid"],
                status=r["status"],
                error=r["error"],
            )
        )
    # A target event clears the trace's previous-decision link but the live RL adapter
    # retains its previous submitted speed. Restore that causal link only in this reader.
    encoding_rows = []
    last_successful = None
    repaired_targets = []
    for r in rows:
        if r.get("control_reference_reset_ns") is not None:
            last_successful = None
        encoded = r
        if (
            r.get("event") == "target"
            and r.get("prev_successful_tick_id") is None
            and last_successful is not None
        ):
            encoded = {**r, "prev_successful_tick_id": last_successful}
            repaired_targets.append(r["tick_id"])
        encoding_rows.append(encoded)
        if r.get("send_status") == "submitted" and r.get("u_label_deg_s") is not None:
            last_successful = r["tick_id"]
    ticks, _ = _encode(
        encoding_rows,
        dict.fromkeys(r["tick_id"] for r in rows),
        tuple(raw),
        config.observation,
        config.action,
    )
    observations, selected, missing = [], [], Counter()
    last_target = None
    target_changed_ns = None
    sequence_mismatches = 0
    for r, tick in zip(rows, ticks, strict=True):
        # The live adapter starts its age clock at a reference reset, then at target changes.
        if r.get("control_reference_reset_ns") is not None:
            target_changed_ns = r["control_reference_reset_ns"]
        if last_target != r.get("force_target_effective_N"):
            target_changed_ns = r["decision_anchor_ns"]
            last_target = r.get("force_target_effective_N")
        if r.get("gripper_action_source") != "force_rl":
            continue
        if tick.observation is None:
            missing[tick.input_error] += 1
            continue
        o = changed(tick.observation, 5, (r["decision_anchor_ns"] - target_changed_ns) * 1e-9)
        assert np.max(o.timestamps_ns) <= o.anchor_ns and np.max(o.arrival_timestamps_ns) <= o.anchor_ns
        window = r["rl_window"]
        sequence_mismatches += int(
            o.window_count != window["count"]
            or int(o.sequences[0]) != window["first_seq"]
            or int(o.sequences[-1]) != window["last_seq"]
        )
        observations.append(o)
        selected.append(r)
    print("reconstructed", len(observations), "windows", flush=True)
    output = []
    age2 = []
    prev0 = []
    gradients = []
    for i in range(0, len(observations), 128):
        obs = observations[i : i + 128]
        output.extend(predict(actor, norm, scale, obs))
        age2.extend(predict(actor, norm, scale, [changed(o, 5, 2.0) for o in obs]))
        prev0.extend(predict(actor, norm, scale, [changed(o, 3, 0.0) for o in obs]))
        batch = collate(obs, norm)
        batch.state.requires_grad_(True)
        speed = actor(batch) * scale.closing_deg_s
        gradients.extend(
            (torch.autograd.grad(speed.sum(), batch.state)[0] / torch.tensor(norm.state_scale))
            .detach()
            .numpy()
            .tolist()
        )
    output, age2, prev0 = np.array(output), np.array(age2), np.array(prev0)
    g = np.array(gradients)
    logged = np.array([r["rl_prediction"]["speed_deg_s"] for r in selected])
    age = np.array([o.state[5] for o in observations])
    targets = np.array([o.state[0] for o in observations])
    features = np.array([o.state for o in observations])
    force = np.array([r["force_mean_N"] for r in selected])
    starts = np.r_[0, np.flatnonzero(targets[1:] != targets[:-1]) + 1]
    ends = np.r_[starts[1:], len(selected)]
    summaries = []
    names = (
        "native_rate_N_s",
        "error_N",
        "reference_lead_deg",
        "previous_speed_deg_s",
        "dt_s",
        "target_age_s",
    )
    for i, j in zip(starts, ends, strict=True):
        ix = np.arange(i, j)
        settled = ix[age[ix] >= 3]
        real_previous = features[settled, 3]
        gains = g[settled, 3]
        summaries.append(
            {
                "target": float(targets[i]),
                "start_tick": selected[i]["tick_id"],
                "end_tick": selected[j - 1]["tick_id"],
                "age_range_s": [float(age[i]), float(age[j - 1])],
                "n_settled": len(settled),
                "force_settled_N": describe(force[settled]),
                "actual_prediction_deg_s": describe(output[settled]),
                "input_previous_speed_deg_s": describe(real_previous),
                "age2_minus_actual_deg_s": describe(age2[settled] - output[settled]),
                "previous0_minus_actual_deg_s": describe(prev0[settled] - output[settled]),
                "previous_speed_local_gain_fraction_abs_above_one": float(np.mean(abs(gains) >= 1)),
                "local_derivative_per_physical_input": {
                    name: describe(g[settled, k]) for k, name in enumerate(names)
                },
                "one_tick_correlation_prediction_previous_speed": float(
                    np.corrcoef(output[settled], real_previous)[0, 1]
                ),
            }
        )
    held = []
    for i, j in zip(starts, ends, strict=True):
        index = i + min(j - i - 1, 200)
        o = observations[index]
        ages = [0.0, 2.0, 20.0, 60.0, 120.0, float(age[index])]
        held.append(
            {
                "tick_id": selected[index]["tick_id"],
                "target_N": float(targets[index]),
                "original_state": o.state.tolist(),
                "ages_s": ages,
                "predicted_speed_deg_s": predict(actor, norm, scale, [changed(o, 5, a) for a in ages]),
            }
        )
    report = {
        "source_run": str(RUN),
        "policy": str(POLICY),
        "causal_windows": len(observations),
        "excluded": dict(missing),
        "window_sequence_mismatches": sequence_mismatches,
        "target_event_previous_speed_links_restored": repaired_targets,
        "prediction_reconstruction_absolute_delta_deg_s": describe(abs(output - logged)),
        "live_target_age_clock": "reference-reset time, then actual effective-target changes; no reset on I-P/Shadow/deploy changes",
        "segments": summaries,
        "fixed_real_histories_age_sweep": held,
        "scope": "One-frame policy sensitivity with all other input channels fixed. Conditional partial derivatives alone do not establish closed-loop oscillation or stability.",
    }
    (OUT / "real_age_probe.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")

    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    evidence = {
        "schema": "force_rl_raw_observations_by_tick_v1",
        "run_uid": rows[0]["run_uid"],
        "source_run": str(RUN),
        "control_sha256": digest(RUN / "stream/control.jsonl"),
        "raw_force_sha256": digest(RUN / "stream/raw_force.jsonl"),
        "policy_sha256": digest(POLICY),
        "normalization_transform_applied": False,
        "target_event_previous_speed_links_restored": repaired_targets,
        "age_clock": report["live_target_age_clock"],
        "prediction_absolute_delta_deg_s": report["prediction_reconstruction_absolute_delta_deg_s"],
        "window_sequence_mismatches": sequence_mismatches,
        "tick_anchors_ns": {r["tick_id"]: r["decision_anchor_ns"] for r in selected},
        "description": "Raw 10-state and valid/invalid native history, keyed by logged tick_id, including final user-stop successor. Rebuilt with the production ObservationBuilder through _encode. Explicit live adapter age and previous-speed semantics are restored at starts and target changes. No history/rate transform or normalization has been applied.",
    }
    assert len(observations) == 12581 and selected[-1]["tick_id"] == 13907
    assert not missing and sequence_mismatches == 0 and max(abs(output - logged)) < 1e-3
    serialized = {
        "observations": {
            r["tick_id"]: {
                "history": torch.from_numpy(o.history.copy()),
                "state": torch.from_numpy(o.state.copy()),
            }
            for r, o in zip(selected, observations, strict=True)
        },
        "metadata": evidence,
    }
    temporary = OUT / "repeat_observations.tmp"
    torch.save(serialized, temporary)
    temporary.replace(OUT / "repeat_observations.pt")


if __name__ == "__main__":
    main()
