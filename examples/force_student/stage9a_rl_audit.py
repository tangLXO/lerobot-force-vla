"""Replay the logged exploration draws and measure their local, closed-loop effects in live02."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from lerobot.force_rl.learner import load_policy
from lerobot.force_rl.model import predict_speed
from lerobot.force_rl.observations import DecisionState, ObservationBuilder
from lerobot.sensors import SensorSample

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "outputs/force_rl/rl_frontier_20261110"
SOURCE_ARCHIVE = ROOT / "outputs/force_rl/offline_freeze_20261110_01/frozen/source_snapshot.zip"
PRIOR = ARCHIVE / "live01/723ee790cd69493aaca3bbada5d6b027/run/stream/manifest.json"
RUN = ARCHIVE / "live02/9dbff02c6430487b8b2f086d1bd7d582/run"
OUT = ROOT / "outputs/b601_stage9a/rl_innovation_audit.json"
MS = 1_000_000
HORIZONS = (20, 40, 60, 100, 200)
FUTURE_PLACEBO_TICKS = 25


def read_stream(name, manifest):
    path = RUN / "stream" / name
    digest = hashlib.sha256()
    count = 0
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            count += 1
            yield json.loads(line)
    expected = manifest["files"][name]
    assert count == expected["rows"] and digest.hexdigest() == expected["sha256"], path


def load_data(manifest):
    ticks, positions, commands, raw = [], [], [], []
    previous_speed = 0.0
    for row in read_stream("control.jsonl", manifest):
        receive = row.get("joint_receive_timestamp_ns")
        q = row.get("q_measured_deg")
        if q is not None and receive is not None and row.get("feedback_valid"):
            positions.append((receive, row["close_sign"] * q))
        if row.get("send_status") != "submitted" or row.get("u_label_deg_s") is None:
            continue
        receipt = next(joint for joint in row["per_joint_results"] if joint["name"] == "gripper")
        assert receipt["status"] == "success" and receipt["submitted_deg"] == row["q_sent_deg"]
        end = receipt["send_end_ns"]
        sign = row["close_sign"]
        commands.append((receipt["send_start_ns"], end, sign * receipt["submitted_deg"]))
        rl = row.get("rl") or {}
        if rl.get("stage") in ("critic_warmup", "train") and row.get("gripper_action_source") == "force_rl":
            assert row["feedback_valid"] and row["force_valid"] and row["contact_estimate"] == "contact"
            assert row["force_timestamp_ns"] <= row["decision_anchor_ns"]
            assert row["force_arrival_timestamp_ns"] <= row["decision_anchor_ns"]
            assert receive <= row["decision_anchor_ns"] <= receipt["send_start_ns"] <= end
            window = row["rl_window"]
            ticks.append(
                {
                    "anchor": row["decision_anchor_ns"],
                    "rx": receive,
                    "end": end,
                    "q_measured": q,
                    "sign": sign,
                    "q_prev": row["q_prev_sent_deg"],
                    "q_sent": receipt["submitted_deg"],
                    "dt": row["dt_control_s"],
                    "left": row["force_left_N"],
                    "right": row["force_right_N"],
                    "target": row["force_target_effective_N"],
                    "segment": rl["target_segment_ns"],
                    "speed": row["u_label_deg_s"],
                    "previous_speed": previous_speed,
                    "proposed": row["rl_prediction"]["speed_deg_s"],
                    "model": row["rl_prediction"]["model"],
                    "window_count": window["count"],
                    "first_seq": window["first_seq"],
                    "last_seq": window["last_seq"],
                    "q_max_age": row["joint_feedback_max_age_ms"],
                    "f_max_age": row["force_max_age_ms"],
                    "limited": bool(row.get("clip_flags") or row.get("safety_override")),
                    "tick": row["tick_id"],
                }
            )
        previous_speed = row["u_label_deg_s"]
    for row in read_stream("raw_force.jsonl", manifest):
        values = row["values"] or {}
        raw.append(
            (
                row["timestamp_ns"],
                row["arrival_timestamp_ns"],
                row["sequence"],
                values.get("left.normal_force", np.nan),
                values.get("right.normal_force", np.nan),
                row["is_valid"],
                row["status"],
            )
        )
    ticks = pd.DataFrame(ticks)
    positions = pd.DataFrame(positions, columns=["rx", "q"]).drop_duplicates("rx")
    commands = pd.DataFrame(commands, columns=["start", "end", "q"])
    raw = pd.DataFrame(raw, columns=["ts", "arrival", "seq", "left", "right", "valid", "status"])
    for stamps in (ticks.end, positions.rx, commands.end, raw.ts, raw.seq):
        assert (np.diff(stamps) > 0).all()
    assert (commands.end.to_numpy()[:-1] < commands.start.to_numpy()[1:]).all()
    assert raw.arrival.is_monotonic_increasing and (raw.ts <= raw.arrival).all()
    return ticks, positions, commands, raw


def actor_audit(ticks, raw, first_seed, settings, paths):
    generator = torch.Generator(device="cpu")
    errors = defaultdict(list)
    shifted_errors = defaultdict(list)
    model_names = list(paths)
    known = ticks[ticks.model.isin(model_names)]
    builder = ObservationBuilder()
    samples = iter(raw.itertuples(index=False))
    sample = next(samples)
    policies, artifacts = {}, {}
    for name, path in paths.items():
        actor, norm, scale, _ = load_policy(path, device="cpu")
        actor.eval()
        if name.endswith(":explore"):
            actor.reset_exploration(settings["exploration_std"])
        policies[name] = (actor, norm, scale)
        artifacts[name] = {
            "path": str(path.relative_to(ROOT)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    with torch.inference_mode():
        for tick in known.itertuples():
            while sample.arrival <= tick.anchor:
                builder.append(
                    SensorSample(
                        timestamp_ns=sample.ts,
                        arrival_timestamp_ns=sample.arrival,
                        sequence=sample.seq,
                        values={"left.normal_force": sample.left, "right.normal_force": sample.right}
                        if sample.valid
                        else {},
                        is_valid=sample.valid,
                        status=sample.status,
                    )
                )
                sample = next(samples)
            observation = builder.build(
                DecisionState(
                    anchor_ns=tick.anchor,
                    target_N=tick.target,
                    q_measured_deg=tick.q_measured,
                    q_prev_sent_deg=tick.q_prev,
                    previous_speed_deg_s=tick.previous_speed,
                    dt_s=tick.dt,
                    target_changed_ns=tick.segment,
                    close_sign=tick.sign,
                    in_contact=True,
                    feedback_received_ns=tick.rx,
                    feedback_max_age_ms=tick.q_max_age,
                    force_max_age_ms=tick.f_max_age,
                )
            )
            assert (observation.window_count, observation.sequences[0], observation.sequences[-1]) == (
                tick.window_count,
                tick.first_seq,
                tick.last_seq,
            )
            actor, norm, scale = policies[tick.model]
            # Every origin gets an exact replay; wrong seeds on a fixed stride are a falsification check.
            offsets = (0, -1, 1) if tick.Index % 13 == 0 else (0,)
            for offset in offsets:
                generator.manual_seed(first_seed + tick.Index + offset)
                speed = predict_speed(
                    actor, observation, norm, scale, deterministic=False, generator=generator
                )
                error = abs(speed - tick.proposed)
                if offset == 0:
                    errors[tick.model].append(error)
                else:
                    shifted_errors[tick.model, offset].append(error)
    for name, result in artifacts.items():
        result.update(
            frames=len(errors[name]),
            correct_max_abs_error_deg_s=float(max(errors[name])),
            adjacent_seed_stride=13,
            adjacent_seed_samples_per_offset=len(shifted_errors[name, 1]),
            previous_seed_median_abs_error_deg_s=float(np.median(shifted_errors[name, -1])),
            next_seed_median_abs_error_deg_s=float(np.median(shifted_errors[name, 1])),
        )
        assert result["correct_max_abs_error_deg_s"] < 1e-5
    return artifacts


def nearest(stamps, query):
    right = np.clip(np.searchsorted(stamps, query), 1, len(stamps) - 1)
    return np.where(abs(stamps[right] - query) < abs(stamps[right - 1] - query), right, right - 1)


def contrast(values, selected, positive):
    return float(values[selected & positive].mean() - values[selected & ~positive].mean())


def summarize(ticks, positions, commands, raw, z, allowed):
    end = ticks.end.to_numpy()
    segment = ticks.segment.to_numpy()
    unique, groups = np.unique(segment, return_inverse=True)
    f = raw[raw.valid]
    ft, arrival = f.ts.to_numpy(), f.arrival.to_numpy()
    left, right = f.left.to_numpy(), f.right.to_numpy()
    qt, q = positions.rx.to_numpy(), positions.q.to_numpy()
    st, submitted = commands.end.to_numpy(), commands.q.to_numpy()
    si = np.searchsorted(st, end)
    assert np.array_equal(st[si], end)
    end_of_segment = np.r_[unique[1:], min(ft[-1], qt[-1], end[-1])]
    eligible = allowed & (ticks.anchor.to_numpy() >= segment + 400 * MS)
    eligible &= end + max(HORIZONS) * MS < end_of_segment[groups]
    pos = z > 0
    previous_force = np.searchsorted(arrival, ticks.anchor.to_numpy() - 20 * MS, side="right") - 1
    assert (previous_force[eligible] >= 0).all()
    previous_angle = nearest(qt, ticks.rx.to_numpy() - 20 * MS)
    dl_pre = ticks.left.to_numpy() - left[previous_force]
    dr_pre = ticks.right.to_numpy() - right[previous_force]
    dq_pre = ticks.q_measured.to_numpy() * ticks.sign.to_numpy() - q[previous_angle]
    du = (ticks.q_sent.to_numpy() - ticks.q_prev.to_numpy()) * ticks.sign.to_numpy()
    future_idx = np.minimum(np.arange(len(ticks)) + FUTURE_PLACEBO_TICKS, len(ticks) - 1)
    placebo = future_idx == np.arange(len(ticks)) + FUTURE_PLACEBO_TICKS
    placebo &= (segment == segment[future_idx]) & allowed[future_idx]
    future_pos = pos[future_idx]
    output = {
        "eligible": int(eligible.sum()),
        "positive_draws": int((eligible & pos).sum()),
        "negative_draws": int((eligible & ~pos).sum()),
        "target_segments": int(len(np.unique(segment[eligible]))),
        "submitted_delta_contrast_deg": contrast(du, eligible, pos),
        "mean_submitted_delta_positive_draw_deg": float(du[eligible & pos].mean()),
        "mean_submitted_delta_negative_draw_deg": float(du[eligible & ~pos].mean()),
        "actual_close_fraction_positive_draw": float((du[eligible & pos] > 0).mean()),
        "actual_close_fraction_negative_draw": float((du[eligible & ~pos] > 0).mean()),
        "negative_control_pre20ms": {
            "left_N": contrast(dl_pre, eligible, pos),
            "right_N": contrast(dr_pre, eligible, pos),
            "angle_deg": contrast(dq_pre, eligible, pos),
        },
        "future_draw_vs_current_submitted_delta_deg": contrast(du, eligible & placebo, future_pos),
        "placebo_count": int((eligible & placebo).sum()),
        "horizons": {},
    }
    for h in HORIZONS:
        target = end + h * MS
        fi, qi = nearest(ft, target), nearest(qt, target)
        f_offset, q_offset = (ft[fi] - target) / MS, (qt[qi] - target) / MS
        valid = eligible & (abs(f_offset) <= 2.6) & (abs(q_offset) <= 10.01)
        labels = {
            "left_N": left[fi] - ticks.left.to_numpy(),
            "right_N": right[fi] - ticks.right.to_numpy(),
            "angle_deg": q[qi] - ticks.q_measured.to_numpy() * ticks.sign.to_numpy(),
        }
        subsequent = np.searchsorted(st, ft[fi], side="right") - 1
        by_segment = []
        for sid in np.flatnonzero(np.bincount(groups[valid], minlength=len(unique)) >= 50):
            mask = valid & (groups == sid)
            by_segment.append(
                dict(
                    start_ns=int(unique[sid]),
                    n=int(mask.sum()),
                    target_N=float(ticks.target.to_numpy()[mask][0]),
                    **{name: contrast(y, mask, pos) for name, y in labels.items()},
                )
            )
        output["horizons"][h] = {
            "n": int(valid.sum()),
            "positive": int((valid & pos).sum()),
            "negative": int((valid & ~pos).sum()),
            "measured_change_contrast": {name: contrast(y, valid, pos) for name, y in labels.items()},
            "tail_draw_contrast": {
                name: contrast(y, valid & (abs(z) > 1), pos) for name, y in labels.items()
            },
            "future_draw_placebo": {
                name: contrast(y, valid & placebo, future_pos) for name, y in labels.items()
            },
            "future_draw_placebo_count": int((valid & placebo).sum()),
            "force_time_offset_ms_p05_p50_p95": np.quantile(f_offset[valid], [0.05, 0.5, 0.95]).tolist(),
            "angle_time_offset_ms_p05_p50_p95": np.quantile(q_offset[valid], [0.05, 0.5, 0.95]).tolist(),
            "later_commands_before_force_label": {
                str(k): v for k, v in sorted(Counter((subsequent - si)[valid]).items())
            },
            "cumulative_later_command_contrast_deg": contrast(
                submitted[subsequent] - submitted[si], valid, pos
            ),
            "positive_segments": {name: sum(r[name] > 0 for r in by_segment) for name in labels},
            "segments": by_segment,
        }
        if h == 20:
            next_start = np.r_[commands.start.to_numpy(), np.iinfo(np.int64).max][si + 1]
            isolated = valid & (np.maximum(ft[fi], qt[qi]) < next_start)
            output["horizons"][h]["both_labels_before_next_gripper_send_start"] = {
                "n": int(isolated.sum()),
                "positive": int((isolated & pos).sum()),
                "negative": int((isolated & ~pos).sum()),
                "submitted_delta_contrast_deg": contrast(du, isolated, pos),
                "measured_change_contrast": {name: contrast(y, isolated, pos) for name, y in labels.items()},
                "median_force_time_offset_ms": float(np.median(f_offset[isolated])),
                "median_angle_time_offset_ms": float(np.median(q_offset[isolated])),
            }
    return output


def main():
    torch.set_num_threads(1)
    manifest = json.loads((RUN / "stream/manifest.json").read_bytes())
    prior_manifest = json.loads(PRIOR.read_bytes())
    prior = prior_manifest["metadata"]["rl_final"]["rl"]["saved"]
    current = manifest["metadata"]["rl_final"]["rl"]["saved"]
    settings = manifest["metadata"]["rl_config"]["sac"]
    count = prior["progress"]["exploration_actions"]
    first_seed = settings["seed"] + count
    ticks, positions, commands, raw = load_data(manifest)
    assert count + len(ticks) == current["progress"]["exploration_actions"]
    generator = torch.Generator(device="cpu")
    draws = np.array(
        [torch.randn(1, generator=generator.manual_seed(first_seed + i)).item() for i in range(len(ticks))]
    )
    bc = manifest["metadata"]["rl_checkpoint"]["bc"] + ":explore"
    sac = f"sac:{prior['updates']}"
    actors = actor_audit(
        ticks, raw, first_seed, settings, {bc: RUN / "rl/bc.pt", sac: RUN / "rl/resumed_actor.pt"}
    )
    actual_speed = (ticks.q_sent - ticks.q_prev) * ticks.sign / ticks.dt
    with ZipFile(SOURCE_ARCHIVE) as archive:
        source_hashes = {
            name: hashlib.sha256(archive.read(name)).hexdigest()
            for name in ("src/lerobot/force_rl/online.py", "src/lerobot/force_rl/model.py")
        }
    result = {
        "schema": "b601_stage9a_one_bottle_random_innovation_v1",
        "source_run_uid": manifest["metadata"]["rl_final"]["run_uid"],
        "source_stream": str((RUN / "stream").relative_to(ROOT)),
        "prior_manifest": str(PRIOR.relative_to(ROOT)),
        "source_files": {k: manifest["files"][k] for k in ("control.jsonl", "raw_force.jsonl")},
        "archived_reference_implementation": str(SOURCE_ARCHIVE.relative_to(ROOT)),
        "archived_reference_member_sha256": source_hashes,
        "torch_version": str(torch.__version__),
        "seed": settings["seed"],
        "exploration_count_before": count,
        "exploration_count_after": current["progress"]["exploration_actions"],
        "stochastic_submissions": len(ticks),
        "behavior_models": {k: int(v) for k, v in ticks.model.value_counts().items()},
        "audited_actors": actors,
        "source_tick_range": [int(ticks.tick.min()), int(ticks.tick.max())],
        "limited_submissions": int(ticks.limited.sum()),
        "submitted_speed_reconstruction_max_abs_deg_s": float((actual_speed - ticks.speed).abs().max()),
        "proposed_minus_submitted_speed_max_abs_deg_s": float((ticks.proposed - ticks.speed).abs().max()),
        "origin_and_assignment": (
            "Each submitted, in-contact critic_warmup/train action. CPU Gaussian generator is reset with "
            "SAC seed plus cumulative successful exploration submissions. Group by the sign of its first draw. "
            "Each contrast subtracts the negative-draw group mean from the positive-draw group mean. The draw "
            "perturbs the active policy's output in the closing or opening direction. The group means and closing "
            "fractions describe the actual commands. The two listed retained actors are replayed end to end. "
            "Draw order for the remaining versions follows the archived counter and algorithm."
        ),
        "outcome_and_guard": (
            "Each change uses the left/right force or measured angle consumed at the focal decision as baseline. "
            "Label times are relative to the successful gripper receipt end. Nearest valid X518 response within "
            "2.6 ms and encoder host reception within 10.01 ms. Omit first 400 ms and final 200 ms of each target "
            "segment, using the final successful exploration as the last segment endpoint. Both measurement clocks "
            "are host-side and the hardware ACK is unknown. Actual later commands accumulate. In-session total "
            "response to an innovation under the running controller includes accumulated feedback."
        ),
        "falsification_and_scope": (
            "Pre-action 20 ms force/angle change and the sign of a draw 25 exploration ticks later within the same "
            "target segment serve as placebos. Adjacent incorrect seeds are checked against the retained actors. "
            "Segments with at least 50 eligible rows have descriptive results. Overlapping windows and repeated "
            "target segments come from one supported-bottle physical run. Individual-action predictions, effects "
            "with fixed subsequent actions and intervals across independent regrasp trials require further evidence."
        ),
        "all": summarize(ticks, positions, commands, raw, draws, np.ones(len(ticks), dtype=bool)),
        "exact_actor_subset": summarize(
            ticks, positions, commands, raw, draws, ticks.model.isin(actors).to_numpy()
        ),
        "bc_exploration_only": summarize(
            ticks, positions, commands, raw, draws, ticks.model.eq(bc).to_numpy()
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"{len(ticks)} stochastic submissions, {sum(x['frames'] for x in actors.values())} exact actor replays: {OUT}"
    )


if __name__ == "__main__":
    main()
