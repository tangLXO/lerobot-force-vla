"""Fit/evaluate P0–P2 on independently registered, held-action probe blocks; CPU only."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lerobot.force_student.contact_response import (
    HORIZONS_MS,
    MS,
    OUTPUTS,
    ContactResponse,
    Samples,
    encode_history,
)

SCHEMA = "b601.response.probes/1"
SIDES = ["force_left_N", "force_right_N"]
MATCH = ("left_N", "right_N", "measured_close_deg", "trend_left_N_s", "trend_right_N_s", "lead_deg")
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "outputs/b601_stage9a/protocol.json"


@dataclass
class ProbeTrial:
    """One independent grasp's raw events and complete ordered control ledger, including failures."""

    ticks: pd.DataFrame
    force: Samples
    position: Samples
    commands: Samples
    boundary: np.ndarray
    history_boundary: np.ndarray
    safe: np.ndarray
    reference: np.ndarray

    @classmethod
    def read(cls, ticks, raw, *, max_gap_ms):
        t = ticks.sort_values("decision_anchor_ns").reset_index(drop=True)
        if not len(t) or t.tick_id.duplicated().any() or not t.decision_anchor_ns.is_unique:
            raise ValueError("Missing or duplicate control origins")
        if (
            t.physical_context.isna().any()
            or not t.close_sign.isin([-1, 1]).all()
            or t.close_sign.nunique() != 1
        ):
            raise ValueError("Each trial requires a physical boundary and a declared closing direction")
        flag_fields = ("submission_complete", "feedback_valid", "safety_override", "contact", "force_valid")
        if any(not pd.api.types.is_bool_dtype(t[k]) or t[k].isna().any() for k in flag_fields):
            raise ValueError("Unknown control validity, receipt or Safety flag")
        if not pd.api.types.is_bool_dtype(raw.is_valid) or raw.is_valid.isna().any():
            raise ValueError("Unknown tactile validity")
        sign = t.close_sign.iat[0]
        r = raw.loc[raw.is_valid & np.isfinite(raw[SIDES]).all(axis=1)].sort_values(
            ["timestamp_ns", "sequence"]
        )
        if raw.sequence.duplicated().any():
            raise ValueError("Duplicate native sequence within a grasp")
        force = Samples(
            r.timestamp_ns.to_numpy("i8"), r.arrival_timestamp_ns.to_numpy("i8"), r[SIDES].to_numpy(float)
        )
        q = t.loc[t.feedback_valid & t.q_measured_deg.notna()]
        identity = ["physical_context", "grip_rx_seq"]
        if (
            q[["grip_rx_ns", "grip_rx_seq"]].isna().any().any()
            or (q.groupby(identity)[["grip_rx_ns", "q_measured_deg"]].nunique() > 1).any().any()
        ):
            raise ValueError("A repeated position packet has inconsistent clock or angle")
        q = q.drop_duplicates(identity)
        q = q.sort_values(["grip_rx_ns", "decision_anchor_ns"])
        position = Samples(
            q.grip_rx_ns.to_numpy("i8"),
            q.decision_anchor_ns.to_numpy("i8"),
            sign * q[["q_measured_deg"]].to_numpy(float),
        )
        sent = t.send_status.eq("submitted") & t.submission_complete
        u = t[sent]
        if (
            u[["grip_send_start_ns", "grip_send_end_ns"]].isna().any().any()
            or (u.grip_send_start_ns < u.decision_anchor_ns).any()
            or (u.grip_send_end_ns < u.grip_send_start_ns).any()
            or (u.grip_send_end_ns <= u.decision_anchor_ns).any()
        ):
            raise ValueError("Successful action needs a receipt after the decision")
        if not u.grip_send_end_ns.is_monotonic_increasing or u.grip_send_end_ns.duplicated().any():
            raise ValueError("Invalid order of successful gripper receipts")
        next_decision = t.decision_anchor_ns.shift(-1).loc[u.index]
        if (u.grip_send_end_ns >= next_decision).any():
            raise ValueError("Earlier gripper submission was still in flight at the next decision")
        writes = u.grip_send_end_ns.to_numpy("i8")
        commands = Samples(writes, writes, sign * u[["q_sent_deg"]].to_numpy(float))
        safe = sent & ~t.safety_override & t.clip_flags.fillna("").eq("")
        boundary = (
            (
                t.tick_id.diff().ne(1)
                | t.decision_anchor_ns.diff().gt(max_gap_ms * MS)
                | t.physical_context.ne(t.physical_context.shift())
                | ~safe.shift(fill_value=False)
            )
            .to_numpy()
            .cumsum()
        )
        history_boundary = boundary.copy()
        if "history_context" in t:
            if t.history_context.isna().any():
                raise ValueError("Missing history context")
            history_boundary += t.history_context.ne(t.history_context.shift()).to_numpy().cumsum()
        return cls(
            t,
            force,
            position,
            commands,
            boundary,
            history_boundary,
            safe.to_numpy(),
            sign * t.q_sent_deg.to_numpy(float),
        )

    def probe(self, spec, config):
        anchors = self.ticks.decision_anchor_ns.to_numpy("i8")
        rows = np.flatnonzero(self.ticks.tick_id.to_numpy() == spec["tick_id"])
        if len(rows) != 1:
            raise ValueError("Registered probe has no matching decision")
        i = int(rows[0])
        decision = int(anchors[i])
        if type(spec["known_at_ns"]) is not int or not 0 <= spec["known_at_ns"] <= decision:
            raise ValueError("Candidate was not registered before the decision")
        hold_until = spec["hold_until_ns"]
        delta = float(spec["candidate_delta_deg"])
        if type(hold_until) is not int or hold_until <= decision or not np.isfinite(delta):
            raise ValueError("Invalid predeclared held action")
        start = int(anchors[np.searchsorted(self.history_boundary, self.history_boundary[i])])
        h = encode_history(
            self.force,
            self.position,
            self.commands,
            decision_ns=decision,
            start_ns=start,
            max_age_ms=tuple(config["current_max_age_ms"]),
        )
        minimum = float(spec["minimum_distinct_command_deg"])
        tolerance = config["receipt_tolerance_deg"]
        if not np.isfinite(minimum) or minimum <= 2 * tolerance:
            raise ValueError("Distinct command threshold must exceed the wire comparison tolerance")
        executed = self.reference[i] - h.reference_deg
        resolved = (
            abs(executed) <= tolerance
            if delta == 0
            else np.sign(delta) == np.sign(executed) and min(abs(delta), abs(executed)) >= minimum
        )
        labels = np.full((len(HORIZONS_MS), len(OUTPUTS)), np.nan)
        details = []
        for k, horizon in enumerate(HORIZONS_MS):
            target = decision + horizon * MS
            fi, qi = self.force.nearest(target), self.position.nearest(target)
            record = {"horizon_ms": horizon}
            if fi is None or qi is None:
                details.append({**record, "status": "missing_source"})
                continue
            ft, qt = int(self.force.source_ns[fi]), int(self.position.source_ns[qi])
            record.update(
                force_source_ns=ft,
                position_source_ns=qt,
                force_arrival_ns=int(self.force.available_ns[fi]),
                position_observed_ns=int(self.position.available_ns[qi]),
                force_offset_ms=(ft - target) / MS,
                position_offset_ms=(qt - target) / MS,
            )
            finish = max(target, ft, qt)
            # Require complete logged coverage of both labels, including an observation at/after the end.
            end = int(
                anchors.searchsorted(max(finish, self.position.available_ns[qi], self.force.available_ns[fi]))
            )
            if finish > hold_until or end >= len(anchors):
                reason = "outside_registered_hold_or_recording"
            elif not (self.ticks.contact.iat[i] and self.ticks.force_valid.iat[i]):
                reason = "no_confirmed_contact_at_origin"
            elif any(
                start <= finish and stop >= decision
                for start, stop in spec["external_intervention_intervals_ns"]
            ):
                reason = "independently_marked_external_intervention"
            elif self.boundary[end] != self.boundary[i]:
                reason = "gap_or_physical_boundary"
            elif not self.safe[i]:
                reason = "initial_submission_failed_or_modified"
            elif not resolved:
                reason = "unresolved_submitted_direction"
            elif not (
                min(ft, qt) > self.ticks.grip_send_end_ns.iat[i]
                and abs(ft - target) <= config["force_label_tolerance_ms"] * MS
                and abs(qt - target) <= config["position_label_tolerance_ms"] * MS
            ):
                reason = "no_fresh_postwrite_label_within_tolerance"
            else:
                # The next decision alone cannot affect already measured outcomes. An in-flight write can.
                stop = int(anchors.searchsorted(finish, side="right"))
                block = self.ticks.iloc[i:stop]
                started = block.grip_send_start_ns.fillna(block.decision_anchor_ns).to_numpy() <= finish
                same = (
                    np.abs(self.reference[i:stop] - (h.reference_deg + delta))
                    <= config["receipt_tolerance_deg"]
                )
                if not self.safe[i:stop].all() or not same[started].all():
                    reason = "hold_changed_or_unconfirmed"
                else:
                    labels[k] = np.r_[self.force.value[fi], self.position.value[qi]] - h.baseline
                    reason = "valid"
            details.append({**record, "status": reason})
        return h, delta, labels, details


def read_manifest(path, config, *, allowed_splits=("train", "dev")):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["schema"] != SCHEMA:
        raise ValueError("Unsupported probe manifest")
    trials = manifest["trials"]
    if len({t["run_uid"] for t in trials}) != len(trials):
        raise ValueError("An independent grasp appears more than once")
    tolerances = np.array([manifest["match_max_span"][key] for key in MATCH], dtype=float)
    if not np.isfinite(tolerances).all() or (tolerances <= 0).any():
        raise ValueError("Set positive matching spans from independent calibration")
    sessions, episode_ids = {}, set()
    samples, audit = [], []
    for meta in trials:
        uid, split, session = meta["run_uid"], meta["split"], meta["session_id"]
        if (
            not uid
            or not session
            or split not in allowed_splits
            or sessions.setdefault(session, split) != split
        ):
            raise ValueError("Use whole, disjoint train/dev sessions; sealed data are ineligible")
        if meta.get("unavailable_reason"):
            for b in meta.get("probes") or [{}]:
                audit.append(
                    {
                        "run_uid": uid,
                        "session_id": session,
                        "split": split,
                        "condition_id": meta["condition_id"],
                        "tick_id": b.get("tick_id"),
                        "match_group": b.get("match_group"),
                        "candidate_delta_deg": b.get("candidate_delta_deg"),
                        "horizon_ms": None,
                        "status": "unavailable_trial",
                        "reason": meta["unavailable_reason"],
                    }
                )
            continue
        frames = []
        for key in ("ticks", "native_force"):
            table = pd.read_parquet(path.parent / meta[key], filters=[("run_uid", "=", uid)])
            if not len(table):
                raise ValueError(f"No {key} records for {uid}")
            frames.append(table)
        native_ids = frames[1].episode_uid.unique()
        if (
            len(native_ids) != 1
            or pd.isna(native_ids[0])
            or native_ids[0] != meta["episode_uid"]
            or native_ids[0] in episode_ids
        ):
            raise ValueError("Missing or duplicated independent acquisition identity")
        episode_ids.add(native_ids[0])
        trial = ProbeTrial.read(*frames, max_gap_ms=config["max_control_gap_ms"])
        if len({b["tick_id"] for b in meta["probes"]}) != len(meta["probes"]):
            raise ValueError("Duplicate candidate for a physical decision")
        for b in meta["probes"]:
            key = {
                "run_uid": uid,
                "session_id": session,
                "split": split,
                "tick_id": b["tick_id"],
                "condition_id": meta["condition_id"],
                "match_group": b["match_group"],
                "candidate_delta_deg": b["candidate_delta_deg"],
            }
            if not key["condition_id"] or not key["match_group"]:
                raise ValueError("Each probe needs its calibration condition and predeclared match group")
            try:
                spans = meta["external_intervention_intervals_ns"]
                if any(type(a) is not int or type(z) is not int or a > z for a, z in spans):
                    raise ValueError("Invalid independently marked external intervention interval")
                h, delta, y, detail = trial.probe(
                    {
                        **b,
                        "minimum_distinct_command_deg": meta["minimum_distinct_command_deg"],
                        "external_intervention_intervals_ns": spans,
                    },
                    config,
                )
            except ValueError as exc:
                if not str(exc).startswith("Missing or stale current"):
                    raise
                audit.extend({**key, "horizon_ms": ms, "status": str(exc)} for ms in HORIZONS_MS)
                continue
            samples.append((key, h, delta, y))
            audit.extend({**key, **item} for item in detail)
    # Eligibility uses only pre-action data. Do not screen on a large realized displacement or force change.
    if not samples:
        return samples, audit
    for _, group in pd.DataFrame([s[0] for s in samples]).groupby(["split", "condition_id", "match_group"]):
        states = []
        for i in group.index:
            h = samples[i][1]
            states.append(np.r_[h.baseline, h.force_trend_n_s, h.state[2]])
        if not np.isfinite(states).all() or (np.ptp(states, axis=0) > tolerances).any():
            rejected = {(samples[i][0]["run_uid"], samples[i][0]["tick_id"]) for i in group.index}
            for i in group.index:
                samples[i][3][:] = np.nan
            for row in audit:
                if (row["run_uid"], row["tick_id"]) in rejected and row["status"] == "valid":
                    row["status"] = "unmatched_initial_state"
    return samples, audit


def comparison_coverage(audit):
    table = pd.DataFrame(audit)
    if table.empty:
        return table
    groups = ["split", "condition_id", "match_group", "horizon_ms"]
    table["comparison_status"] = table["status"]
    valid = table.status.eq("valid")
    full = table[valid].groupby(groups).candidate_delta_deg.transform(lambda x: set(np.sign(x)) == {-1, 0, 1})
    table.loc[valid, "comparison_status"] = np.where(
        full.astype(bool), "matched_for_comparison", "missing_direction_in_group"
    )
    return table


def local_design(state, trend, delta):
    return torch.column_stack(
        (torch.ones_like(delta), state[:, :3], state[:, 6], trend, delta, state[:, :2] * delta[:, None])
    ).double()


def fit_comparators(samples, config, output, provenance):
    """Same origins, train-only label scales and equal-grasp weighting for both learned heads."""
    if not samples:
        raise ValueError("No registered independent probe data")
    keys = pd.DataFrame([s[0] for s in samples])
    bins, state, delta, y = [
        torch.from_numpy(np.asarray(a, dtype="f4"))
        for a in (
            [s[1].bins for s in samples],
            [s[1].state for s in samples],
            [s[2] for s in samples],
            [s[3] for s in samples],
        )
    ]
    mask = torch.isfinite(y).all(2)
    train = torch.from_numpy(keys.split.eq("train").to_numpy())
    dev = ~train
    selected = []
    for k in range(len(HORIZONS_MS)):
        # Matched triplets may span independent trials, but never cross a split or a response horizon.
        supported = {}
        for side, keep in (("train", train), ("dev", dev)):
            g = keys.loc[(keep & mask[:, k]).numpy()]
            matched = g.groupby(["condition_id", "match_group"]).candidate_delta_deg.transform(
                lambda x: set(np.sign(x)) == {-1, 0, 1}
            )
            supported[side] = g.index[matched.astype(bool)].to_numpy()
        if len(supported["train"]):
            selected.append(k)
            mask[:, k] = False
            mask[np.r_[supported["train"], supported["dev"]], k] = True
        else:
            mask[:, k] = False
    evaluated = [k for k in selected if (dev & mask[:, k]).any()]
    if not evaluated:
        raise ValueError("No common identifiable horizon with matched open, close and hold in train and dev")
    scale = torch.ones((len(HORIZONS_MS), len(OUTPUTS)))
    weights = torch.zeros_like(mask, dtype=torch.float32)
    for k in selected:
        rows = keys[train.numpy() & mask[:, k].numpy()]
        weights[rows.index, k] = torch.tensor(
            (1 / rows.groupby("run_uid").run_uid.transform("size")).to_numpy(), dtype=torch.float32
        )
        weights[:, k] /= weights[:, k].sum()
        target = y[rows.index, k]
        scale[k] = ((target**2 * weights[rows.index, k, None]).sum(0)).sqrt().clamp(min=1e-4)
    scores, predictions, contrasts = [], [], []
    trend = torch.tensor(np.stack([s[1].force_trend_n_s for s in samples]), dtype=torch.float64)
    for name in ("P0", "trend", "local_action", "P1", "P2"):
        predicted = torch.zeros_like(y)
        coeffs = {}
        if name == "trend":
            for k, ms in enumerate(HORIZONS_MS):
                predicted[:, k, :2] = trend * (ms / 1000 + state[:, 3:4])
        elif name == "local_action":
            # Per-horizon linear response with fixed regularization and no learned latent.
            # Intercept, measured initial load/trend, command lead, step and load-by-step interaction.
            x = local_design(state, trend, delta)
            penalty = torch.eye(x.shape[1], dtype=x.dtype) * config["local_ridge_penalty"]
            penalty[0, 0] = 0
            for k in selected:
                ix = train & mask[:, k]
                w = weights[ix, k, None].double()
                coef = torch.linalg.solve(x[ix].T @ (x[ix] * w) + penalty, x[ix].T @ (y[ix, k].double() * w))
                coeffs[k] = coef
                predicted[:, k] = (x @ coef).float()
        elif name in ("P1", "P2"):
            torch.manual_seed(config["seed"])
            model = ContactResponse(action_conditioned=name == "P2")
            opt = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
            ix = train & mask.any(1)
            for _ in range(config["updates"]):
                output_scaled = model(bins[ix], state[ix], delta[ix]) / scale
                errors = torch.nn.functional.smooth_l1_loss(
                    output_scaled, y[ix].nan_to_num() / scale, reduction="none"
                )
                loss = (errors.mean(2) * weights[ix]).sum() / len(selected)
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.eval()
            with torch.inference_mode():
                predicted = model(bins, state, delta)
            torch.save(
                {
                    "schema": SCHEMA,
                    "model": model.state_dict(),
                    "action_conditioned": name == "P2",
                    "trained_horizons_ms": [HORIZONS_MS[k] for k in selected],
                    "evaluated_horizons_ms": [HORIZONS_MS[k] for k in evaluated],
                    "outputs": OUTPUTS,
                    "config": config,
                    "output_scale": scale,
                    **provenance,
                },
                output / f"{name}.pt",
            )
        for k in selected:
            eligible = keys.loc[(dev & mask[:, k]).numpy()]
            for uid, group in eligible.groupby("run_uid"):
                estimates, truth = predicted[group.index, k], y[group.index, k]
                for c, field in enumerate(OUTPUTS):
                    threshold = config["direction_deadbands"][c]
                    moving = truth[:, c].abs() > threshold
                    direction = torch.where(estimates[:, c].abs() > threshold, estimates[:, c].sign(), 0)
                    hits = direction[moving] == truth[moving, c].sign()
                    scores.append(
                        {
                            "model": name,
                            "dev_run_uid": uid,
                            "horizon_ms": HORIZONS_MS[k],
                            "output": field,
                            "n": len(group),
                            "mae": float((estimates[:, c] - truth[:, c]).abs().mean()),
                            "resolvable_changes": int(moving.sum()),
                            "direction_correct": int(hits.sum()),
                        }
                    )
                for j, row in enumerate(group.to_dict("records")):
                    predictions.append(
                        {
                            **row,
                            "model": name,
                            "horizon_ms": HORIZONS_MS[k],
                            **{f"truth_{c}": float(truth[j, idx]) for idx, c in enumerate(OUTPUTS)},
                            **{f"pred_{c}": float(estimates[j, idx]) for idx, c in enumerate(OUTPUTS)},
                        }
                    )
            # Compare alternatives on identical pre-action histories. Only realized outcomes come from different probes.
            for (condition, match), g in eligible.groupby(["condition_id", "match_group"]):
                ids = g.index.to_numpy()
                actual = pd.DataFrame(y[ids, k].numpy(), columns=OUTPUTS).assign(
                    uid=g.run_uid.to_numpy(), delta=g.candidate_delta_deg.to_numpy()
                )
                by_trial = actual.groupby(["delta", "uid"])[list(OUTPUTS)].mean()
                observed = by_trial.groupby(level="delta").mean()
                for d in observed.index.difference([0.0]):
                    alternative = torch.full((len(ids),), float(d))
                    zero = torch.zeros_like(alternative)
                    with torch.inference_mode():
                        if name == "P2":
                            z = model.encode(bins[ids])
                            diff = (
                                model.from_context(z, state[ids], alternative)[:, k]
                                - model.from_context(z, state[ids], zero)[:, k]
                            )
                        elif name == "local_action":
                            diff = (
                                local_design(state[ids], trend[ids], alternative)
                                - local_design(state[ids], trend[ids], zero)
                            ) @ coeffs[k]
                        else:
                            diff = torch.zeros((len(ids), 3))
                    estimate = (
                        pd.DataFrame(diff.numpy(), columns=OUTPUTS)
                        .groupby(g.run_uid.to_numpy())
                        .mean()
                        .mean()
                    )
                    change = observed.loc[d] - observed.loc[0.0]
                    for c, threshold in zip(OUTPUTS, config["direction_deadbands"], strict=True):
                        contrasts.append(
                            {
                                "model": name,
                                "condition_id": condition,
                                "match_group": match,
                                "horizon_ms": HORIZONS_MS[k],
                                "candidate_vs_hold_deg": d,
                                "output": c,
                                "observed_difference": change[c],
                                "predicted_same_history_difference": estimate[c],
                                "action_grasps": len(by_trial.loc[d]),
                                "hold_grasps": len(by_trial.loc[0.0]),
                                "resolvable": abs(change[c]) > threshold,
                                "direction_correct": bool(
                                    abs(estimate[c]) > threshold
                                    and np.sign(estimate[c]) == np.sign(change[c])
                                )
                                if abs(change[c]) > threshold
                                else None,
                            }
                        )
    pd.DataFrame(scores).to_csv(output / "per_grasp_mae.csv", index=False)
    pd.DataFrame(predictions).to_csv(output / "matched_predictions.csv", index=False)
    pd.DataFrame(contrasts).to_csv(output / "action_vs_hold.csv", index=False)
    return [HORIZONS_MS[k] for k in evaluated]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))["response"]
    if tuple(config["horizons_ms"]) != HORIZONS_MS:
        raise ValueError("Configured horizons differ from the response checkpoint schema")
    samples, audit = read_manifest(args.manifest, config)
    args.output.mkdir(parents=True, exist_ok=False)
    comparison_coverage(audit).to_csv(args.output / "origin_audit.csv", index=False)
    print(dict(Counter(row["status"] for row in audit)))
    if not args.audit_only:
        trials = json.loads(args.manifest.read_text(encoding="utf-8"))["trials"]
        sources = {m[k] for m in trials if not m.get("unavailable_reason") for k in ("ticks", "native_force")}

        def file_hash(name):
            with (args.manifest.parent / name).open("rb") as f:
                return hashlib.file_digest(f, "sha256").hexdigest()

        provenance = {
            "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            "source_sha256": {name: file_hash(name) for name in sorted(sources)},
            "train_uids": sorted({s[0]["run_uid"] for s in samples if s[0]["split"] == "train"}),
        }
        print("Usable horizons (ms)", fit_comparators(samples, config, args.output, provenance))


if __name__ == "__main__":
    main()
