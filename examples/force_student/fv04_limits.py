"""Read-only recovery diagnosis of the second supported attempt, with no hardware IO or new traces."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import ROOT, revision, save_json
from fv04_cross_recording import candidates
from fv04_observed import audit, read
from fv04_transfer import events

from lerobot.force_student.fv04 import features
from lerobot.force_student.fv04_online import History
from lerobot.force_student.pilot_data import sha256_file
from lerobot.robots.rebot_b601_follower.control_protocol import B601JointCommandProfile, encode_position


def replay_inputs(rows, raw):
    hist = History()
    data = []
    for row in rows:
        if "fv04" not in row:
            continue
        hist.observe(row)
        if row.get("student_prediction") and row["send_status"] == "submitted":
            t = row["decision_anchor_ns"]
            prefix = [x for x in raw if t - 200_000_000 < x[1] <= t and x[2] <= t]
            data.append(features(hist.batch(row, prefix))[0])
        if row["phase"] != "FAULT":
            hist.commit(row)
    return np.stack(data)


def limits(root, out, local):
    torch.set_num_threads(1)
    d = root / "field/20261215-bottle-body-02"
    e = read(d / "physical-01/execution.json")
    verified = audit(root, d)
    if {k: v for k, v in verified.items() if k != "audit"} != {
        k: v for k, v in read(d / "audited.json").items() if k != "audit"
    }:
        raise ValueError("Cannot reproduce accepted submissions")
    rows, raw, m = events(d / "physical-01/trace")
    score = e["score"]
    zero = score["primary"]["start_ns"]
    end = score["primary"]["end_ns"]
    v = pd.DataFrame(rows)
    x = pd.DataFrame(raw, columns=["seq", "source", "arrival", "left", "right"])
    x["t"] = (x.source - zero) * 1e-9
    x["f"] = (x.left + x.right) * 0.5
    a = v[v.gripper_action_source.eq("student") & v.send_status.eq("submitted")].copy()
    a["t"] = (a.decision_anchor_ns - zero) * 1e-9
    a["sent"] = a.q_sent_deg - a.q_prev_sent_deg
    cfg = e["controller"]["safety"]
    if (
        not cfg["max_open_speed_deg_s"] == cfg["max_close_speed_deg_s"] == 8.0
        or cfg["max_relative_target_deg"] != 1
        or not a.close_sign.eq(1).all()
        or cfg["acceleration_limit_deg_s2"] is not None
        or len(a) != 148
        or (x.seq.diff().dropna() != 1).any()
    ):
        raise ValueError("Unexpected release or envelope")
    speed = a.q_prev_sent_deg + 8 * a.dt_control_s
    lead = a.q_measured_deg + 1
    lower = np.maximum(a.q_prev_sent_deg - 8 * a.dt_control_s, a.q_measured_deg - 1)
    upper = np.minimum(speed, lead)
    approved = np.clip(a.q_candidate_deg, lower, upper)
    np.testing.assert_array_equal(a.q_after_safety_deg, approved)
    station = m["metadata"]["config"]["b601"]
    (profile,) = station["control"]["profiles"]
    (joint,) = station["joint_specs"]
    encoder = B601JointCommandProfile(**profile)
    signature = e["shutdown"]["fault_disposition"]["per_joint_results"][0]["feedback"]["rx_context"][
        "session_signature"
    ]
    mapping = tuple(v for name, k, v in sorted(signature[4]) if name == "gripper" and k in (21, 22, 23))
    if encoder.mode != "force_pos" or joint["name"] != "gripper" or len(mapping) != 3:
        raise ValueError("Unexpected numerical encoding")

    def represent(values):
        # Pure arithmetic only. Preserve wire quantization towards the interior of a relative limit.
        return pd.Series(
            [
                encode_position(joint["motor_id"], q, s, encoder, mapping).wire_position_deg
                for q, s in zip(values, a.q_measured_deg, strict=True)
            ],
            index=a.index,
        )

    predicted_wire = represent(approved)
    np.testing.assert_array_equal(predicted_wire, a.q_sent_deg)
    wire_ceiling = represent(upper) - a.q_prev_sent_deg
    a["upper_delta"] = upper - a.q_prev_sent_deg
    a["lower_delta"] = lower - a.q_prev_sent_deg
    a["upper_hit"] = a.q_after_safety_deg.eq(upper)
    a["hit"] = np.select(
        [a.upper_hit & (speed <= lead), a.upper_hit, a.q_after_safety_deg.eq(lower)],
        ["closing_speed", "relative", "opening_speed"],
        default="proposal",
    )
    select = x[(x.arrival >= zero) & (x.arrival < end)]
    inside = select[abs(select.f - 5.0) <= 0.25]
    if not inside.index.equals(select.index[-len(inside) :]):
        raise ValueError("Unexpected earlier in-band samples")
    # Largest decrease over six native intervals. Also report the prior 80 ms maximum.
    after = select.f.diff(6).idxmin()
    before = after - 6
    prior = select[
        (select.t >= select.loc[after, "t"] - 0.08) & (select.t < select.loc[after, "t"])
    ].f.idxmax()
    if x.loc[after, "seq"] != 643 or x.loc[before, "seq"] != 637:
        raise ValueError("Unexpected drop identity")
    a["interval"] = np.select(
        [
            a.t < 0.6,
            a.force_sequence <= x.loc[before, "seq"],
            a.force_sequence < x.loc[after, "seq"],
            a.force_sequence < inside.seq.iloc[0],
        ],
        ["initial_600ms", "rising", "drop", "after_drop"],
        default="terminal",
    )
    stats = a.groupby("interval").agg(
        n=("tick_id", "size"),
        upper_hits=("upper_hit", "sum"),
        observed_mean_N=("force_mean_N", "mean"),
        first_q_deg=("q_measured_deg", "first"),
        last_q_deg=("q_measured_deg", "last"),
        sent_total_deg=("sent", "sum"),
        peak_proposal_deg=("delta_student_deg", "max"),
    )
    stats = stats.join(pd.crosstab(a.interval, a.hit)).fillna(0)
    stats.reset_index().to_csv(out / "real_limits.csv", index=False)
    a[
        [
            "tick_id",
            "t",
            "q_prev_sent_deg",
            "q_measured_deg",
            "force_left_N",
            "force_right_N",
            "q_sent_deg",
            "sent",
            "delta_student_deg",
            "upper_delta",
            "lower_delta",
            "interval",
            "hit",
        ]
    ].to_csv(local / "actual_constraints.csv", index=False)
    x.to_parquet(local / "actual_native.parquet", index=False)
    post = read(d / "post-stop.json")["raw_force"]
    post_force = np.array(
        [[p["values"][side + ".normal_force"] for side in ("left", "right")] for p in post if p["is_valid"]]
    )
    earliest = rows[score["first_tick"]]
    inflight = [
        r["tick_id"]
        for r in rows
        if r.get("feedback_stage") == "pre_contact"
        and r.get("send_status") == "submitted"
        and r["decision_anchor_ns"] < zero < r["per_joint_results"][-1]["write_completed_ns"]
    ]
    details = []
    for j in [10, 11, 12, 74, 75, 76, 77, 78, 79, 80, 141, 159, 160]:
        row = rows[j]
        wire = (row.get("per_joint_results") or [{}])[-1]
        details.append(
            {
                k: row.get(k)
                for k in (
                    "tick_id",
                    "force_sequence",
                    "force_mean_N",
                    "q_measured_deg",
                    "q_prev_sent_deg",
                    "delta_student_deg",
                    "q_candidate_deg",
                    "q_after_safety_deg",
                    "q_sent_deg",
                    "feedback_stage",
                    "gripper_action_source",
                    "send_status",
                    "failure_reason",
                )
            }
        )
        for key in (
            "decision_anchor_ns",
            "send_start_ns",
            "write_entered_ns",
            "write_completed_ns",
            "send_end_ns",
            "effective_send_deadline_ns",
        ):
            value = wire.get(key) if key.startswith("write_") else row.get(key)
            details[-1][key.replace("_ns", "_ms")] = (value - zero) * 1e-6 if value is not None else None
    pd.DataFrame(details).to_csv(out / "real_receipts.csv", index=False)
    report = {
        "analysis": revision(),
        "code": e["code"],
        "primary_zero": "first contact arrival",
        "physical_attempts_in_file": 1,
        "inflight_pre_contact": inflight,
        "first_submit_ms": (earliest["send_end_ns"] - zero) * 1e-6,
        "first_angle_ms": (score["first_angle_ns"] - zero) * 1e-6,
        "first_force_ms": (score["diagnostic"]["first_force_ns"] - zero) * 1e-6,
        "coverage": score["primary"]["coverage"],
        "observed_mae_N": score["primary"]["observed_mae_N"],
        "observed_diagnostic_mae_N": score["diagnostic"]["observed_mae_N"],
        "accepted": len(a),
        "first_not_max_closure_s": float(a[~a.upper_hit].t.min()),
        "consecutive_at_upper_from_first": int(np.argmax(~a.upper_hit)),
        "decisions_first_600ms": int((a.t < 0.60).sum()),
        "wire_completions_first_600ms": int(
            sum(v[-1]["write_completed_ns"] < zero + 600_000_000 for v in a.per_joint_results)
        ),
        "receipts_first_600ms": int((a.send_end_ns < zero + 600_000_000).sum()),
        "primary_max_first_600ms_N": float(select[select.t <= 0.60].f.max()),
        "max_constraint_bound_error_deg": float(abs(a.q_after_safety_deg - approved).max()),
        "max_wire_rounding_deg": float(abs(a.q_sent_deg - approved).max()),
        "wire_reconstructed_exact": int((predicted_wire == a.q_sent_deg).sum()),
        "reached_target_s": float(inside[inside.f >= 5.0].t.min()),
        "first_inside_s": float(inside.t.min()),
        "band_samples": len(inside),
        "time_in_band_s": 3 * score["primary"]["in_band"],
        "max_possible_after_first_entry_s": float(3.0 - inside.t.min()),
        "active_limit": a.hit.value_counts().to_dict(),
        "contact_load_change": [
            {
                "seq": int(x.loc[k, "seq"]),
                "time_s": x.loc[k, "t"],
                "left": x.loc[k, "left"],
                "right": x.loc[k, "right"],
                "mean": x.loc[k, "f"],
            }
            for k in [prior, before, after]
        ],
        "last_tick_budget_ms": (end - rows[-1]["decision_anchor_ns"]) * 1e-6,
        "last_attempted": rows[-1]["send_status"],
        "terminal_send_start": rows[-1]["send_start_ns"],
        "after_stop_before_unload": {
            "pairs": len(post_force),
            "left_N": float(post_force[:, 0].mean()),
            "right_N": float(post_force[:, 1].mean()),
            "mean_N": float(post_force.mean()),
        },
        "post_unload_measurement_N": None,
        "token_sha256": sha256_file(d / "physical-consumed.json"),
    }
    save_json(out / "real_episode.json", report)
    inputs = replay_inputs(rows, raw)
    if len(inputs) != len(a):
        raise ValueError("Causal action pairing changed")
    checked = []
    for key, model in candidates(root):
        delta = model.predict(inputs)
        applied = represent(np.clip(a.q_prev_sent_deg + delta, lower, upper)) - a.q_prev_sent_deg
        if key["weight"] == e["identity"]["sha256"]:
            np.testing.assert_allclose(delta, a.delta_student_deg, atol=5e-6)
        for label, mask in [
            ("initial_600ms", a.t < 0.6),
            ("before_drop", a.force_sequence <= x.loc[before, "seq"]),
            ("after_drop", a.force_sequence >= x.loc[after, "seq"]),
            ("all", a.t >= 0),
        ]:
            checked.append(
                {
                    **key,
                    "phase": label,
                    "n": int(mask.sum()),
                    "higher_than_observed": int((applied[mask] > a.sent[mask]).sum()),
                    "at_upper_limit": int((applied[mask] == wire_ceiling[mask]).sum()),
                    "max_proposed_deg": float(abs(delta[mask]).max()),
                    "mean_abs_delta_vs_wire": float(abs(applied[mask] - a.sent[mask]).mean()),
                    "projected_sum_deg": float(applied[mask].sum()),
                }
            )
    matrix = pd.DataFrame(checked)
    if matrix[matrix.phase.eq("initial_600ms")].higher_than_observed.sum():
        raise ValueError("Higher than computed upper bound")
    matrix.to_csv(out / "real_same_state_actions.csv", index=False)
    return len(matrix)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    cli.add_argument("--out", type=Path, required=True)
    x = cli.parse_args()
    x.out.mkdir(exist_ok=False, parents=True)
    print(limits(x.root, x.out, x.out))
