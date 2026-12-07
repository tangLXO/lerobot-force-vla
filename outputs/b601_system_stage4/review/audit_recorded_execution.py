"""Independent audit of an inert Owner, recorded joints and actual H100 return packets.

No controller, robot or model is imported. Run with uv run --no-sync python <this file>.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

STEP = 20_000_000
AXES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll")
STAGE = Path(__file__).resolve().parents[1]


def csv_rows(path):
    """Read one CSV independently of either replay implementation."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read(path):
    """Read the archived JSON object."""
    return json.loads(path.read_bytes())


def lines(path):
    """Read the ordered JSON lines from the recorded stream."""
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def sha(path):
    """Compute a digest of the archived file itself."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def describe(values):
    """Return distribution summaries without assigning zero error to missing samples."""
    if not len(values):
        return None
    a = np.asarray(values)
    return {
        k: round(float(v), 6)
        for k, v in zip(
            ("mean", "p50", "p95", "max"), [a.mean(), *np.percentile(a, [50, 95]), a.max()], strict=True
        )
    }


def runs(frames):
    """Missing capture frames break a segment even when unobserved wall time is short."""
    spans = []
    for f in frames:
        if spans and spans[-1][1] + 1 == f:
            spans[-1][1] = f
        else:
            spans.append([f, f])
    return spans


def series(report, key, fs, t):
    """Count executable stretches on the recording clock, including their longest observed duration."""
    spans = runs(fs)
    report[key] = {
        "frames": len(fs),
        "segments": len(spans),
        "longest_frames": max((b - a + 1 for a, b in spans), default=0),
        "longest_first_to_last_ms": max(((int(t[b]) - int(t[a])) / 1e6 for a, b in spans), default=0),
        "first_intervals_inclusive": spans[:20],
    }


class Recording:
    """Teacher clock, actions and physical joint evidence indexed by recording frame."""

    def __init__(self, path, ann):
        """Reconstruct named joint order before comparing the synchronized angular vectors."""
        self.ann = ann
        self.path = path / ann["root"] / "teacher" / ann["episode_uid"] / "frames.jsonl"
        fs = lines(self.path)
        self.t = np.asarray([f["decision_anchor_ns"] for f in fs], dtype="int64")
        self.q = np.array([f["state_deg"][:6] for f in fs])
        self.y = np.array([f["action_deg"][:6] for f in fs])
        samples = [[next(j for j in f["joint_feedback"] if j["name"] == axis) for axis in AXES] for f in fs]
        self.recv = np.array([[j["receive_timestamp_ns"] for j in row] for row in samples])
        self.seq = np.array([[j["receive_sequence"] for j in row] for row in samples])
        self.valid = np.array([[j["is_valid"] for j in row] for row in samples])
        np.testing.assert_array_equal(self.q, [[j["position_deg"] for j in row] for row in samples])
        assert np.all(np.diff(self.t) > 0) and len(fs) == int(ann["frames"])


def errors(rows):
    """Report all comparators on the exact same list of consumer ticks."""
    if not len(rows):
        return {"frames": 0}
    return {"frames": len(rows), **{key: describe([r[key] for r in rows]) for key in rows[0]}}


def matched_trackers(paths, rec):
    """Compare tracker variants on the identical set of confirmed software submissions."""
    positions = {}
    for name, path in paths.items():
        positions[name] = {
            r["frame"]: [r["submitted"][j + ".pos"] for j in AXES]
            for r in lines(path / "ticks.jsonl")
            if r.get("send_status") == "submitted"
        }
    shared = sorted(set.intersection(*(set(v) for v in positions.values())))
    if not shared:
        return {"common_submissions": 0}
    y = rec.y[shared]
    return {
        "common_submissions": len(shared),
        "frame_intervals": runs(shared),
        "current_measurement_mae_deg": float(np.mean(abs(rec.q[shared] - y))),
        "current_measurement_plus_train_median_mae_deg": float(
            np.mean(abs(rec.q[shared] + rec.training_bias - y))
        ),
        "tracker_mae_deg": {
            k: float(np.mean(abs(np.asarray([v[f] for f in shared]) - y))) for k, v in positions.items()
        },
    }


def recording_baselines(rec):
    """Measure action-to-feedback error and two single-frame persistence baselines."""
    q, y = rec.q, rec.y
    gates = {}
    for name, offset in (("no_offset", 0.0), ("training_median", rec.training_bias)):
        residual = abs(y - offset - q)
        failed = residual > 20
        ids = np.flatnonzero(failed.any(axis=1))
        gates[name] = {
            "frames": len(ids),
            "failures_per_axis": failed.sum(0).tolist(),
            "maximum_per_axis_deg": residual.max(0).tolist(),
            "first_failed_frame": int(ids[0]) if len(ids) else None,
        }
    return {
        "frames": len(q),
        "sha256": sha(rec.path),
        "same_frame_command_minus_measurement_deg": describe(abs(y - q).mean(1)),
        "previous_feedback_to_current_feedback_deg": describe(abs(np.diff(q, axis=0)).mean(1)),
        "previous_teacher_command_to_current_teacher_deg": describe(abs(np.diff(y, axis=0)).mean(1)),
        "real_teacher_reference_outside_20deg_expected_pose": gates,
    }


def runtime_summary(path, rec, wire=None, offset=None):
    """Check plan, feedback, deadline and memory-device receipt against their original sources."""
    rows, receipts = lines(path / "ticks.jsonl"), lines(path / "receipts.jsonl")
    spec = read(path / "summary.json")
    actual = []
    prev = None
    miss_ref, old_used, old_valid, source_audited = [], [], [], []
    seen, submitted, fresh_actions = [], [], []
    source_pairs = []
    boundary_selections = []
    matched = {}
    receipts_by_frame = {}
    for receipt in receipts:
        receipts_by_frame.setdefault(receipt["frame"], []).append(receipt)
    active = None
    for r in rows:
        f = r["frame"]
        seen.append(f)
        shift = r["capture_ns"] - int(rec.t[f])
        assert offset is None or shift == offset
        now = r["consumer_start_ns"]
        selected = r.get("selection_ns", now)
        assert now <= selected <= r["consumer_end_ns"]
        before = active
        at_frame = receipts_by_frame.get(f, [])
        any_reject = False
        for p in at_frame:
            assert p["consume_ns"] == now and p["returned_ns"] <= now
            if p["arm"] == "accepted":
                active = p["sequence"]
            else:
                any_reject = True
        if wire is not None and any_reject and before is not None and before == active:
            old = wire[before]
            old_slot = (now - old["source_ns"]) // STEP
            if 0 <= old_slot < len(old["q"]):
                old_valid.append(f)
                if r.get("plan_sequence") == before:
                    old_used.append(f)
        if "reference_deg" in r:
            seq, k = r["plan_sequence"], r["plan_slot"]
            stamp = r["remote_source_ns"]
            assert seq == active and k == (selected - stamp) // STEP and r["planned_ns"] == stamp + k * STEP
            if "boundary_woke_ns" in r:
                assert r["wait_for_boundary_ns"] <= r["boundary_woke_ns"] == selected
                boundary_selections.append((selected - r["wait_for_boundary_ns"]) / 1e6)
            if wire is not None:
                rr = wire[seq]
                assert rr["source_ns"] == stamp
                np.testing.assert_allclose(r["reference_deg"], rr["q"][k], rtol=0, atol=0.00006)
            if "measured_deg" in r:
                np.testing.assert_array_equal(r["measured_deg"], rec.q[f])
            matched[f] = seq
            if r.get("disposition") in (
                "plan_pose_mismatch",
                "source_pose_mismatch",
                "discontinuous_feedback",
            ):
                miss_ref.append(
                    {
                        "frame": f,
                        "reason": r["disposition"],
                        "axis": r.get("checked_axis"),
                        "expected_pose_minus_measured_deg": (np.array(r["expected_measured_deg"]) - rec.q[f])
                        .round(4)
                        .tolist()
                        if "expected_measured_deg" in r
                        else None,
                        "teacher_command_minus_measured_deg": (rec.y[f] - rec.q[f]).round(4).tolist(),
                        "reference_minus_observed_deg": (np.array(r["reference_deg"]) - rec.q[f])
                        .round(4)
                        .tolist(),
                    }
                )
        if r.get("send_status") != "submitted":
            continue
        if not all(a + ".pos" in r["submitted"] for a in AXES):
            raise ValueError("Software receipt lacks one of the six requested arm axes")
        cmd = np.array([r["submitted"][a + ".pos"] for a in AXES])
        ref = np.array(r["reference_deg"]) if "reference_deg" in r else rec.y[f]
        q, truth = rec.q[f], rec.y[f]
        submit = r["submit_ns"]
        assert r["capture_ns"] <= now <= submit
        if r.get("disposition") == "local_tracking":
            source = int(rec.recv[f].min()) + shift
            assert r["command_source_ns"] == r["min_current_feedback_ns"] == source
            assert source <= submit <= source + r["command_ttl_ns"]
            assert submit < r["planned_ns"] + STEP
            if r.get("effective_deadline_ns") is not None:
                assert r["encode_start_ns"] <= submit < r["effective_deadline_ns"]
            assert np.all(rec.valid[f])
            source_audited.append(f)
            source_pairs.append(
                {
                    "frame": f,
                    "sequence": r["plan_sequence"],
                    "slot": r["plan_slot"],
                    "remote_reference_source_ns": r["remote_source_ns"],
                    "oldest_current_feedback_ns": source,
                    "software_submit_ns": submit,
                    "age_remote_ms": (submit - r["remote_source_ns"]) / 1e6,
                    "age_oldest_current_feedback_ms": (submit - source) / 1e6,
                }
            )
        if "remote_source_ns" in r and submit - r["remote_source_ns"] <= 200_000_000:
            fresh_actions.append(f)
        previous_own = q if prev is None else prev
        v = {
            "local_vs_teacher_deg": abs(cmd - truth).mean(),
            "reference_vs_teacher_deg": abs(ref - truth).mean(),
            "measured_hold_vs_teacher_deg": abs(q - truth).mean(),
            "measured_plus_train_median_vs_teacher_deg": abs(q + rec.training_bias - truth).mean(),
            "previous_own_hold_vs_teacher_deg": abs(previous_own - truth).mean(),
            "local_vs_same_feedback_deg": abs(cmd - q).mean(),
            "remote_ref_vs_same_feedback_deg": abs(ref - q).mean(),
            "local_step_deg": abs(cmd - previous_own).mean(),
            "local_vs_current_reference_deg": abs(cmd - ref).mean(),
        }
        if f:
            v["previous_teacher_vs_teacher_deg"] = abs(rec.y[f - 1] - truth).mean()
        else:
            v["previous_teacher_vs_teacher_deg"] = 0.0
        actual.append(v)
        submitted.append(f)
        prev = cmd
    out = {
        "origin": str(path.relative_to(STAGE)),
        "mode": spec["mode"],
        "end_reason": spec["reason"],
        "tracker": spec["tracker"],
        "first_stop": spec.get("first_stop"),
        "successful_local_gru_submissions": sum(
            bool(r.get("student_used")) and r.get("send_status") == "submitted" for r in rows
        ),
        "first_stop_detail": next(
            (
                {
                    key: r.get(key)
                    for key in (
                        "frame",
                        "phase",
                        "force_N",
                        "target_N",
                        "feedback_stage",
                        "disposition",
                        "failure",
                        "checked_axis",
                        "send_status",
                    )
                }
                for r in rows
                if r.get("stop")
            ),
            None,
        ),
        "ticks": len(rows),
        "ticks_with_wire_reference_checked": len(matched) if wire is not None else None,
        "distinct_wire_plans_referenced": len(set(matched.values())) if wire is not None else None,
        "local_command_source_and_slot_audited": len(source_audited),
        "boundary_wake_overshoot_ms": describe(boundary_selections),
        "waited_boundary_selected_ticks": len(boundary_selections),
        "submitted_remote_source_age_ms": describe([v["age_remote_ms"] for v in source_pairs]),
        "submitted_current_feedback_age_ms": describe(
            [v["age_oldest_current_feedback_ms"] for v in source_pairs]
        ),
        "oldest_submitted_remote_source_example": max(
            source_pairs, key=lambda v: v["age_remote_ms"], default=None
        ),
        "local_commands_also_within_remote_200ms_at_submit": len(fresh_actions),
        "same_tick_errors": errors(actual),
        "rejected_incoming_with_valid_previous_tail": len(old_valid),
        "previous_tail_really_referenced_after_reject": len(old_used),
        "receipts": dict(Counter(p["arm"] for p in receipts)),
        "first_plan_feedback_failures": miss_ref[:4],
        "local_worse_than_just_current_feedback_frames": sum(
            bool(z["local_vs_teacher_deg"] > z["measured_hold_vs_teacher_deg"]) for z in actual
        ),
        "local_closer_to_current_feedback_than_model_ref_frames": sum(
            bool(z["local_vs_same_feedback_deg"] < z["remote_ref_vs_same_feedback_deg"]) for z in actual
        ),
    }
    series(out, "software_submissions", submitted, rec.t)
    if wire is not None:
        include = set(submitted)
        out["committed_old_tail_after_rejected_replacement"] = len(set(old_used) & include)
        out["last_received_grasp_proposals"] = [
            {
                "frame": p["frame"],
                "origin_frame": wire[p["sequence"]]["frame"],
                "sequence": p["sequence"],
                "source_age_ms": (p["consume_ns"] - p["source_ns"]) / 1e6,
                "probability": wire[p["sequence"]]["grasp"],
                "disposition": p["grasp"],
            }
            for p in receipts
            if "grasp" in p and wire[p["sequence"]]["grasp"] >= 0.5
        ][-5:]
    return out


def injected_blocks(trial, reqs):
    """Bound a server sleep on the workstation clock without subtracting cross-host timestamps."""
    source = trial / "runtime/ticks.jsonl"
    if not source.is_file():
        return []
    local = lines(source)
    reports = []
    for r in reqs:
        if not r["inject_server_block_ms"]:
            continue
        sleep = r["server_block_ns"]
        # Sleep starts after send+unpack; end precedes return-inference. Removing
        # the complete measured sleep from the latter bounds the latest start.
        earliest_start = r["send_ns"] + r["server_unpack_ns"]
        latest_start = r["returned_ns"] - sleep - r["server_inference_ns"]
        assert earliest_start <= latest_start
        windows = {
            "ack_to_return": (r["ack_ns"], r["returned_ns"]),
            "inside_every_possible_server_sleep": (latest_start, earliest_start + sleep),
        }
        by_window = {}
        for name, (a, b) in windows.items():
            ticks = [z for z in local if a <= z["consumer_start_ns"] <= b]
            successful = [
                z
                for z in local
                if z.get("student_used")
                and z.get("send_status") == "submitted"
                and z.get("submit_ns") is not None
                and a <= z["submit_ns"] <= b
            ]
            by_window[name] = {
                "ms": max(0, b - a) / 1e6,
                "start_ns": a,
                "end_ns": b,
                "callback_starts": len(ticks),
                "successful_gru": len(successful),
                "gru_frame_intervals": runs([z["frame"] for z in successful]),
                "gru_submission_interval_ms": describe(np.diff([z["submit_ns"] for z in successful]) / 1e6),
            }
        reports.append(
            {
                "request": r["sequence"],
                "frame": r["frame"],
                "server_sleep_ms": sleep / 1e6,
                "timing_assumption": "The two monotonic clocks measure elapsed seconds at comparable rates over this one RPC.",
                "windows": by_window,
            }
        )
    return reports


def network_trial(trial, rec):
    """Reconstruct the nominal plan stream from authenticated source packets and local ticks."""
    manifest = read(trial / "trial.json")
    reqs = read(trial / "requests.json")
    ticks = csv_rows(trial / "ticks.csv")
    ix = {r["sequence"]: r for r in reqs}
    offset = manifest["clock_offset_ns"]
    wire = {}
    for seq, r in ix.items():
        p = read(trial / r["reply_file"])
        if "reply_sha256" in r:
            assert sha(trial / r["reply_file"]) == r["reply_sha256"]
        f = r["frame"]
        assert r["source_ns"] == p["source_ns"] == int(rec.t[f]) + offset
        assert r["attempt"] == p["attempt"] == manifest["attempt"] and p["sequence"] == seq
        assert p["frame"] == f and p["run_uid"] == rec.ann["run_uid"]
        assert p["payload_sha256"] == r["payload_sha256"] == sha(trial / r["payload_file"])
        with np.load(trial / r["payload_file"], allow_pickle=False) as z:
            payload_meta = json.loads(z["meta"].item())
            assert payload_meta["frame"] == f and payload_meta["source_ns"] == r["source_ns"]
            assert payload_meta["sequence"] == seq and payload_meta["attempt"] == manifest["attempt"]
            np.testing.assert_allclose(z["state"][:6], rec.q[f], rtol=0, atol=0.00005)
            np.testing.assert_array_equal(z["state"][:6], p["source_joints_deg"])
            assert np.all(z["arrival_timestamp_ns"] <= r["source_ns"]) and np.all(
                z["source_timestamp_ns"] <= r["source_ns"]
            )
        angles = np.asarray(p["source_joints_deg"]) + np.asarray(p["delta_arm_deg"])
        assert angles.shape == (50, 6) and np.isfinite(angles).all()
        np.testing.assert_allclose(angles, p["absolute_arm_deg"], rtol=0, atol=0.00005)
        wire[seq] = {
            "source_ns": r["source_ns"],
            "q": angles,
            "frame": f,
            "grasp": p["grasp_authorization_probability"],
        }

    switched, reentry_jumps, expired, skipped_slots = [], [], [], []
    covered, fresh, seen, detail, drift = [], [], [], [], []
    active = None
    previous = None
    previous_slot = None
    slot_increments = []
    receipt_ages = []
    previous_frame = -1
    issued_sequences = []
    by_seq = {}
    for tick in ticks:
        f, now = int(tick["frame"]), int(tick["now_ns"])
        assert int(tick["capture_ns"]) == int(rec.t[f]) + offset
        assert f - previous_frame - 1 == int(tick["skipped_capture_frames"])
        previous_frame = f
        if tick["sent_sequence"] != "":
            seq = int(tick["sent_sequence"])
            assert ix[seq]["frame"] == f and ix[seq]["source_ns"] == int(tick["capture_ns"])
            issued_sequences.append(seq)
        seen.append(f)
        key = tick["reply_sequence"]
        if key != "":
            seq = int(key)
            r = ix[seq]
            assert r["consumer_ns"] == now
            assert r["source_ns"] <= r["returned_ns"] <= r["decoded_ns"] <= now
            age = now - r["source_ns"]
            receipt_ages.append(age / 1e6)
            k = age // STEP
            by_seq[seq] = (f, int(k))
            if 0 <= k < len(wire[seq]["q"]):
                skipped_slots.append(int(k))
                if active is not None:
                    old = wire[active]
                    j = (now - old["source_ns"]) // STEP
                    if 0 <= j < len(old["q"]):
                        jump = abs(wire[seq]["q"][k] - old["q"][j])
                        switched.append(
                            {
                                "frame": f,
                                "old": active,
                                "new": seq,
                                "old_slot": int(j),
                                "new_slot": int(k),
                                "max_switch_deg": float(jump.max()),
                                "axis": AXES[int(jump.argmax())],
                            }
                        )
                    elif previous is not None:
                        # Old packet has no slot now. Compare with the last actually referenced slot separately.
                        reentry_jumps.append(float(abs(wire[seq]["q"][k] - previous).max()))
                active = seq
            else:
                expired.append(seq)
        if active is None:
            continue
        packet = wire[active]
        age = now - packet["source_ns"]
        k = age // STEP
        if not 0 <= k < len(packet["q"]):
            continue
        rr = packet["q"][k]
        if previous_slot is not None and active == previous_slot[0]:
            slot_increments.append(int(k - previous_slot[1]))
        previous_slot = (active, k)
        covered.append(f)
        if age <= 200_000_000:
            fresh.append(f)
        detail.append(
            {
                "model_reference_vs_teacher_deg": abs(rr - rec.y[f]).mean(),
                "source_pose_hold_vs_teacher_deg": abs(rec.q[packet["frame"]] - rec.y[f]).mean(),
                "current_pose_hold_vs_teacher_deg": abs(rec.q[f] - rec.y[f]).mean(),
                "source_hold_plus_train_median_vs_teacher_deg": abs(
                    rec.q[packet["frame"]] + rec.training_bias - rec.y[f]
                ).mean(),
                "max_model_reference_to_current_joint_deg": abs(rr - rec.q[f]).max(),
            }
        )
        drift.append(f - packet["frame"] - k)
        previous = rr
    assert len(seen) == manifest["local_ticks"] and len(by_seq) == manifest["consumed"]
    assert issued_sequences == sorted(ix)
    assert all((seq in by_seq) == (r["consumer_ns"] is not None) for seq, r in ix.items())
    assert (
        len(seen) + sum(int(r["skipped_capture_frames"]) for r in ticks)
        == len(rec.t)
        == manifest["recorded_frames"]
    )
    out = {
        "trial": str(trial.relative_to(STAGE)),
        "trial_sha256": sha(trial / "trial.json"),
        "requests_sha256": sha(trial / "requests.json"),
        "ticks_sha256": sha(trial / "ticks.csv"),
        "recorded_frames": len(rec.t),
        "callbacks": len(seen),
        "requests": len(reqs),
        "consumed": len(by_seq),
        "unconsumed_at_episode_end": len(reqs) - len(by_seq),
        "consumption_age_ms": describe(receipt_ages),
        "first_consumptions_within_200ms": sum(age <= 200 for age in receipt_ages),
        "beyond_horizon_on_first_consume": expired,
        "within_plan_step_increments": dict(Counter(slot_increments)),
        "within_plan_duplicate_slots": slot_increments.count(0),
        "within_plan_skipped_slots": sum(max(0, x - 1) for x in slot_increments),
        "first_selected_slot": describe(skipped_slots),
        "overlap_switches": len(switched),
        "same_instant_overlap_switch_deg": describe([v["max_switch_deg"] for v in switched]),
        "largest_switches": sorted(switched, key=lambda v: -v["max_switch_deg"])[:5],
        "after_gap_last_reference_to_first_new_deg": describe(reentry_jumps),
        "teacher_frame_shift_from_nominal_slot": dict(Counter(map(int, drift))),
        "horizon_covered_errors": errors(detail),
        "job": manifest["job"],
        "gpu": manifest["gpu"],
        "server_block_local_evidence": injected_blocks(trial, reqs),
    }
    series(out, "nominal_plan", covered, rec.t)
    series(out, "direct_remote_200ms", fresh, rec.t)
    if (trial / "runtime" / "summary.json").is_file():
        out["runtime"] = runtime_summary(trial / "runtime", rec, wire, offset)
        stop = out["runtime"]["first_stop"]
        if stop is not None:
            out["nominal_slots_at_or_after_actual_stop"] = sum(f >= stop for f in covered)
    if (manifest["condition"], manifest["mode"]) == ("normal", "unified") and trial.parents[
        2
    ].name == "network":
        variants = STAGE / "system/wire"
        out["wire_replay_variants"] = {
            p.parent.name: runtime_summary(p, rec, wire, offset)
            for p in sorted(variants.glob("*/" + rec.ann["run"]))
            if (p / "summary.json").is_file()
        }
        paths = {
            k: variants / k / rec.ann["run"]
            for k in ("local", "local_lead20", "calibrated_lead20", "source_reference_lead20")
        }
        if all((p / "summary.json").is_file() for p in paths.values()):
            out["wire_replay_common_submissions"] = matched_trackers(paths, rec)
    return out


def main():
    """Read the ten raw Teacher recordings, saved no-motor runs and finished network trials."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path.home() / "work/force-vla/runs")
    parser.add_argument("--network", type=Path, default=STAGE / "network")
    args = parser.parse_args()
    annotations = csv_rows(args.runs / "pi0-b601-history-learning-20261201/annotations.csv")
    recs = {r["run"]: Recording(args.runs.parent / "data/b601_demos", r) for r in annotations}
    train_rows = np.concatenate([r.y - r.q for r in recs.values() if r.ann["split"] == "train"])
    bias = np.median(train_rows, axis=0)
    for r in recs.values():
        r.training_bias = bias
    held = [uid for uid, r in recs.items() if r.ann["split"] == "held_out"]
    result = {
        "units": "Joint angles in degrees, times in ms. All runtime receipts are software-only.",
        "train_median": {"rows": len(train_rows), "command_minus_measured_deg": bias.tolist()},
        "offline_baselines": {uid: recording_baselines(rec) for uid, rec in recs.items()},
        "offline_variants": {},
        "offline_common_submissions": {},
        "network": {},
        "network_boundary": {},
    }
    for uid in held:
        variants = STAGE / "system/variants"
        for root in sorted(variants.glob("*/*/" + uid)):
            if not (root / "summary.json").is_file():
                continue
            result["offline_variants"][str(root.relative_to(variants))] = runtime_summary(root, recs[uid])
        for mode in ("archived_model", "oracle_plan"):
            result["offline_common_submissions"][mode + "/" + uid] = matched_trackers(
                {
                    k: variants / mode / k / uid
                    for k in ("local", "local_lead20", "calibrated_lead20", "source_reference_lead20")
                },
                recs[uid],
            )
    for p in sorted(args.network.glob("*/*/*/trial.json")):
        trial = p.parent
        result["network"][str(trial.relative_to(args.network))] = network_trial(trial, recs[trial.name])
    boundary = STAGE / "network_boundary"
    for p in sorted(boundary.glob("*/*/*/trial.json")):
        trial = p.parent
        result["network_boundary"][str(trial.relative_to(boundary))] = network_trial(trial, recs[trial.name])
    dest = Path(__file__).with_suffix(".json")
    dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(dest, len(result["network"]) + len(result["network_boundary"]), "completed network trials")


if __name__ == "__main__":
    main()
