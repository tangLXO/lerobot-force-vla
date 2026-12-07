"""Audit real Stage 4 packets, timing and the independent no-motor local consumer."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def describe(xs):
    if not xs:
        return None
    return dict(
        zip(
            ("min", "p50", "p95", "p99", "max"),
            map(float, np.percentile(xs, [0, 50, 95, 99, 100])),
            strict=True,
        )
    )


def summarize_trial(root, stage3, runs):
    spec = json.loads((root / "trial.json").read_text(encoding="utf-8"))
    requests = json.loads((root / "requests.json").read_text(encoding="utf-8"))
    with (root / "ticks.csv").open(encoding="utf-8") as f:
        ticks = list(csv.DictReader(f))
    runtime = root / "runtime"
    owner_rows = (
        [json.loads(s) for s in (runtime / "ticks.jsonl").read_text(encoding="utf-8").splitlines()]
        if runtime.exists()
        else []
    )
    owner = json.loads((runtime / "summary.json").read_text(encoding="utf-8")) if owner_rows else None
    uid = requests[0]["run_uid"]
    short = uid[:8]
    ref_dir = runs / "b601-intent-heads-20261201/task_order"
    with (ref_dir / "held_predictions.csv").open(encoding="utf-8-sig") as f:
        semantic = {(r["run_uid"], int(r["frame_index"])): r for r in csv.DictReader(f)}
    names = ("grasp_authorization_probability", "release_permission_probability", "target_force_N")
    matches = 0
    max_angles = 0.0
    max_semantic = dict.fromkeys(names, 0.0)
    with np.load(stage3 / "arm/all_history_rel" / f"held_{short}.npz") as archive:
        frame_to_row = {int(f): i for i, f in enumerate(archive["frame"])}
        for req in requests:
            payload = (root / req["payload_file"]).read_bytes()
            sha = hashlib.sha256(payload).hexdigest()
            reply_bytes = (root / req["reply_file"]).read_bytes()
            assert hashlib.sha256(reply_bytes).hexdigest() == req["reply_sha256"]
            reply = json.loads(reply_bytes)
            assert sha == req["payload_sha256"] == reply["payload_sha256"]
            assert (
                reply["attempt"] == spec["attempt"]
                and reply["source_ns"] == req["recorded_source_ns"] + spec["clock_offset_ns"]
            )
            with np.load(root / req["payload_file"], allow_pickle=False) as z:
                assert np.all(z["arrival_timestamp_ns"] <= req["source_ns"]) and np.all(
                    z["source_timestamp_ns"] <= req["source_ns"]
                )
                assert np.isclose(
                    z["values"][np.flatnonzero(z["valid_mask"])[-1]], z["tactile"], atol=1e-6
                ).all()
                np.testing.assert_array_equal(z["state"][:6], reply["source_joints_deg"])
            delta = np.array(reply["delta_arm_deg"])
            arm = np.array(reply["absolute_arm_deg"])
            assert delta.shape == arm.shape == (50, 6) and np.isfinite(delta).all()
            np.testing.assert_allclose(delta + reply["source_joints_deg"], arm, atol=1e-5, rtol=0)
            if req["frame"] in frame_to_row:
                reference = archive["delta_2"][frame_to_row[req["frame"]]]
                max_angles = max(max_angles, float(np.abs(delta - reference).max()))
                matches += 1
            original = semantic[uid, req["frame"]]
            for key in names:
                max_semantic[key] = max(max_semantic[key], abs(reply[key] - float(original[key])))
    consumed = [r for r in requests if r["consumer_ns"] is not None]
    warm = [r for r in consumed if r["server_call"] != 0 and not r["inject_server_block_ms"]]

    def times(rows):
        pairs = {
            "source_to_pack": ("pack_start_ns", "source_ns"),
            "pack": ("send_ns", "pack_start_ns"),
            "upload_ack": ("ack_ns", "send_ns"),
            "rpc": ("returned_ns", "send_ns"),
            "return_to_consume": ("consumer_ns", "returned_ns"),
            "source_to_consume": ("consumer_ns", "source_ns"),
        }
        output = {
            name: describe([(x[end] - x[begin]) / 1e6 for x in rows]) for name, (end, begin) in pairs.items()
        }
        for name in ("server_inference_ns", "server_unpack_ns", "server_block_ns"):
            output[name.removesuffix("_ns")] = describe([x[name] / 1e6 for x in rows])
        output["rpc_outside_unpack_sleep_inference"] = describe(
            [
                (
                    x["returned_ns"]
                    - x["send_ns"]
                    - x["server_inference_ns"]
                    - x["server_unpack_ns"]
                    - x["server_block_ns"]
                )
                / 1e6
                for x in rows
            ]
        )
        return output

    active = np.array([int(t["now_ns"]) for t in ticks])
    diffs = np.diff(active) / 1e6
    packets_live = sorted(consumed, key=lambda r: r["consumer_ns"])
    live = 0
    fresh = 0
    previous = None
    ptr = 0
    jumps = []
    resume_jumps = []
    last_available = None
    for t in ticks:
        now = int(t["now_ns"])
        while ptr < len(packets_live) and packets_live[ptr]["consumer_ns"] <= now:
            r = packets_live[ptr]
            ptr += 1
            if now - r["source_ns"] < 50 * 20_000_000:
                if previous is not None:
                    prev = previous["angles"]
                    old = (now - previous["source_ns"]) // 20_000_000
                    slot = (now - r["source_ns"]) // 20_000_000
                    next_ = json.loads((root / r["reply_file"]).read_text(encoding="utf-8"))[
                        "absolute_arm_deg"
                    ]
                    if 0 <= old < 50:
                        jumps.append(float(np.max(np.abs(np.array(prev[old]) - next_[slot]))))
                    elif last_available is not None:
                        resume_jumps.append(float(np.max(np.abs(last_available - next_[slot]))))
                previous = {
                    "source_ns": r["source_ns"],
                    "angles": json.loads((root / r["reply_file"]).read_text(encoding="utf-8"))[
                        "absolute_arm_deg"
                    ],
                }
        if previous is not None:
            age = now - previous["source_ns"]
            if 0 <= age < 50 * 20_000_000:
                last_available = np.array(previous["angles"][age // 20_000_000])
            live += int(0 <= age < 50 * 20_000_000)
            fresh += int(0 <= age <= 200_000_000)
    stalls = []
    for r in requests:
        if r["inject_server_block_ms"]:
            # The gRPC headers may be delivered together with the reply. No cross-machine clock subtraction.
            # For every admissible placement of the measured server intervals within the measured RPC,
            # the actual sleep contains [latest possible start, earliest possible end].
            a = r["returned_ns"] - r["server_inference_ns"] - r["server_block_ns"]
            b = r["send_ns"] + r["server_unpack_ns"] + r["server_block_ns"]
            rr = [x for x in owner_rows if a <= x["consumer_start_ns"] <= b]
            ss = [
                x
                for x in owner_rows
                if x.get("student_used") and x.get("send_status") == "submitted" and a <= x["submit_ns"] <= b
            ]
            stalls.append(
                {
                    "frame": r["frame"],
                    "server_block_ms": r["server_block_ns"] / 1e6,
                    "ack_to_reply_ms": (r["returned_ns"] - r["ack_ns"]) / 1e6,
                    "guaranteed_server_sleep_overlap_ms": max(0, b - a) / 1e6,
                    "guaranteed_local_bounds_ns": [a, b],
                    "pending_rpc_ms": (r["returned_ns"] - r["send_ns"]) / 1e6,
                    "consumer_callbacks": len(rr),
                    "gru_submissions": len(ss),
                    "gru_intervals_ms": describe((np.diff([x["submit_ns"] for x in ss]) / 1e6).tolist()),
                }
            )
    return {
        "run_uid": uid,
        "mode": spec["mode"],
        "condition": spec["condition"],
        "job": spec["job"],
        "gpu": spec["gpu"],
        "model_load_ms": spec["model_load_ns"] / 1e6,
        "ticks": len(ticks),
        "scheduled_frames": spec["recorded_frames"],
        "requests": len(requests),
        "consumed": len(consumed),
        "unconsumed_tail": len(requests) - len(consumed),
        "warm_requests": len(warm),
        "cold_first": times([r for r in consumed if r["server_call"] == 0]),
        "warm_ms": times(warm),
        "all_consumed_source_age_ms": describe([(x["consumer_ns"] - x["source_ns"]) / 1e6 for x in consumed]),
        "raw_fresh_packets": sum(x["consumer_ns"] - x["source_ns"] <= 200_000_000 for x in consumed),
        "raw_plan_slots": live,
        "raw_source_fresh_slots": fresh,
        "plan_switch_raw_jump_deg": describe(jumps),
        "switches_with_overlap": len(jumps),
        "switch_after_gap_deg": describe(resume_jumps),
        "resumptions_after_gap": len(resume_jumps),
        "consumer_interval_ms": describe(diffs.tolist()),
        "consumer_callback_ms": describe([float(x["callback_ms"]) for x in ticks]),
        "skipped_capture_frames": sum(int(x["skipped_capture_frames"]) for x in ticks),
        "owner": owner,
        "server_stalls": stalls,
        "archived_matching_arm_sources": matches,
        "max_arm_delta_error_deg": max_angles,
        "semantic_max_error": max_semantic,
    }


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[2] / "outputs"
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--network", type=Path, default=base / "b601_system_stage4/network")
    cli.add_argument("--stage3", type=Path, default=base / "b601_algorithm_stage3")
    cli.add_argument("--runs", type=Path, default=Path.home() / "work/force-vla/runs")
    args = cli.parse_args()
    result = [
        summarize_trial(p.parent, args.stage3, args.runs)
        for p in sorted(args.network.glob("*/*/*/trial.json"))
    ]
    (args.network / "network_summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
