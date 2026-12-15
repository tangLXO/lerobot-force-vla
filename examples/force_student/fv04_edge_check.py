"""Exercise the actual native guard with recorded prefixes and counterfactual suffixes. No devices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from fv04_bench import ROOT, revision, save_json
from fv04_recordings import read_episode
from fv04_transfer import events

from lerobot.force_student.fv04_online import SingleTarget, SupportedWindow
from lerobot.force_student.pilot_data import CONTRACT_PATH, sha256_file


def read(p):
    return json.loads(p.read_bytes())


def fixture(doc, anchor):
    gate = SingleTarget()
    w = SupportedWindow(**doc["controller"]["supported"])
    gate.context = SimpleNamespace(supported=w)
    gate.approach_deadline_ns = anchor + w.approach_ns
    gate.end_ns = gate.approach_deadline_ns
    clock = SimpleNamespace(now=anchor)
    device = SimpleNamespace(
        config=SimpleNamespace(left_feature="left", right_feature="right"),
        safety=SimpleNamespace(config=SimpleNamespace(**doc["controller"]["safety"])),
        trace=SimpleNamespace(metadata={"fv04_supported": {"approach_deadline_ns": gate.end_ns}}),
        clock=lambda: clock.now,
    )
    return gate, clock, device


def inject(path):
    controls, samples, _ = events(path / "trace")
    doc = read(path / "execution.json")
    end = doc["score"]["reset_ns"]
    mark = doc["score"]["contact_ns"]
    edge = next(i for i, s in enumerate(samples) if s[1] == mark)
    trigger = next(i for i, s in enumerate(samples) if i > edge and (s[3] + s[4]) / 2 < 0.1)
    seq, t, a, _, _ = samples[trigger]
    outcomes = []
    for case in (
        "observed",
        "next_high",
        "persistent_low",
        "next_overload",
        "early_low",
        "one_finger_zero",
        "invalid",
        "recovered_stable",
        "high_left",
        "high_right",
    ):
        gate, clock, device = fixture(doc, samples[0][1])
        change = {"next_high": 0.102, "persistent_low": 0.0, "next_overload": 6.5, "recovered_stable": 0.24}
        caught = 0
        for n, (key, source, arrival, left, right) in enumerate(samples):
            if case in change and n > trigger:
                left = right = change[case]
            if n == trigger:
                if case == "one_finger_zero":
                    left, right = 0.0, 0.30
                elif case == "high_left":
                    left = 6.1
                elif case == "high_right":
                    right = 6.1
                elif case == "recovered_stable":
                    left = right = 0.21
            if case == "early_low" and n == edge + 1:
                left = right = 0.095
            if arrival >= end and not gate.ended:
                gate.aligned = end
            clock.now = arrival
            try:
                gate.guard_native(
                    SimpleNamespace(
                        sequence=key,
                        timestamp_ns=source,
                        arrival_timestamp_ns=arrival,
                        values={"left": left, "right": right},
                        is_valid=case != "invalid" or n != trigger,
                    ),
                    device,
                )
            except ValueError:
                caught += 1
                if not gate.ended:
                    raise AssertionError("Failure was not latched") from None
        log = gate.native_fault or {}
        witness = device.trace.metadata["fv04_supported"]
        if (
            witness["hold_deadline_ns"] != samples[edge][2] + 3_000_000_000
            or witness["approach_deadline_ns"] == witness["hold_deadline_ns"]
        ):
            raise AssertionError("Approach and scoring clocks must remain distinct")
        if case != "recovered_stable":
            first = edge + 1 if case == "early_low" else trigger
            if (
                log["sequence"] != samples[first][0]
                or caught != len(samples) - first
                or log["accepted_feedback"]
                or log["physical_detachment"] is not None
            ):
                raise AssertionError("A later sample changed the causal outcome")
        elif log or caught:
            raise AssertionError("Valid contact incorrectly rejected")
        outcomes.append(
            {
                "case": case,
                "latched": gate.ended,
                "rejected_including_suffix": caught,
                "trigger_sequence": log.get("sequence"),
                "force_N": log.get("mean_N"),
                "stage": log.get("stage"),
                "reason": log.get("reason"),
                "hold_minus_approach_deadline_ms": (
                    witness["hold_deadline_ns"] - witness["approach_deadline_ns"]
                )
                * 1e-6,
            }
        )
    # Measure the noise scale, without assigning a cause to any individual sample.
    before = read(path.parent / "open-passive.json")
    empty = np.array(
        [
            (u["values"]["left.normal_force"] + u["values"]["right.normal_force"]) / 2
            for u in before["raw_force"]
            if u["is_valid"]
        ]
    )
    return outcomes, {
        "sequence": seq,
        "delay_from_source_ms": (a - t) * 1e-6,
        "observed_step_N": (sum(samples[trigger][3:]) - sum(samples[trigger - 1][3:])) * 0.5,
        "open_count": len(empty),
        "open_diff_std_N": float(np.diff(empty).std(ddof=1)),
        "replay_arrival_clock": True,
        "n_commands": 0,
        "controls": len(controls),
    }


def describe(name, group, rows, samples, object_id, task_result):
    (reset,) = (r for r in rows if r.get("feedback_stage") == "reset")
    t = reset["decision_anchor_ns"]
    seq, edge, arr, _, _ = min(
        (q for q in samples if t - 200_000_000 < q[2] <= t and q[1] <= q[2] and (q[3] + q[4]) * 0.5 >= 0.1),
        key=lambda q: (q[2], q[1], q[0]),
    )
    early = [q for q in samples if arr <= q[2] and edge <= q[1] <= edge + 200_000_000]
    low = next((q for q in early if (q[3] + q[4]) * 0.5 < 0.1), None)
    return {
        "group": group,
        "record": name,
        "object": object_id,
        "reported_outcome": task_result,
        "approach_deg_s": reset.get("gripper_follow_speed_deg_s"),
        "first_sequence": seq,
        "decision_ms": (t - edge) / 1e6,
        "dip": low is not None,
        "first_low_seq": low[0] if low else None,
        "first_low_ms": (low[1] - edge) / 1e6 if low else None,
        "first_low_N": (low[3] + low[4]) / 2 if low else None,
        "minimum_first_200ms_N": min((q[3] + q[4]) * 0.5 for q in early),
        "limited_reset": bool(reset["clip_flags"]),
        "lead_after_reset_deg": reset["close_sign"] * (reset["q_sent_deg"] - reset["q_measured_deg"]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    path = args.root / "field/20261215-bottle-body-01/physical-01"
    scenarios, info = inject(path)
    source = args.source
    rows = []
    for e in read(source / CONTRACT_PATH)["episodes"]:
        record = {**e, "control_sha256": e["files"]["control"]["sha256"]}
        folder = source / e["root"]
        manifest = read(folder / "meta/teacher_episodes" / (e["episode_uid"] + ".json"))
        controls, raw, _ = read_episode(folder, record, pilot=True)
        rows.append(
            describe(e["episode_uid"], "pilot", controls, raw, e["object_id"], manifest["task_result"])
        )
    for folder in sorted((source / "outputs/student_closed_loop_20261117").glob("0*/run/stream")):
        controls, raw, _ = events(folder)
        rows.append(describe(folder.parents[1].name, "historical", controls, raw, "bottle", "not_assessed"))
    data = pd.DataFrame(rows)
    if len(rows) != 18 or len(scenarios) != 10:
        raise ValueError("Incomplete diagnostic set")
    print(data.groupby("group").dip.agg(["size", "sum"]))
    print(info)
    pd.DataFrame(scenarios).to_csv(args.output / "guard_checks.csv", index=False)
    data.to_csv(args.output / "historical_edges.csv", index=False)
    save_json(
        args.output / "guard.json",
        {
            **info,
            "revision": revision(),
            "source_control_sha256": sha256_file(path / "trace/control.jsonl"),
            "source_raw_sha256": sha256_file(path / "trace/raw_force.jsonl"),
        },
    )


if __name__ == "__main__":
    main()
