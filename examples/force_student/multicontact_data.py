"""Build traceable 50 Hz feedback windows from the original B601 Teacher recordings."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from lerobot.force_student import data
from lerobot.force_student.causal import (
    FEATURES,
    HISTORY,
    ObservationHistory,
    OwnerObservationContext,
    observation_packet,
    window_digest,
)


def read_json(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def build(repo, run_dir, normalization):
    windows, samples, sources = [], [], {}
    target_exposure = defaultdict(set)

    def verified_rows(path, expected):
        if sha(path) != expected:
            raise ValueError(f"Control stream digest differs at {path}")
        sources[str(path)] = expected
        with path.open("rb") as stream:
            return list(map(json.loads, stream))

    def append(row, window, source, split, obj, episode, air=False, frame=-1):
        if window is None or not row["label_valid"] or row["send_status"] != "submitted":
            raise ValueError("Missing causal observation or submitted supervision")
        dt = row["dt_control_s"]
        delta = row["close_sign"] * (row["q_sent_deg"] - row["q_prev_sent_deg"])
        if abs(delta - row["u_label_deg_s"] * dt) > 1e-4:
            raise ValueError("Velocity label does not correspond to successful submission")
        target = row["force_target_effective_N"]
        target_index = FEATURES.index("force_target_N")
        expected = np.float32(
            (target - normalization["feature_mean"][target_index])
            / normalization["feature_scale"][target_index]
        )
        # These particular datasets have constant targets in each valid history.
        # An unexpected ramp must be audited before reusing this exposure ledger.
        if not np.all(window[window[:, -1] != 0, target_index] == expected):
            raise ValueError(f"Mixed effective targets in history of {episode}/{row['tick_id']}")
        target_exposure[source + "/" + split].add(target)
        samples.append(
            {
                "run": row["run_uid"],
                "episode": episode,
                "tick": row["tick_id"],
                "frame": frame,
                "split": split,
                "source": source,
                "object": obj,
                "target": target,
                "force": row["force_mean_N"],
                "lead": row["close_sign"] * (row["q_prev_sent_deg"] - row["q_measured_deg"]),
                "air": air,
                "dt": dt,
                "truth": delta,
                "i_deg": row["delta_i_deg"],
                "p_deg": row["delta_p_deg"],
                "window_sha256": window_digest(window),
            }
        )
        windows.append(window)

    prepared = repo / "outputs/force_student/deployment_training_20261104_105010/prepared"
    manifest = prepared / "manifest.json"
    sources[str(manifest)] = sha(manifest)
    for episode in read_json(manifest)["episodes"]:
        if episode["split"] != "train":
            continue
        evidence = episode["input_evidence"]["control"]
        rows = verified_rows(Path(episode["root"]) / evidence["path"], evidence["sha256"])
        uid = episode["episode_uid"]
        cache = prepared / (uid + ".npz")
        sources[str(cache)] = sha(cache)
        with np.load(cache, allow_pickle=False) as archive:
            ix = np.flatnonzero(archive["supervised"])
            positions = ix[:, None] + np.arange(1 - HISTORY, 1)
            # run006's original contract keeps the successful alignment at history_start - 1.
            valid = (positions >= archive["history_start"][ix, None] - 1) & (positions >= 0)
            values = archive["features"][np.maximum(positions, 0)]
            values = values[..., [data.FEATURES.index(name) for name in FEATURES]]
            group = data.normalized_window(values, valid, normalization)
            for i, window in zip(ix, group, strict=True):
                if rows[i]["tick_id"] != archive["tick"][i]:
                    raise ValueError("Historical supervision/stream tick disagreement")
                append(rows[i], window, "base", "train", "bottle", uid)

    protocol_path = repo / "outputs/student_closed_loop_20261117/paired_finetune/protocol.json"
    sources[str(protocol_path)] = sha(protocol_path)
    prior = read_json(protocol_path)
    for stream in map(Path, prior["training_runs"]):
        path = stream / "control.jsonl"
        rows = verified_rows(path, prior["input_hashes"][str(path)])
        observer = ObservationHistory(normalization)
        ctx = OwnerObservationContext(rows[0]["run_uid"], "recorded_coordinate", 60_000_000)
        for row in rows:
            window, _ = observer.observe(observation_packet(row, ctx, "recorded_policy"))
            if data.student_decision(row) and row.get("label_valid") and row.get("teacher_active"):
                append(row, window, "prior_finetune", "train", "bottle", row["run_uid"])
            observer.finish(row)

    index = repo / "outputs/model_development_20261126/teacher_pilot_index.json"
    annotations_path = run_dir / "pi0-b601-history-learning-20261201/annotations.csv"
    audit_path = run_dir / "b601-offline-batch1-20261201/gru/ticks.csv"
    for path in (index, annotations_path, audit_path):
        sources[str(path)] = sha(path)
    annotations = {r["run_uid"]: r for r in read_csv(annotations_path)}
    audited = {(r["run"], int(r["tick"])): r for r in read_csv(audit_path)}
    for ep in read_json(index)["episodes"]:
        ann = annotations[ep["run_uid"]]
        root = repo / ep["root"]
        manifest_path = root / ep["manifest"]
        sources[str(manifest_path)] = sha(manifest_path)
        manifest = read_json(manifest_path)
        if manifest["episode_uid"] != ann["episode_uid"] or manifest["task_result"] != "success":
            raise ValueError("Annotation and completed Teacher recording disagree")
        rows = verified_rows(root / manifest["files"]["control"]["path"], ep["control_sha256"])
        ctx = OwnerObservationContext(ep["run_uid"], "recorded_coordinate", 60_000_000)
        observer = ObservationHistory(normalization)
        for row in rows:
            if row.get("gripper_action_source") is None:
                observer.finish(row)
                continue
            window, _ = observer.observe(observation_packet(row, ctx, "recorded_policy"))
            if row.get("gripper_action_source") == "teacher":
                rec = audited[ann["run"], row["tick_id"]]
                frame = int(rec["frame"])
                if rec["window_sha256"] != window_digest(window):
                    raise ValueError("Window disagrees with independently checked producer")
                obj = {"small_plush_toy": "plush", "red_cap_bottle": "bottle", "bottle": "bottle"}[
                    ep["object_id"]
                ]
                append(
                    row,
                    window,
                    "multicontact",
                    ann["split"],
                    obj,
                    ep["episode_uid"],
                    int(ann["air_start"]) <= frame < int(ann["air_stop_exclusive"]),
                    frame,
                )
            observer.finish(row)

    ids = {(r["run"], r["tick"]) for r in samples}
    if len(ids) != len(samples):
        raise ValueError("A submitted action was included twice")
    if {r["run"] for r in samples if r["split"] == "train"} & {
        r["run"] for r in samples if r["split"] == "held_out"
    }:
        raise ValueError("A recording crosses the development split")
    return np.stack(windows), samples, sources, {k: sorted(v) for k, v in target_exposure.items()}
