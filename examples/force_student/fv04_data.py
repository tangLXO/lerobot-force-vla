"""FV04 caches, separated by source. Never write to a recording or trust a model-predicted label."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from fv04_bench import benchmark_inputs, controller, development, fixed_spec, phase, revision, save_json
from stage8_feedback import IncrementalIP
from stage8_feedback_protocol import SETTINGS, scenarios
from stage8_multiscale import real_batch

from lerobot.force_student.contact_simulation import DT, ContactBatch
from lerobot.force_student.fv04 import COLUMNS, INPUT, UNIT, features
from lerobot.force_student.pilot_data import CONTRACT_PATH, _frozen_path, load_pilot_data, sha256_file


def validate_split(meta, info):
    """An isolated pre-registered historical bank holds out complete recordings within each session."""
    if set(meta.split) != {"train", "dev"} or meta.duplicated(["run_uid", "tick_id"]).any():
        raise ValueError("Unpaired split or repeated decisions")
    if info["source"] == "supported_teacher_25":
        from lerobot.force_student.fv04_station import demo_order

        planned = {q["station"]: q for q in demo_order()}
        registry = {row["station"]: row for row in info["runs"]}
        if (
            len(registry) != len(info["runs"])
            or set(meta.station) != set(registry)
            or not set(meta.station).issubset(planned)
            or not meta["controller"].eq("fixed_ip").all()
            or not meta.demo_label_valid.eq(True).all()
            or meta.session.nunique() != meta.groupby(["split", "slot"]).ngroups
            or not meta.groupby("session")[["split", "slot"]].nunique().eq(1).all().all()
            or not meta.groupby("station")[["session", "run_uid", "grasp_uid"]].nunique().eq(1).all().all()
            or meta.run_uid.nunique() != len(registry)
            or meta.grasp_uid.nunique() != len(registry)
            or meta.query("split=='train'").write_ns.max() >= meta.query("split=='dev'").anchor_ns.min()
        ):
            raise ValueError("Missing or overlapping supported Teacher placement")
        for name, t in meta.groupby("station"):
            q = planned[name]
            ref = registry[name]
            if (
                ref["passed"] is not True
                or len(t) != ref["labels"]
                or not t.split.eq(q["split"]).all()
                or not t.target_N.eq(q["target_N"]).all()
                or not t.slot.eq(q["slot"]).all()
                or any(
                    not t[k].eq(ref[k]).all()
                    for k in ("run_uid", "grasp_uid", "session", "instance", "split", "target_N")
                )
            ):
                raise ValueError("Changed D source, goal or split")
    if info["source"] != "archive":
        if meta.groupby("run_uid").split.nunique().max() != 1:
            raise ValueError("Use disjoint complete-grasp splits")
        return
    from fv04_archive import RUNS

    if (
        len(meta) != 9584
        or len(info["runs"]) != 6
        or meta.episode_uid.nunique() != 6
        or set(meta.episode_uid) != {x["episode_uid"] for x in info["runs"]}
        or set(meta.run_uid) != set(RUNS.values())
        or not meta.target_N.map(RUNS).eq(meta.run_uid).all()
        or not meta.groupby("episode_uid")[["run_uid", "episode_index", "split"]].nunique().eq(1).all().all()
        or not meta.selection_uid.eq(meta.episode_uid).all()
    ):
        raise ValueError("Unknown historical sessions")
    for _, group in meta.groupby("run_uid"):
        if (
            group.episode_uid.nunique() != 3
            or set(group.episode_index) != {0, 1, 2}
            or not group.split.eq(np.where(group.episode_index == 2, "dev", "train")).all()
            or group[group.split == "train"].write_ns.max() >= group[group.split == "dev"].anchor_ns.min()
        ):
            raise ValueError("Historical split is not chronological")


def checked_cache(directory, x, meta, info):
    """Persist only model inputs and audit labels in an experiment directory outside the raw data."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if x.shape != (len(meta), len(COLUMNS)) or meta.duplicated(["run_uid", "tick_id"]).any():
        raise ValueError("Duplicate or unaligned decision")
    validate_split(meta, info)
    if not np.isfinite(x).all() or not np.isfinite(meta.delta_deg).all():
        raise ValueError("Nonfinite training data")
    ordered = meta.reset_index(drop=True)
    y = ordered.delta_deg.to_numpy(dtype="f4")
    for name, array in (("x", x), ("y", y)):
        np.save(directory / f"{name}.npy", array, allow_pickle=False)
    ordered.to_csv(directory / "labels.csv", index=False, float_format="%.17g", lineterminator="\n")
    counts = (
        ordered.assign(nonzero=abs(y) > 0, significant=abs(y) > 0.01)
        .groupby(["split", "phase"], sort=True)
        .agg(
            count=("tick_id", "size"),
            runs=("run_uid", "nunique"),
            nonzero=("nonzero", "sum"),
            over_001=("significant", "sum"),
        )
    )
    if "grasp_uid" in ordered:
        counts["grasps"] = ordered.groupby(["split", "phase"]).grasp_uid.nunique()
    counts.to_csv(directory / "coverage.csv", lineterminator="\n")
    checksums = {f: sha256_file(directory / f) for f in ["x.npy", "y.npy", "labels.csv", "coverage.csv"]}
    info.update(
        code=revision(),
        input_version=INPUT,
        columns=list(COLUMNS),
        unit=UNIT,
        sha256=checksums,
        counts=ordered.split.value_counts().to_dict(),
        fingerprint=hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest(),
    )
    save_json(directory / "manifest.json", info)
    print(info["source"], info["fingerprint"], "\n", counts, flush=True)


def load_cache(directory):
    directory = Path(directory)
    receipt = json.loads((directory / "manifest.json").read_bytes())
    if (
        receipt["columns"] != list(COLUMNS)
        or receipt["unit"] != UNIT
        or receipt["input_version"] != INPUT
        or set(receipt["sha256"]) != {"x.npy", "y.npy", "labels.csv", "coverage.csv"}
        or any(sha256_file(directory / p) != sha for p, sha in receipt["sha256"].items())
        or receipt["fingerprint"]
        != hashlib.sha256(json.dumps(receipt["sha256"], sort_keys=True).encode()).hexdigest()
    ):
        raise ValueError("Altered cache or feature identity")
    x = np.load(directory / "x.npy", allow_pickle=False)
    y = np.load(directory / "y.npy", allow_pickle=False)
    if receipt["source"] in ("new", "supported_teacher_25"):
        fields = (
            "run_uid",
            "episode_uid",
            "grasp_uid",
            "session",
            "instance",
            "grasp_point",
            "object_id",
            "gain_source",
            "split",
            "phase",
        )
        meta = pd.read_csv(directory / "labels.csv", dtype=dict.fromkeys(fields, str), keep_default_na=False)
        if (
            set(meta.grasp_uid) != {r["grasp_uid"] for r in receipt["runs"]}
            or meta.groupby("grasp_uid").split.nunique().max() != 1
            or meta.groupby("grasp_uid").episode_uid.nunique().max() != 1
        ):
            raise ValueError("Missing or merged grasp identifiers")
    else:
        meta = pd.read_csv(directory / "labels.csv")
    if receipt["source"] == "supported_teacher_25" and (
        receipt["attempt_table"] != sha256_file(directory.parent.parent / "attempts.csv")
        or receipt["audit"] != sha256_file(directory.parent.parent / "audit.json")
    ):
        raise ValueError("Supported Teacher ledger changed after caching")
    if not np.allclose(meta.delta_deg, y, atol=1e-7) or len(meta) != len(x):
        raise ValueError("Incorrect alignment or split leakage")
    validate_split(meta, receipt)
    return x, y, meta, receipt


def recorded(source_root, directory):
    """Verify the frozen ten grasps against raw files, Owner records and the cached clock alignment."""
    source_root = Path(source_root)
    contract = json.loads((source_root / CONTRACT_PATH).read_bytes())
    episodes = load_pilot_data(source_root)
    started = time.perf_counter()
    identities = []
    for group in [
        contract["reader_inputs"],
        contract["audit_sources"],
        *(e["files"] for e in contract["episodes"]),
    ]:
        for record in group.values():
            path = _frozen_path(source_root, record)
            if path.stat().st_size != record["bytes"]:
                raise ValueError("Wrong artifact length")
            identities.append({"sha256": record["sha256"], "path": record["path"]})
    arrays, labels, checks = [], [], []
    for episode, rec in zip(episodes, contract["episodes"], strict=True):
        t = episode.ticks
        if episode.run_uid not in contract["splits"][episode.split]:
            raise ValueError("Run differs from declared split")
        b, rows = real_batch(episode)
        ledger = source_root / rec["files"]["control"]["path"]
        by_tick = {int(r.tick_id): r for r in rows.itertuples()}
        verified = set()
        with ledger.open(encoding="utf-8") as stream:
            for line in stream:
                c = json.loads(line)
                tick = c["tick_id"]
                if tick not in by_tick:
                    continue
                r = by_tick[tick]
                u = next(j for j in c["per_joint_results"] if j["name"] == "gripper")
                io = c["device_io_evidence"]["command_feedback_group"]["commands"]["gripper"]
                if not (
                    c["run_uid"] == episode.run_uid
                    and tick not in verified
                    and c["feedback_stage"] == "force_feedback"
                    and c["gripper_action_source"] == "teacher"
                    and c["teacher_active"]
                    and c["label_valid"]
                    and c["action_label_valid"]
                    and not c["safety_override"]
                    and not c["clip_flags"]
                    and not c["deadline_miss"]
                    and c["send_status"] == "submitted"
                    and u["status"] == "success"
                    and c["q_sent_deg"] == u["submitted_deg"] == r.q_sent_deg
                    and c["q_prev_sent_deg"] == r.q_prev_sent_deg
                    and c["decision_anchor_ns"] == r.decision_anchor_ns
                    and io["submission"] == "complete"
                    and c["force_target_effective_N"] == r.target_N == c["force_target_requested_N"]
                    and c["decision_anchor_ns"]
                    <= io["write_completed_ns"]
                    == r.grip_write_end_ns
                    <= u["send_end_ns"]
                ):
                    raise ValueError(f"Non-Teacher or ambiguous label in {episode.run_uid}/{tick}")
                verified.add(tick)
        if len(verified) != len(rows) or not (rows.current_position_valid & rows.current_force_valid).all():
            raise ValueError("Incomplete verified observations")
        np.testing.assert_allclose(rows.delta_close_deg, rows.u_label_deg_s * rows.dt_control_s, atol=1e-10)
        x = features(b)
        arrays.append(x)
        labels.append(
            pd.DataFrame(
                {
                    "run_uid": episode.run_uid,
                    "tick_id": rows.tick_id,
                    "split": episode.split,
                    "target_N": rows.target_N,
                    "phase": rows.stage,
                    "contact": rows.contact,
                    "event_id": rows.event_id,
                    "supported": rows.event_supported,
                    "returned": rows.event_returned_to_band,
                    "delta_deg": rows.delta_close_deg,
                    "object_id": rows.object_id,
                    "grip_rx_ns": rows.grip_rx_ns,
                    "anchor_ns": rows.decision_anchor_ns,
                    "q_raw_deg": rows.q_measured_deg,
                    "q_sent_raw_deg": rows.q_sent_deg,
                    "q_prev_raw_deg": rows.q_prev_sent_deg,
                    "close_sign": rows.close_sign,
                }
            )
        )
        checks.append(
            {
                "run_uid": episode.run_uid,
                "episode_uid": episode.episode_uid,
                "split": episode.split,
                "object_id": rec["object_id"],
                "gain": rec["gain_id"],
                "target_N": rec["target_N"],
                "frames": len(t),
                "native": len(episode.native),
                "labels": len(rows),
                "no_contact": int((~rows.contact).sum()),
                "reset": int((t.feedback_stage == "reset").sum()),
                "reused_joint": int(t.grip_reused.sum()),
                "qualified_recovery": int(
                    (
                        rows.event_supported
                        & rows.event_returned_to_band
                        & rows.stage.isin(["underforce_recovery", "overforce_correction"])
                    ).sum()
                ),
                "candidate_rate_check_deg": float(
                    abs(rows.delta_close_deg - rows.u_label_deg_s * rows.dt_control_s).max()
                ),
                "mean_hz": rec["decision_hz"],
                "raw_hz": rec["native_hz"],
                "unobserved_rows": len(rec["excluded_control_rows"]),
            }
        )
    checked_cache(
        directory,
        np.vstack(arrays),
        pd.concat(labels),
        {
            "source": "pilot",
            "runs": checks,
            "contract_sha256": sha256_file(source_root / CONTRACT_PATH),
            "artifacts": identities,
            "elapsed_s": time.perf_counter() - started,
        },
    )
    pd.DataFrame(checks).to_csv(directory / "grasps.csv", index=False)


def synthetic(root, directory, *, source="sim"):
    """Simulated feedback labels come from advance(), including real motion bounds."""
    started = time.perf_counter()
    _, bench_cfg, _ = benchmark_inputs()
    fixed = fixed_spec(root)
    arrays, labels, runs = [], [], []
    by_family = None
    family = source == "family"
    if source not in ("family", "sim", "recovery", "adaptive"):
        raise ValueError("Unknown demonstration source")
    if family:
        from fv04_bench import ROOT

        by_family = json.loads((ROOT / bench_cfg["stage8_gain_file"]).read_bytes())["selected"]
    for split, cases in (("train", scenarios("demonstrations")), ("dev", development())):
        if source == "recovery" and split == "train":
            # Replace half the trajectories under the same contact laws. Slower servo travel
            # creates examples of recovery from a large gap between reference and measured angle.
            cases = [
                replace(
                    c,
                    profile=replace(
                        c.profile,
                        max_speed_deg_s=0.72 * c.profile.max_speed_deg_s,
                        name=c.profile.name + "_slow",
                    ),
                )
                if c.seed in (313, 515, 717)
                else c
                for c in cases
            ]
        plant = ContactBatch(cases, SETTINGS)
        n = plant.size
        gains = np.tile(fixed, (n, 1))
        if family:
            gains = np.asarray([[by_family[c.profile.family][k] for k in ("kp", "ki")] for c in cases])
        teacher = IncrementalIP(gains)
        multiplier = []
        if source == "adaptive":
            spec = json.loads((root / "classics.json").read_bytes())
            teacher = controller("adaptive", n, spec)
            gains = np.tile(spec["adaptive"], (n, 1))
        history = []
        increments = []
        proposals = []
        stages = []
        settled = np.zeros(n, dtype=bool)
        dwell = np.zeros(n, dtype=int)
        for tick in range(SETTINGS.ticks):
            b = plant.observation()
            current = b.force_now.mean(1)
            dwell = np.where(abs(current - b.target_n) <= bench_cfg["band_N"], dwell + 1, 0)
            settled |= (dwell - 1) * DT >= bench_cfg["dwell_s"]
            stages.append(phase(tick, b.target_n, current, settled))
            x = features(b)
            history.append(x)
            proposal = teacher(b)
            if source == "adaptive":
                multiplier.append(teacher.ip.ki / teacher.base[1])
            before = b.prev_command_close_deg.copy()
            result = plant.advance(proposal)
            if not plant.active.all():
                raise ValueError("A protection stop prevents a complete demonstration")
            np.testing.assert_allclose(result["reference"] - before, result["delta"], atol=1e-10)
            increments.append(result["delta"])
            proposals.append(proposal)
        hist = np.stack(history, axis=1)
        y = np.stack(increments, axis=1)
        proposed = np.stack(proposals, axis=1)
        for i, c in enumerate(cases):
            uid = f"{c.profile.name}-{c.target_n:g}-{c.pulse_sign}-{c.seed}"
            runs.append(
                {
                    "run_uid": uid,
                    "profile": c.profile.name,
                    "target_N": c.target_n,
                    "pulse": c.pulse_sign,
                    "seed": c.seed,
                    "split": split,
                    "accepted": len(y[i]),
                    "limited": int((abs(y[i] - proposed[i]) > 1e-9).sum()),
                    "gains": gains[i].tolist(),
                    "max_speed_deg_s": c.profile.max_speed_deg_s,
                    "gain_changes": int(np.count_nonzero(abs(np.asarray(multiplier)[:, i] - 1) > 1e-10))
                    if multiplier
                    else 0,
                }
            )
            labels.append(
                pd.DataFrame(
                    {
                        "run_uid": uid,
                        "tick_id": np.arange(SETTINGS.ticks),
                        "split": split,
                        "target_N": c.target_n,
                        "phase": np.asarray(stages)[:, i],
                        "pulse": c.pulse_sign,
                        "delta_deg": y[i],
                        "proposal_deg": proposed[i],
                        "profile": c.profile.name,
                        "seed": c.seed,
                    }
                )
            )
        arrays.append(hist.reshape(-1, len(COLUMNS)))
    checked_cache(
        directory,
        np.vstack(arrays),
        pd.concat(labels),
        {
            "source": source,
            "gains": fixed,
            "privileged_teacher": family,
            "runs": runs,
            "elapsed_s": time.perf_counter() - started,
        },
    )
