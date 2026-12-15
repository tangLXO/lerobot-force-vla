"""Use only purpose-bound, qualified position increments of the new stationary Teacher trials."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import ROOT, revision, save_json
from fv04_bottles_audit import window_checks
from fv04_data import checked_cache, load_cache
from fv04_observed import read
from fv04_regrasp import handoff
from fv04_teacher_station import check_placement, interrupted_a, stopped_dev_b
from fv04_transfer import events
from fv04_unload import review_opening

from lerobot.force_student.fv04 import features
from lerobot.force_student.fv04_online import History, successful_write
from lerobot.force_student.fv04_station import (
    D20_OBSERVATION,
    DEMO_BLOCKS,
    DEMO_LAW,
    DEMO_PROFILE,
    DEMO_PURPOSE,
    check_start_read,
    demo_group,
    demo_order,
    digest,
)
from lerobot.force_student.pilot_data import sha256_file

SOURCE = "supported_teacher_25"


def encode(rows, raw, item, uid):
    """Reconstruct each decision from eligible arrivals and its strictly preceding reference."""
    x, y = [], []
    aligned = False
    history = History()
    order = np.array([t[1] for t in raw])
    if (
        not len(raw)
        or np.any(np.diff(order) <= 0)
        or any(b[0] != a[0] + 1 for a, b in zip(raw, raw[1:], strict=False))
    ):
        raise ValueError("Non-contiguous or ambiguous force samples")
    goal = item["target_N"]
    previous = None
    since = None
    settled = False
    bad = Counter()
    reset = None
    for row in rows:
        if "fv04" not in row:
            continue
        if row["run_uid"] != uid or row.get("student_prediction") or row.get("rl") or row.get("adaptive_ip"):
            raise ValueError("Foreign prediction or source in demonstration")
        history.observe(row)
        stage = row["feedback_stage"]
        if row["phase"] == "FAULT":
            if row["send_status"] == "submitted":
                raise ValueError("Faulted feedback write")
            bad["terminal"] += 1
            continue
        sent = successful_write(row)
        if stage == "reset":
            if (
                reset is not None
                or sent is None
                or row["gripper_action_source"] != "transition"
                or row["teacher_active"]
                or row["delta_i_deg"]
                or row["delta_p_deg"]
                or row["delta_contact_deg"] > 0
                or row["safety_override"]
                or not row["contact_estimate_valid"]
            ):
                raise ValueError("Invalid reset")
            reset = row
            aligned = True
        if stage != "force_feedback":
            if aligned and stage != "reset":
                raise ValueError("Unexpected transition")
            bad[str(stage)] += 1
        else:
            if (
                not aligned
                or sent is None
                or previous is None
                or row["close_sign"] != 1
                or row["phase"] != "FORCE_TRACK"
                or row["phase_before"] != "FORCE_TRACK"
                or row["controller_algorithm"] != "fixed_ip"
                or row["gripper_action_source"] != "fixed_ip"
                or row["teacher_active"]
                or row["label_valid"]
                or not row["action_label_valid"]
                or row["fv04"]["source"] != "fixed_ip"
                or row["fv04"]["shadow"]
                or row.get("action_sources", {}).get("gripper.pos") != "fixed_ip"
                or row["submitted_action"].get("gripper.pos") != row["q_sent_deg"]
                or row["safety_override"]
                or row["force_target_effective_N"] != goal
                or row["force_target_requested_N"] != goal
                or not row["force_valid"]
                or not row["feedback_valid"]
                or row["q_prev_sent_deg"] != previous["q_sent_deg"]
                or row["prev_successful_tick_id"] != previous["tick_id"]
                or not successful_write(previous)
                < row["decision_anchor_ns"]
                <= row["send_start_ns"]
                <= sent
                < row["fv04"]["expires_ns"]
            ):
                raise ValueError("Not a qualified independent I-P increment")
            t = row["decision_anchor_ns"]
            low, high = order.searchsorted([t - 200_000_000, t], side="right")
            stream = [z for z in raw[low:high] if z[2] <= t]
            xi = features(history.batch(row, stream))[0]
            yi = row["close_sign"] * (row["q_sent_deg"] - row["q_prev_sent_deg"])
            np.testing.assert_allclose(
                [xi[0], xi[1], xi[8], yi],
                [row["force_left_N"], row["force_right_N"], goal, row["dt_control_s"] * row["u_label_deg_s"]],
                atol=1e-6,
                rtol=0,
            )
            e = row["force_mean_N"] - goal
            if abs(e) <= 0.25:
                since = t if since is None else since
                settled |= t - since >= 400_000_000
            else:
                since = None
            phase = (
                "loading"
                if not settled
                else "stable_hold"
                if since is not None
                else "underforce_recovery"
                if e < 0
                else "overforce_correction"
            )
            if row["clip_flags"] or abs(row["q_candidate_deg"] - row["q_after_safety_deg"]) > 1e-8:
                bad["clipped"] += 1
            else:
                x.append(xi)
                y.append(
                    {
                        "run_uid": uid,
                        "station": item["station"],
                        "split": item["split"],
                        "tick_id": row["tick_id"],
                        "phase": phase,
                        "target_N": goal,
                        "delta_deg": yi,
                        "q_raw_deg": row["q_measured_deg"],
                        "q_sent_raw_deg": row["q_sent_deg"],
                        "q_prev_raw_deg": row["q_prev_sent_deg"],
                        "close_sign": row["close_sign"],
                        "anchor_ns": t,
                        "write_ns": sent,
                        "demo_label_valid": True,
                        "controller": "fixed_ip",
                        "slot": item["slot"],
                        "gain_source": "ForceTeacher_2_25",
                    }
                )
        history.commit(row)
        if sent is not None:
            previous = row
    if not y or reset is None:
        raise ValueError("No authorized reference transitions")
    return np.stack(x), pd.DataFrame(y), dict(bad)


def audit_placement(root, group, series="teacher25r"):
    """Require the declared split and placement, prior successful closure and a separate operator observation."""
    site = root / series / group
    batch = read(site / "onsite.json")
    lock = read(site / "lock.json")
    rows = demo_group(batch, lock)
    if (
        group != batch["demo_group"]
        or batch["order"] != rows
        or lock["order"] != demo_order()
        or batch["purpose"] != DEMO_PURPOSE
        or lock["profile"] != DEMO_PROFILE
        or batch["code"] != lock["code"]
        or (site / "fault.json").exists()
        or (site / "STOP").exists()
        or sha256_file(site / "lock.json") != sha256_file(root / series / "frozen/lock.json")
        or sha256_file(root / series / "frozen/reviewed.json") != batch["rehearsal_check"]
        or sha256_file(root / series / "frozen/opening.json") != batch["opening_rehearsal"]
        or read(site / "running.json")["scope"] != digest(batch)
        or read(site / "completed.json") != check_placement(root, site, batch)
    ):
        raise ValueError("Unverified demonstration or changed placement")
    note = read(site / "observation.json")
    if not (
        note["completed"] == sha256_file(site / "completed.json")
        and note["normal"] is True
        and note["intervention"] is False
        and note["unloaded"] is True
        and note["source"].strip()
    ):
        raise ValueError("Unconfirmed demonstration outcome")
    return rows, batch


def trajectory(root, d, item, batch):
    """Validate every enabled field, signed I-P action and closure separately from supervision quality."""
    verified = handoff(d, item, batch)
    verified.update(review_opening(d))
    verified.update(
        window_checks(
            root,
            d / "physical-01",
            item["slot"],
            item["target_N"],
            "fixed",
            item["cycle"],
            physical=True,
            development="demonstration",
        )
    )
    data = read(d / "physical-01/execution.json")
    man = data["controller"]
    if (
        man["profile"] != DEMO_PROFILE
        or not data["physical"]
        or data["identity"]["method"] != "fixed_ip"
        or man["method"] != "fixed"
        or man["slot"] != item["slot"]
        or man["target_N"] != item["target_N"]
        or (man["teacher"]["kp_deg_per_N"], man["teacher"]["ki_deg_per_N_s"]) != DEMO_LAW
        or man["adaptive"] is not None
        or data["score"]["intervention"]
        or not verified["complete"]
        or verified["accepted"] != verified["ip_verified"]
    ):
        raise ValueError("Mismatched demonstration law or receipts")
    check_start_read(read(d / "open-passive.json"), man["settings_sha256"], batch, item)
    label = {
        "station": item["station"],
        "instance": item["slot"],
        "target_N": item["target_N"],
        "run_uid": verified["run_uid"],
        "grasp_uid": verified["grasp_id"],
        "split": item["split"],
        "session": batch["placement_id"],
        "placement": batch["demo_group"],
        "version": verified["version"],
        "source": verified["receipt"],
        "opening": verified["opening_sha256"],
        "submitted": verified["accepted"],
        "passed": verified["passed"],
        "band": verified["band"],
        "mae_N": verified["mae_N"],
        "diagnostic_N": verified["diagnostic_N"],
        "peak_left": verified["peak_left"],
        "peak_right": verified["peak_right"],
        "build_ms": verified["build_ms"],
        "labels": 0,
    }
    if not verified["passed"]:
        return label, None, None
    rows, raw, manifest = events(d / "physical-01/trace")
    if manifest["run_uid"] != verified["run_uid"]:
        raise ValueError("Foreign source")
    x, table, excluded = encode(rows, raw, item, verified["run_uid"])
    if len(x) + excluded.get("clipped", 0) != verified["accepted"]:
        raise ValueError("Unaccounted label")
    label["labels"] = len(table)
    label["excluded"] = excluded
    t = table.assign(
        session=batch["placement_id"],
        episode_uid=item["station"],
        grasp_uid=verified["grasp_id"],
        instance=item["slot"],
        object_id=man["runtime"]["object_id"],
        grasp_point="body" if item["slot"] == "A" else "broad_faces",
    )
    return label, x, t


def rejected_start(root, site, batch):
    """Preserve the refusal as a consumed attempt with no action and no scored force samples."""
    d = site / "D14"
    report = read(d / "physical-01/execution.json")
    meta = read(d / "physical-01/trace/manifest.json")
    ctx = meta["metadata"]["fv04_comparison_context"]
    target = ctx["target"]["target_force_N"]
    if (
        report["rows"]
        or report["outcome"] != "not_started"
        or report["shutdown"]["owner_start_attempted"]
        or report["code"] != batch["code"]
        or report["force_pass"]
        or target != 2
        or report["native"] != 1
    ):
        raise ValueError("Wrong rejection")
    return {
        "station": "D14",
        "instance": "A",
        "target_N": target,
        "run_uid": meta["run_uid"],
        "grasp_uid": ctx["stamp"]["attempt"]["grasp"],
        "split": "train",
        "session": batch["placement_id"],
        "placement": "train-A",
        "version": batch["code"],
        "source": sha256_file(d / "physical-01/execution.json"),
        "opening": None,
        "submitted": 0,
        "passed": False,
        "labels": 0,
        "outcome": "not_started",
        "reason": report["failure"],
        "directory": site.relative_to(root).as_posix(),
    }


def rejected_contact(root, site, batch, item):
    """Score failure at the actual first low pair. Never admit later control rows from this visit."""
    _, prior, checked = stopped_dev_b(root)
    if site != root / "teacher25b/dev-B" or prior != batch or item != batch["order"][1]:
        raise ValueError("Different interruption")
    receipt = read(site / "D20/physical-01/execution.json")
    return {
        "station": "D20",
        "instance": "B",
        "target_N": 3.0,
        "run_uid": checked["run_uid"],
        "grasp_uid": checked["grasp_id"],
        "split": "dev",
        "session": batch["placement_id"],
        "placement": "dev-B",
        "version": checked["version"],
        "source": checked["receipt"],
        "opening": None,
        "submitted": checked["accepted"],
        "passed": False,
        "labels": 0,
        "outcome": "incomplete",
        "reason": "first low mean, native sample 237",
        "directory": site.relative_to(root).as_posix(),
        **{k: checked[k] for k in ("band", "mae_N", "diagnostic_N", "build_ms", "peak_left", "peak_right")},
        "counted_coverage": receipt["score"]["primary"]["coverage"],
    }


def loaded_recheck(root):
    """Refuse to interpret the old field note as proof of unloading after the read-only contradiction."""
    base = root / "teacher25c/dev-B"
    path = base / "D21"
    file = path / "open-passive.json"
    observed = read(file)
    prior = read(base / "onsite.json")
    if (
        not (base / "STOP").is_file()
        or (base / "completed.json").exists()
        or {f.name for f in base.glob("D??")} != {"D21"}
        or {f.name for f in path.iterdir()}
        != {"approval.json", "local-ready.json", "isolated-mock", "open-passive.json"}
        or sha256_file(file) != "32bafb7dd570eefa1df08bfdd3b18ccac22f2c10f69148f438dfed7fb9b77141"
        or sha256_file(base / "fault.json")
        != "0f9cda6d0f94ed9a27ba74abd7b64aee78f8bbe78032efae46e9b230ee0dd49e"
        or sha256_file(base / "onsite.json")
        != "79e9b99ce8e0eae7e6eafb4975a22155cbc08c2508c81e006b9d33907da8c9c1"
        or prior["previous_sha256"] != D20_OBSERVATION
        or read(base / "running.json")["scope"] != digest(prior)
        or observed["motor_commands"]
        or not observed["final_disabled_observed"]
        or not observed["angle_resources_released"]
        or not observed["force_resources_released"]
        or len(observed["raw_force"]) != 603
        or min(sum(x["values"].values()) / 2 for x in observed["raw_force"]) < 2.05
    ):
        raise ValueError("Different read-only rejection after D20")
    correction = read(base / "operator-correction.json")
    if (
        sha256_file(base / "operator-correction.json")
        != "318cb2558ed2212000041c7678fe093d7d9faaf1f1e5ad2105f20f9a86336d9e"
        or correction["operator_unloaded"] is not False
        or correction["motion_permitted"] is not False
        or correction["prior_observation_sha256"] != D20_OBSERVATION
        or correction["D21_read_only"] != sha256_file(file)
        or correction["prior_D20_post"] != sha256_file(root / "teacher25b/dev-B/D20/post-stop.json")
    ):
        raise ValueError("Missing corrected operator observation")
    return correction


def authorized_series(root):
    """The resumption changes the launch only. Preserve the interrupted ledger and the original placement."""
    note, old, first = interrupted_a(root)
    origin = note.parent
    if old["code"] != "9e7abd4c72cd5d468b4d41e4434e149523560e72" or len(first) != 6:
        raise ValueError("Different D14 prefix")
    for r in old["order"][:6]:
        yield origin, r, old
    yield origin, old["order"][6], old
    for group in DEMO_BLOCKS:
        if group == "dev-B":
            # D19 had its own verified opening. D20 never opened. The later observation supersedes
            # the old unload claim. No motion or training row is attributed to the D21 read.
            loaded_recheck(root)
            note, old_b, _ = stopped_dev_b(root)
            for r in old_b["order"][:2]:
                yield note.parent, r, old_b
            break
        series = {
            "train-A": "teacher25r",
            "train-B": "teacher25b",
            "dev-A": "teacher25b",
        }[group]
        rows, scope = audit_placement(root, group, series)
        site = root / series / group
        expected = {
            "teacher25r": "b95261e392967bc14f88109aeccb41b9236a7fa6",
            "teacher25b": "6ed8ad64ec0de4110b541478aab84566d2654c98",
        }[series]
        if scope["code"] != expected:
            raise ValueError("Unregistered launch revision")
        if group == "train-A" and (
            scope["placement_id"] != old["placement_id"] or [r["station"] for r in rows] != ["D16"]
        ):
            raise ValueError("Changed setup or retried D14")
        for r in rows:
            yield site, r, scope


def contract_hash(path):
    info = read(path / "physical-01/execution.json")["controller"]
    return digest({k: v for k, v in info.items() if k != "revision"})


def build(root, out):
    """Combine only verified D placements. Never train on V comparison, test fixtures or calibration runs."""
    samples = []
    labels = []
    provenance = []
    for site, r, scope in authorized_series(root):
        folder = site / r["station"]
        if r["station"] == "D14":
            entry = rejected_start(root, site, scope)
        elif r["station"] == "D20":
            entry = rejected_contact(root, site, scope, r)
        else:
            entry, x, frame = trajectory(root, folder, r, scope)
            entry.update(outcome="complete", directory=site.relative_to(root).as_posix())
            if frame is not None:
                samples.append(x)
                labels.append(frame)
        entry["motion_contract"] = contract_hash(folder)
        provenance.append(entry)
        print(r["station"], entry["outcome"], entry["labels"], "labels", flush=True)
    audit = pd.DataFrame(provenance)
    expected = {x["station"] for x in demo_order()}
    unperformed = {"D21", "D22"}
    if (
        audit.run_uid.nunique() != len(audit)
        or audit.grasp_uid.nunique() != len(audit)
        or set(audit.station) != expected - unperformed
        or audit.session.nunique() != len(DEMO_BLOCKS)
        or not audit.groupby("session").split.nunique().eq(1).all()
        or audit.version.nunique() != 3
        or len(audit) != len(expected) - len(unperformed)
        or not audit.groupby(["instance", "target_N"]).motion_contract.nunique().eq(1).all()
    ):
        raise ValueError("Repeated identity, changed version or placement leakage")
    out.mkdir(parents=True, exist_ok=False)
    audit.drop(columns=["excluded"], errors="ignore").to_csv(out / "attempts.csv", index=False)
    keep = [z for z in provenance if z["passed"]]
    save_json(
        out / "audit.json",
        {
            "code": revision(),
            "attempts": provenance,
            "excluded_from_snapshot": sorted(unperformed),
            "partial_dev": True,
        },
    )
    if not labels:
        raise ValueError("No qualifying supervision")
    table = pd.concat(labels, ignore_index=True)
    if table[table.split == "train"].write_ns.max() >= table[table.split == "dev"].anchor_ns.min():
        raise ValueError("Development preceded fitting")
    x = np.concatenate(samples)
    checked_cache(
        out / "data" / SOURCE,
        x,
        table,
        {
            "source": SOURCE,
            "runs": keep,
            "selection_rule": "qualified independent hold and return plus operator confirmation, fixed 2/25 only",
            "attempt_table": sha256_file(out / "attempts.csv"),
            "audit": sha256_file(out / "audit.json"),
        },
    )
    xx, yy, _, _ = load_cache(out / "data" / SOURCE)
    np.testing.assert_array_equal(x, xx)
    np.testing.assert_array_equal(yy, table.delta_deg.to_numpy(dtype=np.float32))
    print(
        audit.groupby(["split", "instance", "target_N"])
        .agg(attempts=("passed", "size"), passed=("passed", "sum"), labels=("labels", "sum"))
        .to_string()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    p.add_argument(
        "--through-d20",
        action="store_true",
        help="Reconstruct a separate snapshot ending at D20. No imputed trials.",
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    build(args.root.resolve(), args.out)
