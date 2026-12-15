"""Prepare and audit the independent arm-stationary I-P teacher series. Never arm during preparation."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch
from fv04_bench import ROOT, TASK, revision
from fv04_bottles_audit import window_checks
from fv04_observed import read
from fv04_regrasp import (
    GOALS,
    PASSIVE,
    assemble,
    exclusive,
    fake,
    mock_ready,
    pin_sources,
    readiness,
    unchanged,
)
from fv04_unload import rehearse_returns, verify_fixtures

from lerobot.force_student.fv04_station import (
    D02_READ,
    D14_OBSERVATION,
    D20_OBSERVATION,
    DEMO_BLOCKS,
    DEMO_LAW,
    DEMO_PROFILE,
    DEMO_PURPOSE,
    DEMO_START,
    FIXED_PLACEMENT,
    RETURN_LIMITS,
    check_return_read,
    cycle_index,
    demo_group,
    demo_order,
    digest,
)
from lerobot.force_student.pilot_data import sha256_file

LAST_48 = "1b44d6720db9770eb0390dc33e66cf01913b57696ca24173c3610a294f0dfddf"


def frozen_table():
    """Keep original roles and order within a bottle and split. Template S labels do not count placements."""
    file = TASK / "next/teacher.csv"
    with file.open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    rows = demo_order()
    for row, x in zip(rows, records, strict=True):
        if (
            row["number"] != int(x["number"])
            or row["station"] != x["attempt"]
            or row["slot"] != x["object_slot"]
            or row["target_N"] != GOALS[x["target_slot"]]
            or row["allocation_slot"] != x["session_slot"]
            or row["split"] != x["split"]
            or x["method"] != "teacher"
            or x["status"] != "planned_only"
        ):
            raise ValueError("Different Teacher template")
    return {
        "code": revision(),
        "purpose": DEMO_PURPOSE,
        "methods": {"fixed": list(DEMO_LAW)},
        "profile": DEMO_PROFILE,
        "targets": GOALS,
        "source_template": sha256_file(file),
        "order": rows,
        "tune": digest([DEMO_PROFILE, DEMO_LAW]),
        "physical": False,
        "independent_check": PASSIVE,
        "series_allowed": FIXED_PLACEMENT,
        "return_limits": RETURN_LIMITS,
        "passive_duration_s": 1.5,
        "initial": {k: list(v) for k, v in DEMO_START.items()},
        "placements": list(DEMO_BLOCKS),
        "protocol": sha256_file(TASK / "next/TEACHER.md"),
    }


def fixtures(desktop, root, frozen):
    """One wall-clock no-motor window per unique control contract. Never substitute target, handoff or gains."""
    out = []
    for row in demo_order():
        *_, info = assemble(desktop, root, frozen / row["station"], row)
        proof = mock_ready(frozen, row, info)
        out.append({"station": row["station"], "fixture": proof.parent.name, "ready": sha256_file(proof)})
    return {"physical": False, "code": revision(), "rows": out}


def prepare(desktop, root, frozen):
    """Test the four unique configurations and the shared opening procedure without any instruments."""
    lock = frozen_table()
    unchanged(lock["code"])
    pin_sources(desktop, root)
    frozen.mkdir(parents=True, exist_ok=False)
    exclusive(frozen / "lock.json", lock)
    results = []
    seen = set()
    for row in lock["order"]:
        key = (row["slot"], row["target_N"])
        if key in seen:
            continue
        seen.add(key)
        dest = frozen / row["station"]
        res = fake(desktop, root, dest, row)
        ref = sha256_file(dest / "execution.json")
        item = {
            **row,
            "receipt": ref,
            "contract": digest(res["controller"]),
            "window": res["window_pass"],
            "passed": res["force_pass"],
        }
        results.append(item)
        print("fixture", row["station"], key, res["window_pass"], res["force_pass"], flush=True)
    exclusive(frozen / "through_24.json", {"lock": sha256_file(frozen / "lock.json"), "receipts": results})
    rehearse_returns(desktop, root, frozen)
    validate_fixtures(desktop, root, frozen)


def validate_fixtures(desktop, root, frozen):
    """Check all four raw sources including any supplemental rehearsal before binding repeated rows."""
    if read(frozen / "lock.json") != frozen_table():
        raise ValueError("Changed table")
    manifest = fixtures(desktop, root, frozen)
    seen = set()
    for item in demo_order():
        check = manifest["rows"][item["number"] - 1]
        if check["ready"] in seen:
            continue
        seen.add(check["ready"])
        _, _, _, _, info = assemble(desktop, root, frozen / item["station"], item)
        d = mock_ready(frozen, item, info).parent
        result = window_checks(
            root, d, item["slot"], item["target_N"], "fixed", 1, physical=False, development="demonstration"
        )
        if not result["complete"] or result["ip_verified"] != result["accepted"] or result["accepted"] <= 0:
            raise ValueError("Incomplete demonstration rehearsal")
    if len(seen) != 4:
        raise ValueError("Unexpected number of contracts")
    verify_fixtures(frozen)
    unchanged(manifest["code"])
    exclusive(frozen / "reviewed.json", manifest)
    print("verified 4 sources, 24 planned attempts; not connected", flush=True)


def interrupted_a(root):
    """Authenticate the sealed first six rows and the no-start event, without clearing the stop."""
    from fv04_cycles import inspect

    site = root / "teacher25/train-A"
    observation = site / "observation-stopped.json"
    if sha256_file(observation) != D14_OBSERVATION:
        raise ValueError("Different observed stop")
    note = read(observation)
    old = read(site / "onsite.json")
    rows = demo_group(old, read(site / "lock.json"))
    unused = rows[-1]
    if (
        any(sha256_file(site / name) != h for name, h in note["evidence"].items())
        or not (site / "STOP").is_file()
        or (site / "completed.json").exists()
        or note["closed"] != [r["station"] for r in rows[:6]]
        or note["unattempted"] != [unused["station"]]
        or old["order"] != rows
        or note["placement_id"] != old["placement_id"]
        or not note["normal"]
        or not note["unloaded"]
        or note["intervention"] is not False
        or any((site / q).exists() for q in ("D16", "D14/reviewed.json", "D14/opening-01"))
        or read(site / "fault.json")["row"] != rows[-2]
        or rows[-2]["station"] != "D14"
        or read(site / "running.json")["scope"] != digest(old)
        or old["previous_sha256"] != LAST_48
        or sha256_file(root / "bottles/fixed-A-02/completed.json") != LAST_48
    ):
        raise ValueError("Unsealed or already attempted continuation")
    folder = site / "D14"
    decision = read(folder / "physical-01/execution.json")
    end = decision["shutdown"]
    if (
        decision["outcome"] != "not_started"
        or decision["failure"] != "ValueError('Grant shorter than approach and hold')"
        or decision["rows"]
        or decision["native"] != 1
        or end["owner_start_attempted"] is not False
        or not end["transport_closed"]
        or decision["score"]["accepted"]
        or any(
            sha256_file(folder / "physical-01/trace" / k) != v for k, v in decision["stream_sha256"].items()
        )
    ):
        raise ValueError("D14 was not a no-command startup rejection")
    for file in ("open-passive.json", "post-stop.json"):
        check_return_read(read(folder / file), decision["controller"]["settings_sha256"], ending=True)
    verified = [inspect(root, site, r, old) for r in rows[:6]]
    if len({r["run_uid"] for r in verified}) != 6 or any(
        r["ip_verified"] != r["accepted"] or r["student_verified"] for r in verified
    ):
        raise ValueError("Different interrupted series")
    return observation, old, verified


def stopped_b_read(root):
    """Keep the first B pre-check outside the grip count. A started command cannot qualify."""
    site = root / "teacher25r/train-B"
    row = site / "D02"
    source = row / "open-passive.json"
    prior = read(site / "onsite.json")
    act = read(site / "fault.json")
    if (
        not (site / "STOP").is_file()
        or (site / "completed.json").exists()
        or [p.name for p in site.glob("D??")] != ["D02"]
        or {f.name for f in row.iterdir()}
        != {"approval.json", "local-ready.json", "open-passive.json", "isolated-mock"}
        or sha256_file(site / "onsite.json")
        != "613619805f8fc142437a02b75d9af4bd105c551aa6542f03311e2b705d0ad265"
        or sha256_file(site / "fault.json")
        != "abb81b8df76b29b6770004f9fc4be563fc2d1bf351d9144119b1bb830a78e653"
        or sha256_file(source) != D02_READ
        or act["row"] != demo_order()[1]
        or prior["previous_sha256"] != sha256_file(site.parent / "train-A/observation.json")
        or read(site / "running.json")["scope"] != digest(prior)
    ):
        raise ValueError("Missing D02 read-only stop")
    measured = read(source)
    if (
        measured["motor_commands"]
        or not measured["final_disabled_observed"]
        or not measured["force_resources_released"]
        or not measured["angle_resources_released"]
        or not all(x["is_valid"] and max(map(abs, x["values"].values())) < 0.1 for x in measured["raw_force"])
    ):
        raise ValueError("Unexpected motor or contact in the first B pre-check")
    return prior


def stopped_dev_b(root):
    """Two original B development visits. The second is an interrupted score with no commanded return."""
    from fv04_cycles import inspect
    from fv04_regrasp import handoff

    site = root / "teacher25b/dev-B"
    p = site / "observation-stopped.json"
    if sha256_file(p) != D20_OBSERVATION:
        raise ValueError("Unexpected D20 field observation")
    note = read(p)
    batch = read(site / "onsite.json")
    fault = read(site / "fault.json")
    rows = demo_group(batch, read(site / "lock.json"))
    if (
        not (site / "STOP").is_file()
        or rows != batch["order"]
        or fault["row"] != rows[1]
        or [r["station"] for r in rows] != ["D19", "D20", "D21", "D22"]
        or batch["previous_sha256"] != sha256_file(previous_batch(root, site, batch))
        or note["placement_id"] != batch["placement_id"]
        or not note["unchanged_fixture"]
        # The later passive check contradicts the initial unload report. Only the in-window observation applies.
        or not note["normal"]
        or note["intervention"] is not False
        or {f.name for f in site.glob("D??")} != {"D19", "D20"}
        or any((site / f).exists() for f in ("completed.json", "D20/reviewed.json", "D20/opening-01"))
        or any(sha256_file(site / f) != v for f, v in note["evidence"].items())
        or digest(batch) != read(site / "running.json")["scope"]
    ):
        raise ValueError("Different original D20 ledger")
    prior = inspect(root, site, rows[0], batch)
    d = site / "D20"
    fields = window_checks(
        root, d / "physical-01", "B", 3.0, "fixed", 1, physical=True, development="demonstration"
    )
    evidence = {
        "batch": batch["authority_id"],
        "checked_ns": fault["when"],
        "machine_verified": False,
        "closed_sha256": sha256_file(d / "closed.json"),
    }
    fields.update(handoff(d, rows[1], batch, interrupted_hold=evidence))
    if (
        not prior["passed"]
        or fields["complete"]
        or fields["passed"]
        or fields["accepted"] != fields["ip_verified"]
        or fields["accepted"] != 149
        or fields["run_uid"] == prior["run_uid"]
        or fields["coverage"] >= 0.1
    ):
        raise ValueError("Unexpected control or scoring evidence")
    return p, batch, fields


def previous_batch(root, base, batch):
    """A completed and separately observed placement is needed before changing bottle or split."""
    group = batch["demo_group"]
    i = DEMO_BLOCKS.index(group)
    if base.parent == root / "teacher25c":
        observation, old, _ = stopped_dev_b(root)
        if (
            group != "dev-B"
            or old["placement_id"] != batch["placement_id"]
            or batch.get("continuation_after") != D20_OBSERVATION
            or batch["authority_id"] == old["authority_id"]
            or batch["new_physical_setup"] is not False
        ):
            raise ValueError("Unapproved restart after D20")
        return observation
    if not i and base.parent == root / "teacher25r":
        p, old, _ = interrupted_a(root)
        if (
            batch.get("continuation_after") != D14_OBSERVATION
            or old["placement_id"] != batch["placement_id"]
            or old["authority_id"] == batch["authority_id"]
            or batch["new_physical_setup"] is not False
        ):
            raise ValueError("D16 requires the same placement and its own permission")
        return p
    if not i:
        p = root / "bottles/fixed-A-02/completed.json"
        if sha256_file(p) != LAST_48 or read(p)["total"] != 48 or (p.parent / "STOP").exists():
            raise ValueError("V series closure is unverified")
        return p
    prev = base.parent / DEMO_BLOCKS[i - 1]
    if group == "train-B" and base.parent == root / "teacher25b":
        rejected = stopped_b_read(root)
        if (
            batch.get("first_read") != D02_READ
            or batch["placement_id"] != rejected["placement_id"]
            or batch["authority_id"] == rejected["authority_id"]
        ):
            raise ValueError("Require a distinct recheck for the observed B placement")
        prev = root / "teacher25r/train-A"
    p = prev / "observation.json"
    status = read(p)
    old = read(prev / "onsite.json")
    audit = read(prev / "completed.json")
    if (
        old["placement_id"] == batch["placement_id"]
        or old["authority_id"] == batch["authority_id"]
        or old["demo_group"] != prev.name
        or (prev / "STOP").exists()
        or status["completed"] != sha256_file(prev / "completed.json")
        or audit["scope"] != digest(old)
        or status["normal"] is not True
        or status["intervention"] is not False
        or status["unloaded"] is not True
        or not status["source"].strip()
        or audit["total"] != len(old["order"])
    ):
        raise ValueError("Unconfirmed prior session")
    return p


def verify_demo(desktop, root, frozen, base):
    """Before connecting check the one-shot operator scope, frozen controller and previous placement."""
    if (base / "operator-correction.json").is_file():
        raise ValueError("Operator paused the experiment under residual load")
    batch = readiness(base, frozen / "lock.json", True)
    unchanged(batch["code"])
    lock = read(frozen / "lock.json")
    rows = demo_group(batch, lock)
    if (
        batch["demo_group"] != "dev-B"
        or [r["station"] for r in rows] != ["D21", "D22"]
        or base != root / "teacher25c" / batch["demo_group"]
        or frozen != root / "teacher25c" / "frozen"
        or batch["order"] != rows
        or batch["code"] != lock["code"]
        or lock != frozen_table()
        or batch["previous_sha256"] != sha256_file(previous_batch(root, base, batch))
        or (base / "running.json").exists()
        or list(base.glob("D??"))
        or (base / "completed.json").exists()
        or (base / "fault.json").exists()
        or (base / "STOP").exists()
        or batch["run_sha256"] != sha256_file(base / "start.json")
        or batch["rehearsal_check"] != sha256_file(frozen / "reviewed.json")
        or batch["opening_rehearsal"] != verify_fixtures(frozen)
        or read(frozen / "reviewed.json") != fixtures(desktop, root, frozen)
    ):
        raise ValueError("No matching unused Teacher placement and software receipts")
    pin_sources(desktop, root)
    exclusive(
        base / "running.json",
        {"scope": digest(batch), "launch": batch["run_sha256"], "started_ns": time.perf_counter_ns()},
    )
    if cycle_index(base, batch, lock, rows[0]) != 0:
        raise ValueError("Unexpected start row")
    return batch


def check_placement(root, base, batch):
    """Audit every active receipt. Force accuracy is not used to decide whether a row may be repeated."""
    from fv04_cycles import inspect

    lock = read(base / "lock.json")
    rows = demo_group(batch, lock)
    if (
        batch["order"] != rows
        or sha256_file(base / "lock.json") != batch["lock"]
        or (base / "STOP").exists()
        or len(list(base.glob("D??"))) != len(rows)
        or batch["previous_sha256"] != sha256_file(previous_batch(root, base, batch))
    ):
        raise ValueError("Incomplete or changed placement")
    data = [inspect(root, base, item, batch) for item in rows]
    if (
        any(
            len({z[key] for z in data}) != len(data)
            for key in ("run_uid", "grasp_id", "local_id", "opening_sha256")
        )
        or any(x["accepted"] != x["ip_verified"] or x["student_verified"] for x in data)
        or any(u["observed_ns"] >= v["ready_ns"] for u, v in zip(data, data[1:], strict=False))
    ):
        raise ValueError("Unexpected controller or reused attempt")
    return {
        "scope": digest(batch),
        "total": len(rows),
        "group": batch["demo_group"],
        "force_pass": sum(int(r["passed"]) for r in data),
        "accepted": sum(r["accepted"] for r in data),
        "control": [r["receipt"] for r in data],
        "opening": [r["opening_sha256"] for r in data],
        "single_placement": True,
        "source": "fixed_ip",
        "arm_motion": False,
        "teacher_gains": list(DEMO_LAW),
    }


def checkpoint_demo(root, base, batch):
    """Archive one verified placement separately from the later manual observation."""
    summary = check_placement(root, base, batch)
    exclusive(base / "completed.json", summary)
    return summary


def main():
    """No physical connection in prepare, check or audit."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "check", "audit", "supervise"])
    p.add_argument("--desktop", type=Path, required=True)
    p.add_argument("--group", choices=DEMO_BLOCKS)
    args = p.parse_args()
    root = ROOT / "outputs/fv04"
    if args.mode == "supervise" and __name__ == "__main__":
        p.error("Start with fv04_teacher_entry.py to isolate Windows acquisition imports")
    frozen = root / "teacher25c/frozen"
    desktop = args.desktop.resolve()
    torch.set_num_threads(1)
    if args.mode == "prepare":
        stopped_dev_b(root)
        prepare(desktop, root, frozen)
    elif args.mode == "check":
        validate_fixtures(desktop, root, frozen)
    else:
        if not args.group:
            p.error("One verified group is required")
        site = frozen.parent / args.group
        if args.mode == "audit":
            verified = check_placement(root, site, read(site / "onsite.json"))
            if verified != read(site / "completed.json"):
                raise ValueError("Different completion")
            print(verified)
        else:
            from fv04_cycles import display

            display(desktop, root, frozen, site, demo=True)


if __name__ == "__main__":
    main()
