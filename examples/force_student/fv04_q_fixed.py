"""Continue Q01 in individually bounded, attended fixed placements with automatic verified returns."""

from __future__ import annotations

import time
import uuid

from fv04_bench import revision
from fv04_observed import read
from fv04_regrasp import exclusive, local_read, pin_sources, q_lock, stop_pending, unchanged, verify_ready

from lerobot.force_student.fv04_ds42 import Q_PURPOSE
from lerobot.force_student.fv04_station import (
    EMPTY_RETURN,
    FIXED_PLACEMENT,
    Q05_RELEASE,
    Q07_FAILURE,
    Q07_RELEASE,
    Q09_PRECHECK,
    Q_CURRENT,
    Q_LOW_RULE,
    Q_PENDING,
    Q_PLACEMENTS,
    RETURN_LIMITS,
    check_q_batch,
    cycle_index,
    digest,
    empty_start,
    opening_manifest,
    read_bound,
    verify_q09_read,
)
from lerobot.force_student.pilot_data import sha256_file

FIRST_SITE = "q42-site-20261216-1344"
FIRST_SHUTDOWN = "e8598fb4b6e0b732277ed668c8b6d4fabedd2896d81b4517ac2d4c8f4b7680dd"
STUDY = Q_PLACEMENTS


def segment_dir(root, segment):
    first, last, slot = segment
    directory = Q_CURRENT if first == 8 else STUDY
    return root / directory / f"Q{first:02}-{last:02}-{slot}"


def first(root):
    """The old UI was retired after its one verified opening. Its STOP is permanent."""
    from fv04_cycles import inspect

    base = root / FIRST_SITE
    receipt = base / "retired.json"
    if (
        sha256_file(receipt) != FIRST_SHUTDOWN
        or not (base / "STOP").is_file()
        or {p.name for p in base.glob("Q??")} != {"Q01"}
    ):
        raise ValueError("Missing the original Q01 handoff")
    batch = read_bound(base, read(receipt), "onsite.json", "scope")
    order = read_bound(base, batch, "lock.json", "lock")["order"]
    r = inspect(root, base, order[0], batch)
    if (
        r["station"] != "Q01"
        or r["receipt"] != read(receipt)["control"]
        or r["opening_sha256"] != read(receipt)["opening_sha256"]
        or r["submitted_verified"] != r["accepted"]
    ):
        raise ValueError("Q01 changed")
    return r


def prior(root, segment):
    i = Q_PENDING.index(segment)
    if not i:
        return root / Q_CURRENT / Q07_RELEASE / "completed.json"
    return segment_dir(root, Q_PENDING[i - 1]) / "completed.json"


def register(root, segment, *, authorization, site_confirmation, unit_id, load_history):
    """Register a single already confirmed placement, with no device access and no implicit continuation."""
    if segment not in Q_PENDING[1:] or not all(
        v.strip() for v in (authorization, site_confirmation, unit_id, load_history)
    ):
        raise ValueError("Missing placement, authorization or history")
    first_n, last, slot = segment
    base = segment_dir(root, segment)
    frozen = base.parent / "frozen"
    prev = prior(root, segment)
    lock = read(frozen / "lock.json")
    if lock != q_lock("AB", revision(), fixed=True) or base.exists():
        raise ValueError("Changed version or consumed segment")
    rows = lock["order"][first_n - 1 : last]
    token = {
        "batch": uuid.uuid4().hex,
        "slot": slot,
        "lock": sha256_file(frozen / "lock.json"),
        "prior_sha256": sha256_file(prev),
        "site_confirmation": site_confirmation,
        "when": time.perf_counter_ns(),
    }
    batch = {
        "code": lock["code"],
        "purpose": Q_PURPOSE,
        "mode": FIXED_PLACEMENT,
        "after_stop": Q07_FAILURE,
        "low_force_rule": Q_LOW_RULE,
        "release_sha256": sha256_file(root / Q_CURRENT / Q07_RELEASE / "completed.json"),
        "empty_start_return": EMPTY_RETURN,
        "precheck": Q09_PRECHECK,
        "fixed_slot": slot,
        "through": 48,
        "first": first_n,
        "last": last,
        "max_cycles": len(rows),
        "order": rows,
        "lock": token["lock"],
        "authority_id": token["batch"],
        "authorization_source": authorization,
        "opening_authorization": authorization,
        "site_ready": True,
        "prior_unloaded": True,
        "prior_sha256": token["prior_sha256"],
        "independent_reposition": False,
        "path": base.resolve().as_posix(),
        "unit_id": unit_id,
        "load_history": load_history,
        "site_confirmation": site_confirmation,
        "safety_scope": {
            "fixed_supported": True,
            "hands_clear": True,
            "emergency_stop_staffed": True,
            "operator_present": True,
            "stationary": True,
            "automatic_return_on_normal": True,
        },
        "rehearsal_check": sha256_file(frozen / "reviewed.json"),
        "opening_rehearsal": sha256_file(frozen / "opening.json"),
    }
    check_q_batch(batch, lock)
    base.mkdir(exist_ok=False)
    (base / "lock.json").write_bytes((frozen / "lock.json").read_bytes())
    exclusive(base / "start.json", token)
    exclusive(base / "onsite.json", {**batch, "run_sha256": sha256_file(base / "start.json")})
    return base


def checked_rows(root, base, batch, through):
    """Bind the whole reviewed prefix to physical holds and the independent returns."""
    from fv04_cycles import inspect

    lock = read_bound(base, batch, "lock.json", "lock")
    check_q_batch(batch, lock)
    segment = (batch["first"], batch["last"], batch["fixed_slot"])
    rows = [r for r in batch["order"] if r["number"] <= through]
    if (
        base != segment_dir(root, segment)
        or batch["prior_sha256"] != sha256_file(prior(root, segment))
        or (base / "STOP").exists()
        or (base / "fault.json").exists()
        or read(base / "running.json")["scope"] != digest(batch)
        or {p.name for p in base.glob("Q??")} != {r["station"] for r in rows}
    ):
        raise ValueError("Unresolved Q placement")
    results = [inspect(root, base, row, batch) for row in rows]
    if batch.get("empty_start_return") == EMPTY_RETURN:
        from fv04_unload import review_opening

        d = base / "placement"
        start = read(d / "reviewed.json")
        probe = read_bound(d, start, "placement.json", "placement")
        opened, _ = empty_start(
            probe, read(base / rows[0]["station"] / "physical-01/preflight.json")["settings_sha256"]
        )
        if opened != start["outward"] or start["checked_ns"] >= results[0]["ready_ns"]:
            raise ValueError("No verified empty start")
        if opened:
            review_opening(d)
    if any(r["accepted"] != r["submitted_verified"] for r in results):
        raise ValueError("Q command count differs")
    return results


def earlier(root, segment):
    from fv04_cycles import inspect
    from fv04_q_release import verified_release

    results = [first(root)]
    old = root / "q42-fixed-01/Q02-08-A"
    initial = read(old / "onsite.json")
    results.extend(inspect(root, old, row, initial) for row in initial["order"][:3])
    results.append(verified_release(root, Q05_RELEASE))
    second = root / "q42-fixed-02/Q06-08-A"
    scope = read(second / "onsite.json")
    results.append(inspect(root, second, scope["order"][0], scope))
    results.append(verified_release(root, Q07_RELEASE))
    for previous in Q_PENDING[: Q_PENDING.index(segment)]:
        base = segment_dir(root, previous)
        batch = read(base / "onsite.json")
        summary = read(base / "completed.json")
        results.extend(checked_rows(root, base, batch, previous[1]))
        if (
            summary["total"] != previous[1]
            or summary["scope"] != digest(batch)
            or summary["control"] != [v["receipt"] for v in results]
            or summary["opening"] != [v["opening_sha256"] for v in results]
        ):
            raise ValueError("Different previous Q evidence")
    return results


def verify_fixed(desktop, root, frozen, base, batch):
    """Admit only an unused, matching and verified segment. No hardware work here."""
    segment = (batch["first"], batch["last"], batch["fixed_slot"])
    start = read_bound(base, batch, "start.json", "run_sha256")
    if (
        base != segment_dir(root, segment)
        or frozen != base.parent / "frozen"
        or batch["mode"] != FIXED_PLACEMENT
        or start["site_confirmation"] != batch["site_confirmation"]
        or not start["site_confirmation"].strip()
        or batch["prior_sha256"] != sha256_file(prior(root, segment))
        or list(base.glob("Q??"))
        or any((base / key).exists() for key in ("running.json", "completed.json", "fault.json", "STOP"))
    ):
        raise ValueError("No fresh Q placement")
    verify_ready(desktop, root, frozen, base)
    if batch.get("empty_start_return") == EMPTY_RETURN:
        verify_q09_read(root, sha256_file(desktop / "b601_capture_parameters.json"))
    if len(earlier(root, segment)) != batch["first"] - 1:
        raise ValueError("Unverified prior trials")
    exclusive(
        base / "running.json",
        {"scope": digest(batch), "launch": batch["run_sha256"], "started_ns": time.perf_counter_ns()},
    )
    if cycle_index(base, batch, read(base / "lock.json"), batch["order"][0]) != 0:
        raise ValueError("Wrong start")
    return batch


def prepare_open(supervisor):
    """One pre-grasp read per new placement. If already at the original endpoint, issue no commands."""
    from fv04_unload import outward_once, review_opening

    base, batch = supervisor.base, supervisor.batch
    first_item = batch["order"][0]
    if (
        batch.get("empty_start_return") != EMPTY_RETURN
        or batch.get("precheck") != Q09_PRECHECK
        or first_item["number"] not in (9, 25, 41)
        or list(base.glob("Q??"))
        or cycle_index(base, batch, read(base / "lock.json"), first_item) != 0
    ):
        raise ValueError("Placement already consumed or not authorized")
    unchanged(batch["code"])
    supervisor.row = {"station": "placement"}
    supervisor.state = "placement"
    supervisor.guard()
    d = base / "placement"
    d.mkdir(exist_ok=False)
    live = supervisor.channel()
    probe, _ = pin_sources(supervisor.desktop, supervisor.root)
    supervisor.notify("phase", "换瓶后只读核实七轴失能与双指空载，必要时仅向外回开位")
    stop_pending(base, d, live)
    raw, _ = local_read(probe, supervisor.desktop, d / "placement.json")
    settings = sha256_file(supervisor.desktop / "b601_capture_parameters.json")
    needed, start = empty_start(raw, settings)
    supervisor.guard()
    record = {"placement": sha256_file(d / "placement.json"), "outward": needed, "initial": start}
    if needed:
        request = {
            "id": uuid.uuid4().hex,
            "batch": batch["authority_id"],
            "site": batch["path"],
            "item": first_item,
            "placement": record["placement"],
            "limits": RETURN_LIMITS,
            "settings_sha256": settings,
            "explicit_one_return": True,
            "trigger": EMPTY_RETURN,
            "scope": digest(batch),
            "rehearsal": batch["opening_rehearsal"],
            "when": time.perf_counter_ns(),
        }
        ended = outward_once(
            supervisor.desktop,
            supervisor.root,
            base,
            d,
            {"after_deg": start["deg"]},
            request,
            supervisor.notify,
            live,
        )
        record.update(opening_sha256=opening_manifest(d), state=ended)
    supervisor.guard()
    exclusive(d / "reviewed.json", {**record, "checked_ns": time.perf_counter_ns()})
    if needed:
        review_opening(d)
    supervisor.guard()
    supervisor.live = None
    supervisor.notify("phase", "换瓶后空载开位核验通过。进入原排程，保持夹点净空。")


def review_segment(root, base, batch, count):
    """Keep all force misses. Timing, stop, actor and opening integrity control progression."""
    segment = (batch["first"], batch["last"], batch["fixed_slot"])
    if count != batch["last"] and not (count == 32 and segment == (25, 40, "A")):
        raise ValueError("Unexpected Q boundary")
    results = earlier(root, segment) + checked_rows(root, base, batch, count)
    if (
        [r["number"] for r in results] != list(range(1, count + 1))
        or any(
            len({r[k] for r in results}) != count
            for k in ("run_uid", "grasp_id", "local_id", "opening_sha256")
        )
        or len({r["safety_digest"] for r in results}) != 1
        or any(a["observed_ns"] >= b["ready_ns"] for a, b in zip(results, results[1:], strict=False))
    ):
        raise ValueError("Different placement, timing, trial or safety evidence")
    summary = {
        "total": count,
        "scope": digest(batch),
        "prior_sha256": batch["prior_sha256"],
        "receipts": [
            sha256_file(base / r["station"] / "reviewed.json") for r in batch["order"] if r["number"] <= count
        ],
        "control": [r["receipt"] for r in results],
        "opening": [r["opening_sha256"] for r in results],
        "force_pass": sum(int(r["passed"]) for r in results),
        "failed": [r["station"] for r in results if not r["passed"]],
        "score_incomplete": [r["station"] for r in results if not r["complete"]],
        "submissions": sum(r["accepted"] for r in results),
        "unknown_feedback_writes": sum(r.get("unknown_feedback_writes", 0) for r in results),
        "independent_repositions": False,
    }
    exclusive(base / ("interim.json" if count == 32 else "completed.json"), summary)
    return summary
