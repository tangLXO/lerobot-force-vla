"""A monitored block repeats a single stationary placement. The initial A result stays separate."""

from __future__ import annotations

import time
from pathlib import Path

from lerobot.force_rl.fv05_v3b.common import bound, read, sha

from .fv04_station import check_return_read, digest, opening_manifest, read_bound

FIXED = "v3b_supervised_fixed_placement"
FIELD = Path.home() / "Desktop/lerobot-force-vla/outputs/fv05/v3b/field"
POSITION = "ef67ea76fe1805b5b538fcc0c4b48ff99d84bae6f9b6821e7b94c1c832c0b732"
FAILED_B = "e609e113216192302b7e82bb37f36a8441fccf7fd6632f29836268fd9ec642f8"
INITIAL = "cbb1ce829a946eb4c65b8c120fa0f8da320868c93c0b8aac536ca2d8989d9b7b"
SLOTS = {"B": (4, 7, 8, 11, 12, 15, 16, 17, 18, 23, 24), "A": (2, 5, 6, 9, 10, 13, 14, 19, 20, 21, 22)}
CONDITIONS = (
    "independent_support",
    "hands_clear",
    "supervision",
    "stop_ready",
    "stationary",
    "fixed_bottle",
    "one_return_per_normal_hold",
    "stop_on_fault",
)


def block_path(slot):
    """New blocks have disjoint scopes. No slot may be repeated or moved between them."""
    if slot not in SLOTS:
        raise ValueError("Unknown bottle")
    if slot == "B":
        return FIELD / "screen_B_04_20261217_auto"
    return FIELD / f"screen_{slot}_20261217_auto"


def check_origin(slot):
    """Bind the new placement to its actual starting evidence, never reopen the failed A ledger."""
    from .fv05_screen import SETTINGS

    first = FIELD / "screen_20261217_1342"
    bound(first / "V3B-01/closed.json", INITIAL)
    if not (first / "STOP").is_file() or (first / "V3B-01/opening-01").exists():
        raise ValueError("First attempt ledger changed")
    if slot == "B":
        prior = FIELD / "screen_B_20261217_auto"
        failed = read(bound(prior / "V3B-03/closed.json", FAILED_B))
        if (
            not (prior / "STOP").is_file()
            or failed["window"]
            or not failed["disabled"]
            or {d.name for d in prior.glob("V3B-*")} != {"V3B-03"}
        ):
            raise ValueError("Interrupted attempt changed")
        directory = FIELD / "return_B03_20261217_1401"
        receipt = read(bound(directory / "completed.json", POSITION))
        after = read_bound(
            directory / "B/opening-01", receipt["files"], "unload-after.json", "unload-after.json"
        )
        if (directory / "STOP").exists() or receipt["state"] != check_return_read(
            after, SETTINGS, ending=True, goal_deg=-255.0
        ):
            raise ValueError("Missing original directed B unload")
        return POSITION
    previous = block_path("B")
    done = read(previous / "completed.json")
    if (
        (previous / "STOP").exists()
        or done["slot"] != "B"
        or done["n"] != len(SLOTS["B"])
        or done["last"] != sha(previous / "V3B-24/reviewed.json")
    ):
        raise ValueError("Incomplete B block")
    return sha(previous / "completed.json")


def authorize(base, batch, lock):
    """Only an actual attended instruction may start a single named object block."""
    slot = batch["fixed_slot"]
    if base.resolve() != block_path(slot).resolve() or lock.get("mode") != FIXED:
        raise ValueError("Different fixed placement")
    directive = read_bound(base, batch, "direction.json", "direction")
    if (
        batch["mode"] != FIXED
        or batch["numbers"] != list(SLOTS[slot])
        or batch["origin"] != check_origin(slot)
        or directive["slot"] != slot
        or directive["base"] != base.name
        or directive["numbers"] != batch["numbers"]
        or directive["mode"] != FIXED
        or not directive["user_instruction"].strip()
        or not directive["onsite_reply"].strip()
        or directive["origin"] != batch["origin"]
        or batch["authorization_source"] != directive["user_instruction"]
        or any(directive[f] is not True for f in CONDITIONS)
        or [r["number"] for r in lock["order"] if r["slot"] == slot and r["number"] not in (1, 3)]
        != batch["numbers"]
        or (base / "fault.json").exists()
    ):
        raise ValueError("Missing active fixed placement decision or changed block")


def prior_hash(base, batch, index):
    """Chain automated measurements and the previous unload, without claiming visual confirmation."""
    if index == 0:
        return batch["direction"]
    return sha(base / f"V3B-{batch['numbers'][index - 1]:02}" / "reviewed.json")


def checked_previous(base, batch, lock, index):
    """Require the last measured open position and verified Owner before the next physical start."""
    if index == 0:
        return read(base / "direction.json")["issued_ns"]
    number = batch["numbers"][index - 1]
    row = lock["order"][number - 1]
    prev = base / row["station"]
    review = read(prev / "reviewed.json")
    closed = read_bound(prev, review, "closed.json", "closed_sha256")
    stats = read_bound(prev, review, "metrics.json", "metrics_sha256")
    hold = read_bound(prev, closed, "physical-01/execution.json", "receipt")
    dest = prev / "opening-01"
    post = read(dest / "unload-after.json")
    if (
        (prev / "STOP").exists()
        or review["opening_sha256"] != opening_manifest(prev)
        or review["checked_ns"] <= post["raw_force"][-1]["arrival_timestamp_ns"]
        or review["prior"] != prior_hash(base, batch, index - 1)
        or review["source"] != "independent_disabled_and_unloaded_read"
        or review["operator_observation"] is not None
        or closed["item"] != row
        or closed["operator_stop"]
        or not closed["reviewed"]
        or closed["batch_sha256"] != digest(batch)
        or stats["verified_student_writes"] != hold["score"]["accepted"]
        or stats["contact_loss"]
        or not stats["window"]
        or not hold["validation"]["valid"]
        or not hold["shutdown"]["transport_closed"]
    ):
        raise ValueError("No verified prior physical handoff")
    return review["checked_ns"]


def verify_decision(decision, item, base, *, now=None):
    """Check a decision generated within a live supervised block. No synthetic operator action."""
    batch = read(base / "onsite.json")
    numbers = batch["numbers"]
    index = numbers.index(item["number"])
    now = time.perf_counter_ns() if now is None else now
    if (
        decision["decision"] != FIXED
        or item != decision["item"]
        or item["slot"] != batch["fixed_slot"]
        or decision["ordinal"] != index + 1
        or decision["batch_sha256"] != digest(batch)
        or not 0 <= now - decision["when"] < 30_000_000_000
        or decision["previous"] != prior_hash(base, batch, index)
        or decision["site"] != base.resolve().as_posix()
        or decision["repositioned"] is not False
        or decision["safety_confirmed"] is not True
        or decision["direction"] != batch["direction"]
        or (base / "STOP").exists()
        or (base / "completed.json").exists()
        or (base / "fault.json").exists()
    ):
        raise ValueError("Stale or transplanted fixed placement decision")


def verify_line(base, batch, lock, decision, item, live, now):
    """Check the current stop relay, chain, next slot and session identity in the Owner."""
    verify_decision(decision, item, base, now=now)
    index = batch["numbers"].index(item["number"])
    expected = {f"V3B-{n:02}" for n in batch["numbers"][: index + 1]}
    if (
        {p.name for p in base.glob("V3B-*")} != expected
        or any((base / name / "STOP").exists() for name in expected)
        or not checked_previous(base, batch, lock, index) < decision["when"]
        or getattr(live, "abort", None) is None
        or live.check_site_stop()
        or (base / item["station"] / "reviewed.json").exists()
    ):
        raise ValueError("Interrupted order or loss of supervision")
