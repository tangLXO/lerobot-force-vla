"""Validate a separate, supervised v3b-only update and interleaved replay-free test."""

from __future__ import annotations

import math
from pathlib import Path

from lerobot.force_rl.fv05_v3b.common import STUDY, bound, read, sha

from .fv04_station import check_return_read, read_bound
from .fv05_screen_fixed import CONDITIONS, FIELD, FIXED

ADAPT = "fv05_v3b_attended"
ROOT = FIELD / "learning_A3_20261217"
CAPTURE = "collect"
EVALUATE = "retest"
PARENT = "6a532dc9f349d7fb82ebc4a726c719f4466984f0242a3fb2575af7275cf8006a"
SCREEN_END = "d281391e5bd1684c5c49373e1f43783ff36df763a45238b48ecd11f80f598b26"
PARENT_DIR = FIELD.parent / "joint_104_reviewed_20261217/release"
STAGED = ROOT / "staged"
BUDGET = {CAPTURE: 4, EVALUATE: 4}


def follow_order(phase, child=None):
    """Four trainable fresh holds or two distinct parent/child pairs in reverse order."""
    if phase not in BUDGET or (phase == CAPTURE and child is not None):
        raise ValueError("Unexpected v3b adaptation phase")
    train = phase == CAPTURE
    if not train and (
        not isinstance(child, str)
        or len(child) != 64
        or child == PARENT
        or any(c not in "0123456789abcdef" for c in child)
    ):
        raise ValueError("Invalid post-update snapshot")
    snapshots = [PARENT] * 4 if train else [PARENT, child, child, PARENT]
    result = []
    for i, identity in enumerate(snapshots, 1):
        plan = {
            "number": i,
            "pair": f"fresh-{i}" if train else f"version-pair-{(i + 1) // 2}",
            "slot": "A",
            "goal": 3.0,
            "repeat": i if train else (i + 1) // 2,
            "model": "v3b",
            "sha256": identity,
            "seconds": 5,
            "role": "learning" if train else "screen",
            "reposition_each": False,
            "allow_replay": train,
            "exploration": False,
            "update": train,
            "design_only": False,
            "phase": phase,
            "version": "parent" if identity == PARENT else "child",
        }
        result.append(
            {
                "station": f"V3B-{i:02}",
                "number": i,
                "slot": "A",
                "method": "v3b",
                "target_N": 3.0,
                "plan": plan,
            }
        )
    return result


def adaptation_lock(lock):
    """Keep timing, Safety and single-bottle scope fixed for both stages."""
    from .fv05_screen import CALIBRATION, LIMITS, SETTINGS

    if (
        lock["purpose"] != ADAPT
        or lock["study"] != STUDY
        or lock["mode"] != FIXED
        or lock["order"] != follow_order(lock["phase"], lock["child"])
        or lock["return_limits"] != LIMITS
        or lock["settings_sha256"] != SETTINGS
        or lock["calibration_sha256"] != CALIBRATION
        or lock["parent"] != PARENT
        or len(lock["fixtures"]) != 4
    ):
        raise ValueError("Unregistered adaptation plan")


def source_end():
    """Check that the previous frozen evaluation is closed and cannot become replay."""
    from .fv05_screen import SETTINGS

    base = FIELD / "screen_A_20261217_auto"
    end = read(bound(base / "completed.json", SCREEN_END))
    site = base / "V3B-22"
    review = read_bound(site, end, "reviewed.json", "last")
    result = read_bound(site / "opening-01", review, "closed.json", "opening_sha256")
    post = read_bound(site / "opening-01", result, "unload-after.json", "after")
    if (
        (base / "STOP").exists()
        or end["n"] != 11
        or end["slot"] != "A"
        or check_return_read(post, SETTINGS, ending=True, goal_deg=-255.0) != result["state"]
    ):
        raise ValueError("Unverified final screening handoff")
    return SCREEN_END


def verify_child():
    """Require exactly the four new learning UIDs, their parent, separate CPU review and fixed development loss."""
    first = ROOT / CAPTURE
    if any((first / f).exists() for f in ("fault.json", "STOP")):
        raise ValueError("Learning block stopped")
    completion = read(first / "completed.json")
    if (
        completion["n"] != 4
        or completion["last"] != sha(first / "V3B-04/reviewed.json")
        or completion["progress"]["machine_checked_unloaded"] != 4
    ):
        raise ValueError("Unverified learning handoff")
    update = read(STAGED / "update.json")
    experience = read(STAGED / "new_experience.json")
    original = read(PARENT_DIR / "candidate.json")
    candidate = read(STAGED / "candidate.json")
    reload = read(STAGED / "reload.json")
    review = read_bound(STAGED, update, "fixed_dev.json", "fixed_dev_sha256")
    child = sha(STAGED / "candidate.pt")
    fresh = []
    for i in range(1, 5):
        site = first / f"V3B-{i:02}"
        closed = read(site / "closed.json")
        raw = read_bound(site, closed, "physical-01/execution.json", "receipt")
        new = experience["added"][i - 1]
        uid = raw["identity"]["evidence"]["run_uid"]
        if (
            not raw["physical"]
            or not raw["window_pass"]
            or not closed["reviewed"]
            or raw["controller"]["plan"] != follow_order(CAPTURE)[i - 1]["plan"]
            or new["uid"] != uid
            or new["execution"] != closed["receipt"]
            or new["v3b_role"] != "learning"
            or new["parent"] != PARENT
            or new["split"] != "train"
            or (site / "STOP").exists()
            or read(site / "reviewed.json")["opening_sha256"] != sha(site / "opening-01/closed.json")
        ):
            raise ValueError("Foreign or invalid learning data")
        fresh.append(uid)
    origin = candidate["origin"]
    if (
        experience["kind"] != "physical"
        or experience["parent"] != PARENT
        or len(experience["added"]) != 4
        or len(set(fresh)) != 4
        or update["parent"] != PARENT
        or update["mock"] is not False
        or update["uid_count"] != 4
        or not update["staged"]
        or update["updates"] <= 0
        or not math.isfinite(update["max_policy_delta_deg"])
        or update["max_policy_delta_deg"] <= 0
        or not review["same_original_development_ids"]
        or review["v3b_screen_used"]
        or not all(math.isfinite(review[k]["dev_objective"]) for k in ("before", "after"))
        or sha(STAGED / "updated.pt") != update["state_sha256"]
        or origin["training_state_sha256"] != update["state_sha256"]
        or original["sha256"] != PARENT
        or origin["parent"] != PARENT
        or origin["evidence"] != "physical_replay"
        or origin["training_uids"] != original["origin"]["training_uids"] + fresh
        or child != candidate["sha256"]
        or child == PARENT
        or reload["sha256"] != child
        or reload["ok"] is not True
        or reload["wire"]["ok"] is not True
        or reload["q"] != original["origin"]["q"]
    ):
        raise ValueError("Missing validated update or wrong lineage")
    return child


def retest_record(child):
    """Rebuild the decision from the staged CPU receipts, including fresh-input evidence."""
    replay = read(STAGED / "fresh_replay.json")
    cpu = read_bound(STAGED, replay, "reload.json", "reload")
    update = read_bound(STAGED, replay, "update.json", "update")
    review = read_bound(STAGED, update, "fixed_dev.json", "fixed_dev_sha256")
    data = read_bound(STAGED, replay, "new_experience.json", "experience")
    fresh = replay["fresh"]
    count = sum(r["accepted"] for r in data["added"])
    if (
        not (replay["parent"] == data["parent"] == update["parent"] == PARENT)
        or not (replay["child"] == cpu["sha256"] == child == sha(STAGED / "candidate.pt"))
        or child == PARENT
        or replay["cpu_pid"] != cpu["cpu_pid"]
        or data["kind"] != "physical"
        or len(data["added"]) != BUDGET[CAPTURE]
        or fresh["physical_io"] is not False
        or not (0 < count == update["rows"] == fresh["n"])
    ):
        raise ValueError("Replay is detached from this update")
    eligible = (
        cpu["ok"] is True
        and cpu["wire"]["ok"] is True
        and cpu["wire"]["mismatch"] == 0
        and cpu["latency_overruns"] == cpu["wire"]["over20ms"] == 0
        and 0 < fresh["changed"] <= count
        and fresh["overrides"] == 0
        and math.isfinite(fresh["max_change_deg"])
        and fresh["max_change_deg"] > 1e-6
        and 0 < fresh["max_ms"] < 20
    )
    return {
        **replay,
        "eligible": eligible,
        "replay": sha(STAGED / "fresh_replay.json"),
        "development": update["fixed_dev_sha256"],
        "fixed_dev_improved": review["lower_loss"],
        "purpose": "isolated frozen retest only",
        "deployed_as_default": False,
    }


def check_admission(child, locked):
    """Do not treat an inherited or modified eligibility bit as a validation result."""
    decision = read_bound(STAGED, {"digest": locked}, "admission.json", "digest")
    if decision["eligible"] is not True or decision != retest_record(child):
        raise ValueError("Ineligible or mismatched retest receipt")


def authorize_follow(base: Path, batch, lock):
    """Bind the two disjoint directories to a new supervised authorization, never to a screen decision."""
    phase = lock["phase"]
    if base.resolve() != ROOT / phase or lock["purpose"] != ADAPT:
        raise ValueError("Different placement or scope")
    directive = read_bound(base, batch, "direction.json", "direction")
    if (
        directive["purpose"] != ADAPT
        or directive["slot"] != "A"
        or directive["target_N"] != 3
        or directive["budget"] != BUDGET
        or directive["origin"] != source_end()
        or not directive["onsite_reply"].strip()
        or not directive["user_instruction"].strip()
        or directive["user_instruction"] != batch["authorization_source"]
        or directive["allow_switch"] is not True
        or directive["exploration"] is not False
        or directive["direction_source"] != "onsite_user_message"
        or any(directive[f] is not True for f in CONDITIONS)
        or sha(ROOT / "direction.json") != batch["direction"]
        or batch["mode"] != FIXED
        or batch["numbers"] != [1, 2, 3, 4]
        or batch["fixed_slot"] != "A"
        or batch["origin"] != SCREEN_END
        or any((ROOT / f).exists() for f in ("STOP", "fault.json"))
        or (base / "fault.json").exists()
    ):
        raise ValueError("No current explicit attended learning block")
    if phase == EVALUATE:
        check_admission(lock["child"], lock["admission"])
        if lock["child"] != verify_child() or batch["direction"] != sha(ROOT / CAPTURE / "direction.json"):
            raise ValueError("Unverified weight handoff")
    elif (ROOT / EVALUATE / "onsite.json").exists() and not (base / "completed.json").exists():
        raise ValueError("Cannot return to acquisition")
