"""One explicitly reauthorized outward move. Each stopped batch stays closed."""

from __future__ import annotations

import time
import traceback
import uuid

from fv04_bench import revision
from fv04_bottles_audit import window_checks
from fv04_cycles import Supervisor
from fv04_observed import read
from fv04_regrasp import exclusive, handoff, pin_sources, unchanged
from fv04_unload import outward_once, review_opening, verify_fixtures

from lerobot.force_student.fv04_ds42 import Q_PROFILE
from lerobot.force_student.fv04_station import (
    Q07_RELEASE,
    RELEASES,
    RETURN_LIMITS,
    digest,
    opening_manifest,
    release_authority,
    release_source,
)
from lerobot.force_student.pilot_data import sha256_file


def interrupted(root, key):
    rec = RELEASES[key]
    base = root / rec.release_site / key
    d, batch, closed, fault = release_source(base)
    record = {
        "machine_verified": False,
        "checked_ns": fault["when"],
        "batch": batch["authority_id"],
        "closed_sha256": rec.receipt,
    }
    row = closed["item"]
    fields = window_checks(
        root,
        d / "physical-01",
        row["slot"],
        row["target_N"],
        row["method"],
        row["cycle"],
        physical=True,
        development=Q_PROFILE,
    )
    fields.update(handoff(d, row, batch, interrupted_hold=record))
    if (
        fields["complete"]
        or fields["passed"]
        or fields["accepted"] != 148
        or (row["method"] == "T" and fields["ip_verified"] != fields["accepted"])
        or (row["method"] == "DS" and fields["student_verified"] != fields["accepted"] + 1)
        or fields["submitted_verified"] != fields["accepted"]
        or fields["version"] != batch["code"]
        or fields["receipt"] != closed["receipt"]
    ):
        raise ValueError("Not the original interrupted attempt")
    return {**fields, **row, "unknown_feedback_writes": int(key == Q07_RELEASE)}


def register_release(root, *, confirmation):
    """The caller supplies the new field confirmation. No prior grant authorizes this return."""
    key = Q07_RELEASE
    rec = RELEASES[key]
    base = root / rec.release_site / key
    if digest(confirmation) != rec.confirmation_sha256 or base.exists():
        raise ValueError("No new independent authority, or release already registered")
    unchanged(revision())
    interrupted(root, key)
    stamp = {
        "id": uuid.uuid4().hex,
        "code": revision(),
        "site": base.resolve().as_posix(),
        "confirmation": confirmation,
        "grasp": rec.receipt,
        "fault": rec.failure,
        "rehearsal": verify_fixtures(base.parent / "frozen"),
    }
    base.mkdir(exist_ok=False)
    exclusive(base / "grant.json", stamp)
    return base


def verify_release(desktop, root, frozen, base):
    if base.name != Q07_RELEASE:
        raise ValueError("Only the newly authorized Q07 release may run")
    rec = RELEASES[base.name]
    d, _, closed, _ = release_source(base)
    grant = read(base / "grant.json")
    unchanged(grant["code"])
    pin_sources(desktop, root)
    if (
        frozen != root / rec.release_site / "frozen"
        or digest(grant["confirmation"]) != rec.confirmation_sha256
        or grant["site"] != base.resolve().as_posix()
        or grant["fault"] != rec.failure
        or grant["grasp"] != rec.receipt
        or grant["rehearsal"] != verify_fixtures(frozen)
        or any(
            (base / k).exists() for k in ("running.json", rec.station, "STOP", "fault.json", "completed.json")
        )
        or read(d / "physical-01/preflight.json")["settings_sha256"]
        != sha256_file(desktop / "b601_capture_parameters.json")
    ):
        raise ValueError("Changed or consumed independent release")
    interrupted(root, base.name)
    exclusive(base / "running.json", {"id": grant["id"], "when": time.perf_counter_ns()})
    exclusive(base / "onsite.json", {**grant, "launch": sha256_file(base / "running.json")})
    return {"fixed_slot": "A", "order": [closed["item"]], "grant": read(base / "onsite.json")}


class Release(Supervisor):
    def run(self):
        base = self.base
        self.row = self.batch["order"][0]
        rec = RELEASES[base.name]
        parent = base / rec.station
        try:
            self.guard()
            grant = self.batch["grant"]
            unchanged(grant["code"])
            source, _, closed, _ = release_source(base)
            request = {
                "id": uuid.uuid4().hex,
                "batch": grant["id"],
                "site": grant["site"],
                "item": self.row,
                "grasp": rec.receipt,
                "limits": RETURN_LIMITS,
                "settings_sha256": read(source / "physical-01/preflight.json")["settings_sha256"],
                "explicit_one_return": True,
                "trigger": base.name,
                "scope": digest(grant),
                "rehearsal": grant["rehearsal"],
                "when": time.perf_counter_ns(),
            }
            release_authority(base, request)
            parent.mkdir(exist_ok=False)
            self.guard()
            ended = outward_once(
                self.desktop, self.root, base, parent, closed, request, self.notify, self.channel()
            )
            self.guard()
            self.live = None
            record = {
                "original_hold_reviewed": False,
                "completed_release": True,
                "opening_sha256": opening_manifest(parent),
                "checked_ns": time.perf_counter_ns(),
                "grasp": rec.receipt,
                "authority": digest(grant),
                "state": ended,
            }
            exclusive(parent / "reviewed.json", record)
            review_opening(parent)
            self.guard()
            exclusive(base / "completed.json", record)
            self.notify("verified", {"elapsed": 1, "deg": ended["deg"], "force": ended["mean_N"]})
            self.notify("done", self.row["number"])
        except BaseException as err:
            traceback.print_exc()
            self.stop()
            exclusive(base / "fault.json", {"error": repr(err), "when": time.perf_counter_ns()})
            self.notify("error", "独立回位未通过，禁止重试。" + repr(err)[:80])


def verified_release(root, key):
    rec = RELEASES[key]
    base = root / rec.release_site / key
    parent = base / rec.station
    release = read(base / "completed.json")
    result = interrupted(root, key)
    result.update(review_opening(parent))
    if (
        release != read(parent / "reviewed.json")
        or release["grasp"] != rec.receipt
        or not release["completed_release"]
        or release["original_hold_reviewed"]
        or release["authority"] != digest(read(base / "onsite.json"))
        or result["observed_ns"] >= release["checked_ns"]
    ):
        raise ValueError("Unresolved independent release")
    return {**result, "observed_ns": release["checked_ns"], "separate_release": True}
