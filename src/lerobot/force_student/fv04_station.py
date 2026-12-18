"""Bind the single approved physical comparison to its exact run directory before any I/O."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import NamedTuple

from .fv04_ds42 import (
    DS_RUN,
    Q_PROFILE,
    Q_PURPOSE,
    SOURCE_IP,
    check_q_policy,
    check_q_scope,
    q_registration,
)


def digest(value):
    """Stable cross-process comparison including dataclass tuple/list conversions."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def read_bound(site, token, name, field):
    """Parse only the bytes covered by a local single-use record."""
    raw = (site / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != token[field]:
        raise ValueError("Comparison evidence changed after binding")
    return json.loads(raw)


Q_SEGMENTS = ((2, 8, "A"), (9, 24, "B"), (25, 40, "A"), (41, 48, "B"))
Q_REMAINING = ((6, 8, "A"), *Q_SEGMENTS[1:])
Q_RESUMED = "q42-fixed-02"
Q05_RELEASE = "separate-Q05-release"
Q05_RECEIPT = "6af80eaddcfe432c014f0d5aecf0de86432a237928f5fd28d19c43fc1b784cb3"
Q05_FAILURE = "6c4d2e9a2890c3bca37033f46b88571006c46059ee559186b5c1ab0bc0523d33"
Q05_SCOPE = "9550f387d3f92472465f250d37042c855e90c86f25daa44d96dd202dab2c53af"
Q05_CONFIRMATION_SHA256 = "045e2767abc467d4a8bfc6599a16be4bb584aa6c44ef8b41f8ffb00a11bb4e73"
Q_LOW_RULE = "keep_failed_score_after_verified_timed_end"
Q_CURRENT = "q42-fixed-03"
Q_PLACEMENTS = "q42-fixed-04"
Q09_PROBE = "509bf4479b58be6fcfad2a96a8c87d1e8271f1e1733c93980350fc7210907a97"
Q09_PRECHECK = "c90e101b583108baa825859a9bbe0a360f4580dae11c320e6a9107d9a6650471"
EMPTY_RETURN = "fixed_empty_start_return"
Q_PENDING = ((8, 8, "A"), *Q_SEGMENTS[1:])
Q07_RELEASE = "separate-Q07-release"
Q07_FAILURE = "3d77e696e902c2bc4a7c661aecea21dd781dd8ae73d8c09cbe75549f87f86a45"


class ReleaseRecord(NamedTuple):
    """Link an interrupted row to its own new on-site authorization, never to the next trial."""

    site: str
    release_site: str
    station: str
    scope: str
    receipt: str
    failure: str
    confirmation_sha256: str


RELEASES = {
    Q05_RELEASE: ReleaseRecord(
        "q42-fixed-01/Q02-08-A",
        Q_RESUMED,
        "Q05",
        Q05_SCOPE,
        Q05_RECEIPT,
        Q05_FAILURE,
        Q05_CONFIRMATION_SHA256,
    ),
    Q07_RELEASE: ReleaseRecord(
        "q42-fixed-02/Q06-08-A",
        Q_CURRENT,
        "Q07",
        "023ee3bf447cd3d0f4331b0d7539287e9f98a8361eea3dfe4705f6cc91960c54",
        "61c7a1601f6f5ad1ee73c133fa9ca9b6cf9b0bb916b1ebdd38d182976fa45557",
        Q07_FAILURE,
        "83f850346f2a2524f3b8fdbfb18d84e66bd23552b6fae35b2b18358e810e3f38",
    ),
}
CONTINUATIONS = {Q05_FAILURE: (Q05_RELEASE, Q_REMAINING), Q07_FAILURE: (Q07_RELEASE, Q_PENDING)}


def q_contract(layout, *, fixed=False):
    """Pin the new protocol without changing V or D registrations."""
    lock = q_registration(layout)
    if fixed:
        if layout != "AB":
            raise ValueError("Fixed Q series requires the authorized AB schedule")
        lock.update(
            series_allowed=FIXED_PLACEMENT,
            automatic_regrasp=True,
            independent_reposition=False,
            segments=[list(block) for block in Q_SEGMENTS],
        )
    return {
        **lock,
        "order_sha256": digest(lock["order"]),
        "tune": digest([Q_PROFILE, DS_RUN, SOURCE_IP]),
        "return_limits": RETURN_LIMITS,
    }


def check_q_batch(batch, lock):
    """An attended fixed placement requires a separate lock, start and explicit scope."""
    fixed = batch.get("mode") == FIXED_PLACEMENT
    if any(lock.get(k) != v for k, v in q_contract(lock.get("layout"), fixed=fixed).items()):
        raise ValueError("Q lock changed")
    if not fixed:
        check_q_scope(batch, lock["order"])
        return
    segment = (batch.get("first"), batch.get("last"), batch.get("fixed_slot"))
    resumed = batch.get("after_stop")
    if resumed is not None and resumed not in CONTINUATIONS:
        raise ValueError("Unrecognized Q stop")
    if segment not in (CONTINUATIONS[resumed][1] if resumed else Q_SEGMENTS):
        raise ValueError("Unknown Q segment")
    if resumed and (batch.get("low_force_rule") != Q_LOW_RULE or not batch.get("release_sha256")):
        raise ValueError("Missing separate release")
    first, last, slot = segment
    if (
        batch.get("purpose") != Q_PURPOSE
        or batch.get("through") != 48
        or batch.get("prior_unloaded") is not True
        or batch.get("site_ready") is not True
        or batch.get("independent_reposition") is not False
        or not batch.get("unit_id")
        or not batch.get("load_history")
        or not batch.get("prior_sha256")
        or batch.get("order") != lock["order"][first - 1 : last]
        or any(row["slot"] != slot for row in batch["order"])
    ):
        raise ValueError("Unbound fixed Q placement or scope")


def stage_binding(base, through):
    """Bind the reviewed handoffs to this batch and the actual immutable control receipts."""
    if through not in (32, 48):
        raise ValueError("Unknown stage")
    batch = json.loads((base / "onsite.json").read_bytes())
    lock = read_bound(base, batch, "lock.json", "lock")
    paired = batch.get("purpose") == Q_PURPOSE
    if paired:
        check_q_batch(batch, lock)
    if (
        batch["path"] != base.resolve().as_posix()
        or (not paired and batch["through"] not in (32, 48))
        or batch["through"] < through
        or batch["code"] != lock["code"]
        or (not paired and len(lock["order"]) != 48)
        or (base / "STOP").exists()
    ):
        raise ValueError("Invalid stage or stopped batch")
    handoffs = []
    controls = []
    accepted = 0
    verified = {"DS": 0, "T": 0}
    for row in lock["order"][:through]:
        d = base / row["station"]
        obs = json.loads((d / "observed.json").read_bytes())
        closed = read_bound(d, obs, "closed.json", "closed_sha256")
        execution = read_bound(d, closed, "physical-01/execution.json", "receipt")
        if paired:
            check_q_policy(row["method"], execution["controller"])
            if (
                closed.get("batch_sha256") != digest(batch)
                or execution["score"]["sha256"] != execution["controller"]["policy"]["sha256"]
                or execution["score"]["window"]["target_n"] != row["target_N"]
                or execution["controller"]["slot"] != row["slot"]
            ):
                raise ValueError("Wrong Q handoff")
            verified[row["method"]] += 1
        if (
            closed["item"] != row
            or closed["version"] != batch["code"]
            or (d / "STOP").exists()
            or not all(closed[k] is True for k in ("closed", "disabled", "reviewed"))
            or obs["normal"] is not True
            or obs["unloaded"] is not True
            or obs["intervention"] is not False
            or ("return_limits" in lock and obs.get("opening_sha256") != opening_manifest(d))
            or execution["physical"] is not True
            or not execution["window_pass"]
            or not execution["score"]["accepted"]
            or execution["code"] != batch["code"]
        ):
            raise ValueError("Stage has unresolved control or observation")
        controls.append(closed["receipt"])
        accepted += execution["score"]["accepted"]
        handoffs.append(
            digest(
                {
                    name: hashlib.sha256((d / name).read_bytes()).hexdigest()
                    for name in (
                        "observed.json",
                        "local-ready.json",
                        "physical-consumed.json",
                        "approval.json",
                        "owner-claimed.json",
                        "open-passive.json",
                        "post-stop.json",
                        "physical-01/preflight.json",
                        "isolated-mock/execution.json",
                        "physical-01/trace/manifest.json",
                    )
                }
            )
        )
    return {
        "through": through,
        "code": batch["code"],
        "batch_sha256": digest(batch),
        "lock": batch["lock"],
        "controls": controls,
        "handoffs": handoffs,
        "accepted": accepted,
        **({"verified_by_method": verified} if paired else {}),
        "no_reselection": True,
    }


def verify_stage(base, through):
    """Verify the prior control audit before crossing the registered 32 or 48 boundary."""
    path = base / ("interim.json" if through == 32 else "finished.json")
    if not path.is_file():
        raise ValueError(f"Missing {through}-row audit")
    result = json.loads(path.read_bytes())
    expected = stage_binding(base, through)
    if any(result.get(k) != v for k, v in expected.items()) or (
        "verified_by_method" not in expected
        and set(result.get("adaptive_effective_by_slot", {})) != {"A", "B"}
    ):
        raise ValueError("Unbound control audit")


DEMO_PURPOSE = "supported_ip_demonstration"
DEMO_PROFILE = "supported_teacher_2_25_v1"
DEMO_LAW = SOURCE_IP
DEMO_TARGETS = (
    "A3",
    "B2",
    "B3",
    "A2",
    "A2",
    "B3",
    "A3",
    "B2",
    "B3",
    "A2",
    "B2",
    "A3",
    "B3",
    "A2",
    "B2",
    "A3",
    "A3",
    "A2",
    "B2",
    "B3",
    "B2",
    "B3",
    "A3",
    "A2",
)
DEMO_BLOCKS = ("train-A", "train-B", "dev-A", "dev-B")
D14_OBSERVATION = "ab062abd8021fdd18ccf374d0c6f2b571b993212c00599371a7e528463fba2b8"
D20_OBSERVATION = "f05eba5c9be5c38be99f66922a4c29b10a715aa5ac802d9ffe47c9a68585a5b9"
D02_READ = "a3741d8858130823def66783dfc1fa3b47b5c26c79cdb19f16aadb519f023327"
D02_START = {"goal_deg": -248.043, "tolerance_deg": 0.25}
DEMO_START = {"A": (-253.0, -245.608), "B": (-253.0, -249.914)}


def demo_order():
    """The D01–D24 allocation defines roles. A physical placement is the unit of splitting."""
    return [
        {
            "station": f"D{i:02}",
            "number": i,
            "method": "fixed",
            "slot": s[0],
            "target_N": float(s[1]),
            "split": "train" if i <= 16 else "dev",
            "allocation_slot": f"S{(i - 1) // 4 + 1}",
            "cycle": 1,
        }
        for i, s in enumerate(DEMO_TARGETS, 1)
    ]


def demo_group(batch, lock):
    """One explicitly named object, split, placement and finite ordered list. No inherited V-series grant."""
    name = batch.get("demo_group")
    if name not in DEMO_BLOCKS or batch.get("purpose") != DEMO_PURPOSE or batch.get("through") != 24:
        raise ValueError("Unrecognized demonstration group")
    split, slot = name.split("-")
    after_stop = "continuation_after" in batch
    b_entry = "first_read" in batch
    if b_entry and (
        name != "train-B" or batch["first_read"] != D02_READ or batch.get("start_once") != D02_START
    ):
        raise ValueError("No separate D02 input position")
    if not b_entry and "start_once" in batch:
        raise ValueError("Unlinked input position")
    if after_stop and (
        name not in ("train-A", "dev-B")
        or batch["continuation_after"] != (D14_OBSERVATION if name == "train-A" else D20_OBSERVATION)
        or batch.get("previous_sha256") != batch["continuation_after"]
    ):
        raise ValueError("No unattempted row in this interrupted placement")
    if (
        lock.get("purpose") != DEMO_PURPOSE
        or lock.get("order") != demo_order()
        or lock["return_limits"] != RETURN_LIMITS
        or lock["methods"] != {"fixed": list(DEMO_LAW)}
        or lock["targets"] != {"F1": 2.0, "F2": 3.0}
        or lock["profile"] != DEMO_PROFILE
        or lock.get("preceding_stop")
        or batch["fixed_slot"] != slot
        or batch.get("initial_range") != ([-253.0, -251.0] if after_stop else list(DEMO_START[slot]))
        or not batch.get("placement_id")
        or batch.get("new_physical_setup") is not (not after_stop)
        or batch.get("mode") != FIXED_PLACEMENT
        or not batch.get("previous_sha256")
    ):
        raise ValueError("Different placement, profile or previous receipt")
    rows = [r for r in lock["order"] if (r["split"], r["slot"]) == (split, slot)]
    if len(rows) != (8 if split == "train" else 4):
        raise ValueError("Unexpected size")
    if after_stop and name == "dev-B":
        if [r["station"] for r in rows] != ["D19", "D20", "D21", "D22"]:
            raise ValueError("Different order after D20")
        return rows[2:]
    if after_stop:
        if rows[-2]["station"] != "D14" or rows[-1]["station"] != "D16":
            raise ValueError("Different order after D14")
        return rows[-1:]
    return rows


def _is_demo(batch):
    return batch.get("purpose") == DEMO_PURPOSE


def check_development(site, approval, info, config, policy, observed_at):
    """Verify the attended row against the original frozen order, operator click and previous handoff."""
    base = site.parent
    batch = json.loads((base / "onsite.json").read_bytes())
    lock = read_bound(base, batch, "lock.json", "lock")
    local = read_bound(site, approval, "local-ready.json", "operator_sha256")
    number = approval["number"]
    cycles = batch.get("mode") == FIXED_PLACEMENT
    demo = _is_demo(batch)
    paired = batch.get("purpose") == Q_PURPOSE
    if paired:
        check_q_batch(batch, lock)
        if approval.get("batch_sha256") != digest(batch):
            raise ValueError("Unbound Q approval")
    if (
        batch["purpose"] not in ("two_bottle_development", DEMO_PURPOSE, Q_PURPOSE)
        or approval["purpose"] != batch["purpose"]
        or (
            demo
            and (
                not cycles
                or not batch.get("demo_group")
                or policy.adaptive is not None
                or policy.learned
                or config.student is not None
                or policy.source != "fixed_ip"
                or (config.teacher.kp_deg_per_N, config.teacher.ki_deg_per_N_s) != DEMO_LAW
            )
        )
        or lock["purpose"] != batch["purpose"]
        or batch["authority_id"] != approval["batch"]
        or batch["authorization_source"] != approval["authorization_source"]
        or batch["lock"] != approval["batch_lock"]
        or batch["path"] != base.resolve().as_posix()
        or (not paired and batch["through"] not in ((24,) if demo else (32, 48)))
        or type(number) is not int
        or not 1 <= number <= batch["through"]
        or batch["code"] != info["revision"]
        or lock["code"] != info["revision"]
        or local["safety_confirmed"] is not True
        or local["decision"] != (FIXED_PLACEMENT if cycles else "explicit_local_click")
        or local["id"] != approval["authority_id"]
        or local["site"] != batch["path"]
        or not 0 <= observed_at - local["when"] < 30_000_000_000
        or (base / "STOP").exists()
        or info["profile"] != (Q_PROFILE if paired else DEMO_PROFILE if demo else "bottles_field_23_v1")
        or info["target_N"] not in (2.0, 3.0)
        or info["tune_sha256"] != lock["tune"]
        or lock["physical"] is not False
        or (not paired and len(lock["order"]) != (24 if demo else 48))
    ):
        raise ValueError("Missing attended 2/3 N batch evidence")
    row = lock["order"][number - 1]
    if (
        local["item"] != row
        or site.name != row["station"]
        or row["station"] != (f"Q{number:02}" if paired else f"D{number:02}" if demo else f"V{number:02}")
        or row["method"] != info["method"]
        or row["slot"] != info["slot"]
        or row["target_N"] != info["target_N"]
        or config.runtime.object_id != "development_bottle_" + row["slot"]
        or row["number"] != number
        or (not cycles and number > 32 and not (base / "interim.json").is_file())
    ):
        raise ValueError("Unknown, skipped or mismatched row")
    if cycles:
        check_cycle_decision(base, batch, lock, local, row)
    elif number > 32:
        verify_stage(base, 32)
    if not cycles and number > 1:
        prev = base / (f"Q{number - 1:02}" if paired else f"V{number - 1:02}")
        obs = json.loads((prev / "observed.json").read_bytes())
        record = read_bound(prev, obs, "closed.json", "closed_sha256")
        if (
            (prev / "STOP").exists()
            or obs["unloaded"] is not True
            or obs["normal"] is not True
            or obs["intervention"] is not False
            or ("return_limits" in lock and obs.get("opening_sha256") != opening_manifest(prev))
            or not all(record[k] is True for k in ("closed", "disabled", "reviewed"))
            or record["item"] != lock["order"][number - 2]
            or (paired and record.get("batch_sha256") != digest(batch))
        ):
            raise ValueError("Previous row did not close normally")
    if paired:
        check_q_policy(row["method"], info)
        if policy.identity != info["policy"]:
            raise ValueError("Q policy changed")
        if row["method"] == "DS":
            if (
                not policy.learned
                or policy.source != "student"
                or config.student is None
                or config.student.checkpoint_sha256 != policy.identity["sha256"]
            ):
                raise ValueError("Unverified DS42 learner")
        elif (
            policy.learned
            or policy.source != "fixed_ip"
            or config.student is not None
            or policy.adaptive is not None
            or (config.teacher.kp_deg_per_N, config.teacher.ki_deg_per_N_s) != SOURCE_IP
        ):
            raise ValueError("Unverified source Teacher")
    elif row["method"] in ("fixed", "adaptive"):
        if (
            policy.learned
            or policy.source != row["method"] + "_ip"
            or [config.teacher.kp_deg_per_N, config.teacher.ki_deg_per_N_s] != lock["methods"][row["method"]]
            or (policy.adaptive is not None) != (row["method"] == "adaptive")
            or (
                policy.adaptive is not None
                and (
                    info["adaptive_sha256"] != lock["adaptive"]
                    or asdict(policy.adaptive.config) != info["adaptive"]
                    or policy.adaptive.config.source != "onsite_development"
                )
            )
        ):
            raise ValueError("Unverified calibrated comparator")
    elif (
        not policy.learned
        or config.student is None
        or config.student.checkpoint_sha256 != policy.identity["sha256"]
        or policy.identity["method"] != row["method"]
        or [policy.identity["epoch"], policy.identity["sha256"]] != lock["weights"][row["method"]]
    ):
        raise ValueError("Unverified development student")


def verify_station_bytes(config, policy, context, live, observed_at):
    """Read and verify immutable station evidence at a stated time. No claim or actuation."""
    path = Path(config.trace_root).resolve()
    directory = path.parent
    site = directory.parent
    if path.name != "trace" or directory.name != "physical-01" or path.exists() or (site / "STOP").exists():
        raise ValueError("Unknown or consumed supported comparison")
    token = json.loads((site / "physical-consumed.json").read_bytes())
    approval = read_bound(site, token, "approval.json", "approval")
    collection = approval["purpose"] == "01-A"
    observed = approval.get("fixture") == "recorded-inputs.json"
    if observed:
        if approval["purpose"] != "fv05_between_grasp" or getattr(context.supported, "cycle", None) is None:
            raise ValueError("Observed field preflight outside the target program")
        inputs = read_bound(site, token, "recorded-inputs.json", "observed")
    elif not collection:
        mock = read_bound(site, token, "isolated-mock/execution.json", "mock")
    pre = read_bound(site, token, "open-passive.json", "passive")
    info = read_bound(site, token, "physical-01/preflight.json", "contract")
    from .fv05_online_v3b import JointWindow
    from .fv05_screen import PURPOSE as SCREEN, verify_screen
    from .fv05_v3b_learning import ADAPT

    if isinstance(context.supported, JointWindow) != (approval["purpose"] in (SCREEN, ADAPT)):
        raise ValueError("A v3b window and its dedicated screening purpose are inseparable")
    expected_mock = info
    uid = approval["authority_id"]
    if (
        getattr(context.supported, "cycle", None) is not None
        and not collection
        and approval["purpose"] != "fv05_between_grasp"
    ):
        raise ValueError("A staircase requires its own FV05 batch grant")
    if collection:
        from .fv01a import verify_hold

        verify_hold(site, approval, info, config, policy, context, live, pre, observed_at)
    elif approval["purpose"] in (SCREEN, ADAPT):
        expected_mock = verify_screen(
            site, approval, info, config, policy, context, live, pre, observed_at, mock
        )
    elif approval["purpose"] == "fv05_between_grasp":
        from .fv05_station import verify_learning

        verify_learning(site, approval, info, config, policy, context, live, pre, observed_at)
        if observed:
            from .fv05_station import observed_preflight

            if inputs != observed_preflight(site, policy, info):
                raise ValueError("Changed physical-input preflight")
    elif approval["purpose"] in ("two_bottle_development", DEMO_PURPOSE, Q_PURPOSE):
        check_development(site, approval, info, config, policy, observed_at)
        batch = json.loads((site.parent / "onsite.json").read_bytes())
        if batch.get("mode") == FIXED_PLACEMENT:
            check_start_read(
                pre,
                info["settings_sha256"],
                batch,
                json.loads((site / "local-ready.json").read_bytes())["item"],
            )
        if getattr(live, "batch_stop", None) != site.parent / "STOP":
            raise ValueError("Batch stop channel missing")
    elif (
        approval["purpose"] != "independent_response_check"
        or info["profile"] != "bottles_teacher_supported_v1"
        or info["method"] != "calibration"
        or info["target_N"] != 3.0
        or policy.adaptive is not None
        or policy.source != "fixed_ip"
        or (config.teacher.kp_deg_per_N, config.teacher.ki_deg_per_N_s) != (2.5, 12.0)
    ):
        raise ValueError("Unrecognized comparison purpose or gains")
    if (
        uuid.UUID(uid).hex != uid
        or approval["station_path"] != site.as_posix()
        or approval["station"] != site.name
        or token["session"] != directory.name
        or token["authority_id"] != uid
        or token["purpose"] != approval["purpose"]
        or not approval["authorization_source"].strip()
        or not approval["grasp_point"].strip()
        or approval["profile"] != info["profile"]
        or approval["method"] != info["method"]
        or not (token["target"] == info["target_N"] == approval["target_N"] == context.target.target_force_N)
        or info["slot"] != approval["slot"]
        or (not collection and info["slot"] not in ("A", "B"))
        or info["policy"] != policy.identity
        or context.checkpoint_sha256 != policy.identity["sha256"]
        or approval["code"] != info["revision"]
        or approval["contract_sha256"] != digest(info)
        or digest(asdict(config.runtime)) != digest(info["runtime"])
        or asdict(config.safety) != info["safety"]
        or asdict(config.teacher) != info["teacher"]
        or digest(asdict(context.supported)) != digest(info["supported"])
        or context.coordinate_token != info["calibration_sha256"]
        or (
            not observed
            and not collection
            and (
                mock["controller"] != expected_mock
                or mock["physical"]
                or not mock["window_pass"]
                or mock["code"] != info["revision"]
                or mock["identity"]["sha256"] != policy.identity["sha256"]
            )
        )
        or pre["settings_sha256"] != info["settings_sha256"]
        or not pre["final_disabled_observed"]
        or pre["motor_commands"] != 0
        or pre.get("error")
        or pre["cleanup_errors"]
        or not pre["force_resources_released"]
        or not pre["angle_resources_released"]
        or pre["force_overflow"]
        or not 0 < observed_at - pre["raw_force"][-1]["arrival_timestamp_ns"] < 30_000_000_000
        or live.stopfile.resolve() != site / "STOP"
        or not callable(getattr(live, "start_site_monitor", None))
        or any(
            approval.get(k) is not True
            for k in (
                "independent_support",
                "hands_clear",
                "stop_ready",
                "stationary_arm",
                "single_attempt",
                "teacher_limits",
                "object_range_confirmed" if collection else "bottle_body",
                "unloaded_start",
                "object_intact" if collection else "intact_and_closed",
                "post_readback",
            )
        )
    ):
        raise ValueError("Missing or mismatched station decision")
    return site, uid, token["approval"]


def claim_comparison(config, policy, context, live):
    """Exclusively claim a new station receipt with the live monotonic clock, before any I/O."""
    site, uid, approval_digest = verify_station_bytes(config, policy, context, live, time.perf_counter_ns())
    if (site / "physical-01" / "execution.json").exists():
        raise ValueError("Station attempt already ended")
    with (site / "owner-claimed.json").open("x", encoding="utf8") as f:
        json.dump(
            {"authority_id": uid, "approval": approval_digest, "attempt": asdict(context.stamp.attempt)}, f
        )


# Separate from the scoring approval. Absolute degrees in the original B601 calibration.
RETURN_LIMITS = {
    "goal_deg": -252.0,
    "speed_deg_s": 20.0,
    "max_seconds": 2.0,
    "unloaded_n": 0.10,
    "tolerance_deg": 1.0,
    "max_travel_deg": 26.0,
}


def return_limits(goal_deg=None, *, travel=None, timeout=None):
    """Keep legacy approvals fixed. Only explicit FV05 return profiles supply a timeout."""
    if goal_deg is None:
        return RETURN_LIMITS
    if type(goal_deg) not in (float, int) or not -270.0 < goal_deg < 0.0:
        raise ValueError("Opening target outside the station limits")
    limits = {**RETURN_LIMITS, "goal_deg": goal_deg}
    if timeout is not None:
        from lerobot.force_rl.fv05_continuous import return_motion

        return {**limits, **return_motion(travel, timeout)}
    if travel is not None and travel != limits["max_travel_deg"]:
        from lerobot.force_rl.fv05_continuous import return_stroke

        if travel != return_stroke(goal_deg):
            raise ValueError("Unregistered return travel")
        limits["max_travel_deg"] = travel
    return limits


def check_passive_density(raw):
    """Use a fixed final second, never select a dense interval or discard early contact."""
    pairs = raw["raw_force"]
    if raw.get("phase_seconds") != [1.5] or not pairs:
        raise ValueError("Different observation period")
    end = pairs[-1]["timestamp_ns"]
    final = [x for x in pairs if end - 1_000_000_000 < x["timestamp_ns"] <= end]
    if (
        end - pairs[0]["timestamp_ns"] < 1_450_000_000
        or len(final) < 380
        or end - final[0]["timestamp_ns"] < 950_000_000
    ):
        raise ValueError("Insufficient samples in the fixed final second")


V05_START = {"station": "V05", "goal_deg": -245.858, "tolerance_deg": 0.25}
V05_READ = "8b1d09f8eaa920235c4e7888942f25cce31cc000232fbd93011800cc92e64404"
B_TOTAL = "71dac10532e19067e058d86e46d1bf25f65e653dd7914a505d65a6b53d54dde8"
V15_START = {"station": "V15", "goal_deg": -250.164, "tolerance_deg": 0.25}
V15_READS = {
    "fixed-B-03-recheck-only": "6ac639247dc556c2e31d0b3d2998f6ea85c5b6a27c380faef704116a8f958544",
    "fixed-B-03": "642429358c06f088d1b42d271a8945db97b98bc914863e6e057874b00ae07506",
}


def check_start_read(raw, settings, batch, row):
    """Only a named, authorized manual placement can depart from the post-return interval."""
    if _is_demo(batch) and batch.get("continuation_after") == D20_OBSERVATION:
        if (
            row not in demo_order()[20:22]
            or batch["order"] != demo_order()[20:22]
            or batch["demo_group"] != "dev-B"
            or batch["fixed_slot"] != "B"
            or batch["new_physical_setup"] is not False
            or batch["initial_range"] != [-253.0, -251.0]
            or raw.get("phase_seconds") != [1.5]
        ):
            raise ValueError("No retry or different start after D20")
        return check_return_read(raw, settings, ending=True)
    if _is_demo(batch) and "continuation_after" in batch:
        if (
            batch["continuation_after"] != D14_OBSERVATION
            or row != demo_order()[15]
            or batch["order"] != [row]
            or batch["new_physical_setup"] is not False
            or batch["initial_range"] != [-253.0, -251.0]
        ):
            raise ValueError("No second placement or retry after D14")
        return check_return_read(raw, settings, ending=True)
    if _is_demo(batch) and row == batch["order"][0] and "first_read" in batch:
        if (
            batch["first_read"] != D02_READ
            or batch.get("start_once") != D02_START
            or row != demo_order()[1]
            or batch["demo_group"] != "train-B"
            or batch["fixed_slot"] != "B"
            or raw.get("phase_seconds") != [1.5]
        ):
            raise ValueError("Unexpected D02 recheck")
        return _disabled_read(raw, settings, ending=True, initial=D02_START)
    if _is_demo(batch) and row == batch["order"][0]:
        slot = batch["fixed_slot"]
        if (
            row not in demo_order()
            or row["slot"] != slot
            or not batch["new_physical_setup"]
            or batch["initial_range"] != list(DEMO_START[slot])
            or raw.get("phase_seconds") != [1.5]
        ):
            raise ValueError("No authorized first placement")
        low, high = DEMO_START[slot]
        return _disabled_read(
            raw,
            settings,
            ending=True,
            initial={"goal_deg": (low + high) / 2, "tolerance_deg": (high - low) / 2},
        )
    if row["station"] == "V05" and batch.get("single_manual_start"):
        if (
            batch["single_manual_start"] != V05_START
            or batch["prior_sha256"] != B_TOTAL
            or batch["fixed_slot"] != "A"
            or batch["order"][0] != row
            or batch["mode"] != FIXED_PLACEMENT
            or row["slot"] != "A"
            or row["number"] != 5
            or row["method"] != "MLP-History"
            or row["target_N"] != 2.0
            or raw.get("phase_seconds") != [1.5]
            or batch["previous_read"] != V05_READ
            or not batch.get("readback_authorized")
        ):
            raise ValueError("No single V05 start authorization")
        return _disabled_read(raw, settings, ending=True, initial=V05_START)
    if row["station"] != "V15" or not batch.get("single_manual_start"):
        return check_return_read(raw, settings, ending=True)
    if (
        batch["single_manual_start"] != V15_START
        or batch["prior_sha256"] != V14_STOP
        or batch["fixed_slot"] != "B"
        or batch["order"][0] != row
        or batch["mode"] != FIXED_PLACEMENT
        or row["slot"] != "B"
        or row["number"] != 15
        or row["method"] != "fixed"
        or row["target_N"] != 3.0
        or raw.get("phase_seconds") != [1.5]
        or not batch.get("readback_authorized")
        or batch["prior_read_digests"] != V15_READS
    ):
        raise ValueError("No single V15 start authorization")
    return _disabled_read(raw, settings, ending=True, initial=V15_START)


def check_unloaded_position(raw, settings_sha256, safety):
    """Require a stable, unloaded, independently observed pose before first positioning."""
    angles = [
        j["position_deg"]
        for group in raw["angle_batches"]
        for j in group["feedback"]
        if j["name"] == "gripper"
    ]
    if not angles or not all(safety["soft_q_min_deg"] < q < safety["soft_q_max_deg"] for q in angles):
        raise ValueError("首抓定位前实测开位超出工位软限位")
    initial = {"goal_deg": angles[-1], "tolerance_deg": RETURN_LIMITS["tolerance_deg"]}
    return _disabled_read(raw, settings_sha256, ending=True, initial=initial)


def check_return_read(raw, settings_sha256, *, ending=False, goal_deg=None, travel=None, timeout=None):
    """Check the independently measured position against this grasp's registered target."""
    limits = return_limits(goal_deg, travel=travel, timeout=timeout)
    return _disabled_read(raw, settings_sha256, ending=ending, initial=None, limits=limits)


def check_opening_start(raw, settings_sha256, limits):
    """Check the same bound return profile before motion, at Owner claim and on readback."""
    if limits["max_travel_deg"] is None:
        from .fv01a import position_limits

        if limits != position_limits(limits["goal_deg"], limits["speed_deg_s"]):
            raise ValueError("Invalid 01-A return profile")
        return _disabled_read(raw, settings_sha256, ending=False, initial=None, limits=limits)
    return check_return_read(
        raw,
        settings_sha256,
        goal_deg=limits["goal_deg"],
        travel=limits["max_travel_deg"],
        timeout=limits["max_seconds"],
    )


def _disabled_read(raw, settings_sha256, *, ending, initial, limits=RETURN_LIMITS):
    """Verify independently observed disabled drive states, released transports and both fingers."""
    axes = raw["angle_batches"]
    pairs = raw["raw_force"]
    if (
        not raw.get("final_disabled_observed")
        or raw["motor_commands"] != 0
        or raw.get("error")
        or raw["cleanup_errors"]
        or not raw["angle_resources_released"]
        or not raw["force_resources_released"]
        or raw["force_overflow"]
        or raw["settings_sha256"] != settings_sha256
        or len(axes) < 3
        or not pairs
        or any(
            q["error"]
            or q["missing"]
            or not q["feedback"]
            or any(j["status_code"] != 0 for j in q["feedback"])
            for q in axes
        )
        or any(len(q["feedback"]) != 7 for q in (axes[0], axes[-1]))
    ):
        raise ValueError("No confirmed independent disabled return read")
    names = (
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_yaw",
        "wrist_roll",
        "gripper",
    )
    full = {(k, i, 16 + i) for i, k in enumerate(names, 1)}
    previous = 0
    for i, b in enumerate(axes):
        drive = {(j["name"], j["motor_id"], j["feedback_id"]) for j in b["feedback"]}
        expected = full if i in (0, len(axes) - 1) else {("gripper", 7, 23)}
        if (
            drive != expected
            or len(drive) != len(b["feedback"])
            or b["started_ns"] < previous
            or not all(
                b["started_ns"] <= j["receive_timestamp_ns"] <= b["completed_ns"] for j in b["feedback"]
            )
        ):
            raise ValueError("Unexpected disabled axis identity or timing")
        previous = b["completed_ns"]
    if (
        len(pairs) < 380
        or pairs[-1]["timestamp_ns"] - pairs[0]["timestamp_ns"] < 950_000_000
        or not all(
            axes[0]["started_ns"]
            <= x["timestamp_ns"]
            <= x["arrival_timestamp_ns"]
            <= axes[-1]["completed_ns"] + 50_000_000
            for x in pairs
        )
        or pairs[-1]["arrival_timestamp_ns"] < axes[-1]["started_ns"] - 50_000_000
        or any(
            b["sequence"] != a["sequence"] + 1
            or a["timestamp_ns"] >= b["timestamp_ns"]
            or a["arrival_timestamp_ns"] > b["arrival_timestamp_ns"]
            for a, b in zip(pairs, pairs[1:], strict=False)
        )
    ):
        raise ValueError("Insufficient distinct passive pairs or missing time coverage")
    if raw.get("phase_seconds") == [1.5]:
        check_passive_density(raw)
    gripper = []
    for q in axes:
        (reading,) = (j["position_deg"] for j in q["feedback"] if j["name"] == "gripper")
        gripper.append(reading)
    forces = []
    for pair in pairs:
        both = tuple(pair["values"][key + ".normal_force"] for key in ("left", "right"))
        if not pair["is_valid"] or not all(
            abs(x) < (limits["unloaded_n"] if ending else 14.709975) for x in both
        ):
            raise ValueError("Unconfirmed bilateral unload" if ending else "Unverified initial force")
        forces.append(sum(both) / 2)
    if ending:
        pose = initial if initial is not None else limits
        if not all(abs(q - pose["goal_deg"]) <= pose["tolerance_deg"] for q in gripper):
            raise ValueError(
                f"开位不符，读回 {min(gripper):.2f} 至 {max(gripper):.2f}°，"
                f"设定 {pose['goal_deg']:g}°，允许偏差 ±{pose['tolerance_deg']:g}°"
            )
    elif limits["max_travel_deg"] is None:
        if not all(limits["goal_deg"] + limits["tolerance_deg"] < q <= 0 for q in gripper):
            raise ValueError("回开起点不符，正常回开只允许向外运动")
    elif not all(
        limits["tolerance_deg"] < q - limits["goal_deg"] <= limits["max_travel_deg"] for q in gripper
    ):
        raise ValueError(
            f"回开超出允许行程或方向不符，读回 {min(gripper):.2f} 至 {max(gripper):.2f}°，"
            f"目标 {limits['goal_deg']:g}°，仅允许向外超过 {limits['tolerance_deg']:g}°"
            f"且不超过 {limits['max_travel_deg']:g}°"
        )
    return {
        "deg": gripper[-1],
        "pairs": len(forces),
        "mean_N": sum(forces) / len(forces),
        "max_abs_mean_N": max(map(abs, forces)),
        "observed_seven_disabled": True,
    }


def timed_low_only(source, hold, *, score_gap=False):
    """Separate score-only losses from actual controller faults. Never change the original score."""
    s = hold["score"]
    guard = hold["identity"]["native_guard"]
    safety = hold["controller"]["safety"]
    shutdown = hold["shutdown"]
    disposition = shutdown["fault_disposition"]
    start, end = s["primary"]["start_ns"], s["primary"]["end_ns"]
    if (
        not hold["physical"]
        or hold["window_pass"]
        or hold["force_pass"]
        or s["complete"]
        or (not s["within_window_fault"] and not score_gap)
        or s["intervention"]
        or s["evidence_errors"]
        or not s["accepted"]
        or not s["first_angle_ns"]
        or not s["reset_ns"]
        or not hold["validation"]["valid"]
        or hold.get("trace_error")
        or hold.get("failure")
        or not shutdown["transport_closed"]
        or not disposition["disabled_feedback_observed"]
        or disposition.get("error")
        or disposition["reason"] != "fv04_supported_window_end"
        or not guard["approach"]
        or guard["invalid_arrivals"]
        or guard["left_limit"] != safety["hard_force_limit_left_N"]
        or guard["right_limit"] != safety["hard_force_limit_right_N"]
        or not start
        or not end
        or end - start != 3_000_000_000
    ):
        return False

    def lines(name):
        data = (source / "physical-01/trace" / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != hold["stream_sha256"][name]:
            raise ValueError("Different Q evidence")
        return [json.loads(line) for line in data.splitlines()]

    rows = lines("control.jsonl")
    writes = [r for r in rows if r.get("feedback_stage") == "force_feedback"]
    if (
        not writes
        or len(writes) != s["accepted"]
        or any(r["send_status"] != "submitted" or r["send_end_ns"] >= end for r in writes)
        or end - writes[-1]["decision_anchor_ns"] > s["window"]["max_control_gap_ns"]
        or any(
            r.get("fv04_first_native_failure")
            or r.get("submission_deadline_miss")
            or r.get("send_status") in ("unknown", "failed")
            or (r.get("fv04_terminal_watch") or {}).get("terminal_error")
            or (r.get("fv04_stop_request_ns") is not None and r["fv04_stop_request_ns"] < end)
            or (r.get("fv04_first_stop_cause") not in (None, "fv04_supported_window_end"))
            or (r["phase"] == "FAULT" and r["decision_anchor_ns"] < end)
            for r in rows
        )
        or rows[-1].get("fv04_first_stop_cause") != "fv04_supported_window_end"
    ):
        return False
    previous = None
    last = start
    low = False
    max_gap = s["window"]["max_gap_ns"]
    # The 10 ms scoring limit is stricter than the unchanged Owner freshness limit.
    freshness = int(safety["force_max_age_ms"] * 1e6) if score_gap else max_gap
    for sample in lines("raw_force.jsonl"):
        left, right = (sample["values"][k + ".normal_force"] for k in ("left", "right"))
        t = sample["arrival_timestamp_ns"]
        if (
            not sample["is_valid"]
            or not abs(left) < guard["left_limit"]
            or not abs(right) < guard["right_limit"]
            or sample["timestamp_ns"] > t
            or (
                previous is not None
                and (
                    sample["sequence"] != previous["sequence"] + 1
                    or sample["timestamp_ns"] <= previous["timestamp_ns"]
                    or t < previous["arrival_timestamp_ns"]
                )
            )
        ):
            return False
        if start <= t <= end:
            if t - last > freshness or (score_gap and t - sample["timestamp_ns"] > freshness):
                return False
            low |= (left + right) * 0.5 < guard["minimum"] or (t >= s["reset_ns"] and min(left, right) <= 0)
            last = t
        previous = sample
    gap_only = (
        score_gap
        and not s["within_window_fault"]
        and max(s["primary"]["longest_gap_ns"], s["diagnostic"]["longest_gap_ns"]) > max_gap
    )
    return (low or gap_only) and end - last <= freshness


def reviewed_low_force(source, batch, closed, hold):
    """Require the continuation agreement and the independently verified command count."""
    return (
        batch.get("purpose") == Q_PURPOSE
        and batch.get("mode") == FIXED_PLACEMENT
        and batch.get("after_stop") in CONTINUATIONS
        and batch.get("low_force_rule") == Q_LOW_RULE
        and closed.get("continuation_reason") == Q_LOW_RULE
        and not closed["window"]
        and closed["verified_submissions"] == hold["score"]["accepted"]
        and timed_low_only(source, hold, score_gap=batch["after_stop"] == Q07_FAILURE)
    )


def release_source(base):
    """Check the original permanently stopped placement, including any unknown final write."""
    root = Path(__file__).resolve().parents[3] / "outputs/fv04"
    rec = RELEASES[base.name]
    old = root / rec.site
    d = old / rec.station
    fault = read_bound(old, {"sha": rec.failure}, "fault.json", "sha")
    batch = read_bound(old, {"sha": rec.scope}, "onsite.json", "sha")
    closed = read_bound(d, {"sha": rec.receipt}, "closed.json", "sha")
    hold = read_bound(d, closed, "physical-01/execution.json", "receipt")
    check_q_batch(batch, read_bound(old, batch, "lock.json", "lock"))
    disposition = hold["shutdown"]["fault_disposition"]
    if (
        base.resolve() != root / rec.release_site / base.name
        or not (old / "STOP").is_file()
        or any((d / k).exists() for k in ("opening-01", "STOP", "observed.json", "reviewed.json"))
        or {p.name for p in old.glob("Q??")}
        != {r["station"] for r in batch["order"] if r["number"] <= closed["item"]["number"]}
        or fault["row"] != closed["item"]
        or fault["stage"] != "hold"
        or closed["reviewed"]
        or closed["operator_stop"]
        or closed["window"]
        or not all(closed[k] is True for k in ("closed", "disabled", "resources_released"))
        or not hold["physical"]
        or not hold["validation"]["valid"]
        or not hold["shutdown"]["transport_closed"]
        or not disposition["disabled_feedback_observed"]
        or disposition["error"]
        or not disposition["outstanding_query_accounted"]
        or hold["score"]["intervention"]
        or hold["score"]["evidence_errors"]
        or hold["score"]["accepted"] != closed["verified_submissions"]
        or (base.name == Q05_RELEASE and not timed_low_only(d, hold))
    ):
        raise ValueError("Different interrupted Q row or release location")
    if base.name == Q07_RELEASE:
        control = (d / "physical-01/trace/control.jsonl").read_bytes()
        rows = [json.loads(line) for line in control.splitlines()]
        reason = "gripper: TimeoutError: B601 read has less than one millisecond remaining"
        if (
            hashlib.sha256(control).hexdigest() != hold["stream_sha256"]["control.jsonl"]
            or disposition["reason"] != reason
            or rows[-1]["failure_reason"] != reason
            or [r["tick_id"] for r in rows if r["send_status"] == "unknown"] != [167]
            or rows[-1]["q_sent_deg"] is not None
            or rows[-1]["gripper_action_source"] != "student"
            or hold["score"]["accepted"] != 148
            or not (old.parent / Q05_RELEASE / "completed.json").is_file()
        ):
            raise ValueError("Different terminal read timeout")
    return d, batch, closed, fault


def release_authority(base, user):
    """Match only the new release authority and link it to the original terminal stop."""
    source, prior, closed, fault = release_source(base)
    rec = RELEASES[base.name]
    grant = json.loads((base / "onsite.json").read_bytes())
    start = read_bound(base, grant, "running.json", "launch")
    if (
        user["trigger"] != base.name
        or user["grasp"] != rec.receipt
        or user["scope"] != digest(grant)
        or user["batch"] != grant["id"]
        or user["site"] != grant["site"]
        or user["site"] != base.resolve().as_posix()
        or digest(grant["confirmation"]) != rec.confirmation_sha256
        or grant["fault"] != rec.failure
        or grant["grasp"] != rec.receipt
        or start["id"] != grant["id"]
        or not fault["when"] < start["when"] < user["when"]
        or user["item"] != closed["item"]
        or user["limits"] != RETURN_LIMITS
        or user["rehearsal"] != grant["rehearsal"]
        or user["rehearsal"] != hashlib.sha256((base.parent / "frozen/opening.json").read_bytes()).hexdigest()
        or (base / "STOP").exists()
        or (base / rec.station / "STOP").exists()
        or (base / "fault.json").exists()
    ):
        raise ValueError("No independent one-use release authority")
    return source, prior, grant["code"]


def empty_start(raw, settings):
    """Classify a verified unloaded placement. Never move inwards or start with unverified contact."""
    initial = {"goal_deg": RETURN_LIMITS["goal_deg"], "tolerance_deg": RETURN_LIMITS["max_travel_deg"]}
    result = _disabled_read(raw, settings, ending=True, initial=initial)
    if abs(result["deg"] - RETURN_LIMITS["goal_deg"]) <= RETURN_LIMITS["tolerance_deg"]:
        return False, check_return_read(raw, settings, ending=True)
    return True, check_return_read(raw, settings)


def verify_q09_read(root, settings):
    """The first B visit stopped on a read. It cannot be reused as an executed trial or an active grant."""
    base = root / Q_CURRENT / "Q09-24-B"
    old = base / "Q09"
    fault = read_bound(base, {"receipt": Q09_PRECHECK}, "fault.json", "receipt")
    probe = read_bound(old, {"receipt": Q09_PROBE}, "open-passive.json", "receipt")
    if (
        not (base / "STOP").is_file()
        or fault["row"] != q_registration("AB")["order"][8]
        or not empty_start(probe, settings)[0]
        or {p.name for p in base.glob("Q??")} != {"Q09"}
        or any(
            (old / p).exists()
            for p in (
                "owner-claimed.json",
                "physical-consumed.json",
                "physical-01",
                "closed.json",
                "opening-01",
            )
        )
    ):
        raise ValueError("Q09 has already issued commands or has different evidence")
    return probe


def empty_request(parent, request, before):
    """Bind the first unloaded read and a fresh second read to this placement only."""
    base = parent.parent
    batch = json.loads((base / "onsite.json").read_bytes())
    lock = read_bound(base, batch, "lock.json", "lock")
    check_q_batch(batch, lock)
    settings = request["settings_sha256"]
    initial = read_bound(parent, request, "placement.json", "placement")
    needs, state = empty_start(initial, settings)
    still_needs, current = empty_start(before, settings)
    root = Path(__file__).resolve().parents[3] / "outputs/fv04"
    item = batch["order"][0]
    if (
        not needs
        or not still_needs
        or abs(current["deg"] - state["deg"]) > RETURN_LIMITS["tolerance_deg"]
        or parent.name != "placement"
        or base.parent.resolve() != root / Q_PLACEMENTS
        or batch.get("empty_start_return") != EMPTY_RETURN
        or batch.get("precheck") != Q09_PRECHECK
        or batch.get("after_stop") != Q07_FAILURE
        or batch["first"] not in (9, 25, 41)
        or batch["path"] != base.resolve().as_posix()
        or request["site"] != batch["path"]
        or request["trigger"] != EMPTY_RETURN
        or request["batch"] != batch["authority_id"]
        or request["item"] != item
        or request["scope"] != digest(batch)
        or request["limits"] != RETURN_LIMITS
        or lock["return_limits"] != RETURN_LIMITS
        or request["explicit_one_return"] is not True
        or request["rehearsal"] != batch["opening_rehearsal"]
        or request["rehearsal"]
        != hashlib.sha256((base.parent / "frozen/opening.json").read_bytes()).hexdigest()
        or not initial["angle_batches"][-1]["completed_ns"]
        < request["when"]
        < before["angle_batches"][0]["started_ns"]
    ):
        raise ValueError("No fresh fixed-placement outward request")
    if item["number"] == 9:
        original = verify_q09_read(root, settings)
        if abs(state["deg"] - empty_start(original, settings)[1]["deg"]) > RETURN_LIMITS["tolerance_deg"]:
            raise ValueError("B placement changed after the first probe")
    return batch, lock, current


def claim_empty(config, limits, live, dest, user, token, before, profile):
    """Consume one bounded outward motion before any hold in a newly confirmed, unloaded placement."""
    parent = dest.parent
    base = parent.parent
    batch, lock, state = empty_request(parent, user, before)
    row = user["item"]
    now = time.perf_counter_ns()
    fixture = json.loads((base.parent / "frozen" / row["station"] / "preflight.json").read_bytes())
    if (
        cycle_index(base, batch, lock, row) != 0
        or list(base.glob("Q??"))
        or config.trace_root.resolve() != parent / "opening-01/trace"
        or config.trace_root.exists()
        or any((dest / key).exists() for key in ("return.json", "closed.json", "owner-claimed.json"))
        or (parent / "STOP").exists()
        or (base / "STOP").exists()
        or live.stopfile.resolve() != parent / "STOP"
        or live.batch_stop.resolve() != base / "STOP"
        or live.stop.is_set()
        or uuid.UUID(user["id"]).hex != user["id"]
        or not 0 < now - user["when"] < 30_000_000_000
        or not user["when"] < before["raw_force"][-1]["arrival_timestamp_ns"] < now
        or profile["code"] != batch["code"]
        or fixture["revision"] != batch["code"]
        or user["settings_sha256"] != profile["settings_sha256"]
        or any(profile[k] != fixture[k] for k in ("settings_sha256", "calibration_sha256", "safety"))
        or asdict(limits) != {**RETURN_LIMITS, "measured_deg": state["deg"]}
        or config.dry_run
        or not config.allow_motion
        or config.backend != "b601"
        or config.teacher.force_target_N != 0
        or config.runtime.joint_names != ("gripper",)
        or config.b601.startup_mode != "prepare_disabled_gripper"
        or config.b601.control.fault_action != "disable_gripper"
        or asdict(config.safety) != fixture["safety"]
        or asdict(config.teacher) != profile["teacher"]
        or config.runtime.object_id != "fv04_attended_unload"
        or digest(asdict(config.runtime)) != digest(profile["runtime"])
    ):
        raise ValueError("Outward preparation not permitted")
    with (dest / "owner-claimed.json").open("x", encoding="utf8") as f:
        json.dump({"id": user["id"], "request": token["request"], "when": now}, f)


def opening_manifest(parent):
    """Require the separate return receipt when consuming a reported unload in this protocol."""
    dest = parent / "opening-01"
    outcome = json.loads((dest / "closed.json").read_bytes())
    user = read_bound(dest, outcome, "request.json", "request")
    shared = user.get("trigger") == "01-A" and user.get("before_source") == "post-stop.json"
    pre = (
        read_bound(parent, outcome, "post-stop.json", "before")
        if shared
        else read_bound(dest, outcome, "unload-before.json", "before")
    )
    post = read_bound(dest, outcome, "unload-after.json", "after")
    motion = read_bound(dest, outcome, "return.json", "motion")
    recovery = user.get("trigger") in RELEASES
    source, version = parent, None
    if user.get("trigger") in ("fv05_step_separate_open", "fv05_gap_open"):
        from .fv05_station import gap_opening, interrupted_opening

        check = gap_opening if user["trigger"] == "fv05_gap_open" else interrupted_opening
        source, _, version = check(parent.parent, user)
        if parent != parent.parent / source.name:
            raise ValueError("Wrong interrupted station")
        recovery = True
    elif user.get("trigger") == "fv05_F001_return":
        from .fv05_station import separate_return

        source, _, version = separate_return(parent.parent, user)
        recovery = True
    elif recovery:
        source, _, version = release_authority(parent.parent, user)
    if user.get("trigger") == EMPTY_RETURN:
        batch, _, _ = empty_request(parent, user, pre)
        item, version = batch["order"][0], batch["code"]
    else:
        previous = read_bound(source, user, "closed.json", "grasp")
        if (not recovery and not previous["reviewed"]) or previous["operator_stop"]:
            raise ValueError("Unverified previous hold")
        item = previous["item"]
        if not recovery:
            version = previous["version"]
    owner = json.loads((dest / "owner-claimed.json").read_bytes())
    limits = motion["limits"]
    expected = user["limits"] if user.get("trigger") == "fv05_gap_open" else RETURN_LIMITS
    if user.get("trigger") == "01-A":
        from .fv01a import capture_return

        batch = json.loads((parent / "onsite.json").read_bytes())
        plan = read_bound(parent.parent, batch, "lock.json", "lock")
        if (
            plan["purpose"] != "01-A"
            or user["scope"] != digest(batch)
            or item != plan["order"][item["number"] - 1]
            or parent.name != item["station"]
        ):
            raise ValueError("01-A return does not match the attended plan")
        if shared:
            hold = read_bound(parent, previous, "physical-01/execution.json", "receipt")
            if outcome["before"] != previous["post"] or not _fresh_stop_read(hold, pre, user, owner["when"]):
                raise ValueError("回开起点与本抓停机读回不一致")
        expected = capture_return(plan, replay=True)
    if user.get("trigger") == "fv05_v3b_screen_outward":
        from .fv05_screen import check_return

        batch = json.loads((parent.parent / "onsite.json").read_bytes())
        lock = read_bound(parent.parent, batch, "lock.json", "lock")
        approval = json.loads((parent / "approval.json").read_bytes())
        hold = read_bound(parent, previous, "physical-01/execution.json", "receipt")
        expected = check_return(parent.parent, batch, lock, user, item, approval, previous, hold)
    if user.get("trigger") == "fv05_batch_return" and (
        "return_deg" in item or user["limits"] != RETURN_LIMITS
    ):
        from .fv05_station import approved_return, validate_lock

        approval = json.loads((parent / "approval.json").read_bytes())
        batch = read_bound(parent, approval, "batch.json", "batch_sha256")
        lock = read_bound(parent.parent, batch, "lock.json", "lock")
        validate_lock(lock)
        if (
            user["scope"] != digest(batch)
            or previous["batch_sha256"] != digest(batch)
            or batch.get("program") != lock.get("program")
            or batch["study"] != lock["study"]
            or batch.get("return_stroke_deg", 26.0) != lock["return_limits"]["max_travel_deg"]
            or batch.get("return_motion") != lock.get("return_motion")
            or lock["order"][item["number"] - 1] != item
            or user["rehearsal"] != batch["opening_rehearsal"]
        ):
            raise ValueError("Return receipt detached from the approved schedule")
        expected = approved_return(batch, item)
    state = check_return_read(post, user["settings_sha256"], ending=True, goal_deg=expected["goal_deg"])
    start = check_opening_start(pre, user["settings_sha256"], expected)
    if (
        owner["request"] != outcome["request"]
        or owner["id"] != user["id"]
        or user["item"] != item
        or not user["explicit_one_return"]
        or user["limits"] != expected
        or limits != {**expected, "measured_deg": start["deg"]}
        or motion["physical"] is not True
        or motion["valid"] is not True
        or not motion["reached"]
        or not motion["released"]
        or not motion["shutdown"]["fault_disposition"]["disabled_feedback_observed"]
        or motion["shutdown"]["fault_disposition"].get("error")
        or not motion["shutdown"]["transport_closed"]
        or motion["code"] != version
        or motion["interruption"] is not None
        or outcome["state"] != state
        or outcome["item"] != item
        or (
            not shared
            and not user["when"]
            < pre["angle_batches"][0]["started_ns"]
            < pre["raw_force"][-1]["arrival_timestamp_ns"]
            < owner["when"]
        )
        or not owner["when"] < motion["shutdown"]["completed_ns"] < post["angle_batches"][0]["started_ns"]
    ):
        raise ValueError("Unverified one-click position return")
    return hashlib.sha256((dest / "closed.json").read_bytes()).hexdigest()


def _fresh_stop_read(hold, stop, request, now):
    """Use only this hold's disabled readback, between shutdown and its immediate outward request."""
    last = stop["raw_force"][-1]["arrival_timestamp_ns"]
    return (
        request.get("before_source") == "post-stop.json"
        and hold["shutdown"]["completed_ns"]
        < stop["angle_batches"][0]["started_ns"]
        < last
        < request["when"]
        < now
        and now - last < 30_000_000_000
    )


def claim_opening(config, limits, live):
    """Consume one foreground outward request after the scored action's independent disabled readback."""
    trace = Path(config.trace_root).resolve()
    dest = trace.parent
    parent = dest.parent
    base = parent.parent
    token = json.loads((dest / "bound.json").read_bytes())
    user = read_bound(dest, token, "request.json", "request")
    recovery = user.get("trigger") in RELEASES
    source = parent
    gap_return = user.get("trigger") == "fv05_gap_open"
    if user.get("trigger") == "fv05_step_separate_open" or gap_return:
        from .fv05_station import gap_opening, interrupted_opening

        check = gap_opening if gap_return else interrupted_opening
        source, batch, version = check(base, user)
        if (
            parent != base / source.name
            or (dest / "owner-claimed.json").exists()
            or (parent / "record.json").exists()
        ):
            raise ValueError("Wrong or consumed interrupted hold")
        recovery = True
    elif user.get("trigger") == "fv05_F001_return":
        from .fv05_station import separate_return

        source, batch, version = separate_return(base, user)
        if parent != base / source.name or (base / "F001" / "record.json").exists():
            raise ValueError("Consumed FV05 separate return")
        recovery = True
    elif recovery:
        source, batch, version = release_authority(base, user)
        if (base / "completed.json").exists() or parent != base / source.name:
            raise ValueError("Consumed separate release")
    elif user.get("trigger") == "01-A":
        batch = json.loads((source / "onsite.json").read_bytes())
        version = batch["code"]
    elif user.get("trigger") == "fv05_batch_return":
        batch = json.loads((source / "batch.json").read_bytes())
        if batch.get("purpose") != "fv05_between_grasp":
            raise ValueError("Wrong batch return")
        version = batch["code"]
    else:
        batch = json.loads((base / "onsite.json").read_bytes())
        version = batch["code"]
    lock = read_bound(source.parent, batch, "lock.json", "lock")
    collection = user.get("trigger") == "01-A"
    if not collection:
        before = read_bound(dest, token, "unload-before.json", "before")
    profile = read_bound(dest, token, "profile.json", "profile")
    if user.get("trigger") == EMPTY_RETURN:
        return claim_empty(config, limits, live, dest, user, token, before, profile)
    closed = read_bound(source, user, "closed.json", "grasp")
    hold = read_bound(source, closed, "physical-01/execution.json", "receipt")
    stop = read_bound(source, closed, "post-stop.json", "post")
    row = closed["item"]
    ctrl = hold["controller"]
    owner = json.loads((source / "owner-claimed.json").read_bytes())
    grip = json.loads((source / "approval.json").read_bytes())
    paired = batch["purpose"] == Q_PURPOSE
    if paired:
        check_q_batch(batch, lock)
        check_q_policy(row["method"], ctrl)
        if (
            grip["purpose"] != Q_PURPOSE
            or grip["batch_sha256"] != digest(batch)
            or closed["batch_sha256"] != digest(batch)
            or (not recovery and user["scope"] != digest(batch))
            or hold["identity"]["sha256"] != ctrl["policy"]["sha256"]
        ):
            raise ValueError("Unmatched Q request")
    learning = batch["purpose"] == "fv05_between_grasp"
    from .fv05_screen import OUTWARD, PURPOSE as SCREEN, check_return
    from .fv05_v3b_learning import ADAPT

    screen = batch["purpose"] in (SCREEN, ADAPT)
    if screen != (user.get("trigger") == OUTWARD):
        raise ValueError("A screening return cannot use a legacy or recovery ticket")
    expected = RETURN_LIMITS
    if collection != (batch["purpose"] == "01-A"):
        raise ValueError("Mismatched collection return")
    if collection:
        from .fv01a import verify_opening

        if token["before"] != closed["post"]:
            raise ValueError("回开起点没有绑定本抓停机读回")
        expected, state = verify_opening(source, batch, lock, user, row, grip, hold, config, stop)
    elif screen:
        expected = check_return(base, batch, lock, user, row, grip, closed, hold)
    elif gap_return:
        from .fv05_station import approved_return

        expected = approved_return(batch, row)
        if (
            not learning
            or lock["return_motion"] != batch["return_motion"]
            or lock["return_limits"]
            != {**{k: v for k, v in expected.items() if k != "goal_deg"}, "goals_deg": [expected["goal_deg"]]}
        ):
            raise ValueError("Changed interrupted return limits")
    elif learning and not recovery:
        from .fv05_station import approved_return, check_learning_return

        check_learning_return(base, batch, lock, user, row, grip, closed, hold)
        expected = approved_return(batch, row)
    elif not recovery:
        check_cycle_return(base, batch, lock, user, row)
    if not collection:
        state = check_opening_start(before, ctrl["settings_sha256"], expected)
    reference = closed["after_deg"]
    if user.get("trigger") == "fv05_step_separate_open" or gap_return:
        from .fv05_station import rechecked_start

        reference = rechecked_start(base, user, before)
    now = time.perf_counter_ns()
    if (
        trace.name != "trace"
        or dest.name != "opening-01"
        or trace.exists()
        or (dest / "return.json").exists()
        or (parent / "observed.json").exists()
        or (parent / "STOP").exists()
        or (base / "STOP").exists()
        or live.stopfile.resolve() != parent / "STOP"
        or live.batch_stop.resolve() != base / "STOP"
        or live.stop.is_set()
        or (parent / "opening-01").resolve() != dest
        or parent.name != row["station"]
        or user["site"] != base.resolve().as_posix()
        or source.parent.resolve().as_posix() != batch["path"]
        or (not recovery and user["batch"] != batch["authority_id"])
        or batch["authority_id"] != grip["batch"]
        or not batch["authorization_source"].strip()
        or not batch["opening_authorization"].strip()
        or batch["purpose"]
        not in (
            "two_bottle_development",
            DEMO_PURPOSE,
            Q_PURPOSE,
            "fv05_between_grasp",
            SCREEN,
            ADAPT,
            "01-A",
        )
        or lock["purpose"] != batch["purpose"]
        or (
            _is_demo(batch)
            and (
                batch.get("mode") != FIXED_PLACEMENT
                or ctrl["profile"] != DEMO_PROFILE
                or grip["purpose"] != DEMO_PURPOSE
                or row["method"] != "fixed"
                or hold["identity"]["method"] != "fixed_ip"
                or (ctrl["teacher"]["kp_deg_per_N"], ctrl["teacher"]["ki_deg_per_N_s"]) != DEMO_LAW
            )
        )
        or (
            not paired
            and not learning
            and not screen
            and not collection
            and batch["through"] not in ((24,) if _is_demo(batch) else (32, 48))
        )
        or not 1 <= row["number"] <= batch["through"]
        or lock["order"][row["number"] - 1] != row
        or user["item"] != row
        or user["explicit_one_return"] is not True
        or uuid.UUID(user["id"]).hex != user["id"]
        or lock["code"] != batch["code"]
        or version != profile["code"]
        or lock["code"] != hold["code"]
        or (
            (not learning or recovery)
            and not gap_return
            and not screen
            and lock["return_limits"] != (expected if collection else RETURN_LIMITS)
        )
        or user["limits"] != expected
        or profile["limits"] != expected
        or config.initial_position_deg != expected["goal_deg"]
        or (not collection and not recovery and batch["opening_rehearsal"] != user["rehearsal"])
        or user["settings_sha256"] != ctrl["settings_sha256"]
        or profile["settings_sha256"] != ctrl["settings_sha256"]
        or profile["calibration_sha256"] != ctrl["calibration_sha256"]
        or not all(closed[k] is True for k in ("disabled", "resources_released", "closed"))
        or (not recovery and not closed["reviewed"])
        or closed["operator_stop"]
        or not hold["physical"]
        or (not recovery and not hold["window_pass"] and not reviewed_low_force(source, batch, closed, hold))
        or hold["score"]["intervention"]
        or hold["score"]["evidence_errors"]
        or not hold["shutdown"]["fault_disposition"]["disabled_feedback_observed"]
        or not hold["shutdown"]["transport_closed"]
        or not stop["final_disabled_observed"]
        or owner["authority_id"] != grip["authority_id"]
        or hold["code"] != closed["version"]
        or not 0 < now - user["when"] < 30_000_000_000
        or not (
            _fresh_stop_read(hold, stop, user, now)
            if collection
            else stop["raw_force"][-1]["arrival_timestamp_ns"]
            < user["when"]
            < before["angle_batches"][0]["started_ns"]
            < before["raw_force"][-1]["arrival_timestamp_ns"]
            < now
        )
        or abs(state["deg"] - reference) > RETURN_LIMITS["tolerance_deg"]
        or asdict(limits) != {**expected, "measured_deg": state["deg"]}
        or config.dry_run
        or not config.allow_motion
        or config.teacher.force_target_N != 0
        or config.b601.startup_mode != "prepare_disabled_gripper"
        or config.b601.control.fault_action != "disable_gripper"
        or asdict(config.safety) != ctrl["safety"]
        or asdict(config.teacher) != profile["teacher"]
        or config.runtime.object_id != "fv04_attended_unload"
        or digest(asdict(config.runtime)) != digest(profile["runtime"])
    ):
        raise ValueError("No matching attended opening authority, unloaded gripper or stopped prior trial")
    with (dest / "owner-claimed.json").open("x", encoding="utf8") as f:
        json.dump({"id": user["id"], "request": token["request"], "when": now}, f)


V02_STOP = "175930a03df7429f564bb8d68c0f2291ad8300ea4d257911b99d7685f8949a49"
V14_STOP = "7680c4ccce88757c4ba91706350363db89d398ab8dacebe234f6aebbd0b9f6e0"
STOP_SCOPES = {V02_STOP: ("fixed-B", "V02", 1), V14_STOP: ("fixed-B-02", "V14", 5)}
FIXED_PLACEMENT = "fixed_placement_attended"
INITIAL_CODE = "a90b41cf503161e99110d76d3c3518078ddfd154"


def cycle_order(lock, slot):
    """The first B row was already completed in the separately approved single-click session."""
    if slot not in ("A", "B") or lock["return_limits"] != RETURN_LIMITS or len(lock["order"]) != 48:
        raise ValueError("Invalid fixed-placement plan")
    sequence = [x for x in lock["order"] if x["slot"] == slot and x["number"] != 1]
    if len(sequence) != (23 if slot == "B" else 24) or any(
        x["number"] != i or x["station"] != f"V{i:02}" for i, x in enumerate(lock["order"], 1)
    ):
        raise ValueError("Invalid attempt order")
    if slot == "B" and lock.get("preceding_stop") is not None:
        origin = STOP_SCOPES.get(lock["preceding_stop"])
        if origin is None or sequence[origin[2] - 1]["station"] != origin[1]:
            raise ValueError("Unsupported prior interruption")
        return sequence[origin[2] :]
    return sequence


def cycle_index(base, batch, lock, item):
    """Check instance, grant, one-use launch, completion, and previous independent opening checks."""
    slot = batch["fixed_slot"]
    paired = batch.get("purpose") == Q_PURPOSE
    if paired:
        check_q_batch(batch, lock)
        sequence = batch["order"]
        if batch.get("after_stop") in CONTINUATIONS:
            key, segments = CONTINUATIONS[batch["after_stop"]]
            rec = RELEASES[key]
            release = base.parent.parent / rec.release_site / key
            proof = read_bound(release, batch, "completed.json", "release_sha256")
            if (
                (batch["first"] == segments[0][0] and batch["prior_sha256"] != batch["release_sha256"])
                or proof["grasp"] != rec.receipt
                or not proof["completed_release"]
                or proof["opening_sha256"] != opening_manifest(release / rec.station)
            ):
                raise ValueError("Unverified independent unload before continuation")
    else:
        sequence = demo_group(batch, lock) if _is_demo(batch) else cycle_order(lock, slot)
    launch = read_bound(base, {"sha": batch["run_sha256"]}, "start.json", "sha")
    if (
        batch["mode"] != FIXED_PLACEMENT
        or batch["path"] != base.resolve().as_posix()
        or not batch["authorization_source"].strip()
        or not batch["opening_authorization"].strip()
        or batch["through"] != (24 if _is_demo(batch) else 48)
        or batch["max_cycles"] != len(sequence)
        or batch["order"] != sequence
        or batch["code"] != lock["code"]
        or lock.get("series_allowed") != FIXED_PLACEMENT
        or batch["safety_scope"]
        != {
            "fixed_supported": True,
            "hands_clear": True,
            "emergency_stop_staffed": True,
            "operator_present": True,
            "stationary": True,
            "automatic_return_on_normal": True,
        }
        or launch["batch"] != batch["authority_id"]
        or launch["slot"] != slot
        or launch["lock"] != batch["lock"]
        or (paired and launch.get("prior_sha256") != batch["prior_sha256"])
        or (base / "STOP").exists()
        or (base / "completed.json").exists()
        or (base / "fault.json").exists()
        or not (base / "running.json").is_file()
        or item not in sequence
    ):
        raise ValueError("Missing or stopped fixed-placement authorization")
    run = json.loads((base / "running.json").read_bytes())
    if run["scope"] != digest(batch) or run["launch"] != batch["run_sha256"]:
        raise ValueError("Approval changed after launch")
    i = sequence.index(item)
    if any((base / x["station"]).exists() for x in sequence[i + 1 :]):
        raise ValueError("Non-monotone physical ledger")
    if i:
        prev = base / sequence[i - 1]["station"]
        hand = json.loads((prev / "reviewed.json").read_bytes())
        closed = read_bound(prev, hand, "closed.json", "closed_sha256")
        if (
            (prev / "STOP").exists()
            or closed["item"] != sequence[i - 1]
            or not closed["reviewed"]
            or not hand["machine_verified"]
            or hand["batch"] != batch["authority_id"]
            or hand["next"] != item
            or hand["opening_sha256"] != opening_manifest(prev)
        ):
            raise ValueError("Previous position return or session was not confirmed")
    if paired and batch["first"] <= 32 < item["number"]:
        audit = json.loads((base / "interim.json").read_bytes())
        if (
            audit["total"] != 32
            or audit["scope"] != digest(batch)
            or audit["prior_sha256"] != batch["prior_sha256"]
            or audit["receipts"]
            != [
                hashlib.sha256((base / r["station"] / "reviewed.json").read_bytes()).hexdigest()
                for r in sequence
                if r["number"] <= 32
            ]
        ):
            raise ValueError("Missing fixed Q cumulative review")
    if not paired and not _is_demo(batch) and slot == "A" and i >= 8:
        audit = json.loads((base / "interim.json").read_bytes())
        if (
            audit["total"] != 32
            or audit["scope"] != digest(batch)
            or audit["receipts"]
            != [
                hashlib.sha256((base / r["station"] / "reviewed.json").read_bytes()).hexdigest()
                for r in sequence[:8]
            ]
            or audit["prior_24"] != batch["prior_sha256"]
        ):
            raise ValueError("No verified cumulative 32-cycle review")
    return i


def check_cycle_decision(base, batch, lock, doc, item):
    """Never convert a scheduler decision to a manual click or reuse the original single-shot permission."""
    index = cycle_index(base, batch, lock, item)
    if lock.get("preceding_stop") and batch["fixed_slot"] == "B":
        if batch["prior_sha256"] != lock["preceding_stop"]:
            raise ValueError("Different interrupted scope")
        validate_recheck(base, batch)
    if (
        doc.get("decision") != FIXED_PLACEMENT
        or doc["item"] != item
        or doc["ordinal"] != index + 1
        or doc["batch_sha256"] != digest(batch)
        or doc["site"] != batch["path"]
        or doc.get("independent_reposition") is not False
        or not doc["safety_confirmed"]
        or not doc.get("id")
    ):
        raise ValueError("Unbound automatic cycle")


def check_cycle_return(base, batch, lock, user, row):
    """A cycle may authorize exactly one return only from its own just-closed hold."""
    if batch.get("mode") == FIXED_PLACEMENT:
        i = cycle_index(base, batch, lock, row)
        if (
            user.get("trigger") != FIXED_PLACEMENT
            or user.get("scope") != digest(batch)
            or user.get("ordinal") != i + 1
        ):
            raise ValueError("Wrong fixed-placement return")
    elif user.get("trigger", "explicit_local_click") != "explicit_local_click":
        raise ValueError("A per-click session may not return automatically")


def validate_recheck(base, batch):
    """Reconcile the new non-actuating read with the stopped previous scope before the next attempt."""
    previous = batch["prior_sha256"]
    if previous not in STOP_SCOPES:
        raise ValueError("Unknown prior session")
    site, station, _ = STOP_SCOPES[previous]
    old = base.parent / site
    if (
        not batch.get("readback_authorized")
        or not (old / "STOP").is_file()
        or hashlib.sha256((old / "fault.json").read_bytes()).hexdigest() != previous
    ):
        raise ValueError("Previous stop or new scope not verified")
    record = json.loads((base / "restart-check.json").read_bytes())
    data = read_bound(base, record, "restart.json", "raw")
    if (
        record["scope"] != digest(batch)
        or data["phase_seconds"] != [1.5]
        or check_start_read(data, record["settings"], batch, batch["order"][0]) != record["state"]
        or record["settings"]
        != json.loads((old / station / "physical-01/preflight.json").read_bytes())["settings_sha256"]
        or data["angle_batches"][0]["started_ns"] <= json.loads((old / "fault.json").read_bytes())["when"]
    ):
        raise ValueError("Unverified separate restart observation")
    return record["state"]
