"""Bind the single approved physical comparison to its exact run directory before any I/O."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import asdict
from pathlib import Path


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


def stage_binding(base, through):
    """Bind the reviewed handoffs to this batch and the actual immutable control receipts."""
    if through not in (32, 48):
        raise ValueError("Unknown stage")
    batch = json.loads((base / "onsite.json").read_bytes())
    lock = read_bound(base, batch, "lock.json", "lock")
    if (
        batch["path"] != base.resolve().as_posix()
        or batch["through"] not in (32, 48)
        or batch["through"] < through
        or batch["code"] != lock["code"]
        or len(lock["order"]) != 48
        or (base / "STOP").exists()
    ):
        raise ValueError("Invalid stage or stopped batch")
    handoffs = []
    controls = []
    accepted = 0
    for row in lock["order"][:through]:
        d = base / row["station"]
        obs = json.loads((d / "observed.json").read_bytes())
        closed = read_bound(d, obs, "closed.json", "closed_sha256")
        execution = read_bound(d, closed, "physical-01/execution.json", "receipt")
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
        "no_reselection": True,
    }


def verify_stage(base, through):
    """Verify the prior control audit before crossing the registered 32 or 48 boundary."""
    path = base / ("interim.json" if through == 32 else "finished.json")
    if not path.is_file():
        raise ValueError(f"Missing {through}-row audit")
    result = json.loads(path.read_bytes())
    expected = stage_binding(base, through)
    if any(result.get(k) != v for k, v in expected.items()) or set(
        result.get("adaptive_effective_by_slot", {})
    ) != {"A", "B"}:
        raise ValueError("Unbound control audit")


DEMO_PURPOSE = "supported_ip_demonstration"
DEMO_PROFILE = "supported_teacher_2_25_v1"
DEMO_LAW = (2.0, 25.0)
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
    if (
        batch["purpose"] not in ("two_bottle_development", DEMO_PURPOSE)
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
        or batch["through"] not in ((24,) if demo else (32, 48))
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
        or info["profile"] != (DEMO_PROFILE if demo else "bottles_field_23_v1")
        or info["target_N"] not in (2.0, 3.0)
        or info["tune_sha256"] != lock["tune"]
        or lock["physical"] is not False
        or len(lock["order"]) != (24 if demo else 48)
    ):
        raise ValueError("Missing attended 2/3 N batch evidence")
    row = lock["order"][number - 1]
    if (
        local["item"] != row
        or site.name != row["station"]
        or row["station"] != (f"D{number:02}" if demo else f"V{number:02}")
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
        prev = base / f"V{number - 1:02}"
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
        ):
            raise ValueError("Previous row did not close normally")
    if row["method"] in ("fixed", "adaptive"):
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
    mock = read_bound(site, token, "isolated-mock/execution.json", "mock")
    pre = read_bound(site, token, "open-passive.json", "passive")
    info = read_bound(site, token, "physical-01/preflight.json", "contract")
    uid = approval["authority_id"]
    if approval["purpose"] in ("two_bottle_development", DEMO_PURPOSE):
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
        or info["slot"] not in ("A", "B")
        or info["policy"] != policy.identity
        or context.checkpoint_sha256 != policy.identity["sha256"]
        or approval["code"] != info["revision"]
        or approval["contract_sha256"] != digest(info)
        or digest(asdict(config.runtime)) != digest(info["runtime"])
        or asdict(config.safety) != info["safety"]
        or asdict(config.teacher) != info["teacher"]
        or asdict(context.supported) != info["supported"]
        or context.coordinate_token != info["calibration_sha256"]
        or mock["controller"] != info
        or mock["physical"]
        or not mock["window_pass"]
        or mock["code"] != info["revision"]
        or mock["identity"]["sha256"] != policy.identity["sha256"]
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
                "bottle_body",
                "unloaded_start",
                "intact_and_closed",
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


def check_return_read(raw, settings_sha256, *, ending=False):
    """Always enforce the original opening bounds at return, regardless of the starting pose."""
    return _disabled_read(raw, settings_sha256, ending=ending, initial=None)


def _disabled_read(raw, settings_sha256, *, ending, initial):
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
    limits = RETURN_LIMITS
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
            raise ValueError("Final independent angle missed fixed position")
    elif not all(
        limits["tolerance_deg"] < q - limits["goal_deg"] <= limits["max_travel_deg"] for q in gripper
    ):
        raise ValueError("Return would not be an outward motion in its envelope")
    return {
        "deg": gripper[-1],
        "pairs": len(forces),
        "mean_N": sum(forces) / len(forces),
        "max_abs_mean_N": max(map(abs, forces)),
        "observed_seven_disabled": True,
    }


def opening_manifest(parent):
    """Require the separate return receipt when consuming a reported unload in this protocol."""
    dest = parent / "opening-01"
    outcome = json.loads((dest / "closed.json").read_bytes())
    user = read_bound(dest, outcome, "request.json", "request")
    pre = read_bound(dest, outcome, "unload-before.json", "before")
    post = read_bound(dest, outcome, "unload-after.json", "after")
    motion = read_bound(dest, outcome, "return.json", "motion")
    previous = read_bound(parent, user, "closed.json", "grasp")
    owner = json.loads((dest / "owner-claimed.json").read_bytes())
    limits = motion["limits"]
    state = check_return_read(post, user["settings_sha256"], ending=True)
    start = check_return_read(pre, user["settings_sha256"])
    if (
        owner["request"] != outcome["request"]
        or owner["id"] != user["id"]
        or not previous["reviewed"]
        or previous["operator_stop"]
        or user["item"] != previous["item"]
        or not user["explicit_one_return"]
        or limits != {**RETURN_LIMITS, "measured_deg": start["deg"]}
        or motion["physical"] is not True
        or motion["valid"] is not True
        or not motion["reached"]
        or not motion["released"]
        or not motion["shutdown"]["fault_disposition"]["disabled_feedback_observed"]
        or motion["shutdown"]["fault_disposition"].get("error")
        or not motion["shutdown"]["transport_closed"]
        or motion["code"] != previous["version"]
        or motion["interruption"] is not None
        or outcome["state"] != state
        or outcome["item"] != previous["item"]
        or not user["when"]
        < pre["angle_batches"][0]["started_ns"]
        < pre["raw_force"][-1]["arrival_timestamp_ns"]
        < owner["when"]
        < motion["shutdown"]["completed_ns"]
        < post["angle_batches"][0]["started_ns"]
    ):
        raise ValueError("Unverified one-click position return")
    return hashlib.sha256((dest / "closed.json").read_bytes()).hexdigest()


def claim_opening(config, limits, live):
    """Consume one foreground outward request after the scored action's independent disabled readback."""
    trace = Path(config.trace_root).resolve()
    dest = trace.parent
    parent = dest.parent
    base = parent.parent
    batch = json.loads((base / "onsite.json").read_bytes())
    lock = read_bound(base, batch, "lock.json", "lock")
    token = json.loads((dest / "bound.json").read_bytes())
    user = read_bound(dest, token, "request.json", "request")
    before = read_bound(dest, token, "unload-before.json", "before")
    profile = read_bound(dest, token, "profile.json", "profile")
    closed = read_bound(parent, user, "closed.json", "grasp")
    hold = read_bound(parent, closed, "physical-01/execution.json", "receipt")
    stop = read_bound(parent, closed, "post-stop.json", "post")
    row = closed["item"]
    ctrl = hold["controller"]
    owner = json.loads((parent / "owner-claimed.json").read_bytes())
    grip = json.loads((parent / "approval.json").read_bytes())
    check_cycle_return(base, batch, lock, user, row)
    state = check_return_read(before, ctrl["settings_sha256"])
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
        or user["site"] != batch["path"]
        or user["batch"] != batch["authority_id"]
        or user["batch"] != grip["batch"]
        or not batch["authorization_source"].strip()
        or not batch["opening_authorization"].strip()
        or batch["purpose"] not in ("two_bottle_development", DEMO_PURPOSE)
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
        or batch["through"] not in ((24,) if _is_demo(batch) else (32, 48))
        or not 1 <= row["number"] <= batch["through"]
        or lock["order"][row["number"] - 1] != row
        or user["item"] != row
        or user["explicit_one_return"] is not True
        or uuid.UUID(user["id"]).hex != user["id"]
        or lock["code"] != batch["code"]
        or lock["code"] != profile["code"]
        or lock["code"] != hold["code"]
        or lock["return_limits"] != RETURN_LIMITS
        or user["limits"] != RETURN_LIMITS
        or batch["opening_rehearsal"] != user["rehearsal"]
        or user["settings_sha256"] != ctrl["settings_sha256"]
        or profile["settings_sha256"] != ctrl["settings_sha256"]
        or profile["calibration_sha256"] != ctrl["calibration_sha256"]
        or not all(closed[k] is True for k in ("disabled", "resources_released", "closed", "reviewed"))
        or closed["operator_stop"]
        or not hold["physical"]
        or not hold["window_pass"]
        or hold["score"]["intervention"]
        or hold["score"]["evidence_errors"]
        or not hold["shutdown"]["fault_disposition"]["disabled_feedback_observed"]
        or not hold["shutdown"]["transport_closed"]
        or not stop["final_disabled_observed"]
        or owner["authority_id"] != grip["authority_id"]
        or hold["code"] != closed["version"]
        or not 0 < now - user["when"] < 30_000_000_000
        or not stop["raw_force"][-1]["arrival_timestamp_ns"]
        < user["when"]
        < before["angle_batches"][0]["started_ns"]
        < before["raw_force"][-1]["arrival_timestamp_ns"]
        < now
        or abs(state["deg"] - closed["after_deg"]) > RETURN_LIMITS["tolerance_deg"]
        or asdict(limits) != {**RETURN_LIMITS, "measured_deg": state["deg"]}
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
    if not _is_demo(batch) and slot == "A" and i >= 8:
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
