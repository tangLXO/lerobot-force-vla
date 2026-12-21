"""FV05-specific checks on top of the existing station, stop channel and guarded return."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from lerobot.force_control.config import SafetyConfig, TeacherConfig, validate_profile
from lerobot.force_control.opening import FirstPosition
from lerobot.force_rl.fv05_continuous import (
    CONTINUOUS,
    GROUP,
    Program,
    actor_lock,
    first_grasp,
    return_motion,
    return_stroke,
)
from lerobot.force_rl.fv05_data import Exposure
from lerobot.force_rl.fv05_pilot import PILOT
from lerobot.force_rl.fv05_plan import plan
from lerobot.force_rl.fv05_release import bound, read_json
from lerobot.force_rl.fv05_retest import (
    ACTORS,
    DESIGN,
    F24_LOCK,
    PRIOR_LOCK,
    PRIOR_OPEN,
    RETEST,
    pilot_opening,
    prior_opening,
    schedule,
    select_actor,
)

from .fv04_ds42 import DS_ID, SOURCE_IP
from .fv04_station import (
    RETURN_LIMITS,
    check_return_read,
    check_unloaded_position,
    digest,
    opening_manifest,
    read_bound,
    return_limits,
)
from .fv05_cycle import VERSION, cycle_for
from .fv05_online import ContinuousWindow, LearningFeedback, LearningWindow, PilotWindow, RetestWindow
from .pilot_data import sha256_file

PURPOSE = "fv05_between_grasp"
PROFILE = "fv05_supported_online_v1"
FIXED = "fv05_attended_fixed"


def batch_return_limits(program, motion=None):
    """Only a registered continuous program can replace the single legacy opening target."""
    if motion is not None:
        if (
            program is None
            or not isinstance(motion, dict)
            or set(motion) != {"max_travel_deg", "max_seconds"}
        ):
            raise ValueError("Invalid continuous return settings")
        goals = program.starts_deg or [RETURN_LIMITS["goal_deg"]]
        limits = {**RETURN_LIMITS, **return_motion(**motion), "goals_deg": sorted(set(goals[1:] or goals))}
        del limits["goal_deg"]
        return limits
    if program is None or program.starts_deg is None:
        return RETURN_LIMITS
    limits = RETURN_LIMITS.copy()
    del limits["goal_deg"]
    limits["goals_deg"] = sorted(set(program.starts_deg[1:] or program.starts_deg))
    limits["max_travel_deg"] = program.max_return_stroke()
    return limits


def approved_return(grant, item):
    """Resolve a single endpoint from the approved order, independent of the motion request."""
    if grant.get("study") != CONTINUOUS:
        return RETURN_LIMITS
    program = ContinuousWindow.read_program(grant["program"])
    number = item["number"]
    if (
        not 1 <= number <= program.total
        or number < grant["first"]
        or grant["approved_order"][number - grant["first"]] != item
        or item.get("start_deg", RETURN_LIMITS["goal_deg"]) != program.start_at(number)
        or item.get("return_deg", RETURN_LIMITS["goal_deg"]) != program.return_at(number)
    ):
        raise ValueError("Opening target differs from the approved schedule")
    goal = program.return_at(number)
    if "return_motion" in grant:
        motion = grant["return_motion"]
        if grant["return_stroke_deg"] != motion["max_travel_deg"]:
            raise ValueError("Unapproved return travel")
        return return_limits(goal, travel=motion["max_travel_deg"], timeout=motion["max_seconds"])
    if "return_stroke_deg" in grant:
        if grant["return_stroke_deg"] != program.max_return_stroke():
            raise ValueError("Unapproved return travel")
        return return_limits(goal, travel=return_stroke(goal))
    return return_limits(goal)


def planned(slot, conditions, *, program: Program | None = None):
    """Only resolve an explicitly registered condition. An order cannot supply a real specimen."""
    if program is not None and program.slot(slot.number) != slot:
        raise ValueError("Unregistered continuous training slot")
    if program is not None and program.random is not None:
        if conditions != {}:
            raise ValueError("Unregistered random training slot or conflicting condition")
        cycle = program.cycle(slot.number)
        bottle, target = "B", cycle.initial
    else:
        if slot.condition not in conditions:
            raise ValueError("No registered condition for this slot")
        group = conditions[slot.condition]
        bottle, target = group["bottle"], group["target_N"]
        if bottle not in ("A", "B") or type(target) not in (float, int) or target not in (2.0, 3.0):
            raise ValueError("Unverified contact or target")
        protocol = group.get("program")
        if protocol not in (None, VERSION):
            raise ValueError("Unrecognized target program")
        cycle = cycle_for(slot, target) if protocol else None
    row = {
        **({"cycle": asdict(cycle)} if cycle is not None else {}),
        "station": f"F{slot.number:03}",
        "number": slot.number,
        "slot": bottle,
        "method": slot.method,
        "target_N": target,
        "plan": asdict(slot),
    }
    if program is not None and program.starts_deg is not None:
        row.update(start_deg=program.start_at(slot.number), return_deg=program.return_at(slot.number))
    if program is not None and program.bursts is not None:
        if cycle is None or bottle != "B":
            raise ValueError("Scheduled probes require the registered bottle and target cycle")
        row["bursts"] = [asdict(e) for e in program.events(slot.number)]
    return row


def _verify_bursts(policy, item):
    """Check the actual controller's event sequence, in addition to its serialized program."""
    if "bursts" not in item:
        return
    sequence = policy.sequence
    if (
        sequence.window != policy.window
        or sequence.cursor is None
        or sequence.cursor.events != sequence.events
        or [asdict(e) for e in sequence.events] != item["bursts"]
        or asdict(policy.window.cycle) != item["cycle"]
    ):
        raise ValueError("Controller probes differ from the registered schedule")


def _validate_random_profile(lock, teacher, safety, close_sign):
    """Check both configured endpoints and every drawn target against the pinned live profile."""
    validate_profile(teacher, safety, close_sign)
    spec = lock["program"]["random"]
    teacher.validate_target(spec["min_n"])
    teacher.validate_target(spec["max_n"])
    for row in lock["order"][first_grasp(lock) - 1 :]:
        for goal in row["cycle"]["goals"]:
            teacher.validate_target(goal)
            if not spec["min_n"] <= goal <= spec["max_n"]:
                raise ValueError("Target outside the requested random range")


def validate_lock(lock):
    """Bind learning visibility, order, enrollment and exact approved limits. This never grants access."""
    program = None
    if lock.get("study") == CONTINUOUS:
        program = ContinuousWindow.read_program(lock.get("program"))
        start = lock.get("continuation")
        if start:
            completed = first_grasp(lock) - 1
            if (
                start["mode"] not in ("weights", "resume")
                or start["route"] != program.route
                or start["evidence"] != "physical"
                or start["version"] != program.version_at(start["through"])
                or start["through"] % GROUP
                or not 0 <= start["through"] <= completed <= program.total
                or completed != start["completed"]
                or completed - start["through"] > GROUP
                or (start["mode"] == "weights" and (completed or not program.base_epoch))
                or (start["mode"] == "resume" and not start.get("state_sha256"))
            ):
                raise ValueError("Invalid continuous checkpoint or progress")
        elif program.base_epoch:
            raise ValueError("Missing initial actor")
        if len(lock["order"]) != program.total:
            raise ValueError("Changed continuous program or trial count")
    slots = program.slots() if program is not None else schedule(lock)
    frozen = 0
    if program is not None and "history_sha256" in lock.get("continuation", {}):
        frozen = first_grasp(lock) - 1
        if digest(lock["order"][:frozen]) != lock["continuation"]["history_sha256"]:
            raise ValueError("已完成抓次的历史排程被修改")
    expected_limits = batch_return_limits(program, lock.get("return_motion"))
    # Older authorized runs keep their original, narrower envelope during replay.
    if (
        program is not None
        and "return_motion" not in lock
        and lock["return_limits"].get("max_travel_deg") == RETURN_LIMITS["max_travel_deg"]
    ):
        expected_limits = {**expected_limits, "max_travel_deg": RETURN_LIMITS["max_travel_deg"]}
    if (
        lock["purpose"] != PURPOSE
        or lock["s0"] != DS_ID["sha256"]
        or lock["teacher"] != list(SOURCE_IP)
        or lock["return_limits"] != expected_limits
        or (
            "first_position" in lock
            and (
                program is None
                or lock["first_position"]
                != return_limits(program.start_at(min(first_grasp(lock), program.total)))
            )
        )
        or lock["schedule"]
        != digest([r["plan"] for r in lock["order"][:frozen]] + [asdict(s) for s in slots[frozen:]])
        or len(lock["code"]) != 40
        or not 1 <= len(lock["order"]) <= len(slots)
        or lock["order"][frozen:]
        != [planned(s, lock["conditions"], program=program) for s in slots[frozen : len(lock["order"])]]
        or lock.get("physical") is not False
    ):
        raise ValueError("Modified protocol or starting point")
    programs = {"cycle" in item for item in lock["order"]}
    if len(programs) != 1:
        raise ValueError("Mixed reward and hardware protocols")
    cycle = programs == {True}
    if program is not None or lock.get("study") == PILOT:
        routes = {program.route} if program is not None else {"A", "R"}
        templates = (
            [asdict(program.exposure())]
            if program is not None and program.bursts is not None
            else [asdict(Exposure(w, 5, 650, 0.04, 0.85)) for w in (0.1, 0.2, 0.4)]
        )
        if program is not None and program.random is not None:
            conditions = {}
            if any(
                lock["order"][i - 1]["cycle"] != lock["order"][i]["cycle"]
                for i in range(1, len(slots), 2)
                if i > frozen
            ):
                raise ValueError("Random training pair has different targets or times")
        else:
            conditions = {
                "X": {"bottle": "B", "target_N": 2.0, "program": VERSION},
                "Y": {"bottle": "B", "target_N": 3.0, "program": VERSION},
            }
        if (
            len(lock["order"]) != len(slots)
            or lock["mode"] != FIXED
            or not isinstance(lock.get("history"), str)
            or not Path(lock["history"]).is_absolute()
            or lock["conditions"] != conditions
            or lock["template"] not in templates
            or set(lock["configs"]) != routes
            or any(lock["configs"][r].get("route") != r for r in routes)
        ):
            raise ValueError("Altered FV05 training schedule, exposure or route")
        return
    if lock.get("study") == RETEST:
        if (
            len(lock["order"]) != 24
            or not cycle
            or lock["mode"] != FIXED
            or lock["conditions"]
            != {
                "X": {"bottle": "B", "target_N": 2.0, "program": VERSION},
                "Y": {"bottle": "B", "target_N": 3.0, "program": VERSION},
            }
            or lock["template"] is not None
            or lock["configs"] != {}
            or lock["actors"] != ACTORS
            or lock["design"] != DESIGN
            or lock["prior_lock"] != PRIOR_LOCK
            or lock["opening"] != PRIOR_OPEN
        ):
            raise ValueError("Altered frozen retest")
        return
    cfg = Exposure(**lock["template"])
    for route in ("A", "R"):
        settings = lock["configs"][route]
        if (
            settings["route"] != route
            or settings.get("utility", False) is not cycle
            or (cycle and settings["horizon_prior"])
            or settings["width"] != cfg.half_width
            or settings["shuffle"]
            or settings["weight"] != "return"
            or settings["fixed_gap_ms"]
        ):
            raise ValueError("Control ablation or wrong learning arm")
    if len(lock["order"]) > 288:
        prereg = lock.get("confirmation")
        if not prereg or not all(
            prereg.get(k)
            for k in ("methods", "benefit_ms", "cost_bounds", "n_blocks", "pilot", "interval_method")
        ):
            raise ValueError("Independent confirmation design not locked")


def check_scope(base, grant, lock, number):
    """Finite new batch, explicit start/stop, supported object and version/exploration permissions."""
    validate_lock(lock)
    retest = lock.get("study") == RETEST
    pilot = lock.get("study") == PILOT
    continuous = lock.get("study") == CONTINUOUS
    if continuous != (grant.get("study") == CONTINUOUS) or (
        continuous and grant.get("program") != lock["program"]
    ):
        raise ValueError("Wrong continuous study or approved program")
    if grant.get("first_position") != lock.get("first_position"):
        raise ValueError("Missing or altered first positioning permission")
    if continuous and grant.get("return_stroke_deg", 26.0) != lock["return_limits"]["max_travel_deg"]:
        raise ValueError("Missing or altered return travel permission")
    if grant.get("return_motion") != lock.get("return_motion"):
        raise ValueError("Missing or altered return timeout or travel permission")
    if continuous and lock["program"]["random"] is not None and grant.get("range_confirmed") is not True:
        raise ValueError("Missing local confirmation of the calibrated target range and jumps")
    if continuous and lock["program"].get("bursts") is not None and grant.get("bursts_confirmed") is not True:
        raise ValueError("Missing local confirmation of the scheduled probes")
    if pilot != (grant.get("study") == PILOT):
        raise ValueError("Wrong FV05 pilot grant")
    if pilot or continuous:
        history = Path(lock["history"])
        previous = read_json(bound(history / "F24-01/lock.json", F24_LOCK))
        if (
            grant.get("recovered") is not None
            or grant["first"] != first_grasp(lock)
            or grant["through"] != len(lock["order"])
            or grant.get("training") is not True
            or grant.get("unit_id") != "原瓶 B"
            or any(
                lock[k] != previous[k]
                for k in ("safety", "settings_sha256", "calibration_sha256", "retention")
            )
        ):
            raise ValueError("FV05 requires fresh training authority with the original stationary profile")
        pilot_opening(history)
    if retest:
        previous = read_json(bound(base.parent / "B23-04/lock.json", PRIOR_LOCK))
        reloads = read_json(bound(base / "reload.json", lock["reload"]))
        if (
            grant.get("study") != RETEST
            or grant.get("recovered") is not None
            or grant["first"] != 1
            or grant["through"] != 24
            or grant.get("training") is not False
            or grant.get("exploration") is not False
            or grant.get("actors") != ACTORS
            or grant.get("design") != DESIGN
            or grant.get("unit_id") != "原瓶 B"
            or grant.get("opening_rehearsal") != PRIOR_OPEN
            or any(
                lock[k] != previous[k]
                for k in ("safety", "settings_sha256", "calibration_sha256", "retention")
            )
            or any(
                reloads[v]["sha256"] != sha or reloads[v]["n"] != 5391 or reloads[v]["max_delta_deg"] != 0
                for v, sha in ACTORS.items()
            )
        ):
            raise ValueError("No authorized, matching physical retest")
    if (
        grant.get("purpose") != PURPOSE
        or grant.get("mode") not in ("attended_reposition", FIXED)
        or grant.get("mode") != lock.get("mode", "attended_reposition")
        or grant["code"] != lock["code"]
        or grant["path"] != base.resolve().as_posix()
        or grant["lock"] != sha256_file(base / "lock.json")
        or read_json(base / "lock.json") != lock
        or grant["opening_rehearsal"]
        != (
            PRIOR_OPEN
            if retest
            else OBSERVED_OPEN
            if grant.get("recovered") == OBSERVED_OPEN
            else sha256_file(base / "opening.json")
        )
        or not all(
            isinstance(grant.get(k), str) and grant[k].strip()
            for k in ("authority_id", "authorization_source", "opening_authorization", "session")
        )
        or uuid.UUID(grant["authority_id"]).hex != grant["authority_id"]
        or type(number) is not int
        or type(grant["first"]) is not int
        or type(grant["through"]) is not int
        or not 1 <= grant["first"] <= number <= grant["through"] <= len(lock["order"])
        or grant["approved_order"] != lock["order"][grant["first"] - 1 : grant["through"]]
        or grant["approved_exposure"] != lock["template"]
        or grant["approved_configs"] != digest(lock["configs"])
        or grant.get("version_switch") is not (not pilot)
        or any(
            grant.get(k) is not True
            for k in (
                "prior_unloaded",
                "site_ready",
                "independent_support",
                "stationary_arm",
                "hands_clear",
                "stop_ready",
                "separate_return",
            )
        )
        or (
            any(row["plan"]["learn"] for row in grant["approved_order"])
            and grant.get("exploration") is not True
        )
        or (base / "STOP").exists()
        or (base / "fault.json").exists()
    ):
        raise ValueError("No fresh, matching FV05 batch grant")
    item = lock["order"][number - 1]
    if grant["mode"] == FIXED and (
        grant.get("attended_fixed_authorized") is not True
        or grant.get("independent_reposition") is not False
        or not grant.get("unit_id")
        or not grant.get("fixed_placement")
        or any(
            row["slot"] != item["slot"]
            or ("cycle" in row) != ("cycle" in item)
            or ("cycle" not in item and row["target_N"] != item["target_N"])
            or row["plan"]["purpose"] in ("旧能力", "独立确认")
            for row in grant["approved_order"]
        )
        or grant["units"] != {item["slot"]: [grant["unit_id"]]}
    ):
        raise ValueError("Unapproved fixed-position batch")
    # Continuous training uses the previous four-grasp group at each switch and
    # the immediately preceding opening between switches. The version resolver
    # independently verifies the complete chain of released training groups.
    previous_count = GROUP if continuous and number > 1 and (number - 1) % GROUP == 0 else 1
    for i in range(max(grant["first"] if continuous else 1, number - previous_count), number):
        prior = base / f"F{i:03}"
        record = read_json(prior / "record.json")
        if (
            record["slot"] != lock["order"][i - 1]["plan"]
            or record["evidence"] != "physical"
            or ((pilot or continuous) and read_json(prior / "batch.json") != grant)
            or (prior / "STOP").exists()
            or record["opening"] != opening_manifest(prior)
            or (
                record["reason"] != "timed"
                and not (
                    number == 2
                    and grant["first"] == 2
                    and grant.get("recovered") == OBSERVED_OPEN
                    and "cycle" in item
                    and recovered_first(base) == OBSERVED_OPEN
                )
            )
        ):
            raise ValueError("Prior stop, missing independent unload or incomplete attempt")
        if not continuous and (number - 1) % 48 in (32, 0):
            review = read_json(base / f"review-{number - 1}.json")
            if (
                review["through"] != number - 1
                or review["code"] != lock["code"]
                or review["records"]
                != [sha256_file(base / f"F{i:03}" / "record.json") for i in range(1, number)]
            ):
                raise ValueError("Unreviewed or altered 32/48 checkpoint")
    return item


def verify_placement(base, item, grant, placement):
    """Check placement, pairing, loading history and first-use identity."""
    slot = item["plan"]
    if (
        placement.get("session") != grant["session"]
        or placement.get("number") != item["number"]
        or placement.get("bottle") != item["slot"]
        or placement.get("target_N") != item["target_N"]
        or placement.get("repositioned") is not (grant.get("mode") != FIXED)
        or (
            grant.get("mode") == FIXED
            and (
                placement.get("placement_id") != grant["fixed_placement"]
                or placement.get("unit_id") != grant["unit_id"]
            )
        )
        or not all(
            isinstance(placement.get(k), str) and placement[k].strip()
            for k in ("unit_id", "load_history", "grasp_point", "placement_id")
        )
        or placement["unit_id"] not in grant["units"][item["slot"]]
    ):
        raise ValueError("Missing independently witnessed actual placement or wrong specimen")
    if slot["placeholder"] and (
        placement.get("first_use") is not True
        or placement["unit_id"] != grant["confirmation_units"][slot["placeholder"]]
    ):
        raise ValueError("Unregistered first-use specimen")
    # A continuous pair is consecutive. Fixed placement and the study grant
    # bind every other opportunity, so only its own partner is relevant here.
    if grant.get("study") == CONTINUOUS:
        program = ContinuousWindow.read_program(grant.get("program"))
        if slot != asdict(program.slot(item["number"])):
            raise ValueError("Unregistered continuous placement")
        previous_n = item["number"] - 1
        previous_slots = (
            ()
            if item["number"] % 2 or item["number"] == grant["first"]
            else ((previous_n, program.slot(previous_n)),)
        )
    else:
        slots = schedule(grant) if slot["learn"] else ()
        previous_slots = ((i, slots[i - 1] if slots else None) for i in range(1, item["number"]))
    for i, other in previous_slots:
        previous = read_json(base / f"F{i:03}" / "record.json")["placement"]
        if (grant.get("mode") != FIXED and previous["placement_id"] == placement["placement_id"]) or (
            slot["placeholder"] and previous["unit_id"] == placement["unit_id"]
        ):
            raise ValueError("Reused placement or first-use specimen")
        if (
            other is not None
            and other.block == slot["block"]
            and other.method == slot["method"]
            and any(previous[k] != placement[k] for k in ("session", "unit_id", "grasp_point"))
        ):
            raise ValueError("Exploration pair changed session, instance or grasp point")


def first_position_plan(raw, settings_sha256, safety, limits, *, collection=False):
    """Choose at most one unloaded, monotonic stroke from the independent disabled read."""
    q = check_unloaded_position(raw, settings_sha256, safety)["deg"]
    goal = limits["goal_deg"]
    expected = return_limits(goal)
    if collection:
        from .fv01a import position_limits

        expected = position_limits(goal, limits["speed_deg_s"])
    if limits != expected or not safety["soft_q_min_deg"] < goal < safety["soft_q_max_deg"]:
        raise ValueError("首抓定位参数与工位不符")
    readings = [
        j["position_deg"] for b in raw["angle_batches"] for j in b["feedback"] if j["name"] == "gripper"
    ]
    if all(abs(value - goal) <= limits["tolerance_deg"] for value in readings):
        return None
    if (
        limits["max_travel_deg"] is not None
        and max(abs(value - goal) for value in readings) > limits["max_travel_deg"]
    ):
        raise ValueError(f"首抓定位从 {q:.2f}° 到 {goal:g}° 超过单次 {limits['max_travel_deg']:g}° 行程")
    if any(abs(value - goal) <= limits["tolerance_deg"] for value in readings):
        raise ValueError("首抓读回跨越到位边界，开位不稳定")
    return FirstPosition(measured_deg=q, **limits)


def claim_first_position(config, move, live):
    """Consume a single fresh first-grasp grant before any positioning transport is opened."""
    trace = config.trace_root.resolve()
    dest, site, base = trace.parent, trace.parent.parent, trace.parent.parent.parent
    token = read_json(dest / "bound.json")
    approval = read_bound(site, token, "approval.json", "approval")
    ready = read_bound(site, approval, "local-ready.json", "operator_sha256")
    if approval["purpose"] == "01-A":
        from .fv01a import initial_scope

        grant, lock, item = initial_scope(site, ready, approval, config)
        click_ns = ready["click_ns"]
        decision = "01-A"
    else:
        grant = read_bound(site, approval, "batch.json", "batch_sha256")
        lock = read_bound(base, grant, "lock.json", "lock")
        item = check_scope(base, grant, lock, grant["first"])
        verify_placement(base, item, grant, ready["placement"])
        click = read_json(base / "local-click.json")
        if (
            grant.get("study") != CONTINUOUS
            or grant["mode"] != FIXED
            or grant != read_json(base / "grant.json")
            or click.get("first_position") is not True
            or click["action"] != "start"
            or click["lock"] != grant["lock"]
            or click["return"] is not True
            or click["ready"] is not True
            or click["supervised"] is not True
            or approval["purpose"] != PURPOSE
        ):
            raise ValueError("未核实首抓自动定位许可")
        click_ns = click["when"]
        decision = FIXED
    before = read_bound(dest, token, "before.json", "before")
    profile = read_bound(dest, token, "profile.json", "profile")
    expected = first_position_plan(
        before,
        lock["settings_sha256"],
        asdict(config.safety),
        lock["first_position"],
        collection=decision == "01-A",
    )
    stamp = time.perf_counter_ns()
    if (
        approval["number"] != grant["first"]
        or approval["batch"] != grant["authority_id"]
        or approval["code"] != grant["code"]
        or approval["authority_id"] != ready["id"]
        or ready["scope"] != digest(grant)
        or ready["batch"] != grant["authority_id"]
        or ready["decision"] != decision
        or ready["safety_confirmed"] is not True
        or ready["item"] != item
        or ready["site"] != base.as_posix()
        or not click_ns
        <= ready["when"]
        < before["angle_batches"][0]["started_ns"]
        < before["raw_force"][-1]["arrival_timestamp_ns"]
        < stamp
        or stamp - ready["when"] >= 30_000_000_000
        or move != expected
        or expected is None
        or trace.name != "trace"
        or dest.name != "initial-01"
        or site.name != item["station"]
        or trace.exists()
        or any(
            (site / name).exists()
            for name in (
                "physical-01",
                "physical-consumed.json",
                "owner-claimed.json",
                "open-passive.json",
                "record.json",
                "result.json",
                "opening-01",
            )
        )
        or any((dest / name).exists() for name in ("return.json", "closed.json"))
        or live.stopfile.resolve() != site / "STOP"
        or live.batch_stop.resolve() != base / "STOP"
        or getattr(live, "abort", None) is None
        or live.abort.is_set()
        or live.check_site_stop()
        or live.stop.is_set()
        or config.backend != "b601"
        or config.dry_run
        or not config.allow_motion
        or config.b601.startup_mode != "prepare_disabled_gripper"
        or config.b601.control.fault_action != "disable_gripper"
        or config.runtime.object_id != "fv05_initial_position"
        or config.runtime.contact_condition_id != "unloaded_initial"
        or config.teacher.force_target_N != 0.0
        or config.initial_position_deg != expected.goal_deg
        or digest(asdict(config.safety)) != lock["safety"]
        or asdict(config.safety) != profile["safety"]
        or asdict(config.teacher) != profile["teacher"]
        or digest(asdict(config.runtime)) != digest(profile["runtime"])
        or profile["code"] != lock["code"]
        or profile["settings_sha256"] != lock["settings_sha256"]
        or profile["calibration_sha256"] != lock["calibration_sha256"]
        or profile["limits"] != lock["first_position"]
    ):
        raise ValueError("未核实首抓自动定位许可、实测起点或设备配置")
    with (dest / "owner-claimed.json").open("x", encoding="utf8") as stream:
        json.dump({"when": stamp, "bound": sha256_file(dest / "bound.json"), "move": asdict(move)}, stream)


def verify_first_position(site, grant, info, pre):
    """The grasp may follow a no-op or a completed, independently rechecked first positioning."""
    dest = site / "initial-01"
    receipt = read_json(dest / "closed.json")
    before = read_bound(dest, receipt, "before.json", "before")
    limits = grant["first_position"]
    move = first_position_plan(
        before,
        info["settings_sha256"],
        info["safety"],
        limits,
        collection=grant.get("purpose") == "01-A" and limits["max_travel_deg"] is None,
    )
    if receipt["after"] != sha256_file(site / "open-passive.json") or receipt["scope"] != digest(grant):
        raise ValueError("首抓定位读回与本批不一致")
    if move is None:
        if (
            pre != before
            or receipt["moved"] is not False
            or any((dest / file).exists() for file in ("owner-claimed.json", "trace", "return.json"))
        ):
            raise ValueError("到位免移动记录与实测不一致")
        return
    claim = read_bound(dest, receipt, "owner-claimed.json", "owner")
    token = read_bound(dest, claim, "bound.json", "bound")
    result = read_bound(dest, receipt, "return.json", "motion")
    shutdown = result["shutdown"]
    if (
        receipt["moved"] is not True
        or token["before"] != receipt["before"]
        or token["approval"] != sha256_file(site / "approval.json")
        or claim["move"] != asdict(move)
        or result["limits"] != asdict(move)
        or result["code"] != grant["code"]
        or not all(result[k] is True for k in ("physical", "valid", "reached", "released"))
        or result.get("interruption") is not None
        or result.get("error")
        or result.get("audit_error")
        or not shutdown["transport_closed"]
        or not shutdown["fault_disposition"]["disabled_feedback_observed"]
        or shutdown["fault_disposition"].get("error")
        or not before["raw_force"][-1]["arrival_timestamp_ns"]
        < claim["when"]
        < shutdown["completed_ns"]
        < pre["angle_batches"][0]["started_ns"]
    ):
        raise ValueError("首抓定位、关闭或失能回执未核实")


def verify_learning(site, approval, info, config, policy, context, live, pre, now):
    """Called by the physical Owner before any connection, in addition to FV04 checks."""
    base = site.parent
    grant = read_bound(site, approval, "batch.json", "batch_sha256")
    lock = read_bound(base, grant, "lock.json", "lock")
    n = approval["number"]
    item = check_scope(base, grant, lock, n)
    ready = read_bound(site, approval, "local-ready.json", "operator_sha256")
    verify_placement(base, item, grant, ready["placement"])
    slot = schedule(lock)[n - 1]
    path, version = select_actor(base, lock, slot)
    w = context.supported
    if "start_deg" in item and info["fixture_start"] != item["start_deg"]:
        raise ValueError("Start position differs from the registered grasp")
    check_return_read(pre, info["settings_sha256"], ending=True, goal_deg=item.get("start_deg"))
    if n == grant["first"] and "first_position" in lock:
        verify_first_position(site, grant, info, pre)
    if lock.get("study") == CONTINUOUS and lock["program"]["random"] is not None:
        _validate_random_profile(lock, config.teacher, config.safety, config.close_sign)
    if (
        site.name != item["station"]
        or ready["item"] != item
        or ready["site"] != base.resolve().as_posix()
        or ready["id"] != approval["authority_id"]
        or ready["decision"] != (FIXED if grant["mode"] == FIXED else "explicit_local_click")
        or (
            grant["mode"] == FIXED
            and (ready["scope"] != digest(grant) or ready["batch"] != grant["authority_id"])
        )
        or ready["safety_confirmed"] is not True
        or not 0 < now - ready["when"] < 30_000_000_000
        or approval["batch"] != grant["authority_id"]
        or approval["batch_lock"] != grant["lock"]
        or approval["authorization_source"] != grant["authorization_source"]
        or (grant.get("recovered") == OBSERVED_OPEN or lock.get("study") in (RETEST, PILOT, CONTINUOUS))
        != (approval["fixture"] == "recorded-inputs.json")
        or isinstance(w, RetestWindow) != (lock.get("study") == RETEST)
        or isinstance(w, PilotWindow) != (lock.get("study") == PILOT)
        or isinstance(w, ContinuousWindow) != (lock.get("study") == CONTINUOUS)
        or (isinstance(w, ContinuousWindow) and w.program != lock["program"])
        or grant["code"] != info["revision"]
        or info["profile"] != PROFILE
        or info["settings_sha256"] != lock["settings_sha256"]
        or info["calibration_sha256"] != lock["calibration_sha256"]
        or digest(info["safety"]) != lock["safety"]
        or info["plan"] != item["plan"]
        or approval["grasp_point"] != ready["placement"]["grasp_point"]
        or any(info[k] != item[k] for k in ("method", "slot", "target_N"))
        or not isinstance(w, LearningWindow)
        or w.evidence != "physical"
        or (asdict(w.cycle) if w.cycle else None) != item.get("cycle")
        or w.number != n
        or w.actual_version != version
        or w.parent_sha256 != policy.identity["sha256"]
        or info["supported"].get("exposure") != (lock["template"] if slot.learn else None)
        or live.batch_stop != base / "STOP"
        or live.stop.is_set()
        or config.runtime.object_id != "development_bottle_" + item["slot"]
        or config.runtime.joint_names != ("gripper",)
        or config.close_sign != 1
        or config.teacher.force_target_N != item["target_N"]
    ):
        raise ValueError("Unbound FV05 supervised trial")
    if path is None:
        if (
            policy.learned
            or policy.source != "fixed_ip"
            or config.student
            or policy.adaptive
            or (config.teacher.kp_deg_per_N, config.teacher.ki_deg_per_N_s) != SOURCE_IP
        ):
            raise ValueError("T must be an independent fixed 2/25 comparator")
    elif (
        not isinstance(policy, LearningFeedback)
        or policy.window != w
        or config.student is None
        or config.student.checkpoint.resolve() != path.resolve()
        or config.student.checkpoint_sha256 != sha256_file(path)
        or config.student.checkpoint_sha256 != policy.identity["sha256"]
        or (
            isinstance(w, ContinuousWindow)
            and version != "S0"
            and policy.origin.get("lock_sha256") != actor_lock(lock, version, grant["lock"])
        )
    ):
        raise ValueError("Unpublished or wrong-route weights")
    _verify_bursts(policy, item)


def check_learning_return(base, grant, lock, user, row, grip, closed, hold):
    """Only the normal, just-completed, separately scoped return. No failure recovery."""
    item = check_scope(base, grant, lock, row["number"])
    if (
        item != row
        or user.get("trigger") != "fv05_batch_return"
        or user["scope"] != digest(grant)
        or grip["purpose"] != PURPOSE
        or grip["batch_sha256"] != sha256_file(base / row["station"] / "batch.json")
        or closed["batch_sha256"] != digest(grant)
        or not closed.get("reviewed")
        or not hold["window_pass"]
        or hold["score"]["within_window_fault"]
        or hold["score"]["intervention"]
        or hold["controller"]["plan"] != item["plan"]
        or hold["controller"]["profile"] != PROFILE
        or hold["identity"]["sha256"] != hold["controller"]["policy"]["sha256"]
    ):
        raise ValueError("Unmatched FV05 return")
    bound(base / row["station"] / "physical-01/execution.json", closed["receipt"])


F001_GRASP = "e9901f4ab80c46a8b2bcaf4c83089babf23c77cf58d50e729007cac5c8cb0df3"
F001_FAULT = "78af2f0ab562f6d44bca96c2952ad4fc2708022f8ec0c6bd2eb16838d8255178"
F001_BATCH = "a696242e107db36e027046ab63d613a795a2f37975ff185442dba60cf71e66ac"


def separate_return(base, user):
    """Bind one new site confirmation exclusively to the verified but unopened F001."""
    source = base.parent / "B2-01" / "F001"
    grant = read_json(base / "separate-return.json")
    prior = read_json(bound(source / "batch.json", F001_BATCH))
    closed = read_json(bound(source / "closed.json", F001_GRASP))
    fault = read_json(bound(source.parent / "fault.json", F001_FAULT))
    hold = read_bound(source, closed, "physical-01/execution.json", "receipt")
    if (
        base.name != "B2-02"
        or not (source.parent / "STOP").is_file()
        or (source / "opening-01").exists()
        or (source / "STOP").exists()
        or fault["number"] != 1
        or not closed["reviewed"]
        or closed["operator_stop"]
        or not closed["window"]
        or not closed["disabled"]
        or not closed["resources_released"]
        or not hold["physical"]
        or not hold["window_pass"]
        or hold["score"]["within_window_fault"]
        or hold["score"]["intervention"]
        or hold["identity"]["sha256"] != DS_ID["sha256"]
        or hold["score"]["accepted"] != 148
        or prior["purpose"] != PURPOSE
        or grant["site"] != base.resolve().as_posix()
        or user["site"] != grant["site"]
        or digest(grant["authorization"])
        != "bd3c3e1c944273a2ec0536247b75941d3990163ed197c0db2e3c589de8f0f0ac"
        or grant["grasp"] != F001_GRASP
        or grant["fault"] != F001_FAULT
        or user["grasp"] != F001_GRASP
        or user["scope"] != digest(grant)
        or user["batch"] != grant["id"]
        or user["item"] != closed["item"]
        or user["trigger"] != "fv05_F001_return"
        or user["rehearsal"] != grant["rehearsal"]
        or grant["rehearsal"] != sha256_file(source.parent / "opening.json")
        or grant["limits"] != RETURN_LIMITS
        or user["limits"] != RETURN_LIMITS
        or not fault["when"] < grant["when"] <= user["when"]
    ):
        raise ValueError("Wrong separate F001 return evidence")
    return source, prior, grant["code"]


# Original interrupted hold and site records are immutable. A recovery requires a new
# explicit on-site instruction, separate one-shot outward Owner and two passive reads.
STEP_STOP_GRASP = "86520979f4ff71852218514de28ead46271ab1fff8ab06fb246d3e1134da857f"
STEP_STOP_REASON = "3a493f1a450e3d94a375e93467579af428ed97b2479881079fa2525a246bc62c"
STEP_STOP_BATCH = "135e7fe616e7980672b548bc85e7bdbeea13b314abb2336109af2fc7ad6fb7c2"


def interrupted_opening(base, user):
    """Validate a separate attended opening for B23-02, without validating the failed grasp."""
    source = base.parent / "B23-02" / "F001"
    prior = read_json(bound(source / "batch.json", STEP_STOP_BATCH))
    closed = read_json(bound(source / "closed.json", STEP_STOP_GRASP))
    fault = read_json(bound(source.parent / "fault.json", STEP_STOP_REASON))
    hold = read_bound(source, closed, "physical-01/execution.json", "receipt")
    grant = read_json(base / "separate-return.json")
    if (
        base.name != "B23-04"
        or digest(grant["authorization"])
        != "0b7a52468a7a2def5bfa5e48fb67b1e47094cac10b33d163f2d009be89ce3bf4"
        or grant["reference"] != sha256_file(base / "fresh-start.json")
        or not (base.parent / "B23-03/STOP").is_file()
        or (base.parent / "B23-03/F001/opening-01/owner-claimed.json").exists()
        or (base.parent / "B23-03/F001/opening-01/return.json").exists()
        or not (source.parent / "STOP").is_file()
        or (source / "opening-01").exists()
        or (source / "STOP").exists()
        or fault["number"] != 1
        or closed["operator_stop"]
        or not closed["disabled"]
        or not closed["resources_released"]
        or not hold["physical"]
        or hold["window_pass"]
        or hold["score"]["intervention"]
        or hold["last_fault"] != ["decision_expired"]
        or hold["identity"]["sha256"] != DS_ID["sha256"]
        or hold["score"]["accepted"] != 423
        or hold["validation"]["errors"] != ["Run is incomplete"]
        or grant["site"] != base.resolve().as_posix()
        or user["site"] != grant["site"]
        or grant["grasp"] != STEP_STOP_GRASP
        or grant["fault"] != STEP_STOP_REASON
        or user["grasp"] != STEP_STOP_GRASP
        or user["item"] != closed["item"]
        or grant["limits"] != RETURN_LIMITS
        or user["limits"] != RETURN_LIMITS
        or grant["scope"] != "attended_outward_only"
        or grant["site_confirmed"] is not True
        or not grant["authorization"].strip()
        or user["batch"] != grant["id"]
        or user["trigger"] != "fv05_step_separate_open"
        or user["scope"] != digest(grant)
        or user["rehearsal"] != grant["rehearsal"]
        or grant["rehearsal"] != sha256_file(source.parent / "opening.json")
        or not fault["when"] < grant["when"] <= user["when"]
    ):
        raise ValueError("No one-shot attended opening for the interrupted staircase")
    return source, prior, grant["code"]


# Separate attended return for the single stopped F034. Its hold stays incomplete.
GAP_SITE = "20261217_003017_b63d22bf"
GAP_GRASP = "49182f308ebc3868af84955d64437752ba97770c983923884ae3eba4f3f23dca"
GAP_FAULT = "65d0cceb7cc8f95f23f3517948ebcc4a965d1b106154da275876eea39a2ebf4a"
GAP_BATCH = "0def70e8526b63a12ad392ea66c5479777253548e3d3c821e0682dcc4e08bfe7"
GAP_CONFIRMATION = "9cffc67c84297351c7266754180ce360825af6a632e642bdc05ede65c672aa81"


def gap_opening(base, user):
    """Bind just this new outward permission to the failed attempt and the fresh rehearsal."""
    source = base.parent / "field" / GAP_SITE / "F034"
    prior = read_json(bound(source / "batch.json", GAP_BATCH))
    closed = read_json(bound(source / "closed.json", GAP_GRASP))
    fault = read_json(bound(source.parent / "fault.json", GAP_FAULT))
    hold = read_bound(source, closed, "physical-01/execution.json", "receipt")
    grant = read_json(base / "separate-return.json")
    limits = approved_return(prior, closed["item"])
    fixture = read_bound(base, grant, "rehearsal/return.json", "rehearsal")
    if (
        base.resolve() != source.parent.resolve().parent.parent / (GAP_SITE + "-release-F034")
        or prior["path"] != source.parent.resolve().as_posix()
        or not (source.parent / "STOP").is_file()
        or any((source / path).exists() for path in ("opening-01", "STOP", "record.json"))
        or not (source / "interrupted.json").is_file()
        or closed["operator_stop"]
        or closed["reviewed"]
        or not closed["closed"]
        or not closed["disabled"]
        or not closed["resources_released"]
        or closed["batch_sha256"] != digest(prior)
        or not hold["physical"]
        or hold["window_pass"]
        or hold["score"]["within_window_fault"]
        or hold["score"]["intervention"]
        or hold["score"]["evidence_errors"]
        or not hold["validation"]["valid"]
        or hold["score"]["primary"]["longest_gap_ns"] != 10_362_300
        or grant["scope"] != "attended_outward_only"
        or grant["site"] != base.resolve().as_posix()
        or grant["reference"] != sha256_file(base / "fresh-start.json")
        or digest(grant["authorization"]) != GAP_CONFIRMATION
        or user["trigger"] != "fv05_gap_open"
        or user["site"] != grant["site"]
        or user["scope"] != digest(grant)
        or user["batch"] != grant["id"]
        or user["grasp"] != grant["grasp"]
        or grant["grasp"] != GAP_GRASP
        or grant["fault"] != GAP_FAULT
        or user["item"] != closed["item"]
        or user["explicit_one_return"] is not True
        or user["settings_sha256"] != hold["controller"]["settings_sha256"]
        or limits != return_limits(-255.0, travel=50.0, timeout=3.5)
        or user["limits"] != limits
        or grant["limits"] != limits
        or fixture["physical"]
        or not fixture["valid"]
        or fixture["code"] != grant["code"]
        or fixture["limits"] != {**limits, "measured_deg": closed["after_deg"]}
        or user["rehearsal"] != grant["rehearsal"]
        or not fault["when"] < grant["when"] <= user["when"]
    ):
        raise ValueError("No separate permission for this interrupted F034")
    return source, prior, grant["code"]


def rechecked_start(base, user, before):
    """Compare independently disabled observations under the new explicit site confirmation."""
    kwargs = {}
    if user.get("trigger") == "fv05_gap_open":
        source, _, _ = gap_opening(base, user)
        previous = read_json(bound(source.parent / "fault.json", GAP_FAULT))
        limits = user["limits"]
        kwargs = {
            "goal_deg": limits["goal_deg"],
            "travel": limits["max_travel_deg"],
            "timeout": limits["max_seconds"],
        }
    else:
        interrupted_opening(base, user)
        previous = read_json(
            bound(
                base.parent / "B23-03/fault.json",
                "7129a325b668c81aec0e8c77b92b7d72054c8bc84b0ea8bcbefda0c7a0b9c8d1",
            )
        )
    grant = read_json(base / "separate-return.json")
    start = read_bound(base, grant, "fresh-start.json", "reference")
    first = check_return_read(start, user["settings_sha256"], **kwargs)
    second = check_return_read(before, user["settings_sha256"], **kwargs)
    if (
        kwargs
        and abs(first["deg"] - read_json(source / "closed.json")["after_deg"]) > limits["tolerance_deg"]
    ):
        raise ValueError("Position differs from the interrupted hold")
    if not (
        previous["when"]
        < start["angle_batches"][0]["started_ns"]
        < start["raw_force"][-1]["arrival_timestamp_ns"]
        < grant["when"]
        <= user["when"]
        < before["angle_batches"][0]["started_ns"]
        and before["raw_force"][-1]["arrival_timestamp_ns"] - start["angle_batches"][0]["started_ns"]
        < 30_000_000_000
    ):
        raise ValueError("Require two new, consecutive disabled readings")
    initial = {q["name"]: q["position_deg"] for q in start["angle_batches"][-1]["feedback"]}
    if any(
        abs(q["position_deg"] - initial[q["name"]]) > RETURN_LIMITS["tolerance_deg"]
        for read in (start, before)
        for packet in read["angle_batches"]
        for q in packet["feedback"]
    ):
        raise ValueError("Axis changed across independent checks")
    for finger in ("left.normal_force", "right.normal_force"):
        means = [
            sum(r["values"][finger] for r in record["raw_force"]) / len(record["raw_force"])
            for record in (start, before)
        ]
        if abs(means[1] - means[0]) > RETURN_LIMITS["unloaded_n"]:
            raise ValueError("Inconsistent force across independent checks")
    if abs(first["deg"] - second["deg"]) > RETURN_LIMITS["tolerance_deg"]:
        raise ValueError("Opening origin changed")
    return first["deg"]


OBSERVED_OPEN = "899e4b3fb20b26586d2d478e77c9bea4cfd813ca2157f887f660f081865d8099"
OBSERVED_INPUTS = "e102c563d1406b64f58787c147841b658fd153393d4679326007873ca7e7f19b"


def recovered_first(base):
    """Check the actual failed first opportunity and separately witnessed outward return."""
    d = base / "F001"
    previous = base.parent / "B23-02" / "F001"
    first = read_json(bound(previous / "closed.json", STEP_STOP_GRASP))
    opened = read_json(
        bound(base / "F001-returned.json", "f18dc1e6ac18c09d1f525909ae7e57cf21087a743fb2eaa630619cb5f14ee261")
    )
    original = read_json(
        bound(
            previous / "interrupted.json", "59b079c7f225b950467780dc91982f07c21a744bc5c2c1fec3391a571524b860"
        )
    )
    record = read_json(d / "record.json")
    audit = read_bound(d, record, "audit.json", "audit")
    if (
        base.name != "B23-04"
        or record.get("original_station") != previous.resolve().as_posix()
        or not opened["returned"]
        or opened["actual_hold"] != first["receipt"]
        or not opened["state"]["observed_seven_disabled"]
        or not opened["opening"] == record["opening"] == OBSERVED_OPEN == opening_manifest(d)
        or record["slot"] != asdict(plan()[0])
        or record["evidence"] != "physical"
        or record["reason"] != "decision_expired"
        or record["episode"] is not None
        or audit != {**original, "unloaded": True, "actual_end": "decision_expired", "separate_return": True}
    ):
        raise ValueError("Unverified interruption or independent unload")
    return OBSERVED_OPEN


def observed_preflight(site, policy, info):
    """Check known physical inputs and the prior return without connecting to a device."""
    import numpy as np

    base = site.parent
    if (
        policy.ended
        or policy.aligned is not None
        or policy.accepted_feedback != 0
        or policy.history.last_tick is not None
        or not info["supported"].get("cycle")
        or (policy.context is not None and (not policy.learned or policy.context.supported != policy.window))
    ):
        raise ValueError("Require a fresh scheduled controller")
    if policy.identity != info["policy"] or info["supported"]["parent_sha256"] != policy.identity["sha256"]:
        raise ValueError("Changed deployment")
    study = info["supported"].get("study")
    history = base.parent
    if study in (PILOT, CONTINUOUS):
        lock = read_json(base / "lock.json")
        validate_lock(lock)
        if (
            lock.get("study") != study
            or not policy.learned
            or not isinstance(policy.window, ContinuousWindow if study == CONTINUOUS else PilotWindow)
            or (study == CONTINUOUS and policy.window.program != lock["program"])
            or (
                study == CONTINUOUS
                and policy.window.actual_version != "S0"
                and policy.origin.get("lock_sha256")
                != actor_lock(lock, policy.window.actual_version, sha256_file(base / "lock.json"))
            )
            or policy.window.evidence != "physical"
            or asdict(policy.window) != info["supported"]
            or site.name != lock["order"][policy.window.number - 1]["station"]
            or info["plan"] != asdict(policy.window.slot)
            or info["supported"]["exposure"] != lock["template"]
        ):
            raise ValueError(
                "Unexpected continuous controller or contract"
                if study == CONTINUOUS
                else "Unexpected pilot controller or contract"
            )
        history = Path(lock["history"])
        item = lock["order"][policy.window.number - 1]
        if study == CONTINUOUS and policy.window.number < first_grasp(lock):
            # A pending four-grasp update has no new actor until the next explicit start.
            # The disconnected preview checks the parent on the newly configured inputs.
            item = planned(policy.window.slot, lock["conditions"], program=Program(**lock["program"]))
        _verify_bursts(policy, item)
        if "start_deg" in item and info["fixture_start"] != item["start_deg"]:
            raise ValueError("Start position differs from the registered grasp")
        if study == CONTINUOUS and lock["program"]["random"] is not None:
            if (
                info["supported"]["cycle"] != item["cycle"]
                or info["target_N"] != item["target_N"]
                or info["teacher"]["force_target_N"] != item["target_N"]
                or info["revision"] != lock["code"]
                or info["settings_sha256"] != lock["settings_sha256"]
                or info["calibration_sha256"] != lock["calibration_sha256"]
                or digest(info["safety"]) != lock["safety"]
            ):
                raise ValueError("Random training profile or trajectory detached from the batch lock")
            _validate_random_profile(
                lock, TeacherConfig(**info["teacher"]), SafetyConfig(**info["safety"]), 1
            )
    if policy.learned:
        inputs = bound(history / "F001_live_features.npy", OBSERVED_INPUTS)
        x = np.load(inputs, allow_pickle=False)
        if x.shape != (424, 79) or not np.isfinite(x).all() or set(x[:, 8]) != {2.0, 3.0}:
            raise ValueError("Corrupt physical input set")
        y = policy.net.predict(x)
        if y.shape != (424,) or not np.isfinite(y).all():
            raise ValueError("Invalid physical input replay")
        for one in x[-16:]:
            if not np.isfinite(policy.net.predict(one[None])).all():
                raise ValueError("Invalid single-decision forward")
    elif (
        policy.source != "fixed_ip"
        or policy.adaptive is not None
        or (policy.config.kp_deg_per_N, policy.config.ki_deg_per_N_s) != SOURCE_IP
    ):
        raise ValueError("Changed I-P comparator")
    if study in (PILOT, CONTINUOUS):
        opened = pilot_opening(history)
    elif study == RETEST:
        opened = prior_opening(base)
    else:
        opened = recovered_first(base)
    return {
        "kind": "recorded_inputs_and_observed_return",
        "inputs": OBSERVED_INPUTS if policy.learned else None,
        "recovered": opened,
        "policy": policy.identity["sha256"],
        "contract": digest(info),
        "code": info["revision"],
        "trial": site.name,
    }
