"""Select one preassigned independent grasp and use the existing B601 probe or frozen trial entry."""

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
from itertools import pairwise
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEED = 20261204
PARENT = ROOT / "outputs/force_rl/rl_frontier_20261110/live02/9dbff02c6430487b8b2f086d1bd7d582/run/rl"
CONFIG_SHA256 = "789a192a0b69c4a0c6cef0c1744261d3fb0d16f0e9aaf3f523c1949caf04eaf3"
BC_SHA256 = "0e18913e271b7c75d54e5961cf95d5245f41f1b20595298e3c5740097b9f9d6a"
DISTURBANCES = ("underforce", "overforce", "sham")


def slots():
    """Randomize a balanced three-by-three order and keep attempt IDs stable across invocations."""
    rng = random.Random(SEED)
    methods = ["ip", "adaptive-ip", "bc"]
    rng.shuffle(methods)
    offsets = [0, 1, 2]
    rng.shuffle(offsets)
    return {
        f"B{block}-G{place + 1}": methods[(offset + place) % 3]
        for block, offset in enumerate(offsets, start=1)
        for place in range(3)
    }


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def field_file(site, base, name):
    value = site.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Supply the on-site file path for {name}")
    return (base / value).resolve(strict=True)


def check_disturbances(site, trial):
    """Each marked interval and its recovery window must fit the target plateau."""
    plans = site["disturbance_plan"]
    if site.get("disturbance_mode") == "target_steps_only":
        if plans != []:
            raise ValueError("A target-steps-only pilot cannot include external disturbance cues")
        return
    if sorted(p["kind"] for p in plans) != sorted(DISTURBANCES):
        raise ValueError("Assign one underforce, overforce and sham slot in the common schedule")
    ids = [p["event_id"] for p in plans]
    if any(not isinstance(value, str) or not value.strip() for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Give each planned disturbance a unique event_id")
    duration = trial["target_hold_s"]
    windows = []
    for p in plans:
        index = p["evaluation_index"]
        if type(index) is not int or not 0 <= index < len(trial["targets_N"]):
            raise ValueError("Select a valid target index for each planned disturbance")
        start, end, recovery = (p[k] for k in ("cue_start_s", "cue_end_s", "recovery_window_s"))
        if any(type(t) not in (int, float) or not math.isfinite(t) for t in (start, end, recovery)):
            raise ValueError("Fill cue and recovery times from the on-site protocol")
        if not 0 <= start < end or recovery <= 0 or end + recovery > duration:
            raise ValueError("Keep disturbance and recovery inside the same target plateau")
        if not isinstance(p["procedure"], str) or not p["procedure"].strip():
            raise ValueError("Describe the physical intervention or sham procedure")
        windows.append((index * duration + start, index * duration + end + recovery))
    windows.sort()
    if any(end > next_start for (_, end), (next_start, _) in pairwise(windows)):
        raise ValueError("Allow each planned recovery window to finish before the next cue")


def arguments(site_path, slot, output, mode):
    site = read_json(site_path)
    base = site_path.parent
    settings = field_file(site, base, "settings")
    probe_path = field_file(site, base, "probe_profile")
    probe = read_json(probe_path)
    run = output / slot
    if slot == "probe":
        if not isinstance(site["probe_session_id"], str) or not site["probe_session_id"].strip():
            raise ValueError("Set the identity of this independent probe session")
        return [
            HERE / "stage9b_probe.py",
            mode,
            "--settings",
            settings,
            "--profile",
            probe_path,
            "--output",
            run,
            "--session-id",
            site["probe_session_id"],
        ]
    trial_path = field_file(site, base, "trial")
    from stage9b_probe import hardware_setup

    from lerobot.force_rl.pilot_report import PilotProtocol

    trial = read_json(trial_path)
    # Recheck this round's common preload and envelope against the actual changed settings.
    hardware_setup(settings, probe_path, run)
    if any(probe[key] != trial[key] for key in ("object_id", "condition_id", "grasp_point", "support")):
        raise ValueError("The frozen comparisons and probe must identify the same supported contact")
    protocol = PilotProtocol(**read_json(field_file(site, base, "scoring_protocol")))
    check_disturbances(site, trial)
    if any(p["recovery_window_s"] < protocol.dwell_s for p in site["disturbance_plan"]):
        raise ValueError("Each recovery window must contain the prespecified dwell time")
    if min(trial["target_hold_s"], protocol.window_s or math.inf) < max(protocol.tail_s, protocol.dwell_s):
        raise ValueError("The first-round target plateaus must fit the tail and sustained return windows")
    method = slots()[slot]
    pins = {"config.json": CONFIG_SHA256}
    if method == "bc":
        pins["bc.pt"] = BC_SHA256
    for filename, expected in pins.items():
        with (PARENT / filename).open("rb") as fh:
            if hashlib.file_digest(fh, "sha256").hexdigest() != expected:
                raise ValueError(f"Frozen comparison input SHA256 differs for {filename}")
    command = [
        HERE / "stage10_cerebellum.py",
        mode,
        "--method",
        method,
        "--settings",
        settings,
        "--trial",
        trial_path,
        "--config",
        PARENT / "config.json",
        "--output",
        run,
        "--pilot-site",
        site_path,
    ]
    if method == "adaptive-ip":
        command.extend(("--adaptive", field_file(site, base, "adaptive_ip")))
    if method == "bc":
        command.extend(("--bc", PARENT / "bc.pt"))
    return command


def handover(run):
    """Read the instant of the first evaluation decision independently of candidate source."""
    from lerobot.force_control.trace import CONTROL_FILE, RAW_FILE, validate_trace

    result = {"run": str(run), "slot": run.name}
    if not run.exists():
        return {**result, "status": "no_run_directory"}
    if not (run / "trial.json").is_file():
        return {**result, "status": "no_trial_record"}
    trial = read_json(run / "trial.json")
    result.update(
        backend=trial["backend"],
        method=trial["method"],
        slot=trial.get("pilot_slot", run.name),
        pilot_site_sha256=trial.get("pilot_site_sha256"),
        input_sha256=trial.get("pilot_input_sha256", {}),
    )
    receipt = run / "run_receipt.json"
    result["outcome"] = read_json(receipt)["outcome"] if receipt.is_file() else None
    stream = run / "trace"
    integrity = validate_trace(stream, require_complete=False)
    result["trace_errors"] = integrity["errors"]
    if not integrity["valid"]:
        return {**result, "status": "unverified_trace"}
    result["run_uid"] = integrity["run_uid"]
    stage = "evaluate_" + trial["method"].replace("-", "_")
    periods = {}
    first = None
    stop_ns = None
    with (stream / CONTROL_FILE).open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            rl = row.get("rl") or {}
            idx = rl.get("evaluation_index")
            if rl.get("requested_stage") == stage and idx is not None and row.get("phase") != "FAULT":
                periods.setdefault(idx, rl["target_segment_ns"])
                if idx == 0 and first is None:
                    first = row
            elif first is not None and (not row.get("communication_only") or row.get("phase") == "FAULT"):
                stop_ns = row.get("decision_anchor_ns")
                break
    result["target_activation_ns"] = periods
    result["first_non_evaluation_decision_ns"] = stop_ns
    if first is None:
        return {**result, "status": "no_observed_takeover"}
    anchor = first["decision_anchor_ns"]
    stamp = first["force_timestamp_ns"]
    sign = first["close_sign"]
    result.update(
        status="observed_takeover",
        run_uid=first["run_uid"],
        declared_preload_N=trial["startup_preload_N"],
        takeover_decision_ns=anchor,
        force_source_ns=stamp,
        force_arrival_ns=first["force_arrival_timestamp_ns"],
        position_receive_ns=first["joint_receive_timestamp_ns"],
        position_valid=first["feedback_valid"],
        force_valid=first["force_valid"],
        submitted=first["send_status"],
        candidate_source=first.get("candidate_source"),
        algorithm=first.get("controller_algorithm"),
    )
    start = {
        "left_N": first["force_left_N"] if first["force_valid"] else None,
        "right_N": first["force_right_N"] if first["force_valid"] else None,
        "lead_deg": None,
        "measured_close_deg": None,
        "trend_left_N_s": None,
        "trend_right_N_s": None,
    }
    if first["feedback_valid"] and first["q_measured_deg"] is not None:
        start["measured_close_deg"] = sign * first["q_measured_deg"]
        if first["q_prev_sent_deg"] is not None:
            start["lead_deg"] = sign * (first["q_prev_sent_deg"] - first["q_measured_deg"])
    if first["force_valid"] and stamp is not None:
        with (stream / RAW_FILE).open(encoding="utf-8") as source:
            # Same 20 ms causal origin and source-time slope as ContactProbe.start_state.
            origin = min(
                (
                    raw
                    for raw in map(json.loads, source)
                    if raw["is_valid"]
                    and anchor - 20_000_000 <= raw["timestamp_ns"] < stamp
                    and raw["arrival_timestamp_ns"] <= anchor
                ),
                key=lambda raw: (raw["timestamp_ns"], raw["sequence"]),
                default=None,
            )
        if origin is not None:
            for side in ("left", "right"):
                delta = start[f"{side}_N"] - origin["values"][f"{side}.normal_force"]
                start[f"trend_{side}_N_s"] = delta * 1e9 / (stamp - origin["timestamp_ns"])
    result["start_state"] = start
    return result


def paired_starts(attempts, site_path):
    from lerobot.force_control.contact_probe import START_KEYS

    site = read_json(site_path)
    site_hash = hashlib.sha256(site_path.read_bytes()).hexdigest()
    probe_path = field_file(site, site_path.parent, "probe_profile")
    probe_hash = hashlib.sha256(probe_path.read_bytes()).hexdigest()
    probe = read_json(probe_path)
    order = slots()
    blocks = {}
    for row in attempts:
        block = row["slot"].split("-")[0]
        blocks.setdefault(block, []).append(row)
    summary = []
    for block, rows in blocks.items():
        issues, spans = [], {}
        expected = {slot for slot in order if slot.split("-")[0] == block}
        if len(rows) != 3 or {row["slot"] for row in rows} != expected:
            issues.append("missing_or_duplicate_assigned_slot")
        if len({row.get("run_uid") for row in rows if row.get("run_uid")}) != 3:
            issues.append("missing_or_duplicate_grasp_identity")
        for row in rows:
            state = row.get("start_state") or {}
            missing = [k for k in START_KEYS if state.get(k) is None or not math.isfinite(state[k])]
            outside = [
                k
                for k in START_KEYS
                if k not in missing
                and not probe["start_limits"][k][0] <= state[k] <= probe["start_limits"][k][1]
            ]
            row["missing_start_measurements"], row["outside_start_limits"] = missing, outside
            if missing or outside or not row.get("force_valid") or not row.get("position_valid"):
                issues.append("unverified_or_outside_start")
            if row.get("method") != order.get(row["slot"]) or row.get("pilot_site_sha256") != site_hash:
                issues.append("method_or_site_differs")
            if site.get("source") == "onsite" and row.get("backend") != "b601":
                issues.append("not_physical_backend")
            if row.get("input_sha256", {}).get("probe_profile") != probe_hash:
                issues.append("probe_profile_differs")
        for key in ("settings", "trial", "scoring_protocol"):
            digests = {row.get("input_sha256", {}).get(key) for row in rows}
            if len(digests) != 1 or None in digests:
                issues.append(f"missing_or_different_{key}")
        for key in START_KEYS:
            values = [(row.get("start_state") or {}).get(key) for row in rows]
            spans[key] = None
            if len(values) == 3 and all(v is not None and math.isfinite(v) for v in values):
                spans[key] = max(values) - min(values)
                if spans[key] > probe["match_max_span"][key]:
                    issues.append(f"unmatched_span:{key}")
        summary.append(
            {"block": block, "matched": not issues, "reasons": sorted(set(issues)), "spans": spans}
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="show the frozen order without any device I/O")
    mode.add_argument(
        "--score", nargs="+", type=Path, help="score completed or interrupted grasp directories"
    )
    mode.add_argument(
        "--handovers", nargs="+", type=Path, help="read back takeover boundaries and start states"
    )
    mode.add_argument("--check", action="store_true", help="run the selected original disconnected preflight")
    mode.add_argument("--hardware", action="store_true", help="open the original on-site confirmation prompt")
    parser.add_argument("--slot", choices=["probe", *slots()])
    parser.add_argument("--site", type=Path)
    parser.add_argument("--output", type=Path, help="new report directory for --score")
    parser.add_argument("--runs", type=Path, help="separate directory for this set of independent grasps")
    args = parser.parse_args()
    if args.list:
        print(json.dumps({"seed": SEED, "slots": slots()}, indent=2))
        return
    if args.score:
        if args.output is None:
            parser.error("Supply a new --output directory for the report")
        runs = [run.resolve() for run in args.score]
        if len(set(runs)) != len(runs) or any(args.output.resolve().is_relative_to(run) for run in runs):
            parser.error("Supply distinct grasp directories and keep the report outside them")
        probes = [
            (run / "session.json").is_file()
            and read_json(run / "session.json").get("schema") == "b601.contact_probe.session/1"
            for run in runs
        ]
        if all(probes):
            command = [HERE / "stage9b_probe_report.py", "--runs", *runs]
        elif any(probes):
            parser.error("A probe response report and a frozen-controller report need separate outputs")
        else:
            if args.site is None:
                parser.error("Supply --site with the common scoring_protocol for frozen trials")
            protocol = field_file(read_json(args.site), args.site.parent, "scoring_protocol")
            command = ["-m", "lerobot.force_rl.report", *runs, "--pilot-protocol", protocol]
        execution = [sys.executable, *map(str, command), "--output", str(args.output.resolve())]
        raise SystemExit(subprocess.run(execution, cwd=ROOT).returncode)
    if args.handovers:
        attempts = [handover(run) for run in args.handovers]
        blocks = paired_starts(attempts, args.site) if args.site else None
        print(json.dumps({"attempts": attempts, "matched_blocks": blocks}, indent=2, allow_nan=False))
        return
    if not all((args.slot, args.site, args.runs)):
        parser.error("Supply --slot, --site and --runs")
    try:
        cmd = arguments(
            args.site.resolve(), args.slot, args.runs.resolve(), "--check" if args.check else "--hardware"
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    execution = [sys.executable, *map(str, cmd)]
    print(subprocess.list2cmdline(execution), flush=True)
    raise SystemExit(subprocess.run(execution, cwd=ROOT).returncode)


if __name__ == "__main__":
    main()
