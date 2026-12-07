"""Freeze camera and gripper annotations without reading either model's predictions."""

import csv
import hashlib
import itertools
import json

import numpy as np

from review_video import CORPUS, HERE, REVIEW, entries

# Frame intervals are half open. Bounds are inside the clearly transported portion.
# The last number is the first visually defensible frame at the final resting pose.
VISUAL = {
    "59db3149": (640, 780, 917),
    "f9d458c7": (1420, 1510, 1588),
    "7816e7b8": (488, 573, 628),
    "9d6d8602": (544, 609, 665),
    "33e8a650": (488, 570, 637),
    "2c68f8bd": (552, 591, 619),
    "0514c6f9": (588, 680, 752),
    "6226e9fe": (779, 845, 905),
    "bdf590db": (500, 656, 750),
    "deda5a3d": (615, 677, 722),
}
HELD = {"7816e7b8", "9d6d8602"}


def dump_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def extract(key, e, motion):
    directory = CORPUS / e["root"] / "teacher" / e["episode_uid"]
    with (directory / "frames.jsonl").open(encoding="utf-8") as f:
        frames = [json.loads(line) for line in f]
    release = e["exit_force_track_frame_indices"][0]
    enter = next(
        s["start"]
        for s in e["gripper_stage_ranges"]
        if s["gripper_source"] == "transition"
    )
    air_start, air_stop, visible = VISUAL[key]
    assert (
        0
        < enter
        < air_start
        < air_stop
        <= visible
        <= release
        < len(frames)
        == e["frames"]
    )
    ids = {
        (f["epoch"], f["control_tick_id"])
        for f in frames[min(enter, release - 125) : release + 2]
    }
    control = {}
    with (directory / "control.jsonl").open(encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            ident = (c["epoch"], c["tick_id"])
            if ident in ids:
                control[ident] = c

    def ctl(t):
        return control[(frames[t]["epoch"], frames[t]["control_tick_id"])]

    earlier, edge = ctl(release - 1), ctl(release)
    sign = edge["close_sign"]
    assert (earlier["gripper_action_source"], edge["gripper_action_source"]) == (
        "teacher",
        "teleop",
    )
    assert edge["hybrid_transition"] == "FORCE_TRACK->FOLLOW_WAIT_CLEAR"
    assert earlier["send_status"] == edge["send_status"] == "submitted"
    assert sign * (edge["q_sent_deg"] - earlier["q_sent_deg"]) < 0
    signed = {
        t: sign * ctl(t)["arm_intent"]["gripper.pos"] for t in range(enter, release + 1)
    }
    # Locate the first strict opening of the final uninterrupted opening stroke.
    # A quantized plateau is one pose. Earlier reversible adjustments are not this stroke.
    j = release
    while j - 1 in signed and signed[j - 1] >= signed[j] - 1e-6:
        j -= 1
    changes = [t for t in range(j + 1, release + 1) if signed[t] < signed[t - 1] - 1e-6]
    leader = changes[0]
    for previous, current in itertools.pairwise(changes):
        if current - previous >= 10:
            leader = current
    assert signed[leader - 1] - signed[release] > 5

    pose = np.array([f["state_deg"][:6] for f in frames], dtype=float)
    ref = np.median(pose[release - 5 : release], axis=0)
    look = np.arange(release - 125, release)
    arm_bad = look[np.max(np.abs(pose[look] - ref), axis=1) > 0.5]
    arm_start = int(arm_bad[-1] + 1) if len(arm_bad) else int(look[0])
    flow_bad = [
        t
        for t in look
        if motion[t][0] < 12 or not np.isfinite(motion[t][1]) or motion[t][1] > 2
    ]
    flow_start = int(flow_bad[-1] + 1) if len(flow_bad) else int(look[0])
    candidate = max(visible, arm_start, flow_start)

    def image_count(cam, start, end):
        return len({f["cameras"][cam]["timestamp_ns"] for f in frames[start:end]})

    counts = [image_count(cam, candidate, release) for cam in ("front", "wrist")]
    settled = candidate if release - candidate >= 5 and min(counts) >= 3 else None
    stamp = lambda i: int(frames[i]["decision_anchor_ns"])
    before_leader = max(0, leader - settled) if settled is not None else None
    details = []
    for t in range(release - 125, release + 1):
        row, c = frames[t], ctl(t)
        details.append(
            {
                "run": key,
                "frame": t,
                "anchor_ns": stamp(t),
                "front_image_ns": row["cameras"]["front"]["timestamp_ns"],
                "wrist_image_ns": row["cameras"]["wrist"]["timestamp_ns"],
                "master_deg": c["arm_intent"]["gripper.pos"],
                "sent_finger_deg": c["q_sent_deg"],
                "measured_finger_deg": row["state_deg"][6],
                "force_mean_N": float(np.mean(row["tactile_N"])),
                "source": c["gripper_action_source"],
                "background_points": motion[t][0],
                "background_shift_px": motion[t][1],
                "displacement_deg": float(np.max(np.abs(pose[t] - ref))),
            }
        )
    anns = {
        "run": key,
        "run_uid": e["run_uid"],
        "episode_uid": e["episode_uid"],
        "root": e["root"],
        "split": "held_out" if key in HELD else "train",
        "frames": len(frames),
        "teacher_hold_on": enter,
        "air_start": air_start,
        "air_stop_exclusive": air_stop,
        "visual_stationary_lower_bound": visible,
        "wrist_2px_still_start": flow_start,
        "arm_half_deg_still_start": arm_start,
        "stable_start": settled,
        "stable_stop_exclusive": release if settled is not None else None,
        "stable_frames": release - settled if settled is not None else None,
        "candidate_front_images": counts[0],
        "candidate_wrist_images": counts[1],
        "leader_final_open_stroke": leader,
        "teacher_effective_open": release,
        "force_at_effective_open_N": float(np.mean(frames[release]["tactile_N"])),
        "pre_leader_stable_frames": before_leader,
        "pre_leader_stable_ms": (stamp(leader) - stamp(settled)) / 1e6
        if before_leader
        else (0 if before_leader == 0 else None),
        "pre_effective_stable_ms": (stamp(release) - stamp(settled)) / 1e6
        if settled is not None
        else None,
        "uncertain_placement": settled is None,
    }
    return anns, details


if __name__ == "__main__":
    with (REVIEW / "wrist_reference_motion.csv").open(encoding="utf-8") as f:
        motion = {}
        for row in csv.DictReader(f):
            motion.setdefault(row["run"], {})[int(row["frame"])] = (
                int(row["tracked_background_points"]),
                float(row["median_motion_from_preopen_px"]),
            )
    rows, audit = [], []
    for k, e in entries.items():
        a, b = extract(k, e, motion[k])
        rows.append(a)
        audit.extend(b)
        print(
            k,
            "air",
            a["air_start"],
            a["air_stop_exclusive"],
            "visibly stable",
            a["stable_start"],
            "leader",
            a["leader_final_open_stroke"],
            "effective",
            a["teacher_effective_open"],
            "pre-leader frames",
            a["pre_leader_stable_frames"],
        )
    dump_csv(HERE / "annotations.csv", rows)
    dump_csv(REVIEW / "placement_audit.csv", audit)
    protocol = {
        "fps": 50,
        "intervals": "0-indexed, half open",
        "air": "Conservative subinterval of the lifted transfer as jointly seen in front and wrist recordings. Poorly visible lift/landing boundaries are excluded.",
        "stable": "Visually at final pad position, stays there after opening. Before the effective opening require >=5 consecutive frames, >=3 distinct capture timestamps per camera, <=2 native pixels median wrist-background displacement relative to R-3 with >=12 consistent tracks, and <=0.5 degrees on all six measured arm joints relative to their median R-5:R. Start at the latest of these bounds and the reviewed visual bound. An unconfirmed interval is left missing.",
        "load_observation": "No support load sensor. A stationary camera view and arm pose cannot settle the first frame of physical load transfer.",
        "leader": "First strict decrease of the final sustained opening movement in the signed, mapped master command. A reversal or >=10 frames between opening increments separates strokes. Earlier adjustments may exist. This measurement does not observe human intent.",
        "effective": "First confirmed transfer from Teacher force control to teleop with an opening gripper target submitted on that tick; tactile force can still be at target.",
        "inference": "Scoring labels only. Do not pass phase, frame, timestamps, operator command, future force, or outcomes to the model as features. Original camera view may include the operator.",
        "model_rule": "Probability HOLD >=0.5. First-step HOLD-to-FOLLOW is an immediate release signal. A plan that includes FOLLOW while its whole 50-step horizon is in the annotated air span is an early forecast. Distinguish all windows from physical demos. Compute strict-before-leader and before-effective windows separately.",
        "annotations_sha256": hashlib.sha256(
            (HERE / "annotations.csv").read_bytes()
        ).hexdigest(),
    }
    (HERE / "annotation_protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8"
    )
