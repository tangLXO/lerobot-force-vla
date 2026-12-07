"""Score 50-slot B601 plans against logged Teacher targets and nominal tool geometry."""

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

AXES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll"]


def rotation(axis, theta):
    """Rodrigues rotation, with theta in radians; accepts scalar and batched angles."""
    x, y, z = np.asarray(axis, dtype=float)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    theta = np.asarray(theta)[..., None, None]
    return np.eye(3) + np.sin(theta) * skew + (1 - np.cos(theta)) * (skew @ skew)


def load_end_chain(path):
    model = ET.parse(path)
    joints = {j.attrib["name"]: j for j in model.getroot().findall("joint")}
    chain, link = [], "base_link"
    for name in [*(f"joint{n}" for n in range(1, 7)), "end_joint"]:
        joint = joints[name]
        assert joint.find("parent").get("link") == link
        link = joint.find("child").get("link")
        origin = joint.find("origin")
        position = np.fromstring(origin.get("xyz"), sep=" ")
        roll, pitch, yaw = np.fromstring(origin.get("rpy"), sep=" ")
        attitude = rotation([0, 0, 1], yaw) @ rotation([0, 1, 0], pitch) @ rotation([1, 0, 0], roll)
        axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
        if joint.get("type") == "revolute":
            np.testing.assert_allclose(np.linalg.norm(axis), 1)
        chain.append((position, attitude, axis))
    assert link == "end_link"
    return chain


def fk(joints_deg, chain):
    q = np.radians(joints_deg[..., :6])
    position = np.zeros(q.shape[:-1] + (3,))
    attitude = np.broadcast_to(np.eye(3), q.shape[:-1] + (3, 3))
    for i, (offset, origin, axis) in enumerate(chain):
        position = position + (attitude @ offset)
        attitude = attitude @ origin
        if i < 6:
            attitude = attitude @ rotation(axis, q[..., i])
    return position, attitude


def orientation_error_deg(pred_rotation, gt_rotation):
    # Tr(R_gt^T R_pred) equals the Frobenius inner product.
    trace = (gt_rotation * pred_rotation).sum((-2, -1))
    return np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))


def ratio(num, den):
    return float(num / den) if den else None


def metric_rows(pred, teacher, source, valid, scale, chain, measured, common):
    pred = pred[..., :6]
    teacher = teacher[..., :6]
    source = source[..., :6]
    move = teacher - teacher[:, :1, :]
    pred_move = pred - pred[:, :1, :]
    gt_delta = teacher - source[:, None, :]
    pred_delta = pred - source[:, None, :]
    valid_move = np.abs(move[valid]) > 0.5
    signed = np.sign(move[valid]) == np.sign(pred_move[valid])
    valid_source = np.abs(gt_delta[valid]) > 0.5
    command_direction = np.sign(gt_delta[valid]) == np.sign(pred_delta[valid])
    last = valid.sum(axis=1) - 1
    assert (last >= 0).all()
    ix = np.arange(len(last)), last
    xyz, rot = fk(pred, chain)
    goal, gr = fk(teacher, chain)
    recorded_xyz, _ = fk(measured, chain)
    mm = np.linalg.norm(xyz - goal, axis=-1) * 1000
    recorded_mm = np.linalg.norm(xyz - recorded_xyz, axis=-1) * 1000
    error = np.abs(teacher[valid] - pred[valid])
    ref_xyz, _ = fk(source, chain)
    tool_progress = ((xyz - ref_xyz[:, None]) * (goal - ref_xyz[:, None])).sum(-1)
    goal_displacement_sq = np.square(goal - ref_xyz[:, None]).sum(-1)
    return {
        **common,
        "slots": int(valid.sum()),
        "origins": len(last),
        "mae_deg": float(error.mean()),
        "within_direction": ratio(signed[valid_move].sum(), valid_move.sum()),
        "from_source_direction": ratio(command_direction[valid_source].sum(), valid_source.sum()),
        "proximal3_amplitude": ratio(
            np.abs(pred_move[valid][:, :3] / scale[:3]).sum(), np.abs(move[valid][:, :3] / scale[:3]).sum()
        ),
        "proximal3_shape_error_vs_constant": ratio(
            np.abs((pred_move - move)[valid][:, :3] / scale[:3]).sum(),
            np.abs(move[valid][:, :3] / scale[:3]).sum(),
        ),
        "fk_target_path_mm": float(mm[valid].mean()),
        "fk_target_p95_mm": float(np.quantile(mm[valid], 0.95)),
        "fk_final_slot_mm": float(mm[ix].mean()),
        "fk_target_orientation_deg": float(orientation_error_deg(rot, gr)[valid].mean()),
        "fk_recorded_state_path_mm": float(recorded_mm[valid].mean()),
        "fk_projected_motion_fraction": ratio(tool_progress[valid].sum(), goal_displacement_sq[valid].sum()),
    }, [
        {
            **common,
            "axis": axis,
            "mae_deg": float(error[:, j].mean()),
            "active_slots": int(valid_move[:, j].sum()),
            "within_direction": ratio((signed[:, j] & valid_move[:, j]).sum(), valid_move[:, j].sum()),
            "from_source_direction": ratio(
                (command_direction[:, j] & valid_source[:, j]).sum(), valid_source[:, j].sum()
            ),
            "within_move_deg": float(np.abs(pred_move[valid][:, j]).mean()),
            "teacher_within_move_deg": float(np.abs(move[valid][:, j]).mean()),
            "amplitude": ratio(np.abs(pred_move[valid][:, j]).sum(), np.abs(move[valid][:, j]).sum()),
        }
        for j, axis in enumerate(AXES)
    ]


def save_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            w = csv.DictWriter(stream, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)


def score_phases(data, phase_rows, variant):
    """Revisit the recorded lift and transport failures, preserving the old active masks."""
    frame_ids = np.array([int(row["frame"]) for row in phase_rows])
    assert np.array_equal(frame_ids, np.arange(len(frame_ids)))
    source_ids = np.array([int(row["source_frame"]) for row in phase_rows])
    locations = np.searchsorted(data["frame"], source_ids)
    np.testing.assert_array_equal(data["frame"][locations], source_ids)
    slots = frame_ids - source_ids
    target = data["target"][locations, slots, :6]
    anchor = data["anchor"][locations, :6]
    initial = data["target"][locations, 0, :6]
    phase_labels = np.array([row["phase"] for row in phase_rows])
    rows = []
    for steps in (2, 10):
        plans = data[f"pred_{steps}"]
        actual, first = plans[locations, slots, :6], plans[locations, 0, :6]
        for label, sequence in [("lift", phase_labels == "lift"), ("transport", phase_labels == "transport")]:
            for j, axis in enumerate(AXES):
                motion, command = target[:, j] - initial[:, j], target[:, j] - anchor[:, j]
                active = sequence & (np.abs(motion) > 0.5) & (np.abs(command) > 0.5)
                predicted_motion = (actual[:, j] - first[:, j])[active]
                predicted_command = (actual[:, j] - anchor[:, j])[active]
                if active.any():
                    rows.append(
                        {
                            "model": variant,
                            "uid": str(data["uid"]),
                            "steps": steps,
                            "phase": label,
                            "axis": axis,
                            "active_slots": int(active.sum()),
                            "source_direction_correct": int(
                                (np.sign(predicted_command) == np.sign(command[active])).sum()
                            ),
                            "within_direction_correct": int(
                                (np.sign(predicted_motion) == np.sign(motion[active])).sum()
                            ),
                            "amplitude": ratio(np.abs(predicted_motion).sum(), np.abs(motion[active]).sum()),
                        }
                    )
    return rows


def main(args):
    chain = load_end_chain(args.urdf)
    selected = json.loads(args.selection.read_text(encoding="utf-8-sig"))["entries"]
    index = json.loads(args.index.read_text(encoding="utf-8-sig"))["episodes"]
    summaries, axes, phase_scores = [], [], []
    phase_rows = []
    if args.phases:
        with args.phases.open(encoding="utf-8-sig") as stream:
            phase_rows = list(csv.DictReader(stream))
    by_id = {entry["run_uid"]: entry for entry in index}
    for receipt_path in sorted(args.runs.glob("*/receipt.json")):
        variant = receipt_path.parent.name
        receipt = json.loads(receipt_path.read_text())
        scale = np.array(receipt["scale_deg"])
        center = np.array(receipt["center_deg"])
        for path in sorted(receipt_path.parent.glob("*.npz")):
            if not path.name.startswith(("train_", "held_")):
                continue
            with np.load(path) as d:
                uid = str(d["uid"])
                frames = d["frame"]
                part = path.name.split("_")[0]
                if part == "held" and phase_rows:
                    phase_scores.extend(
                        score_phases(d, [r for r in phase_rows if r["run"] == uid[:8]], variant)
                    )
                ref = by_id[uid]
                paths = list((args.corpus / ref["root"] / "data").rglob("*.parquet"))
                assert len(paths) == 1
                table = pq.read_table(paths[0], columns=["observation.state", "action"])
                state = np.stack(table["observation.state"].to_pylist())
                actions = np.stack(table["action"].to_pylist())
                ids = np.minimum(frames[:, None] + np.arange(50), len(state) - 1)
                np.testing.assert_allclose(state[frames], d["anchor"], atol=1e-5)
                np.testing.assert_allclose(actions[ids], d["target"], atol=1e-5)
                subsets = {
                    "full_grid": (frames % 50) == 0,
                    "moving_windows": np.isin(frames, [r["frame"] for r in selected if r["run_uid"] == uid]),
                }
                for subset, take in subsets.items():
                    target = d["target"][take]
                    anchor = d["anchor"][take]
                    valid = d["valid"][take]
                    if subset == "full_grid":
                        assert valid.sum() == len(state)
                    for name, pred in [
                        ("2", d["pred_2"][take]),
                        ("10", d["pred_10"][take]),
                        ("hold_source", np.broadcast_to(anchor[:, None, :], target.shape)),
                        ("train_mean", np.broadcast_to(center, target.shape)),
                    ]:
                        c = {"model": variant, "split": part, "uid": uid, "subset": subset, "readout": name}
                        row, by_axis = metric_rows(
                            pred, target, anchor, valid, scale, chain, state[ids[take]], c
                        )
                        summaries.append(row)
                        axes.extend(by_axis)
    save_csv(args.runs / "scores.csv", summaries)
    save_csv(args.runs / "axis_scores.csv", axes)
    save_csv(args.runs / "phase_scores.csv", phase_scores)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ["runs", "corpus", "index", "selection", "urdf"]:
        cli.add_argument("--" + flag, type=Path, required=True)
    cli.add_argument("--phases", type=Path)
    main(cli.parse_args())
