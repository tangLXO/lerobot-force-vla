"""Frozen, individually attended Q comparisons. No hardware or model imports."""

from __future__ import annotations

Q_PURPOSE = "ds42_vs_source_teacher_regrasp"
Q_PROFILE = "supported_ds42_teacher25_v1"
Q_MODE = "explicit_local_click"
SOURCE_IP = (2.0, 25.0)
DS_SOURCE = "supported_teacher_25"
DS_FOLDER = f"teacher-through-D20/actual/{DS_SOURCE}"
DS_ID = {
    "method": "MLP-Summary",
    "training_source": DS_SOURCE,
    "epoch": 135,
    "seed": 42,
    "sha256": "eb993a49f04c43075ea9788cd06504e06aa759b399603471ce66faf236f1b31f",
}
DS_RUN = {
    **DS_ID,
    "updates": 2295,
    "sampling": "shuffle",
    "fingerprint": "58cb409e6f80867e00efd04d895c08cb916f79b918994a4a42cb5f1cbe1293cb",
}

# Each token is an independent four-position block. The last letter identifies its first arm.
_BLOCKS = {
    "AB": ("A2D A3T B2D B3T", "B2T B3D A3D A2T", "A3T A2D B3T B2D"),
    "A": ("A2D A3T A2D A3T", "A2D A3T A2D A3T"),
}


def q_order(layout="AB"):
    """Return an immutable-by-comparison budget without assigning any physical specimen."""
    if layout not in _BLOCKS:
        raise ValueError("Unknown Q layout")
    rows = []
    for cycle, blocks in enumerate(_BLOCKS[layout], 1):
        for slot, goal, first in blocks.split():
            a, b = ("DS", "T") if first == "D" else ("T", "DS")
            for position, method in enumerate((a, b, b, a), 1):
                n = len(rows)
                rows.append(
                    {
                        "station": f"Q{n + 1:02}",
                        "number": n + 1,
                        "layout": layout,
                        "slot": slot,
                        "target_N": float(goal),
                        "cycle": cycle,
                        "block": n // 4 + 1,
                        "position": position,
                        "pair": n // 2 + 1,
                        "method": method,
                    }
                )
    return rows


def q_registration(layout):
    """Fields shared by the offline fixtures, manual station and stage review."""
    return {
        "purpose": Q_PURPOSE,
        "profile": Q_PROFILE,
        "layout": layout,
        "methods": {"T": list(SOURCE_IP)},
        "weights": {"DS": dict(DS_RUN)},
        "order": q_order(layout),
        "automatic_regrasp": False,
        "physical": False,
    }


def check_q_scope(batch, order):
    """Require a fresh, finite manual scope and the actual placement history, never a V/D continuation."""
    limit = batch.get("through")
    placements = batch.get("placements")
    if (
        batch.get("purpose") != Q_PURPOSE
        or batch.get("mode") != Q_MODE
        or batch.get("prior_unloaded") is not True
        or batch.get("site_ready") is not True
        or type(limit) is not int
        or not 1 <= limit <= len(order)
        or not isinstance(placements, list)
        or len(placements) != limit
    ):
        raise ValueError("Missing or inconsistent Q scope, unload or placement register")
    for row, place in zip(order[:limit], placements, strict=True):
        if place.get("station") != row["station"] or not all(
            isinstance(place.get(k), str) and place[k].strip() for k in ("unit_id", "session", "load_history")
        ):
            raise ValueError("Q placement not assigned in order")


def check_q_policy(method, info):
    """Distinguish the actual D checkpoint and its source law from same-name V policies."""
    identity = info["policy"]
    teacher = info["teacher"]
    if (
        info["profile"] != Q_PROFILE
        or info["method"] != method
        or info["adaptive"] is not None
        or info["adaptive_sha256"] is not None
        or method not in ("DS", "T")
        or (method == "DS" and any(identity.get(k) != value for k, value in DS_ID.items()))
        or (
            method == "T"
            and (
                identity["method"] != "fixed_ip"
                or (teacher["kp_deg_per_N"], teacher["ki_deg_per_N_s"]) != SOURCE_IP
            )
        )
    ):
        raise ValueError("Wrong Q feedback identity")
