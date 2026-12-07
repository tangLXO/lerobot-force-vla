"""Authored semantic queries. Each route and all its counterfactuals belong to one split."""

import json

from stage8_binding_cases import OUT

from lerobot.policies.pi0.stage8_binding import quantities


def queries():
    rows = []

    def add(group, split, text, obj, phase, support, intent, slot, origin):
        q = quantities(text)[slot] if slot is not None else None
        rows.append(
            {
                "group": group,
                "split": split,
                "instruction": text,
                "object": obj,
                "phase": phase,
                "p_support": support,
                "p_ready": 1.0,
                "intent": intent,
                "slot_index": slot,
                "source_span": [q.start, q.number_end, q.end] if q else None,
                "target_force_N": float(q.newtons) if q else None,
                "target_valid": q is not None,
                "label_source": origin,
                "action_supervision": False,
            }
        )

    # Only use original training-side tasks whose request and condition are unambiguous.
    old = json.loads((OUT / "frozen_cases.json").read_bytes())
    for c in old["train"]:
        if c["family"] not in {
            "train_stage",
            "train_single",
            "train_hold",
            "train_release",
            "train_conflict",
        }:
            continue
        (obj,) = c["roles"]
        for phase in ("grasp", "hold"):
            slot = c["phase_bindings"].get(obj, {}).get(phase, c["bindings"].get(obj))
            for support in (0.0, 1.0):
                release = phase == "hold" and support and c["family"] == "train_release"
                add(
                    c["family"],
                    "train",
                    c["text"],
                    obj,
                    phase,
                    support,
                    "RELEASE" if release else "GRIP",
                    None if release else slot,
                    c["case_id"],
                )

    # Distinct task briefs. The text prefixes, full follow-ups and subqueries never cross splits.
    routes = [
        ("bench_transfer", "train", "bottle", "Move the bottle to the bench."),
        ("shelf_transfer", "train", "plush", "Carry the plush to its shelf."),
        ("weigh_cup", "validation", "cup", "Set the cup on the weighing platform."),
        ("inspect_ring", "reserved_dev", "ring", "Take the ring to the inspection station."),
        ("sort_puck", "reserved_dev", "puck", "Return the puck to its sorting tray."),
    ]
    for group, split, obj, prefix in routes:
        for a, b in (("3 N", "5 N"), ("5 N", "3 N"), ("300 cN", "5000 mN")):
            if split == "train":
                stages = [
                    f"Grip the {obj} at {a}; hold it at {b}.",
                    f"While holding use {b}; for pickup use {a}.",
                ]
                keep, let_go, now = (
                    "Keep holding even on the support.",
                    "Release it when supported.",
                    "Release it now.",
                )
                move, missing = "Only approach it. Wait before gripping.", "Grip it. No force is specified."
                update = "Now keep holding at"
            elif split == "validation":
                stages = [
                    f"On pickup grip at {a}, then carry at {b}.",
                    f"Carry at {b}; for the initial grip use {a}.",
                ]
                keep, let_go, now = (
                    "Stay gripping it on the scale.",
                    "Open after it rests on the scale.",
                    "Open now.",
                )
                move, missing = (
                    "Move alongside it without closing.",
                    "Pick it up. The pressure is unspecified.",
                )
                update = "Switch the holding force to"
            else:
                stages = [
                    f"Start the grasp at {a}. Maintain {b} during transport.",
                    f"For carrying use {b}. Start the grasp at {a}.",
                ]
                keep, let_go, now = (
                    "Continue holding after placement.",
                    "Let go once it is resting there.",
                    "Let go now.",
                )
                move, missing = (
                    "Position the open gripper beside it and wait.",
                    "Hold it. No grip setting was given.",
                )
                update = "Change the current grip to"
            for reverse, stage in enumerate(stages):
                base = f"{prefix} {stage}"
                for suffix, allow in ((keep, False), (let_go, True)):
                    task = f"{base} {suffix}"
                    for phase, support in (("grasp", 0.0), ("hold", 0.0), ("hold", 1.0)):
                        release = phase == "hold" and support and allow
                        add(
                            group,
                            split,
                            task,
                            obj,
                            phase,
                            support,
                            "RELEASE" if release else "GRIP",
                            None if release else (1 - reverse if phase == "hold" else reverse),
                            "task brief",
                        )
                current = f"{base} {keep}"
                for index, val in enumerate((a, b), 2):
                    current += f" {update} {val}."
                    add(group, split, current, obj, "hold", 1.0, "GRIP", index, "arrived command")
                for support in (0.0, 1.0):
                    add(
                        group,
                        split,
                        f"{base} {keep} New command: {now}",
                        obj,
                        "hold",
                        support,
                        "RELEASE",
                        None,
                        "unconditional current command",
                    )
            for suffix, intent in ((move, "POSITION"), (missing, "GRIP")):
                for support in (0.0, 1.0):
                    add(group, split, f"{prefix} {suffix}", obj, "grasp", support, intent, None, "task brief")
    unique = {json.dumps(row, sort_keys=True): row for row in rows}
    rows = list(unique.values())
    groups, texts = {}, {}
    for row in rows:
        for value, seen in ((row["group"], groups), (row["instruction"], texts)):
            if seen.setdefault(value, row["split"]) != row["split"]:
                raise ValueError(f"Cross-split task {value}")
    return rows
