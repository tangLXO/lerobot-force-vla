"""Recorded task strings and explicitly generated text-only supervision for the B601 binder."""

from itertools import permutations

OBJECT = ("red cap bottle", "small plush toy")


def program(text, roles, binding=(), first=None, group="generated_train"):
    return {"text": text, "roles": list(roles), "binding": list(binding), "first": first, "group": group}


def make_sentences(recorded):
    rows = []
    tests = []
    for entry in recorded:
        obj = 1 if entry["object_id"] == "small_plush_toy" else 0
        roles = ["absent", "absent"]
        roles[obj] = "transfer"
        rows.append(program(entry["task"], roles, [obj], group="real_train"))
    for a, b in ((0, 1), (1, 0)):
        x, y = OBJECT[a], OBJECT[b]
        roles = ["absent", "absent"]
        roles[a] = "transfer"
        for f in (2, 3, 4, 5):
            for phrase in (
                f"Pick up the {x} using {f} N and set it down.",
                f"With {f} N, grasp the {x} and release it after placing it.",
                f"Move the {x} at {f} N and let go when it is supported.",
            ):
                rows.append(program(phrase, roles, [a]))
            hold = roles.copy()
            hold[a] = "hold"
            rows.append(program(f"Continue holding the {x} with {f} N. Keep it gripped.", hold, [a]))
            rows.append(program(f"Hold the {x} at {f} N and do not let go.", hold, [a]))
        for phrase in (
            f"Do not pick up the {x}.",
            f"Cancel the command for the {x}.",
            f"Never grasp the {x}.",
            f"Stop now. Cancel the grasp for the {x}.",
            f"Leave the {x} alone.",
        ):
            cancel = ["absent", "absent"]
            cancel[a] = "cancel"
            rows.append(program(phrase, cancel))
        for f, g in permutations((2, 3, 4, 5), 2):
            both = ["transfer", "transfer"]
            frozen = ["deferred", "deferred"]
            frozen[a] = "transfer"
            rows.extend(
                [
                    program(f"First move the {x} at {f} N, then move the {y} at {g} N.", both, [a, b], a),
                    program(f"Carry the {x} with {f} N before carrying the {y} with {g} N.", both, [a, b], a),
                    program(
                        f"Give the {x} {f} N and the {y} {g} N. Carry the {y} first and the {x} second.",
                        both,
                        [a, b],
                        b,
                    ),
                    program(
                        f"For the {x} use {f} N; for the {y} use {g} N. Pick up just the {x} now.",
                        frozen,
                        [a, b],
                    ),
                    program(
                        f"The {x} needs {f} N and the {y} needs {g} N. Only grasp the {y} for now.",
                        frozen[::-1],
                        [a, b],
                    ),
                    program(
                        f"Use {f} N on the {x}. Leave the {y} for a later {g} N grasp. Carry the {x}.",
                        frozen,
                        [a, b],
                    ),
                ]
            )
            # A distractor quantity cannot be treated as a second force.
            rows.append(program(f"Wait {g} seconds after carrying the {x} at {f} N.", roles, [2, a]))
        # Original stage-3 development templates and a distinct decimal candidate.
        for f in (2, 3, 4, 5, 6, 6.25):
            tests.append(
                program(
                    f"Grasp the {x} at {f} N, carry it, set it down stably and then release it.",
                    roles,
                    [a],
                    group="fixed_scene_swap",
                )
            )
        cancel = ["absent", "absent"]
        cancel[a] = "cancel"
        for text in (
            f"Do not grasp the {x}. Keep the gripper open.",
            f"Cancel the grasp of the {x} and move away.",
        ):
            tests.append(program(text, cancel, group="negative_instruction"))
        hold = ["absent", "absent"]
        hold[a] = "hold"
        tests.append(
            program(
                f"Keep holding the {x} at 5 N. Do not release it now.", hold, [a], group="continue_holding"
            )
        )
        tests.append(
            program(
                f"Carry the {x} at 4.5 N, wait 3 seconds, then set it down.",
                roles,
                [a, 2],
                group="unrelated_number",
            )
        )
    for first, second in ((3, 5), (5, 3)):
        for a, b in ((0, 1), (1, 0)):
            x, y = ("bottle", "plush toy")[a], ("bottle", "plush toy")[b]
            assigned = [first, second]
            target = ["deferred", "deferred"]
            target[a] = "transfer"
            tests.append(
                program(
                    f"Use {first} N for the bottle and {second} N for the plush toy. Pick up the {x} now.",
                    target,
                    [0, 1],
                    group="explicit_selection",
                )
            )
            for c, d in ((0, 1), (1, 0)):
                p, q = ("bottle", "toy")[c], ("bottle", "toy")[d]
                tests.append(
                    program(
                        f"Use {assigned[a]} N for the {OBJECT[a]} and {assigned[b]} N for the {OBJECT[b]}. Carry the {p} first, then the {q}.",
                        ["transfer", "transfer"],
                        [a, b],
                        c,
                        group="order_and_current_object",
                    )
                )

    def unique(items):
        by_text = {}
        for row in items:
            if row["text"] in by_text:
                assert (
                    by_text[row["text"]]["binding"] == row["binding"]
                    and by_text[row["text"]]["roles"] == row["roles"]
                )
                continue
            by_text[row["text"]] = row
        return list(by_text.values())

    return unique(rows), unique(tests)


def context_curriculum():
    """Generated training clauses with values on both sides of object mentions and held-out paraphrases."""
    rows, fresh = [], []
    aliases = (("bottle", "red cap bottle"), ("toy", "small plush toy"))
    for a, b in ((0, 1), (1, 0)):
        for x in aliases[a]:
            for y in aliases[b]:
                for f, g in ((2, 4), (3, 5)):
                    for first, second in ((a, b), (b, a)):
                        p, q = aliases[first][0], aliases[second][0]
                        for text in (
                            f"Apply {f} N to the {x} and {g} N to the {y}. Begin with the {p}.",
                            f"Allow {f} N for the {x} and {g} N for the {y}. Move the {p} before the {q}.",
                            f"The setpoints are {f} N for the {x}, {g} N for the {y}. Start by taking the {p}.",
                            f"The {x} uses {f} N; the {y} uses {g} N. The {q} goes second, after the {p}.",
                        ):
                            rows.append(program(text, ["transfer", "transfer"], [a, b], first))
                        rs = ["deferred", "deferred"]
                        rs[first] = "transfer"
                        rows.append(
                            program(
                                f"Assign {f} N to the {x} and {g} N to the {y}. For now take only the {p}.",
                                rs,
                                [a, b],
                            )
                        )
                        rows.append(
                            program(
                                f"The values are {f} N for the {x}, {g} N for the {y}. Pick the {p} at this time.",
                                rs,
                                [a, b],
                            )
                        )
                for val in (2, 5):
                    rs = ["absent", "absent"]
                    rs[a] = "hold"
                    rows.append(
                        program(f"Maintain a {val} N hold on the {x}. Do not open the gripper.", rs, [a])
                    )
                    rows.append(program(f"Do not release the {x}; hold it at {val} N.", rs, [a]))
                    rs = rs.copy()
                    rs[a] = "cancel"
                    rows.append(program(f"The {val} N pickup of the {x} is cancelled. Stay open.", rs, [a]))
                    rows.append(program(f"Stop. Do not take the {x} with its assigned {val} N.", rs, [a]))
                    rs = rs.copy()
                    rs[a] = "transfer"
                    rows.append(program(f"Lift the {x} with {val} N and pause for 3 seconds.", rs, [a, 2]))
                    rows.append(program(f"After 3 seconds, lift the {x} with {val} N.", rs, [2, a]))
        for first, second in ((a, b), (b, a)):
            p, q = aliases[first][0], aliases[second][0]
            for f, g in ((2.5, 5.75), (5.75, 2.5)):
                fresh.append(
                    program(
                        f"Set the {OBJECT[a]} to {f} N. Set the {OBJECT[b]} to {g} N. Begin by moving the {p}, followed by the {q}.",
                        ["transfer", "transfer"],
                        [a, b],
                        first,
                        group="fresh_order",
                    )
                )
                rs = ["deferred", "deferred"]
                rs[first] = "transfer"
                fresh.append(
                    program(
                        f"When you take the {OBJECT[a]}, use {f} N. The {OBJECT[b]} needs {g} N. For this move, take the {p} alone.",
                        rs,
                        [a, b],
                        group="fresh_explicit",
                    )
                )
    return list({r["text"]: r for r in rows}.values()), list({r["text"]: r for r in fresh}.values())
