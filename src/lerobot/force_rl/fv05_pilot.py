"""FV05 v3a pilot registration. These eight positions convey no motion permission."""

from __future__ import annotations

from .fv05_plan import Slot

PILOT = "fv05.b23.pilot.v3a"
ROLE = "v3a首批"


def pilot_plan() -> tuple[Slot, ...]:
    """Pin the first eight design positions independently of runtime randomization.

    Every pair uses the unmodified S0 policy and a single first-contact event.
    The route only governs learning visibility. Even a successful update cannot
    change the selected parent in this batch.
    """
    rows = []
    for pair, condition in enumerate(("X", "Y"), start=1):
        for route, signs in (("R", "-+"), ("A", "+-")):
            for sign in signs:
                n = len(rows) + 1
                rows.append(
                    Slot(n, 1, n, ROLE, f"B1P{pair:02d}-{route}", condition, route, "S0", sign, route)
                )
    return tuple(rows)
