"""Count existing curriculum anchors covered by reviewed phases, independent of predictions."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTROL = HERE.parent / "pi0-b601-release-sampling-20261201"


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    curriculum = [r for r in read(CONTROL / "sampling.csv") if r["arm"] == "new"]
    episodes = [r for r in read(HERE / "annotations.csv") if r["split"] == "train"]
    result = []
    for e in episodes:
        query = [r for r in curriculum if r["run_uid"] == e["run_uid"]]
        t = [int(r["frame"]) for r in query]
        a, b, leader, exit_ = (
            int(e[k])
            for k in (
                "air_start",
                "air_stop_exclusive",
                "leader_final_open_stroke",
                "teacher_effective_open",
            )
        )
        stable = int(e["stable_start"]) if e["stable_start"] else None
        phase_hits = [f for f in t if stable is not None and stable <= f < exit_]
        pre_stroke = [f for f in phase_hits if f < leader]
        result.append(
            {
                "run": e["run"],
                "draws": len(t),
                "release_crossings": sum(int(r["crosses_release"]) for r in query),
                "visually_air_anchors": sum(a <= f < b for f in t),
                "whole_air_windows": sum(a <= f and f + 50 <= b for f in t),
                "confirmed_stationary_clamped_duration_frames": exit_ - stable
                if stable is not None
                else "",
                "confirmed_stationary_before_leader_frames": max(0, leader - stable)
                if stable is not None
                else "",
                "stationary_clamped_anchors": len(phase_hits),
                "stationary_before_leader_anchors": len(pre_stroke),
                "distinct_stationary_before_leader_anchors": len(set(pre_stroke)),
            }
        )
    with (HERE / "curriculum_phases.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(result[0]))
        w.writeheader()
        w.writerows(result)
    print(
        "draws_with_visually_stable_clamp",
        sum(r["stationary_clamped_anchors"] for r in result),
    )
    print(
        "draws_with_visually_stable_clamp_before_leader",
        sum(r["stationary_before_leader_anchors"] for r in result),
    )
    print(
        "air drawings / full windows",
        sum(r["visually_air_anchors"] for r in result),
        sum(r["whole_air_windows"] for r in result),
    )
    print("release_crossings", sum(r["release_crossings"] for r in result))
    assert sum(r["draws"] for r in result) == 512 and len(episodes) == 8


if __name__ == "__main__":
    main()
