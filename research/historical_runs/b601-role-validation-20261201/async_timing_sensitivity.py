"""Scheduling-only sensitivity, covering all 12 timing series rotations. No predicted angles are scored here."""

import json

from async_no_motor import HERE, NET, csvrows, inputs, load_pinned, run_episode


def main():
    library, _ = load_pinned()
    timings = csvrows(NET / "requests-V100.csv")
    cases = [
        ("official_inline", False, False, False, 0.5),
        ("official_continuous_callbacks", False, False, False, 0.5),
        ("latest_only_detached", False, True, True, 0.5),
        ("wall_grid_half", True, True, True, 0.5),
    ]
    output = []
    for uid, recording in inputs().items():
        for steps in (2, 10):
            measured = [r for r in timings if int(r["steps"]) == steps]
            assert len(measured) == 12
            for offset in range(len(measured)):
                sequence = measured[offset:] + measured[:offset]
                for case in cases:
                    row, _, _, _ = run_episode(
                        library,
                        recording,
                        sequence,
                        case,
                        {},
                        free_inline=case[0] == "official_continuous_callbacks",
                    )
                    output.append(
                        {
                            "uid": uid,
                            "steps": steps,
                            "rotation": offset,
                            "scheduler": case[0],
                            "frames": row["physical_frames"],
                            "sent": row["software_sent"],
                            "first": row["first_sent_frame"],
                            "median_age_ms": row["source_age_ms_quantiles"][1],
                            "median_skew": row["frame_skew_quantiles"][1],
                            "under_200": row["under_200"],
                        }
                    )
    (HERE / "async_timing_sensitivity.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
