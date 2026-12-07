"""Recheck the paired 5 N result under alternative load thresholds, dwell and position alignment."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def first_sustained(t, force, level, dwell):
    keep = force >= level
    boundaries = np.r_[0, np.flatnonzero(keep[1:] != keep[:-1]) + 1, len(t)]
    for a, b in zip(boundaries[:-1], boundaries[1:], strict=True):
        if keep[a] and t[b - 1] - t[a] >= dwell * 1e6:
            j = np.searchsorted(t, t[a] + dwell * 1e6)
            if np.max(np.diff(t[a : j + 1])) <= 10e6:
                return a
    return None


def check():
    runs = pd.read_csv(HERE / "matched_5N_same_gains.csv")
    joints = pd.read_csv(HERE / "synchronized_gripper.csv.gz")
    raw = pd.read_csv(HERE / "native_force.csv.gz")
    rows = []
    for r in runs.itertuples():
        j = joints[joints.run == r.run]
        lo = j.loc[j.phase == "reset", "decision_anchor_ns"].iat[0]
        hi = j.loc[j.phase == "release_1s", "decision_anchor_ns"].iat[0]
        f = raw[(raw.run == r.run) & (raw.measurement_host_ns >= lo) & (raw.measurement_host_ns < hi)]
        t = f.measurement_host_ns.to_numpy()
        fm = (f.left_N + f.right_N).to_numpy() / 2
        for low, high in ((0.4, 3.9), (0.5, 4.0), (0.6, 4.1)):
            for dwell in (40, 60, 100):
                starts = [first_sustained(t, fm, threshold, dwell) for threshold in (low, high)]
                assert None not in starts
                when = t[starts]
                qtime = j.feedback_receive_ns.to_numpy()
                following = np.searchsorted(qtime, when, "right")
                observed = j.q_measured_deg.to_numpy()
                causal = observed[following - 1]
                interpolated = np.interp((when - lo) / 1e9, (qtime - lo) / 1e9, observed)
                commands = j.q_submitted_deg.to_numpy()[
                    np.searchsorted(j.send_end_ns.to_numpy(), when, "right") - 1
                ]
                rows.append(
                    {
                        "run": r.run,
                        "gain": r.gain,
                        "object": r.object,
                        "low_N": low,
                        "high_N": high,
                        "dwell_ms": dwell,
                        "measured_asof_travel_deg": float(r.close_sign * np.diff(causal)[0]),
                        "measured_interpolated_travel_deg": float(r.close_sign * np.diff(interpolated)[0]),
                        "submitted_asof_travel_deg": float(r.close_sign * np.diff(commands)[0]),
                    }
                )
    result = pd.DataFrame(rows)
    for _, group in result.groupby(["gain", "low_N", "high_N", "dwell_ms"]):
        assert len(group) == 2
    primary = result[(result.low_N == 0.5) & (result.dwell_ms == 60)].set_index("run")
    expected = runs.set_index("run").loc[primary.index, "0.5_to_4_measured_travel_deg"]
    np.testing.assert_allclose(primary.measured_asof_travel_deg, expected, atol=1e-6)
    result.to_csv(HERE / "landmark_sensitivity.csv", index=False)
    print(
        result.groupby(["gain", "object"])[
            ["measured_asof_travel_deg", "measured_interpolated_travel_deg", "submitted_asof_travel_deg"]
        ]
        .agg(["min", "max"])
        .round(2)
    )


if __name__ == "__main__":
    check()
