"""Test the current repository's recommended client configuration and augmented bridge against the recorded clocks."""

import argparse
import json

import numpy as np

from async_no_motor import HERE, NET, csvrows, inputs, load_pinned, run_episode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--origins-only", action="store_true")
    args = parser.parse_args()
    library, code = load_pinned(project=True)
    delays = [r for r in csvrows(NET / "requests-V100.csv") if int(r["steps"]) == 10]
    data = {}
    baseline = set()
    for f in (*HERE.glob("async_policy_*.npz"), *HERE.glob("async_project_policy_*.npz")):
        with np.load(f) as z:
            for k in z.files:
                uid, frame = k.split("_")
                data[uid, int(frame)] = z[k]
                if f.name.startswith("async_policy_"):
                    baseline.add((uid, int(frame)))
    summary = {}
    missing = {}
    config = ("actual_project_client", False, False, True, 0.5)
    for uid, episode in inputs().items():
        out = set()
        summary[uid] = {}
        for continuous in (False, True):
            res, _, packets, origins = run_episode(
                library, episode, delays, config, data, free_inline=continuous
            )
            if not args.origins_only:
                assert all(row["payload"] == "trained_A" for row in packets)
            assert res.get("owner_replay_arm_intent_ttl_expired") == res["software_sent"]
            summary[uid]["continuous_callbacks" if continuous else "recording_grid"] = res
            out.update(origins)
        missing[uid] = sorted(f for f in out if (uid, f) not in baseline)
        if not args.origins_only:
            assert all((uid, f) in data for f in out)
    if args.origins_only:
        (HERE / "async_project_origins.json").write_text(
            json.dumps(missing, indent=2) + "\n", encoding="utf8"
        )
        print([(k, len(v)) for k, v in missing.items()])
    else:
        assert missing == json.loads((HERE / "async_project_origins.json").read_text(encoding="utf8"))
        (HERE / "async_project_results.json").write_text(
            json.dumps({"source_methods": code, "episodes": summary}, indent=2) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    main()
