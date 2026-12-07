"""Generate both training sequences from the eight training runs only."""

import argparse
import bisect
import itertools
import json
import random
from collections import Counter
from pathlib import Path

from lerobot.datasets.sampler import EpisodeAwareSampler

from comparison import (
    CORPUS,
    HELD,
    HORIZON,
    INDEX,
    OUT,
    SEED,
    STEPS,
    boundaries,
    sample_table,
    save_csv,
    save_json,
)


def micro_openings(entry, root, stop):
    folder = root / entry["root"] / "teacher" / entry["episode_uid"]
    with (folder / "control.jsonl").open(encoding="utf-8") as f:
        ctrl = {
            (r["epoch"], r["tick_id"]): r
            for line in f
            if (r := json.loads(line))["send_status"] == "submitted"
        }
    start = next(
        s["start"]
        for s in entry["gripper_stage_ranges"]
        if s["gripper_source"] == "teacher"
    )
    near, other = [], []
    with (folder / "frames.jsonl").open(encoding="utf-8") as f:
        for line in f:
            frame = json.loads(line)
            t = frame["frame_index"]
            if not start <= t <= stop - HORIZON:
                continue
            r = ctrl.get((frame["epoch"], frame["control_tick_id"]))
            if not r or not r["label_valid"] or not frame["action_valid"]:
                continue
            assert r["decision_anchor_ns"] == frame["decision_anchor_ns"]
            opening = -r["close_sign"] * (r["q_sent_deg"] - r["q_prev_sent_deg"])
            if 0.03 <= opening <= 1.0:
                goal_error = abs(sum(frame["tactile_N"]) / 2 - entry["target_N"])
                (near if goal_error <= 0.5 else other).append(t)
    return near, other


def build(index, root):
    entries = [e for e in sample_table(index) if e["run_uid"] not in HELD]
    assert len(entries) == 8
    bounds = [boundaries(e) for e in entries]
    ends = list(itertools.accumulate(e["frames"] for e in entries))
    starts = [0, *ends[:-1]]
    old_sampler = EpisodeAwareSampler(
        starts, ends, list(range(8)), shuffle=True, seed=SEED
    )
    old_order = list(itertools.islice(iter(old_sampler), STEPS))
    rng = random.Random(20261201)
    crossing, follow, pools, pool_sizes = [], [], [], {}
    for e, base, (_, release) in zip(entries, starts, bounds, strict=True):
        # Eight distinct leads spanning all 49 possible within-chunk switch offsets.
        edges = [1, 7, 13, 19, 25, 31, 37, 43, 50]
        leads = [
            rng.randrange(a, b) for a, b in zip(edges[:-1], edges[1:], strict=True)
        ]
        rng.shuffle(leads)
        crossing.append([base + release - n for n in leads])
        after = [0, 1, 2, 3, 4, 5, 7, 10]
        rng.shuffle(after)
        follow.append([base + release + n for n in after])
        near, other = micro_openings(e, root, release)
        rng.shuffle(near)
        rng.shuffle(other)
        pool_sizes[e["run_uid"]] = {
            "near_target": len(near),
            "all": len(near) + len(other),
        }
        pools.append([base + i for i in [*near, *other]])
    hard = []
    for cycle in itertools.count():
        order = list(range(8))
        rng.shuffle(order)
        candidates = [pools[j][cycle] for j in order if cycle < len(pools[j])]
        if not candidates or len(hard) >= 128:
            break
        hard.extend(candidates[: 128 - len(hard)])
    assert len(hard) == 128
    rng.shuffle(hard)
    fixed = {i for group in [*crossing, *follow, hard] for i in group}
    assert len(fixed) == 256
    general = [i for i in old_order if i not in fixed][:256]
    assert len(general) == 256
    new_order = []
    for block in range(8):
        rows = [(group[block], "cross_release") for group in crossing]
        rows += [(group[block], "at_or_after_release") for group in follow]
        rows += [(i, "hold_while_opening") for i in hard[16 * block : 16 * (block + 1)]]
        rows += [(i, "ordinary") for i in general[32 * block : 32 * (block + 1)]]
        rng.shuffle(rows)
        new_order.extend(rows)

    all_rows = []
    for arm, schedule in (
        ("old", [(i, "ordinary") for i in old_order]),
        ("new", new_order),
    ):
        assert len(schedule) == len({i for i, _ in schedule}) == STEPS
        for step, (i, source) in enumerate(schedule, 1):
            j = bisect.bisect_right(ends, i)
            e, (touch, release) = entries[j], bounds[j]
            t = i - starts[j]
            valid = min(HORIZON, e["frames"] - t)
            hold = [touch <= k < release for k in range(t, t + valid)]
            all_rows.append(
                {
                    "arm": arm,
                    "step": step,
                    "global_index": i,
                    "run_uid": e["run_uid"],
                    "episode_uid": e["episode_uid"],
                    "frame": t,
                    "draw": source,
                    "release_frame": release,
                    "touch_frame": touch,
                    "crosses_release": int(t < release < t + valid),
                    "hold_steps": sum(hold),
                    "valid_steps": valid,
                }
            )
    save_csv(OUT / "sampling.csv", all_rows)
    save_json(
        OUT / "protocol.json",
        {
            "seed": SEED,
            "sampling_rng": 20261201,
            "updates_per_arm": STEPS,
            "batch_size": 1,
            "run_split": {
                "train": [e["run_uid"] for e in entries],
                "evaluation": list(HELD),
            },
            "init": "untrained-on-B601 pi0_base with zero mode head, train only state_proj/action_out_proj/mode_head",
            "history": "current two measured forces only for both arms",
            "evaluation": "all frames of both complete held-out runs",
            "max_eval_lookahead": 0,
            "decision": "first-step P(hold) >= 0.5, no smoothing",
            "release": "first predicted HOLD to FOLLOW after hold acquisition; negative signed timing error is early",
            "on_time": "edge at teacher exit through five frames later (0 to +100 ms), report exact signed errors and earlier exits separately",
            "ordinary_pool_overlap": len(set(old_order) & {i for i, _ in new_order}),
            "micro_open_candidates": pool_sizes,
            "targeted_new_counts": dict(Counter(source for _, source in new_order)),
        },
    )
    for arm in ("old", "new"):
        used = [r for r in all_rows if r["arm"] == arm and r["crosses_release"]]
        print(
            arm,
            "crossing draws",
            len(used),
            "distinct training releases",
            len({r["run_uid"] for r in used}),
        )
    return all_rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", type=Path, default=INDEX)
    ap.add_argument("--corpus", type=Path, default=CORPUS)
    args = ap.parse_args()
    build(args.index, args.corpus)
