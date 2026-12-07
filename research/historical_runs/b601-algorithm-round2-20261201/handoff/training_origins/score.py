"""Score local copies of the archived fixed-window prediction matrices by source observation."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[2]
ANNOT = RUNS / "pi0-b601-history-learning-20261201" / "annotations.csv"
CORPUS = RUNS.parent / "data/b601_demos"
SHA = "1fce24be1bb2d0fbe0a0f7e3b0d3fb8b14c611c4d90095c096d39b57b15bce89"


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score():
    receipt = json.loads((HERE / "receipt.json").read_text())
    with ANNOT.open(encoding="utf-8-sig") as stream:
        anns = {r["run_uid"]: r for r in csv.DictReader(stream)}
    assert set(anns) == set(receipt["episodes"]) and receipt["head_sha"] == SHA
    sources = []
    trained_file = RUNS / "pi0-b601-release-sampling-20261201" / "new_training.csv"
    with trained_file.open(encoding="utf-8-sig") as fp:
        logged = list(csv.DictReader(fp))
    assert [int(r["step"]) for r in logged] == list(range(1, 513))
    episodes = []
    for uid, meta in receipt["episodes"].items():
        ann = anns[uid]
        c = meta["contact"]
        draws = [r for r in logged if r["run_uid"] == uid]
        pre_draws = [r for r in draws if c - 50 <= int(r["frame"]) < c]
        assert c == int(ann["teacher_hold_on"])
        folder = CORPUS / ann["root"]
        task = json.loads(
            (folder / "meta" / "teacher_episodes" / f"{ann['episode_uid']}.json").read_text(
                encoding="utf-8-sig"
            )
        )
        ep = folder / "teacher" / ann["episode_uid"]
        frames = [json.loads(l) for l in (ep / "frames.jsonl").read_text(encoding="utf-8-sig").splitlines()]
        key = (frames[c]["epoch"], frames[c]["control_tick_id"])
        with (ep / "control.jsonl").open(encoding="utf-8-sig") as stream:
            act = next(r for r in map(json.loads, stream) if (r["epoch"], r["tick_id"]) == key)
        assert act["phase_before"] == "FOLLOW" and act["phase_after"] == "FORCE_TRACK"
        file = HERE / f"scores_{uid[:8]}.npz"
        assert hashlib.sha256(file.read_bytes()).hexdigest() == meta["file_sha256"]
        with np.load(file, allow_pickle=False) as z:
            assert str(z["uid"]) == uid and str(z["signature"]) == SHA
            t, p, stamps = z["frame"], z["prob"], z["timestamp_ns"]
        np.testing.assert_array_equal(t, [*range(30), *range(c - 50, c + 50)])
        np.testing.assert_array_equal(stamps, [r["decision_anchor_ns"] for r in frames])
        assert p.shape == (130, 50) and np.isfinite(p).all() and 0 <= p.min() <= p.max() <= 1
        rows = []
        for frame, series in zip(t, p, strict=True):
            frame = int(frame)
            hits = np.flatnonzero(series >= 0.5)
            future = int(hits[0]) if len(hits) else None
            region = "far" if frame < 30 else ("pre" if frame < c else "post")
            lead = (stamps[c] - stamps[frame]) / 1e6
            projected = None if future is None else frame + future
            offset = c - frame
            rows.append(
                dict(
                    run=uid[:8],
                    role=meta["split"],
                    actually_trained_draws=sum(int(r["frame"]) == frame for r in draws),
                    region=region,
                    frame=frame,
                    contact=c,
                    origin_ns=int(stamps[frame]),
                    source_lead_ms=round(float(lead), 4),
                    on_real_queue_grid=frame % 50 == 0,
                    p0=float(series[0]),
                    max50=float(series.max()),
                    first_predicted_hold_offset=future,
                    first_predicted_hold_frame=projected,
                    first_forecast_minus_contact_ms=None
                    if projected is None
                    else round(float((stamps[projected] - stamps[c]) / 1e6), 4),
                    originally_fresh_at_recorded_contact=bool(
                        frame < c and 0 <= act["send_start_ns"] - stamps[frame] <= 2e8
                    ),
                    forecast_for_contact_slot=None if not 0 <= offset < 50 else float(series[offset]),
                )
            )
        sources.extend(rows)
        far = rows[:30]
        pre = rows[30:80]
        post = rows[80:]
        positives = [r for r in pre if r["first_predicted_hold_offset"] is not None]
        posthit = next((r for r in post if r["p0"] >= 0.5), None)
        # Counterfactual only: if the most permissive future-HOLD reading refreshed every source,
        # an intervening all-FOLLOW source cancels the older permission before first contact.
        final = pre[-1]
        queued = [r for r in pre if r["on_real_queue_grid"]]
        assert len(queued) == 1
        epout = dict(
            run=uid[:8],
            role=meta["split"],
            object=meta["object"],
            target_N=task["provenance"]["run_config"]["teacher"]["force_target_N"],
            contact=c,
            pre_sources=len(pre),
            actual_training_draws=len(draws),
            training_draws_from_pre_sources=len(pre_draws),
            training_draws_pre_with_future_hold=sum(int(r["hold_steps"]) > 0 for r in pre_draws),
            pre_max50=max(r["max50"] for r in pre),
            pre_hold_now=sum(r["p0"] >= 0.5 for r in pre),
            pre_hold_any50=len(positives),
            pre_future_only=sum(r["p0"] < 0.5 for r in positives),
            timely_positive_sources=sum(r["originally_fresh_at_recorded_contact"] for r in positives),
            positive_pending_at_contact=int(
                final["originally_fresh_at_recorded_contact"]
                and final["first_predicted_hold_offset"] is not None
            ),
            pre_queue_anyhold=int(queued[0]["first_predicted_hold_offset"] is not None),
            queue_pending_at_contact=int(
                queued[0]["originally_fresh_at_recorded_contact"]
                and queued[0]["first_predicted_hold_offset"] is not None
            ),
            exact_contact_forecast_and_fresh=sum(
                r["originally_fresh_at_recorded_contact"]
                and r["forecast_for_contact_slot"] is not None
                and r["forecast_for_contact_slot"] >= 0.5
                for r in pre
            ),
            far_sources=len(far),
            far_max50=max(r["max50"] for r in far),
            far_any50=sum(r["first_predicted_hold_offset"] is not None for r in far),
            far_min_lead_ms=min(r["source_lead_ms"] for r in far),
            earliest_pre_origin=None if not positives else positives[0]["frame"],
            earliest_pre_lead_ms=None if not positives else positives[0]["source_lead_ms"],
            earliest_pre_forecast_offset=None
            if not positives
            else positives[0]["first_predicted_hold_offset"],
            earliest_pre_forecast_minus_contact_ms=None
            if not positives
            else positives[0]["first_forecast_minus_contact_ms"],
            first_post_hold=None if posthit is None else posthit["frame"],
            first_post_hold_delay_ms=None if posthit is None else -posthit["source_lead_ms"],
        )
        episodes.append(epout)
    write_csv(HERE / "origins.csv", sources)
    write_csv(HERE / "episode_scores.csv", episodes)
    summary = {}
    for role in ("training_diagnostic", "held_out_validation"):
        eps = [r for r in episodes if r["role"] == role]
        summary[role] = {
            "episodes": len(eps),
            "sources": 130 * len(eps),
            "pre_origins": 50 * len(eps),
            "pre_scores": 2500 * len(eps),
            "pre_positive_runs": sum(r["pre_hold_any50"] > 0 for r in eps),
            "pre_positive_sources": sum(r["pre_hold_any50"] for r in eps),
            "training_draws_pre_with_future_hold": sum(r["training_draws_pre_with_future_hold"] for r in eps),
            "runs_with_training_draws_pre_with_future_hold": sum(
                r["training_draws_pre_with_future_hold"] > 0 for r in eps
            ),
            "far_positive_sources": sum(r["far_any50"] for r in eps),
            "far_origins": 30 * len(eps),
            "pending_at_contact_runs": sum(r["positive_pending_at_contact"] for r in eps),
            "post_acquired_within_50": sum(r["first_post_hold"] is not None for r in eps),
            "peak_pre": max(r["pre_max50"] for r in eps),
            "peak_far": max(r["far_max50"] for r in eps),
        }
    summary["validation"] = {
        "original_10step_selected_sources": sum(
            m["full_10step_origins_checked"]
            for m in receipt["episodes"].values()
            if m["split"] == "held_out_validation"
        ),
        "full_10step_maxerror": max(m["full_10step_batch_maxerr"] for m in receipt["episodes"].values()),
        "archived_maxerror": max(m["archive_maxerr"] for m in receipt["episodes"].values()),
        "gpu": receipt["gpu"],
        "job": receipt["job"],
        "head": receipt["head_sha"],
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    print(json.dumps(score(), indent=2))
