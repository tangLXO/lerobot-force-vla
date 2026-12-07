"""Check reported totals against saved inputs and software receipts."""

import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8-sig"))


def main():
    for name in (
        "RESULTS.md",
        "mode_release.md",
        "ROLE_HANDOFF.md",
        "history_intervention.md",
        "independent_review.md",
        "async_report.md",
        "loopback.md",
    ):
        doc = HERE / name
        for path in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf8")):
            if "://" not in path and not path.startswith("#"):
                assert (doc.parent / path.partition("#")[0]).exists(), (name, path)
    archive = read("FROZEN.json")
    assert len(archive["files"]) == 210
    assert (
        len(archive["runs_by_split"]["train"]) == 8
        and len(archive["runs_by_split"]["held_out"]) == 2
    )
    trials = read("corpus_oracle.json")["episodes"].values()
    assert len(trials) == 10
    assert sum(t["hold_angle_intervention"]["different_goals"] for t in trials) == 2745
    vals = [t["recorded_absolute"] for t in trials]
    assert sum(v["air_under_gru"] for v in vals) == 877
    assert sum(v["full_submissions"] for v in vals) == 14117
    assert all(
        v["reset"] == v["contact"]
        and v["first_GRU"] == 1 + v["reset"]
        and v["first_exit"] == v["teacher_exit"] == v["first_opening_step"]
        and not v["fault"]
        for v in vals
    )
    induced = read("contact_evidence.json")["episodes"].values()
    assert (
        sum(
            v["cases"]["real_contact_trace_relabelled_as_wrong_object"][
                "both_fingers_2"
            ]["frame"]
            < v["recorded_contact"]
            for v in induced
        )
        == 8
    )
    stroke = read("release_stroke.json")
    cross = read("release_comparison.json")["held"]
    for uid, first, lag in (("7816e7b8", 476, -3.04), ("9d6d8602", 512, -3.06)):
        seq = cross[uid]["A_50_queued"]
        assert (
            seq["first_open"] == first
            and seq["open_steps"] == 21
            and seq["first_fault"] is None
        )
        assert round(seq["ms_from_visible_settled"] / 1000, 2) == lag
    assert len(stroke["common_stroke_travel_deg"]) == 21
    for uid, expected in (("7816e7b8", -26.13), ("9d6d8602", 29.94)):
        exp = stroke["held"][uid]
        assert (
            round(exp["A_learned_follow"]["software_travel_from_hold_deg"][-1], 2)
            == expected
        )
        assert exp["train_only_reference"]["open_direction_steps"] == 21
    with (HERE / "async_ticks.csv").open(encoding="utf-8-sig", newline="") as src:
        ticks = [t for t in csv.DictReader(src) if t["scenario"] == "official_inline"]
    sent = [t for t in ticks if int(t["accepted_action"])]
    assert len(ticks) == 2667 and len(sent) == 1096
    assert all(float(t["age_ms"]) > 200 for t in sent)
    episodes = read("async_results.json")["episodes"]
    project = read("async_project_results.json")["episodes"]
    for uid, count in (("7816e7b8", 567), ("9d6d8602", 570)):
        item = project[uid]["continuous_callbacks"]
        assert (
            item["learned_action"]
            == item["software_sent"]
            == item["owner_replay_arm_intent_ttl_expired"]
            == count
        )
    assert all(
        v["official_inline"]["learned_action"] == v["official_inline"]["software_sent"]
        for v in episodes.values()
    )
    print(
        "Report links, freeze inventory, 10-oracle totals, wrong-contact replay, release reference and final no-motor queue verified."
    )


if __name__ == "__main__":
    main()
