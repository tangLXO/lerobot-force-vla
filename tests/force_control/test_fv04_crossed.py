"""Whole-grasp assignments and balanced cell weights without hardware or external recordings."""

from __future__ import annotations

import importlib
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def crossed(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    return importlib.import_module("fv04_crossed_review")


def test_selection_excludes_the_crossed_combinations(crossed):
    split = importlib.import_module("fv04_crossed")
    cells = {"A2": [4, 5, 10], "A3": [1, 7, 12, 16], "B2": [2, 8, 11, 15], "B3": [6, 9, 13]}
    table = [
        {"station": f"D{n:02}", "instance": c[0], "target_N": int(c[1]), "split": "train"}
        for c, nums in cells.items()
        for n in nums
    ]
    table.extend({"station": s, "split": "dev"} for names in crossed.DEV.values() for s in names)
    plan = split.allocation({"runs": table})
    assert len(plan) == 7 and "AB-last" not in plan
    assert plan["BA"]["train"] == ["D02", "D08", "D11", "D01", "D07", "D12"]
    assert plan["BA-last"]["train"] == ["D08", "D11", "D15", "D07", "D12", "D16"]
    for key, part in plan.items():
        for c, names in crossed.DEV.items():
            for v in names:
                assert (v in part["validation"]) == (crossed.exposure(key[:2], c) == "familiar")
                assert (v in part["holdout"]) == (v not in part["validation"])
                assert v not in part["train"]
    with pytest.raises(ValueError):
        split.allocation({"runs": table[1:]})


def test_three_cells_get_equal_weight_not_five_files(crossed):
    split = importlib.import_module("fv04_crossed")
    rows = []
    # Give the lone B visit a known value so accidental weighting by row is visible.
    for k in (*split.SETS, "AA-last", "BA-last", "BB-last"):
        for cell, visits in crossed.DEV.items():
            for v in visits:
                val = float(6 if cell == "B2" else 0)
                for model in crossed.STUDENTS:
                    for seed in crossed.SEEDS:
                        for step in crossed.EPOCHS:
                            for phase in ("ALL", "loading", "stable_hold"):
                                rows.append(
                                    {
                                        "station": v,
                                        "block": k,
                                        "method": model,
                                        "checkpoint": step,
                                        "seed": seed,
                                        "cell": cell,
                                        "exposure": crossed.exposure(k[:2], cell),
                                        "phase": phase,
                                        "max_abs_deg": val,
                                        "max_prediction_deg": val,
                                        "rows": 1,
                                        **dict.fromkeys(crossed.SCORES, val),
                                    }
                                )
    f = pd.DataFrame(rows)
    panel = crossed.paired_panel(f)
    assert panel["levels"].mae_deg.eq(2).all()
    assert panel["paired"].mean_deg.eq(0).all()
    with pytest.raises(ValueError):
        crossed.paired_panel(f[f.block != "BB"])


def test_fixed_steps_do_not_double_weight_the_reused_assignment(crossed):
    steps = importlib.import_module("fv04_same_steps")
    rows = []
    for k in ("AA", "AB", "BA", "BB", "AA-last", "BA-last", "BB-last", "full"):
        for cell, visits in crossed.DEV.items():
            for s in visits:
                # B is one of five held recordings and one of three occupied strata.
                value = 1.0 if cell == "B2" else 0.0
                for method in steps.MODELS:
                    for seed in steps.SEEDS:
                        rows.append(
                            {
                                "block": k,
                                "station": s,
                                "cell": cell,
                                "anchor": "step700",
                                "method": method,
                                "seed": seed,
                                "exposure": crossed.exposure(k[:2], cell) if k != "full" else "familiar",
                                "mae_deg": value,
                                "after10_deg": value,
                            }
                        )
    frame = pd.DataFrame(rows)
    pairs, avg = steps.summarize(frame)
    assert len(pairs) == 100
    assert avg.loc[avg.weighting == "five_visits", "MLP-Delta"].tolist() == pytest.approx([0.2] * 6)
    assert avg.loc[avg.weighting == "three_cells", "MLP-Delta"].tolist() == pytest.approx([1.0 / 3] * 14)
    assert (avg.history_less_summary == 0).all()
    with pytest.raises(ValueError):
        steps.summarize(frame[frame.station != "D19"])
