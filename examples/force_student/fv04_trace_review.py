"""Read-only trajectory audit, aligned force curves and complete failure exemplars."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from fv04_panel import check, emit, read
from fv04_phase_audit import EXAMPLES


def validate(path, sig):
    with path.open("rb") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest() == sig, str(path))


def curves(table, force, legal, tape, stage):
    ids = np.flatnonzero(table.stage == stage)
    trigger = tape["dynamic_transition"][ids]
    if stage == "normal":
        offset = np.arange(0, 1200)
        index = np.broadcast_to(offset, (len(ids), 1200))
        ms = offset * 2.5 + 2.3
    else:
        ids = ids[trigger >= 0]
        offset = np.arange(-80, 521 if stage == "build" else 441)
        index = tape["dynamic_transition"][ids, None] - tape["onset"][ids, None] - 1 + offset
        ms = offset * 2.5
    take = (index >= 0) & (index < 1200)
    where = np.clip(index, 0, 1199)
    error = force[ids[:, None], where] - table.goal_N.to_numpy()[ids, None]
    visible = take & legal[ids[:, None], where]
    return pd.DataFrame(
        {
            "ms": ms,
            "stage": stage,
            "scheduled": len(ids),
            "available": take.sum(0),
            "alive": visible.sum(0),
            "inside": (visible & (abs(error) <= 0.25)).sum(0),
            "sum_signed": np.where(visible, error, 0).sum(0),
            "sum_abs": np.where(visible, abs(error), 0).sum(0),
        }
    )


def check_file(item):
    path, rec, layout = item
    file = path / rec["file"]
    validate(file.with_suffix(".npz"), rec["npz"])
    validate(file.with_suffix(".parquet"), rec["parquet"])
    m, seed, batch = rec["arm"], rec["seed"], rec["batch"]
    if seed not in (0, 42) or batch not in ("main", "anchor"):
        return None
    table = pd.read_parquet(file.with_suffix(".parquet")).merge(layout, on="id", validate="one_to_one")
    with np.load(file.with_suffix(".npz")) as stream:
        tape = dict(stream)
    raw = tape["raw"]
    force = raw.astype(float).mean(2)
    legal = tape["valid"]
    check(
        np.allclose(
            table.band * 1200,
            ((abs(force[:, :-1] - table.goal_N.to_numpy()[:, None]) <= 0.25) & legal[:, 1:]).sum(1),
        ),
        "band",
    )
    check(np.allclose(table.travel_deg, abs(tape["delta"]).sum(0)), "travel")
    check(np.array_equal(table.trigger_raw, tape["dynamic_transition"]), "time")
    selected = []
    samples = []
    actions = []
    for source, key in EXAMPLES:
        hit = table.index[table.id.eq(key)]
        if source != batch or len(hit) == 0:
            continue
        i = hit[0]
        row = table.iloc[i]
        sel = {"batch": batch, "id": key, "arm": m}
        selected.append(row)
        sample = pd.DataFrame(
            {
                "ms": np.arange(1200) * 2.5 + 2.3,
                "left": raw[i, :, 0],
                "right": raw[i, :, 1],
                "valid": legal[i],
                "recorded": tape["recorded"][i],
            }
        ).assign(**sel)
        samples.append(sample)
        action = pd.DataFrame(
            {
                "tick": np.arange(150),
                "decision_ms": np.arange(150) * 20 + row.first_decision_ms,
                "write_ms": np.arange(150) * 20 + row.first_decision_ms + row.write_ns / 1e6,
                "q_ms": np.arange(150) * 20 - 2.5 * tape["onset"][i] - 0.2,
                "q": tape["q"][i],
                "reference": tape["reference"][i],
                "proposal": tape["proposed"][:, i],
                "delta": tape["delta"][:, i],
                "active": tape["active"][:, i],
            }
        ).assign(**sel)
        actions.append(action)
    phase = []
    cuts = None
    if batch == "main":
        phase = [curves(table, force, legal, tape, s).assign(arm=m) for s in ("normal", "build", "post")]
        base = np.arange(len(table)) // 8 * 8
        altered = abs(tape["delta"] - tape["delta"][:, base]) > 1e-8
        first = np.where(altered.any(0), altered.argmax(0), 9999)
        effect = first * 8 + table.delay_samples.to_numpy() + 1
        cut = legal.sum(1) + tape["onset"]
        check(
            np.allclose(
                cut[table.low_pair] - tape["onset"][table.low_pair],
                table.loc[table.low_pair, "first_low_s"] * 400,
            ),
            "interruption time",
        )
        reason = np.select(
            [
                table.stage == "normal",
                cut < table.trigger_raw,
                (table.event.isin(["in", "out"])) & (cut == 900),
                cut < effect,
            ],
            ["no_event", "prior", "at_withdrawal", "before_effect"],
            default="at_or_after",
        )
        cuts = table[table.low_pair].assign(timing=reason[table.low_pair])[
            ["id", "event", "arm", "timing", "stage"]
        ]
    return phase, cuts, selected, samples, actions


def main(root, out, jobs):
    out.mkdir(exist_ok=False, parents=True)
    path = root / "expanded"
    layout = pd.read_parquet(path / "layout.parquet")
    groups = {
        (b, i): d[["id", "stage", "event", "family", "write_ns", "delay_samples", "servo_s"]]
        for (b, i), d in layout.groupby(["batch", "shard"])
    }
    records = read(path / "index.json")["receipts"]
    phases, cuts, selected, samples, actions = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        work = [
            (path, r, groups.get((r["batch"], r["part"])) if r["seed"] in (0, 42) else None) for r in records
        ]
        for result in pool.map(check_file, work):
            if result is not None:
                phase, cut, rows, pairs, cmds = result
                phases.extend(phase)
                if cut is not None:
                    cuts.append(cut)
                selected.extend(rows)
                samples.extend(pairs)
                actions.extend(cmds)
    check(len(selected) == len(EXAMPLES) * 8, "incomplete gallery")
    z = pd.concat(phases).groupby(["arm", "stage", "ms"], as_index=False).sum()
    z["in_band"] = z.inside / z.available
    z["coverage"] = z.alive / z.available
    z["observed_mae_N"] = z.sum_abs / z.alive
    z["signed_error_N"] = z.sum_signed / z.alive
    emit(z, out / "curves.csv")
    emit(
        pd.concat(cuts).groupby(["arm", "stage", "event", "timing"]).size().reset_index(name="n"),
        out / "cut_timing.csv",
    )
    emit(pd.DataFrame(selected), out / "examples.csv")
    for name, blocks in (("samples", samples), ("actions", actions)):
        pd.concat(blocks).to_csv(
            out / (name + ".csv.gz"),
            index=False,
            lineterminator="\n",
            float_format="%.10g",
            compression={"method": "gzip", "mtime": 0},
        )
    (out / "audit.json").write_text(
        json.dumps(
            {
                "shards": len(records),
                "tables_and_npz_sha256_verified": True,
                "examples": len(selected),
                "primary_windows_checked": int(z.groupby(["stage", "arm"]).scheduled.max().sum()),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    main(**vars(cli.parse_args()))
