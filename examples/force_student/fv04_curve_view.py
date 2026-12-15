"""Package the seven selected synthetic FV04 histories for offline inspection."""

import argparse
import json
from pathlib import Path

import pandas as pd


def pack(folder, out):
    frame = pd.read_csv(folder / "examples.csv")
    samples = pd.read_csv(folder / "samples.csv.gz")
    actions = pd.read_csv(folder / "actions.csv.gz")
    data = {}
    for r in frame.itertuples():
        s = samples[(samples.id == r.id) & (samples.arm == r.arm)]
        a = actions[(actions.id == r.id) & (actions.arm == r.arm)]
        if len(s) != 1200 or len(a) != 150 or r.arm in data.get(r.id, {}):
            raise ValueError("unexpected trace")
        data.setdefault(r.id, {})[r.arm] = {
            "goal": r.goal_N,
            "pass": r.window_pass,
            "complete": r.complete,
            "time": r.band_ms,
            "mae": r.observed_N,
            "contact": r.contact,
            "age": r.position_age_ms,
            "tau": r.servo_s * 1000,
            "on": r.trigger_ms if r.triggered else None,
            "valid": int(s.valid.sum()),
            "l": s.left.round(6).tolist(),
            "r": s.right.round(6).tolist(),
            "x": a.q_ms.round(4).tolist(),
            "q": a.q.round(5).tolist(),
            "w": a[a.active].write_ms.round(4).tolist(),
            "u": a[a.active].delta.round(6).tolist(),
            "p": a[a.active].proposal.round(6).tolist(),
            "ref": a[a.active].reference.round(5).tolist(),
        }
    if len(data) != 7 or any(len(arms) != 8 for arms in data.values()):
        raise ValueError("missing arm")
    doc = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
    out.write_text(doc.replace("/*DATA*/null", payload), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    pack(**vars(cli.parse_args()))
