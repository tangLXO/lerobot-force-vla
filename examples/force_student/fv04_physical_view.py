"""Assemble a local offline reader for receipt-backed stationary runs, without actuating devices."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from lerobot.force_student.fv04_online import successful_write

ROLES = ("fixed", "adaptive", "MLP-Summary", "MLP-History")
STREAMS = ("manifest.json", "raw_force.jsonl", "control.jsonl")


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Changed evidence at {path}")
    return data


def time_ms(ns, origin):
    return None if ns is None else round((ns - origin) / 1_000_000, 4)


def coordinates(row, origin):
    t = successful_write(row)
    if t is None:
        return None
    # The scorer anchors takeover on the aggregate send end, after the individual write.
    return [time_ms(row["send_end_ns"], origin), round(row["q_sent_deg"], 6), time_ms(t, origin)]


def read_curves(streams, origin, uid):
    """Return native samples, measured angles and submitted references, each on its own clock."""
    f = []
    a = []
    w = []
    for raw in map(json.loads, streams["raw_force.jsonl"].splitlines()):
        if raw["run_uid"] != uid:
            raise ValueError("Unrelated force source")
        t = time_ms(raw["timestamp_ns"], origin)
        if not -10 <= t <= 3000 or not raw["is_valid"]:
            continue
        pair = raw["values"]
        f.append([t, round(pair["left.normal_force"], 9), round(pair["right.normal_force"], 9)])
    for row in map(json.loads, streams["control.jsonl"].splitlines()):
        if row["run_uid"] != uid:
            raise ValueError("Unrelated feedback source")
        t = time_ms(row.get("joint_receive_timestamp_ns"), origin)
        angle = row.get("q_measured_deg")
        if (
            angle is not None
            and t is not None
            and -25 <= t <= 3000
            and row.get("feedback_valid")
            and (not a or a[-1][0] != t)
        ):
            a.append([t, round(angle, 6)])
        if row.get("feedback_stage") == "force_feedback":
            coords = coordinates(row, origin)
            if coords is not None:
                w.append(coords)
    for seq in (f, a, w):
        if not seq or any(x[0] >= y[0] for x, y in zip(seq, seq[1:], strict=False)):
            raise ValueError("Empty or unordered stream")
    return f, a, w


def artifact(root, row, folder, *, demo):
    name = row["station"]
    if demo and name != "D20" and (row["outcome"] != "complete" or not row["opening"]):
        raise ValueError("No measureable trace for this row")
    ctl_path = root / folder / name / "physical-01"
    receipt = row["source" if demo else "receipt"]
    receipt_data = json.loads(checked(ctl_path / "execution.json", receipt))
    signatures = receipt_data["stream_sha256"]
    score = receipt_data["score"]
    primary = score["primary"]
    origin = primary["start_ns"]
    slot = row["instance" if demo else "slot"]
    group = "teacher" if demo else row["group"]
    pass_force = row["passed"] == "True"
    accepted = int(row["submitted" if demo else "accepted"])
    settings = receipt_data["controller"]
    if (
        receipt_data["physical"] is not True
        or settings["slot"] != slot
        or score["window"]["target_n"] != float(row["target_N"])
        or score["window"]["band_n"] != 0.25
        or score["window"]["duration_ns"] != 3_000_000_000
        or settings["method"] != ("fixed" if demo else group)
        or receipt_data["force_pass"] != pass_force
        or accepted != score["accepted"]
        or abs(primary["in_band"] - float(row["band"])) > 1e-9
        or (not demo and any(signatures[k] != row[k] for k in STREAMS))
    ):
        raise ValueError(f"Mismatched source for {name}")
    streams = {k: checked(ctl_path / "trace" / k, signatures[k]) for k in STREAMS}
    if json.loads(streams["manifest.json"])["run_uid"] != row["run_uid"]:
        raise ValueError("Incorrect manifest")
    f, a, w = read_curves(streams, origin, row["run_uid"])
    if len(w) != accepted or time_ms(score["first_submit_ns"], origin) != w[0][0]:
        raise ValueError(f"Submission time or count mismatch for {name}")
    score_cut = None
    if name == "D20":
        low = [
            r
            for r in map(json.loads, streams["raw_force.jsonl"].splitlines())
            if origin < r["timestamp_ns"] <= origin + 3_000_000_000
            and r["arrival_timestamp_ns"] <= origin + 3_000_000_000
            and r["is_valid"]
            and (r["values"]["left.normal_force"] + r["values"]["right.normal_force"]) / 2 < 0.1
        ]
        if len(low) != 1 or low[0]["sequence"] != 237 or pass_force or row["opening"]:
            raise ValueError("Changed event at D20")
        score_cut = time_ms(low[0]["arrival_timestamp_ns"], origin)
        if sum(i[0] >= score_cut for i in w) != 136:
            raise ValueError("Invalid submissions after the score cut")
    return {
        "id": name,
        "cut": score_cut,
        "object": slot,
        "group": group,
        "target": score["window"]["target_n"],
        "period": row["split"] if demo else int(row["cycle"]),
        "order": None if demo else int(row["ordinal"]),
        "passes": pass_force,
        "complete": receipt_data["window_pass"],
        "verified": bool(row["opening"]) if demo else row["opening_verified"] == "True",
        "band": primary["in_band"],
        "mae": primary["observed_mae_N"],
        "peak": [max(z[1] for z in f if z[0] > 0), max(z[2] for z in f if z[0] > 0)]
        if name == "D20"
        else [primary["peak_left_N"], primary["peak_right_N"]],
        "build": score["build_ms"],
        "start": w[0][0],
        "hash": receipt,
        "force": f,
        "angle": a,
        "sent": w,
    }


def v_folder(order):
    if order == 1:
        return "onsite-return-01"
    if order == 2:
        return "fixed-B"
    if 3 <= order <= 6:
        return "fixed-B-02"
    if 7 <= order <= 24:
        return "fixed-B-04"
    if 25 <= order <= 48:
        return "fixed-A-02"
    raise ValueError("Invalid visit")


def validate_series(rows):
    keys = [(r["slot"], int(float(r["target_N"])), int(r["cycle"]), r["group"]) for r in rows]
    if (
        len(rows) != 48
        or sorted(int(r["ordinal"]) for r in rows) != list(range(1, 49))
        or {r["station"] for r in rows} != {f"V{i:02}" for i in range(1, 49)}
        or len({r["run_uid"] for r in rows}) != 48
        or set(keys) != {(o, n, c, g) for o in "AB" for n in (2, 3) for c in (1, 2, 3) for g in ROLES}
    ):
        raise ValueError("Require the complete V series, including interruptions")


def read_csv(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def collect(root, table, teacher):
    records = read_csv(table)
    validate_series(records)
    runs = [
        artifact(root, r, Path("bottles") / v_folder(int(r["ordinal"])), demo=False)
        for r in sorted(records, key=lambda r: int(r["ordinal"]))
    ]
    if teacher:
        entries = read_csv(teacher)
        planned = {f"D{x:02}" for x in range(1, 25)}
        planned -= {"D21", "D22"}
        if (
            len(entries) != len(planned)
            or {r["station"] for r in entries} != planned
            or any(r["placement"] not in ("train-A", "train-B", "dev-A", "dev-B") for r in entries)
        ):
            raise ValueError("Incomplete D set")
        for r in entries:
            if r["placement"] != f"{r['split']}-{r['instance']}":
                raise ValueError("Incorrect D slot")
            series = (
                "teacher25"
                if r["placement"] == "train-A" and r["station"] != "D16"
                else "teacher25r"
                if r["placement"] == "train-A"
                else "teacher25b"
            )
            folder = Path(series) / r["placement"]
            if folder.as_posix() != r["directory"]:
                raise ValueError("Wrong D source")
            if r["station"] == "D14":
                path = root / folder / "D14/physical-01"
                d = json.loads(checked(path / "execution.json", r["source"]))
                if (
                    d["outcome"] != "not_started"
                    or d["rows"]
                    or r["outcome"] != d["outcome"]
                    or d["shutdown"]["owner_start_attempted"]
                    or checked(path / "trace/control.jsonl", d["stream_sha256"]["control.jsonl"])
                ):
                    raise ValueError("Expected no reference trajectory at D14")
                continue
            runs.append(artifact(root, r, folder, demo=True))
    if len({r["hash"] for r in runs}) != len(runs):
        raise ValueError("Duplicate input")
    return runs


def render(runs):
    """No external assets or action API. Prevent user strings from closing the JSON element."""
    payload = json.dumps(runs, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    safe = payload.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    return Path(__file__).with_suffix(".html").read_text(encoding="utf8").replace("__FIELD_RUNS__", safe)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--table", required=True, type=Path)
    p.add_argument("--teacher", type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    runs = collect(a.root, a.table, a.teacher)
    html = render(runs)
    with a.out.open("x", encoding="utf-8", newline="\n") as out:
        out.write(html)
    print(
        len(runs),
        "receipts",
        sum(len(r["force"]) for r in runs),
        "force points",
        sum(len(r["sent"]) for r in runs),
        "successful submissions",
    )


if __name__ == "__main__":
    main()
