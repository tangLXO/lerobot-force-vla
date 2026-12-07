"""Inspect recorded actions, timing and reward. Read-only on input runs."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
RUN = next((ROOT / "hardware_resume_20261109_cuda_ee955b61").glob("*/run"))
TEACHER = ROOT.parent / "force_teacher_tuning"
IP = [TEACHER / uid / "run" for uid in ("8ce87919219949629fecb832db45b555", "19f3b239389d43bfa671bce6e2aaca83")]
OLD = [TEACHER / uid / "run" for uid in (
    "fee05055e43b4c59a5446a8b2385fc84", "ec5ad5a5e4934fef8e0980716d9454d5",
    "66ce5b40aea443b0974d2b4cf9160705",
)]


def verified(path, *, require_complete=True):
    manifest = json.loads((path.parent / "manifest.json").read_bytes())
    expected = manifest["files"][path.name]
    assert manifest["complete"] or not require_complete
    sha = hashlib.sha256()
    n = size = 0
    with path.open("rb") as stream:
        for line in stream:
            sha.update(line)
            size += len(line)
            n += 1
            row = json.loads(line)
            assert row["run_uid"] == manifest["run_uid"]
            yield row
    assert (sha.hexdigest(), n, size) == (expected["sha256"], expected["rows"], expected["size_bytes"])


def timing(t, force, target):
    error = force - target
    inside = np.abs(error) <= .1
    index = np.flatnonzero(inside)
    ends = np.flatnonzero(inside & ~np.r_[inside[1:], False])
    starts = np.flatnonzero(inside & ~np.r_[False, inside[:-1]])
    stable = [i for i, j in zip(starts, ends, strict=True) if t[j] - t[i] >= .5]
    return {"entry": float(t[index[0]]) if len(index) else None,
            "dwell": float(t[stable[0]]) if stable else None,
            "runs_in_band": len(starts)}


def group(rows):
    t = (np.array([r["decision_anchor_ns"] for r in rows]) - rows[0]["decision_anchor_ns"]) * 1e-9
    target = rows[0]["force_target_effective_N"]
    force = np.array([r["force_mean_N"] for r in rows])
    u = np.array([r["u_label_deg_s"] for r in rows])
    pred = np.array([r["u_raw_deg_s"] for r in rows])
    q = np.array([r["q_measured_deg"] for r in rows])
    lead = np.array([r["q_prev_sent_deg"] for r in rows]) - q
    left = np.array([r["force_left_N"] for r in rows])
    right = np.array([r["force_right_N"] for r in rows])
    error = force - target
    report = {**timing(t, force, target), "duration": float(t[-1]), "n": len(t)}
    for name, sel in {
        "near": (np.abs(error) <= .25),
        "after_entry_6s": (t >= (report["entry"] or 0)) & (t < (report["entry"] or 0) + 6),
        "tail5": (t >= t[-1] - 5),
    }.items():
        if not np.any(sel):
            continue
        n = sel.sum()
        r = {
            "n": int(n), "force_mae": float(abs(error[sel]).mean()), "force_sd": float(force[sel].std()),
            "force_range": [float(force[sel].min()), float(force[sel].max())],
            "within_band": float((np.abs(error[sel]) <= .1).mean()),
            "mean_u": float(u[sel].mean()), "u_abs_p95": float(np.quantile(abs(u[sel]), .95)),
            "u_rms": float(np.sqrt(np.mean(u[sel] ** 2))),
            "u_max_abs": float(abs(u[sel]).max()),
            "u_sent_vs_requested_abs_max": float(abs(u[sel] - pred[sel]).max()),
            "clip_counts": dict(Counter(x for mask, row in zip(sel, rows, strict=True) if mask for x in row["clip_flags"])),
            "deadline_misses": sum(bool(row["deadline_miss"]) for mask, row in zip(sel, rows, strict=True) if mask),
            "nontrivial_action_reversals_per_s": float(((u[1:] * u[:-1] < 0) & (abs(u[1:]) > 1) & (abs(u[:-1]) > 1) & sel[1:] & sel[:-1]).sum() / (n * .02)),
            "position_force_corr": float(np.corrcoef(q[sel], force[sel])[0, 1]),
            "left_right_corr": float(np.corrcoef(left[sel], right[sel])[0, 1]),
            "u_force_100ms_corr": float(np.corrcoef(u[:-5][sel[:-5]], (force[5:] - force[:-5])[sel[:-5]])[0, 1]),
            "lead_force_100ms_corr": float(np.corrcoef(lead[:-5][sel[:-5]], (force[5:] - force[:-5])[sel[:-5]])[0, 1]),
        }
        terms = [v["terms"] for mask, row in zip(sel, rows, strict=True) if mask
                 for v in row.get("rl_reward", []) if v["target_n"] == target and v["reward"] is not None and not v["terminated"]]
        if terms:
            r["reward_terms_abs_mean"] = {k: float(np.mean([abs(v[k]) for v in terms]))
                for k in ("band", "error", "late", "overshoot", "smoothness", "hold")}
        report[name] = r
    exits = np.flatnonzero((abs(error[1:]) > .1) & (abs(error[:-1]) <= .1)) + 1
    report["band_exits"] = [
        {"t": float(t[i]), "force": float(force[i]), "u": float(u[i]), "lead": float(lead[i]),
         "preceding_100ms_mean_u": float(np.mean(u[max(0, i - 5):i]))}
        for i in exits[:24]
    ]
    return report


def main():
    reports = {}
    for path in [RUN, *IP]:
        segments = []
        last = None
        for r in verified(path / "stream/control.jsonl"):
            if r["phase"] != "FORCE_TRACK" or r["send_status"] != "submitted" or not r["force_valid"]:
                continue
            meta = r.get("rl", {})
            if path == RUN and meta.get("model") != "sac:25600":
                continue
            key = (r["force_target_effective_N"], meta.get("evaluation_index"))
            if key != last:
                segments.append([])
                last = key
            segments[-1].append(r)
        output = []
        for i, rows in enumerate(segments):
            if len(rows) < 30:
                continue
            a = segments[i - 1][0]["force_target_effective_N"] if i else None
            b = rows[0]["force_target_effective_N"]
            output.append({"previous_target": a, "target": b, **group(rows)})
        reports[str(path)] = output
        print(path, [(x["previous_target"], x["target"], round(x["duration"], 1)) for x in output], flush=True)
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list):
            return [clean(v) for v in x]
        return None if isinstance(x, float) and not np.isfinite(x) else x
    (OUT / "trace_audit.json").write_text(json.dumps(clean(reports), indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()

