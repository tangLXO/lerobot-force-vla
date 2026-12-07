"""Independent prediction arithmetic and paired baseline comparison after completion."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    report = json.loads((ROOT / "report.json").read_text())
    protocol = json.loads((ROOT / "protocol.json").read_text())
    assert report["complete"] and len(report["results"]) == 216
    manifest = json.loads((PROJECT / "outputs/teleop_contract_20261115/prepared_final/manifest.json").read_text())
    rows = {}
    for item in manifest["episodes"]:
        if item["episode_uid"] not in rows:
            rows[item["episode_uid"]] = [json.loads(s) for s in Path(item["source"]).read_text().splitlines()]
    for r in report["results"]:
        ck = ROOT / r["checkpoint"]
        predictions = ck.with_name(ck.stem + "_predictions.npz")
        assert sha(ck) == r["sha256"] and sha(predictions) == r["prediction_sha256"]
        with np.load(predictions, allow_pickle=False) as archive:
            pred, uids, indices = (archive[k] for k in ("prediction", "episode_uid", "row_index"))
        errors, align_errors, wrong = [], [], 0
        for value, uid, index in zip(pred, uids, indices, strict=True):
            row = rows[str(uid)][int(index)]
            assert uid in r["held"] and uid not in r["train_episodes"]
            if r["output"] == "reference_velocity":
                candidate = row["q_prev_sent_deg"] + row["close_sign"] * value * row["dt_control_s"]
            else:
                candidate = row["q_measured_deg"] + row["close_sign"] * value
            error = abs(candidate - row["q_sent_deg"])
            errors.append(error)
            if row.get("delta_contact_deg", 0) != 0:
                align_errors.append(error)
                wrong += row["close_sign"] * (candidate-row["q_prev_sent_deg"]) > 0
        assert abs(np.mean(errors)-r["metrics"]["all"]["mae_deg"]) < 1e-10
        assert abs(np.mean(align_errors)-r["metrics"]["alignment_exact"]["mae_deg"]) < 1e-10
        assert wrong == round(r["metrics"]["alignment_exact"]["closing_fraction"] * len(align_errors))
    for path, identity in protocol["evidence"].items():
        path = Path(path)
        assert sha(path) == identity["sha256"] and path.stat().st_mtime_ns == identity["mtime_ns"]
    summaries = json.loads((ROOT / "summary.json").read_text())
    comparisons = []
    for item in summaries:
        base = next(x for x in summaries if x["hidden"] == 128 and x["layers"] == 1
                    and x["history"] == 20 and x["output"] == item["output"])
        records = [r for r in report["results"] if (r["hidden"],r["layers"],r["history"],r["output"])
                   == (item["hidden"],item["layers"],item["history"],item["output"])]
        paired = []
        for r in records:
            b = next(b for b in report["results"] if b["hidden"]==128 and b["layers"]==1 and b["history"]==20
                     and b["output"]==r["output"] and b["seed"]==r["seed"] and b["split"]==r["split"])
            paired.append({"split":r["split"],"seed":r["seed"],
                           "contact_change_deg":r["metrics"]["contact"]["mae_deg"]-b["metrics"]["contact"]["mae_deg"],
                           "alignment_change_deg":r["metrics"]["alignment_exact"]["mae_deg"]-b["metrics"]["alignment_exact"]["mae_deg"]})
        comparisons.append({**item,"paired":paired,
            "contact_reduction_pct":100*(base["contact"]-item["contact"])/base["contact"],
            "alignment_reduction_pct":100*(base["alignment_exact"]-item["alignment_exact"])/base["alignment_exact"],
            "contact_improved_pairs":sum(p["contact_change_deg"]<0 for p in paired),
            "alignment_improved_pairs":sum(p["alignment_change_deg"]<0 for p in paired)})
    (ROOT / "paired_comparisons.json").write_text(json.dumps(comparisons,indent=2),encoding="utf-8")
    audit = {"complete":True,"model_and_prediction_hashes_verified":216,"independent_metrics_verified":216,
             "sources_unchanged":True,"max_cpu_gpu_target_difference_deg":max(r["cpu_gpu_max_target_difference_deg"] for r in report["results"])}
    (ROOT / "final_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    for output in ("reference_velocity","measured_offset"):
        group = [r for r in comparisons if r["output"]==output]
        for label,metric in (("contact_best","contact"),("alignment_best","alignment_exact"),("overall_best","all")):
            best = min(group,key=lambda r:r[metric])
            print(output,label,{k:best[k] for k in ('hidden','layers','history','all','contact','alignment_exact','wrong_close','contact_improved_pairs','alignment_improved_pairs','cpu_p95_ms_median')})


if __name__ == "__main__":
    main()
