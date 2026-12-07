"""Read the stage-seven job ledger, fetch its small receipts, and leave full weights at their native path."""

import argparse
import csv
import io
import json
import subprocess
import tarfile
from datetime import datetime

from prepare import HERE, REMOTE


def remote(command, binary=False, host="cluster-login"):
    """Run a trusted, fixed project command over the configured cluster connection."""
    return subprocess.check_output(["ssh", "-o", "BatchMode=yes", host, command], text=not binary)


def settle():
    """Use scheduler-allocated GPU seconds for every submission, including failed attempts."""
    ids = remote(f"cd {REMOTE} && cat jobids.txt").split()
    if not ids or len(ids) != len(set(ids)) or not all(job.isdecimal() for job in ids):
        raise ValueError("The experiment job ledger is missing or invalid")
    fields = "JobIDRaw,Partition,NodeList,State,ElapsedRaw,Submit,Start,End,ExitCode,AllocTRES"
    raw = remote(f"sacct -X -n -P -j {','.join(ids)} --format={fields}")
    records = {}
    for r in csv.DictReader(raw.splitlines(), fieldnames=fields.split(","), delimiter="|"):
        if r["JobIDRaw"] not in ids:
            continue
        if r["State"].split()[0] not in {
            "COMPLETED",
            "FAILED",
            "CANCELLED",
            "TIMEOUT",
            "OUT_OF_MEMORY",
            "NODE_FAIL",
        }:
            raise ValueError(f"Job {r['JobIDRaw']} is {r['State']}")
        resources = dict(item.split("=", 1) for item in r["AllocTRES"].split(",") if item)
        cards = int(resources.get("gres/gpu", 0))
        assert cards in {0, 1}
        seconds = int(r["ElapsedRaw"])
        assert cards == 1 or seconds == 0
        start = r["Start"] if cards else r["End"]
        records[r["JobIDRaw"]] = {
            "partition": r["Partition"],
            "node": r["NodeList"],
            "state": r["State"],
            "exit": r["ExitCode"],
            "allocated_cards": cards,
            "allocated_gpu_seconds": cards * seconds,
            "queue_seconds": int(
                (datetime.fromisoformat(start) - datetime.fromisoformat(r["Submit"])).total_seconds()
            ),
            "start_cluster_time": r["Start"],
            "end_cluster_time": r["End"],
        }
    assert set(ids) == set(records)
    result = {
        "jobs": records,
        "allocated_gpu_seconds": sum(j["allocated_gpu_seconds"] for j in records.values()),
        "queue_seconds": sum(j["queue_seconds"] for j in records.values()),
    }
    (HERE / "accounting.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def fetch(training_only=False):
    """Verify the native balanced checkpoint on the cluster CPU and collect forecasts and counters."""
    python = "$HOME/work/force-vla/runs/pi0-b601-tactile-20261127-7a21/runtime/bin/python"
    command = f'cd {REMOTE} && "{python}" checkpoint.py balanced/checkpoints/001000 checkpoint.json'
    remote(command, host="fat01")
    files = (
        "balanced/diagnostics/initial.json balanced/diagnostics/final.json "
        "balanced/diagnostics/training_from_500.jsonl checkpoint.json"
    )
    if not training_only:
        files += " predictions_matched"
    data = remote(f"cd {REMOTE} && tar -czf - {files}", binary=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as bundle:
        for member in bundle:
            path = (HERE / member.name).resolve()
            if not path.is_relative_to(HERE) or not (member.isfile() or member.isdir()):
                raise ValueError(f"Unexpected archive entry {member.name}")
            if member.isfile():
                path.parent.mkdir(parents=True, exist_ok=True)
                temp = path.with_suffix(path.suffix + ".partial")
                temp.write_bytes(bundle.extractfile(member).read())
                temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--training-only", action="store_true")
    args = parser.parse_args()
    if args.training_only:
        fetch(training_only=True)
    else:
        billed = settle()
        print(json.dumps(billed))
        if args.fetch:
            assert any(
                job["state"] == "COMPLETED" and job["exit"] == "0:0" for job in billed["jobs"].values()
            )
            fetch()
