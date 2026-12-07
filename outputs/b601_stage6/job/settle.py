"""Record completed Slurm allocations from their job IDs, including queued and failed runs."""
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
REMOTE = "work/force-vla/runs/b601-stage6-20261202"


def ssh(command):
    return subprocess.check_output(["ssh", "-o", "BatchMode=yes", "cluster-login", command], text=True)


def main():
    raw = ssh(f"cat ~/{REMOTE}/job/jobids.tsv")
    jobs = {job: (name, int(limit)) for job, name, limit in csv.reader(raw.splitlines(), delimiter="\t")}
    if not jobs or not all(job.isdecimal() for job in jobs):
        raise ValueError("Invalid stage job list")
    fields = "JobID,Partition,NodeList,State,ElapsedRaw,Submit,Eligible,Start,End,ExitCode,AllocTRES"
    receipt = ssh(f"sacct -X -n -P -j {','.join(jobs)} --format={fields}")
    rows = []
    for item in csv.DictReader(receipt.strip().splitlines(), fieldnames=fields.split(","), delimiter="|"):
        identifier = item["JobID"]
        if identifier not in jobs:
            continue
        if item["State"] in {"PENDING", "RUNNING", "COMPLETING"} or item["End"] == "Unknown":
            raise RuntimeError(f"{identifier} not settled")
        resources = dict(entry.split("=", 1) for entry in item["AllocTRES"].split(",") if entry)
        pending_withdrawal = (item["State"].startswith("CANCELLED") and not resources
                              and item["Start"] in {"Unknown", "None", ""} and int(item["ElapsedRaw"]) == 0)
        if pending_withdrawal:
            count = 0
            queue_end = item["End"]
        else:
            count = int(resources["gres/gpu"])
            queue_end = item["Start"]
        queue = (datetime.fromisoformat(queue_end) - datetime.fromisoformat(item["Submit"])).total_seconds()
        rows.append(dict(job=identifier, purpose=jobs[identifier][0], partition=item["Partition"],
                         node=item["NodeList"], state=item["State"], exit_code=item["ExitCode"],
                         allocated_gpus=int(count), wall_seconds=int(item["ElapsedRaw"]), queue_seconds=int(queue),
                         start=item["Start"], end=item["End"], request_limit_minutes=jobs[identifier][1]))
    if set(jobs) != {r["job"] for r in rows} or len(jobs) != len(rows):
        raise ValueError("Incomplete accounting")
    total = sum(r["wall_seconds"] * r["allocated_gpus"] for r in rows)
    assert total <= 3600
    result = dict(cap_gpu_seconds=3600, used_gpu_seconds=total, queue_seconds=sum(r["queue_seconds"] for r in rows),
                  remaining_gpu_seconds=3600-total, jobs=rows)
    (ROOT / "slurm.psv").write_text(fields.replace(",", "|") + "\n" + receipt, encoding="utf-8")
    (ROOT / "jobids.tsv").write_text(raw, encoding="utf-8")
    (ROOT / "budget_actual.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
