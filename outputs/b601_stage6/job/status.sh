#!/bin/bash
set -euo pipefail
cd "$HOME/work/force-vla/runs/b601-stage6-20261202"
while read -r id task minutes; do
    echo "$task limit=$minutes"
    sacct -X -n -P -j "$id" --format=JobID,Partition,State,ElapsedRaw,Submit,Start,End,NodeList,ExitCode
    if [[ -f job/slurm-$id.log ]]; then
        tail -c 700 "job/slurm-$id.log" | tr '\r' '\n' | tail -3
    fi
done < job/jobids.tsv
find multinoise -name receipt.json -print

