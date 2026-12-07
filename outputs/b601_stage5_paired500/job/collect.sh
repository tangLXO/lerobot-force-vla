#!/bin/bash
set -euo pipefail
cd "$HOME/work/force-vla/runs/b601-stage5-paired500-20261202"
ids=$(paste -sd, job/jobids.txt)
sacct -X -n -P -j "$ids" --format=JobID,Partition,NodeList,State,ElapsedRaw,Submit,Eligible,Start,End,ExitCode > job/slurm.psv
# Only diagnostic records travel to the workstation. Training checkpoints stay on SEU.
files=$(mktemp)
trap 'rm -f "$files"' EXIT
for entry in protocol.json A6_TRAIN_CONFIG.json A7_TRAIN_CONFIG.json training_sources.json paired_native.patch job/slurm.psv job/inputs.sha256 job/jobids.txt; do
    test ! -f "$entry" || echo "$entry" >> "$files"
done
for path in training/A6/paired_receipts training/A7/paired_receipts predictions job/receipts job/logs; do
    test ! -d "$path" || find "$path" -type f >> "$files"
done
find job -maxdepth 1 \( -name 'slurm-*.log' -o -name 'devices-*.txt' \) -type f >> "$files"
find training -maxdepth 2 -type f -name 'teacher_steps_*.jsonl' >> "$files"
tar -czf diagnostic-bundle.tmp -T "$files"
mv diagnostic-bundle.tmp diagnostic-bundle.tar.gz
sha256sum diagnostic-bundle.tar.gz > diagnostic-bundle.sha256

