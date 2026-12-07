#!/bin/bash
set -euo pipefail
cd "$HOME/work/force-vla/runs/b601-stage5-paired500-20261202"
for id in $(cat job/jobids.txt); do
    sacct -X -j "$id" -n -P --format=JobID,State,ElapsedRaw,Start,Submit,NodeList,ExitCode
done
if test -d job/receipts; then ls -1 job/receipts | tr '\n' ' '; echo; fi
latest=$(ls -t job/logs/*.log 2>/dev/null | head -1 || true)
if test -n "$latest"; then
    echo "Training or evaluation: $latest"
    tail -c 1100 "$latest" | tr '\r' '\n' | tail -5
fi
for arm in A6 A7; do
    trace=$(ls -t training/"$arm"/paired_receipts/steps_*.jsonl 2>/dev/null | head -1 || true)
    if test -n "$trace"; then
        echo -n "$arm last real update "
        tail -1 "$trace" | cut -c 1-180
    fi
done

