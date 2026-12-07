#!/bin/bash
# Run after the researcher grants a budget for this stage.
# Each submission reserves at most 15 of the minutes assigned to this experiment.
set -euo pipefail
cd "$(dirname "$0")"
minutes=${1:?maximum total GPU minutes allocated to this experiment}
kind=${2:-closure}
case "$kind" in closure|inference|parent) ;; *) exit 2 ;; esac
[[ $minutes =~ ^[1-9][0-9]*$ && $minutes -le 60 ]]
exec 9>allocation.lock
flock -n 9
touch jobids.txt
spent=0
while read -r job; do
    [[ $job =~ ^[0-9]+$ ]]
    row=$(sacct -X -n -P -j "$job" --format=JobIDRaw,State,ElapsedRaw | awk -F '|' -v j="$job" '$1==j {print $2, $3}')
    read -r state elapsed <<< "$row"
    case "$state" in
        FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL) ;;
        COMPLETED) [[ "$kind" == parent && ! -s predictions_matched/parent/receipt.json ]] || exit 2 ;;
        *) echo "Prior job $job has state $state; no duplicate submission" >&2; exit 2 ;;
    esac
    [[ $elapsed =~ ^[0-9]+$ ]]
    spent=$((spent + elapsed))
done < jobids.txt
remaining_minutes=$(((60*minutes - spent) / 60))
(( remaining_minutes > 0 ))
limit=$((remaining_minutes < 15 ? remaining_minutes : 15))
if [[ "$kind" == parent ]]; then
    limit=$((limit < 10 ? limit : 10))
    reply=$(sbatch --parsable --job-name=b601-s7-parent --time="$limit" inference.sbatch parent)
else
    reply=$(sbatch --parsable --time="$limit" "$kind.sbatch")
fi
id=$(tail -n1 <<< "$reply" | cut -d';' -f1)
[[ $id =~ ^[0-9]+$ ]]
echo "$id" >> jobids.txt
echo "$id"
