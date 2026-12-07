#!/bin/bash
# Submit one allocation at a time. Slurm rounds limits to minutes; round the remaining budget down.
set -euo pipefail
cd "$HOME/work/force-vla/runs/b601-stage5-paired500-20261202"
exec 97>job/submit.lock
flock -n 97 || exit 1
budget=2700
spent=0
while read -r id; do
    [[ "$id" =~ ^[0-9]+$ ]]
    row=$(sacct -X -n -P -j "$id" --format=JobIDRaw,State,ElapsedRaw | awk -F'|' -v j="$id" '$1==j {print $2, $3}')
    read -r state elapsed <<< "$row"
    case "$state" in COMPLETED|FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL) ;; *) echo "Unsettled job $id: $row" >&2; exit 1;; esac
    [[ "$elapsed" =~ ^[0-9]+$ ]]
    spent=$((spent+elapsed))
done < job/jobids.txt
remaining=$(((budget-spent)/60))
((remaining>0))
printf '%s previously allocated %s seconds; next limit %s minutes\n' "$(date -Iseconds)" "$spent" "$remaining" >> job/budget_submission.log
reply=$(sbatch --parsable --time="00:$remaining:00" job/paired.sbatch)
echo "$reply"
id=$(printf '%s\n' "$reply" | tail -1 | cut -d';' -f1)
[[ "$id" =~ ^[0-9]+$ ]]
echo "$id" >> job/jobids.txt

