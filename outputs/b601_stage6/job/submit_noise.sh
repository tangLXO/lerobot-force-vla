#!/bin/bash
# All allocations, including failed/retried work, share one 60 GPU-minute ledger.
set -euo pipefail
cd "$HOME/work/force-vla/runs/b601-stage6-20261202"
stage=${1:?stage}
minutes=${2:?allocation limit in minutes}
[[ "$minutes" =~ ^[1-9][0-9]*$ ]]
[[ "$stage" == extend_noise && "$minutes" == 6 ]]
exec 97>job/submit.lock
flock -n 97 || exit 1
touch job/jobids.tsv
spent=0
while read -r id task requested; do
    [[ "$id" =~ ^[0-9]+$ ]]
    row=$(sacct -X -n -P -j "$id" --format=JobIDRaw,State,ElapsedRaw | awk -F'|' -v j="$id" '$1==j {print $2, $3}')
    read -r state elapsed <<< "$row"
    case "$state" in COMPLETED|FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL) ;; *) echo "Prior allocation $id still unsettled: $row"; exit 1;; esac
    [[ "$elapsed" =~ ^[0-9]+$ ]]
    spent=$((spent+elapsed))
done < job/jobids.tsv
if ((spent+60*minutes>3600)); then echo "Would exceed 3600 seconds"; exit 1; fi
read -r first_noise_seconds < <(sacct -X -n -P -j 1896635 --format=JobIDRaw,ElapsedRaw | awk -F"|" '$1==1896635 {print $2}')
((first_noise_seconds + 60*minutes <= 600))
reply=$(sbatch --parsable --time="$minutes" --job-name="s6-$stage" job/noise.sbatch "$stage")
echo "$reply"
id=$(printf '%s\n' "$reply" | tail -1 | cut -d';' -f1)
[[ "$id" =~ ^[0-9]+$ ]]
printf '%s\t%s\t%s\n' "$id" "$stage" "$minutes" >> job/jobids.tsv

