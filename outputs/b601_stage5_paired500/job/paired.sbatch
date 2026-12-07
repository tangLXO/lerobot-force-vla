#!/bin/bash
#SBATCH --job-name=b601-native-pair
#SBATCH --partition=gpuB
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=job/slurm-%j.log
set -eo pipefail
source "$HOME/.seu_nvme_env"
set -u
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/source/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
py="$HOME/work/force-vla/runs/pi0-b601-tactile-20261127-7a21/runtime/bin/python"
export PY="$py"
export PAIRED_PYTHON="$py"
mkdir -p job/receipts job/logs predictions
exec 98>job/run.lock
flock -n 98 || { echo "Another allocation owns the paired run"; exit 1; }
nvidia-smi -L | tee "job/devices-$SLURM_JOB_ID.txt"
grep -qi H100 "job/devices-$SLURM_JOB_ID.txt"
sha256sum --check job/inputs.sha256
date -Iseconds > "job/start-$SLURM_JOB_ID"
stage() {
    local tag="$1"
    shift
    local donefile="job/receipts/$tag.done"
    if [[ -s "$donefile" ]]; then
        echo "Completed in an earlier allocation: $tag"
        return
    fi
    echo "BEGIN $tag $(date -Iseconds)"
    local begin=$(date +%s)
    "$@" 2>&1 | tee "job/logs/$tag-$SLURM_JOB_ID.log"
    local end=$(date +%s)
    printf '%s %s %s %s\n' "$SLURM_JOB_ID" "$begin" "$end" "$((end-begin))" > "$donefile.tmp"
    mv "$donefile.tmp" "$donefile"
    echo "END $tag $((end-begin)) seconds"
}
evaluate() {
    local arm="$1" update="$2" padded
    printf -v padded '%06d' "$update"
    "$py" inference/export_predictions.py --checkpoint "training/$arm/checkpoints/$padded/pretrained_model" \
       --protocol protocol.json --arm "$arm" --update "$update" --output "predictions/$arm/step_$padded" --batch-size 4
}
for arm in A6 A7; do
    stage "${arm}_050" bash train/train_arm.sh "$arm" smoke
done
for arm in A6 A7; do
    stage "${arm}_300" bash train/train_arm.sh "$arm" trial300
    stage "${arm}_eval300" evaluate "$arm" 300
done
for arm in A6 A7; do
    stage "${arm}_500" bash train/train_arm.sh "$arm" finish500
    stage "${arm}_eval500" evaluate "$arm" 500
done
date -Iseconds > "job/end-$SLURM_JOB_ID"

