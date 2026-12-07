#!/bin/bash
#SBATCH --job-name=b601-arm-fit
#SBATCH --partition=gpuB
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=arm-%j.log
set -eo pipefail
source "$HOME/.seu_nvme_env"
set -u
umask 077
cd "$SLURM_SUBMIT_DIR"
runs="$HOME/work/force-vla/runs"
prior="$runs/pi0-b601-tactile-20261127-7a21"
export PYTHONPATH="$runs/pi0-b601-history-learning-20261201/source/src:$runs/pi0-b601-release-sampling-20261201"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
model="$prior/runtime/bin/python"
run() {
    local name="$1"
    shift
    if [[ ! -f "$name/complete.json" ]]; then
        local restore=()
        if [[ -f "$name/receipt.json" && -f "$name/weights.safetensors" ]]; then
            restore=(--restore)
        fi
        "$model" -u train_b601_arm_plan.py --selection selection.json --output "$name" "${restore[@]}" "$@"
    fi
}
run single_projection_abs --single --scope projections --updates 192
run single_expert_abs --single --scope expert --updates 192
run single_expert_rel --single --scope expert --updates 192 --relative
run all_expert_abs --scope expert --updates 256 --async-origins origins.json
run all_expert_rel --scope expert --updates 256 --relative --async-origins origins.json
run frozen --scope frozen --updates 0 --async-origins origins.json
