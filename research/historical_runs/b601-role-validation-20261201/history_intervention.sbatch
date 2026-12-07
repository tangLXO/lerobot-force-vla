#!/bin/bash
#SBATCH --job-name=b601-hist-release
#SBATCH --partition=gpu_v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --time=00:12:00
#SBATCH --output=history-intervention-%j.log
set -eo pipefail
source "$HOME/.seu_nvme_env"
set -u
umask 077
cd "$SLURM_SUBMIT_DIR"
runs="$HOME/work/force-vla/runs"
hist="$runs/pi0-b601-history-learning-20261201"
concat="$runs/pi0-b601-history-concat-20261201"
prior="$runs/pi0-b601-tactile-20261127-7a21"
export PYTHONPATH="$concat:$hist/source/src:$hist:$runs/pi0-b601-release-sampling-20261201"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
exec "$prior/runtime/bin/python" -u history_intervention.py
