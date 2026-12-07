#!/bin/bash
#SBATCH --job-name=b601-arm-seen
#SBATCH --partition=normal_test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=00:12:00
#SBATCH --output=infer-%j.log
set -eo pipefail
umask 077
source "$HOME/.seu_nvme_env"
set -u
cd "$SLURM_SUBMIT_DIR"
runs="$HOME/work/force-vla/runs"
hist="$runs/pi0-b601-history-learning-20261201"
prior="$runs/pi0-b601-tactile-20261127-7a21"
export PYTHONPATH="$hist/source/src:$runs/pi0-b601-release-sampling-20261201:$hist"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
exec "$prior/runtime/bin/python" -u infer.py
