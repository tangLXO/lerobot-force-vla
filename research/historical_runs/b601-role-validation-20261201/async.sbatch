#!/bin/bash
#SBATCH --job-name=b601-async-refills
#SBATCH --partition=gpu_v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH --output=async-%j.log
set -eo pipefail
source "$HOME/.seu_nvme_env"
set -u
umask 077
cd "$SLURM_SUBMIT_DIR"
runs="$HOME/work/force-vla/runs"
prior="$runs/pi0-b601-tactile-20261127-7a21"
export PYTHONPATH="$prior/source/src:$runs/pi0-b601-release-sampling-20261201"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
exec "$prior/runtime/bin/python" -u async_infer.py "$@"
