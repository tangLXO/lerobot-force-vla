#!/bin/bash
#SBATCH --job-name=b601-mode-origins
#SBATCH --partition=normal_test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:28:00
#SBATCH --output=infer-%j.log
set -eo pipefail
source "$HOME/.seu_nvme_env"
set -u
umask 077
cd "$SLURM_SUBMIT_DIR"
prior="$HOME/work/force-vla/runs/pi0-b601-tactile-20261127-7a21"
export PYTHONPATH="$prior/source/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv
exec "$prior/runtime/bin/python" -u infer.py
