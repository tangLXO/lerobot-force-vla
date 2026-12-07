#!/bin/bash
#SBATCH --job-name=s6-noise-extend
#SBATCH --partition=gpuB
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
#SBATCH --output=job/slurm-%j.log
set -eo pipefail
source "$HOME/.seu_nvme_env"
set -u
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$HOME/work/force-vla/runs/b601-stage5-native-20261202/training-source/src"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
sha256sum --check job/extend_noise.inputs
nvidia-smi -L
"$HOME/work/force-vla/runs/pi0-b601-tactile-20261127-7a21/runtime/bin/python" -u multinoise/check_extension.py
