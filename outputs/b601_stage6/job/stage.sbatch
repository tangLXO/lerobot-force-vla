#!/bin/bash
#SBATCH --job-name=b601-stage6
#SBATCH --partition=gpuB
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --no-requeue
#SBATCH --output=job/slurm-%j.log
set -eo pipefail
source "$HOME/.seu_nvme_env"
set -u
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/source/src"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1
export STAGE6_PYTHON="$HOME/work/force-vla/runs/pi0-b601-tactile-20261127-7a21/runtime/bin/python"
nvidia-smi -L
nvidia-smi -L | grep -qi H100
case "$1" in
    multinoise)
        sha256sum --check job/multinoise.inputs
        "$STAGE6_PYTHON" multinoise/probe.py
        ;;
    overfit)
        sha256sum --check job/train.inputs
        bash train/run.sh single
        bash train/run.sh six
        ;;
    extend)
        sha256sum --check job/train.inputs
        bash train/run.sh extend
        ;;
    *) exit 2 ;;
esac

