#!/bin/bash
#SBATCH --job-name=b601-no-tactile
#SBATCH --partition=gpu_v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=run-%j.log
set -eo pipefail
source "$HOME/.seu_nvme_env"
set -u
umask 077
cd "$SLURM_SUBMIT_DIR"
project="$HOME/work/force-vla"
prior="$project/runs/pi0-b601-tactile-20261127-7a21"
export PYTHONPATH="$prior/source/src:$project/runs/pi0-b601-release-sampling-20261201"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv
case "$1" in
  train) exec "$prior/runtime/bin/python" -u train_no_tactile.py ;;
  eval)
    workers=0
    if (( SLURM_CPUS_PER_TASK >= 3 )); then workers=2; fi
    exec "$prior/runtime/bin/python" -u eval_no_tactile.py "$2" --batch 4 --workers "$workers"
    ;;
  *) exit 2 ;;
esac
