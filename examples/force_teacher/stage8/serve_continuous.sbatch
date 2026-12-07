#!/bin/bash
#SBATCH --job-name=b601-s8-cont
#SBATCH --partition=gpuB
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:06:00
#SBATCH --no-requeue
#SBATCH --output=continuous-%j.log
set -eo pipefail
umask 077
source "$HOME/.seu_nvme_env"
set -u
cd "$SLURM_SUBMIT_DIR"
runs="$HOME/work/force-vla/runs"
pair="$runs/b601-stage5-paired500-20261202"
native="$runs/b601-stage5-native-20261202"
export PYTHONPATH="$pair/inference:$native/training-source/src"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
exec "$runs/pi0-b601-tactile-20261127-7a21/runtime/bin/python" -u "$runs/b601-stage7-engineering-deployment/brain_service.py" \
  --backend native_a6 --steps 10 --checkpoint "$pair/training/A6/checkpoints/000500/pretrained_model" \
  --protocol "$pair/protocol.json" --ready "ready-$SLURM_JOB_ID.json" --max-seconds 270
