#!/bin/bash
#SBATCH --job-name=b601-joint-replay
#SBATCH --partition=gpu_v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --time=00:19:00
#SBATCH --output=joint-%j.log
set -eo pipefail
source "$HOME/.seu_nvme_env"
set -u
cd "$SLURM_SUBMIT_DIR"
umask 077
runs="$HOME/work/force-vla/runs"
hist="$runs/pi0-b601-history-learning-20261201"
export PYTHONPATH="$hist/source/src:$hist:$runs/pi0-b601-release-sampling-20261201:$runs/pi0-b601-no-tactile-20261201"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
exec "$runs/pi0-b601-tactile-20261127-7a21/runtime/bin/python" -u replay_joint_queue.py "$1"
