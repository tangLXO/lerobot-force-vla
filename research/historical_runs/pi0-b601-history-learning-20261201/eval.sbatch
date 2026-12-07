#!/bin/bash
#SBATCH --job-name=b601-history-exam
#SBATCH --partition=normal_test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:28:00
#SBATCH --output=eval-%j.log
set -eo pipefail
source "$HOME/.seu_nvme_env"
set -u
umask 077
cd "$SLURM_SUBMIT_DIR"
project="$HOME/work/force-vla"
prior="$project/runs/pi0-b601-tactile-20261127-7a21"
export PYTHONPATH="$PWD/source/src:$project/runs/pi0-b601-release-sampling-20261201"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv
exec "$prior/runtime/bin/python" -u evaluate_history.py "$@"
