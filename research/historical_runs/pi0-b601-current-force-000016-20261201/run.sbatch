#!/bin/bash
#SBATCH --job-name=b601-force-probe
#SBATCH --partition=normal_test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:14:00
#SBATCH --output=slurm-%j.log
set -eo pipefail
source "$HOME/.seu_nvme_env"
set -u
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
prior="$HOME/work/force-vla/runs/pi0-b601-tactile-20261127-7a21"
cd "$SLURM_SUBMIT_DIR"
PYTHONPATH="$prior/source/src" "$prior/runtime/bin/python" -u probe.py
(cd "$prior/training-v2/checkpoints/000016/pretrained_model" && sha256sum -c "$HOME/work/force-vla/runs/pi0-b601-history-20261201/checkpoint.sha256") > "$SLURM_SUBMIT_DIR/checkpoint_verified.txt"
