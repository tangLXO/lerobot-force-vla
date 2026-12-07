#!/bin/bash
#SBATCH --job-name=b601-joint-rpc
#SBATCH --partition=gpuB
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
#SBATCH --output=rpc-%j.log
set -eo pipefail
umask 077
source "$HOME/.seu_nvme_env"
set -u
cd "$SLURM_SUBMIT_DIR"
runs="$HOME/work/force-vla/runs"
prior="$runs/pi0-b601-tactile-20261127-7a21"
hist="$runs/pi0-b601-history-learning-20261201"
intent="$runs/b601-intent-heads-20261201"
export PYTHONPATH="$PWD:$intent:$hist/source/src:$runs/pi0-b601-release-sampling-20261201:$hist:$runs/pi0-b601-history-concat-20261201:$runs/b601-algorithm-stage3-arm"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
exec "$prior/runtime/bin/python" -u -c '
import os,runpy
from pathlib import Path
import lerobot.policies.pi0 as pi0
pi0.__path__.append(str(Path.home()/"work/force-vla/runs/b601-intent-heads-20261201"))
runpy.run_path("b601_joint_rpc.py",run_name="__main__")
'
