#!/bin/bash
#SBATCH --job-name=b601-stage5-a67
#SBATCH --partition=miggpuB
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:16:00
#SBATCH --output=zero-%j.log
set -eo pipefail
source "$HOME/.seu_nvme_env"
set -u
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/source/src"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
py="$HOME/work/force-vla/runs/pi0-b601-tactile-20261127-7a21/runtime/bin/python"
result_dir="gpu-$SLURM_JOB_ID"
mkdir "$result_dir"
nvidia-smi -L > "$result_dir/devices.txt"
cat "$result_dir/devices.txt"
test -s data/windows.csv && test -s READY
sha256sum --check inputs.sha256
for group in A6 A7; do
    "$py" stage5_zero_update.py --config "${group}_STANDARD_PI0_CONFIG.json" --output "$result_dir" 
done
"$py" stage5_zero_update.py --compare "$result_dir"

