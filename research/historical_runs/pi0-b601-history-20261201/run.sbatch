#!/bin/bash
#SBATCH --job-name=b601-history
#SBATCH --partition=normal_test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:24:00
#SBATCH --output=slurm-%j.log
set -eo pipefail
source "$HOME/.seu_nvme_env"
set -u
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
prior="$HOME/work/force-vla/runs/pi0-b601-tactile-20261127-7a21"
run_dir="$SLURM_SUBMIT_DIR"
cd "$run_dir"
checkpoint="$prior/training-v2/checkpoints/000016/pretrained_model"
(cd "$checkpoint" && stat -c '%n %s %Y' model*.safetensors) > checkpoint-shards.before
sha256sum source/src/lerobot/policies/pi0/{modeling_pi0,tactile_history}.py verify_pi0_tactile_history.py run.sbatch > experiment-source.sha256
nvidia-smi --query-gpu=name,uuid,pci.bus_id,driver_version,memory.total --format=csv
PYTHONPATH="$prior/source/src" "$prior/runtime/bin/python" -u verify_pi0_tactile_history.py --out "$run_dir" --original
PYTHONPATH="$run_dir/source/src" "$prior/runtime/bin/python" -u verify_pi0_tactile_history.py --out "$run_dir"
(cd "$checkpoint" && stat -c '%n %s %Y' model*.safetensors) > checkpoint-shards.after
cmp checkpoint-shards.before checkpoint-shards.after
(cd "$checkpoint" && sha256sum config.json model*.safetensors model.safetensors.index.json policy*.json policy*.safetensors tokenizer/*) > checkpoint.sha256.tmp
mv checkpoint.sha256.tmp checkpoint.sha256
