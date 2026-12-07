#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in single|six|extend) mode=$1 ;; *) exit 2 ;; esac
export STAGE6_RUN="$(cd "$(dirname "$0")/.." && pwd -P)"
export STAGE6_MODE="$mode"
cd "$STAGE6_RUN"
export PYTHONPATH="$STAGE6_RUN/source/src:$STAGE6_RUN/train"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${STAGE6_PYTHON:-$HOME/work/force-vla/runs/pi0-b601-tactile-20261127-7a21/runtime/bin/python}"
if [[ -s "training/$mode/diagnostics/final.json" ]]; then echo "$mode has final empirical receipt"; exit 0; fi
if [[ -d "training/$mode" ]]; then echo "Existing $mode output; inspect before repeating any real updates"; exit 3; fi
if [[ $mode == extend ]]; then
    "$py" -c 'import json;from pathlib import Path;assert all(json.loads((Path("training")/m/"diagnostics/final.json").read_text())["passed"] for m in ("single","six"))'
    parent=$("$py" -c 'import json;print(json.load(open("locations.json"))["paired"])')
    config="$parent/training/A6/checkpoints/000500/pretrained_model/train_config.json"
    "$py" -u -m lerobot.scripts.lerobot_train --config_path="$config" --resume=true --output_dir="$STAGE6_RUN/training/extend" --steps=2000 --save_freq=0 --eval_steps=0 --env_eval_freq=0
else
    "$py" -u -m lerobot.scripts.lerobot_train --config_path="$STAGE6_RUN/$mode.json"
fi
test -s "training/$mode/diagnostics/final.json"

