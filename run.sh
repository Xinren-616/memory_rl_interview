#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

mode=${1:-smoke}
size=${2:-0.5b}
device=${TRAIN_DEVICE:-cuda}
python_bin=${TRAIN_PYTHON:-/home/zxr/qwen_sft_interview/.venv/bin/python}

case "$mode" in
  smoke) sft_steps=(--steps 2); grpo_steps=2; eval_args=(--split dev --limit 8) ;;
  full) sft_steps=(); grpo_steps=50; eval_args=(--split dev) ;;
  *) echo "Usage: bash run.sh [smoke|full] [0.5b|1.5b]" >&2; exit 2 ;;
esac
case "$size" in
  0.5b) model=/home/zxr/qwen_sft_interview/models/Qwen2.5-0.5B-Instruct ;;
  1.5b) model=Qwen/Qwen2.5-1.5B-Instruct ;;
  *) echo "Usage: bash run.sh [smoke|full] [0.5b|1.5b]" >&2; exit 2 ;;
esac
model=${TRAIN_MODEL:-$model}
"$python_bin" train.py check --device "$device" --model "$model"

mkdir -p "runs/$size"
run=$(mktemp -d "runs/$size/${mode}.XXXXXXXX")
exec > >(tee "$run/run.log") 2>&1
printf 'Run directory: %s/%s\n' "$PWD" "$run"
"$python_bin" data.py
"$python_bin" train.py sft --device "$device" --model "$model" \
  --output "$run/sft" "${sft_steps[@]}"
"$python_bin" train.py grpo --device "$device" --model "$model" \
  --sft-adapter "$run/sft/adapter" --output "$run/grpo" --steps "$grpo_steps"
"$python_bin" train.py eval --device "$device" --model "$model" \
  --sft-adapter "$run/sft/adapter" --grpo-adapter "$run/grpo/adapter" \
  --output "$run/eval" "${eval_args[@]}"
