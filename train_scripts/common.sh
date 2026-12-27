#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON:-/home/yqwang/miniforge3/envs/quadtallycd/bin/python}"
if [[ "${DRY_RUN:-0}" == 1 && ! -x "$PYTHON" ]]; then PYTHON=python; fi
CKPT_ROOT="${CKPT_ROOT:-/share_datasets/yqwang/checkpoints/QuadTally-CD}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/home/yqwang/outputs/QuadTally-CD}"
DATA_ROOT="${DATA_ROOT:-/share_datasets/CD}"
PRETRAINED="${PRETRAINED:-$CKPT_ROOT/pretrained/schanger_small_pretrain.pth}"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"

run_python() {
    if [[ "${DRY_RUN:-0}" == 1 ]]; then
        printf '%q ' "$PYTHON" "$@"
        printf '\n'
    else
        "$PYTHON" "$@"
    fi
}

train_model() {
    run_python -m models.train --plan "$1" --variant "$2" --dataset "$3" \
        --data-root "$DATA_ROOT" --pretrained "$PRETRAINED" \
        --output-root "$OUTPUT_ROOT" --checkpoint-root "$CKPT_ROOT" --device cuda
}
