#!/usr/bin/env bash
set -euo pipefail
GPU="${GPU:-1}"
[[ "$GPU" == 1 ]] || { echo "Run3-B requires physical GPU 1" >&2; exit 2; }
source "$(dirname "$0")/../../common.sh"
root="$OUTPUT_ROOT/v1_quadtally"
if [[ "${1:-}" == --status ]]; then
    cat "$root/Run3-B_queue_state.json"
    tail -n 12 "$root/Run3-B_logs/screen.log"
    exit
fi
cmd=("$PYTHON" -B -u -m tools.screen_run3b --outputs "$OUTPUT_ROOT"
     --checkpoints "$CKPT_ROOT" --data-root "$DATA_ROOT")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf 'GPU=%s ' "$GPU"
    printf '%q ' "${cmd[@]}"
    printf '\n'
    exit
fi
if [[ "${1:-}" == --check-reference ]]; then
    export CUDA_VISIBLE_DEVICES=""
    exec "${cmd[@]}" --check-reference
fi
[[ $# == 0 ]] || { echo "Usage: $0 [--status|--check-reference]" >&2; exit 2; }
CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)"
export CUDA_VISIBLE_DEVICES
if [[ "${BACKGROUND:-0}" == 1 ]]; then
    mkdir -p "$root/Run3-B_logs"
    log="$root/Run3-B_logs/screen.log"
    nohup setsid "${cmd[@]}" </dev/null >>"$log" 2>&1 &
    printf 'Run3-B pid=%s gpu=%s log=%s\n' "$!" "$GPU" "$log"
else
    exec "${cmd[@]}"
fi
