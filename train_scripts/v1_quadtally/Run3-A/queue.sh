#!/usr/bin/env bash
set -euo pipefail
GPU="${GPU:-0}"
if [[ "$GPU" != 0 ]]; then
    echo "Run3-A requires physical GPU 0" >&2
    exit 2
fi
source "$(dirname "$0")/../../common.sh"
# The queue exposes physical GPU 0 by UUID to each worker.
export CUDA_VISIBLE_DEVICES=""
plan=docs/experiments/v1_quadtally/Run3-A_plan.json
queue=("$PYTHON" -m tools.queue_run --plan "$plan" --gpu 0
       --output-root "$OUTPUT_ROOT" --checkpoint-root "$CKPT_ROOT"
       --data-root "$DATA_ROOT" --pretrained "$PRETRAINED")
if (( $# )); then
    if [[ $# == 1 && ( "$1" == --status || "$1" == --dry-run ) ]]; then
        exec "${queue[@]}" "$1"
    fi
    echo "Usage: GPU=0 bash $0 [--status|--dry-run]" >&2
    exit 2
fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    exec "${queue[@]}" --dry-run
fi
if [[ "${BACKGROUND:-0}" == 1 ]]; then
    "$PYTHON" -c 'import json, sys
plan = json.load(open(sys.argv[1]))
if plan.get("approved") is not True or plan["gpu"] != 0:
    sys.exit("Run3-A requires approval and physical GPU 0")' "$plan"
    log="$OUTPUT_ROOT/v1_quadtally/Run3-A_logs/launcher.log"
    mkdir -p "$(dirname "$log")"
    nohup setsid "${queue[@]}" </dev/null >>"$log" 2>&1 &
    printf 'Run3-A queue pid=%s gpu=0 log=%s\n' "$!" "$log"
else
    exec "${queue[@]}"
fi
