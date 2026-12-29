#!/usr/bin/env bash
set -euo pipefail
GPU="${GPU:-0}"
if [[ "$GPU" != 0 ]]; then
    echo "Run4-A requires physical GPU 0" >&2
    exit 2
fi
if (( $# )) && [[ $# != 1 || ( "$1" != --status && "$1" != --dry-run ) ]]; then
    echo "Usage: GPU=0 bash $0 [--status|--dry-run]" >&2
    exit 2
fi
if (( $# )); then DRY_RUN=1; fi
source "$(dirname "$0")/../../common.sh"
export CUDA_VISIBLE_DEVICES=""
plan=docs/experiments/v2_quadtally/Run4-A_plan.json
queue=("$PYTHON" -B -m tools.queue_run --plan "$plan" --gpu "$GPU" --poll-seconds 15
       --output-root "$OUTPUT_ROOT" --checkpoint-root "$CKPT_ROOT"
       --data-root "$DATA_ROOT" --pretrained "$PRETRAINED")
if (( $# )); then
    exec "${queue[@]}" "$1"
fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    exec "${queue[@]}" --dry-run
fi
if [[ "${BACKGROUND:-0}" == 1 ]]; then
    "$PYTHON" -B -c 'import json, sys
plan = json.load(open(sys.argv[1], encoding="utf-8"))
if plan.get("approved") is not True or plan["gpu"] != 0:
    sys.exit("Run4-A requires approval and physical GPU 0")' "$plan"
    log="$OUTPUT_ROOT/v2_quadtally/Run4-A_logs/launcher.log"
    mkdir -p "$(dirname "$log")"
    nohup setsid "${queue[@]}" </dev/null >>"$log" 2>&1 &
    printf 'Run4-A queue pid=%s gpu=0 log=%s\n' "$!" "$log"
else
    exec "${queue[@]}"
fi
