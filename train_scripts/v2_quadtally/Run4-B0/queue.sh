#!/usr/bin/env bash
set -euo pipefail
GPU="${GPU:-0}"
if [[ "$GPU" != 0 ]]; then
    echo "Run4-B0 requires physical GPU 0" >&2
    exit 2
fi
if (( $# )) && [[ $# != 1 || ( "$1" != --status && "$1" != --dry-run ) ]]; then
    echo "Usage: GPU=0 bash $0 [--status|--dry-run]" >&2
    exit 2
fi
if (( $# )); then DRY_RUN=1; fi
source "$(dirname "$0")/../../common.sh"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
plan=docs/experiments/v2_quadtally/Run4-B0_plan.json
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
    "$PYTHON" -B -c 'from tools.run4b0_plan import PLAN, read, validate_plan
plan = read(PLAN)
validate_plan(plan)
if plan.get("approved") is not True:
    raise SystemExit("Run4-B0 requires approval")'
    log="$OUTPUT_ROOT/v2_quadtally/Run4-B0_logs/launcher.log"
    mkdir -p "$(dirname "$log")"
    nohup setsid "${queue[@]}" </dev/null >>"$log" 2>&1 &
    printf 'Run4-B0 queue pid=%s gpu=0 log=%s\n' "$!" "$log"
else
    exec "${queue[@]}"
fi
