#!/usr/bin/env bash
source "$(dirname "$0")/../../common.sh"
plan=docs/experiments/v1_quadtally/Run2_plan.json
queue=("$PYTHON" -m tools.queue_run --plan "$plan" --gpu "${GPU:-0}"
       --output-root "$OUTPUT_ROOT" --checkpoint-root "$CKPT_ROOT"
       --data-root "$DATA_ROOT" --pretrained "$PRETRAINED")
for arg in "$@"; do
    case "$arg" in
        --status|--dry-run) exec "${queue[@]}" "$@" ;;
    esac
done
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    exec "${queue[@]}" --dry-run "$@"
fi
if [[ "${BACKGROUND:-0}" == 1 ]]; then
    "$PYTHON" -c 'import json, sys
if not json.load(open(sys.argv[1]))["approved"]:
    sys.exit("Run2 is not approved")' "$plan"
    log="$OUTPUT_ROOT/v1_quadtally/Run2_logs/launcher.log"
    mkdir -p "$(dirname "$log")"
    nohup setsid "${queue[@]}" "$@" </dev/null >>"$log" 2>&1 &
    printf 'Run2 queue pid=%s log=%s\n' "$!" "$log"
else
    exec "${queue[@]}" "$@"
fi
