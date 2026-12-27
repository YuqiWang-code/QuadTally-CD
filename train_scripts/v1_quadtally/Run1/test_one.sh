#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
arm="${1:?choose a0, a1, a2, a5 or a5_17}"
split="${2:-val}"
mode="${3:-single}"
rel=$(run_path "$arm")
name=best
if [[ "$arm" == a5_17 ]]; then
    rel=$(run_path a5)
    name=a5_17
fi
extra=()
case "$mode" in
    dual) extra=(--dual-view) ;;
    single) ;;
    *) echo "Choose single or dual" >&2; exit 2 ;;
esac
run_python -m models.test --data-root "$DATA_ROOT" --checkpoint "$CKPT_ROOT/$rel/$name.pth" \
    --split "$split" "${extra[@]}" --output "$OUTPUT_ROOT/$rel/${arm}_${mode}_${split}_metrics.json"
