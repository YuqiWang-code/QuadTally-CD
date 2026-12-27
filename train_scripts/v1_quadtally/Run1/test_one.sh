#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
if [[ "${1:-}" == --freeze ]]; then
    if (( $# > 3 )); then echo "Usage: --freeze candidate.json [val|test]" >&2; exit 2; fi
    run_python -m models.test --freeze "${2:?choose a freeze JSON}" --split "${3:-val}"
    exit 0
fi
arm="${1:?choose a0, a1, a2, a5 or a5_17}"
split="${2:-val}"
mode="${3:-single}"
if [[ "$split" != val ]]; then echo "Use --freeze candidate.json test for final evaluation" >&2; exit 2; fi
threshold="${4:-0.5}"
rel=$(run_path "${arm%_17}")
name=best
if [[ "$arm" == a5_17 ]]; then
    name=a5_17
fi
extra=()
case "$mode" in
    dual) extra=(--dual-view) ;;
    single) ;;
    *) echo "Choose single or dual" >&2; exit 2 ;;
esac
run_python -m models.test --data-root "$DATA_ROOT" --checkpoint "$CKPT_ROOT/$rel/$name.pth" \
    --split "$split" --threshold "$threshold" "${extra[@]}" \
    --output "$OUTPUT_ROOT/$rel/${arm}_${mode}_${split}_${threshold}_metrics.json"
