#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
arm="${1:-a5_17}"
extra=()
case "$arm" in
    a2|a5) rel=$(run_path "$arm"); name=best ;;
    a5_17) rel=$(run_path a5); name=a5_17; extra=(--reference-a2 "$CKPT_ROOT/$(run_path a2)/best.pth") ;;
    *) echo "Choose a2, a5 or a5_17" >&2; exit 2 ;;
esac
run_python -m tools.diagnose_v1 --data-root "$DATA_ROOT" --checkpoint "$CKPT_ROOT/$rel/$name.pth" \
    "${extra[@]}" --output "$OUTPUT_ROOT/$rel/diagnostics_${arm}_val.json"
