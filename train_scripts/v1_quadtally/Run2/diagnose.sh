#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
run_python -m tools.summarize --plan "$plan" --outputs "$OUTPUT_ROOT" --dry-run --require-advance
reports=()
for seed in "${seeds[@]}"; do
    rel=$(run_path a5 "$seed")
    control=$(run_path a2 "$seed")
    calib="$CKPT_ROOT/$rel/a5_17.pth"
    report="$OUTPUT_ROOT/$rel/diagnostics_a5_17_val.json"
    run_python -m tools.calibrate --data-root "$DATA_ROOT" --checkpoint "$CKPT_ROOT/$rel/last.pth" \
        --output "$calib"
    run_python -m tools.diagnose_v1 --data-root "$DATA_ROOT" --checkpoint "$calib" \
        --reference-a2 "$CKPT_ROOT/$control/last.pth" --output "$report"
    reports+=("$report")
done
run_python -m tools.summarize --plan "$plan" --outputs "$OUTPUT_ROOT" --diagnostics "${reports[@]}"
