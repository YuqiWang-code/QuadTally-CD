#!/usr/bin/env bash
source "$(dirname "$0")/../../common.sh"
split="${1:-val}"
for dataset in LEVIR SYSU WHU CDD; do
    rel="v0_baseline/Run0_A0_${dataset}_seed36_strict/${dataset}-CD-256"
    run_python -m models.test --checkpoint "$CKPT_ROOT/$rel/best.pth" --data-root "$DATA_ROOT" \
        --split "$split" --output "$OUTPUT_ROOT/$rel/${split}_metrics.json"
done
