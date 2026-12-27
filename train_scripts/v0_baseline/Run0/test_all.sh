#!/usr/bin/env bash
source "$(dirname "$0")/../../common.sh"
if [[ "${1:-val}" != val ]]; then
    echo "Use python -m models.test --split test --freeze <candidate.json> per frozen model." >&2
    exit 2
fi
for dataset in LEVIR SYSU WHU CDD; do
    rel=$("$PYTHON" -m models.experiment docs/experiments/Run0_plan.json a0 "${dataset}-CD-256")
    run_python -m models.test --checkpoint "$CKPT_ROOT/$rel/best.pth" --data-root "$DATA_ROOT" \
        --split val --output "$OUTPUT_ROOT/$rel/val_metrics.json"
done
