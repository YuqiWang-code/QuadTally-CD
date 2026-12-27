#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
stage=start
trap 'rc=$?; if ((rc != 0)); then echo "$(date -Is) Run1 failed stage=$stage exit=$rc"; fi' EXIT
echo "$(date -Is) Run1 start gpu=$CUDA_VISIBLE_DEVICES pid=$$ dry_run=${DRY_RUN:-0}"
for arm in a0 a1 a2 a5; do
    stage="$arm"
    echo "$(date -Is) $arm start"
    train_model "$PLAN" "$arm" LEVIR
    echo "$(date -Is) $arm completed"
done
stage=summary
run_python -m tools.summarize_v1_val --outputs "$OUTPUT_ROOT"
echo "$(date -Is) Run1 completed"
