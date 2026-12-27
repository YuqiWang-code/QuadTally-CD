#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
run_python -m tools.summarize --plan "$plan" --outputs "$OUTPUT_ROOT" --dry-run
a0=$(run_path a0 "${seeds[0]}")
a5=$(run_path a5 "${seeds[0]}")
base="$OUTPUT_ROOT/$a0/single_fp32_benchmark.json"
candidate="$OUTPUT_ROOT/$a5/single_fp32_benchmark.json"
run_python -m tools.benchmark --checkpoint "$CKPT_ROOT/$a5/last.pth" --baseline "$CKPT_ROOT/$a0/last.pth" \
    --device cuda --mode single --warmup 50 --runs 300 --output "$candidate" --baseline-output "$base"
run_python -m tools.summarize --plan "$plan" --outputs "$OUTPUT_ROOT" --timing "$base" "$candidate"
