#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
dir="$CKPT_ROOT/$(run_path a5)"
run_python -m tools.calibrate --data-root "$DATA_ROOT" --checkpoint "$dir/best.pth" --output "$dir/a5_17.pth"
