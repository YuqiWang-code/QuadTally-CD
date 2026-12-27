#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
run_python -m tools.summarize_v1_val --outputs "$OUTPUT_ROOT"
