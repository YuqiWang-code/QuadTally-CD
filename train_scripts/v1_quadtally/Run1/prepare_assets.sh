#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
run_python -m tools.smoke_check --data-root "$DATA_ROOT" --pretrained "$PRETRAINED"
