#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
PLAN=docs/experiments/v1_quadtally/Run1_plan.json
run_path() {
    "$PYTHON" -m models.experiment "$PLAN" "$1"
}
