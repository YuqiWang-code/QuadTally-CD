#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
plan=docs/experiments/v1_quadtally/Run2_plan.json
run_path() {
    "$PYTHON" -m models.experiment "$plan" "$1" --seed "$2"
}
read -ra seeds <<< "$("$PYTHON" -c 'import json,sys; print(*json.load(open(sys.argv[1]))["seeds"])' "$plan")"
