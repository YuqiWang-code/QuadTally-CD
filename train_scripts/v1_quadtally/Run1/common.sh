#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
PLAN=docs/experiments/v1_quadtally/Run1_plan.json
run_path() {
    echo "v1_quadtally/Run1_${1^^}_LEVIR_seed36_strict/LEVIR-CD-256"
}
