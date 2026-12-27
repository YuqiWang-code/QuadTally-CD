#!/usr/bin/env bash
source "$(dirname "$0")/../../common.sh"
for dataset in LEVIR SYSU WHU CDD; do
    train_model docs/experiments/Run0_plan.json a0 "$dataset"
done
