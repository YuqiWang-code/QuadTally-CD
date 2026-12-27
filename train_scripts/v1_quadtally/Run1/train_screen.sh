#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
for arm in a0 a1 a2 a5; do
    train_model "$PLAN" "$arm" LEVIR
done
