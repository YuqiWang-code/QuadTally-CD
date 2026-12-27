#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
train_model "$PLAN" "${1:?choose a0, a1, a2 or a5}" LEVIR
