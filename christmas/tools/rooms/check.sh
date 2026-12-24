#!/usr/bin/env bash
# Checks all rooms (or those named), several at once.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1  # or numpy wakes every core for each tiny product
cd "$(dirname "$0")/../.." || exit 1
names=("$@")
[ $# -gt 0 ] || names=(elm rose stone silver widow oak white ten green quilt guest space bunk horses den den2 hall hall2)
printf '%s\n' "${names[@]}" | xargs -P6 -n3 sh -c '~/.cache/vantage-agents/cpu tools/blender.sh -b --factory-startup -P tools/rooms/check.py -- "$@" 2>&1 | grep -E "^(BAD|CHECK)|Error|line"' _
