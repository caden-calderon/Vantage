#!/usr/bin/env bash
# Checks all rooms (or those named), several at once.
cd "$(dirname "$0")/../.." || exit 1
names=("$@")
[ $# -gt 0 ] || names=(elm rose stone silver widow oak white ten green quilt guest space bunk horses den den2 hall hall2)
printf '%s\n' "${names[@]}" | xargs -P6 -n3 sh -c '~/.cache/vantage-agents/cpu tools/blender.sh -b --factory-startup -P tools/rooms/check.py -- "$@" 2>&1 | grep -E "^(BAD|CHECK)|Error|line"' _
