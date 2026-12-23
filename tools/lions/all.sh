#!/usr/bin/env bash
# Sculpt, light and export every lion, two at a time, lit on the graphics card. LIONS="ball calm" picks some, JOBS=1 goes one at a time. usage: all.sh [CELL] [TEXTURE] [SAMPLES] [OUT_DIR]
set -euo pipefail
cd "$(dirname "$0")"
blender=${BLENDER:-$(pwd)/../blender-gpu.sh}
out=${4:-../../public/lions}
printf '%s\n' ${LIONS:-ball pinned climber roar rider calm pair gazer} |
  xargs -P ${JOBS:-2} -I{} sh -c 'nice -n 15 "$0" -b --factory-startup -P build.py -- "$@" 2>&1 | grep --line-buffered -E "^[a-z]+: |^bake|Error|line [0-9]"' "$blender" {} "${1:-0.0045}" "${2:-2048}" "${3:-48}" "$out"
