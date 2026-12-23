#!/usr/bin/env bash
# Sculpt, light and export every lion, one after another, lit on the graphics card. LIONS="ball calm" picks some.
# usage: all.sh [CELL] [TEXTURE] [SAMPLES] [OUT_DIR]
set -euo pipefail
cd "$(dirname "$0")"
blender=${BLENDER:-$(pwd)/../blender-gpu.sh}
out=${4:-../../public/lions}
for lion in ${LIONS:-ball pinned climber roar rider calm pair gazer}; do
  "$blender" -b --factory-startup -P build.py -- "$lion" "${1:-0.0045}" "${2:-2048}" "${3:-48}" "$out" 2>&1 |
    grep --line-buffered -E "^[a-z]+: |^bake|^Waiting|Error|line [0-9]"
done
