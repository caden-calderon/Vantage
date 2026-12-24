#!/usr/bin/env bash
# Builds several props side by side. usage: tools/props/some.sh NAME ...
cd "$(dirname "$0")/../.."
printf '%s\n' "$@" | xargs -P 4 -I{} sh -c '~/.cache/vantage-agents/cpu tools/blender.sh -b --factory-startup -P tools/props/build.py -- {} 2>&1 | grep -E "triangles|Error|error|line [0-9]" | cut -c1-240'
