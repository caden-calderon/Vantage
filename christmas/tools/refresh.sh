#!/usr/bin/env bash
# Brings the page up to date with whatever the builders have finished: arrays, then light on ground and in the air (with LIGHT=1), then the pack.
set -euo pipefail
cd "$(dirname "$0")/.."
cpu=~/.cache/vantage-agents/cpu
$cpu tools/blender.sh -b --factory-startup -P tools/kit/export.py 2>&1 | grep -E "triangles|left out|Error" || true
if [ "${LIGHT:-}" ]; then ~/.cache/vantage-agents/gpu uv run -q tools/light/air.py --stand-ins ${QUICK:+--quick} 2>&1 | tail -3; fi
$cpu uv run -q tools/pack.py assets world 2>&1 | tail -2
