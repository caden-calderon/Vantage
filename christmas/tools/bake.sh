#!/usr/bin/env bash
# The light on whatever has changed since it was last worked out: houses named (or all whose shape is newer than their light), then everything that stands about, then the pack.
# usage: tools/bake.sh [NAME ...]        AIR=1 first works out the ground and the air anew
set -uo pipefail
cd "$(dirname "$0")/.."
gpu=~/.cache/vantage-agents/gpu cpu=~/.cache/vantage-agents/cpu
$cpu tools/blender.sh -b --factory-startup -P tools/kit/export.py 2>&1 | grep -E "left out|Error"
[ "${AIR:-}" ] && $gpu uv run -q tools/light/air.py 2>&1 | tail -2
names=("$@")
if [ $# = 0 ]; then for n in $(node -p "require('./plan/plan.json').lots.map((l) => l.name).join(' ')"); do [ "out/light/$n.json" -nt "out/kit/$n.npz" ] || names+=("$n"); done; fi
for n in "${names[@]}"; do [ -f "out/kit/$n.npz" ] && { echo "== $n"; $cpu uv run -q tools/light/house.py "$n" 2>&1 | tail -2; }; done
$gpu uv run -q tools/light/things.py 2>&1 | tail -2
$cpu uv run -q tools/pack.py assets world 2>&1 | tail -1
