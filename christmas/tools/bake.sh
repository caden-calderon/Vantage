#!/usr/bin/env bash
# The light on whatever has changed since it was last worked out: houses named (or all whose shape is newer than their light), then everything that stands about, then the pack.
# usage: tools/bake.sh [NAME ...]        AIR=1 first works out the ground and the air anew
set -uo pipefail
cd "$(dirname "$0")/.."
# One at a time, each for what it writes: the light of things, then the pack that all share.
exec 6>out/things.lock; exec 7>out/pack.lock
gpu=~/.cache/vantage-agents/gpu cpu=~/.cache/vantage-agents/cpu
$cpu tools/blender.sh -b --factory-startup -P tools/kit/export.py 2>&1 | grep -E "left out|Error"
[ "${AIR:-}" ] && $gpu uv run -q tools/light/air.py 2>&1 | tail -2
names=("$@")
if [ $# = 0 ]; then for n in $(node -p "require('./plan/plan.json').lots.map((l) => l.name).join(' ')") $(cd out/kit && ls *_in.npz 2>/dev/null | sed 's/\.npz//'); do [ "out/light/$n.json" -nt "out/kit/$n.npz" ] || names+=("$n"); done; fi
# All houses in one go: they share the street, the compiled rays and the card, and the next one's triangles are gathered while this one is lit.
[ ${#names[@]} = 0 ] || $gpu uv run -q tools/light/house.py "${names[@]}" 2>&1 | grep -E " on the card|Error|FAILED|not built|houses in"
flock 6
$gpu uv run -q tools/light/things.py 2>&1 | tail -2
flock 7
nice -n 5 uv run -q tools/pack.py textures assets world 2>&1 | tail -1
