#!/usr/bin/env bash
# The walk-in house, all the way to the page: build, export, light, pack. Each step says how long it took.
cd "$(dirname "$0")/../.."; cpu=~/.cache/vantage-agents/cpu
t() { local s=$SECONDS; "${@:2}"; echo "== $1: $((SECONDS - s)) s"; }
build() { $cpu tools/blender.sh -b --factory-startup -P tools/home/build.py 2>&1 | grep -E "^near|rror|used|triangles"; }
export_() { $cpu tools/blender.sh -b --factory-startup -P tools/kit/export.py -- ladder_in 2>&1 | grep -E "^ladder|rror"; }
light() { ~/.cache/vantage-agents/gpu uv run -q tools/light/house.py ladder_in "$@" 2>&1 | tail -4; }
pack() { $cpu uv run -q tools/pack.py assets world 2>&1 | tail -3; }
set -o pipefail
t build build && t export export_ && exec 7>out/pack.lock && t waiting flock 7 && t light light "$@" && t pack pack
