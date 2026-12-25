#!/usr/bin/env bash
# A walk-in house, all the way to the page: build, export, light, pack. Each step says how long it took. usage: tools/home/publish.sh [ladder|grandmother|blue]     FINAL=1 for light without grain (three times as long)
cd "$(dirname "$0")/../.."; cpu=~/.cache/vantage-agents/cpu; house=${1:-ladder}; names=("${house}_in")
script=tools/home/build.py; [ "$house" = grandmother ] && script=tools/gran/gbuild.py && names+=(grandmother)
[ "$house" = blue ] && script=tools/blue/bbuild.py && names+=(blue)
t() { local s=$SECONDS r=0; "${@:2}" || r=$?; echo "== $1: $((SECONDS - s)) s$([ $r = 0 ] || echo ", FAILED")"; return $r; }
build() {
  # The inside of the grandmother's house and its hollow outside belong together.
  [ "$house" = ladder ] || $cpu tools/blender.sh -b --factory-startup -P tools/houses/build.py -- "$house" 2>&1 | grep -E "rror|triangles" || return 1
  $cpu tools/blender.sh -b --factory-startup -P $script 2>&1 | grep -E "^near|rror|used|triangles"
}
export_() { $cpu tools/blender.sh -b --factory-startup -P tools/kit/export.py -- "${names[@]}" 2>&1 | grep -E "^$house|rror"; }
light() { ~/.cache/vantage-agents/gpu uv run -q tools/light/house.py "${names[@]}" 2>&1 | tail -4; }
pack() { $cpu uv run -q tools/pack.py "${names[@]}" 2>&1 | tail -3; }
set -o pipefail
exec 7>out/pack.lock
t waiting flock 7 && t build build && t export export_ && t light light && t pack pack
