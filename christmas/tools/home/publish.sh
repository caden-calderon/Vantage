#!/usr/bin/env bash
# A walk-in house, all the way to the page: build, export, light, pack. Each step says how long it took. usage: tools/home/publish.sh [ladder|grandmother|blue|engineer|couple|dark]     FINAL=1 for light without grain (three times as long)
cd "$(dirname "$0")/../.."; cpu=~/.cache/vantage-agents/cpu; [ -e ~/.cache/vantage-agents/all-cores ] && cpu="nice -n 5" && export FIRST=1; house=${1:-ladder}; names=("${house}_in")
script=tools/home/build.py; [ "$house" = ladder ] && names+=(ladder); [ "$house" = grandmother ] && script=tools/gran/gbuild.py && names+=(grandmother)
[ "$house" = blue ] && script=tools/blue/bbuild.py && names+=(blue)
[ -e "tools/$house/build_$house.py" ] && script=tools/$house/build_$house.py && names+=("$house")
# His trains run by themselves on the page: assets of their own (tools/engineer/entrain.py), and none that stands on the line.
rest=(); [ "$house" = engineer ] && rest=(--no-trains)
t() { local s=$SECONDS r=0; "${@:2}" || r=$?; echo "== $1: $((SECONDS - s)) s$([ $r = 0 ] || echo ", FAILED")"; return $r; }
build() {
  # The inside of the grandmother's house and its hollow outside belong together.
  $cpu tools/blender.sh -b --factory-startup -P tools/houses/build.py -- "$house" 2>&1 | grep -E "rror|triangles" || return 1
  $cpu tools/blender.sh -b --factory-startup -P $script ${rest[@]+-- "${rest[@]}"} 2>&1 | grep -E "^near|rror|used|triangles"
}
export_() { $cpu tools/blender.sh -b --factory-startup -P tools/kit/export.py -- "${names[@]}" "${house}_glow" "${house}_spill" 2>&1 | grep -E "^$house|rror"; }
light() { ~/.cache/vantage-agents/gpu uv run -q tools/light/house.py "${names[@]}" 2>&1 | tail -4; }
# Whoever holds the pack keeps all others from it: before what is only built.
pack() { nice -n 5 uv run -q tools/pack.py "${names[@]}" "${house}_glow" "${house}_spill" 2>&1 | grep -E "LEFT OUT|rror|MB in" | cut -c1-600; }
set -o pipefail
# Building takes longest and touches nobody else's files: only one at a time per house. The card has its own lock. What all share is the pack, and only that is waited for.
exec 6>"out/publish_$house.lock"; exec 7>out/pack.lock
t waiting flock 6 && t build build && t export export_ && t light light && t queue flock 7 && t pack pack
