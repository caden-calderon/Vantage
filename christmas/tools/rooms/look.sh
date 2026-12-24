#!/usr/bin/env bash
# Builds rooms side by side, then looks at each through its window, all in one Blender. usage: tools/rooms/look.sh [-v "VIEW ..."] [-s 800x450] [-n SAMPLES] [-x "--day"] NAME ...
set -euo pipefail
cd "$(dirname "$0")/../.."
views="0.35,-1.9,1.62>0,2,1.32@66" size=800x450 samples=24 extra=
while getopts v:s:n:x: o; do case $o in v) views=$OPTARG ;; s) size=$OPTARG ;; n) samples=$OPTARG ;; x) extra=$OPTARG ;; *) exit 2 ;; esac; done
shift $((OPTIND - 1))
printf '%s\n' "$@" | xargs -P4 -n1 sh -c '~/.cache/vantage-agents/cpu tools/blender.sh -b --factory-startup -P tools/rooms/try.py -- "$0" 2>&1 | grep -E "^(ROOM|TREE|room_)|Error|rooms/.*line" || true'
jobs=()
for n in "$@"; do [[ $n == *@* ]] && n=${n%%@*}_wide; jobs+=("room_$n $views --size $size --samples $samples $extra"); done
~/.cache/vantage-agents/cpu tools/blender-gpu.sh -b --factory-startup -P tools/rooms/views.py -- "${jobs[@]}" 2>&1 | grep -E "^wrote|^Waiting|Error:|line" || true
