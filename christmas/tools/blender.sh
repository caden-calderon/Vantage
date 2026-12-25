#!/usr/bin/env bash
# Blender without the graphics card's lock, for building shapes. At most six at once over all agents (BLENDER_SLOTS), or their memory would not fit; whoever comes later waits for a slot.
# Anything that renders on the card or bakes goes through blender-gpu.sh.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
slots=${XDG_RUNTIME_DIR:-/tmp}/vantage-blender; mkdir -p "$slots"
while :; do
  for ((i = 0; i < ${BLENDER_SLOTS:-6}; i++)); do
    exec 9>"$slots/$i"
    if flock -n 9; then exec setpriv --pdeathsig TERM nice -n 19 "$root"/out/blender-cuda/blender-*/blender -t "${BLENDER_THREADS:-3}" "$@"; fi
  done
  sleep 0.3
done
