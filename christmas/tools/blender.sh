#!/usr/bin/env bash
# Blender without the graphics card's lock, for building shapes: several may run at once. Anything that renders or bakes goes through blender-gpu.sh.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
exec setpriv --pdeathsig TERM nice -n 19 "$root"/out/blender-cuda/blender-*/blender -t "${BLENDER_THREADS:-3}" "$@"
