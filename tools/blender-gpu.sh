#!/usr/bin/env bash
# Blender on the NVIDIA card. nixpkgs' build has no CUDA or OptiX, so this runs the official one, unpacked (not installed) in out/.
root=$(cd "$(dirname "$0")/.." && pwd)
export LD_LIBRARY_PATH=/run/opengl-driver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
exec "$root"/out/blender-cuda/blender-*/blender "$@"
