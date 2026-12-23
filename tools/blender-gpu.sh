#!/usr/bin/env bash
# Blender on the NVIDIA card. nixpkgs' build has no CUDA or OptiX, so this runs the official one, unpacked (not installed) in out/.
root=$(cd "$(dirname "$0")/.." && pwd)
export LD_LIBRARY_PATH=/run/opengl-driver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
# numpy would wake every core for each tiny product.
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1} OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
exec "$root"/out/blender-cuda/blender-*/blender "$@"
