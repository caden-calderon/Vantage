#!/usr/bin/env bash
# Blender on the NVIDIA card. nixpkgs' build has no CUDA or OptiX, so this runs the official one, unpacked (not installed) in out/.
# Kept from swamping the machine: 4 threads (BLENDER_THREADS=8 for one run), lowest priority, one Blender at a time over all copies of the repo.
root=$(cd "$(dirname "$0")/.." && pwd)
export LD_LIBRARY_PATH=/run/opengl-driver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
# numpy would wake every core for each tiny product.
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1} OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}

# Called from inside a Blender this script started, the lock is already ours: waiting for it would never end.
if [ -z "${VANTAGE_BLENDER:-}" ]; then
  export VANTAGE_BLENDER=1
  exec 9>"${XDG_RUNTIME_DIR:-/tmp}/vantage-blender.lock" || exit 1
  flock -n 9 || { echo "Waiting for another Blender to finish" >&2; flock 9 || exit 1; }
fi
# And not beside the page's pictures or a bake either: together they do not fit into the card's 4 GB, and a bake that finds it full dies. The gpu wrapper and shoot.mjs hold this lock and say so.
if [ -z "${VANTAGE_GPU:-}" ]; then
  exec 8>"${XDG_RUNTIME_DIR:-/tmp}/vantage-gpu.lock" && flock 8
  export VANTAGE_GPU=1
fi
# This shell holds the lock and Blender does not, so a stray helper process cannot keep it. If the shell dies, Blender goes with it.
setpriv --pdeathsig TERM nice -n 19 "$root"/out/blender-cuda/blender-*/blender -t "${BLENDER_THREADS:-4}" "$@" 9>&- 8>&-
