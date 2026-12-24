#!/usr/bin/env bash
# Open Vantage on the NVIDIA GPU. Chrome must see only that GPU: if it puts the page on screen with the Intel one,
# it cannot take over WebGPU's frames and the picture goes black. X11 is the backend that worked with that here.
set -euo pipefail
cd "$(dirname "$0")/.."
url=${VANTAGE_URL:-http://localhost:5230/}
if ! curl -sf "$url" >/dev/null; then
  pnpm dev & server=$!
  trap 'kill $server 2>/dev/null || true' EXIT
  for _ in $(seq 50); do curl -sf "$url" >/dev/null && break; sleep 0.1; done
fi
VK_LOADER_DRIVERS_SELECT='*nvidia*' nvidia-offload google-chrome-stable --ozone-platform=x11 --use-angle=vulkan \
  --enable-gpu --enable-features=Vulkan,DefaultANGLEVulkan,VulkanFromANGLE --ignore-gpu-blocklist --enable-unsafe-webgpu \
  --user-data-dir="${XDG_CACHE_HOME:-$HOME/.cache}/vantage-chrome" --no-first-run --no-default-browser-check --app="$url${1:+?$1}"
