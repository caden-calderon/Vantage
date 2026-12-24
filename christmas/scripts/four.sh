#!/usr/bin/env bash
# Views at a glance: scripts/four.sh OUT VIEW ... shoots each at 1280x720 and lays them on one sheet, OUT/sheet.png.
set -euo pipefail
cd "$(dirname "$0")/.."
out=$1; shift; mkdir -p "$out"
jobs=(); for v in "$@"; do jobs+=("$(echo "$v" | tr ',:' '__')=30@$v"); done
~/.cache/vantage-agents/cpu node scripts/shoot.mjs "$out" 1280x720 "${jobs[@]}" 2>&1 | grep -v ' ms$' | cut -c1-700 | head -${LINES_MAX:-12} || true
in=(); for v in "$@"; do in+=("$out/$(echo "$v" | tr ',:' '__').png"); done
n=${#in[@]}; cols=$(( n > 1 ? 2 : 1 )); rows=$(( (n + cols - 1) / cols ))
args=(); for i in "${in[@]}"; do args+=(-i "$i"); done
f=""; for ((k=0;k<n;k++)); do f+="[$k]scale=960:540[v$k];"; done
lay=""; for ((k=0;k<n;k++)); do f+="[v$k]"; x=$(( k % cols * 960 )); y=$(( k / cols * 540 )); lay+="${lay:+|}${x}_${y}"; done
if (( n > 1 )); then ffmpeg -v error -y "${args[@]}" -filter_complex "${f}xstack=inputs=$n:layout=$lay:fill=black" -frames:v 1 "$out/sheet.png"; else cp "${in[0]}" "$out/sheet.png"; fi
