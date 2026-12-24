#!/usr/bin/env bash
# The odd things, caught at given moments: scripts/odd.sh OUT blackout SECONDS VIEW NAME | scripts/odd.sh OUT omen SECONDS VIEW NAME
set -euo pipefail
cd "$(dirname "$0")/.."
out=$1 what=$2 secs=$3 view=$4 name=$5
if [ "$what" = blackout ]; then code="scene.power.cut(1); for (let t = 0; t < $secs; t += 1/60) scene.power.update(1/60);"
else IFS=, read -r x z yaw _ <<<"$view"; code="scene.omen.pass({ x: $x, y: 1.6, z: $z }, $yaw); for (let t = 0; t < $secs; t += 1/60) scene.omen.update(1/60);"; fi
EVAL="$code" timeout 100 ~/.cache/vantage-agents/cpu node scripts/shoot.mjs "$out" 1280x720 "$name=30@$view" 2>&1 | grep '^!' | head -3 || true
