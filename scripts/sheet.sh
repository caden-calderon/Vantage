#!/usr/bin/env bash
# Draw the standard views and lay them out on one sheet beside the reference. usage: scripts/sheet.sh OUT_DIR [REFERENCE.png]
set -euo pipefail
cd "$(dirname "$0")/.."
node scripts/shoot.mjs "$1" 960x540 hero=20 rail=20 lion=20 deck=20 over=20 far=20@0.3,-45,0,0.1 east=20@0.3,-64,-0.04,0.13
cd "$1"
if [ -n "${2:-}" ]; then ffmpeg -v error -y -i "$2" -vf "scale=960:540:force_original_aspect_ratio=increase,crop=960:540" -frames:v 1 ref.png; else cp hero.png ref.png; fi
ffmpeg -v error -y -i ref.png -i hero.png -i rail.png -i lion.png -i deck.png -i over.png -i far.png -i east.png \
  -filter_complex "[0][1]hstack[a];[2][3]hstack[b];[4][5]hstack[c];[6][7]hstack[d];[a][b][c][d]vstack=4" -frames:v 1 sheet.png
