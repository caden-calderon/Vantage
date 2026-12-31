#!/usr/bin/env bash
# One room soon: builds it quick into its own folder and looks at it. usage: tools/couple/see.sh ROOM[,ROOM] VIEW ... [-- OPTIONS of colook.py]; WITH=ROOM,... for the walls of others; KEEP=1 looks at what was built last. Sheet: out/v5/couple/see/ROOM/look/sheet.png
cd "$(dirname "$0")/../.."; room=$1; shift
export COUPLE_OUT=$PWD/out/v5/couple/see/${room%%,*}; mkdir -p "$COUPLE_OUT"
if [ -z "$KEEP" ]; then
  ~/.cache/vantage-agents/cpu tools/blender.sh -b --factory-startup -P tools/couple/build_couple.py -- --quick --only "$room" ${WITH:+--with $WITH} 2>&1 | grep -E "^near|rror|line |no function|  [0-9]+ s$" | cut -c1-400
fi
tools/couple/colook.sh "$@" | grep -v wrote || true
