#!/usr/bin/env bash
# One room soon: builds it quick into its own folder and looks at it. usage: tools/candles/see.sh ROOM[,ROOM] VIEW ... [-- OPTIONS of colook.py]; WITH=ROOM,... for the walls of others; KEEP=1 looks at what was built last. Sheet: out/v5/candles/see/ROOM/look/sheet.png
cd "$(dirname "$0")/../.."; room=$1; shift
export CANDLES_OUT=$PWD/out/v5/candles/see/${room%%,*}; mkdir -p "$CANDLES_OUT"
if [ -z "$KEEP" ]; then
  ~/.cache/vantage-agents/cpu tools/blender.sh -b --factory-startup -P tools/candles/build_candles.py -- --quick --only "$room" ${OPEN:+--open} ${WITH:+--with $WITH} 2>&1 | grep -E "^near|rror|line |no function|  [0-9]+ s$" | cut -c1-400
fi
tools/candles/calook.sh "$@" | grep -v wrote || true
[ -n "$TO" ] && cp "$CANDLES_OUT/look/sheet.png" "$TO"
true
