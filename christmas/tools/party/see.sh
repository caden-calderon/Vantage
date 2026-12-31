#!/usr/bin/env bash
# One room soon: builds it quick into its own folder and looks at it. usage: tools/party/see.sh ROOM[,ROOM] VIEW ... [-- OPTIONS of palook.py]; WITH=ROOM,... for the walls of others; KEEP=1 looks at what was built last. Sheet: out/v5/party/see/ROOM/look/sheet.png
cd "$(dirname "$0")/../.."; room=$1; shift
export PARTY_OUT=$PWD/out/v5/party/see/${room%%,*}; mkdir -p "$PARTY_OUT"
if [ -z "$KEEP" ]; then
  ~/.cache/vantage-agents/cpu tools/blender.sh -b --factory-startup -P tools/party/build_party.py -- --quick --only "$room" ${WITH:+--with $WITH} 2>&1 | grep -E "^near|rror|line |no function|  [0-9]+ s$" | cut -c1-400
fi
tools/party/palook.sh "$@" | grep -v wrote || true
