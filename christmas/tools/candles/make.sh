#!/usr/bin/env bash
# Builds candles_in into out/v5/candles/kit (or $CANDLES_OUT). usage: tools/candles/make.sh [--shell] [--only ROOM,...]
cd "$(dirname "$0")/../.."; export CANDLES_OUT=${CANDLES_OUT:-$PWD/out/v5/candles/kit}; mkdir -p "$CANDLES_OUT"
~/.cache/vantage-agents/cpu tools/blender.sh -b --factory-startup -P tools/candles/build_candles.py -- "$@" 2>&1 | grep -vE "^(Blender|Read|Info|Fra|Saved|$)"
