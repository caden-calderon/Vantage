#!/usr/bin/env bash
# Builds couple_in into out/v5/couple/kit (or $COUPLE_OUT). usage: tools/couple/make.sh [--shell] [--only ROOM,...]
cd "$(dirname "$0")/../.."; export COUPLE_OUT=${COUPLE_OUT:-$PWD/out/v5/couple/kit}; mkdir -p "$COUPLE_OUT"
~/.cache/vantage-agents/cpu tools/blender.sh -b --factory-startup -P tools/couple/build_couple.py -- "$@" 2>&1 | grep -vE "^(Blender|Read|Info|Fra|Saved|$)"
