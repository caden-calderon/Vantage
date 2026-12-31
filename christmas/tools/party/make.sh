#!/usr/bin/env bash
# Builds party_in into out/v5/party/kit (or $PARTY_OUT). usage: tools/party/make.sh [--shell] [--only ROOM,...]
cd "$(dirname "$0")/../.."; export PARTY_OUT=${PARTY_OUT:-$PWD/out/v5/party/kit}; mkdir -p "$PARTY_OUT"
~/.cache/vantage-agents/cpu tools/blender.sh -b --factory-startup -P tools/party/build_party.py -- "$@" 2>&1 | grep -vE "^(Blender|Read|Info|Fra|Saved|$)"
