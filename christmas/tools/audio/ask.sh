#!/usr/bin/env bash
# ask.sh "QUESTION" FILE...   a model that can hear (Gemini Neon, read only) listens to clips and answers. Clips lose their tags first, and their names say nothing.
q=$1; shift; d=$(mktemp -d /tmp/ears.XXXX); n=0; list=""
for f in "$@"; do n=$((n+1)); IFS='|' read -r p s l <<< "$f"; ffmpeg -v error -y ${s:+-ss $s} ${l:+-t $l} -i "$p" -map_metadata -1 -b:a 160k "$d/clip$n.mp3"; list="$list $d/clip$n.mp3"; done
cd "$d" && timeout ${T:-115} agy --model ${M:-gemini-4-neon-high} -p "Read-only. Listen to these audio files with your own ears (do not analyse them with scripts):$list. $q" 2>&1; rm -r "$d"
