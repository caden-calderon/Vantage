#!/usr/bin/env bash
# What would this very view look like if it were real? Hands our own picture to Codex's image generation and gets the same view back, better made: something to hold ours against.
# usage: scripts/imagine.sh OUT.png "what it is, and what is weak in it" SHOT.png [REFERENCE.png ...]     The first picture is the view to keep; more are for looks only: a room of ours that is good, a detail.
# Writes OUT.png, OUT.pair.jpg (ours at the left, the answer at the right) and OUT.txt (what was asked). When the limit is used up it says so and nothing is written: go on without.
set -euo pipefail
out=${1:?}; ask=${2:?}; shift 2
[ $# -ge 1 ] && [ -f "$1" ] || { echo "A picture of what we have comes first: imagine.sh OUT.png \"...\" SHOT.png" >&2; exit 2; }
used=$(jq -r 'select(.payload.rate_limits? != null) | .payload.rate_limits.primary | if .resets_at < now then 0 else .used_percent end' "$(ls -t ~/.codex/sessions/*/*/*/*.jsonl | head -1)" | tail -1)
mkdir -p "$(dirname "$out")"; in=(); for f in "$@"; do in+=(-i "$(realpath "$f")"); done
text="Use your image_gen tool once, with the attached picture(s) as its input images (an edit, not a new picture). Write no code and change no files.
Picture 1 is a render from our own 3D scene: a real American home around 1996, late on Christmas Eve. Make the photograph of this exact view that somebody would have taken had it been real.
KEEP: the camera, the framing, the size of the room, where walls, doors, windows and every piece of furniture and every object stand, how many there are, whose they are, where the light comes from and its colour.
IMPROVE: how each thing is really made. True outlines and curves, thickness, seams, joints, folds and weight of cloth, how things touch and lean, wear, small irregularities, materials.
DO NOT add decoration, objects, people, text or brands; do not tidy up, fill up, widen or brighten the room; no glossy advertisement look.
Further pictures, if any, show only the look to aim for.
What this is, and what we find weak in it: $ask"
printf '%s\n\npictures: %s\n' "$text" "$*" > "${out%.png}.txt"
log=${out%.png}.log
codex exec -m gpt-6.2-sol --effort high --sandbox read-only --skip-git-repo-check "${in[@]}" -- "$text" < /dev/null > "$log" 2>&1 || { tail -5 "$log" >&2; exit 1; }
id=$(grep -oiE 'session id: *[0-9a-f-]{36}' "$log" | grep -oE '[0-9a-f-]{36}' | head -1)
made=$(ls -t ~/.codex/generated_images/"${id:?no session}"/*.png 2>/dev/null | head -1)
[ -n "$made" ] || { echo "No picture came back:" >&2; tail -5 "$log" >&2; exit 1; }
cp "$made" "$out"
ffmpeg -v error -y -i "$1" -i "$out" -filter_complex "[0]scale=-2:720[a];[1]scale=-2:720[b];[a][b]hstack" -q:v 3 -frames:v 1 "${out%.png}.pair.jpg"
echo "${out%.png}.pair.jpg   (limit before: $used %)"
echo "Judge it first: throw out whatever it moved, added, left out or made up; take only how things are made, and only what would work. docs/HOW-WE-WORK.md, part 3."
