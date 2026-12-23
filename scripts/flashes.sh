#!/usr/bin/env bash
# Looks for one-frame flashes in a moving shot. usage: scripts/flashes.sh FRAMES_DIR   (0000.jpg on, as scripts/shoot.mjs leaves them)
# Prints the strongest jumps in brightness that one frame has over both its neighbours, away from the picture's edges,
# where near stone going by does the same honestly. Clean walks give up to about 45, all where a lion passes close; the bug this was made for gave 103 in open air.
set -euo pipefail
ffmpeg -v error -framerate 30 -i "$1/%04d.jpg" -vf "scale=160:90:flags=area,gblur=1.2,format=gray" -f rawvideo - | python3 -c '
import sys
d, w, h = sys.stdin.buffer.read(), 160, 90
f = [d[i:i + w * h] for i in range(0, len(d), w * h)]
inside = [y * w + x for y in range(4, h - 4) for x in range(16, w - 16)]
jumps = []
for i in range(1, len(f) - 1):
    a, b, c = f[i - 1:i + 2]
    jump, k = max((min(b[k] - a[k], b[k] - c[k]), k) for k in inside)
    jumps.append((jump, i, round(k % w / w, 2), round(k // w / h, 2)))
print(len(f), "frames; strongest (levels, frame, across, down):", sorted(jumps, reverse=True)[:5])'
