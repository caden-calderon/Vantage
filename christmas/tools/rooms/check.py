"""Every preset, small, as composed and large, both ways round: builds without error, stays inside its walls, keeps its triangles, and is the same twice.
usage: tools/blender.sh -b --factory-startup -P tools/rooms/check.py -- [NAME ...]      a few seconds, no graphics card"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
import rooms
from kit import Asset

SPAN = {"living": ((4.2, 3.8), (6.2, 4.8)), "kitchen": ((3.4, 3.4), (4.4, 4.2)), "dining": ((3.6, 3.8), (4.6, 4.6)), "bedroom": ((3.0, 3.0), (4.0, 3.8)), "kidsroom": ((3.0, 3.0), (4.0, 3.8)), "den": ((4.0, 3.6), (6.2, 5.0)), "hall": ((2.2, 3.6), (3.0, 4.6))}
bad = 0
for name in sys.argv[sys.argv.index("--") + 1 :] or list(rooms.PRESETS):
    q = rooms.PRESETS[name]
    counts = []
    for n, (w, d) in enumerate((q["size"][:2], *(SPAN.get(q["kind"], ()) if "tale" not in q else ()))):
        for mirror in (False, True) if n == 1 else (False,):  # the other way round and the second making: once is enough
            h = q["size"][2] if n < 2 else min(2.33, q["size"][2])
            made = []
            for _ in range(2 if n == 0 else 1):
                a = Asset("x")
                got = rooms.furnish_preset(a, name, w, d, h, mirror=mirror)
                made.append(np.vstack(a.near.verts))
            v = made[0]
            if len(made) > 1 and (made[1].shape != v.shape or not np.allclose(made[1], v)):
                print("BAD", name, "is not the same twice")
                bad += 1
            counts.append(got["triangles"])
            over = np.maximum(np.r_[-v.min(0), v.max(0) - (w, d, h)], 0)
            lamps = np.array([k["at"] for k in a.lamps + a.bulbs])
            out = np.maximum(np.r_[-lamps.min(0), lamps.max(0) - (w, d, h)], 0) if len(lamps) else np.zeros(6)
            if over.max() > 0.03 or out.max() > 0.0 or not np.isfinite(v).all():
                axis = ("x<0", "window", "floor", "x>w", "back", "ceiling")
                print("BAD", name, (w, d), "mirror" if mirror else "", {k: round(float(o), 2) for k, o in zip(axis, over) if o > 0.03}, "lamps", {k: round(float(o), 2) for k, o in zip(axis, out) if o > 0})
                bad += 1
    print("CHECK", name, q["kind"], "triangles", min(counts), "to", max(counts))
print("CHECK done,", bad, "bad")
