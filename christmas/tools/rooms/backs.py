"""The page draws only the front of a face, Cycles both: this looks through each window along many rays and lists what is seen from behind, by who made it.
usage: tools/blender.sh -b --factory-startup -P tools/rooms/backs.py -- [NAME ...]"""

import collections
import sys
from pathlib import Path

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
import rooms
import things
from kit import Asset, Mesh

made: list[str] = []
SKIP = {"add", "patch", "box", "poly", "cells", "grid", "tube", "lathe", "bevel_box", "quad", "level", "at", "at_", "watched", "watched_patch", "<lambda>", "disc", "ball", "puff", "slab"}


def maker() -> str:
    f, names = sys._getframe(2), []
    while f and len(names) < 2:
        n = f.f_code.co_name
        if n not in SKIP:
            names.append(f"{n}:{f.f_lineno}")
        f = f.f_back
    return " < ".join(names)


old_add, old_patch = Mesh.add, things.patch


def watched(self: Mesh, *a: object, **k: object) -> None:
    n = len(self.faces)
    old_add(self, *a, **k)
    made.extend([maker()] * (len(self.faces) - n))


def watched_patch(p: Mesh, *a: object, **k: object) -> None:
    n = len(p.faces)
    old_patch(p, *a, **k)
    made.extend([maker()] * (len(p.faces) - n))


Mesh.add = watched
things.patch = rooms.patch = watched_patch

for name in sys.argv[sys.argv.index("--") + 1 :] or list(rooms.PRESETS):
    made.clear()
    w, d, h = rooms.PRESETS[name]["size"]
    a = Asset("x")
    rooms.furnish_preset(a, name, w, d, h)
    v, faces = np.vstack(a.near.verts), a.near.faces
    cut = a.near.mats
    tree = BVHTree.FromPolygons([Vector(p) for p in v], faces)
    seen: collections.Counter = collections.Counter()
    rays = 0
    for eye in ((w / 2 - 1.2, -1.6, 1.15), (w / 2, -1.6, 1.15), (w / 2 + 1.2, -1.6, 1.15)):
        for x in np.linspace(w / 2 - 1.18, w / 2 + 1.18, 110):
            for z in np.linspace(0.56, 1.99, 66):
                at, way = Vector((x, 0, z)), (Vector((x, 0, z)) - Vector(eye)).normalized()
                rays += 1
                for _ in range(12):
                    hit, normal, i, _far = tree.ray_cast(at, way)
                    if i is None or normal.dot(way) <= 1e-4:
                        break
                    if cut[i] != "sprig":  # a needle card has gaps anyway
                        seen[made[i]] += 1
                    at = hit + way * 1e-4
    print("BACKS", name, f"{sum(seen.values()) / rays:.2%}", "; ".join(f"{k} {n / rays:.2%}" for k, n in seen.most_common(9) if n / rays > 0.0003))
