"""Looks for two faces lying in one place, which light baking turns black and the page makes flicker.

usage: tools/blender.sh -b --factory-startup -P tools/houses/check.py -- NAME ...
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from mathutils import geometry
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
import os

import kit
from kit import fresh, load

if "HOUSES_OUT" in os.environ:
    kit.KIT = Path(os.environ["HOUSES_OUT"])

for name in sys.argv[sys.argv.index("--") + 1 :]:
    fresh()
    objects = load(name).objects
    for part in ("near", "far"):
        me = objects[f"{name}.{part}"].data
        me.calc_loop_triangles()
        v = [p.co.copy() for p in me.vertices]
        t = [tuple(q.vertices) for q in me.loop_triangles]
        mat = [me.materials[q.material_index].name for q in me.loop_triangles]
        tree = BVHTree.FromPolygons(v, t, epsilon=0.0)
        found: dict[tuple, list] = {}
        for i, q in enumerate(me.loop_triangles):
            if q.area < 2e-4 or mat[i] in ("needles", "snow"):
                continue
            a, b, c = (v[k] for k in t[i])
            for w in ((1 / 3, 1 / 3, 1 / 3), (0.6, 0.2, 0.2), (0.2, 0.6, 0.2), (0.2, 0.2, 0.6)):
                p = a * w[0] + b * w[1] + c * w[2]
                for _, n, j, _ in tree.find_nearest_range(p, 0.0004):
                    if j != i and n.dot(q.normal) > 0.999 and mat[j] not in ("needles", "snow") and geometry.intersect_point_tri(p, *(v[k] for k in t[j])):
                        key = tuple(sorted((mat[i], mat[j]))) + tuple(np.round(p, 0))
                        found.setdefault(key, []).append((round(q.area, 4), tuple(round(float(x), 3) for x in p)))
        worst = sorted(found.items(), key=lambda kv: -max(x[0] for x in kv[1]))
        print(f"{name}.{part}: {len(found)} places", *(f"\n   {k[0]}/{k[1]} {len(f)}x, e.g. {max(f)}" for k, f in worst[:14]), flush=True)
