"""Looks over finished houses for what a passer-by would call broken: things half through the snow on steps, holes in snow sheets, wires in the open air.

usage: tools/blender.sh -b --factory-startup -P tools/houses/scan.py -- NAME ...     (HOUSES_OUT: another folder than out/kit)
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
import kit

if "HOUSES_OUT" in os.environ:
    kit.KIT = Path(os.environ["HOUSES_OUT"])
DOWN = Vector((0, 0, -1))


def main() -> None:
    for name in sys.argv[sys.argv.index("--") + 1 :]:
        kit.fresh()
        me = kit.load(name).objects[f"{name}.near"].data
        info = json.loads((kit.KIT / f"{name}.json").read_text())
        me.calc_loop_triangles()
        v = np.array([p.co for p in me.vertices])
        t = np.array([q.vertices[:] for q in me.loop_triangles])
        mats = [m.name for m in me.materials]
        mat = np.array([mats[q.material_index] for q in me.loop_triangles])
        up = np.array([q.normal[2] for q in me.loop_triangles])
        said = []
        # Steps and stoops, looked at from straight above.
        whole = BVHTree.FromPolygons(v.tolist(), t.tolist())
        for s in info["solids"]:
            if "poly" not in s or not 0.05 < s["top"] < 1.4:
                continue
            p = np.array(s["poly"])
            (x0, y0), (x1, y1) = p.min(0) + 0.06, p.max(0) - 0.06
            if x1 - x0 < 0.2 or y1 - y0 < 0.05:
                continue
            seen, back = Counter(), 0
            n = 0
            for x in np.arange(x0, x1, 0.03):
                for y in np.arange(y0, y1, 0.03):
                    hit = whole.ray_cast(Vector((x, y, s["top"] + 0.35)), DOWN, 0.6)
                    n += 1
                    if hit[2] is not None:
                        seen[mat[hit[2]]] += 1
                        back += mat[hit[2]] == "snow" and up[hit[2]] < 0
            rest = {k: f"{c / n:.1%}" for k, c in seen.items() if k not in ("snow", "metal", "trim") and c / n > 0.002}
            if rest or back:
                said.append(f"step at {p.mean(0).round(2).tolist()} top {s['top']:.2f}: through the snow {rest}{f', {back} seen from behind' if back else ''}")
        # Sheets of snow: every one has a single outer edge; more edges are holes.
        snow = t[mat == "snow"]
        _, same = np.unique(np.round(v, 5), axis=0, return_inverse=True)
        same = same.ravel()
        e = np.sort(np.concatenate([same[snow][:, [0, 1]], same[snow][:, [1, 2]], same[snow][:, [2, 0]]]), axis=1)
        e = e[e[:, 0] != e[:, 1]]
        edge, met = np.unique(e, axis=0, return_counts=True)
        place = np.zeros((same.max() + 1, 3))
        place[same] = v
        root = np.arange(len(place))

        def find(i: int, root: np.ndarray = root) -> int:
            while root[i] != i:
                root[i] = root[root[i]]
                i = root[i]
            return i

        loops = np.arange(len(place))
        for a, b in edge:
            root[find(a)] = find(b)
        for a, b in edge[met == 1]:
            loops[find(a, loops)] = find(b, loops)
        rims = defaultdict(set)
        for a in {int(i) for i in edge[met == 1].ravel()}:
            rims[find(a)].add(find(a, loops))
        size = Counter(find(int(i)) for i in set(edge.ravel().tolist()))
        for k, r in rims.items():
            q = place[[i for i in range(len(place)) if find(i) == k]] if len(r) > 1 else None
            if q is not None and q[:, 2].min() < 1.45 and q[:, 2].max() < 1.6 and size[k] > 20 and np.ptp(q[:, 2]) < 0.25:
                said.append(f"flat sheet at {q.mean(0).round(2).tolist()} has {len(r)} edges")
        if (met > 2).any():
            said.append(f"{int((met > 2).sum())} snow edges shared by more than two faces")
        # Wires: green, outside; how far from the nearest thing that could hold them.
        hold = ~np.isin(mat, ("plastic", "ice", "lit"))
        frame = BVHTree.FromPolygons(v.tolist(), t[hold].tolist())
        wire = [np.array(b["at"]) for b in info["bulbs"]]
        inside = [(np.array(r["window"][0]), r) for r in info["rooms"]]
        loose = []
        for b, at in zip(info["bulbs"], wire, strict=True):
            if any(at[1] > w[1] and np.linalg.norm(at - w) < 6 for w, _ in inside):
                continue
            hit = frame.find_nearest(Vector(at))
            if hit[3] is not None and hit[3] > 0.17:
                loose.append((round(hit[3], 2), b["kind"], b["string"], at.round(2).tolist()))
        for k in sorted({q[2] for q in loose}):
            some = [q for q in loose if q[2] == k]
            said.append(f"string {k} ({some[0][1]}): {len(some)} bulbs in the air, up to {max(q[0] for q in some)} m, e.g. {max(some)[3]}")
        # Wires across a door: between the jambs, lower than the lintel, in front of the slab.
        near = v[np.unique(t[(mat == "wool") & (up > 0.9)])] if (mat == "wool").any() else np.empty((0, 3))
        mats_ = near[(near[:, 1] < 0.4) & (np.abs(near[:, 0]) < 0.6)]
        if len(mats_):
            z = mats_[:, 2].max()
            cross = [b for b, at in zip(info["bulbs"], wire, strict=True) if b["kind"] != "mini" and abs(at[0]) < 0.42 and z + 0.15 < at[2] < z + 1.95 and at[1] < mats_[:, 1].max() + 0.4 and at[1] > mats_[:, 1].min() - 0.1]
            if cross:
                said.append(f"{len(cross)} bulbs across the front door, e.g. {cross[0]['at']}")
        print(f"{name}: {'nothing' if not said else ''}", *said, sep="\n   " if said else "", flush=True)


main()
