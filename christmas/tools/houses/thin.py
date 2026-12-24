"""Thins what a room is furnished with, for the house as seen from the street. Rays from where people walk find out what of it can be seen through the window at all; triangles then go where the picture is.
Colours are part of the shape: stripes, borders and pictures keep theirs."""

from __future__ import annotations

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
from kit import Mesh

Kept = tuple[list, list, list, list, list, np.ndarray, int]
LEAVES = ("sprig", "needles", "tinsel")
"""A tree is hundreds of twigs: some of them go and the rest grow, for thinned twigs are only holes."""


def eyes_of(windows: np.ndarray, reach: tuple[float, ...] = (9.0, 14.0, 22.0)) -> np.ndarray:
    """Where somebody may stand and look in: windows (n, 4, 3), corners counterclockwise from outside, first the lower left."""
    q = windows[0]
    along = q[1] - q[0]
    along /= np.linalg.norm(along)
    out = np.array([along[1], -along[0], 0.0])
    mid = windows.mean((0, 1))
    at = [mid + out * r + along * r * s for r in reach for s in (-0.9, -0.45, 0.0, 0.45, 0.9)]
    return np.array([(p[0], p[1], 1.65) for p in at])


def sight(verts: np.ndarray, faces: list[tuple[int, ...]], windows: np.ndarray, eyes: np.ndarray, rays: int = 2200) -> np.ndarray:
    """How many rays from the eyes through the windows end on each face."""
    tree = BVHTree.FromPolygons([Vector(p) for p in verts], faces)
    rng = np.random.default_rng(5)
    hits = np.zeros(len(faces), int)
    size = np.array([np.linalg.norm(q[1] - q[0]) * np.linalg.norm(q[3] - q[0]) for q in windows])
    for eye in eyes:
        which = rng.choice(len(windows), rays, p=size / size.sum())
        u, v = rng.random((rays, 1)), rng.random((rays, 1))
        p = windows[which, 0] + (windows[which, 1] - windows[which, 0]) * u + (windows[which, 3] - windows[which, 0]) * v
        d = p - eye
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        for a, b in zip(p, d):
            start = Vector(a)
            for _ in range(4):  # what is seen from behind is not drawn: through it
                at, n, i, _ = tree.ray_cast(start, Vector(b))
                if i is None:
                    break
                if n.dot(Vector(b)) < 0:
                    hits[i] += 1
                    break
                start = at + Vector(b) * 0.002
    return hits


def thinned(m: Mesh, kept: Kept, most: int, windows: np.ndarray | None = None, reach: tuple[float, ...] = (9.0, 14.0, 22.0)) -> None:
    """Adds at most about `most` triangles of a room to m. Whatever gives light stays."""
    faces, uvs, mats, tints, smooth, verts, base = kept
    faces = [tuple(i - base for i in f) for f in faces]
    if windows is None:  # somebody who knows nothing of windows: its front is where y is least
        lo, hi = verts.min(0), verts.max(0)
        windows = np.array([[(lo[0], lo[1], lo[2] + 0.5), (hi[0], lo[1], lo[2] + 0.5), (hi[0], lo[1], hi[2]), (lo[0], lo[1], hi[2])]])
    eyes = eyes_of(windows, reach)
    # What faces away from every eye is not drawn there: it goes first, and costs nothing.
    mid = np.array([verts[list(f)].mean(0) for f in faces])
    normal = np.zeros_like(mid)
    for k, f in enumerate(faces):
        q = verts[list(f)]
        for i in range(1, len(f) - 1):
            normal[k] += np.cross(q[i] - q[0], q[i + 1] - q[0])
    front = ((eyes[None] - mid[:, None]) * normal[:, None]).sum(-1).max(1) > 0
    glows = np.array([k in ("lit", "screen") for k in mats])
    rows = np.flatnonzero(front | glows)
    faces, uvs, mats, tints, smooth = ([q[k] for k in rows] for q in (faces, uvs, mats, tints, smooth))
    hits = sight(verts, faces, windows, eyes)

    # Pieces that hang together, by corners in the same place.
    _, same = np.unique(np.round(verts, 4), axis=0, return_inverse=True)
    same = same.ravel()
    root = np.arange(same.max() + 1)

    def find(i: int) -> int:
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for f in faces:
        a = find(same[f[0]])
        for i in f[1:]:
            root[find(same[i])] = a
    piece = np.array([find(same[f[0]]) for f in faces])
    ids, of = np.unique(piece, return_inverse=True)
    n = len(ids)
    count = np.bincount(of, [len(f) - 2 for f in faces], n).astype(int)
    seen = np.bincount(of, hits, n)
    lo, hi = np.full((n, 3), 1e9), np.full((n, 3), -1e9)
    for f, p in zip(faces, of):
        lo[p], hi[p] = np.minimum(lo[p], verts[list(f)].min(0)), np.maximum(hi[p], verts[list(f)].max(0))
    size = np.linalg.norm(hi - lo, axis=1)
    lit = np.bincount(of, [k in ("lit", "screen") for k in mats], n) > 0
    leafy = np.bincount(of, [k in LEAVES for k in mats], n) > 0
    all_rows = [(faces[k], uvs[k], mats[k], tints[k], smooth[k]) for k in range(len(faces))]
    where = [np.flatnonzero(of == p) for p in range(n)]
    pick = lambda which: [all_rows[k] for p in which for k in where[p]]

    # Walls, floor, ceiling: joined where they are one colour in one plane.
    shell = [p for p in range(n) if size[p] > 2.2 and count[p] > 2 and not lit[p] and not leafy[p] and seen[p] > 0]
    shell = [p for p in shell if np.ptp([normal[rows[k]] / max(np.linalg.norm(normal[rows[k]]), 1e-12) for k in where[p]], axis=0).max() < 0.02]
    spent = less(m, verts, pick(shell), flat=True) if shell else 0
    rest = [p for p in range(n) if p not in set(shell) and (seen[p] >= 4 or lit[p] and (seen[p] or size[p] > 0.2))]
    # Twigs: those most seen, grown to cover for the others.
    twigs = sorted((p for p in rest if leafy[p]), key=lambda p: -seen[p])
    others = [p for p in rest if not leafy[p]]
    left, total = most - spent, sum(seen[p] for p in rest) or 1
    if twigs:
        share = min(left * 0.4, max(left * 0.12, left * 1.3 * sum(seen[p] for p in twigs) / total))
        big = [p for p in twigs if count[p] > 80]  # the dark mass inside a tree
        spent += less(m, verts, pick(big), min(1.0, share * 0.35 / sum(count[p] for p in big))) if big else 0
        chosen, used = [], 0
        for p in (q for q in twigs if count[q] <= 80):
            if used + count[p] > share * (0.65 if big else 1):
                break
            chosen.append(p)
            used += count[p]
        grow = min(1.55, (sum(seen[p] for p in twigs) / max(1, sum(seen[p] for p in chosen))) ** 0.5)
        for p in chosen:
            c = (lo[p] + hi[p]) / 2
            put(m, c + (verts - c) * grow, pick([p]))
        spent += used
    # Plain things whole, rich ones by how much of the picture they are.
    left = most - spent
    plain = sorted((p for p in others if count[p] <= 14), key=lambda p: -seen[p])
    used, whole = 0, []
    for p in plain:
        if used + count[p] > left * 0.55 and not lit[p]:
            continue
        whole.append(p)
        used += count[p]
    put(m, verts, pick(whole))
    rich, left = [p for p in others if count[p] > 14], left - used
    for _ in range(4):  # those that would get less than a shape needs are left out, and theirs goes to the others
        want = {p: seen[p] ** 0.6 + 2 * lit[p] for p in rich}
        k = left / max(1e-9, sum(want.values()))
        rich = [p for p in rich if want[p] * k >= 6 or lit[p]]
    want = {p: seen[p] ** 0.6 + 2 * lit[p] for p in rich}
    # What one thing cannot use the others may have.
    k = left / max(1e-9, sum(want.values()))
    for _ in range(6):
        got = sum(min(count[p], want[p] * k) for p in rich)
        k *= min(1.6, left / max(got, 1e-9))
    steps: dict[int, list[int]] = {}
    for p in rich:
        ratio = min(1.0, max(6.0, want[p] * k) / count[p])
        steps.setdefault(round(-np.log2(ratio) * 2), []).append(p)
    for step, which in sorted(steps.items()):
        if step <= 0:
            put(m, verts, pick(which))
        else:
            less(m, verts, pick(which), 2 ** (-step / 2))


def less(m: Mesh, verts: np.ndarray, rows: list[tuple], ratio: float = 1.0, flat: bool = False) -> int:
    """Adds faces to m with corners taken away: a share of them, or (flat) those inside a plane and one colour. Gives the number of triangles added."""
    sub = Mesh()
    put(sub, verts, rows)
    ob = sub.object("thin")
    bpy.context.scene.collection.objects.link(ob)
    kinds = [s.name for s in ob.data.materials]
    if flat:  # one slot for each colour, or a border would melt into its wall
        dye = [(mat, *np.round(np.asarray(t).mean(0)[:3] * 60).astype(int)) for _, _, mat, t, _ in rows]
        slots = {d: i for i, d in enumerate(dict.fromkeys(dye))}
        kinds = [d[0] for d in slots]
        ob.data.materials.clear()
        for i, d in enumerate(slots):
            ob.data.materials.append(bpy.data.materials.new(f"slot{i}"))
        ob.data.polygons.foreach_set("material_index", [slots[d] for d in dye])
    weld = ob.modifiers.new("weld", "WELD")
    weld.merge_threshold = 0.0005
    mod = ob.modifiers.new("less", "DECIMATE")
    if flat:
        mod.decimate_type, mod.angle_limit, mod.delimit = "DISSOLVE", 0.03, {"MATERIAL"}
    else:
        mod.ratio = ratio
    me = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    v = np.array([p.co for p in me.vertices])
    uv, tint = me.uv_layers["tile"].data, me.color_attributes["tint"].data
    out = [(tuple(p.vertices), np.array([uv[i].uv for i in p.loop_indices]), kinds[p.material_index], np.array([tint[i].color for i in p.loop_indices]), p.use_smooth) for p in me.polygons]
    # Thinning now and then throws a corner far away: no face may leave the room or be longer than anything that was in it.
    was = verts[sorted({i for f, *_ in rows for i in f})]
    low, high = was.min(0) - 0.01, was.max(0) + 0.01
    longest = max(float(np.linalg.norm(np.ptp(verts[list(f)], axis=0))) for f, *_ in rows)
    limit = 1e9 if flat else max(0.45, longest * 1.3)
    out = [r for r in out if (v[list(r[0])] >= low).all() and (v[list(r[0])] <= high).all() and np.linalg.norm(np.ptp(v[list(r[0])], axis=0)) <= limit]
    put(m, v, out)
    data = ob.data
    ob.to_mesh_clear()
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(data)
    return sum(len(f) - 2 for f, *_ in out)


def put(m: Mesh, verts: np.ndarray, rows: list[tuple]) -> None:
    """Faces with everything they carry, placed as they are: they have been through a frame already."""
    if not rows:
        return
    used = sorted({i for f, *_ in rows for i in f})
    index = {i: k + m.count for k, i in enumerate(used)}
    m.verts.append(verts[used])
    m.count += len(used)
    for f, uv, mat, tint, smooth in rows:
        m.faces.append(tuple(index[i] for i in f))
        m.uvs.append(np.asarray(uv))
        m.mats.append(mat)
        m.tints.append(np.asarray(tint))
        m.smooth.append(smooth)
