"""Thins what a room is furnished with, for the house as seen from the street: small things go, large ones lose corners."""

from __future__ import annotations

import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
from kit import Mesh

Kept = tuple[list, list, list, list, list, np.ndarray, int]


def thinned(m: Mesh, kept: Kept, most: int) -> None:
    """Adds at most about `most` triangles of a room to m. Whatever gives light stays."""
    faces, uvs, mats, tints, smooth, verts, base = kept
    faces = [tuple(i - base for i in f) for f in faces]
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
    piece = [find(same[f[0]]) for f in faces]
    lo, hi, count, lit = {}, {}, {}, set()
    for f, p, mat in zip(faces, piece, mats):
        v = verts[list(f)]
        lo[p] = np.minimum(lo.get(p, v[0]), v.min(0))
        hi[p] = np.maximum(hi.get(p, v[0]), v.max(0))
        count[p] = count.get(p, 0) + len(f) - 2
        if mat in ("lit", "screen"):
            lit.add(p)
    size = {p: float(np.linalg.norm(hi[p] - lo[p])) + (1.5 if p in lit else 0) for p in lo}
    order = sorted(size, key=lambda p: -size[p])
    # Walls, floor and ceiling keep their shape: only what lies in one plane is joined.
    shell = {p for p in order if float(np.linalg.norm(hi[p] - lo[p])) > 2.3 and count[p] > 2 and p not in lit}
    spent = less(m, verts, [(faces[k], uvs[k], mats[k], tints[k], smooth[k]) for k, p in enumerate(piece) if p in shell], flat=True) if shell else 0
    # Plain large faces next, whole; then the large rich pieces, thinned to share what is left.
    plain = [p for p in order if count[p] <= 12 and size[p] > 0.28 and p not in shell]
    keep = set()
    for p in plain:
        if spent + count[p] > most * 0.65:
            break
        keep.add(p)
        spent += count[p]
    rich = [p for p in order if count[p] > 12 and size[p] > 0.32 and p not in shell]
    rows = [k for k, p in enumerate(piece) if p in keep]
    put(m, verts, [(faces[k], uvs[k], mats[k], tints[k], smooth[k]) for k in rows])
    total = sum(count[p] for p in rich)
    if not total:
        return
    chosen = set(rich)
    less(m, verts, [(faces[k], uvs[k], mats[k], tints[k], smooth[k]) for k, p in enumerate(piece) if p in chosen], max(0.02, min(1.0, (most - spent) / total)))


def less(m: Mesh, verts: np.ndarray, rows: list[tuple], ratio: float = 1.0, flat: bool = False) -> int:
    """Adds faces to m with corners taken away: a share of them, or (flat) those inside a plane. Gives the number of triangles added."""
    sub = Mesh()
    put(sub, verts, rows)
    ob = sub.object("thin")
    bpy.context.scene.collection.objects.link(ob)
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
    out = [(tuple(p.vertices), np.array([uv[i].uv for i in p.loop_indices]), me.materials[p.material_index].name, np.array([tint[i].color for i in p.loop_indices]), p.use_smooth) for p in me.polygons]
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
