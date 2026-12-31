"""The house's map for its light. tools/home/flatten.py lays every loose bit of surface out by itself with a gap round it; here thousands are strokes of a pen, stamps, labels, and the gaps took three quarters of the picture. So whatever is flat and smaller than
a hand shares one place with its neighbours in the same plane, as it lies in the world: for them a sheet as large as the group stands in while the map is made, and they are laid on it afterward."""

from __future__ import annotations

import bpy
import numpy as np
from flatten import roots
from flatten import unwrap as whole

SMALL, WIDE, CELL = 1.0e-2, 0.20, 0.25
"""Square metres and metres a bit may have to count as small; how large a group may be."""


def unwrap(ob: bpy.types.Object, size: int) -> None:
    me = ob.data
    polys, n = len(me.polygons), len(me.loops)
    start, total, mat = (np.empty(polys, np.int32) for _ in range(3))
    me.polygons.foreach_get("loop_start", start)
    me.polygons.foreach_get("loop_total", total)
    me.polygons.foreach_get("material_index", mat)
    vert, co, way, area = np.empty(n, np.int32), np.empty(len(me.vertices) * 3, np.float32), np.empty(polys * 3, np.float32), np.empty(polys, np.float32)
    me.loops.foreach_get("vertex_index", vert)
    me.vertices.foreach_get("co", co)
    me.polygons.foreach_get("normal", way)
    me.polygons.foreach_get("area", area)
    co, way = co.reshape(-1, 3).astype(float), way.reshape(-1, 3).astype(float)
    face = np.repeat(np.arange(polys), total)
    first = vert[start[face]]
    _, of = np.unique(roots(len(co), first, vert)[vert[start]], return_inverse=True)  # which bit a face belongs to
    k = of.max() + 1
    much = np.bincount(of, area, k)
    mean = np.stack([np.bincount(of, way[:, i] * area, k) for i in range(3)], -1) / np.maximum(much, 1e-12)[:, None]
    lo, hi = np.full((k, 3), 1e9), np.full((k, 3), -1e9)
    np.minimum.at(lo, of[face], co[vert])
    np.maximum.at(hi, of[face], co[vert])
    small = (much < SMALL) & (np.linalg.norm(mean, axis=1) > 0.995) & ((hi - lo).max(1) < WIDE)
    if small.sum() < 50:
        whole(ob, size)
        return
    # Groups: the same way they look, the same plane, the same square of it
    which = np.flatnonzero(small)
    nrm = mean[which] / np.linalg.norm(mean[which], axis=1)[:, None]
    axis = np.where(np.abs(nrm[:, 2:3]) < 0.9, np.array([[0.0, 0, 1]]), np.array([[0.0, 1, 0]]))
    u = np.cross(axis, nrm)
    u /= np.linalg.norm(u, axis=1)[:, None]
    w = np.cross(nrm, u)
    mid = (lo[which] + hi[which]) / 2
    flat = np.stack([(mid * q).sum(1) for q in (u, w, nrm)], -1)
    key = np.c_[np.round(nrm * 12), np.floor(flat[:, :2] / CELL), np.round(flat[:, 2] / 0.006)].astype(np.int64)
    _, lead, group = np.unique(key, axis=0, return_index=True, return_inverse=True)
    group = group.ravel()
    frame_u, frame_w = u[lead], w[lead]  # one frame for each group
    mine = np.full(k, -1)
    mine[which] = group
    loop = np.flatnonzero(mine[of[face]] >= 0)
    g = mine[of[face[loop]]]
    at = np.stack([(co[vert[loop]] * frame_u[g]).sum(1), (co[vert[loop]] * frame_w[g]).sum(1)], -1)
    many = len(lead)
    a, b = np.full((many, 2), 1e9), np.full((many, 2), -1e9)
    np.minimum.at(a, g, at)
    np.maximum.at(b, g, at)
    a, b = a - 0.0005, b + 0.0005
    depth = np.bincount(g, (co[vert[loop]] * np.cross(frame_u, frame_w)[g]).sum(1), many) / np.bincount(g, minlength=many)
    # A mesh without them, a sheet for each group at its end
    keep = np.flatnonzero(mine[of] < 0)
    corners = [vert[start[i] : start[i] + total[i]].tolist() for i in keep]
    corner = lambda x, y: frame_u * x[:, None] + frame_w * y[:, None] + np.cross(frame_u, frame_w) * depth[:, None]
    more = np.stack([corner(a[:, 0], a[:, 1]), corner(b[:, 0], a[:, 1]), corner(b[:, 0], b[:, 1]), corner(a[:, 0], b[:, 1])], 1).reshape(-1, 3)
    base = len(co)
    tmp = bpy.data.meshes.new("flat")
    tmp.from_pydata(np.vstack([co, more]).tolist(), [], corners + [[base + 4 * i + j for j in range(4)] for i in range(many)])
    for m in me.materials:
        tmp.materials.append(m)
    names = [m.name for m in tmp.materials]
    sheet = names.index("paper") if "paper" in names else 0
    tmp.polygons.foreach_set("material_index", np.r_[mat[keep], np.full(many, sheet, np.int32)].astype(np.int32))
    tile = np.empty(n * 2, np.float32)
    me.uv_layers["tile"].data.foreach_get("uv", tile)
    old = np.concatenate([np.arange(start[i], start[i] + total[i]) for i in keep])
    own = np.c_[np.c_[a[:, 0], b[:, 0], b[:, 0], a[:, 0]].ravel(), np.c_[a[:, 1], a[:, 1], b[:, 1], b[:, 1]].ravel()]
    tmp.uv_layers.new(name="tile").data.foreach_set("uv", np.vstack([tile.reshape(-1, 2)[old], own]).astype(np.float32).ravel())
    tmp.update()
    twin = bpy.data.objects.new(ob.name + "_flat", tmp)
    bpy.context.scene.collection.objects.link(twin)
    whole(twin, size)
    laid = np.empty(len(tmp.loops) * 2, np.float32)
    tmp.uv_layers["light"].data.foreach_get("uv", laid)
    laid = laid.reshape(-1, 2).astype(float)
    out = np.zeros((n, 2))
    out[old] = laid[: len(old)]
    quad = laid[len(old) :].reshape(-1, 4, 2)
    s = (at - a[g]) / (b - a)[g]
    out[loop] = quad[g, 0] + (quad[g, 1] - quad[g, 0]) * s[:, :1] + (quad[g, 3] - quad[g, 0]) * s[:, 1:]
    me.uv_layers.new(name="light").data.foreach_set("uv", out.astype(np.float32).ravel())
    me.uv_layers.active = me.uv_layers["tile"]
    bpy.data.objects.remove(twin)
    bpy.data.meshes.remove(tmp)
    print(f"  {small.sum()} small flat bits on {many} sheets", flush=True)


__all__ = ["unwrap"]
