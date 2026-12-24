"""tools/houses/unwrap.py for the inside of a house: the same, but walls at eye height are worth more than ceilings and undersides. Tubes, sheets and lathes come with a layout that does not overlap (their `tile` map): they keep it, one island each,
where a projection would shatter them. Everything else is projected. Then each island gets the room its place in the picture deserves, and all are packed."""

from __future__ import annotations

import math

import bpy
import numpy as np

GUTTER = 3.0
"""Texels between islands. The house has some 17,000 of them, mostly the faces of small things: at 4 the gaps took more of the picture than the house."""
WORTH = {"shingle": 0.25, "carpet": 0.6, "needles": 0.5, "sprig": 0.42, "metal": 0.8, "plastic": 0.8, "glass_dark": 0.3, "rubber": 0.4, "ice": 0.6, "concrete": 0.7}
"""Texels along a metre against the rest, by material."""


def roots(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Which of n things hang together when a[i] is tied to b[i]: the smallest number in each group."""
    r = np.arange(n)
    while True:
        low = np.minimum(r[a], r[b])
        new = r.copy()
        np.minimum.at(new, a, low)
        np.minimum.at(new, b, low)
        new = new[new]
        if (new == r).all():
            return r
        r = new


def same_corner(vert: np.ndarray, uv: np.ndarray, isle: np.ndarray) -> np.ndarray:
    """A number for each corner, the same where two faces of an island meet in one place on the map."""
    _, same = np.unique(np.concatenate([np.stack([isle, vert], 1).astype(np.int64), np.round(uv * 4e4).astype(np.int64)], 1), axis=0, return_inverse=True)
    return same.ravel()


def unwrap(ob: bpy.types.Object, size: int) -> None:
    me = ob.data
    n, polys = len(me.loops), len(me.polygons)
    tile, vert = np.empty(n * 2, np.float32), np.empty(n, np.int32)
    me.uv_layers["tile"].data.foreach_get("uv", tile)
    me.loops.foreach_get("vertex_index", vert)
    tile = tile.reshape(-1, 2)
    if not np.isfinite(tile).all():
        raise SystemExit(f"{ob.name}: a tile map that is not a number")
    start, total, mat = (np.empty(polys, np.int32) for _ in range(3))
    me.polygons.foreach_get("loop_start", start)
    me.polygons.foreach_get("loop_total", total)
    me.polygons.foreach_get("material_index", mat)
    co, normal = np.empty(len(me.vertices) * 3, np.float32), np.empty(polys * 3, np.float32)
    me.vertices.foreach_get("co", co)
    me.polygons.foreach_get("normal", normal)
    co, normal = co.reshape(-1, 3), normal.reshape(-1, 3)
    face = np.repeat(np.arange(polys), total)
    first = start[face]

    def islands(uv: np.ndarray) -> np.ndarray:
        """Island of each face: corners that share a vertex and a place on the map."""
        key = np.concatenate([vert[:, None].astype(np.int64), np.round(uv * 4e4).astype(np.int64)], 1)
        _, same = np.unique(key, axis=0, return_inverse=True)
        same = same.ravel()
        r = roots(same.max() + 1, same[first], same)
        return r[same[start]]

    isle = islands(tile)
    # A laid-out island bends (its faces look different ways) and is as large on the map as in the world, without lying over itself.
    after = np.where(np.arange(n) + 1 < first + total[face], np.arange(n) + 1, first)
    cross = lambda p: np.bincount(face, (p[:, 0] * p[after][:, 1] - p[after][:, 0] * p[:, 1]), polys) / 2
    signed = cross(tile)
    ids, of = np.unique(isle, return_inverse=True)
    count = np.bincount(of)
    mean = np.stack([np.bincount(of, normal[:, k]) / count for k in range(3)], -1)
    bends = (np.linalg.norm(mean, axis=1) < 0.999) & (count > 1)
    turned = np.bincount(of, signed <= 1e-9) / count
    real = np.empty(polys, np.float32)
    me.polygons.foreach_get("area", real)
    fair = np.bincount(of, np.abs(signed)) > 0.4 * np.bincount(of, real)
    own = (bends & ((turned < 0.02) | (turned > 0.98)) & fair)[of]

    layer = me.uv_layers.new(name="light")
    me.uv_layers.active = layer
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    me.polygons.foreach_set("select", ~own)
    me.update()
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.context.tool_settings.mesh_select_mode = (False, False, True)
    if not own.all():
        bpy.ops.uv.smart_project(angle_limit=math.radians(50), island_margin=0)
    bpy.ops.object.mode_set(mode="OBJECT")
    uv = np.empty(n * 2, np.float32)
    me.uv_layers["light"].data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2).astype(float)
    uv[own[face]] = tile[own[face]]
    # Every island to its true size times its worth, apart from the others so that none touch by chance.
    isle = np.where(own, isle, islands(uv.astype(np.float32)) + n)
    ids, of = np.unique(isle, return_inverse=True)
    names = [m.name for m in me.materials]
    worth = np.array([WORTH.get(k, 1.0) for k in names])[mat]
    height = np.bincount(face, co[vert][:, 2], polys) / total
    worth = worth * np.where(normal[:, 2] < -0.9, np.where(height > 2.6, 0.5, 0.35), 1.0)  # ceilings hold soft light only, undersides nobody sees
    scale = np.sqrt(np.bincount(of, real) / np.maximum(np.bincount(of, np.abs(cross(uv))), 1e-12)) * np.bincount(of, worth * real) / np.maximum(np.bincount(of, real), 1e-12)
    many = np.bincount(of[face])
    mid = np.stack([np.bincount(of[face], uv[:, k]) / many for k in range(2)], -1)
    # Strips narrower than a few texels (sashes, glazing bars, casings) would only hold what bleeds in from beside them: they get more.
    along = np.linalg.norm(uv[after] - uv, axis=1) * scale[of[face]]
    ends = np.sort(np.stack([same_corner(vert, uv, of[face]), same_corner(vert, uv, of[face])[after]], 1), axis=1)
    _, edge, met = np.unique(ends, axis=0, return_inverse=True, return_counts=True)
    rim = np.bincount(of[face], along * (met[edge.ravel()] == 1), len(ids))
    broad = 2 * np.bincount(of, real) / np.maximum(rim, 1e-9)
    texel = math.sqrt(real.sum() / 0.5) / size
    bars = np.bincount(of, np.isin(mat, [k for k, q in enumerate(names) if q in ("trim", "paint")])) > 0
    scale = scale * np.where(bars, np.clip(3.0 * texel / np.maximum(broad, 1e-9), 1.0, 2.2), 1.0)
    grid = np.stack([np.arange(len(ids)) % 200, np.arange(len(ids)) // 200], -1) * 2.0
    uv = (uv - mid[of[face]]) * scale[of[face]][:, None]
    uv = uv * math.sqrt(0.55 / np.abs(cross(uv)).sum()) + grid[of[face]]  # about as large as they will end up: the margin is meant against that
    me.uv_layers["light"].data.foreach_set("uv", uv.astype(np.float32).ravel())
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(margin=GUTTER / size, margin_method="ADD", rotate=True)
    bpy.ops.object.mode_set(mode="OBJECT")
    out = np.empty(n * 2, np.float32)
    me.uv_layers["light"].data.foreach_get("uv", out)
    out = out.reshape(-1, 2)
    if out.min() < -1e-4 or out.max() > 1.0001:
        raise SystemExit(f"{ob.name}: the light map runs outside its picture ({out.min(0)}, {out.max(0)})")
    used = np.abs(cross(out.astype(float))).sum()
    print(f"  {ob.name}: {len(ids)} islands, {used:.0%} of the picture used, {size * math.sqrt(used / real.sum()):.0f} texels a metre over {real.sum():.0f} m2", flush=True)
    me.uv_layers.active = me.uv_layers["tile"]
