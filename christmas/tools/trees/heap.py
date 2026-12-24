"""Triangles for trees: tens of thousands at a time, so in arrays, with their own normals, and with the openness of every corner worked out by shooting rays.

`Heap` stands in for kit's `Mesh` inside an `Asset`. Everything put in is a triangle. Normals are given or worked out for each call, and kept as custom normals.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
from kit import KIT, PALETTE, Asset, Mesh, material, tris
from palette import ORDER

UP = np.array([0.0, 0, 1])
LIT, GLOW = list(PALETTE).index("lit"), 0.4
"""The star at the top is the one thing that gives light by itself: there alpha is strength over 8, as everywhere in the kit."""


__all__ = ["ORDER", "PALETTE", "UP", "Asset", "Heap", "dome", "mound", "quads", "ribbon", "save", "tube", "unit"]


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def quads(rows: int, across: int) -> np.ndarray:
    """Triangles of a sheet of rows by across corners. Outside is where along the row crossed with from row to row points."""
    j, i = np.meshgrid(np.arange(rows - 1), np.arange(across - 1), indexing="ij")
    a = (j * across + i).ravel()
    return np.concatenate([np.stack([a, a + 1, a + across + 1], -1), np.stack([a, a + across + 1, a + across], -1)])


class Heap(Mesh):
    def __init__(self) -> None:
        super().__init__()
        self.t: list[np.ndarray] = []
        self.tint: list[np.ndarray] = []
        self.normal: list[np.ndarray] = []
        self.uv: list[np.ndarray] = []
        self.mat: list[np.ndarray] = []

    def put(self, verts: np.ndarray, faces: np.ndarray, mat: str, tint: np.ndarray | float = 0.5, uv: np.ndarray | None = None, normal: np.ndarray | None = None) -> None:
        """verts (n, 3), faces (m, 3) counterclockwise from outside. tint: a number, a colour, or one for each corner. uv: metres; left out, laid on from the side it faces most."""
        v, f = np.asarray(verts, float), np.asarray(faces, int)
        c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        keep = np.linalg.norm(c, axis=1) > 1e-8
        f, c = f[keep], c[keep]
        if not len(f):
            return
        if normal is None:
            normal = np.zeros_like(v)
            for k in range(3):
                np.add.at(normal, f[:, k], c)
        if uv is None:
            uv = np.stack([v[:, 0] + v[:, 1] * 0.7, v[:, 2] + v[:, 1] * 0.7], -1) if mat != "snow" else v[:, :2] + v[:, 2:] * 0.4
        t = np.asarray(tint, float)
        t = np.broadcast_to(t if t.ndim else np.full(3, float(t)), (len(v), 3))
        self.t.append(f + self.count)
        self.verts.append(v)
        self.tint.append(np.array(t))
        self.normal.append(unit(normal))
        self.uv.append(np.asarray(uv, float))
        self.mat.append(np.full(len(f), list(PALETTE).index(mat)))
        self.count += len(v)
        self.faces.append(())  # `Asset.save` only asks whether there are any.

    @property
    def triangles(self) -> int:
        return sum(len(t) for t in self.t)

    def whole(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return np.vstack(self.verts), np.vstack(self.t), np.vstack(self.normal), np.concatenate(self.mat)

    def object(self, name: str) -> bpy.types.Object:
        v, f, n, m = self.whole()
        tint, uv = np.vstack(self.tint), np.vstack(self.uv)
        alpha = getattr(self, "open", np.ones(len(v)))
        me = bpy.data.meshes.new(name)
        me.from_pydata(v, [], f)
        numbers = list(dict.fromkeys(m.tolist()))
        for k in numbers:
            me.materials.append(material(list(PALETTE)[k]))
        me.polygons.foreach_set("material_index", np.searchsorted(np.sort(numbers), m) if numbers == sorted(numbers) else np.array([numbers.index(k) for k in m]))
        me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
        c = f.ravel()
        me.uv_layers.new(name="tile").data.foreach_set("uv", uv[c].astype(np.float32).ravel())
        rgba = np.clip(np.c_[tint, alpha][c], 0, 1).astype(np.float32)
        rgba[np.repeat(m == LIT, 3), 3] = GLOW
        me.color_attributes.new("tint", "FLOAT_COLOR", "CORNER").data.foreach_set("color", rgba.ravel())
        me.update()
        me.normals_split_custom_set(n[c].tolist())
        return bpy.data.objects.new(name, me)


def openness(a: Asset, levels: list[Heap], rays: int = 28, reach: float = 5.0, seed: int = 0) -> None:
    """How much of the open air each corner of the near tree sees over the side it faces, 0 to 1. The thinner levels take it from the nearest corners of the near one."""
    v, f, n, m = a.near.whole()
    if a.name not in _lit:
        solid = m != LIT
        tree = BVHTree.FromPolygons(v.tolist(), f[solid].tolist())
        rng = np.random.default_rng(seed)
        z = 1 - 2 * (np.arange(rays) + 0.5) / rays
        turn = np.arange(rays) * 2.399963
        ball = np.stack([np.sqrt(1 - z * z) * np.cos(turn), np.sqrt(1 - z * z) * np.sin(turn), z], -1)
        spin = np.linalg.qr(rng.normal(size=(16, 3, 3)))[0]
        out = np.empty(len(v))
        cast = tree.ray_cast
        for i in range(len(v)):
            d = unit(ball @ spin[i % 16] + n[i] * 1.02)
            at = Vector(v[i] + n[i] * 0.012)
            much = 0.0
            for k in range(rays):
                far = cast(at, Vector(d[k]), reach)[3]
                much += 1.0 if far is None else (far / reach) ** 2
            out[i] = much / rays
        a.near.open = out
        _lit.add(a.name)
    for h in levels:
        w, _, wn, wm = h.whole()
        vm = np.zeros(len(v), int)
        vm[f.ravel()] = np.repeat(m, 3)
        hm = np.zeros(len(w), int)
        ht = np.vstack(h.t)
        hm[ht.ravel()] = np.repeat(wm, 3)
        h.open = np.ones(len(w))
        for k in np.unique(hm):
            own = np.flatnonzero(vm == k)
            if not len(own):
                continue
            kd = KDTree(len(own))
            for i in own:
                kd.insert(v[i], int(i))
            kd.balance()
            for i in np.flatnonzero(hm == k):
                near = [j for _, j, _ in kd.find_n(w[i], 6)]
                fit = np.maximum(0.05, n[near] @ wn[i])
                h.open[i] = float((a.near.open[near] * fit).sum() / fit.sum())
    # Where the mound at the foot runs out it must look like the ground, which knows nothing of the tree over it.
    for h in (a.near, *levels):
        z = np.vstack(h.verts)[:, 2]
        flat = np.clip(1 - z / 0.09, 0, 1) * (np.vstack(h.normal)[:, 2] > 0.6)
        h.open = h.open * (1 - flat) + flat


_lit: set[str] = set()


def save(a: Asset, speck: Heap | None, rays: int = 28) -> None:
    """What `Asset.save` writes, and with it NAME.speck, for 40 m and beyond."""
    openness(a, [h for h in (a.far, speck) if h is not None], rays)
    a.save()
    if speck is None:
        return
    ob = speck.object(f"{a.name}.speck")
    col = bpy.data.collections[a.name]
    col.objects.link(ob)
    path = KIT / f"{a.name}.json"
    info = json.loads(path.read_text())
    info["triangles"]["speck"] = tris(ob)
    path.write_text(json.dumps(info))
    bpy.data.libraries.write(str(KIT / f"{a.name}.blend"), {col}, fake_user=True, compress=True)
    print(f"{a.name}: speck {tris(ob)}", flush=True)


def tube(h: Heap, p: np.ndarray, r: np.ndarray, mat: str, sides: int, tint: np.ndarray | float = 0.5, lobes: np.ndarray | None = None, metres: float = 1.0, start: np.ndarray | None = None) -> None:
    """A round limb along the points, open at both ends, drawn to a point where r is 0. lobes: for each ring, how strongly its outline swells into roots.
    tint: a number, or a colour for each ring."""
    p, r = np.asarray(p, float), np.asarray(r, float)
    if len(p) < 2:
        return
    d = unit(np.gradient(p, axis=0))
    u = start if start is not None else np.cross(d[0], UP if abs(d[0][2]) < 0.9 else (1.0, 0, 0))
    a = np.arange(sides + 1) / sides * 2 * np.pi
    if sides == 3:
        r = r * 1.15
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    # The bark repeats a whole number of times round, so there is no seam.
    turns = max(1.0, round(2 * np.pi * float(r.max()) / metres)) * metres
    v, n, uv = [], [], []
    for i in range(len(p)):
        # With few sides, a corner points down and a flat side up, for snow to lie on.
        u = -UP if sides < 8 and abs(d[i][2]) < 0.93 else u
        u = unit(u - d[i] * (u @ d[i]))
        w = np.cross(d[i], u)
        ray = np.cos(a)[:, None] * u + np.sin(a)[:, None] * w
        k = 1.0 if lobes is None else 1 + lobes[i] * (np.maximum(0, np.cos(a * 5 + 1.1 * np.sin(a * 2 + 0.7))) ** 1.5 - 0.15)[:, None]
        v.append(p[i] + r[i] * k * ray)
        n.append(ray)
        uv.append(np.stack([np.arange(sides + 1) / sides * turns, np.full(sides + 1, run[i])], -1))
    t = np.asarray(tint, float)
    if t.ndim == 2:
        t = np.repeat(t, sides + 1, axis=0)
    h.put(np.vstack(v), quads(len(p), sides + 1), mat, t, np.vstack(uv), np.vstack(n))


def ribbon(h: Heap, p: np.ndarray, wide: np.ndarray, side: np.ndarray, mat: str, tint: np.ndarray | float = 0.5) -> None:
    """A flat strip along the points, ending in a point where wide is 0. To be drawn from both sides."""
    p = np.asarray(p, float)
    s = unit(side) * np.asarray(wide, float)[:, None] / 2
    v = np.empty((len(p) * 2, 3))
    v[0::2], v[1::2] = p - s, p + s
    k = np.arange(len(p) - 1) * 2
    f = np.concatenate([np.stack([k, k + 1, k + 3], -1), np.stack([k, k + 3, k + 2], -1)])
    t = np.asarray(tint, float)
    h.put(v, f, mat, np.repeat(t, 2, axis=0) if t.ndim == 2 else t)


def dome(h: Heap, at: np.ndarray, out: np.ndarray, size: float, thick: float, rng: np.random.Generator, sides: int = 8, rings: int = 3, stretch: np.ndarray | None = None) -> None:
    """A lump of snow stuck to something: a ragged cushion over `at`, bulging along `out`."""
    out = unit(out)
    a = unit(np.cross(out, UP if abs(out[2]) < 0.9 else (1.0, 0, 0)))
    b = np.cross(out, a)
    t = np.arange(sides) / sides * 2 * np.pi
    turn = rng.uniform(0, 6.28, 3)
    edge = 1 + 0.24 * np.sin(2 * t + turn[0]) + 0.18 * np.sin(3 * t + turn[1]) + 0.08 * np.sin(5 * t + turn[2])
    v = [at + out * thick]
    for k in range(1, rings + 1):
        q = k / rings
        ring = at + (np.cos(t) * edge * size * q)[:, None] * a + (np.sin(t) * edge * size * q * (1.0 if stretch is None else stretch))[:, None] * b
        ring = ring + out * (thick * (np.sqrt(max(0.0, 1 - q * q)) * (1 + 0.15 * rng.uniform(-1, 1)) - (0.35 if k == rings else 0)))
        v.extend(ring)
    f = [(0, 1 + i, 1 + (i + 1) % sides) for i in range(sides)]
    for k in range(rings - 1):
        o = 1 + k * sides
        for i in range(sides):
            j = (i + 1) % sides
            f += [(o + i, o + sides + i, o + sides + j), (o + i, o + sides + j, o + j)]
    h.put(np.array(v), np.array(f), "snow")


def mound(h: Heap, r: float, sides: int, seed: int) -> None:
    """Snow drawn up a little round the foot of a trunk of radius r, running out flat so that no edge shows on the ground."""
    a = np.arange(sides + 1) / sides * 2 * np.pi
    wave = 1 + 0.18 * np.sin(a * 2 + seed) + 0.10 * np.sin(a * 3 + 1)
    rows, normals = [], []
    for q, z, lean in ((r * 2.2 + 0.85, -0.05, 0.0), (r * 1.8 + 0.5, 0.025, 0.06), (r * 1.4 + 0.22, 0.085, 0.3), (r * 1.12 + 0.05, 0.17, 0.7), (r * 0.75, 0.25, 0.9)):
        lift = z * (1 + 0.4 * np.sin(a + seed)) if z > 0 else np.full(len(a), z)
        out = np.stack([np.cos(a), np.sin(a), np.zeros(len(a))], -1)
        rows.append(out * (q * wave)[:, None] + UP * lift[:, None])
        normals.append(unit(UP + out * lean))
    h.put(np.vstack(rows), quads(len(rows), sides + 1), "snow", 0.5, None, np.vstack(normals))
