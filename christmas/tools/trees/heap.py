"""Triangles for trees: tens of thousands at a time, so in arrays, with their own normals, and with the openness of every corner worked out by shooting rays.

`Heap` stands in for kit's `Mesh` inside an `Asset`. Everything put in is a triangle. Normals are given or worked out for each call, and kept as custom normals.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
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
LIT, SNOW, GLOW = list(PALETTE).index("lit"), list(PALETTE).index("snow"), 0.4
"""The star at the top is the one thing that gives light by itself: there alpha is strength over 8, as everywhere in the kit."""


__all__ = ["ORDER", "PALETTE", "UP", "Asset", "Heap", "bank", "crust", "dome", "lumps", "quads", "ribbon", "save", "sleeve", "snow_at", "streaks", "tube", "unit"]


GROUND = {"maple": (0.2, 0.25, 0.72), "oak": (0.2, 0.25, 0.72), "birch": (0.2, 0.17, 0.55), "snag": (0.2, 0.16, 0.5), "spruce": (0.2, 0.2, 1.0)}
"""Where the snow lies against a tree that tools/plan.py planted (FOOT there): how deep it stands in it, and the heap the ground makes at its foot, how high and how wide. The great spruce and the
little lit maple are things, not trees, and stand on it."""


def snow_at(name: str) -> tuple[float, float, float]:
    return GROUND.get(name.split("_")[0], (0.0, 0.0, 1.0))


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def quads(rows: int, across: int) -> np.ndarray:
    """Triangles of a sheet of rows by across corners. Outside is where along the row crossed with from row to row points."""
    j, i = np.meshgrid(np.arange(rows - 1), np.arange(across - 1), indexing="ij")
    a = (j * across + i).ravel()
    return np.concatenate([np.stack([a, a + 1, a + across + 1], -1), np.stack([a, a + across + 1, a + across], -1)])


def lumps(p: np.ndarray, size: float, seed: int) -> np.ndarray:
    """Noise in space, about -1 to 1, with lumps of about this size."""
    rng = np.random.default_rng(seed)
    k = rng.normal(size=(6, p.shape[-1]))
    k *= (6.28 / size / np.linalg.norm(k, axis=1) * rng.uniform(0.75, 1.3, 6))[:, None]
    return np.sin(p @ k.T + rng.uniform(0, 6.28, 6)).sum(-1) / 2.6


class Heap(Mesh):
    def __init__(self) -> None:
        super().__init__()
        self.inside: list[np.ndarray | None] = []
        """For what was put in with its own: how far each corner is from being eaten away, see `rims`."""
        self.t: list[np.ndarray] = []
        self.tint: list[np.ndarray] = []
        self.normal: list[np.ndarray] = []
        self.uv: list[np.ndarray] = []
        self.mat: list[np.ndarray] = []

    def put(self, verts: np.ndarray, faces: np.ndarray, mat: str, tint: np.ndarray | float = 0.5, uv: np.ndarray | None = None, normal: np.ndarray | None = None, inside: np.ndarray | None = None, wound: bool = False) -> None:
        """verts (n, 3), faces (m, 3) counterclockwise from outside. tint: a number, a colour, or one for each corner. uv: metres; left out, laid on from the side it faces most. wound: the way its
        faces run is meant, whatever its normals say: what stands about is drawn from its front only (solids.ts), and a spray over one's head is lit from above and seen from below."""
        v, f = np.asarray(verts, float), np.asarray(faces, int)
        c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        keep = np.linalg.norm(c, axis=1) > 1e-8
        f, c = f[keep], c[keep]
        if not len(f):
            return
        if normal is not None:
            # The page takes a face's outside from the way its corners run: never let that and its normals disagree.
            if not wound:
                wrong = (c * np.asarray(normal, float)[f].sum(1)).sum(1) < 0
                f[wrong] = f[wrong][:, ::-1]
        else:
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
        self.inside.append(inside)
        self.count += len(v)
        self.faces.append(())  # `Asset.save` only asks whether there are any.

    @property
    def triangles(self) -> int:
        return sum(len(t) for t in self.t)

    def whole(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return np.vstack(self.verts), np.vstack(self.t), np.vstack(self.normal), np.concatenate(self.mat)

    crumble = 0.04
    """How far in from the rim of a lump of snow the page may break it up into grains, metres."""

    def rims(self) -> None:
        """Blue in the tint of snow says how far inside its lump a corner lies: 0 at the rim, 0.5 from `crumble` inward, or, in a lump too small for that, at its middle. What has no inner
        corner at all (slivers for the distance) is 0.5 throughout, or nothing of it would be left. Snow that comes with an `inside` of its own (0 to 1) keeps that: thin snow is painted low all over, and
        the page breaks it up into a dusting."""
        at = 0
        for v, f, mat, tint, own_ in zip(self.verts, self.t, self.mat, self.tint, self.inside):
            f, at = f - at, at + len(v)
            if mat[0] != SNOW:
                continue
            if own_ is not None:
                tint[:, 2] = 0.5 * np.clip(own_, 0, 1)
                continue
            edge = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
            edge, many = np.unique(edge, axis=0, return_counts=True)
            rim = edge[many == 1]
            lump = np.arange(len(v))
            while True:
                least = np.minimum(lump[edge[:, 0]], lump[edge[:, 1]])
                new = lump.copy()
                np.minimum.at(new, edge[:, 0], least)
                np.minimum.at(new, edge[:, 1], least)
                if (new == lump).all():
                    break
                lump = new
            tint[:, 2] = 0.5
            for k in np.unique(lump[rim[:, 0]]):
                own, e = np.flatnonzero(lump == k), rim[lump[rim[:, 0]] == k]
                a, ab = v[e[:, 0]], v[e[:, 1]] - v[e[:, 0]]
                ap = v[own][:, None] - a
                t = np.clip((ap * ab).sum(2) / np.maximum((ab**2).sum(1), 1e-12), 0, 1)
                d = np.linalg.norm(ap - t[..., None] * ab, axis=2).min(1)
                d[np.isin(own, e)] = 0
                if d.max() > 1e-4:
                    x = np.clip(d / min(self.crumble, d.max()), 0, 1)
                    tint[own, 2] = 0.5 * x * x * (3 - 2 * x)

    def object(self, name: str) -> bpy.types.Object:
        v, f, n, m = self.whole()
        self.rims()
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
        # Corners a few centimetres apart that look the same way see the same: each such knot of them is asked once.
        vm = np.zeros(len(v), int)
        vm[f.ravel()] = np.repeat(m, 3)
        cell = 0.035 if len(v) < 60000 else 0.05
        key = np.c_[np.round(v / cell).astype(int), np.round(n * 1.2).astype(int), vm]
        _, first, knot = np.unique(key, axis=0, return_index=True, return_inverse=True)
        out = np.empty(len(first))
        cast = tree.ray_cast
        leaf = (m[solid] == list(PALETTE).index("sprig")).tolist()
        for o, i in enumerate(first):
            d = unit(ball @ spin[i % 16] + n[i] * 1.02)
            at = Vector(v[i] + n[i] * 0.012)
            much = 0.0
            for k in range(rays):
                _, _, face, far = cast(at, Vector(d[k]), reach)
                # Half of a cut-out spray is air.
                much += 1.0 if far is None else max((far / reach) ** 2, 0.42 if leaf[face] else 0.0)
            out[o] = much / rays
        a.near.open = out[knot.ravel()]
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


def sleeve(h: Heap, p: np.ndarray, r: np.ndarray, top: float, mat: str, tint: np.ndarray, ridge: float, deep: float, roots: float, rng: np.random.Generator, metres: float = 1.0, ground: float = 0.0) -> None:
    """The lowest part of a trunk, up to the height `top`, with bark one can see the relief of: ridges that wander, part and break off, and roots that swell out softly. It ends a little
    inside the plainer limb that goes on from there. ridge: metres from one to the next, deep: how high they stand, roots: how far the foot swells, against its radius; ground: how high up it the snow lies."""
    low = float(p[0, 2])
    z = np.r_[low, ground - 0.08, np.linspace(ground, ground + 0.4, 5), np.arange(ground + 0.4, top - 0.05, 0.16)[1:], top]
    at = np.stack([np.interp(z, p[:, 2], p[:, k]) for k in range(3)], -1)
    g = np.interp(z, p[:, 2], r)
    many = int(np.clip(round(2 * np.pi * float(np.interp(0.8, p[:, 2], r)) / ridge), 7, 46))
    sides = many * 2
    a = np.arange(sides + 1) / sides * 2 * np.pi
    f = rng.uniform(0, 6.28, 8)
    knots = 3 + int(rng.integers(3))
    swell = 0.6 * np.cos(a * knots + f[0]) + 0.4 * np.cos(a * (knots - 1) + f[1])
    lone = rng.uniform(0.35, 1.0, sides)
    crest = np.where(np.arange(sides + 1) % 2 == 0, 1.0, 0.0) * lone[np.arange(sides + 1) % sides]
    turns = max(1.0, round(2 * np.pi * float(r.max()) / metres)) * metres
    v, t = [], []
    for i in range(len(z)):
        up = max(0.0, z[i] - ground)
        ends = np.clip((top - z[i]) / 0.35, 0, 1)
        broken = 0.62 + 0.38 * np.sin(z[i] * 7.3 + 5 * np.sin(a * 3 + f[2]) + f[3])
        height = crest * broken * deep * ends
        wander = ridge / g[i] * 0.45 * (np.sin(z[i] * 3.1 + 2 * np.sin(a * 2 + f[4])) + 0.5 * np.sin(z[i] * 7.7 + 3 * np.sin(a + f[5])))
        way = a + wander
        out = np.stack([np.cos(way), np.sin(way), 0 * a], -1)
        # Roots run out from under it: ribs that begin at the height of the knee and part from one another at the ground.
        spread = np.exp(-up / (0.12 + g[i] * 0.42))
        rib = np.maximum(0, np.cos(a * knots * 0.5 + f[0] + 0.5 * np.sin(a + f[1]))) ** 2.2
        wide = g[i] * (1 + roots * swell * spread + roots * 3.4 * rib * spread**1.5) + height - deep * 0.45 * ends - (0.05 * g[i] if i == len(z) - 1 else 0)
        v.append(at[i] + out * wide[:, None])
        t.append(tint[None] * (1 + ends * (0.85 * crest * broken - 0.28))[:, None])
    v = np.vstack(v)
    f3 = quads(len(z), sides + 1)
    n = np.zeros_like(v)
    c = np.cross(v[f3[:, 1]] - v[f3[:, 0]], v[f3[:, 2]] - v[f3[:, 0]])
    for k in range(3):
        np.add.at(n, f3[:, k], c)
    # The first and the last corner of a ring are one.
    n = n.reshape(len(z), sides + 1, 3)
    n[:, 0] = n[:, -1] = n[:, 0] + n[:, -1]
    uv = np.stack([np.tile(a / (2 * np.pi) * turns, len(z)), np.repeat(z, sides + 1)], -1)
    h.put(v, f3, mat, np.vstack(t), uv, unit(n.reshape(-1, 3)))


def ribbon(h: Heap, p: np.ndarray, wide: np.ndarray, side: np.ndarray, mat: str, tint: np.ndarray | float = 0.5) -> None:
    """A flat strip along the points, ending in a point where wide is 0. To be drawn from both sides."""
    p = np.asarray(p, float)
    s = unit(side) * np.asarray(wide, float)[:, None] / 2
    v = np.empty((len(p) * 2, 3))
    v[0::2], v[1::2] = p - s, p + s
    k = np.arange(len(p) - 1) * 2
    f = np.concatenate([np.stack([k, k + 1, k + 3], -1), np.stack([k, k + 3, k + 2], -1)])
    t = np.asarray(tint, float)
    if mat == "snow" and np.cross(v[f[0, 1]] - v[f[0, 0]], v[f[0, 2]] - v[f[0, 0]])[2] < 0:
        f = f[:, ::-1]
    h.put(v, f, mat, np.repeat(t, 2, axis=0) if t.ndim == 2 else t)


def crust(h: Heap, base: np.ndarray, up: np.ndarray, deep: np.ndarray, thin: float, tuck: float = 0.012, soft: float = 0.45, least: float = 0.0) -> None:
    """Snow of any outline over a sheet of points: base and up (rows, across, 3), deep (rows, across) how much lies there, under 0 none. Cut off exactly where it runs out, its rim tucked in
    below. thin: what is less deep than this is no longer whole, and the page crumbles it. soft: how much of its roundness comes from `up` instead of from its own lumps."""
    rows, across = deep.shape
    p, u, d = base.reshape(-1, 3), up.reshape(-1, 3), deep.ravel()
    v = p + u * np.maximum(d, 0)[:, None]
    j, i = np.meshgrid(np.arange(rows - 1), np.arange(across - 1), indexing="ij")
    a = (j * across + i).ravel()
    odd = ((i + j) % 2).ravel().astype(bool)
    # Diagonals run now this way and now that, or every lump would have a grain.
    one = np.where(odd[:, None], np.stack([a, a + 1, a + across], -1), np.stack([a, a + 1, a + across + 1], -1))
    two = np.where(odd[:, None], np.stack([a + 1, a + across + 1, a + across], -1), np.stack([a, a + across + 1, a + across], -1))
    f = np.concatenate([one, two])
    on = d[f] > 0
    many = on.sum(1)
    out, more, rim, cut = [f[many == 3]], [], [], {}

    def edge(i: int, j: int) -> int:
        key = (min(i, j), max(i, j))
        if key not in cut:
            t = d[i] / (d[i] - d[j])
            cut[key] = len(v) + len(more)
            more.append(p[i] + (p[j] - p[i]) * t - u[i] * tuck)
            rim.append(u[i] + (u[j] - u[i]) * t)
        return cut[key]

    part = []
    for t, k in zip(f[(many > 0) & (many < 3)], on[(many > 0) & (many < 3)]):
        if k.sum() == 1:
            r = int(np.argmax(k))
            x, y, z = (int(t[(r + q) % 3]) for q in range(3))
            part.append((x, edge(x, y), edge(x, z)))
        else:
            r = int(np.argmin(k))
            x, y, z = (int(t[(r + q) % 3]) for q in range(3))
            part += [(y, z, edge(z, x)), (y, edge(z, x), edge(y, x))]
    f = np.vstack([*out, np.array(part, int).reshape(-1, 3)])
    if not len(f):
        return
    v, n = np.vstack([v, np.array(more).reshape(-1, 3)]), np.zeros((len(v) + len(more), 3))
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3):
        np.add.at(n, f[:, k], c)
    if (n * np.vstack([u, np.array(rim).reshape(-1, 3)])).sum() < 0:
        n = -n
    n = unit(unit(n) * (1 - soft) + np.vstack([u, np.array(rim).reshape(-1, 3)]) * soft)
    whole = np.clip(np.r_[d, np.full(len(more), least)] / thin, 0, 1)
    whole = np.maximum(whole, least)
    used, f = np.unique(f, return_inverse=True)
    h.put(v[used], f.reshape(-1, 3), "snow", 0.5, None, n[used], whole[used])


def dome(h: Heap, at: np.ndarray, out: np.ndarray, size: float, thick: float, rng: np.random.Generator, sides: int = 8, rings: int = 2, stretch: float = 1.0) -> None:
    """A lump of snow stuck to something: a soft ragged cushion over `at`, bulging along `out`. stretch: how much longer it is up and down than across."""
    out = unit(out)
    a = unit(np.cross(out, UP if abs(out[2]) < 0.9 else (1.0, 0, 0)))
    b = np.cross(out, a)
    t = (np.arange(sides) + rng.uniform(-0.25, 0.25, sides)) / sides * 2 * np.pi
    turn = rng.uniform(0, 6.28, 3)
    edge = 1 + 0.15 * np.sin(2 * t + turn[0]) + 0.09 * np.sin(3 * t + turn[1]) + 0.04 * np.sin(5 * t + turn[2])
    way = np.cos(t)[:, None] * a + np.sin(t)[:, None] * b
    v, n = [at + out * thick], [out]
    for k in range(1, rings + 1):
        q = (k / rings) ** 0.8
        flat = (np.cos(t) * edge * size * q)[:, None] * a + (np.sin(t) * edge * size * q * stretch)[:, None] * b
        v.extend(at + flat + out * (thick * (np.sqrt(max(0.0, 1 - q * q)) - (0.4 if k == rings else 0))))
        n.extend(unit(way * q + out * max(0.15, np.sqrt(max(0.0, 1 - q * q)))))
    f = [(0, 1 + i, 1 + (i + 1) % sides) for i in range(sides)]
    for k in range(rings - 1):
        o = 1 + k * sides
        for i in range(sides):
            j = (i + 1) % sides
            f += [(o + i, o + sides + i, o + sides + j), (o + i, o + sides + j, o + j)]
    h.put(np.array(v), np.array(f), "snow", 0.5, None, np.array(n))


def streaks(h: Heap, trunk: np.ndarray, girth: np.ndarray, turn: float, tall: float, rng: np.random.Generator, across: int = 15, rows: int = 17, ground: float = 0.0) -> None:
    """What the wind has driven into the bark on one side: a skin that lies lower than the ridges and higher than the furrows, so that only these are white, and thinner and thinner to both sides
    and upward, until the page leaves single streaks of it."""
    v, f, _, m = h.whole()
    tree = BVHTree.FromPolygons(v.tolist(), f[np.isin(m, [i for i, k in enumerate(PALETTE) if k.startswith("bark")])].tolist())
    seed, lean = int(rng.integers(1 << 30)), rng.uniform(-0.2, 0.2)
    zs, ts = np.linspace(0.0, 1.0, rows) ** 1.15 * tall + ground - 0.05, np.linspace(-1, 1, across)
    p, n, inside, skin = np.zeros((rows, across, 3)), np.zeros((rows, across, 3)), np.zeros((rows, across)), np.zeros((rows, across))
    for i, z in enumerate(zs):
        at = np.array([np.interp(z, trunk[:, 2], trunk[:, 0]), np.interp(z, trunk[:, 2], trunk[:, 1]), z])
        r = float(np.interp(z, trunk[:, 2], girth))
        for j, t in enumerate(ts):
            a = turn + lean * z + t * 1.2
            out = np.array([np.cos(a), np.sin(a), 0.0])
            far = r * 2.2 + 0.15
            hit = tree.ray_cast(Vector(at + out * far), Vector(-out), far)[3]
            skin[i, j] = r if hit is None or far - hit > r * 1.9 + 0.05 else far - hit
            p[i, j], n[i, j] = at, out
            # Long and narrow, as the furrows are.
            q = np.array([a * r / 0.045, z / 0.5])
            inside[i, j] = 0.62 - 0.75 * abs(t) ** 1.7 - 0.62 * (max(0.0, z - ground) / tall) ** 1.5 + 0.42 * lumps(q * 0.16, 1.0, seed) + 0.2 * lumps(q * 0.4, 1.0, seed + 1)
    mean = (np.roll(skin, 1, 1) + skin + np.roll(skin, -1, 1)) / 3
    mean[:, [0, -1]] = skin[:, [0, -1]]
    inside[:, [0, -1]], inside[-1] = 0, 0
    p += n * (mean + 0.0015)[..., None]
    h.put(p.reshape(-1, 3), quads(rows, across), "snow", 0.46, None, unit(n + UP * 0.2).reshape(-1, 3), np.clip(inside, 0, 0.8).ravel())


def bank(levels: Sequence[tuple[Heap, int, int]], trunk: np.ndarray, girth: np.ndarray, wind: float, rng: np.random.Generator, high: float, reach: float, ground: tuple[float, float, float] = (0.0, 0.0, 1.0)) -> None:
    """The snow round a trunk: drifted up against it on the side the wind came from, on the others sunk away from the bark behind a low lip, and running out into the ground all round, a little
    below it, for that slopes. levels: heaps to put it in, with corners round and out from the trunk. high: of the drift, reach: how far it runs out, metres; ground: see GROUND."""
    level = ground[0] + ground[1] * 0.85
    seed, f = int(rng.integers(1 << 30)), rng.uniform(0, 6.28, 3)
    at = np.array([np.interp(level, trunk[:, 2], trunk[:, k]) for k in range(2)])
    r0 = float(np.interp(level + 0.05, trunk[:, 2], girth))
    for h, sides, rings in levels:
        a = np.arange(sides + 1) / sides * 2 * np.pi
        lee = 0.5 - 0.5 * np.cos(a - wind)
        far = (reach * (1 + 0.22 * np.cos(a - wind) + 0.16 * np.sin(2 * a + f[0]) + 0.13 * np.sin(3 * a + f[1]) + 0.09 * np.sin(5 * a + f[2])))[None]
        out = (np.linspace(0, 1, rings) ** 1.5)[:, None]
        ray = np.stack([np.cos(a), np.sin(a)], -1)
        r = r0 * 0.72 + out * far
        xy = at + ray[None] * r[..., None]
        drift_ = high * (1 - lee) ** 1.4 * (1 - out) ** 1.9 * (1 + 0.16 * lumps(xy, 0.5, seed))
        # The lip stands a hand or two off, and is not the same height anywhere.
        t = (r - r0) / (0.5 * reach)
        lip = 0.04 * lee**0.7 * (1 + 0.35 * np.sin(2 * a + f[2])) * np.maximum(t, 0) ** 1.2 * np.exp(1.2 * (1 - np.maximum(t, 0))) * np.clip((1 - out) / 0.4, 0, 1)
        z = ground[0] + ground[1] * np.exp(-((r / ground[2]) ** 2)) + 0.012 + drift_ + lip + 0.012 * lumps(xy, 0.23, seed + 1) * (1 - out) - 0.11 * out**2.2
        inside = np.broadcast_to(np.clip((1 - out) / 0.75, 0, 1) ** 1.3, z.shape).copy()
        v = np.concatenate([xy, z[..., None]], -1).reshape(-1, 3)
        q = quads(rings, sides + 1)[:, ::-1]
        n = np.zeros_like(v)
        c = np.cross(v[q[:, 1]] - v[q[:, 0]], v[q[:, 2]] - v[q[:, 0]])
        for k in range(3):
            np.add.at(n, q[:, k], c)
        n = n.reshape(rings, sides + 1, 3) * np.sign(n[:, 2].sum())
        n[:, 0] = n[:, -1] = n[:, 0] + n[:, -1]
        n = unit(unit(n) + UP * (0.25 + 2.0 * out)[..., None])
        h.put(v, q, "snow", 0.46, None, n.reshape(-1, 3), inside.ravel())
