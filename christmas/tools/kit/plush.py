"""Stuffed animals, sewn: one skin over all of it, out of which the muzzle grows and into which the limbs run with a crease at the joint, slack where the stuffing has gone down, with seams, soles, a nose of thread and eyes of
glass that sit in the face. Worked out once for each animal, seed and level, and kept in out/cloth, so that building again costs nothing.

    from plush import bear, dog, elephant, rabbit
    with at(p, (x, y, z), yaw):
        skin = bear(p, srgb("#8a5a30", "wool"), 0.8, bow=srgb("#a02020", "cloth_plain"), seed=3)
        y, way = skin.front(0.0, 0.12)          # where his belly is at that x and z, and which way it looks: for a patch, a badge, a camera on a string

All sit at the origin on z 0 and look to -y, unscaled: the bear 0.43 m high, 0.33 wide, his feet at y -0.23; the rabbit 0.40 with his ears; the dog 0.36; the elephant 0.33. `k` scales them, about the origin.
pose: sit; slump (the head on the chest, the arms down); lean (tips to one side, needs something there); lie (on the back, head to +y, 0.2 high). worn: 0 from the shop, 1 loved bald.
fine: 2 what one can walk up to (6500 triangles, a bow 1300 more), 1 on a shelf or behind a window (3500, a bow 900), 0 far in a room, never nearer than 2 m (1700). seed: tilt of the head, how the stuffing lies, which ear was sewn on again.
"""

from __future__ import annotations

import hashlib
import math
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import clash
import clay
import numpy as np
from drape import KEPT
from kit import PALETTE, WATCH, Mesh, Tint, Vec, srgb

sys.path.append(str(Path(__file__).resolve().parents[1] / "props"))
from fewer import fewer
from shape import SPLIT, Field, area, cut, painted, refine

Array = np.ndarray
Fn = Callable[[Array], Array]
FUR, PALE, THREAD, NOSE, IRIS, BLACK, BOW, OTHER = range(8)
"""What a face is of; the colours come in when it is put into a mesh."""
MANY = {2: 3000, 1: 1300, 0: 1000}
"""Triangles for the skin alone, by level, before its curves are made round."""
STRAY = {2: 0.0011, 1: 0.0024, 0: 0.004}
"""How far an edge may run beside the curve it stands for, metres; at an ear a third of it."""
H = 0.003
PILE = "plush" if "plush" in PALETTE else "wool"
"""The palette's own pile, once it has one."""


def turned(yaw: float = 0, pitch: float = 0, roll: float = 0) -> Array:
    """As Mesh.push turns: yaw x toward y, pitch y up toward z, roll z toward x."""
    a, b, c = map(math.radians, (yaw, pitch, roll))
    rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    ry = np.array([[math.cos(c), 0, math.sin(c)], [0, 1, 0], [-math.sin(c), 0, math.cos(c)]])
    return rz @ rx @ ry


def coded(slot: int, shade: float = 1.0) -> Tint:
    return (shade, float(slot), 0.0, 0.0)


class Skin:
    """An animal once worked out: corners, faces, what each is of and how dark, at its own size."""

    def __init__(self, v: Array, faces: list[tuple[int, ...]], uvs: Array, mats: list[str], codes: Array, body: int) -> None:
        self.v, self.faces, self.uvs, self.mats, self.codes, self.body = v, faces, uvs, mats, codes, body
        self.k = 1.0
        self._tree = None

    def into(self, p: Mesh, dyes: dict[int, Tint], k: float) -> Skin:
        p.push(scale=k)
        m = p.frames[-1]
        p.pop()
        v = self.v @ m[:3, :3].T + m[:3, 3]
        size = abs(np.linalg.det(m[:3, :3]))
        flip, big = np.linalg.det(m[:3, :3]) < 0, size ** (1 / 3)
        dye = np.array([dyes.get(i, (0.5, 0.5, 0.5, 0)) for i in range(8)], float)
        tint = dye[self.codes[:, 1].astype(int)] * np.c_[self.codes[:, [0, 0, 0]], np.ones(len(self.codes))]
        tint = np.clip(tint, 0, 1)
        uv, at = self.uvs * big, 0
        faces = []
        for f, mat in zip(self.faces, self.mats):
            n = len(f)
            step = -1 if flip else 1
            f = f[::step]
            faces.append(f)
            p.faces.append(tuple(i + p.count for i in f))
            p.uvs.append(uv[at : at + n][::step])
            p.tints.append(tint[at : at + n][::step])
            p.mats.append(mat)
            p.smooth.append(True)
            at += n
        p.verts.append(v)
        p.count += len(v)
        if WATCH:
            clash.remember(p, v, faces)
        got = Skin(self.v, self.faces, self.uvs, self.mats, self.codes, self.body)
        got.k = k
        return got

    def front(self, x: float, z: float) -> tuple[float, Array]:
        """Where a line straight from the front meets him, y, and which way he looks there; metres of the frame he was put in."""
        from mathutils import Vector
        from mathutils.bvhtree import BVHTree
        if self._tree is None:
            self._tree = BVHTree.FromPolygons([Vector(q) for q in self.v], self.faces[: self.body])
        at, way, _, _ = self._tree.ray_cast(Vector((x / self.k, -1, z / self.k)), Vector((0, 1, 0)))
        if at is None:
            raise ValueError(f"nothing of him at {x}, {z}")
        return at.y * self.k, np.array(way)


class Sewing(clay.Clay):
    """Clay in the kit's own axes that remembers what is of which cloth."""

    def __init__(self, lo: Vec, hi: Vec, seed: int) -> None:
        super().__init__(lo, hi, H)
        self.rng = np.random.default_rng(seed)
        self.coats: list[tuple[Fn, int]] = []
        self.close: list[tuple[Array, float]] = []
        self.hems: list[tuple[Array, Array, float, float]] = []

    def region(self, fn: Fn, slot: int) -> None:
        """What lies inside fn, given in the frame that is current now, is of that cloth."""
        r, t, s = self.stack[-1]
        self.coats.append((lambda q: fn((q - t) @ r / s) * s, slot))

    def ear(self, at: Vec, reach: float, lined: tuple[Vec, float, float] | None = None) -> None:
        """Here curves are kept finer; lined: the oval (middle, half width, half height) round which its lining is sewn in."""
        s = self.stack[-1][2]
        self.close.append((self.world(at), reach * s))
        if lined:
            self.hem(*lined)

    def hem(self, middle: Vec, wide: float, tall: float, reach: float = 0.034) -> None:
        """Where a piece of another cloth is sewn in, seen from the front of the frame that is current."""
        r, t, s = self.stack[-1]
        a = np.linspace(0, 2 * math.pi, 37)
        ring = np.asarray(middle, float) + np.c_[(wide + 0.0005) * np.cos(a), np.full(37, -0.03), (tall + 0.0005) * np.sin(a)]
        self.hems.append((t + ring @ r.T * s, r @ np.array((0, 1.0, 0)), s, reach))

    def near(self, o: Vec, d: Vec, out: float = 0.0) -> Array:
        """The skin seen from o along d, that much above it, in the current frame."""
        d = np.asarray(d, float) / np.linalg.norm(d)
        return self.skin(o, d) + d * out

    def straight(self) -> Array:
        m = np.eye(4)
        r, t, s = self.stack[-1]
        m[:3, :3], m[:3, 3] = r * s, t
        return m


def oval(at: Vec, r: Vec, turn: Array | None = None) -> Fn:
    m = np.eye(3) if turn is None else turn
    return lambda q: clay.ellipsoid(*((q - np.asarray(at, float)) @ m).T, np.asarray(r, float))


def lining(at: Vec, wide: float, tall: float, depth: float = 0.003) -> Fn:
    """The hollow of an ear: an oval seen from the front, no deeper than the middle of the ear."""
    return lambda q: np.maximum((np.hypot((q[:, 0] - at[0]) / wide, (q[:, 2] - at[2]) / tall) - 1) * min(wide, tall), np.abs(q[:, 1] + 0.006) - 0.006 - depth)


def rim(at: Vec, wide: float, tall: float, base: Fn) -> Fn:
    """The front half of an ear, which is sewn to its back half all round: so an edge of the mesh runs along the rim and it stays round however few faces there are. base: negative where the ear stands free of the head."""
    return lambda q: np.maximum.reduce([q[:, 1] - at[1], (np.hypot((q[:, 0] - at[0]) / wide, (q[:, 2] - at[2]) / tall) - 1.25) * min(wide, tall), base(q)])


# --- What is the same for all of them
def trunk(c: Sewing, fat: float = 1.0, tall: float = 1.0, lean: Array | None = None) -> None:
    """A pear that has sat down: broad below, narrow at the neck, the belly forward, a little hollow in the small of the back."""
    c.push((0, 0, 0), lean)
    c.blob((0, 0.004, 0.088 * tall), (0.107 * fat, 0.097 * fat, 0.1 * tall), k=0.03)
    c.blob((0, -0.022, 0.105 * tall), (0.086 * fat, 0.085 * fat, 0.078 * tall), k=0.04)
    c.blob((0, 0.0, 0.19 * tall), (0.076 * fat, 0.062 * fat, 0.066 * tall), k=0.055)
    c.pop()


def limb(c: Sewing, points: Sequence[Vec], crease: float = 0.013) -> None:
    c.tube(points, k=crease)


def foot(c: Sewing, s: int, heel: Vec, r: float, long: float, yaw: float, tip: float) -> None:
    """The end of a leg that lies on the floor: turned up, its sole to the front, of the paler cloth."""
    c.push(heel, turned(yaw, tip))
    c.blob((0, 0.004, long * 0.36), (r, r * 0.78, long), k=0.022)
    c.blob((0, -r * 0.88, long * 0.36), (r * 1.2, r * 0.36, long * 1.2), k=0.012, mode="carve")
    c.region(oval((0, -r * 0.6, long * 0.36), (r * 0.74, r * 0.5, long * 0.76)), PALE)
    c.hem((0, -r * 0.6, long * 0.36), r * 0.735, long * 0.755, 0.05)
    c.pop()


def settle(c: Sewing, flat_: float = 0.0, much: float = 1.0) -> None:
    """Slack: the whole skin a little uneven at two sizes, and flat where it sits."""
    z = c.axes()[2]
    n = clay.noise(c.shape, 0.055, c.h, c.rng) * 0.0024 * much + clay.noise(c.shape, 0.022, c.h, c.rng) * 0.0007 * much
    f = c.f + n
    # Flat below, with the edge a hand finds round.
    d, k = flat_ + 0.0005 - z, 0.012
    e = np.maximum(k - np.abs(f - d), 0) / k
    c.f = (np.maximum(f, d) + e * e * k * 0.25).astype(np.float32)


def seamed(c: Sewing, plane: Fn, where: Fn, deep: float = 0.0032, wide: float = 0.0045) -> None:
    """Draws the skin in along a seam: where `plane` is 0 and `where` is negative."""
    near = np.argwhere(np.abs(c.f) < 0.02)
    q = near * c.h + c.lo
    in_ = np.clip(-where(q) / 0.01, 0, 1)
    c.f[tuple(near.T)] += (deep * in_ * np.exp(-((plane(q) / wide) ** 2))).astype(np.float32)


# --- Small parts, drawn into the scratch mesh `m`
def thread(m: Mesh, points: Sequence[Vec], r: float = 0.0011, slot: int = BLACK, sides: int = 5, n: int = 0, shade: float = 1.0, mat: str = "cloth_plain") -> None:
    q = clay.smooth(points, n or (len(points) - 1) * 3 + 1) if len(points) > 2 else np.asarray(points, float)
    m.tube(q, r, mat, sides, coded(slot, shade), caps=False)


def eye(m: Mesh, c: Sewing, o: Vec, d: Vec, r: float, fine: int, look: Vec = (0, -1, 0.05)) -> None:
    """A dome of glass on its wire, pressed into the cloth: a brown ring, black in the middle."""
    at = c.near(o, d, -0.0004)
    w = np.asarray(d, float) / np.linalg.norm(d) * 0.55 + np.asarray(look, float) * 0.45
    w /= np.linalg.norm(w)
    u = np.cross((0, 0, 1.0), w)
    u /= np.linalg.norm(u)
    f = np.eye(4)
    f[:3, :3], f[:3, 3] = np.stack([u, np.cross(w, u), w], -1), at
    m.frames.append(m.frames[-1] @ f)
    sides = (8, 12, 16)[fine]
    m.lathe([(r * 1.02, -r * 0.5), (r * 1.0, r * 0.1), (r * 0.9, r * 0.4), (r * 0.66, r * 0.66)], "glaze", sides, tint=coded(IRIS))
    m.lathe([(r * 0.66, r * 0.66), (r * 0.36, r * 0.82), (1e-4, r * 0.88)], "glaze", sides, tint=coded(BLACK))
    if fine:  # the cloth stands up a little round it
        a = np.linspace(0, 2 * math.pi, sides + 1)
        m.tube(np.c_[r * 1.12 * np.cos(a), r * 1.08 * np.sin(a), np.full(len(a), -r * 0.02)], r * 0.2, "wool", 4, coded(FUR, 0.42), caps=False)
    m.frames.pop()


def nose(m: Mesh, c: Sewing, o: Vec, top: float, low: float, wide: float, fine: int, out: float = 0.0026, slot: int = NOSE) -> None:
    """Satin stitch, thread beside thread from its upper edge down: broad above, running to a point. top, low: slopes of the rays from o to its edges."""
    nu, nv = ((5, 2), (10, 4), (22, 6))[fine]
    v, ink = [], []
    for j in range(nv + 1):
        t = j / nv
        half = wide * (1 - 0.86 * t**1.7) * (0.86 + 0.14 * math.sin(min(1.0, t * 4) * math.pi / 2))
        for i in range(nu + 1):
            u = 2 * i / nu - 1
            slope = top + (low - top) * t - 0.1 * abs(u) ** 2.5 * (1 - t) * abs(top - low)
            rise = math.sqrt(max(0.0, 1 - u**4)) * math.sqrt(max(0.0, 1 - (2 * t - 1) ** 4))
            ridge = i % 2 if fine == 2 else 0.5
            v.append(c.near(o, (u * half, -1, slope), -0.0008 + (out + 0.0009 * (ridge - 0.5)) * rise))
            ink.append(coded(slot, 0.6 + 0.8 * ridge))
    n = nu + 1
    m.add(np.array(v), [(j * n + i, (j + 1) * n + i, (j + 1) * n + i + 1, j * n + i + 1) for j in range(nv) for i in range(nu)], "trim", np.array(ink), smooth=True)


def mouth(m: Mesh, c: Sewing, o: Vec, start: float, end: float, wide: float, fine: int, up: float = 0.1) -> None:
    """Down from the nose, then to either side, a little up at the ends."""
    r, s = 0.0012, (3, 4, 5)[fine]
    thread(m, [c.near(o, (0, -1, t), 0.0002) for t in np.linspace(start, end, 4)], r, BLACK, s)
    for q in (-1, 1):
        thread(m, [c.near(o, (q * wide * t, -1, end + (-0.1 * math.sin(t * math.pi * 0.8) + up * t * t)), 0.0002) for t in np.linspace(0, 1, 5)], r, BLACK, s)


def ribbon(m: Mesh, path: Array, across: Array, half: float | Array, slot: int = BOW, thick: float = 0.0014, shade: float = 1.0, fold: float | Array = 0.0006, belly: Array | None = None) -> None:
    """A band along a path, both its sides. across: which way its width goes, for each point; fold: how deep it is creased along its length; belly: how far its middle runs ahead of its edges."""
    n, k = len(path), 5
    half, fold = (np.broadcast_to(np.asarray(q, float), (n,))[:, None] for q in (half, fold))
    across = across / np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-9)
    way = np.cross(across, np.gradient(path, axis=0))
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    u = np.linspace(-1, 1, k)
    rows = [path + across * half * e + way * fold * (1 if j % 2 else -1) + (0 if belly is None else belly * (1 - e * e)) for j, e in enumerate(u)]
    for s in (1, -1):
        v = np.stack([q + way * thick / 2 * s for q in rows], 1).reshape(-1, 3)
        f = [(i * k + j, i * k + j + 1, i * k + k + 1 + j, i * k + k + j) for i in range(n - 1) for j in range(k - 1)]
        crease = 1 + np.outer(np.clip(fold[:, 0] / 0.003, 0, 1), np.where(np.arange(k) % 2, 0.08, -0.3))
        dark = (crease * (shade if s > 0 else shade * 0.7)).ravel()
        m.add(v, [g[::-1] for g in f] if s < 0 else f, "cloth_plain", np.c_[dark, np.full(k * n, slot), np.zeros((k * n, 2))], smooth=True)


def bowed(m: Mesh, c: Sewing, z: float, y: float, fine: int, size: float = 1.0) -> None:
    """A ribbon round the neck, tied in front: two loops that stand off, a knot, two tails with a notch, one longer than the other."""
    a = np.linspace(-math.pi / 2, 1.5 * math.pi, (13, 19, 25)[fine])
    ring = np.array([c.near((0, y, z), (math.cos(t), math.sin(t), 0.02), 0.0012) for t in a])
    ring[-1] = ring[0]
    ribbon(m, ring[::-1], np.tile((0.0, 0, 1), (len(a), 1)), 0.0085 * size, shade=0.9)
    at = c.near((0, y, z), (0, -1, -0.12), 0.007)
    n = (6, 9, 13)[fine]
    for s in (-1, 1):
        t = np.linspace(0, 1, n)
        # Out along the front, round the end, back behind it: a loop, drawn together at the knot.
        ang = t * 2 * math.pi
        x = 0.030 * size * (1 - np.cos(ang)) * (1.0 if s < 0 else 0.92)
        loop = at + np.c_[s * x, -0.011 * np.sin(ang) - 0.004 - 0.12 * x, 0.007 * np.sin(ang * 0.5) - 0.3 * x * (1.25 if s > 0 else 0.8)]
        out = np.sin(t * math.pi)
        ribbon(m, loop[::s], np.c_[np.full(n, 0.3 * s), np.full(n, 0.12), np.ones(n)], ((0.0055 + 0.0125 * out**0.75) * size)[::s], shade=1.05, fold=(0.0026 * (1 - out**1.5))[::s],
               belly=(np.outer(out**3, (s * 0.006, 0, -0.002)) * size)[::s])
        long = (0.078 if s < 0 else 0.062) * size
        t = np.linspace(0, 1, (3, 4, 6)[fine])
        drop = np.c_[s * (0.004 + 0.03 * t**0.8) * size, np.zeros(len(t)), -long * t]
        q = at + drop
        for i in range(len(q)):  # it lies on the belly
            from_ = np.array((q[i][0] * 0.5, y, q[i][2]))
            q[i][1] = min(at[1] + 0.004 * t[i], c.near(from_, (q[i][0] * 0.5, -1, 0), 0.0035)[1])
        ribbon(m, q[:: -1], np.c_[np.ones(len(t)), np.zeros(len(t)), np.full(len(t), 0.35 * s)], (0.0055 + 0.006 * t[::-1]) * size, shade=0.95)
    sides = (6, 9, 14)[fine]
    f = np.eye(4)
    f[:3, 3] = at + (0, -0.006, 0)
    m.frames.append(m.frames[-1] @ f)
    prof = [(1e-4, -0.0095), (0.006, -0.0085), (0.0088, -0.004), (0.0092, 0.0), (0.0088, 0.004), (0.006, 0.0085), (1e-4, 0.0095)]
    m.lathe([(r * size, h * size) for r, h in prof], "cloth_plain", sides, tint=coded(BOW, 1.02))
    m.frames.pop()


def boxed(v: Array, n: Array) -> Array:
    """Cloth laid on from the side a face looks to."""
    side = np.abs(n + 1e-4).argmax(1)
    return v[np.arange(len(v))[:, None], np.array([[1, 2], [0, 2], [0, 1]])[side]] * 2.3  # finer than a jumper is knitted


# --- From clay to skin
def halved(v: Array, f: Array, which: Array, e: Array, mid: Array) -> tuple[Array, Array, Array]:
    """The edges e (pairs, lower first, sorted) split at mid, and the faces along them, each keeping what it is of."""
    n = len(v)
    key = e[:, 0] * n + e[:, 1]
    k = np.minimum(f, np.roll(f, -1, 1)) * n + np.maximum(f, np.roll(f, -1, 1))
    at = np.clip(np.searchsorted(key, k), 0, len(key) - 1)
    hit = key[at] == k
    six, code = np.concatenate([f, np.where(hit, n + at, -1)], 1), (hit * np.array([1, 2, 4])).sum(1)
    parts = [(six[code == c][:, list(t)], which[code == c]) for c, many in SPLIT.items() for t in many]
    return np.vstack([v, mid]), np.vstack([a for a, _ in parts]), np.concatenate([b for _, b in parts])


def lined(v: Array, f: Array, which: Array, field: Field, regions: Sequence[tuple[Fn, int]], stray: Fn, times: int = 2) -> tuple[Array, Array, Array]:
    """Where two cloths of different colour meet, the line between them follows its curve."""
    slots = np.array([*(s for _, s in regions), FUR])
    for _ in range(times):
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
        order = np.lexsort((e[:, 1], e[:, 0]))
        e, who = e[order], np.tile(which, 3)[order]
        pair = np.flatnonzero((e[1:] == e[:-1]).all(1) & (slots[who[1:]] != slots[who[:-1]]))
        e, top = e[pair], np.maximum(who[pair], who[pair + 1])
        mid = v[e].mean(1)
        to = mid.copy()
        for i in np.unique(top):
            fn, some = regions[i][0], top == i
            q = to[some]
            for _ in range(5):
                g = np.stack([fn(q + d) - fn(q - d) for d in np.eye(3) * 4e-4], -1) / 8e-4
                n = field.out(q)
                g -= n * np.sum(g * n, 1, keepdims=True)
                q = q - np.clip(fn(q), -0.002, 0.002)[:, None] * g / np.maximum(np.sum(g * g, 1, keepdims=True), 0.1)
                q = q - n * field.at(q)[:, None]
            to[some] = q
        off, long = np.linalg.norm(to - mid, axis=1), np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
        good = (off > stray(mid) * 0.5) & (off < 0.4 * long) & (long > 0.003)
        if not good.any():
            break
        v, f, which = halved(v, f, which, e[good], to[good])
    return v, f, which


def rounder(v: Array, f: Array, which: Array, field: Field, stray: Fn, times: int = 2) -> tuple[Array, Array, Array]:
    """Halves the edges that cut across a curve, where an outline would show its corners; flat places keep their large faces."""
    for _ in range(times):
        e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
        mid = v[e].mean(1)
        beside, most = field.at(mid), stray(mid)
        off = (beside < -most) | (beside > 3 * most)  # what stands out is an outline sooner or later, a crease never
        if not off.any():
            break
        # Out along the normals of its two ends: in something as thin as an ear the nearest skin may be the wrong side.
        e, mid = e[off], mid[off]
        one, two = field.out(v[e[:, 0]]), field.out(v[e[:, 1]])
        way = one + two
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-6)
        long = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
        far = np.zeros(len(e))
        for _ in range(8):
            far = np.clip(far - 0.8 * field.at(mid + way * far[:, None]), -0.35 * long, 0.35 * long)
        mid = mid + way * far[:, None]
        good = (np.abs(field.at(mid)) < 0.0004) & (np.sum(one * two, 1) > 0.25) & (np.sum(field.out(mid) * way, 1) > 0.5)
        if not good.any():
            break
        v, f, which = halved(v, f, which, e[good], mid[good])
    return v, f, which


def unfolded(v: Array, f: Array, which: Array, field: Field, times: int = 6) -> tuple[Array, Array, Array]:
    """Slivers that lie on their face are drawn together to nothing: one of a square millimetre bends the light on all round it."""
    for _ in range(times):
        p = v[f]
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        size = np.linalg.norm(n, axis=1)
        bad = np.flatnonzero((np.sum(n * field.out(p.mean(1)), 1) < 0.15 * size) & (size < 4e-5))
        if not len(bad):
            break
        long = np.linalg.norm(p - np.roll(p, -1, 1), axis=2)
        to, busy = np.arange(len(v)), np.zeros(len(v), bool)
        for i in bad:
            j = int(long[i].argmin())
            a, b = f[i, j], f[i, (j + 1) % 3]
            if not busy[[a, b]].any():
                busy[np.unique(f[(f == a).any(1) | (f == b).any(1)])] = True
                to[b] = a
        f = to[f]
        real = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
        f, which = f[real], which[real]
        _, first, many = np.unique(np.sort(f, 1), axis=0, return_index=True, return_counts=True)
        keep = np.sort(first[many == 1])
        f, which = f[keep], which[keep]
    return v, f, which


def finished(c: Sewing, fine: int, worn: float, seams: Sequence[tuple[Fn, Fn]], extras: Callable[[Mesh], None]) -> Skin:
    for plane, where in seams:
        seamed(c, plane, where)
    c.f = clay.blur(c.f, 1)
    field = Field(c.f, c.lo, c.h)
    v, f = field.thinned(max(9000, MANY[fine] * 3))
    # Seams are lines between two pieces of the same cloth, so an edge of the mesh runs along each.
    regions = [(lambda q, a=a, b=b: np.maximum(a(q), b(q)), FUR) for a, b in seams] if fine else []
    regions += c.coats
    for fn, _ in c.coats:
        n = len(v)
        v, f = refine(v, f, fn, 0.007)
        v[n:] = field.rest(v[n:], 1)
    for a, b in seams if fine else ():
        v, f = cut(v, f, a, b, 0.25)
    for fn, _ in c.coats:
        v, f = cut(v, f, fn)
    f = f[area(v[f]) > 1e-10]

    class Coat:
        def __init__(self, fn: Fn) -> None:
            self.fn = fn
    v, f, which = fewer(v, f, painted(v, f, [Coat(fn) for fn, _ in regions]), MANY[fine], line=9.0, longest=(1e9, 0.024, 0.021)[fine])
    def stray(q: Array) -> Array:
        near = np.min([np.linalg.norm(q - at, axis=1) - reach for at, reach in c.close], 0)
        return STRAY[fine] * np.where(near < 0, 0.34, 1.0)
    v, f, which = lined(field.rest(v, 6), f, which, field, regions, stray, 2 if fine else 1)
    v, f, which = rounder(v, f, which, field, stray, 3 if fine == 2 else 2)
    v, f, which = unfolded(v, f, which, field)
    good = np.sort(np.unique(np.sort(f, 1), axis=0, return_index=True)[1])
    f, which = f[good], which[good]
    # A face that has come to lie wholly in another cloth is of that cloth.
    mid = v[f].mean(1)
    sure = np.min([np.abs(fn(mid)) for fn, _ in regions], 0) > 0.0004
    which = np.where(sure, painted(v, f, [Coat(fn) for fn, _ in regions]), which)
    slot = np.array([*(s for _, s in regions), FUR])[which]
    n = field.out(v)
    # Darker where little light gets in: creases, under the chin, between the legs. Then dust, and where hands have been.
    shade = np.ones(len(v))
    for deep, most in ((0.006, 0.22), (0.016, 0.2), (0.04, 0.12)):
        shade *= 1 - most * (1 - np.clip(field.at(v + n * deep) / deep, 0, 1) ** 1.2)
    wave = c.rng.normal(0, 1, (6, 3)) * 34
    phase = c.rng.uniform(0, 6.28, 6)
    patchy = lambda q: np.clip(0.5 + np.sin(q @ wave.T + phase).sum(1) / 5, 0, 1)
    ridge = lambda q: np.clip(0.5 + field.at(q - field.out(q) * 0.02) / 0.02 * 1.6 + 1.1, 0, 1)
    tone = shade * (0.93 + 0.14 * patchy(v)) * (1 + 0.2 * worn * ridge(v) * patchy(v))
    for plane, where in seams:
        tone *= 1 - 0.3 * np.clip(-where(v) / 0.008, 0, 1) * np.exp(-((plane(v) / 0.0024) ** 2))
    # The nap: it lies this way here and that way there, and where he was held it is gone. The skin itself is a little uneven with it, or he would end as smoothly as rubber.
    lay = np.sin(v @ (c.rng.normal(0, 1, (9, 3)) * 95).T + c.rng.uniform(0, 6.28, 9)).sum(1) / 3
    broad = np.sin(v @ (c.rng.normal(0, 1, (7, 3)) * 42).T + c.rng.uniform(0, 6.28, 7)).sum(1) / 2.6
    furry = np.zeros(len(v), bool)
    furry[f[np.isin(slot, (FUR, OTHER))]] = True
    other = np.zeros(len(v), bool)
    other[f[~np.isin(slot, (FUR, OTHER))]] = True
    furry &= ~other
    tone *= 1 + furry * (0.075 * np.clip(lay, -1.3, 1.3) + 0.06 * np.clip(broad, -1.3, 1.3))
    tone *= 1 + furry * 0.45 * worn * np.clip(1.6 * patchy(v) + 0.5 * ridge(v) - 1.15, 0, 1)
    if fine:
        out = furry * (0.0007 * np.clip(lay, -1.5, 1.5) + 0.0004 * np.clip(broad, -1.5, 1.5)) * np.clip((v[:, 2] - c.lo[2] - 0.02) / 0.01, 0, 1)
        v = v + n * (out * (1.0 if fine == 2 else 1.3))[:, None]
    m = Mesh()
    face_n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    face_n /= np.maximum(np.linalg.norm(face_n, axis=1, keepdims=True), 1e-12)
    m.verts.append(v)
    m.count = len(v)
    for i, t in enumerate(f):
        m.faces.append(tuple(int(q) for q in t))
        way = face_n[i] * ((1, 3.5, 1) if slot[i] == PALE else 1)  # linings and soles look to the front, and are cut from one piece
        m.uvs.append(boxed(v[t], np.repeat(way[None], 3, 0)))
        m.tints.append(np.c_[tone[t], np.full(3, slot[i]), np.zeros((3, 2))])
        m.mats.append(PILE if slot[i] in (FUR, OTHER) else "wool")
        m.smooth.append(True)
    body = len(m.faces)
    for ring, way, big, reach in c.hems if fine else ():  # the seam round the lining of an ear, turned in
        out: list[Array] = []
        best: list[Array] = []
        size = ring[:: 1 if fine == 2 else 2]
        for q in [*size, *size[1:]]:  # twice round, so that where it stops behind the head does not cut it
            t = np.arange(0, reach * big, 0.0004)
            hit = np.flatnonzero(field.at(q + t[:, None] * way) < 0)
            if len(hit) and t[hit[0]] > 0.008 * big and len(out) < len(size):
                out.append(q + way * (t[hit[0]] - 0.0002))
            elif not len(hit) or t[hit[0]] <= 0.008 * big:
                out = []
            best = max(best, list(out), key=len)
        if len(best) > 6:
            m.tube(best, 0.0016, "wool", 5 if fine == 2 else 4, coded(FUR, 0.62), caps=False)
    extras(m)
    w = np.vstack(m.verts)
    return Skin(w, m.faces, np.vstack(m.uvs), m.mats, np.vstack(m.tints), body)


SOURCE = hashlib.sha1(Path(__file__).read_bytes()).hexdigest()


def kept(name: str, make: Callable[[], Skin], *key: object) -> Skin:
    file = KEPT / f"plush_{name}_{hashlib.sha1(repr((SOURCE, PILE, key)).encode()).hexdigest()[:16]}.npz"
    if not file.exists():
        s = make()
        KEPT.mkdir(parents=True, exist_ok=True)
        names = sorted(set(s.mats))
        part = file.with_name(f"{file.stem}.{os.getpid()}.npz")
        np.savez_compressed(part, v=s.v.astype(np.float32), long=[len(f) for f in s.faces], f=[i for f in s.faces for i in f], uv=s.uvs.astype(np.float32), names=names, mats=[names.index(q) for q in s.mats], codes=s.codes.astype(np.float32), body=s.body)
        part.replace(file)
    d = np.load(file)
    ends = np.cumsum(d["long"])
    flat_, names = d["f"].tolist(), d["names"].tolist()
    return Skin(d["v"].astype(float), [tuple(flat_[a:b]) for a, b in zip(np.r_[0, ends[:-1]], ends)], d["uv"].astype(float), [names[i] for i in d["mats"]], d["codes"].astype(float), int(d["body"]))


def dyes(tint: Tint, pale: Tint | None, bow: Tint | None, nose_: str, iris: str, other: Tint | None = None) -> dict[int, Tint]:
    mul = lambda t, k: (*(min(1.0, q * k) for q in t[:3]), 0.0)
    if pale is None:  # toward cream rather than only brighter
        cream = srgb("#d8c4a0", "wool")
        pale = tuple(0.42 * min(1.0, a * 1.35) + 0.58 * b for a, b in zip(tint[:3], cream)) + (0.0,)
    return {FUR: (*tint[:3], 0.0), PALE: pale, THREAD: mul(tint, 0.55), NOSE: srgb(nose_, "trim"), IRIS: srgb(iris, "glaze"), BLACK: srgb("#0c0a0a", "glaze"), BOW: bow or (0.5, 0.5, 0.5, 0), OTHER: other or tint}


# --- Who there is
def tempers(seed: int, pose: str) -> dict[str, float]:
    """How this one holds himself."""
    rng = np.random.default_rng(seed * 7 + 5)
    one = {"nod": 8 + rng.uniform(-3, 5), "tilt": rng.uniform(3, 9) * rng.choice([-1, 1]), "look": rng.uniform(-9, 9), "arm": rng.uniform(-0.014, 0.014), "arm2": rng.uniform(-0.014, 0.014), "leg": rng.uniform(-5, 5), "side": 0.0}
    if pose == "slump":
        one |= {"nod": 24 + rng.uniform(-3, 4), "tilt": one["tilt"] * 1.9}
    if pose == "lean":
        one |= {"side": 9.0 * np.sign(one["tilt"]), "tilt": one["tilt"] * 1.6}
    return one


def bear(p: Mesh, tint: Tint, k: float = 1.0, bow: Tint | None = None, pose: str = "sit", worn: float = 0.45, seed: int = 0, fine: int = 2, pale: Tint | None = None, iris: str = "#7a4212") -> Skin:
    """Sitting, legs out in front of him, loved for years: his seam runs down the middle, his head hangs a little, his feet have pale soles."""
    return _sewn("bear", pose, worn, seed, fine, bow is not None).into(p, dyes(tint, pale, bow, "#1c1310", iris), k)


def rabbit(p: Mesh, tint: Tint, k: float = 1.0, bow: Tint | None = None, pose: str = "sit", worn: float = 0.45, seed: int = 0, fine: int = 2, pale: Tint | None = None, iris: str = "#3a1c14", late: Tint | None = None) -> Skin:
    """Sitting up, one ear fallen over. late: the cloth that ear was made of anew."""
    return _sewn("rabbit", pose, worn, seed, fine, bow is not None).into(p, dyes(tint, pale, bow, "#a8605c", iris, late), k)


def dog(p: Mesh, tint: Tint, k: float = 1.0, bow: Tint | None = None, pose: str = "sit", worn: float = 0.45, seed: int = 0, fine: int = 2, pale: Tint | None = None, iris: str = "#5a3010", patch: Tint | None = None) -> Skin:
    """Ears that hang, a spot over one eye; both of the cloth `patch`."""
    return _sewn("dog", pose, worn, seed, fine, bow is not None).into(p, dyes(tint, pale, bow, "#15100e", iris, patch or (*(q * 0.45 for q in tint[:3]), 0.0)), k)


def elephant(p: Mesh, tint: Tint, k: float = 1.0, bow: Tint | None = None, pose: str = "sit", worn: float = 0.45, seed: int = 0, fine: int = 2, pale: Tint | None = None, iris: str = "#2a1a14") -> Skin:
    """His trunk hangs over his belly and turns up at the end; ears lined with the paler cloth, tusks of felt."""
    return _sewn("elephant", pose, worn, seed, fine, bow is not None).into(p, dyes(tint, pale, bow, "#1c1310", iris), k)


def _sewn(kind: str, pose: str, worn: float, seed: int, fine: int, tied: bool) -> Skin:
    if pose not in ("sit", "slump", "lean", "lie") or fine not in MANY:
        raise ValueError(f"no pose {pose} or level {fine}")
    return kept(kind, lambda: _make(kind, pose, worn, seed, fine, tied), pose, worn, seed, fine, tied)


BUILD = {"bear": (1.0, 1.0, 0.0), "rabbit": (0.735, 0.9, 0.0), "dog": (0.86, 0.9, 0.0), "elephant": (0.86, 1.08, 0.0)}
"""How large the body is against the bear's, how fat."""


def _body(c: Sewing, q: dict[str, float], pose: str, big: float, fat: float) -> Array:
    """Trunk, arms, legs, in the bear's measures. Gives where the head sits."""
    lean = turned(roll=q["side"])
    trunk(c, fat, lean=lean)
    for s in (-1, 1):
        up = lean @ np.array([s * 0.066 * (0.4 + 0.6 * fat), -0.004, 0.207])
        a = q["arm"] if s < 0 else q["arm2"]
        if pose == "slump":  # they hang, paws on the floor beside him
            limb(c, [(*up, 0.032), (s * 0.112, -0.022, 0.158, 0.037), (s * 0.138, -0.05, 0.092, 0.0345), (s * 0.14, -0.086 + a, 0.037, 0.0335)])
            paw = np.array((s * 0.14, -0.086 + a, 0.037))
        elif pose == "lie":
            paw = np.array((up[0] + s * 0.112, -0.034, 0.168 + 1.6 * a))
            limb(c, [(*up, 0.031), (up[0] + s * 0.05, -0.012, 0.2 + a, 0.037), (*paw, 0.0325)])
        else:
            elbow = (up[0] + s * 0.05, -0.052, 0.166 + a * 0.5, 0.0365)
            limb(c, [(*up, 0.031), (up[0] + s * 0.032, -0.022, 0.193, 0.0365), elbow])
            limb(c, [elbow, (up[0] + s * 0.057, -0.092, 0.139 + a, 0.0325), (up[0] + s * 0.045, -0.128, 0.124 + a, 0.0335)], 0.004)
            paw = np.array((up[0] + s * 0.045, -0.128, 0.124 + a))
        c.region(oval(paw + (-s * 0.006, -0.026, -0.012), (0.0215, 0.02, 0.0205)), PALE)
        turn = s * 13 + q["leg"]
        out = 0.001 * turn * s
        if pose == "lie":  # stretched out, the toes up
            limb(c, [(s * 0.05, 0.0, 0.05, 0.05), (s * 0.076, 0.004, -0.02, 0.047), (s * (0.09 + out), 0.012, -0.088, 0.037), (s * (0.094 + out), 0.012, -0.112, 0.034)])
            heel = (s * (0.095 + out), 0.012, -0.118)
            c.push(heel, turned(pitch=78))
            foot(c, s, (0, 0, 0), 0.037, 0.05, s * 9, 0)
            c.pop()
        else:
            limb(c, [(s * 0.05, -0.03, 0.05, 0.05), (s * 0.08, -0.1, 0.047, 0.047), (s * (0.1 + out), -0.165, 0.042, 0.038), (s * (0.105 + out), -0.188, 0.043, 0.034)])
            foot(c, s, (s * (0.106 + out), -0.196, 0.034), 0.037, 0.05, turn, -13)
    return lean @ np.array([0.004, -0.018, 0.314])


def _ears_bear(c: Sewing, droop: float, late: int) -> None:
    for s in (-1, 1):
        d = droop if s == late else 0
        c.push((s * (0.066 + 0.0004 * d), 0.004, 0.073 - 0.0005 * d), turned(s * -14, -6, s * (34 + d)))
        c.blob((0, 0, 0.012), (0.036, 0.0135, 0.035), k=0.007)
        c.blob((0, -0.0155, 0.0145), (0.0255, 0.0142, 0.0245), k=0.006, mode="carve")
        c.region(rim((0, 0, 0.012), 0.036, 0.035, lambda w: -0.004 - w[:, 2]), FUR)
        c.region(lining((0, 0, 0.0155), 0.0235, 0.0215), PALE)
        c.ear((0, 0, 0.012), 0.045, ((0, 0, 0.0155), 0.0235, 0.0215))
        c.pop()


def _head(c: Sewing, kind: str, droop: float, late: int) -> None:
    if kind == "bear":
        c.blob((0, 0.006, 0.012), (0.089, 0.082, 0.08), k=0.008)
        for s in (-1, 1):
            c.blob((s * 0.038, -0.03, -0.018), (0.05, 0.048, 0.046), k=0.03)  # cheeks
            c.blob((s * 0.034, -0.052, 0.048), (0.03, 0.02, 0.018), k=0.028)  # brows
        c.blob((0, -0.072, -0.018), (0.041, 0.042, 0.032), k=0.026)
        c.blob((0, -0.092, -0.008), (0.024, 0.024, 0.02), k=0.02)
        _ears_bear(c, droop, late)
        c.region(oval((0, -0.09, -0.021), (0.044, 0.046, 0.0325)), PALE)
        sockets = (0.034, -0.088, 0.027)
    elif kind == "rabbit":
        c.blob((0, 0.004, 0.012), (0.061, 0.061, 0.058), k=0.008)
        for s in (-1, 1):
            c.blob((s * 0.026, -0.024, -0.01), (0.036, 0.036, 0.034), k=0.022)
            c.blob((s * 0.011, -0.053, -0.013), (0.0165, 0.018, 0.0155), k=0.01)  # the two halves of his lip
        c.blob((0, -0.05, -0.002), (0.017, 0.02, 0.014), k=0.014)
        c.region(oval((0, -0.066, -0.014), (0.03, 0.026, 0.019)), PALE)
        for s in (-1, 1):
            c.push((s * 0.024, 0.01, 0.056), turned(s * -12, -7, s * (9 if s != late else 17)))
            if s != late:
                c.blob((0, 0, 0.06), (0.0215, 0.0095, 0.071), k=0.008)
                c.blob((0, -0.011, 0.062), (0.014, 0.0078, 0.055), k=0.006, mode="carve")
                c.region(rim((0, 0, 0.06), 0.0215, 0.071, lambda w: 0.012 - w[:, 2]), FUR)
                c.region(lining((0, 0, 0.063), 0.0135, 0.053), PALE)
                c.ear((0, 0, 0.066), 0.075, ((0, 0, 0.063), 0.0135, 0.053))
            else:  # stands up halfway, then falls outward
                c.blob((0, 0, 0.024), (0.019, 0.0095, 0.038), k=0.008)
                c.push((s * 0.004, 0, 0.05), turned(0, 0, s * 112))
                c.blob((0, -0.003, 0.034), (0.0215, 0.0095, 0.05), k=0.012)
                c.blob((0, -0.014, 0.036), (0.0135, 0.0078, 0.037), k=0.006, mode="carve")
                c.pop()
                c.region(lambda w, s=s: np.maximum.reduce([np.abs(w[:, 0] - s * 0.045) - 0.06, 0.012 - w[:, 2], np.abs(w[:, 1]) - 0.03]), OTHER)
                c.push((s * 0.004, 0, 0.05), turned(0, 0, s * 112))
                c.region(rim((0, -0.003, 0.034), 0.0215, 0.05, lambda w: 0.002 - w[:, 2]), OTHER)
                c.region(lining((0, 0, 0.037), 0.0135, 0.036), PALE)
                c.ear((0, 0, 0.034), 0.06, ((0, 0, 0.037), 0.0135, 0.036))
                c.pop()
            c.pop()
        sockets = (0.031, -0.05, 0.022)
    elif kind == "dog":
        c.blob((0, 0.006, 0.014), (0.077, 0.076, 0.07), k=0.008)
        for s in (-1, 1):
            c.blob((s * 0.03, -0.028, -0.016), (0.043, 0.045, 0.04), k=0.028)
            c.blob((s * 0.03, -0.05, 0.043), (0.026, 0.018, 0.017), k=0.025)
            c.blob((s * 0.0165, -0.094, -0.024), (0.024, 0.027, 0.0225), k=0.012)  # flews
        c.blob((0, -0.066, -0.01), (0.034, 0.05, 0.03), k=0.026)
        c.region(oval((0, -0.098, -0.024), (0.045, 0.05, 0.034)), PALE)
        c.region(oval((late * 0.036, -0.064, 0.03), (0.027, 0.05, 0.031)), OTHER)
        for s in (-1, 1):
            c.push((s * 0.064, 0.004, 0.056), turned(s * 16, 8, s * -9))
            c.blob((s * 0.004, 0, -0.008), (0.0155, 0.026, 0.02), k=0.012)
            c.blob((s * 0.0135, -0.002, -0.05), (0.0105, 0.0335, 0.058), k=0.006)
            c.region(oval((s * 0.0155, -0.002, -0.048), (0.0215, 0.05, 0.068)), OTHER)
            c.ear((s * 0.013, 0, -0.05), 0.065)
            c.pop()
        sockets = (0.031, -0.08, 0.026)
    else:
        c.blob((0, 0.006, 0.014), (0.08, 0.077, 0.077), k=0.008)
        for s in (-1, 1):
            c.blob((s * 0.034, -0.03, -0.012), (0.044, 0.044, 0.042), k=0.028)
        limb(c, [(0, -0.052, 0.004, 0.038), (0, -0.092, -0.02, 0.0305), (0, -0.112, -0.062, 0.0245), (0, -0.122, -0.1, 0.0205), (0, -0.146, -0.124, 0.0185), (0, -0.172, -0.114, 0.0175)], 0.024)
        c.blob((0, -0.19, -0.105), (0.0085, 0.0085, 0.0085), k=0.007, mode="carve")
        for s in (-1, 1):
            c.push((s * 0.068, 0.014, 0.024), turned(s * -30, 0, s * 7))
            c.blob((s * 0.05, 0, -0.004), (0.064, 0.011, 0.07), k=0.008)
            c.blob((s * 0.05, -0.0135, -0.004), (0.051, 0.0085, 0.057), k=0.006, mode="carve")
            c.region(rim((s * 0.05, 0, -0.004), 0.064, 0.07, lambda w, s=s: 0.024 - s * w[:, 0]), FUR)
            c.region(lining((s * 0.053, 0, -0.004), 0.047, 0.055), PALE)
            c.ear((s * 0.056, 0, -0.004), 0.08, ((s * 0.053, 0, -0.004), 0.047, 0.055))
            c.pop()
            tusk = [(s * 0.034, -0.062, -0.028, 0.0095), (s * 0.041, -0.092, -0.045, 0.0085), (s * 0.043, -0.114, -0.044, 0.0055)]
            limb(c, tusk, 0.002)
            c.region(lambda w, s=s: np.maximum(oval((s * 0.041, -0.102, -0.042), (0.014, 0.034, 0.02))(w), 0.0275 - np.abs(w[:, 0])), PALE)
        sockets = (0.045, -0.07, 0.03)
    x, y, z = sockets
    for s in (-1, 1):
        c.blob((s * x, y, z), (0.0105, 0.013, 0.0105), k=0.011, mode="carve")


def _face(m: Mesh, c: Sewing, kind: str, fine: int) -> None:
    if kind == "bear":
        eyes, r = ((0.012, -0.02, 0.012), (0.39, -1, 0.25)), 0.0094
        nose(m, c, (0, -0.06, -0.018), 0.58, 0.02, 0.35, fine)
        mouth(m, c, (0, -0.06, -0.018), 0.07, -0.36, 0.52, fine)
    elif kind == "rabbit":
        eyes, r = ((0.012, -0.01, 0.01), (0.62, -1, 0.3)), 0.0078
        nose(m, c, (0, -0.036, -0.006), 0.36, -0.02, 0.24, fine, 0.002)
        mouth(m, c, (0, -0.036, -0.01), 0.1, -0.3, 0.5, fine)
    elif kind == "dog":
        eyes, r = ((0.012, -0.02, 0.012), (0.36, -1, 0.26)), 0.0088
        nose(m, c, (0, -0.074, -0.02), 0.72, 0.16, 0.42, fine, 0.0036)
        mouth(m, c, (0, -0.074, -0.02), 0.14, -0.42, 0.62, fine)
    else:
        eyes, r = ((0.02, -0.02, 0.012), (0.56, -1, 0.34)), 0.0082
        if fine:
            for i in range(5):  # creases across the trunk
                y, z = -0.09 - 0.0085 * i, -0.0155 - 0.0165 * i
                thread(m, [c.near((0, y + 0.018, z - 0.008), (q, -1, 0.5 - 0.09 * i), 0.0002) for q in (-0.75, -0.4, 0, 0.4, 0.75)], 0.0008, THREAD, 4, shade=0.8)
    o, d = eyes
    for s in (-1, 1):
        eye(m, c, (s * o[0], *o[1:]), (s * d[0], *d[1:]), r, fine)


def _make(kind: str, pose: str, worn: float, seed: int, fine: int, tied: bool) -> Skin:
    lies, (big, fat, _) = pose == "lie", BUILD[kind]
    c = Sewing((-0.23, -0.27, -0.2 if lies else -0.012), (0.23, 0.15, 0.47), seed)
    q = tempers(seed, pose)
    side = math.radians(q["side"])
    sewn, late = bool(c.rng.random() < 0.3 + 0.6 * worn) and kind == "bear", int(c.rng.choice([-1, 1]))
    c.push((0, 0, 0), None, big)
    neck = _body(c, q, pose, big, fat) * big
    if kind == "rabbit":
        c.blob((0, 0.1, 0.05), (0.032, 0.026, 0.032), k=0.006)
        c.region(oval((0, 0.112, 0.05), (0.04, 0.03, 0.04)), PALE)
    if kind == "dog":
        limb(c, [(0, 0.08, 0.05, 0.016), (0.03, 0.115, 0.045, 0.0155), (0.066, 0.12, 0.075, 0.0135), (0.075, 0.112, 0.112, 0.0095)], 0.01)
    c.pop()
    if kind == "rabbit":
        neck[2] -= 0.002
    nod = q["nod"] * (0.0 if lies else 1.0)
    c.push(neck, turned(q["look"], nod, q["tilt"] + q["side"] * 0.4))
    _head(c, kind, 13 if sewn else 0, late)
    head = c.stack[-1]
    c.pop()
    if lies:  # his back is what is flat
        c.f = np.swapaxes(c.f, 1, 2)[:, :, ::-1]
        shape, c.shape, lo = c.shape, c.f.shape, c.lo
        c.lo = np.zeros(3)
        settle(c, (shape[1] - 1) * c.h - (0.074 * big - lo[1]))
        c.f, c.shape, c.lo = np.ascontiguousarray(np.swapaxes(c.f[:, :, ::-1], 1, 2)), shape, lo
    else:
        settle(c)
    middle = lambda w: w[:, 0] - math.tan(side) * w[:, 2]
    r, t, _ = head
    low, top = (-0.2, 0.02) if lies else (0.028, 0.02)
    belly = (middle, lambda w: np.maximum.reduce([w[:, 1] + 0.02, w[:, 2] - 0.255 * big, (0.03 if lies else low) - w[:, 2]]))
    back = (middle, lambda w: np.maximum.reduce([0.03 * big - w[:, 1], w[:, 2] - 0.25 * big, top - w[:, 2]]))
    crown = (lambda w: (w - t) @ r[:, 0], lambda w: np.maximum(-((w - t) @ r[:, 2]), -0.074 * big - (w - t) @ r[:, 1]))

    def extras(m: Mesh) -> None:
        c.stack.append(head)
        m.frames.append(c.straight())
        _face(m, c, kind, fine)
        if sewn and fine:  # an ear put on again, by somebody in a hurry
            ear = turned(late * -14, -6, late * 47)
            for i in range(6):
                o = np.array((late * 0.0712, 0.004, 0.0665)) + ear @ np.array([-0.0245 + 0.0098 * i, 0, 0.012])
                thread(m, [c.near(o + ear @ np.array([0.0012 * t_, 0, 0.0056 * t_ - 0.018]), (0, -1, 0.12), 0.0004) for t_ in (-1.3, 0, 1.3)], 0.0012, THREAD, 4, shade=0.5)
        m.frames.pop()
        c.stack.pop()
        c.push((0, 0, 0), None, big)
        m.frames.append(c.straight())
        if fine and not lies:
            for s in (-1, 1):
                for i in (-1, 0, 1):  # three stitches over the toes
                    o = np.array((s * (0.119 + 0.001 * q["leg"] * s) + i * 0.0145, -0.196, 0.072))
                    thread(m, [c.near(o, (i * 0.1, -0.55 + 0.42 * t_, 1), 0.0003) for t_ in (0, 0.8, 1.7)], 0.0012, BLACK, 4)
        if tied:
            bowed(m, c, 0.247, -0.006, fine)
        m.frames.pop()
        c.pop()
    skin = finished(c, fine, worn, [belly, back, crown] if kind != "elephant" else [belly, back], extras)
    if lies:
        skin.v = np.stack([skin.v[:, 0], skin.v[:, 2] - 0.15, 0.074 * big - skin.v[:, 1]], -1)
    return skin
