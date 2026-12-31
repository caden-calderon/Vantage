"""Where the coats are: the hosts' own bedroom, tonight under the coats of twenty guests, and the little corridor before it. Axes of the plan, floor at 0.

The coats are sewn, not modelled: a pattern of back, fronts, sleeves and hood in the flat (s across, t down from the neck, metres), its seams joined, let go over the bed one after another by Blender's own cloth, each onto all that
lies there already. Then every skin is given its thickness, what nobody can see is taken away, and the rest is thinned by how much it bends. All of it is kept in out/cloth: only the first build after a change takes minutes."""

from __future__ import annotations

import hashlib
import heapq
import math
import os
from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import NamedTuple

import bpy
import numpy as np
from drape import KEPT
from forms import bend, loops, soft
from kit import Asset, Mesh, Tint, srgb
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import delaunay_2d_cdt
from palette import PALETTE
from paplan import CEIL
from paseats import rounder
from pathings import both_sides, crown, drawn_back, glass, tag
from prints import framed
from small import aimed, folded, garment, let_go, plugged
from things import at, ball, books, dim, flex, glow, lamp_table, pillow, quad
from walls import on, outlet, register, switch

BRASS = srgb("#a87c34", "chrome")

APART: dict = {}


# --- Cutting out: a garment in the flat
class Cut(NamedTuple):
    """Half of a garment from its middle outward; the other half is the same. Metres."""
    long: float = 1.0
    chest: float = 0.29
    hem: float = 0.35
    arm: float = 0.60
    slant: float = 52
    """how steeply its sleeves point down as it lies, degrees"""
    cuff: float = 0.145
    neck: float = 0.085
    shoulder: float = 0.215
    pit: float = 0.30
    """how far down the sleeve is set in"""
    lap: float = 0.04
    """how far one front reaches over the middle"""
    shut: float = 0.34
    """how far down the fronts meet: deep under lapels, 0.05 for what closes at the neck"""
    hood: float = 0.0
    """how high it stands over the neck, lying flat"""
    legs: tuple[float, float, float] | None = None
    """crotch, how wide a leg is at its foot, where the foot is: for a child who is put in whole"""
    cell: float = 0.03
    stub: tuple[int, float] = (0, 1.0)
    """the sleeve at that side (1: s > 0) is only so long, as a share: half of it is still inside out"""


def arms(c: Cut, side: int = 1) -> tuple[np.ndarray, ...]:
    a = math.radians(c.slant)
    d = np.array((math.cos(a), math.sin(a)))
    s = np.array((c.shoulder, 0.045))
    end = s + d * c.arm * (c.stub[1] if side == c.stub[0] else 1.0)
    return s, end, end + np.array((-d[1], d[0])) * c.cuff, np.array((c.chest, c.pit))


def steps(points: Sequence[Sequence[float]], cell: float) -> list[np.ndarray]:
    """Points along a line every `cell` or so, its corners among them."""
    out: list[np.ndarray] = []
    for a, b in pairwise([np.asarray(q, float) for q in points]):
        n = max(1, round(float(np.linalg.norm(b - a)) / cell))
        out += [a + (b - a) * i / n for i in range(n)]
    return [*out, np.asarray(points[-1], float)]


def dome(c: Cut, grow: float = 0.0) -> list[tuple[float, float]]:
    """A hood's outline from its crown to the neck."""
    q = np.linspace(0, 1, 7)
    w = c.neck + 0.055 - grow
    return [(w * math.sin(a) ** 0.9, -c.hood + grow + (c.hood - grow) * (1 - math.cos(a)) * 0.72) for a in q * math.pi / 2 * 1.0]


def sewn(c: Cut) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The pieces in the flat, joined: (n, 2) corners as s, t; triangles; for each triangle its piece (0 the back, 1 and -1 the fronts); for each corner how high it lies (0 back, 1 the front below, 2 the one over it).
    Triangles run so that the garment's outside is out when s is x, -t is y and the fronts lie on top."""
    h = c.cell

    def side(sgn: int) -> list[tuple[list[np.ndarray], bool]]:
        """From the neck's side to the middle of the hem, in stretches: whether a stretch is sewn to the other piece."""
        s, end, low, pit = arms(c, sgn)
        out = [(steps([(c.neck, 0.0), s, end], h), True), (steps([end, low], h), False)]
        if c.legs:
            crotch, wide, foot = c.legs
            k = wide * 0.42
            out += [(steps([low, pit, (c.hem, crotch * 0.92), (k + wide * 0.62, foot)], h), True), (steps([(k + wide * 0.62, foot), (k - wide * 0.38, foot)], h), False), (steps([(k - wide * 0.38, foot), (0.0, crotch)], h), True)]
        else:
            out += [(steps([low, pit, (c.hem, c.long)], h), True), (steps([(c.hem, c.long), (0.0, c.long)], h), False)]
        if c.hood:
            out = [(steps(dome(c), h), True), (steps([dome(c)[-1], (c.neck, 0.0)], h), True), *out]
        return out

    corner: list[tuple[float, float]] = []
    high: list[float] = []
    index: dict[tuple, int] = {}
    tris: list[np.ndarray] = []
    piece: list[np.ndarray] = []
    rng = np.random.default_rng(5)

    def cut(loop: list[tuple[np.ndarray, bool]], which: int, z: float) -> None:
        rim = np.array([q for q, _ in loop])
        n = len(rim)
        lo, hi = rim.min(0), rim.max(0)
        rows, cols = np.arange(lo[1], hi[1], h * 0.866), np.arange(lo[0], hi[0] + h, h)
        inner = np.array([(x + h / 2 * (j % 2), y) for j, y in enumerate(rows) for x in cols]) + rng.normal(0, h * 0.05, (len(rows) * len(cols), 2))
        inside, far = np.zeros(len(inner), bool), np.full(len(inner), 9.0)
        for a, b in zip(rim, np.roll(rim, -1, 0), strict=True):
            if (a[1] > b[1]) != (b[1] > a[1]) or a[1] != b[1]:
                over = (a[1] > inner[:, 1]) != (b[1] > inner[:, 1])
                inside ^= over & (inner[:, 0] < (b[0] - a[0]) * (inner[:, 1] - a[1]) / (b[1] - a[1] if b[1] != a[1] else 1e-9) + a[0])
            k = np.clip(((inner - a) @ (b - a)) / max((b - a) @ (b - a), 1e-12), 0, 1)
            far = np.minimum(far, np.linalg.norm(inner - a - k[:, None] * (b - a), axis=1))
        v = np.vstack([rim, inner[inside & (far > h * 0.62)]])
        q, _, f, came, _, _ = delaunay_2d_cdt([Vector(p) for p in v], [(i, (i + 1) % n) for i in range(n)], [list(range(n))], 1, 1e-7)
        f_ = np.array([[came[i][0] for i in g] for g in f if len(g) == 3])
        turn = np.cross(np.c_[v[f_[:, 1]] - v[f_[:, 0]], np.zeros(len(f_))], np.c_[v[f_[:, 2]] - v[f_[:, 0]], np.zeros(len(f_))])[:, 2]
        f_[turn < 0] = f_[turn < 0][:, ::-1]
        new = np.empty(len(v), int)
        for i, p in enumerate(v):
            key = (round(float(p[0]), 4) + 0.0, round(float(p[1]), 4) + 0.0) if i < n and loop[i][1] else (which, i)
            if key not in index:
                index[key] = len(corner)
                corner.append((float(p[0]), float(p[1])))
                high.append(z)
            elif i < n and loop[i][1]:
                high[index[key]] = 0.5
            new[i] = index[key]
        tris.append(new[f_] if which == 0 else new[f_])
        piece.append(np.full(len(f_), which))

    def round_(stretches: list[tuple[list[np.ndarray], bool]], sgn: int = 1) -> list[tuple[np.ndarray, bool]]:
        """Stretches end to end; where two meet the corner is sewn if either is."""
        out: list[list] = []
        for q, fast in stretches:
            for i, p in enumerate(q):
                p = p * (sgn, 1)
                if out and np.allclose(out[-1][0], p, atol=1e-7):
                    out[-1][1] |= fast
                elif not (i == len(q) - 1 and np.allclose(out[0][0], p, atol=1e-7)):
                    out.append([p, fast])
                else:
                    out[0][1] |= fast
        return [(p, bool(f)) for p, f in out]

    turned = lambda st: [([p * (-1, 1) for p in q][::-1], fast) for q, fast in st[::-1]]
    right, left = side(1), side(-1)
    neck = [] if c.hood else [(steps([(-c.neck, 0.0), (-c.neck * 0.55, 0.017), (c.neck * 0.55, 0.017), (c.neck, 0.0)], h), False)]
    cut(round_([*right, *turned(left), *neck]), 0, 0.0)
    foot = c.legs[0] if c.legs else c.long
    for sgn, st, z in ((1, right, 2.0), (-1, left, 1.0)):
        lap = c.lap if not c.legs else 0.0
        if c.hood:  # its front is a rim round the face
            rim = 0.075
            face = dome(c, rim)
            edge = [(-lap, foot - 0.03 if c.legs else foot), (-lap, c.shut), *[(x, t) for x, t in face[::-1]]]
            edge[-1] = (0.0, face[0][1])
            close = [(steps([edge[-1], (0.0, -c.hood)], h), True)]
        else:
            edge, close = [(-lap, foot - 0.03 if c.legs else foot), (-lap, c.shut), (c.neck, 0.0)], []
        cut(round_([*st, (steps([(0.0, foot), *edge], h), False), *close], sgn), sgn, z)
    f = np.vstack(tris)
    which = np.concatenate(piece)
    # s, t turned into x, -y looks at the pieces from behind: the fronts' faces go round the other way than they were cut, the back's do not
    v = np.array(corner)
    a = v[f]
    way = (a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0])
    want = np.where(which == 0, 1.0, -1.0)
    f[way * want < 0] = f[way * want < 0][:, ::-1]
    return v, f, which, np.array(high)


# --- Letting it fall
class Feel(NamedTuple):
    """How a cloth behaves."""
    mass: float = 0.10
    stretch: float = 40.0
    stiff: float = 0.6
    """against bending"""
    grip: float = 25.0
    thick: float = 0.006
    """of what one sees: its skin with lining and wadding"""


AIR = 1.0
WEIGHT = 1.5
"""Against true weight: springs as stiff as these must be hold a coat up like a tent otherwise."""


def key_of(*what: object) -> str:
    h = hashlib.sha1()
    for w in what:
        h.update(repr(np.shape(w)).encode() + np.round(w, 5).tobytes() if isinstance(w, np.ndarray) else repr(w).encode())
    return h.hexdigest()[:20]


def kept(key: str, make: Callable[[], dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """What was worked out before, or is now."""
    file = KEPT / f"c{key}.npz"
    if not file.exists():
        KEPT.mkdir(parents=True, exist_ok=True)
        part = file.with_name(f"c{key}.{os.getpid()}.npz")
        np.savez(part, **make())
        part.replace(file)
    with np.load(file) as z:
        return dict(z)


def settle(start: np.ndarray, rest: np.ndarray, faces: np.ndarray, onto: tuple[np.ndarray, np.ndarray], feel: Feel, frames: int = 84, pins: np.ndarray | None = None, gap: float = 0.005, seed: int = 0) -> np.ndarray:
    """Where a cloth comes to lie that is let go at `start` over `onto`. rest: its shape in the flat, (n, 3). pins: which corners somebody holds."""
    key = key_of(start, rest, faces, onto[0], onto[1], tuple(feel)[:4], frames, pins if pins is not None else 0, gap, seed, 12, WEIGHT, AIR)

    def make() -> dict[str, np.ndarray]:
        old = bpy.context.window.scene
        sc = bpy.data.scenes.new("fall")
        bpy.context.window.scene = sc
        made = []

        def thing(name: str, v: np.ndarray, f: np.ndarray) -> bpy.types.Object:
            me = bpy.data.meshes.new(name)
            me.from_pydata(np.asarray(v, float).tolist(), [], np.asarray(f).tolist())
            me.update()
            ob = bpy.data.objects.new(name, me)
            sc.collection.objects.link(ob)
            made.append(ob)
            return ob

        below = thing("below", *onto)
        col = below.modifiers.new("c", "COLLISION").settings
        below.collision.thickness_outer, below.collision.thickness_inner, below.collision.cloth_friction, below.collision.damping = 0.004, 0.05, feel.grip, 0.6
        assert col is not None
        ob = thing("cloth", start, faces)
        ob.shape_key_add(name="start")
        flat = ob.shape_key_add(name="flat", from_mix=False)
        flat.data.foreach_set("co", np.asarray(rest, np.float32).ravel())
        flat.value = 0.0  # it is there for its lengths alone
        mod = ob.modifiers.new("cloth", "CLOTH")
        s, c = mod.settings, mod.collision_settings
        s.quality, s.mass, s.air_damping, sc.gravity = 10, feel.mass, AIR, (0, 0, -9.81 * WEIGHT)
        s.tension_stiffness = s.compression_stiffness = feel.stretch
        s.shear_stiffness, s.bending_stiffness = feel.stretch * 0.3, feel.stiff
        s.tension_damping = s.compression_damping = s.shear_damping = 12
        s.bending_damping = 0.8
        s.rest_shape_key = flat
        if pins is not None:
            g = ob.vertex_groups.new(name="held")
            g.add(np.flatnonzero(pins).tolist(), 1.0, "REPLACE")
            s.vertex_group_mass = "held"
        c.collision_quality, c.distance_min, c.friction = 6, 0.006, feel.grip
        c.use_self_collision, c.self_distance_min, c.self_friction = True, gap, 8
        mod.point_cache.frame_start, mod.point_cache.frame_end = 1, frames + 1
        q = np.empty(len(start) * 3)
        for i in range(1, frames + 1):
            sc.frame_set(i)
        me = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        me.vertices.foreach_get("co", q)
        for o in made:
            d = o.data
            bpy.data.objects.remove(o)
            bpy.data.meshes.remove(d)
        bpy.context.window.scene = old
        bpy.data.scenes.remove(sc)
        q = q.reshape(-1, 3)
        if not np.isfinite(q).all() or np.abs(q - start).max() > 4:
            raise RuntimeError(f"the cloth flew apart: {q.min(0)} to {q.max(0)}")
        return {"v": q.astype(np.float32)}

    return kept(key, make)["v"].astype(float)


# --- How it is thrown: each of these moves the corners of a garment that hovers flat over the bed
def over(v: np.ndarray, which: np.ndarray, a: Sequence[float], b: Sequence[float], r: float = 0.03, up: bool = True, back: float = 0.0) -> np.ndarray:
    """Folds what lies to the left of the way from a to b (in x, y) over, upward or under, round a bend of radius r. which: the corners it goes for. back: how far short of flat it stays, degrees."""
    v = v.copy()
    a_, b_ = np.asarray(a, float), np.asarray(b, float)
    way = (b_ - a_) / np.linalg.norm(b_ - a_)
    left = np.array((-way[1], way[0]))
    d = (v[:, :2] - a_) @ left
    m = which & (d > 0)
    k = 1 if up else -1
    z = v[m, 2] * k
    top = math.pi - math.radians(back)
    turn = np.minimum(d[m] / r, top)
    rest = d[m] - turn * r
    out, high = np.sin(turn) * (r - z) + np.cos(turn) * rest, r - np.cos(turn) * (r - z) + np.sin(turn) * rest
    v[m, :2] += np.outer(out - d[m], left)
    v[m, 2] = high * k
    return v


def swung(v: np.ndarray, which: np.ndarray, about: Sequence[float], turn: float, soft: float = 0.16) -> np.ndarray:
    """Turns part of it in its plane round a point, more the farther from it: an arm put down otherwise than it was cut."""
    v = v.copy()
    d = v[:, :2] - np.asarray(about, float)
    r = np.linalg.norm(d, axis=1)
    a = np.radians(turn) * np.clip(r / soft, 0, 1) * which
    c, s = np.cos(a), np.sin(a)
    v[:, 0], v[:, 1] = about[0] + d[:, 0] * c - d[:, 1] * s, about[1] + d[:, 0] * s + d[:, 1] * c
    return v


# --- From what fell to what one sees
def edges_of(f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each edge once (m, 2); for each triangle its three edges; how many triangles an edge has."""
    e = np.sort(np.stack([f, np.roll(f, -1, 1)], -1).reshape(-1, 2), axis=1)
    one, back, many = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    return one, back.reshape(-1, 3), many


def finer(v: np.ndarray, f: np.ndarray, more: np.ndarray, calm: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every triangle in four, and what bends bent evenly: corners drawn toward the mean of their neighbours and pushed back out, so that nothing shrinks. more: what goes along with each corner. Triangle i becomes 4 i .. 4 i + 3."""
    e, of, many = edges_of(f)
    n = len(v)
    v, more = np.vstack([v, v[e].mean(1)]), np.vstack([more, more[e].mean(1)])
    a, b, c = f.T
    ab, bc, ca = (of + n).T
    f = np.stack([np.c_[a, ab, ca], np.c_[ab, b, bc], np.c_[ca, bc, c], np.c_[ab, bc, ca]], 1).reshape(-1, 3)
    e, _, many = edges_of(f)
    rim = np.zeros(len(v), bool)
    rim[e[many != 2]] = True
    keep = ~(rim[e[:, 0]] & rim[e[:, 1]] & (many == 2))
    keep &= ~(rim[e[:, 0]] ^ rim[e[:, 1]])
    link = e[keep]  # a rim is drawn smooth along itself alone
    for k in range(2 * calm):
        s, w = np.zeros_like(v), np.zeros(len(v))
        for i, j in ((0, 1), (1, 0)):
            np.add.at(s, link[:, i], v[link[:, j]])
            np.add.at(w, link[:, i], 1)
        inner = e[(rim[e[:, 0]] ^ rim[e[:, 1]])]
        for i, j in ((0, 1), (1, 0)):  # what is inside does look at the rim
            m = ~rim[inner[:, i]]
            np.add.at(s, inner[m, i], v[inner[m, j]])
            np.add.at(w, inner[m, i], 1)
        v = v + (s / np.maximum(w, 1)[:, None] - v) * (w > 0)[:, None] * (0.55 if k % 2 == 0 else -0.53)
    return v, f, more


def normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    w = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    out = np.zeros_like(v)
    for k in range(3):
        np.add.at(out, f[:, k], w)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def seen_from(v: np.ndarray, n: np.ndarray, tree: BVHTree, eyes: np.ndarray, off: float = 0.0025) -> np.ndarray:
    """Which corners somebody sees who stands at any of the eyes."""
    out = np.zeros(len(v), bool)
    order = np.arange(len(eyes))
    for i, (p, w) in enumerate(zip(v, n, strict=True)):
        start = Vector(p + w * off)
        for k in order:
            d = eyes[k] - p
            if d @ w < -0.12 * np.linalg.norm(d):
                continue
            way = Vector(eyes[k]) - start
            far = way.length
            if tree.ray_cast(start, way / far, far)[2] is None:
                out[i] = True
                if k != order[0]:  # the next one is most likely seen from there as well
                    order = np.r_[k, order[order != k]]
                break
    return out


def thinner(v: np.ndarray, more: np.ndarray, f: np.ndarray, kind: np.ndarray, off: float, slack: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Takes corners away as long as the skin stays within about `off` metres of where it was: many triangles in a fold, few on what is even. kind: for each triangle what it is made of; where two kinds meet, and where the skin ends, the line stays.
    slack: corners at which the skin was only cut because nobody sees on; there it may move."""
    n = len(v)
    nor = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area = np.linalg.norm(nor, axis=1)
    good = area > 1e-10
    f, kind, nor, area = f[good], kind[good], nor[good], area[good]
    nor /= area[:, None]
    # Each corner's planes, weighted by area; a quadric in ten numbers
    quad = np.zeros((n, 10))
    weight = np.zeros(n)
    ii, jj = np.triu_indices(4)
    pl = np.c_[nor, -(nor * v[f[:, 0]]).sum(1)]
    for k in range(3):
        np.add.at(quad, f[:, k], pl[:, ii] * pl[:, jj] * area[:, None])
        np.add.at(weight, f[:, k], area)
    e, of, many = edges_of(f)
    lo, hi = np.full(len(e), 1 << 30), np.full(len(e), -1)
    np.minimum.at(lo, of.ravel(), np.repeat(kind, 3))
    np.maximum.at(hi, of.ravel(), np.repeat(kind, 3))
    line = (many != 2) | (lo != hi)
    face_of = np.zeros(len(e), int)
    face_of[of.ravel()] = np.repeat(np.arange(len(f)), 3)
    lines = [set() for _ in range(n)]  # type: list[set[int]]
    for k in np.flatnonzero(line):
        a, b = e[k]
        d = v[b] - v[a]
        w = np.cross(d, nor[face_of[k]])
        long = np.linalg.norm(w)
        if long < 1e-12:
            continue
        w /= long
        q = np.r_[w, -(w @ v[a])]
        loose = slack is not None and many[k] == 1 and slack[a] and slack[b]
        for i in (a, b):
            quad[i] += q[ii] * q[jj] * long**2 * (0.02 if loose else 1.5)
        lines[a].add(int(b))
        lines[b].add(int(a))
    quad /= np.maximum(weight, 1e-12)[:, None]
    q_ = [tuple(r) for r in quad.tolist()]
    pos = [tuple(p) for p in v.tolist()]
    mor = more.copy()
    tri: list[list[int] | None] = f.tolist()
    at: list[set[int]] = [set() for _ in range(n)]
    for k, t in enumerate(tri):
        for i in t:  # type: ignore[union-attr]
            at[i].add(k)
    age = [0] * n
    size = [1.0] * n
    most = off * off

    def cost(q: tuple, p: tuple) -> float:
        x, y, z = p
        return q[0] * x * x + 2 * q[1] * x * y + 2 * q[2] * x * z + 2 * q[3] * x + q[4] * y * y + 2 * q[5] * y * z + 2 * q[6] * y + q[7] * z * z + 2 * q[8] * z + q[9]

    def best(a: int, b: int) -> tuple[float, float] | None:
        """How much is lost if b goes into a, and where along the edge the corner that stays should lie."""
        la, lb = len(lines[a]), len(lines[b])
        on = b in lines[a]
        if (la and lb and not on) or (on and la != 2 and lb != 2):
            return None
        wa, wb = size[a], size[b]
        q = tuple((x * wa + y * wb) / (wa + wb) for x, y in zip(q_[a], q_[b], strict=True))
        pa, pb = pos[a], pos[b]
        where = (0.0, 1.0, 0.5, 0.25, 0.75)
        if la != 2 and la > 0:
            where = (0.0,)
        elif lb != 2 and lb > 0:
            where = (1.0,)
        elif la and not on:
            where = (0.0,)
        elif lb and not on:
            where = (1.0,)
        c, s = min((cost(q, tuple(x + (y - x) * s for x, y in zip(pa, pb, strict=True))), s) for s in where)
        d2 = sum((x - y) ** 2 for x, y in zip(pa, pb, strict=True))
        return max(c, 0.0) + d2 * most * 9.0, s  # an edge of a hand's length costs what a fault does

    heap: list[tuple[float, int, int, int, int, float]] = []
    for a, b in e.tolist():
        if r := best(a, b):
            if r[0] < most:
                heapq.heappush(heap, (r[0], a, b, 0, 0, r[1]))
    while heap:
        _, a, b, ta, tb, s = heapq.heappop(heap)
        if age[a] != ta or age[b] != tb or not at[a] or not at[b]:
            continue
        both = at[a] & at[b]
        if not both or len(both) > 2:
            continue
        ring = lambda i: {j for k in at[i] for j in tri[k]} - {i}  # type: ignore[union-attr]
        ra, rb = ring(a), ring(b)
        if len(ra & rb) != len(both):
            continue
        p = tuple(x + (y - x) * s for x, y in zip(pos[a], pos[b], strict=True))
        fine = True
        for i in (a, b):
            for k in at[i] - both:
                t = tri[k]
                c = [pos[j] for j in t]  # type: ignore[union-attr]
                g = [p if j == i else pos[j] for j in t]  # type: ignore[union-attr]
                n0, n1 = _cross(c), _cross(g)
                l0, l1 = math.sqrt(sum(x * x for x in n0)), math.sqrt(sum(x * x for x in n1))
                if l1 < 1e-9 or sum(x * y for x, y in zip(n0, n1, strict=True)) < 0.35 * l0 * l1:
                    fine = False
                    break
                long = max(sum((x - y) ** 2 for x, y in zip(g[m], g[(m + 1) % 3], strict=True)) for m in range(3))
                if l1 < 0.10 * long and l1 / long < 0.8 * l0 / max(max(sum((x - y) ** 2 for x, y in zip(c[m], c[(m + 1) % 3], strict=True)) for m in range(3)), 1e-12):  # no slivers
                    fine = False
                    break
            if not fine:
                break
        if not fine:
            continue
        wa, wb = size[a], size[b]
        q_[a] = tuple((x * wa + y * wb) / (wa + wb) for x, y in zip(q_[a], q_[b], strict=True))
        size[a] = wa + wb
        pos[a] = p
        mor[a] = mor[a] + (mor[b] - mor[a]) * s
        for k in both:
            for j in tri[k]:  # type: ignore[union-attr]
                at[j].discard(k)
            tri[k] = None
        for k in at[b]:
            tri[k] = [a if j == b else j for j in tri[k]]  # type: ignore[union-attr]
            at[a].add(k)
        at[b] = set()
        for j in lines[b]:
            lines[j].discard(b)
            if j != a:
                lines[j].add(a)
                lines[a].add(j)
        lines[a].discard(b)
        lines[b] = set()
        age[a] += 1
        age[b] += 1
        for j in ring(a):
            if r := best(a, j):
                if r[0] < most:
                    heapq.heappush(heap, (r[0], a, j, age[a], age[j], r[1]))
    left = np.array([k for k, t in enumerate(tri) if t is not None], int)
    g = np.array([tri[k] for k in left], int).reshape(-1, 3)
    used, g = np.unique(g, return_inverse=True)
    return np.array(pos)[used], mor[used], g.reshape(-1, 3), kind[left]


def _cross(c: Sequence[Sequence[float]]) -> tuple[float, float, float]:
    a, b, d = c
    ux, uy, uz, vx, vy, vz = b[0] - a[0], b[1] - a[1], b[2] - a[2], d[0] - a[0], d[1] - a[1], d[2] - a[2]
    return uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx


# --- The bed, and who put what on it
BED = (7.83, 1.23, 9.20, 3.135)
TOP = 0.57
"""Its spread's upper face."""
NEST = (8.48, 2.26, 9.0)
"""Where the child lay: the middle, and how her back was turned (degrees from the bed's length)."""


class Look(NamedTuple):
    """What a coat is made of. Materials and tints of its outside, its lining, of the strip inside its fronts and its collar."""
    outer: tuple[str, str]
    lining: tuple[str, str]
    facing: tuple[str, str] | None = None
    collar: tuple[str, str] | None = None
    weave: float = 4.0
    """how much finer than the palette has the stuff"""


Pose = Callable[[np.ndarray, np.ndarray, np.ndarray, Cut], np.ndarray]


class Coat(NamedTuple):
    name: str
    house: str
    cut: Cut
    feel: Feel
    look: Look
    at: tuple[float, float]
    turn: float
    """where its neck points, degrees from the plan's x"""
    pose: Pose = lambda v, right, left, c: v
    down: bool = False
    """thrown on its face"""
    crumpled: tuple[float, float, float] = (0.88, 0.93, 0.018)
    """how much shorter it is across and along than it was cut, and how high its folds stand to begin with"""
    seed: int = 0
    drop: float = 0.03


COATS: list[Coat] = []


def mound(cx: float, cy: float, turn: float, long: float, wide: float, high: float, z: float, head: float = 0.0, n: int = 22, m: int = 9) -> tuple[np.ndarray, np.ndarray]:
    """Somebody small, asleep on her side with her knees drawn up, as whatever lies on her takes it: an oval that is round on top, higher at its head end."""
    t, r = np.arange(n) / n * 2 * math.pi, np.linspace(1, 0, m)
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    v = []
    for q in r:
        a, b = q * wide / 2 * np.cos(t), q * long / 2 * np.sin(t)
        a = a * (1 + 0.10 * np.sin(t * 2 + 0.6)) + 0.03 * np.sin(b / long * 5)
        h = high * (1 - q**2.6) ** 0.55 * (1 + head * np.clip(b / (long / 2), -1, 1))
        v.append(np.c_[cx + a * c - b * s, cy + a * s + b * c, z + h])
    v = [np.c_[v[0][:, :2], np.full(n, z - 0.05)], *v]
    f = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(m) for i in range(n)]
    return np.vstack(v), np.array([t for a, b, c_, d in f for t in ((a, b, c_), (a, c_, d))])


def joined(*parts: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    v, f, n = [], [], 0
    for a, b in parts:
        v.append(a)
        f.append(b + n)
        n += len(a)
    return np.vstack(v), np.vstack(f)


def block(x0: float, y0: float, z0: float, x1: float, y1: float, z1: float, r: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """A box with a round upper edge, in triangles."""
    rows = []
    for a in np.linspace(0, math.pi / 2, 5):
        d, z = r * (1 - math.cos(a)), z1 - r + r * math.sin(a)
        rows.append([(x0 + d, y0 + d, z), (x1 - d, y0 + d, z), (x1 - d, y1 - d, z), (x0 + d, y1 - d, z)])
    v = np.array([[(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], *rows]).reshape(-1, 3)
    f = [t for j in range(5) for i in range(4) for a, b, c, d in [(j * 4 + i, j * 4 + (i + 1) % 4, j * 4 + 4 + (i + 1) % 4, j * 4 + 4 + i)] for t in ((a, b, c), (a, c, d))]
    return v, np.array([*f, (20, 21, 22), (20, 22, 23)])


def room_below() -> tuple[np.ndarray, np.ndarray]:
    """What stands there before the first coat comes: the bed, dented where most of the weight lies, its headboard, two walls, the floor."""
    x0, y0, x1, y1 = BED
    v, f = block(x0, y0, 0.02, x1, y1, TOP, 0.06)
    n = 15
    u, w = np.meshgrid(np.linspace(x0 + 0.06, x1 - 0.06, n), np.linspace(y0 + 0.06, y1 - 0.02, n + 4))
    g = np.c_[u.ravel(), w.ravel(), (TOP + 0.001 - 0.045 * np.exp(-(((u - NEST[0]) / 0.30) ** 2) - ((w - NEST[1]) / 0.42) ** 2)).ravel()]
    q = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(n + 3) for i in range(n - 1)]
    top = g, np.array([t for a, b, c, d in q for t in ((a, b, c), (a, c, d))])
    big = [block(4.0, -1.0, -0.4, 9.5, 3.6, 0.0, 0.002), block(9.222, -1.0, -0.2, 9.6, 3.6, 2.6, 0.002), block(4.0, 3.32, -0.2, 9.5, 3.7, 2.6, 0.002)]
    head = block(x0 - 0.02, y1, 0.0, x1, y1 + 0.17, 0.98, 0.004)
    return joined((v, f[:-2]), top, *big, head)


def outside(v: np.ndarray, f: np.ndarray, keep: int) -> tuple[np.ndarray, np.ndarray]:
    """Without what lies buried: a cloth that falls now never gets there. The first `keep` triangles stay whatever they are."""
    tree = BVHTree.FromPolygons(v.tolist(), f.tolist())
    ways = [Vector((0, 0, 1))] + [Vector((math.cos(a) * s, math.sin(a) * s, math.sqrt(1 - s * s))) for s in (0.6, 0.95) for a in np.arange(6) * math.pi / 3 + s]
    free = np.zeros(len(v), bool)
    for i in np.unique(f[keep:]):
        p = Vector(v[i])
        for k, w in enumerate(ways):
            if tree.ray_cast(p + w * 0.004, w, 0.8)[2] is None:
                free[i] = True
                if k:
                    ways.insert(0, ways.pop(k))
                break
    ok = free[f].any(1)
    ok[:keep] = True
    used, g = np.unique(f[ok], return_inverse=True)
    v, g = v[used], g.reshape(-1, 3)
    # Every triangle turned to the side something may come from: cloth that got behind one is brought back to its front.
    n = np.cross(v[g[:, 1]] - v[g[:, 0]], v[g[:, 2]] - v[g[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    mid = v[g].mean(1)
    for i in range(keep, len(g)):
        if abs(n[i, 2]) > 0.3:
            wrong = n[i, 2] < 0
        else:
            a, b = (tree.ray_cast(Vector(mid[i] + n[i] * s * 0.004), Vector(n[i] * s), 0.3)[2] is None for s in (1, -1))
            wrong = b if a != b else n[i, :2] @ (mid[i, :2] - (8.5, 2.2)) < 0
        if wrong:
            g[i] = g[i][::-1]
    return v, g


class Lies(NamedTuple):
    """A garment where it came to rest: corners, their place in the flat, triangles, and which piece each belongs to."""
    v: np.ndarray
    flat: np.ndarray
    f: np.ndarray
    piece: np.ndarray


def placed(c: Coat) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A coat in the air over the bed, thrown as it will be: start, rest, triangles, pieces, flat."""
    flat_, f, piece, high = sewn(c.cut)
    rest = np.c_[flat_[:, 0], -flat_[:, 1], high * 0.011]
    right, left = np.zeros(len(rest), bool), np.zeros(len(rest), bool)
    right[np.unique(f[piece == 1])] = True
    left[np.unique(f[piece == -1])] = True
    v = c.pose(rest.copy(), right, left, c.cut)
    own = np.random.default_rng(c.seed)
    v[:, 1] += c.cut.long * 0.45
    ph, k = own.uniform(0, 6, 4), own.uniform(-0.5, 0.5, 2)
    v[:, 2] += c.crumpled[2] * (np.sin(v[:, 0] * 17 + k[0] * v[:, 1] * 17 + ph[0]) + 0.8 * np.sin(v[:, 1] * 13 + k[1] * v[:, 0] * 13 + ph[1]) + 0.4 * np.sin(v[:, 0] * 31 + v[:, 1] * 23 + ph[2]))
    v[:, :2] *= c.crumpled[:2]
    if c.down:
        v = v * (-1, 1, -1)
    a = math.radians(c.turn - 90)
    q = np.c_[v[:, 0] * math.cos(a) - v[:, 1] * math.sin(a) + c.at[0], v[:, 0] * math.sin(a) + v[:, 1] * math.cos(a) + c.at[1], v[:, 2]]
    every = np.ones(len(q), bool)  # what would go through the wall or the headboard goes up it
    q = over(q, every, (9.15, 3.0), (9.15, 0.0), 0.05, back=90)
    q = over(q, every, (7.0, BED[3] - 0.07), (9.0, BED[3] - 0.07), 0.05, back=90)
    return q, rest, f, piece, flat_


def heap(most: int = 99) -> tuple[list[Lies], tuple[np.ndarray, np.ndarray]]:
    """All of them as they lie, and what they lie on."""
    base = room_below()
    fixed = len(base[1])
    below, done = base, []
    for i, c in enumerate(COATS[:most]):
        if c.name == "child":  # she lay down here
            below = joined(below, mound(NEST[0], NEST[1], NEST[2], 0.78, 0.44, 0.17, TOP + 0.01, 0.12))
            continue
        q, rest, f, piece, flat_ = placed(c)
        under = BVHTree.FromPolygons(below[0].tolist(), below[1].tolist())
        lift = 0.0
        for p in q[::3]:
            if (hit := under.ray_cast(Vector((p[0], p[1], 2.4)), Vector((0, 0, -1)))[0]) is not None:
                lift = max(lift, hit.z - p[2])
        q[:, 2] += lift + c.drop
        lo, hi = q.min(0) - 0.22, q.max(0) + 0.22
        near = ((below[0][below[1]].max(1) > lo)[:, :2] & (below[0][below[1]].min(1) < hi)[:, :2]).all(1)
        used, g = np.unique(below[1][near], return_inverse=True)
        x = settle(q, rest, f, (below[0][used], g.reshape(-1, 3)), c.feel, seed=c.seed)
        done.append(Lies(x, flat_, f, piece))
        below = outside(*joined(below, (x, f)), fixed)
        print(f"    {i:2d} {c.name}: lies {np.round(x.min(0), 2)} to {np.round(x.max(0), 2)}, {len(below[1])} below the next", flush=True)
    return done, base


# Ways to throw one
def _side(v: np.ndarray, s: int) -> np.ndarray:
    return v[:, 0] * s > 0


def opened(s: int, a: float = 0.17, b: float = 0.10) -> Pose:
    """One front laid back like the cover of a book: its lining looks up. s: 1 the front at +x."""
    return lambda v, right, left, c: over(v, right, (a, -c.long), (b, 0.1), 0.03) if s > 0 else over(v, left, (-b, 0.1), (-a, -c.long), 0.03)


def both(*poses: Pose) -> Pose:
    def go(v: np.ndarray, right: np.ndarray, left: np.ndarray, c: Cut) -> np.ndarray:
        for q in poses:
            v = q(v, right, left, c)
        return v
    return go


def arm(s: int, turn: float) -> Pose:
    """An arm put down at another angle: turn above 0 lifts it away from the body, below 0 lays it along."""
    def go(v: np.ndarray, right: np.ndarray, left: np.ndarray, c: Cut) -> np.ndarray:
        a, b = np.array((c.shoulder, -0.045)), np.array((c.chest, -c.pit))
        out = (v[:, 0] * s - a[0]) * (b - a)[1] - (v[:, 1] - a[1]) * (b - a)[0]
        return swung(v, (out < 0) & _side(v, s), (s * (a[0] + b[0]) / 2, (a[1] + b[1]) / 2), turn * s, 0.2)
    return go


def across(s: int, high: float = 0.10) -> Pose:
    """An arm that lies over the breast."""
    def go(v: np.ndarray, right: np.ndarray, left: np.ndarray, c: Cut) -> np.ndarray:
        a, b = (s * (c.shoulder + 0.05), 0.02), (s * (c.chest + 0.05), -c.pit - high)
        return over(v, _side(v, s), *((b, a) if s < 0 else (a, b)), 0.045)
    return go


def tail(t: float, tilt: float = 0.0, up: bool = True, r: float = 0.05) -> Pose:
    """Folded across at t: its lower part comes up over the rest (or lies under it)."""
    return lambda v, right, left, c: over(v, np.ones(len(v), bool), (0.6, -t - tilt), (-0.6, -t + tilt), r, up)


def half(s: int = 1, x: float = 0.0, up: bool = True) -> Pose:
    """Folded lengthwise, as one lays it over an arm."""
    return lambda v, right, left, c: over(v, np.ones(len(v), bool), *(((x, -2.0), (x, 0.6)) if s < 0 else ((x, 0.6), (x, -2.0))), 0.05, up)


# --- Whose they are
LONG = Cut(long=1.06, chest=0.30, hem=0.37, arm=0.61, shut=0.36, cell=0.031)
SHORT = Cut(long=0.70, chest=0.30, hem=0.29, arm=0.61, shut=0.26)
HERS = Cut(long=1.02, chest=0.27, hem=0.38, arm=0.56, shoulder=0.20, cuff=0.14, shut=0.30, cell=0.031)
CHILD = Cut(long=0.50, chest=0.215, hem=0.225, arm=0.37, shoulder=0.15, neck=0.07, pit=0.215, cuff=0.11, shut=0.04, cell=0.026)
HEAVY = Feel(0.13, 45, 0.45, 30, 0.007)
PLAIN_ = Feel(0.10, 40, 0.25, 25, 0.005)
LIGHT = Feel(0.07, 35, 0.15, 18, 0.005)
PADDED = Feel(0.09, 40, 0.5, 18, 0.014)
STIFF = Feel(0.12, 50, 0.8, 28, 0.007)
CLOTH, WOOL, NYLON = "cloth_plain", "wool", "curtain"

COATS += [
    # What lies underneath, and hangs over the edges
    Coat("loden", "dinner", LONG, HEAVY, Look((CLOTH, "#4c5a3a"), (NYLON, "#6a6248"), collar=(CLOTH, "#3e4a30")), (8.20, 1.52), 118, both(arm(1, 34), arm(-1, -20)), seed=1),
    Coat("navy", "icicles", LONG, HEAVY, Look((CLOTH, "#2a3450"), (NYLON, "#8c2f34")), (8.16, 2.62), 172, both(arm(-1, 30)), seed=2),
    Coat("down", "show", Cut(long=0.98, chest=0.30, hem=0.34, arm=0.58, shut=0.05, hood=0.31, cell=0.031), PADDED, Look((NYLON, "#1f6f74"), (NYLON, "#3a3a44")), (8.86, 1.82), 80, arm(1, 25), seed=3),
    Coat("duffle", "kids", Cut(long=0.88, chest=0.29, hem=0.33, arm=0.58, shut=0.05, hood=0.32, cell=0.031), HEAVY, Look((CLOTH, "#7a2230"), ("plaid", "#8a8478")), (8.10, 1.66), 52, both(opened(-1), arm(1, 20)), seed=4),
    Coat("fleece", "couple", SHORT, STIFF, Look((CLOTH, "#5f7f9f"), ("plush", "#e0d2b4"), ("plush", "#e0d2b4"), ("plush", "#e0d2b4")), (8.50, 2.22), 96, both(opened(1, 0.20, 0.12), opened(-1, 0.20, 0.12), arm(1, 20), arm(-1, 20)), seed=5, crumpled=(0.95, 0.97, 0.01)),
    Coat("small", "den", CHILD._replace(long=0.42, chest=0.19, hem=0.20, arm=0.30, shoulder=0.13, hood=0.21), PADDED, Look((NYLON, "#7a4a9a"), (NYLON, "#c878a0")), (8.44, 2.56), 100, both(tail(0.24)), seed=18),
    Coat("child", "", CHILD, PLAIN_, Look(("", ""), ("", "")), (0, 0), 0),
    # What came after she had gone to sleep there: round her, none over her
    Coat("pea", "blue", Cut(long=0.78, chest=0.30, hem=0.31, arm=0.60, shut=0.22, lap=0.07), HEAVY, Look((CLOTH, "#242a44"), (NYLON, "#4a4038")), (8.02, 2.02), 14, both(arm(1, 24), arm(-1, 14)), seed=6),
    Coat("camel", "couple", HERS, HEAVY, Look((CLOTH, "#b58a52"), (NYLON, "#8a6a44")), (8.24, 1.42), 262, both(opened(-1), arm(1, 30)), seed=7),
    Coat("ski", "show", Cut(long=0.66, chest=0.27, hem=0.26, arm=0.54, shoulder=0.19, shut=0.05), PADDED, Look((NYLON, "#c8a428"), (NYLON, "#2a3a6a")), (8.08, 2.80), 150, arm(-1, 40), seed=8),
    Coat("parka", "kids", Cut(long=0.86, chest=0.31, hem=0.33, arm=0.60, shut=0.05, hood=0.33, cell=0.031), HEAVY, Look((CLOTH, "#5c6044"), (NYLON, "#b85a24")), (8.84, 1.52), 200, both(opened(1), arm(-1, 36)), seed=9),
    Coat("fur", "icicles", HERS, HEAVY, Look((CLOTH, "#2a2426"), (NYLON, "#a89878"), collar=("plush", "#6a4a34")), (8.96, 2.20), 268, both(half(1, 0.10), arm(-1, 20)), seed=10),
    Coat("plaid", "show", SHORT, HEAVY, Look(("plaid", "#a83a30"), (CLOTH, "#3a3430")), (8.60, 1.46), 76, both(arm(1, 40), arm(-1, 26)), seed=11),
    Coat("cord", "icicles", SHORT, STIFF, Look((CLOTH, "#8a5a34"), ("plaid", "#8a7a5a"), collar=("plush", "#d8c8a4")), (8.92, 2.80), 236, both(opened(-1), arm(1, 30)), seed=12),
    Coat("duck", "engineer", Cut(long=0.74, chest=0.32, hem=0.32, arm=0.62, shut=0.06), STIFF, Look((CLOTH, "#94683a"), (CLOTH, "#3a4a5a"), collar=(CLOTH, "#4a3020")), (8.05, 1.74), 246, both(arm(1, 20), arm(-1, 46)), seed=13),
    Coat("suit", "kids", Cut(chest=0.21, hem=0.20, arm=0.33, shoulder=0.145, neck=0.065, pit=0.20, cuff=0.10, hood=0.25, shut=0.05, legs=(0.50, 0.17, 0.86), cell=0.026), PADDED, Look((NYLON, "#3a62b0"), (NYLON, "#b8a878")), (8.84, 1.66), 12, both(arm(1, 40), arm(-1, 10)), seed=14),
    Coat("quilt", "kids", CHILD._replace(long=0.54, hood=0.24), PADDED, Look((NYLON, "#b02a2c"), (NYLON, "#d8c8a0")), (8.02, 2.44), 176, both(opened(1, 0.13, 0.08), arm(-1, 30)), seed=15),
    Coat("suede", "den", SHORT, STIFF, Look((CLOTH, "#6a4426"), (NYLON, "#2c2420")), (8.62, 2.92), 186, both(arm(1, 30), arm(-1, 60)), seed=16),
    Coat("tweed", "ladder", Cut(long=0.74, chest=0.27, hem=0.30, arm=0.56, shoulder=0.20, cuff=0.14, shut=0.24, lap=0.05), STIFF, Look(("wool", "#5f7f92"), (NYLON, "#c8b8a0"), collar=("plush", "#d9c8a4")), (8.30, 1.62), 98, both(arm(1, 26), arm(-1, 34)), seed=21, crumpled=(0.975, 0.985, 0.005)),
    Coat("wine", "icicles", Cut(long=0.72, chest=0.27, hem=0.29, arm=0.56, shoulder=0.20, cuff=0.14, shut=0.24, lap=0.05), STIFF, Look(("wool", "#8c2f3a"), (NYLON, "#d0c0a8"), collar=(CLOTH, "#2a2226")), (8.74, 2.72), 188, both(arm(1, 30), arm(-1, 24)), seed=22, crumpled=(0.975, 0.985, 0.005)),
]


GONE = ("fur", "quilt", "pea")
"""Came to lie badly: one stood up like somebody with an arm raised, one flew out of the room, one slid into the way. They helped to pile the others and are left out."""


def hems(p: Mesh, c: Coat, v: np.ndarray, f: np.ndarray, more: np.ndarray, n: np.ndarray, tree: BVHTree, eyes: np.ndarray) -> None:
    """What makes cloth of a sheet: its edge turned in and sewn, as thick as a finger is at its tip, round cuffs, hem, fronts and neck."""
    e, _, many = edges_of(f)
    rim = e[many == 1]
    beside: dict[int, list[int]] = {}
    for a, b in rim.tolist():
        beside.setdefault(a, []).append(b)
        beside.setdefault(b, []).append(a)
    left = {tuple(sorted(q)) for q in rim.tolist()}
    r = max(0.0055, c.feel.thick * 0.72)
    while left:
        a, b = left.pop()
        line = [a, b]
        for _ in range(2):
            while (nxt := next((k for k in beside[line[-1]] if tuple(sorted((line[-1], k))) in left), None)) is not None:
                left.discard(tuple(sorted((line[-1], nxt))))
                line.append(nxt)
            line.reverse()
        if len(line) < 5:
            continue
        q = np.array(line)
        # Only where the cloth bends does it need a corner
        keep = [0]
        for i in range(1, len(q) - 1):
            d0, d1 = v[q[i]] - v[q[keep[-1]]], v[q[i + 1]] - v[q[i]]
            if np.linalg.norm(d0) > 0.09 or d0 @ d1 < 0.94 * np.linalg.norm(d0) * np.linalg.norm(d1):
                keep.append(i)
        q = q[[*keep, len(q) - 1]]
        seen = seen_from(v[q] + n[q] * 0.006, n[q], tree, eyes, 0.004) | seen_from(v[q] - n[q] * 0.006, -n[q], tree, eyes, 0.004)
        seen = seen | np.r_[seen[1:], False] | np.r_[False, seen[:-1]]
        start = None
        for i in range(len(q) + 1):
            on_ = i < len(q) and seen[i]
            if on_ and start is None:
                start = i
            elif not on_ and start is not None:
                if i - start > 1:
                    p.tube(v[q[start:i]], r, c.look.outer[0], 5, dim(srgb(c.look.outer[1], c.look.outer[0]), 0.9))
                start = None


def collar(p: Mesh, c: Coat, v: np.ndarray, f: np.ndarray, more: np.ndarray, n: np.ndarray, tree: BVHTree, eyes: np.ndarray) -> None:
    """Laid over the shoulders: a second thickness round the neck with points at the front, of its own stuff if it has one."""
    if c.cut.hood:
        return
    mat, dye = c.look.collar or c.look.outer
    x, y = np.abs(more[:, 0]), more[:, 1]
    reach = 0.085 + 0.075 * np.clip(1 - (x - c.cut.neck * 0.9) ** 2 / 0.0035, 0, 1)
    inside = (x < c.cut.neck + 0.075) & (y < reach) & (y > -0.05)
    g = f[inside[f].all(1)]
    if len(g) < 6 or not (seen := seen_from(v[np.unique(g)], n[np.unique(g)], tree, eyes, 0.004)).any() or seen.mean() < 0.15:
        return
    used, h = np.unique(g, return_inverse=True)
    h = h.reshape(-1, 3)
    e, _, many = edges_of(h)
    edge = np.zeros(len(used), bool)
    edge[e[many == 1]] = True
    lift = np.where(edge, c.feel.thick / 2 + 0.001, c.feel.thick / 2 + 0.0095)
    t = srgb(dye, mat) if c.look.collar else dim(srgb(dye, mat), 0.82)
    top = v[used] + n[used] * lift[:, None]
    p.add(top, [tuple(map(int, q)) for q in h], mat, t, more[used], True)
    mid = v[used] + n[used] * (c.feel.thick / 2 + 0.0045)
    for a, b in e[many == 1].tolist():
        p.tube([mid[a], mid[b]], 0.0058, mat, 4, t, caps=False)


def buttons(p: Mesh, c: Coat, v: np.ndarray, more: np.ndarray, n: np.ndarray, tree: BVHTree, eyes: np.ndarray) -> None:
    """Down the front, a hand apart."""
    horn = srgb("#2a1c14", "plastic") if c.name != "navy" else srgb("#a88a4a", "plastic")
    for k in range(4):
        d = np.hypot(more[:, 0] - 0.012, more[:, 1] - (c.cut.shut + 0.05 + 0.13 * k)) + 0.2 * (n[:, 2] < 0.2)
        i = int(d.argmin())
        if d[i] > 0.02 or c.cut.shut + 0.05 + 0.13 * k > c.cut.long - 0.05 or not seen_from(v[i : i + 1], n[i : i + 1], tree, eyes, 0.006)[0]:
            continue
        with aimed(p, tuple(v[i] + n[i] * (c.feel.thick / 2)), tuple(n[i])):
            p.lathe([(0.0005, 0.0030), (0.0080, 0.0030), (0.0100, 0.0046), (0.0125, 0.0040), (0.0130, 0.0)][::-1], "plastic", 18, tint=horn)


def skinned(p: Mesh, lies: list[Lies], base: tuple[np.ndarray, np.ndarray]) -> None:
    """Gives every coat its two skins, leaves out what nobody sees from where one can stand, and thins the rest by how much it bends."""
    coats = [c for c in COATS if c.name != "child"]
    parts = []
    for c, one in zip(coats, lies, strict=False):
        if c.name in GONE:
            continue
        v, f, more = finer(one.v, one.f, one.flat, 7)
        parts.append((c, v, f, more, normals(v, f), np.repeat(one.piece, 4)))
    v, f = joined(base, *((q[1], q[2]) for q in parts))
    tree = BVHTree.FromPolygons(v.tolist(), f.tolist())
    eyes = np.array([(x, y, z) for x, y in ((7.55, 3.05), (7.45, 2.2), (7.4, 1.4), (7.9, 0.75), (8.6, 0.8)) for z in (1.6, 1.05)])
    for c, v, f, more, n, _piece in parts:
        for s, (mat, dye) in ((1, c.look.outer), (-1, c.look.lining)):
            key = key_of("skin6", v, f, eyes, s, len(tree.find_nearest_range(Vector((8.5, 2.2, 0.7)), 0.4)), c.feel.thick, [q[0].name for q in parts])

            def make(v: np.ndarray = v, f: np.ndarray = f, more: np.ndarray = more, n: np.ndarray = n, s: int = s, thick: float = c.feel.thick) -> dict[str, np.ndarray]:
                seen = seen_from(v, n * s, tree, eyes, 0.004)
                g = f[seen[f].any(1)]
                if not len(g):
                    return {"v": np.zeros((0, 3)), "more": np.zeros((0, 2)), "f": np.zeros((0, 3), int)}
                used, h = np.unique(g, return_inverse=True)
                x, m, h, _ = thinner(v[used] + n[used] * s * thick / 2, more[used], h.reshape(-1, 3), np.zeros(len(g), int), 0.0065)
                return {"v": x, "more": m, "f": h if s > 0 else h[:, ::-1]}
            q = kept(key, make)
            if len(q["f"]):
                p.add(q["v"], [tuple(map(int, t)) for t in q["f"]], mat, srgb(dye, mat), q["more"] * 1.0, True)
        hems(p, c, v, f, more, n, tree, eyes)
        collar(p, c, v, f, more, n, tree, eyes)
        buttons(p, c, v, more, n, tree, eyes)
        # Whose it is: a ribbon through the buttonhole
        middle = np.flatnonzero((np.abs(one_ := more[:, 0]) < 0.12) & (np.abs(more[:, 1] - c.cut.shut) < 0.25))
        good = [i for i in middle if n[i][2] > 0.35 and v[i][2] > TOP]
        good.sort(key=lambda i: abs(one_[i]) + abs(more[i, 1] - c.cut.shut - 0.05))
        for i in good[:40]:
            if seen_from(v[i : i + 1], n[i : i + 1], tree, eyes, 0.006)[0]:
                out = n[i]
                up = np.array((-0.25, 0.97, 0.0))
                up = up - out * (up @ out)
                up /= np.linalg.norm(up)
                m = np.eye(4)
                m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = np.cross(-out, up), -out, up, v[i] + out * (c.feel.thick / 2 + 0.002)
                p.frames.append(p.frames[-1] @ m)
                tag(p, c.house, 0.034, 0.014, c.seed)
                p.frames.pop()
                break


# --- The room round them
WALNUT = (0.62, 0.52, 0.46, 0.06)
SPREAD = srgb("#8a9a80", "cloth_plain")


def bed(a: Asset) -> None:
    p = a.near
    x0, y0, x1, y1 = BED
    soft(p, (x0 + 0.03, y0 + 0.03, 0.12), (x1 - 0.005, y1, 0.34), 0.03, "cloth_plain", srgb("#c9c2ae", "cloth_plain"), "b")
    for x in (x0 + 0.10, x1 - 0.10):
        for y in (y0 + 0.10, y1 - 0.10):
            p.lathe([(0.018, 0), (0.026, 0.125)], "oak", 12, (x, y, 0), WALNUT)
    n = 24
    u, w = np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 8)
    gx, gy = np.meshgrid(u, w)
    r = 0.06
    prof = lambda t, a_, b_: a_ + (b_ - a_) * t
    dent = 0.045 * np.exp(-(((prof(gx, x0, x1) - NEST[0]) / 0.30) ** 2) - ((prof(gy, y0, y1) - NEST[1]) / 0.42) ** 2)
    edge = lambda t, long: np.clip(np.minimum(t, 1 - t) * long / r, 0, 1)
    fall_ = r * (1 - np.sqrt(np.clip(1 - (1 - edge(gx, x1 - x0)) ** 2, 0, 1))) + r * (1 - np.sqrt(np.clip(1 - (1 - np.clip(gy * (y1 - y0) / r, 0, 1)) ** 2, 0, 1)))
    top = np.c_[prof(gx, x0, x1).ravel(), prof(gy, y0, y1).ravel(), (TOP - 0.004 - dent - np.minimum(fall_, r)).ravel()]
    k = n + 1
    p.add(top, [(j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i) for j in range(n + 7) for i in range(n)], "cloth_plain", SPREAD, smooth=True)
    for side in (0, 1):  # its valance: down the open side and over the foot, in soft folds
        long = (y1 - y0) if side == 0 else (x1 - x0)
        m = round(long / 0.045)
        t = np.linspace(0, 1, m + 1)
        wave = 0.010 * np.sin(np.arange(m + 1) * 1.45) + 0.006 * np.sin(np.arange(m + 1) * 0.6)
        rows = []
        for z, k_ in ((TOP - 0.064, 0.0), (0.42, 0.5), (0.25, 0.9), (0.07, 1.15)):
            rows.append(np.c_[np.full(m + 1, x0 - 0.002) - wave * k_ - 0.012 * k_, y1 - t * long, np.full(m + 1, z)] if side == 0 else np.c_[x0 + t * long, np.full(m + 1, y0 - 0.002) - wave * k_ - 0.012 * k_, np.full(m + 1, z)])
        v = np.vstack(rows)
        p.add(v, [(j * (m + 1) + i, (j + 1) * (m + 1) + i, (j + 1) * (m + 1) + i + 1, j * (m + 1) + i + 1) for j in range(3) for i in range(m)], "cloth_plain", dim(SPREAD, 0.96), smooth=True)
    a.solid_box(x0 - 0.02, y0 - 0.02, x1, 3.32)
    # The headboard is a case for books, a hand deep
    soft(p, (x0 - 0.02, y1, 0.0), (x1, 3.315, 0.98), 0.006, "oak", WALNUT, "kb")
    for i, (a0, a1) in enumerate(((x0 + 0.02, x0 + 0.62), (x0 + 0.66, x1 - 0.03))):
        quad(p, a0, 0.70, a1, 0.945, "oak", dim(WALNUT, 0.35), y1 - 0.0012)
        with at(p, (0, y1 + 0.052, 0.702)):
            books(p, a0 + 0.02, a0 + (0.40, 0.30)[i], np.random.default_rng(3 + i), 0.19, 0.055)
    with at(p, (8.96, y1 - 0.10, TOP + 0.20), 4, pitch=-68):
        pillow(p, 0.52, "cloth_plain", srgb("#e2dccb", "cloth_plain"), 4)
    with at(p, (7.98, 3.222, 0.98)):  # small and low, so as not to wake her
        lamp_table(a, "coats", "rose", 0.36, 0.21)
    q = [(8.02, 3.23, 0.99), (8.12, 3.29, 0.985), (7.80, 3.30, 0.93), (7.76, 3.30, 0.42), (7.70, 3.29, 0.32)]
    flex(p, q, False)
    with on(p, "N", 7.68, 3.32, 0.30):
        plugged(p)
    outlet(p, "N", 7.68, 3.32)


def nest(p: Mesh, first: int) -> None:
    """Where the small one slept until a moment ago: a blanket of crocheted squares, one corner turned back; a sock."""
    yarns = [srgb(k, "wool") for k in ("#b8322c", "#d8a23c", "#4c7a5c", "#3c5c88", "#c86a8c", "#e2d6bc")]
    dark = srgb("#d9ccb0", "wool")
    n = 6

    def dye(i: int, j: int) -> Tint:
        a_, b_ = i % 4, j % 4
        return dark if a_ == 0 or b_ == 0 else yarns[((i // 4) * 5 + (j // 4) * 3) % 6] if a_ == 2 and b_ == 2 else yarns[((i // 4) * 2 + (j // 4) * 7 + 1) % 6]

    def start(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        x, y = (u - 0.5) * 0.72, (v - 0.5) * 0.86
        z = np.full(len(x), 1.02)
        over_ = x + y - 0.36
        m = over_ > 0
        x, y, z = x - over_ * m, y - over_ * m, z + 0.05 * np.minimum(over_ / 0.05, 1) * m
        c, s = math.cos(0.35), math.sin(0.35)
        return np.c_[NEST[0] + 0.02 + x * c - y * s, NEST[1] - 0.05 + x * s + y * c, z]
    let_go(p, start, 4 * n, 4 * n, "wool", dye, onto=range(first, len(p.faces)), thick=0.008, mm=0, seconds=2.0)


def furniture(a: Asset) -> None:
    p = a.near
    # The wardrobe; on its doors the teachers' two, who are always given hangers
    with on(p, "W", 6.65, 0.80):
        w, d, h = 0.52, 0.56, 1.92
        soft(p, (-w, -d, 0.06), (w, 0, h), 0.006, "oak", WALNUT, "kb")
        soft(p, (-w - 0.02, -d - 0.025, h), (w + 0.02, 0, h + 0.03), 0.008, "oak", WALNUT, "k")
        p.box((-w + 0.02, -d + 0.03, 0), (w - 0.02, -0.02, 0.065), "oak", dim(WALNUT, 0.6), skip="tb")
        for s in (-1, 1):
            soft(p, (min(s * 0.004, s * (w - 0.012)), -d - 0.016, 0.10), (max(s * 0.004, s * (w - 0.012)), -d, h - 0.03), 0.004, "oak", dim(WALNUT, 1.06), "k")
            ball(p, (s * 0.045, -d - 0.034, 1.0), 0.013, "chrome", BRASS, 14, 8)
            with at(p, (s * 0.27, -d - 0.030, 1.84)), rounder(p, 12):
                garment(p, 0.46, 1.02 if s < 0 else 0.92, srgb("#3c3a40" if s < 0 else "#5c2a34", "wool"), np.random.default_rng(5 + s), "wool", 0.5, 0.06)
                with at(p, (0.03, -0.075, -0.30)):
                    tag(p, "candles", 0.034, 0.014, s + 3)
        for i, (x, dye) in enumerate(((-0.24, "#7a6a50"), (0.20, "#3a4a5a"))):  # two suitcases on top
            soft(p, (x - 0.21, -0.46, h + 0.031), (x + 0.21, -0.06, h + 0.031 + 0.15 + 0.02 * i), 0.016, "leather" if "leather" in PALETTE else "plastic", srgb(dye, "plastic"), "b")
            p.tube(bend([(x - 0.06, -0.462, h + 0.11), (x - 0.05, -0.49, h + 0.12), (x + 0.05, -0.49, h + 0.12), (x + 0.06, -0.462, h + 0.11)], 3), 0.007, "plastic", 10, srgb("#2a2018", "plastic"))
        a.solid_box(-w, -d - 0.06, w, 0)
    # Her dresser: gloves, handbags and hats of the evening
    with on(p, "E", 9.22, 0.70):
        w, d, h = 0.44, 0.44, 0.84
        soft(p, (-w, -d, 0.07), (w, 0, h), 0.006, "oak", WALNUT, "kb")
        p.box((-w + 0.02, -d + 0.03, 0), (w - 0.02, -0.02, 0.075), "oak", dim(WALNUT, 0.6), skip="tb")
        for i, (z0, z1) in enumerate(((0.10, 0.33), (0.34, 0.57), (0.58, 0.80))):
            soft(p, (-w + 0.012, -d - 0.014, z0), (w - 0.012, -d, z1), 0.004, "oak", dim(WALNUT, 1.05 - 0.03 * i), "k")
            for s in (-1, 1):
                ball(p, (s * 0.24, -d - 0.028, (z0 + z1) / 2), 0.014, "chrome", BRASS, 14, 8)
        for x, y, dye, wide, tall, turn in ((-0.25, -0.17, "#22201f", 0.26, 0.17, 8), (0.02, -0.14, "#7a1f22", 0.22, 0.14, -12), (0.24, -0.22, "#8a6238", 0.28, 0.19, 14)):
            with at(p, (x, y, h), turn):
                bag(p, wide, tall, dye)
        for i, (x, dye) in enumerate(((-0.12, "#a83238"), (-0.02, "#3a5a78"))):
            with at(p, (x, -0.35, h + 0.001 + 0.0 * i), 20 - 50 * i):
                folded(p, 0.16, 0.10, 0.030, srgb(dye, "wool"), "wool", i)
        soft(p, (-0.30, -0.018, 1.02), (0.30, 0, 1.76), 0.006, "oak", WALNUT, "k")
        quad(p, -0.265, 1.055, 0.265, 1.725, "chrome", (0.60, 0.61, 0.62, 0), -0.0186)
        a.solid_box(-w, -d, w, 0)
    drawn = srgb("#7f8f74", "curtain")
    with at(p, (8.0, 0.30, 0), 180):
        for x0, x1, tie, seed in ((-0.92, -0.58, -0.86, 5), (0.58, 0.92, 0.86, 9)):
            drawn_back(p, x0, x1, 0.86, 2.14, drawn, seed=seed, tied=0.5, tie_to=tie, folds=4, mm=(2.0, 5.0))
        p.tube([(-0.98, 0, 2.155), (0.98, 0, 2.155)], 0.0095, "chrome", 12, BRASS)
        for s in (-1, 1):
            ball(p, (s * 0.99, 0, 2.155), 0.019, "chrome", BRASS, 14, 8)
            p.tube([(s * 0.94, 0, 2.155), (s * 0.94, 0.12, 2.155)], 0.005, "chrome", 8, BRASS)
    for side, x, y, z, what, w in (("E", 9.22, 2.15, 1.62, "flowers", 0.46), ("W", 6.65, 1.98, 1.60, "roses", 0.26)):
        with on(p, side, x, y, z, roll=0.5):
            framed(p, "prints", what, w, None, "walnut", border=0.022, mount=0.03)
    switch(p, "N", 7.62, 3.32, 1, (1,))
    register(p, "S", 8.0, 0.18, 0.34)
    # Before the register mittens dry, four pairs and one alone; a sock that is hers
    for i, (x, dye) in enumerate(((7.58, "#a8323a"), (7.76, "#d8a840"), (7.95, "#3c6a4c"), (8.14, "#5a7aa8"), (8.31, "#e0d8c8"))):
        for s in (-1, 1) if i < 4 else (1,):
            with at(p, (x + 0.042 * s, 0.40 + 0.012 * ((i * 3) % 4), 0.004), 8 * s + 5 * math.sin(i * 3)):
                mitten(p, dye, s)


def bag(p: Mesh, wide: float, tall: float, dye: str) -> None:
    """A handbag, shut by a clasp of brass, its handle fallen to the front."""
    t = srgb(dye, "plastic")
    m = 30
    ring = []
    for z, k, d in ((0.0, 0.94, 0.040), (0.006, 1.0, 0.048), (tall * 0.35, 1.0, 0.052), (tall * 0.75, 0.92, 0.036), (tall, 0.84, 0.013)):
        g = np.arange(m) / m * 2 * math.pi
        c, s = np.cos(g), np.sin(g)
        ring.append(np.c_[np.sign(c) * np.abs(c) ** 0.45 * wide / 2 * k, np.sign(s) * np.abs(s) ** 0.7 * d, np.full(m, z)])
    loops(p, ring, "plastic", t, cap=True)
    p.tube([(-wide * 0.40, 0, tall + 0.002), (wide * 0.40, 0, tall + 0.002)], 0.0045, "chrome", 10, BRASS)
    ball(p, (0.0, -0.002, tall + 0.010), 0.0075, "chrome", BRASS, 12, 8)
    q = bend([(-wide * 0.30, -0.012, tall - 0.004), (-wide * 0.32, -0.045, tall + 0.012), (-wide * 0.24, -0.070, tall * 0.55), (0, -0.074, tall * 0.42), (wide * 0.24, -0.070, tall * 0.55), (wide * 0.32, -0.045, tall + 0.012), (wide * 0.30, -0.012, tall - 0.004)], 3)
    p.tube(q, 0.0055, "plastic", 10, dim(t, 0.85))


def mitten(p: Mesh, dye: str, s: int) -> None:
    """Knitted, wet, lying flat; its thumb inward."""
    t, m = srgb(dye, "wool"), 22
    g = np.arange(m) / m * 2 * math.pi
    for cx, cy, a_, rows in ((0, 0.075, 0, ((0.0, 0.0), (0.42, 0.004), (0.46, 0.012), (0.34, 0.020), (0.0, 0.023))), (-s * 0.034, 0.055, s * 34, ((0.0, 0.0), (0.42, 0.003), (0.46, 0.009), (0.3, 0.015), (0.0, 0.0165)))):
        wide, long = (0.075, 0.155) if a_ == 0 else (0.030, 0.068)
        with at(p, (cx, cy, 0), a_):
            loops(p, [np.c_[2 * k * wide / 2 * np.cos(g), np.sign(np.sin(g)) * np.abs(np.sin(g)) ** 0.8 * long / 2 * 2 * k, np.full(m, z)] for k, z in rows if k], "wool", t, cap=True, first=True)
    soft(p, (-0.030, -0.040, 0.001), (0.030, 0.006, 0.019), 0.008, "wool", dim(t, 0.8), "b")


def coats(a: Asset) -> None:
    p = a.near
    bed(a)
    furniture(a)
    first = len(p.faces)
    lies, base = heap()
    skinned(p, lies, base)
    nest(p, first)


def wing(a: Asset) -> None:
    """The little corridor: a light that is always on for children, the laundry basket the paper chains come in, a narrow table where somebody put a tray down."""
    p = a.near
    with on(p, "N", 8.42, 4.55):
        w, d, h = 0.42, 0.27, 0.78
        soft(p, (-w, -d, h - 0.022), (w, 0, h), 0.006, "oak", WALNUT)
        p.box((-w + 0.03, -d + 0.03, h - 0.11), (w - 0.03, -0.01, h - 0.02), "oak", dim(WALNUT, 0.92), skip="tk")
        for x in (-w + 0.045, w - 0.045):
            for y in (-d + 0.045, -0.03):
                p.lathe([(0.010, 0), (0.017, h - 0.11)], "oak", 14, (x, y, 0), WALNUT)
        a.solid_box(-w, -d, w, 0)
        with at(p, (-0.08, -0.135, h)):
            p.lathe([(0.0005, 0.002), (0.112, 0.002), (0.121, 0.012), (0.123, 0.0115), (0.114, 0.0005), (0.0005, 0.0005)][::-1], "chrome", 36, tint=srgb("#c8c8c4", "chrome"))
            for i, (x, y, kind, who, much, what) in enumerate(((-0.055, 0.03, "sherry", "grandmother", 0.5, "sherry"), (0.05, 0.045, "coupe", "blue", 0.3, "ginger"), (0.0, -0.055, "rocks", "couple", 0.7, "nog"))):
                with at(p, (x, y, 0.0125), 70 * i):
                    glass(p, kind, who, much, what, 18, seed=60 + i)
        with at(p, (0.24, -0.13, h), 15):
            crown(p, "engineer", seed=9)
        framed_at = 1.58
        with at(p, (0, 0, framed_at), roll=-0.6):
            framed(p, "prints", "cottage", 0.34, None, "oak", border=0.022, mount=0.03)
    with at(p, (8.98, 3.62, 0)):  # the basket
        m = 44
        g = np.arange(m) / m * 2 * math.pi
        weave = srgb("#b08a50", "oak")
        o = lambda r, z, i: np.c_[(r + 0.0035 * np.cos(g * 11 + math.pi * i)) * np.cos(g), (r + 0.0035 * np.cos(g * 11 + math.pi * i)) * np.sin(g), np.full(m, z)]
        loops(p, [o(0.150 + 0.0045 * i, 0.004 + 0.025 * i, i) for i in range(11)], "oak", weave)
        loops(p, [o(0.192, 0.254, 0), o(0.150, 0.06, 0)], "oak", dim(weave, 0.6), cap=True)
        tint_ = [srgb(k, "paper") for k in ("#b0282c", "#2a6a3c", "#d8a030", "#2f5f8c")]
        own = np.random.default_rng(12)
        for i in range(9):  # what is left of the chains
            q, r = own.uniform(0, 6.28), own.uniform(0.0, 0.10)
            with at(p, (r * math.cos(q), r * math.sin(q), 0.20 + 0.012 * i), float(own.uniform(0, 360)), float(own.uniform(-60, 60))):
                t = np.arange(15) / 14 * 2 * math.pi
                ring = np.c_[0.034 * np.cos(t), np.zeros(15), 0.028 * np.sin(t)]
                v = np.vstack([ring - (0, 0.010, 0), ring + (0, 0.010, 0)])
                both_sides(p, v, [(j, j + 1, 16 + j, 15 + j) for j in range(14)], "paper", tint_[i % 4], 0.75)
    with at(p, (7.75, 3.98, CEIL)):  # a bowl of milk glass on the ceiling
        p.lathe([(0.0005, -0.085), (0.05, -0.080), (0.09, -0.060), (0.112, -0.030), (0.115, -0.012)], "lit", 32, tint=glow("#ffc88a", 1.0))
        p.lathe([(0.118, -0.016), (0.122, -0.010), (0.122, 0.0)], "chrome", 32, tint=BRASS)
        a.lamp("ceiling", (0, 0, -0.13), 0.14, size=0.07, room="wing")
    switch(p, "W", 6.65, 4.44, 1, (1,))
    outlet(p, "N", 9.05, 4.55)
# What was put round her
