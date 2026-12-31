"""The quiet man's day rooms: where her coat hangs, where he sits, where two places are laid. Axes of the plan, floor at 0. His things are squared to an edge; hers lie as a hand left them.
Teak and walnut, wool, brushed steel, bought well in 1978 and kept. Half of every wall is left empty."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np

sys.path += [str(Path(__file__).resolve().parents[1] / q) for q in ("gran", "props")]
import wear
from boots import boot
from bplan import X1, Y0, Y1
from bwalls import STEEL, STEEL_C
from drape import shapes
from forms import bend, loops, oblong, raise_, soft
from gcloth import hung_up, pole
from gkitchen import clock_face, over_rail, turned
from gliving import local, tone, warp
from kit import PLAIN, Asset, Mesh, Tint, srgb
from lying import stamp
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from prints import framed, hang, lid
from small import WEAVE, blob, cable, coil, draped, flatly, flex, ink, plugged, write
from things import (
    at,
    ball,
    candle,
    crumple,
    dim,
    disc,
    glow,
    grained,
    level,
    puff,
    quad,
    rounded,
)
from walls import on, outlet
from wear import parka

TEAK: Tint = (0.275, 0.295, 0.35, 0.05)
"""On `oak`: oiled every autumn."""
WALNUT: Tint = (0.76, 0.72, 0.70, 0.05)
GREY, BLUE = srgb("#6d6f70", "cloth_plain"), srgb("#4b6480", "cloth_plain")
"""What the two chairs are covered in: his and hers."""
PALE = srgb("#b4b3b4", "wool")
BLACK = srgb("#17171a", "plastic")
LEATHER = srgb("#1d1917", "plastic")
WHITE: Tint = (0.55, 0.545, 0.52, 0)
"""Stoneware, on `enamel`."""
BAND = srgb("#3f5f86", "glaze")
SPIN: dict[str, object] = {}
"""The record, for whoever wants to turn it: its middle in the asset's axes, its radius. It lies level."""
STEAM: list[list[float]] = []
"""Nothing steams here: he has eaten."""


def answering(a: Asset, name: str, since: int, does: str, when: str, room: float = 0.0008, least: float = -1.0, **more: object) -> None:
    """Hands whatever was built since `since` (len(p.verts) before it) over to a deed, in a box that holds just that."""
    v = np.vstack(a.near.verts[since:])
    v = v[v[:, 2] > least + 0.45]
    a.piece(name, (v.min(0) - room).tolist(), (v.max(0) + room).tolist(), does, when, **more)


@contextmanager
def finer(k: float) -> Iterator[None]:
    """tools/home/wear.py thins its cloth for a coat across a room; his hangs at arm's length: k times as many triangles while this holds."""
    was = wear.sewn

    def sewn(p: Mesh, q: np.ndarray, tone_: np.ndarray, hue: Tint, most: int, *rest: object, **more: object) -> None:
        was(p, q, tone_, hue, round(most * k), *rest, **more)
    wear.sewn = sewn
    try:
        yield
    finally:
        wear.sewn = was


def woven(p: Mesh, first: int) -> None:
    grained(p, first)
    for i in range(first, len(p.faces)):
        if k := WEAVE.get(p.mats[i]):
            p.uvs[i] = p.uvs[i] * k


# --- Shapes
def limb(p: Mesh, way: Sequence[Sequence[float]], half: Sequence[tuple[float, float]], across: Sequence[float], mat: str = "oak", tint: Tint = TEAK, sides: int = 10, e: float = 2.6, fine: int = 1) -> None:
    """A piece of a chair as a joiner shapes it: along `way`, half as wide (toward `across`) and half as thick as `half` says at each point, its corners worked round; e: 2 an oval, 5 nearly a board."""
    q = bend(way, fine) if fine > 1 else np.asarray(way, float)
    s = np.linspace(0, len(way) - 1, len(q))
    h = np.stack([np.interp(s, range(len(way)), [k[i] for k in half]) for i in (0, 1)], -1)
    d = np.gradient(q, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    t = np.arange(sides + 1) / sides * 2 * math.pi + math.pi / sides
    c, n = np.cos(t), np.sin(t)
    r = (np.abs(c) ** e + np.abs(n) ** e) ** (-1 / e)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    rings, uv = [], []
    for i in range(len(q)):
        a = np.asarray(across, float)
        a = a - d[i] * (a @ d[i])
        a /= np.linalg.norm(a)
        b = np.cross(d[i], a)
        rings.append(q[i] + np.outer(c * r * h[i, 0], a) + np.outer(n * r * h[i, 1], b))
        uv.append(np.c_[t * float(h.max()) * 0.8, np.full(sides + 1, run[i])])
    m = sides + 1
    p.add(np.vstack(rings), [(j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i) for j in range(len(q) - 1) for i in range(sides)], mat, tint, np.vstack(uv), smooth=True)
    p.add(rings[0][:-1], [range(sides)[::-1]], mat, dim(tint, 0.9))
    p.add(rings[-1][:-1], [range(sides)], mat, dim(tint, 0.9))


def leg(p: Mesh, foot: Sequence[float], top: Sequence[float], r0: float, r1: float, sides: int = 10) -> None:
    """Turned, thickest where the rails go in."""
    f, t = np.asarray(foot, float), np.asarray(top, float)
    p.tube([f, f + (t - f) * 0.02, f + (t - f) * 0.72, t], [r0 * 0.88, r0, r1, r1 * 0.96], "oak", sides, TEAK)


def settle(p: Mesh, onto: range, box: tuple[float, float, float, float], thick: float, least: float = -9.0, neck: float = 0.0, seed: int = 0, cell: float = 0.0075, steep: float = 0.3, crumbs: float = 0.0) -> None:
    """Fresh snow on whatever was built in `onto`: looked at from straight above within box (x0, y0, x1, y1), lying where the ground is flat enough, bridging its folds, highest in the middle, gone toward its rim. neck: half the width of a collar one looks into, where none lies. crumbs: over how many cells its rim falls apart on the page (src/world/solids.ts: blue 0 is the rim)."""
    v, f = shapes(p, onto)
    tree = BVHTree.FromPolygons([Vector(q) for q in v], f, epsilon=0.0)
    x0, y0, x1, y1 = box
    nx, ny = round((x1 - x0) / cell) + 1, round((y1 - y0) / cell) + 1
    xs, ys = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
    z, ok = np.full((ny, nx), np.nan), np.zeros((ny, nx), bool)
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            hit, way, _, _ = tree.ray_cast(Vector((x, y, 9.0)), Vector((0, 0, -1)))
            if hit is not None and hit.z > least and not (abs(x) < neck and hit.z < 0.0):
                z[j, i], ok[j, i] = hit.z, abs(way.z) > steep
    pad = lambda a, w: np.pad(a, 1, constant_values=w)
    near = lambda a, w: np.stack([pad(a, w)[1 + dj : 1 + dj + ny, 1 + di : 1 + di + nx] for dj, di in ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0))])
    high = near(np.where(np.isfinite(z), z, -9.0), -9.0).max(0)
    for _ in range(2):  # small holes close, single cells go
        many = near(ok, False).sum(0)
        ok = (many >= 3) & np.isfinite(z) & (z > high - 0.0115)  # and nothing goes down a cliff
    all8 = lambda a, w: np.stack([pad(a, w)[1 + dj : 1 + dj + ny, 1 + di : 1 + di + nx] for dj in (-1, 0, 1) for di in (-1, 0, 1)])
    for _ in range(3):  # an even outline, no teeth
        ok = (all8(ok, False).sum(0) >= 5) & np.isfinite(z)
    rim = all8(ok, False).any(0) & ~ok  # it hangs a little over every edge
    z = np.where(rim, all8(np.where(ok, z, -9.0), -9.0).max(0) - 0.003, z)
    ok |= rim
    for _ in range(4):
        some = all8(np.where(ok, z, np.nan), np.nan)
        z = np.where(rim, np.maximum(np.nansum(some, 0) / np.maximum(np.isfinite(some).sum(0), 1), z - 0.0015), z)
    smooth_ = np.where(ok, z, np.nan)
    for _ in range(3):
        some = near(smooth_, np.nan)
        smooth_ = np.where(ok, np.nansum(some, 0) / np.maximum(np.isfinite(some).sum(0), 1), np.nan)
    deep, ring = np.zeros((ny, nx)), ok.copy()
    for _ in range(7):
        ring = near(ring, False).all(0)
        deep += ring
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 6.28, 6)
    gx, gy = np.meshgrid(xs, ys)
    lump = 1 + 0.28 * np.sin(gx * 61 + ph[0] + 2 * np.sin(gy * 40)) + 0.2 * np.sin(gx * 113 + ph[1]) * np.sin(gy * 90 + ph[2]) + 0.16 * np.sin(gx * 23 + ph[3])
    h = thick * np.clip(deep / 4.0, 0, 1) ** 0.6 * lump
    top = np.where(deep > 0, np.maximum(smooth_, z) + h, z)
    index = np.full((ny, nx), -1)
    index[ok] = np.arange(ok.sum())
    faces = [(index[j, i], index[j, i + 1], index[j + 1, i + 1], index[j + 1, i]) for j in range(ny - 1) for i in range(nx - 1) if ok[j : j + 2, i : i + 2].all()]
    if not faces:
        return
    v = np.c_[gx[ok], gy[ok], top[ok]]
    sides = {(f[k], f[(k + 1) % 4]) for f in faces for k in range(4)}
    edge = [(a, b) for a, b in sides if (b, a) not in sides]
    tuck = np.zeros_like(v)  # its rim is as thick as a finger and turns in underneath
    for a, b in edge:
        d = v[b] - v[a]
        tuck[[a, b]] += np.array([-d[1], d[0], 0]) / max(math.hypot(d[0], d[1]), 1e-9)
    tuck /= np.maximum(np.linalg.norm(tuck, axis=1, keepdims=True), 1e-9)
    out = np.array(sorted({a for a, _ in edge}))
    v[out] -= tuck[out] * 0.004
    low = {int(a): len(v) + k for k, a in enumerate(out)}
    v = np.vstack([v, v[out] + tuck[out] * 0.0095 - (0, 0, 0.0125)])
    p.add(v, [*faces, *((b, a, low[int(a)], low[int(b)]) for a, b in edge)], "snow", np.c_[np.full((len(v), 2), 0.5), np.r_[0.5 * np.clip(deep[ok] / crumbs, 0, 1), np.zeros(len(out))], np.zeros(len(v))] if crumbs else PLAIN, v[:, :2], True)


def dust(p: Mesh, onto: range, box: tuple[float, float, float, float], much: Callable[[np.ndarray, np.ndarray], np.ndarray], many: int, seed: int) -> None:
    """Powder that clings to the front (-y) of what hangs, grain by grain: `many` tries within box (x0, z0, x1, z1), each kept as often as much(x, z) says, 0 to 1. A skin of snow that the page crumbles (see `settle`) looks like peeling paint on something as small as a sleeve."""
    v, f = shapes(p, onto)
    tree = BVHTree.FromPolygons([Vector(q) for q in v], f, epsilon=0.0)
    rng = np.random.default_rng(seed)
    x, z = rng.uniform(box[0], box[2], many), rng.uniform(box[1], box[3], many)
    k = much(x, z)
    spots, sizes = [], []
    for a, b, q, luck, size in zip(x, z, k, rng.random(many), rng.random(many), strict=True):
        if luck < q and (hit := tree.ray_cast(Vector((a, -3.0, b)), Vector((0, 1, 0)))[0]) is not None:
            spots.append((a, hit.y - 0.0012, b))
            sizes.append(0.0013 + 0.0030 * size**2 * (0.6 + 0.6 * q))
    flakes(p, np.array(spots), sizes, True)


def before(p: Mesh, faces: range, x: float, z: float) -> float:
    """The y at which something built in `faces` is met by whoever comes from -y at x and height z."""
    v, f = shapes(p, faces)
    hit = BVHTree.FromPolygons([Vector(q) for q in v], f, epsilon=0.0).ray_cast(Vector((x, -3.0, z)), Vector((0, 1, 0)))[0]
    return float(hit.y) if hit is not None else 0.0


def flakes(p: Mesh, spots: np.ndarray, sizes: Sequence[float], up: bool = False) -> None:
    """Single tufts of snow, caught or fallen: six corners each, or four. up: on something that hangs, toward -y."""
    for c, r in zip(spots, sizes, strict=True):
        q = c[0] * 977 + c[1] * 613
        t = q + np.arange(4) * math.pi / 2
        k = r * (1 + 0.35 * np.sin(t * 3 + q))
        v = np.vstack([np.c_[k * np.cos(t), r * 0.3 * np.sin(t * 2), k * np.sin(t)] if up else np.c_[k * np.cos(t), k * np.sin(t), 0 * t], [(0, -r * 0.6, 0), (0, r * 0.6, 0)] if up else [(0, 0, r * 0.7), (0, 0, -r * 0.7)]]) + c
        p.add(v, [(0, 1, 2, 3)] if up else [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4), (1, 0, 5), (2, 1, 5), (3, 2, 5), (0, 3, 5)], "snow", PLAIN, smooth=True)


# --- The entry
HER_PEG, HIS_PEG = 0.44, 1.548
"""y of the first and the last of five pegs (bfit.pegs)."""


def her_coat(p: Mesh, peg: float) -> None:
    """Blue wool, long, on the peg at y `peg`. It snowed on it, just now; it lies thin on its shoulders and as powder down its sleeves, and has only begun to drip. A pale scarf looks out of its sleeve."""
    dye = srgb("#41669c", "wool")
    with on(p, "W", -0.95, peg, 1.646), at(p, (0, -0.0195, 0)):
        first = len(p.faces)
        front = hung_up(p, 1.10, 0.185, 0.27, "wool", dye, seed=4, lap=0.035, deep=0.066, stiff=0.5, arm=0.60, r=0.058, lapel=(0.33, 0.07), facing=dim(dye, 1.18), lining=srgb("#24385c", "wool"), nu=40, nv=16)
        inner = np.array(srgb("#182640", "wool"))
        v = np.vstack(p.verts)
        for i in range(first, len(p.faces)):
            if any(np.allclose(p.tints[i][0], t) for t in (srgb("#24385c", "wool"), dye)):
                q = local(p, v[list(p.faces[i])])
                open_ = np.clip((q[:, 2] + 0.33) / 0.28, 0, 1)
                k = np.clip(0.5 + (0.004 + 0.055 * open_ - np.abs(q[:, 0] - 0.035 * (1 - open_))) / 0.014, 0, 1) * (q[:, 2] > -0.33)
                p.tints[i] = np.asarray(dye) * (1 - k)[:, None] + inner * k[:, None]
        p.poly([(-0.02, -0.0052, -0.36), (0.07, -0.0052, -0.36), (0.1, -0.0052, -0.075), (0.08, -0.0052, -0.045), (-0.08, -0.0052, -0.045), (-0.1, -0.0052, -0.075)], "wool", srgb("#182640", "wool"))
        for g in (-1, 1):  # the heads of its sleeves
            with at(p, (g * 0.142, -0.027, -0.107), roll=g * 32, scale=(0.046, 0.0225, 0.026)):
                ball(p, (0, 0, 0), 1.0, "wool", dye, 12, 6)
        u = np.linspace(-1, 1, 41)  # it is hollow; its shoulders close toward the wall
        edge = np.c_[0.185 * np.sign(u) * np.abs(u) ** 0.86, -(0.012 + 0.066 * np.sqrt(np.clip(1 - np.abs(u) ** 2.2, 0, 1))) - 0.004, -0.012 - 0.115 * np.abs(u) ** 1.35 - 0.05 * np.exp(-((u / 0.2) ** 2))]
        for g in (-1, 1):
            e = edge[u * g > 0.17][::g]
            v = np.vstack([e, (e + e * (1, 0, 1)) / 2 + (0, -0.002, 0.004), e * (1, 0, 1) + (0, -0.001, 0.0)])
            n = len(e)
            p.add(v, [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i)[::g] for j in (0, 1) for i in range(n - 1)], "wool", dye, smooth=True)
        for z in (0.38, 0.52, 0.66):
            with at(p, front(0.0, -z, 0.0125), pitch=90):
                p.lathe([(0.0135, -0.003), (0.0145, 0.001), (0.0125, 0.0045), (0.0095, 0.0035), (0.0004, 0.0035)], "plastic", 16, tint=srgb("#141a28", "plastic"))
                for h in (-1, 1):
                    disc(p, (h * 0.0032, 0, 0.0036), 0.0014, "plastic", (0.01, 0.01, 0.01, 0), 6)
        for g in (-1, 1):  # flaps over its pockets
            c = [front(g * 0.05 + 0.01, -0.68, 0.012), front(g * 0.165 + 0.01, -0.665, 0.012), front(g * 0.165 + 0.01, -0.608, 0.013), front(g * 0.05 + 0.01, -0.622, 0.013)]
            q = c if g > 0 else [c[1], c[0], c[3], c[2]]
            m = [(q[0] + q[1]) / 2 + (0, -0.006, -0.002), (q[2] + q[3]) / 2 + (0, -0.005, 0)]
            p.add(np.array([q[0], m[0], q[1], q[2], m[1], q[3]]), [(0, 1, 4, 5), (1, 2, 3, 4)], "wool", dim(dye, 0.86), smooth=True)
            p.tube([q[0], m[0], q[1]], 0.0034, "wool", 4, dim(dye, 0.8), caps=False)
        # The scarf, out of the sleeve toward the house
        nu, nv = 7, 9
        u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
        c = (0.171, -0.074, -0.655)
        wide = np.interp(v, [0, 0.6, 1], [0.105, 0.085, 0.058])
        x = np.stack([c[0] + (u - 0.5) * wide + 0.01 * (1 - v), c[1] - 0.013 * np.sin(u * 15 + 0.6) * (0.6 + 0.4 * v) - 0.004, c[2] + 0.005 - 0.2 * (1 - v) + 0.006 * np.sin(u * 4)], -1)
        rest = np.stack([u * 0.17, v * 0.2], -1)
        way = np.array([0, 0.0045, 0])
        draped(p, x, rest, "wool", PALE)
        draped(p, (x + way)[:, ::-1], rest[:, ::-1], "wool", dim(PALE, 0.8))
        for i in range(12):
            e = x[0, 0] + (x[0, -1] - x[0, 0]) * (i + 0.5) / 12 + (0, -0.012 * math.sin((i + 0.5) / 12 * 15 + 0.6), 0.004)
            p.tube([e, e + (0.002 * math.sin(i * 2.1), 0.001, -0.02), e + (0.005 * math.sin(i * 1.3), 0.002, -0.042)], [0.0036, 0.003, 0.002], "wool", 3, PALE, caps=False)
        # What fell on it
        coat = range(first, len(p.faces))
        settle(p, coat, (-0.215, -0.125, 0.215, -0.004), 0.0095, -0.20, 0.052, 5, 0.0072, 0.42, 2.6)
        shoulder = lambda x: -0.055 - 0.62 * np.clip(np.abs(x) - 0.06, 0, 1)

        def powder(x: np.ndarray, z: np.ndarray) -> np.ndarray:
            """Most under the shoulders and down the outer half of the sleeves, in drifts; none where one looks in between the lapels."""
            down = shoulder(x) - z
            sleeve = np.exp(-(((np.abs(x) - 0.175) / 0.055) ** 2))
            drift = 0.72 + 0.28 * np.sin(x * 47 + 3 * np.sin(z * 19)) * np.sin(z * 31 + 1.3)
            clear = np.clip((np.abs(x - 0.02) - 0.085 * np.clip((z + 0.40) / 0.3, 0, 1)) / 0.02, 0, 1)
            return np.where(down < 0, 0, 0.95 * np.exp(-np.clip(down, 0, 1) / 0.035) + 0.55 * sleeve * np.exp(-np.clip(down, 0, 1) / 0.17)) * drift * clear
        dust(p, coat, (-0.25, -0.72, 0.25, -0.05), powder, 7600, 11)
        rng = np.random.default_rng(8)
        some, big = [], []
        for _ in range(170):
            z = -0.13 - 0.66 * float(rng.random()) ** 2.6
            c = float(rng.uniform(-0.15, 0.16))
            if abs(c - 0.02) > 0.075 * (z + 0.36) / 0.3 or z < -0.36:  # not where one looks in
                some.append(front(c, z, 0.0105))
                big.append(float(rng.uniform(0.0014, 0.0042)))
        flakes(p, np.array(some), big, True)
    with on(p, "W", -0.95, peg, 0.0006):  # the first of it on the boards under its hem, beside her boots
        for x, y, r in ((-0.205, -0.071, 0.0085), (-0.176, -0.092, 0.0045), (-0.222, -0.118, 0.0035), (0.188, -0.064, 0.0075), (0.214, -0.095, 0.0105), (0.176, -0.121, 0.0040), (0.243, -0.070, 0.0032), (-0.004, -0.046, 0.0060), (0.150, -0.158, 0.0050), (-0.158, -0.150, 0.0070), (-0.190, -0.176, 0.0030)):
            t = np.arange(12) / 12 * 2 * math.pi
            k = r * (1 + 0.10 * np.sin(2 * t + x * 90) + 0.06 * np.sin(3 * t + y * 70))
            v = np.vstack([*(np.c_[x + k * q * np.cos(t), y + k * q * np.sin(t), np.full(12, h)] for q, h in ((1.0, 0.0), (0.90, 0.0009), (0.55, 0.0016))), [(x, y, 0.0018)]])
            p.add(v, [*((j * 12 + i, j * 12 + (i + 1) % 12, (j + 1) * 12 + (i + 1) % 12, (j + 1) * 12 + i) for j in (0, 1) for i in range(12)), *((24 + i, 24 + (i + 1) % 12, 36) for i in range(12))], "glaze", (0.10, 0.075, 0.05, 0), smooth=True)


def bench(p: Mesh) -> None:
    """A plank of teak on two pairs of legs, a rail between them."""
    top = lambda g, z: raise_(oblong(-0.28 + g, -0.15 + g, 0.28 - g, 0.15 - g, max(0.028 - g, 0.01), 3), z)
    loops(p, [top(0.012, 0.426), top(0.002, 0.434), top(0.0, 0.444), top(0.003, 0.454), top(0.012, 0.459)], "oak", TEAK, cap=True, first=True)
    for s in (-1, 1):
        for q in (-1, 1):
            leg(p, (s * 0.235, q * 0.118, 0), (s * 0.207, q * 0.09, 0.43), 0.0105, 0.0165)
        limb(p, [(s * 0.219, -0.1, 0.27), (s * 0.219, 0.1, 0.27)], [(0.014, 0.008)] * 2, (0, 0, 1), sides=8)
    limb(p, [(-0.219, 0, 0.27), (0.219, 0, 0.27)], [(0.014, 0.008)] * 2, (0, 0, 1), sides=8)


def tuning_case(p: Mesh) -> None:
    """What he goes out with: levers, mutes and forks in black leather, gone brown at its corners; two straps buckled over its flap, one mended with waxed thread. Its front toward -y."""
    w, d, h = 0.18, 0.062, 0.235
    first = len(p.faces)
    puff(p, (-w, -d, 0.002), (w, d, h), 0.019, "plastic", LEATHER, 0.004, 3, wob=0.0025, seed=4)
    tone(p, first, lambda v: 0.75 * np.exp(-(((w - np.abs(v[:, 0])) / 0.026) ** 2 + (np.minimum(v[:, 2], h - v[:, 2]) / 0.03) ** 2)), srgb("#6a4428", "plastic"))
    # The flap: over the top and two thirds down, its corners round
    n = 10
    s = np.array([(d - 0.012, h + 0.0035), (0.0, h + 0.0072), (-d + 0.014, h + 0.004), (-d - 0.001, h - 0.013), (-d - 0.0078, h - 0.045), (-d - 0.0085, h - 0.1), (-d - 0.0075, h - 0.142)])
    rows = []
    for k, (y, z) in enumerate(s):
        x = np.linspace(-1, 1, n + 1) * (w - 0.008)
        cut = 0.03 * np.clip((np.abs(x) - (w - 0.04)) / 0.032, 0, 1) ** 2 * (k == len(s) - 1)
        rows.append(np.c_[x, np.full(n + 1, y), z + cut])
    v = np.vstack(rows)
    p.add(v, [(j * (n + 1) + i, (j + 1) * (n + 1) + i, (j + 1) * (n + 1) + i + 1, j * (n + 1) + i + 1) for j in range(len(s) - 1) for i in range(n)], "plastic", dim(LEATHER, 1.2), smooth=True)
    p.tube(rows[-1] + (0, 0.001, 0), 0.0023, "plastic", 5, dim(LEATHER, 0.8), caps=False)
    p.tube(rows[-1] + (0, -0.0012, 0.0065), 0.0007, "cloth_plain", 3, srgb("#8a7a5c", "cloth_plain"), caps=False)
    for g in (-1, 1):
        x = g * 0.115
        line = np.array([(d - 0.02, h + 0.0062), (0, h + 0.0102), (-d + 0.013, h + 0.0072), (-d - 0.004, h - 0.012), (-d - 0.0108, h - 0.045), (-d - 0.0115, h - 0.1), (-d - 0.0108, h - 0.142), (-d - 0.0095, h - 0.178)])
        m = len(line)
        v = np.vstack([np.c_[np.full(m, x + q * 0.0105), line - (np.array([0.0016, 0]) if abs(q) < 1 else 0)] for q in (-1, -0.8, 0.8, 1)])
        p.add(v, [(j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i) for j in range(3) for i in range(m - 1)], "plastic", srgb("#3a2618", "plastic"), smooth=True)
        with at(p, (x, -d - 0.0125, h - 0.128)):  # the buckle, its tongue
            q = np.array([(-0.0155, -0.012), (0.0155, -0.012), (0.0155, 0.012), (-0.0155, 0.012), (-0.0155, -0.012)])
            p.tube(np.c_[q[:, 0], np.full(5, -0.001), q[:, 1]], 0.0017, "chrome", 6, STEEL_C, caps=False)
            p.tube([(0, -0.0012, 0.012), (0, -0.0032, -0.0135)], 0.0012, "chrome", 5, STEEL_C)
        p.bevel_box((x - 0.013, -d - 0.0135, h - 0.166), (x + 0.013, -d - 0.007, h - 0.157), 0.0015, "plastic", srgb("#3a2618", "plastic"))
    for k in range(5):  # waxed thread, sewn through and round
        z = h - 0.071 - 0.0048 * k
        p.tube([(0.103, -d - 0.0128, z), (0.115, -d - 0.0146, z - 0.0022 * (-1) ** k), (0.127, -d - 0.0128, z)], 0.0009, "cloth_plain", 4, srgb("#d8cca6", "cloth_plain"), caps=False)
    p.tube(bend([(-0.055, 0, h + 0.006), (-0.052, 0, h + 0.026), (-0.03, 0, h + 0.037), (0.03, 0, h + 0.037), (0.052, 0, h + 0.026), (0.055, 0, h + 0.006)], 3), [0.0045, *[0.0062] * 14, 0.0045], "plastic", 8, dim(LEATHER, 1.1), caps=False)
    for g in (-1, 1):
        p.bevel_box((g * 0.055 - 0.011, -0.009, h + 0.0055), (g * 0.055 + 0.011, 0.009, h + 0.011), 0.002, "chrome", STEEL_C)


def his_glove(p: Mesh, whole: bool = True) -> None:
    """Brown leather, lined, lying on its palm; the fingers keep the bend of a hand. Fingers toward -y, thumb toward +x. whole: False if nobody sees the fingers."""
    t = srgb("#4a3020", "plastic")
    ring = lambda y, z, a, b, x=0.0: np.c_[x + a * np.cos(q := np.arange(12) / 12 * 2 * math.pi), np.full(12, y), z + b * np.sin(q)]
    loops(p, [ring(0.12, 0.0135, 0.030, 0.0045), ring(0.12, 0.0135, 0.041, 0.0125), ring(0.085, 0.0135, 0.039, 0.0125), ring(0.055, 0.0145, 0.037, 0.0135), ring(0.02, 0.0165, 0.044, 0.0155), ring(-0.03, 0.0165, 0.045, 0.0155), ring(-0.052, 0.015, 0.0425, 0.0125)], "plastic", [dim(t, 0.15), dim(t, 0.9), t, dim(t, 0.85), t, dim(t, 1.1), t], first=True, cap=True)
    for i, (long, turn) in enumerate(((0.062, -9), (0.076, -2), (0.074, 4), (0.056, 13)) if whole else ()):
        with at(p, (-0.0315 + 0.021 * i, -0.045, 0.0155), turn):
            p.tube([(0, 0.012, 0), (0, -0.02, 0.0035), (0, -long * 0.62, 0.0005), (0, -long + 0.006, -0.0045), (0, -long, -0.006)], [0.0102, 0.0108, 0.0104, 0.0092, 0.0045], "plastic", 8, dim(t, 1.05))
            for s in (-1, 1):
                p.tube([(s * 0.0062, 0.008, 0.0082), (s * 0.0062, -0.02, 0.0125), (s * 0.006, -long * 0.6, 0.0088)], 0.0007, "cloth_plain", 3, dim(t, 0.7), caps=False)
    p.tube(bend([(0.03, 0.045, 0.014), (0.05, 0.015, 0.0135), (0.06, -0.015, 0.012), (0.0585, -0.038, 0.0105)], 2), [0.013, 0.0145, 0.0135, 0.0125, 0.0118, 0.0105, 0.005], "plastic", 8, t)
    for k in range(3):  # three lines sewn along its back
        x = -0.017 + 0.017 * k
        p.tube([(x * 0.7, 0.05, 0.0287), (x, 0.01, 0.0315), (x * 1.05, -0.028, 0.031)], 0.001, "plastic", 4, dim(t, 0.6), caps=False)
    p.tube([(-0.036, 0.075, 0.016), (-0.018, 0.075, 0.0255), (0.018, 0.075, 0.0255), (0.036, 0.075, 0.016)], 0.0022, "wool", 4, dim(t, 0.7), caps=False)


def doormat(p: Mesh) -> None:
    """Coconut fibre, squared to the door; a blue line round it. Swept."""
    w, d, t = 0.375, 0.225, 0.0105
    fibre = srgb("#7d6243", "carpet")
    top = lambda g, z: raise_(oblong(-w + g, -d + g, w - g, d - g, 0.008, 1), z)
    loops(p, [top(0, 0.001), top(0.001, t * 0.8), top(0.005, t)], "carpet", dim(fibre, 0.75))
    loops(p, [top(0.005, t), top(0.03, t)], "carpet", fibre, smooth=False)
    loops(p, [top(0.03, t), top(0.044, t)], "carpet", srgb("#3c516e", "carpet"), smooth=False)
    p.poly(top(0.044, t), "carpet", fibre)


def round_toe(v: np.ndarray) -> np.ndarray:
    """A last as broad in front as a foot is."""
    q, end = v.copy(), float(v[:, 1].min())
    k = np.clip((v[:, 1] - 0.0) / end, 0, 1)
    q[:, 0] *= 1 + 0.3 * k * k * (3 - 2 * k)
    lim = end + 0.034
    q[:, 1] = np.where(v[:, 1] < lim, lim - (lim - v[:, 1]) * 0.45, v[:, 1])
    return q


def entry(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    since = len(p.verts)
    her_coat(p, HER_PEG)
    # The drops on the boards stay where they are, whatever becomes of the coat
    # Along the board to the peg beside his: a turn of a degree and a half about a hinge twenty metres off is a push along the wall. A second coat, waiting for its moment, would throw its shadow on the bare wall until then.
    push = 0.541
    answering(a, "coat", since, "swings", "answered", least=0.2, hinge=(-0.9 - 20.0, HER_PEG + push / 2), turn=math.degrees(2 * math.asin(push / 40)), takes=0.05)
    hers, his = boot("fur", "#3a4150", 0.235, near=200), boot("pac", "#4a3526", 0.27, near=190)
    for s, x, y, yaw in ((-1, 0.055, -0.185, 3), (1, -0.062, -0.176, -5)):  # hers: dry, as she stepped out of them
        with on(p, "W", -0.95, 0.445, 0.0008), at(p, (x, y, 0), yaw, scale=(0.84 * -s, 0.84, 0.86)):
            stamp(p, hers, round_toe)
    rng = np.random.default_rng(5)
    q = np.c_[rng.uniform(-0.66, -0.385, 15), rng.uniform(0.24, 0.42, 15), np.full(15, 0.0012)]
    flakes(p, q[(q[:, 1] < 0.35) | (q[:, 0] < -0.42)], list(rng.uniform(0.0025, 0.007, 15))[: int(((q[:, 1] < 0.35) | (q[:, 0] < -0.42)).sum())])  # between them and the door; and no print
    with on(p, "W", -0.95, 1.345), at(p, (0, -0.172, 0)):
        bench(p)
        a.solid_box(-0.27, -0.14, 0.27, 0.15, 0.46)
        with at(p, (0.1, 0.02, 0.459)):
            tuning_case(p)
        with at(p, (-0.19, -0.045, 0.4592), -16):
            his_glove(p)
    # His, on the last peg
    olive = srgb("#3d4440", "cloth_plain")
    with on(p, "W", -0.95, HIS_PEG, 1.672), at(p, (0, -0.0195, 0)):
        since = len(p.faces)
        with finer(2.6):
            parka(p, olive, 0.80, 0.43, 5, srgb("#6a5a44", "cloth_plain"), None, 7, hang=False)
        p.tube([(-0.014, -0.02, -0.02), (-0.009, -0.03, 0.022), (0.009, -0.03, 0.022), (0.014, -0.02, -0.02)], 0.0028, "cloth_plain", 5, dim(olive, 0.6), caps=False)
        y = before(p, range(since, len(p.faces)), -0.125, -0.47)
        with at(p, (-0.125, y - 0.012, -0.475), 0, pitch=124, roll=0), at(p, (0, -0.08, -0.012), -14):  # the other glove, pushed into its pocket by the fingers
            his_glove(p, False)
    with on(p, "W", -0.95, 0.86), at(p, (0, -0.212, 0)):  # a tray for what runs off them
        o = lambda g, z: raise_(oblong(-0.17 + g, -0.155 + g, 0.17 - g, 0.155 - g, 0.03 - g * 0.5, 3), z)
        loops(p, [o(0.006, 0.0008), o(0, 0.017), o(0.002, 0.0195), o(0.005, 0.018), o(0.011, 0.0035)], "rubber", (0.9, 0.9, 0.95, 0), cap=True)
        p.poly([(x, y, 0.0042) for x, y in blob(0.03, -0.02, 0.098, 3, 18, 1.1)], "glass_dark", (1, 1, 1, 0))
        for s, x in ((-1, 0.068), (1, -0.068)):
            with at(p, (x, 0.012, 0.0045), 0, scale=(-s, 1, 1)):
                stamp(p, his, round_toe)
    with at(p, (0.0, 0.47, 0)):
        doormat(p)
    woven(p, first)


# --- Where he sits
def easy(p: Mesh, w: float, seats: int, cloth: Tint, worn: float = 0.0, spindles: int = 6) -> dict[str, range]:
    """An easy chair out of a Danish workshop, or the sofa that came with it: a frame of oiled teak, arms like paddles, loose cushions on webbing. w: over the arms. Front toward -y. worn: how long somebody has sat there. Gives which faces are what."""
    got, first = {}, len(p.faces)
    x = w / 2 - 0.037
    for s in (-1, 1):
        p.tube([(s * x, -0.318, 0), (s * x, -0.316, 0.006), (s * x, -0.288, 0.29), (s * x, -0.285, 0.36), (s * x, -0.292, 0.547)], [0.0115, 0.0135, 0.0205, 0.0205, 0.0145], "oak", 10, TEAK, caps=True)
        p.tube([(s * x, 0.345, 0), (s * x, 0.342, 0.006), (s * x, 0.272, 0.27), (s * x, 0.262, 0.33), (s * x, 0.248, 0.527)], [0.0115, 0.0135, 0.0205, 0.0205, 0.0145], "oak", 10, TEAK, caps=True)
        limb(p, [(s * x, -0.288, 0.292), (s * x, 0.0, 0.272), (s * x, 0.27, 0.252)], [(0.024, 0.0095)] * 3, (0, 0, 1), sides=8)
        since = len(p.faces)  # the arm: broad where a hand lies, narrow where it goes into the back
        limb(p, [(s * (x + 0.004), -0.386, 0.5555), (s * (x + 0.004), -0.378, 0.557), (s * (x + 0.003), -0.33, 0.5605), (s * x, -0.2, 0.5595), (s * x, 0.0, 0.547), (s * (x - 0.004), 0.2, 0.538), (s * (x - 0.016), 0.352, 0.538)],
             [(0.022, 0.005), (0.032, 0.0095), (0.0385, 0.012), (0.037, 0.0125), (0.029, 0.0125), (0.024, 0.0125), (0.018, 0.0115)], (1, 0, 0), sides=12, e=2.5)
        if worn:
            tone(p, since, lambda v, s=s: 1 - 0.34 * worn * np.exp(-(((v[:, 1] + 0.29) / 0.1) ** 2)) * (v[:, 2] > 0.555))
        got["left" if s < 0 else "right"] = range(since, len(p.faces))
    for y, z in ((-0.288, 0.292), (0.262, 0.262)):
        limb(p, [(-x, y, z), (x, y, z)], [(0.024, 0.0105)] * 2, (0, 0, 1), sides=8)
    for i in range(3 * seats):  # webbing, for whoever looks from below
        u = -x + 0.02 + (2 * x - 0.04) * (i + 0.5) / (3 * seats)
        p.poly([(u - 0.025, -0.28, 0.302), (u - 0.025, 0.25, 0.272), (u + 0.025, 0.25, 0.272), (u + 0.025, -0.28, 0.302)], "cloth_plain", srgb("#6a5c48", "cloth_plain"))
    back = len(p.faces)
    b = x - 0.034
    with at(p, (0, 0.262, 0.262), pitch=-16):  # the back leans; its frame is seen from the room
        for s in (-1, 1):
            limb(p, [(s * b, 0.012, -0.02), (s * b, 0.012, 0.28), (s * b, 0.016, 0.565)], [(0.0155, 0.0135), (0.0165, 0.0135), (0.0125, 0.0115)], (1, 0, 0), sides=10)
        n = 9
        k = np.linspace(-1, 1, n)
        limb(p, np.c_[k * (b + 0.022), 0.034 - 0.022 * k**2, 0.578 + 0.006 * (1 - k**2)], [(0.014 + 0.014 * (1 - abs(q) ** 3), 0.0105) for q in k], (0, 0, 1), sides=12)
        for i in range(spindles):
            u = -b + 2 * b * (i + 1) / (spindles + 1)
            y1 = 0.034 - 0.022 * (u / b) ** 2
            p.tube([(u, 0.008, 0.0), (u, 0.012, 0.28), (u, y1, 0.562)], [0.0065, 0.0085, 0.006], "oak", 6, TEAK, caps=False)
    got["frame"] = range(back, len(p.faces))
    each = (2 * b + 0.012) / seats
    soft_ = len(p.faces)
    for i in range(seats):
        c = -b - 0.006 + each * (i + 0.5)
        g = each / 2 - 0.003 - 0.008 * (seats > 1)
        with at(p, (c, 0, 0), pitch=-3.2):  # a hand higher in front
            since, k = len(p.verts), len(p.faces)
            puff(p, (-g, -0.335, 0.312), (g, 0.215, 0.436), 0.036, "cloth_plain", cloth, 0.012, 5 if worn else 3, wob=0.0025, seed=i + 2, shade=0.22, piped=("ft", "fb"), pipe=dim(cloth, 0.8))
            warp(p, since, lambda v: v - np.c_[v[:, 0] * 0, v[:, 0] * 0, (v[:, 2] > 0.385) * (0.052 * worn * np.exp(-((v[:, 0] - 0.012) ** 2 / 0.022 + (v[:, 1] + 0.02) ** 2 / 0.026)) + 0.016 * worn * np.exp(-((v[:, 1] + 0.31) ** 2) / 0.006))])
            if worn:
                tone(p, k, lambda v: 0.4 * worn * np.exp(-((v[:, 0] / 0.17) ** 2 + ((v[:, 1] + 0.1) / 0.2) ** 2)) * (v[:, 2] > 0.36), (0.42, 0.42, 0.41, 0))
    for i in range(seats):
        c = -b - 0.006 + each * (i + 0.5)
        g = each / 2 - 0.004 - 0.007 * (seats > 1)
        with at(p, (c, 0.262, 0.262), pitch=-16):
            since = len(p.verts)
            puff(p, (-g, -0.136, 0.137), (g, -0.005, 0.592), 0.04, "cloth_plain", dim(cloth, 1.03), 0.011, 4 if worn else 2, wob=0.0025, seed=i + 7, shade=0.12, piped=("ft", "fb"), pipe=dim(cloth, 0.8))
            warp(p, since, lambda v: v + np.c_[v[:, 0] * 0, (v[:, 1] < -0.09) * 0.03 * worn * np.exp(-((v[:, 0] + 0.01) ** 2 / 0.02 + (v[:, 2] - 0.36) ** 2 / 0.018)), v[:, 0] * 0])
    got["soft"] = range(soft_, len(p.faces))
    got["all"] = range(first, len(p.faces))
    return got


def round_table(p: Mesh, r: float, h: float) -> None:
    ring = lambda k, z, n=36: np.c_[(q := np.arange(n) / n * 2 * math.pi) * 0 + k * np.cos(q), k * np.sin(q), np.full(n, z)]
    loops(p, [ring(r - 0.022, h - 0.020), ring(r - 0.004, h - 0.0085), ring(r, h - 0.003), ring(r, h + 0.004), ring(r - 0.004, h + 0.0062), ring(r - 0.008, h)], "oak", [dim(TEAK, k) for k in (0.8, 0.9, 1, 1.05, 1.05, 0.9)], first=True, cap=True)
    for i in range(3):
        q = 2.094 * i + 0.5
        c, s = math.cos(q), math.sin(q)
        leg(p, (c * (r - 0.012), s * (r - 0.012), 0), (c * r * 0.6, s * r * 0.6, h - 0.018), 0.0095, 0.0155)


def drum_shade(p: Mesh, z: float, r0: float, r1: float, tall: float, much: float, hue: str = "#ffc27c", n: int = 48) -> None:
    """Linen on two rings over a bulb: hot where it stands behind the cloth, redder toward the rims, which are bound; white within."""
    a = np.arange(n + 1) / n * 2 * math.pi
    rgb = np.array(glow(hue, 1)[:3])
    rows, ink_ = [], []
    steps = (0.0, 0.035, 0.036, 0.2, 0.42, 0.66, 0.964, 0.965, 1.0)
    for i, s in enumerate(steps):
        r = r0 + (r1 - r0) * s + (0.0014 if i < 2 or i > 6 else 0)
        m = (1 / (1 + ((s - 0.42) * tall / r0) ** 2 * 2.4)) ** 1.5
        e = much * 1.1 * m * (0.5 if i < 2 or i > 6 else 1) * (1 + 0.035 * np.sin(a * 9 + 1) + 0.03 * np.sin(a * 23))
        e[:2] *= 0.75  # its seam
        rows.append(np.c_[r * np.cos(a), r * np.sin(a), np.full(n + 1, z + tall * s)])
        ink_.append(np.c_[np.tile(rgb, (n + 1, 1)) * [1, 0.8 + 0.2 * m, 0.55 + 0.45 * m], np.clip(e / 8, 0, 1)])
    m_ = n + 1
    p.add(np.vstack(rows), [(j * m_ + i, j * m_ + i + 1, (j + 1) * m_ + i + 1, (j + 1) * m_ + i) for j in range(len(steps) - 1) for i in range(n)], "lit", np.vstack(ink_), smooth=True)
    q = np.arange(21) / 20 * 2 * math.pi
    inner = [np.c_[(r0 + (r1 - r0) * s - 0.003) * np.cos(q), (r0 + (r1 - r0) * s - 0.003) * np.sin(q), np.full(21, z + tall * s)] for s in (0, 0.42, 1)]
    p.add(np.vstack(inner), [(j * 21 + i, (j + 1) * 21 + i, (j + 1) * 21 + i + 1, j * 21 + i + 1) for j in range(2) for i in range(20)], "lit", np.vstack([np.tile((*rgb * [1, 0.95, 0.85], min(1.0, much * k / 8)), (21, 1)) for k in (1.0, 1.9, 1.0)]), smooth=True)
    # What glows holds back no lamp (tools/light/cycles.py), but linen does: seven bands within it let a third pass sideways, and the light goes down in a pool and up
    e = np.arange(25) / 24 * 2 * math.pi
    for k in range(7):
        band = [(r0 + (r1 - r0) * s - 0.0016, z + tall * s) for s in ((k + 0.17) / 7, (k + 0.83) / 7)]
        p.add(np.vstack([np.c_[r * np.cos(e), r * np.sin(e), np.full(25, h)] for r, h in band]), [(i, i + 1, 26 + i, 25 + i) for i in range(24)], "cloth_plain", (0.8, 0.75, 0.65, 0), smooth=True)
    c = z + tall * 0.42
    p.lathe([(0.013, c - 0.05), (0.03, c - 0.004), (0.026, c + 0.018), (0.0005, c + 0.03)], "lit", 10, tint=(1, 0.72, 0.4, 0.7))


def his_lamp(a: Asset) -> None:
    """A bottle of grey blue stoneware with a shade of linen: the only lamp he puts on in this room."""
    p = a.near
    clay = srgb("#4a5c6e", "glaze")
    p.lathe([(0.046, 0), (0.049, 0.003), (0.05, 0.012)], "concrete", 24, tint=(0.62, 0.55, 0.45, 0))
    p.lathe(rounded([(0.05, 0.012), (0.066, 0.035), (0.073, 0.075), (0.066, 0.12), (0.042, 0.158), (0.02, 0.185), (0.0165, 0.215), (0.02, 0.226)], 2), "glaze", 24, tint=clay)
    p.lathe([(0.0205, 0.226), (0.0205, 0.231), (0.009, 0.234), (0.0075, 0.24), (0.0075, 0.31)], "chrome", 12, tint=STEEL_C)
    drum_shade(p, 0.255, 0.148, 0.132, 0.2, 1.6)
    for k in range(3):
        q = 2.094 * k + 0.3
        p.tube([(0, 0, 0.448), (0.13 * math.cos(q), 0.13 * math.sin(q), 0.4515)], 0.0016, "chrome", 4, STEEL_C, caps=False)
    p.lathe([(0.003, 0.446), (0.004, 0.456), (0.009, 0.459), (0.009, 0.467), (0.0005, 0.4705)], "chrome", 10, tint=STEEL_C)
    a.lamp("table", (0, 0, 0.345), 0.46, room="living", size=0.03)


def timetable(p: Mesh) -> None:
    """Folded in three, two years old: trains to the coast, in columns nobody can read from here."""
    w, h = 0.052, 0.108
    for i, (z, k) in enumerate(((0.0004, 0.85), (0.0022, 0.9), (0.004, 1.0))):
        p.box((-w + 0.0008 * i, -h, z), (w, h - 0.0008 * i, z + 0.0015), "paper", dim((0.95, 0.93, 0.86, 0), k), skip="b")
    with flatly(p, 0, 0, 0.0056):
        quad(p, -w + 0.002, 0.064, w, h - 0.0024, "paper", ink("#2d4a70"), -0.0002)
        quad(p, -0.04, 0.081, 0.028, 0.087, "paper", (0.95, 0.93, 0.86, 0), -0.0004)
        quad(p, -0.04, 0.072, 0.006, 0.0755, "paper", (0.8, 0.8, 0.76, 0), -0.0004)
        for c in range(5):
            for r in range(13):
                if (c * 5 + r * 3) % 11:
                    x, z = -0.044 + 0.0185 * c, 0.052 - 0.0118 * r
                    quad(p, x, z, x + (0.0125 if c else 0.0145), z + 0.0032, "paper", ink("#5a5c60" if c else "#2a2c30"), -0.0002)


def spectacles(p: Mesh) -> None:
    """Steel, folded, lying on their arms, lenses to -y."""
    q = np.linspace(0, 2 * math.pi, 17)
    for s in (-1, 1):
        o = np.c_[s * 0.0325 + 0.0245 * np.cos(q), 0 * q, 0.0215 + 0.0195 * np.sin(q) * (1 + 0.05 * np.cos(q) * s)]
        p.tube(o, 0.0011, "chrome", 5, STEEL_C, caps=False)
        p.clear(points=[tuple(k) for k in o[:-1]])
        p.tube([(s * 0.0555, 0, 0.0285), (s * 0.0605, 0.0025, 0.0285), (s * 0.061, 0.0065, 0.0275)], 0.0015, "chrome", 5, STEEL_C, caps=False)
        y = 0.0075 + 0.0035 * (s > 0)
        p.tube(bend([(s * 0.061, y - 0.001, 0.0275), (s * 0.04, y, 0.026), (-s * 0.02, y + 0.001, 0.0195), (-s * 0.045, y + 0.0015, 0.0105), (-s * 0.056, y + 0.002, 0.0022)], 2), [0.0012, 0.0012, 0.0012, 0.0012, 0.0013, 0.002, 0.0022, 0.0022, 0.0018], "plastic", 5, srgb("#2a2420", "plastic"))
    p.tube(bend([(-0.0085, 0, 0.026), (0, -0.0015, 0.0305), (0.0085, 0, 0.026)], 2), 0.0012, "chrome", 5, STEEL_C, caps=False)


def his_place(a: Asset) -> None:
    p = a.near
    with at(p, (3.84, 1.02, 0), -31):
        easy(p, 0.67, 1, GREY, 1.0)
        a.solid_box(-0.33, -0.33, 0.33, 0.34, 0.8)
    x, y, h = 4.292, 0.592, 0.5
    with at(p, (x, y, 0)):
        round_table(p, 0.205, h)
        a.solid_circle((0, 0), 0.19, h)
        with at(p, (0.062, -0.058, h)):
            his_lamp(a)
        with at(p, (-0.085, 0.055, h + 0.0002), -31):
            timetable(p)
            with at(p, (0.004, -0.022, 0.0058)):
                spectacles(p)
    with on(p, "S", 4.10, Y0, 0.3):
        end = plugged(p)
    flex(p, [(x + 0.062, y - 0.105, h + 0.008), (x + 0.05, y - 0.19, h + 0.012), (x + 0.03, y - 0.235, h - 0.07), (x - 0.02, y - 0.27, 0.2), (x - 0.06, y - 0.31, 0.02), (x - 0.14, y - 0.35, 0.006), (x - 0.19, y - 0.375, 0.09), end], r=0.0024)


def her_place(a: Asset) -> None:
    """The same chair in blue, and nobody has sat in it since. The shawl slid a little; the row on the needle is not finished."""
    p = a.near
    cream, rib = srgb("#aab8c8", "wool"), srgb("#8fa1b6", "wool")
    with at(p, (1.70, 0.82, 0), 26):
        part = easy(p, 0.67, 1, BLUE, 0.0)
        a.solid_box(-0.33, -0.33, 0.33, 0.34, 0.8)
        # The shawl: over cushion and rail, taut between the two, free behind
        nu, nv = 15, 24
        path = np.empty((nv + 1, nu + 1, 3))
        v_, f_ = shapes(p, part["all"])
        tree = BVHTree.FromPolygons([Vector(q) for q in v_], f_, epsilon=0.0)
        for i in range(nu + 1):
            u, c = i / nu, -0.205 + 0.45 * i / nu
            pts = [(y, max(z)) for y in np.linspace(0.05, 0.62, 58) if (z := [hit.z for e in (-0.022, 0, 0.022) if (hit := tree.ray_cast(Vector((c + e, y, 3.0)), Vector((0, 0, -1)))[0]) is not None and hit.z > 0.47])]
            hull: list[tuple[float, float]] = []
            for q in pts:
                while len(hull) > 1 and (hull[-1][0] - hull[-2][0]) * (q[1] - hull[-2][1]) >= (hull[-1][1] - hull[-2][1]) * (q[0] - hull[-2][0]):
                    hull.pop()
                hull.append(q)
            line = np.array([*hull, (hull[-1][0] + 0.004, hull[-1][1] - 0.03), (hull[-1][0] + 0.006, 0.3)])
            run = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
            top = float(run[int(np.argmax(line[:, 1]))])
            t = np.linspace(top - 0.33 - 0.05 * u + 0.012 * math.sin(u * 7), top + 0.40 + 0.07 * u, nv + 1)
            y, z = np.interp(t, run, line[:, 0]), np.interp(t, run, line[:, 1])
            d = np.gradient(np.c_[y, z], axis=0)
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            free = np.clip((t - top) / 0.3, 0, 1)
            off = 0.017 + 0.005 * (1 + np.sin(u * 21 + t * 5)) * (0.4 + 0.6 * np.clip((top - t) / 0.3, 0, 1)) + 0.017 * free * (1 + np.sin(u * 17 + 1.3 * np.sin(t * 6)))
            y, z = y - d[:, 1] * off, z + d[:, 0] * off
            for _ in range(1):  # wool does not turn a corner sharply
                y[1:-1], z[1:-1] = (y[:-2] + 2 * y[1:-1] + y[2:]) / 4, (z[:-2] + 2 * z[1:-1] + z[2:]) / 4
            path[:, i] = np.c_[np.full(nv + 1, c) + 0.02 * free * math.sin(u * 5) + 0.05 * (t - top), y, z]
        rest = np.stack(np.meshgrid(np.linspace(0, 0.5, nu + 1), np.linspace(0, 0.8, nv + 1)), -1)
        out = np.cross(np.gradient(path, axis=1), np.gradient(path, axis=0))
        out /= np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-9)
        mist = srgb("#7c8fa6", "wool")
        draped(p, path, rest, "wool", lambda i, j: mist if j in (2, 4, 5, 7, nv - 3, nv - 5, nv - 6, nv - 8) else dim(PALE, 1.0 if j % 2 else 0.93))
        draped(p, (path - out * 0.004)[:, ::-1], rest[:, ::-1], "wool", dim(PALE, 0.85))
        for i in (0, nu):
            p.tube(path[:, i] - out[:, i] * 0.002, 0.0036, "wool", 5, PALE, caps=False)
        for row, k in ((path[0], 0), (path[-1], 1)):  # knotted ends
            e = np.stack([np.interp(np.linspace(0, nu, 22), np.arange(nu + 1), row[:, q]) for q in range(3)], -1)
            for i, c in enumerate(e):
                way = np.array([0.0, -0.3, -1.0]) if k == 0 else np.array([0.0, 0.05, -1.0])
                p.tube([c, c + way * 0.026 + (0.003 * math.sin(i * 1.9), 0, 0), c + way * 0.055 + (0.006 * math.sin(i * 1.3), 0, 0)], [0.0026, 0.0024, 0.0014], "wool", 3, PALE, caps=False)
        # Her knitting, over the arm on the side of the room: a sleeve from its cuff to the needle
        nu, nv = 9, 12
        u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
        c, top = 0.302, 0.5775
        line = np.array([(c - 0.015, top + 0.003), (c + 0.02, top - 0.0005), (c + 0.041, top - 0.012), (c + 0.050, top - 0.045), (c + 0.052, top - 0.14), (c + 0.058, top - 0.30)])
        far = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
        s = v * far[-1]
        half = np.interp(v, [0, 0.8, 0.82, 1], [0.098, 0.074, 0.06, 0.058])
        y = -0.12 + (u - 0.5) * 2 * half + 0.018 * v
        k = np.stack([np.interp(s, far, line[:, 0]) + 0.007 * np.sin(u * 9 + 1) * v, y, np.interp(s, far, line[:, 1]) - 0.012 * (u - 0.4) * v], -1)[:, ::-1]
        rest = np.stack([u * 0.2, s], -1)[:, ::-1] * 1.0
        hue = lambda i, j: rib if j >= 10 else cream
        draped(p, k, rest, "wool", hue) if _faces_out(k) else draped(p, k[:, ::-1], rest[:, ::-1], "wool", hue)
        inside = k - (0.004, 0, 0.0025)
        draped(p, inside[:, ::-1], rest[:, ::-1], "wool", hue) if _faces_out(k) else draped(p, inside, rest, "wool", hue)
        steel, n0 = srgb("#8d96a0", "chrome"), np.array([c - 0.014, -0.245, top + 0.0062])
        p.tube([n0, n0 + (0.002, 0.262, 0.0), n0 + (0.002, 0.275, 0.0)], [0.0021, 0.0021, 0.0004], "chrome", 7, steel)
        ball(p, n0 - (0, 0.003, 0), 0.0055, "plastic", srgb("#5a6c84", "plastic"), 9, 5)
        for i in range(17):  # the stitches on it
            q = n0 + (0.001, 0.036 + 0.0113 * i, 0)
            t = np.linspace(-0.6, 3.6, 5)
            p.tube(np.c_[q[0] + 0.0042 * np.cos(t), np.full(5, q[1]) + 0.0016 * np.linspace(-1, 1, 5), q[2] + 0.0042 * np.sin(t)], 0.0017, "wool", 3, cream, caps=False)
        m0 = np.array([c + 0.038, -0.215, top + 0.0145])  # the other, put through the first of them
        m1 = np.array([c - 0.045, 0.045, top + 0.0105])
        p.tube([m0, m0 + (m1 - m0) * 0.95, m1], [0.0021, 0.0021, 0.0004], "chrome", 7, steel)
        ball(p, m0 - (m1 - m0) * 0.012, 0.0055, "plastic", srgb("#5a6c84", "plastic"), 9, 5)
        # The ball it comes from, in the corner of the seat
        b = np.array([0.185, 0.085, 0.487])
        ball(p, b, 0.043, "wool", cream, 14, 8)
        rng = np.random.default_rng(3)
        for _ in range(8):
            w = rng.normal(size=3)
            w /= np.linalg.norm(w)
            e1 = np.cross(w, (0.3, 0.2, 0.9))
            e1 /= np.linalg.norm(e1)
            e2, t = np.cross(w, e1), np.linspace(0, 2 * math.pi, 11)
            p.tube(b + w * 0.012 + 0.0425 * (np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2), 0.0018, "wool", 3, dim(cream, 0.9), caps=False)
        cable(p, [b + (0.02, -0.036, 0.012), b + (0.05, -0.075, -0.018), (0.262, -0.03, 0.51), (0.268, 0.0, 0.565), (c - 0.02, 0.012, top + 0.009), n0 + (0.001, 0.232, 0.003)], 0.0014, cream, 4, 3, "wool")


def _faces_out(x: np.ndarray) -> bool:
    """Whether a sheet's cells look up or toward +x."""
    q = np.cross(np.gradient(x, axis=1), np.gradient(x, axis=0)).reshape(-1, 3).sum(0)
    return bool(q[0] + q[2] > 0)


# --- The hi-fi
def record(p: Mesh) -> None:
    """The disc itself, level, its middle at the origin: a thing of its own, so that it can turn."""
    k, r = 36, 0.15
    p.lathe([(r - 0.0025, 0.0), (r, 0.001), (r - 0.002, 0.0022), (r - 0.006, 0.0019)], "plastic", k, tint=srgb("#0c0c0e", "plastic"))
    groove = [r - 0.006, 0.1295, 0.128, 0.1105, 0.109, 0.0915, 0.09, 0.0735, 0.0665, 0.052]
    shade_ = [0.7, 1.0, 2.0, 0.75, 2.0, 1.05, 2.0, 0.8, 1.7, 0.6]
    t = np.arange(k) / k * 2 * math.pi
    rings = [np.c_[g * np.cos(t), g * np.sin(t), np.full(k, 0.0019)] for g in groove]
    loops(p, rings, "plastic", [dim(srgb("#0d0d10", "plastic"), q) for q in shade_])
    loops(p, [rings[-1], np.c_[0.0515 * np.cos(t), 0.0515 * np.sin(t), np.full(k, 0.0022)]], "paper", ink("#2a4a78"), cap=True)
    for x0, z, x1 in ((-0.03, 0.026, 0.03), (-0.022, 0.018, 0.018), (-0.034, -0.022, 0.006), (-0.034, -0.029, 0.018)):  # its label, printed in silver
        level(p, x0, z, x1, z + 0.0032, 0.00235, "paper", (0.8, 0.8, 0.78, 0))
    disc(p, (0.036, 0.0, 0.00235), 0.0045, "paper", (0.8, 0.8, 0.78, 0), 8)


def turntable(p: Mesh) -> None:
    """Belt drive, 1977: a plinth of walnut, a plate of steel, an arm bent like an S. The record has run out, the needle goes round in the last groove. Front toward -y, on z 0."""
    w, d, h = 0.225, 0.18, 0.085
    for sx in (-1, 1):
        for sy in (-1, 1):
            p.lathe([(0.02, 0), (0.021, 0.004), (0.017, 0.016)], "rubber", 12, (sx * (w - 0.04), sy * (d - 0.04), 0))
    soft(p, (-w, -d, 0.015), (w, d, h), 0.005, "walnut", WALNUT)
    soft(p, (-w + 0.009, -d + 0.009, h - 0.001), (w - 0.009, d - 0.009, h + 0.0028), 0.0026, "metal", srgb("#9b9a95", "metal"), "b")
    z = h + 0.0028
    c = np.array([-0.052, 0.0])
    p.lathe([(0.153, z + 0.002), (0.1555, z + 0.0035), (0.1555, z + 0.0155), (0.153, z + 0.0175), (0.149, z + 0.0175)], "chrome", 48, (*c, 0), STEEL_C)
    for i in range(48):  # dots that stand still when it runs true
        with at(p, (*c, z + 0.0095), 7.5 * i):
            p.poly([(0.1558, -0.0032, -0.003), (0.1558, 0.0032, -0.003), (0.1558, 0.0032, 0.003), (0.1558, -0.0032, 0.003)], "metal", (0.06, 0.06, 0.065, 0))
    p.lathe([(0.1495, z + 0.0172), (0.148, z + 0.0198), (0.0005, z + 0.0198)], "rubber", 40, (*c, 0), (0.7, 0.7, 0.72, 0))
    with at(p, (*c, z + 0.0199)):
        # The disc itself is `record_lp` (brecord.py), or it could not turn.
        q = p.world((0, 0, 0))
        SPIN.update({"at": [round(float(k), 4) for k in q], "r": 0.15, "thick": 0.0024})
        p.lathe([(0.0036, 0.0), (0.0036, 0.0085), (0.0024, 0.0105), (0.0004, 0.011)], "chrome", 10)
    # The arm: pedestal, gimbal, weight; its head stands at the last groove
    e = np.array([0.168, 0.112])
    end = c + 0.0615 * np.array([math.cos(-0.72), math.sin(-0.72)])
    way = (end - e) / np.linalg.norm(end - e)
    off = np.array([-way[1], way[0]])
    up = z + 0.034
    p.lathe([(0.034, z), (0.034, z + 0.006), (0.031, z + 0.008), (0.016, z + 0.0095), (0.0135, z + 0.012), (0.0135, z + 0.028)], "chrome", 20, (*e, 0), STEEL_C)
    p.lathe([(0.018, z + 0.025), (0.0185, z + 0.028), (0.0185, z + 0.041), (0.016, z + 0.043), (0.0005, z + 0.0435)], "chrome", 18, (*e, 0), STEEL_C)
    long = float(np.linalg.norm(end - e))
    pt = lambda s, o, dz=0.0: (*(e + way * s * long + off * o), up + dz)
    line = bend([pt(0.05, 0), pt(0.3, 0.004), pt(0.52, 0.015), pt(0.72, 0.012), pt(0.86, 0.0, -0.002), pt(0.93, -0.004, -0.004)], 3)
    p.tube(line, 0.0043, "chrome", 9, STEEL_C)
    p.tube([pt(-0.08, 0), pt(-0.17, 0)], 0.005, "chrome", 8, STEEL_C, caps=False)
    a0, a1 = np.array(pt(-0.16, 0)), np.array(pt(-0.31, 0))
    p.tube([a0, a0 + (a1 - a0) * 0.03, a1 - (a1 - a0) * 0.03, a1], [0.0125, 0.0142, 0.0142, 0.0125], "metal", 16, srgb("#33343a", "metal"))
    yaw = math.degrees(math.atan2(way[1], way[0])) + 90 - 20
    with at(p, (*end, z + 0.0222), yaw):  # shell, cartridge, needle, the little hook for a finger
        soft(p, (-0.0085, -0.016, 0.0095), (0.0085, 0.026, 0.0125), 0.001, "metal", (0.12, 0.12, 0.125, 0))
        p.bevel_box((-0.0075, -0.012, 0.0022), (0.0075, 0.014, 0.0097), 0.001, "plastic", BLACK)
        p.tube([(0, -0.009, 0.0035), (0, -0.0135, 0.0)], 0.0008, "chrome", 4, STEEL_C)
        p.tube([(0.008, -0.004, 0.011), (0.016, -0.009, 0.011), (0.019, -0.017, 0.0135)], 0.0011, "chrome", 5, STEEL_C)
    p.lathe([(0.0045, z), (0.0045, z + 0.02), (0.003, z + 0.0225)], "chrome", 8, (0.187, 0.03, 0), STEEL_C)  # the rest it did not go back to
    p.tube([(0.178, 0.03, z + 0.026), (0.182, 0.03, z + 0.021), (0.19, 0.03, z + 0.021), (0.194, 0.03, z + 0.026)], 0.0018, "plastic", 5, BLACK)
    for y, r, t in ((-0.135, 0.0135, 0.011), (-0.095, 0.0095, 0.008)):
        p.lathe([(r + 0.003, z), (r + 0.002, z + 0.0012), (r, z + 0.0015), (r * 0.95, z + t), (r * 0.8, z + t + 0.001), (0.0005, z + t + 0.001)], "chrome", 18, (0.175, y, 0), STEEL_C)
    ball(p, (0.138, -0.15, z + 0.001), 0.0034, "lit", glow("#ff5a20", 2.2), 7, 4)
    # Its cover, up on two hinges: perspex, one sees it by its edges
    with at(p, (0, d - 0.004, h + 0.012), pitch=-22):
        x, t, deep = w - 0.003, 0.36, 0.052
        for q in ([(-x, 0, 0), (x, 0, 0), (x, 0, t), (-x, 0, t)], [(-x, -deep, t), (x, -deep, t), (x, 0, t), (-x, 0, t)], [(-x, 0, 0), (-x, 0, t), (-x, -deep, t), (-x, -deep, 0)], [(x, 0, 0), (x, -deep, 0), (x, -deep, t), (x, 0, t)]):
            p.clear(points=q)
        edge = (0.5, 0.52, 0.55, 0)
        for q in ([(-x, -deep, 0.002), (-x, -deep, t), (x, -deep, t), (x, -deep, 0.002)], [(-x, 0, t), (x, 0, t)], [(-x, 0, 0), (-x, 0, t)], [(x, 0, 0), (x, 0, t)], [(-x, -deep, t), (-x, 0, t)], [(x, -deep, t), (x, 0, t)], [(-x, 0, 0.002), (-x, -deep, 0.002)], [(x, 0, 0.002), (x, -deep, 0.002)]):
            p.tube(q, 0.0011, "chrome", 4, edge)
        for s in (-1, 1):
            p.bevel_box((s * 0.15 - 0.016, -0.006, -0.014), (s * 0.15 + 0.016, 0.006, 0.02), 0.002, "metal", srgb("#6b6b6a", "metal"))


def receiver(p: Mesh, w: float, h: float, d: float) -> None:
    """A tuner and amplifier in one: brushed face, a dial that glows as long as it is on. It is on. Front at y 0, going back."""
    soft(p, (-w / 2 + 0.002, 0.004, 0.008), (w / 2 - 0.002, d, h - 0.002), 0.003, "metal", (0.1, 0.1, 0.105, 0), "f")
    soft(p, (-w / 2, -0.006, 0.006), (w / 2, 0.006, h), 0.0022, "metal", srgb("#b3b1aa", "metal"), "k")
    x0, x1, z0, z1 = -w / 2 + 0.02, w / 2 - 0.075, h * 0.52, h * 0.86
    p.box((x0 - 0.003, -0.0078, z0 - 0.003), (x1 + 0.003, -0.006, z1 + 0.003), "chrome", STEEL_C, skip="k")
    n = 12
    u = np.linspace(x0, x1, n + 1)
    k = 0.45 + 0.3 * np.exp(-(((u - x0) / (x1 - x0) - 0.25) / 0.2) ** 2) + 0.3 * np.exp(-(((u - x0) / (x1 - x0) - 0.75) / 0.2) ** 2)
    v = np.vstack([np.c_[u, np.full(n + 1, -0.0081), np.full(n + 1, z)] for z in (z0, z1)])
    g = np.array(glow("#5f9fd8", 1)[:3])
    p.add(v, [(i, i + 1, n + 2 + i, n + 1 + i) for i in range(n)], "lit", np.c_[np.tile(g, (2 * n + 2, 1)), np.r_[k * 0.022, k * 0.013]], smooth=True)
    dark = (0.04, 0.05, 0.07, 0)
    for r_, (z, tall) in enumerate(((z0 + (z1 - z0) * 0.66, 0.006), (z0 + (z1 - z0) * 0.26, 0.006))):
        for i in range(15):
            x = x0 + 0.012 + (x1 - x0 - 0.024) * i / 14
            quad(p, x - 0.0006, z, x + 0.0006, z + tall * (1 if i % 2 else 1.7), "plastic", dark, -0.0085 - 0.0001 * r_)
    q = x0 + (x1 - x0) * 0.63
    quad(p, q - 0.0011, z0 + 0.001, q + 0.0011, z1 - 0.001, "lit", glow("#ff6a30", 0.8), -0.009)
    knob = lambda x, z, r, t=0.018: _knob(p, x, z, r, t)
    knob(w / 2 - 0.036, h * 0.68, 0.0215, 0.022)
    for i in range(4):
        knob(-w / 2 + 0.045 + 0.047 * i, h * 0.25, 0.011)
    knob(w / 2 - 0.036, h * 0.25, 0.0145)
    for i in range(5):
        p.bevel_box((0.03 + 0.021 * i, -0.012, h * 0.2), (0.042 + 0.021 * i, -0.005, h * 0.3), 0.0012, "chrome", STEEL_C)
    for sx in (-1, 1):
        p.lathe([(0.014, 0), (0.012, 0.009)], "rubber", 10, (sx * (w / 2 - 0.04), 0.03, 0))


def _knob(p: Mesh, x: float, z: float, r: float, t: float) -> None:
    with at(p, (x, -0.006, z), pitch=90):
        p.lathe([(r * 1.12, 0.0008), (r, 0.0014), (r * 0.98, t - 0.0012), (r * 0.9, t), (0.0005, t - 0.0004)], "chrome", 20 if r > 0.02 else 13, tint=STEEL_C)
        level(p, -0.0008, r * 0.35, 0.0008, r * 0.88, t + 0.0001, "plastic", (0.05, 0.05, 0.055, 0))


LPS = ("#23364e", "#5d2a26", "#c8bfa8", "#2f4a3e", "#8a7448", "#191a1e", "#6a7a8c", "#a86a34", "#d6d0be", "#4a3a52", "#33567e", "#7c7468")


def hifi(a: Asset) -> None:
    """Long, low, walnut: records, the receiver, a loudspeaker behind cloth at each end. She bought the records, he the rest."""
    p = a.near
    w, d, z0, z1, t = 1.28, 0.40, 0.17, 0.58, 0.016
    with on(p, "N", 2.21, 4.0), at(p, (0, -0.048, 0)):
        a.solid_box(-w / 2, -d, w / 2, 0.03, 0.6)
        for sx in (-1, 1):
            for y0, y1 in ((-d + 0.035, -d + 0.06), (-0.035, -0.06)):
                leg(p, (sx * (w / 2 - 0.075), y0, 0), (sx * (w / 2 - 0.105), y1, z0 + 0.002), 0.0105, 0.0165)
        soft(p, (-w / 2, -d, z1 - 0.022), (w / 2, 0, z1), 0.004, "walnut", WALNUT, "k")
        soft(p, (-w / 2, -d, z0), (w / 2, 0, z0 + 0.02), 0.004, "walnut", WALNUT, "k")
        xs = [-w / 2, -w / 2 + 0.222, -w / 2 + 0.60, w / 2 - 0.238, w / 2 - t]
        for i, x in enumerate(xs):
            e = 0.0 if i in (0, 4) else 0.004
            p.box((x, -d + e, z0 + 0.02), (x + t, -0.004, z1 - 0.022), "walnut", dim(WALNUT, 0.95), skip="kbt")
        for i in (1, 2):
            quad(p, xs[i] + t, z0 + 0.02, xs[i + 1], z1 - 0.022, "walnut", dim(WALNUT, 0.5), -0.012)
        for i in (0, 3):  # cloth on a frame let in; one can make out the cone behind it by its dent
            x0, x1 = xs[i] + t + 0.002, xs[i + 1] - 0.002
            f = -d + 0.008
            puff(p, (x0, f, z0 + 0.022), (x1, f + 0.02, z1 - 0.024), 0.006, "cloth_plain", srgb("#3d3a36", "cloth_plain"), 0.0, 1, skip="k")
            p.bevel_box((x1 - 0.045, f - 0.0014, z0 + 0.034), (x1 - 0.014, f + 0.001, z0 + 0.041), 0.0005, "chrome", STEEL_C)
        # Records, from her first to her last; one is out
        rng = np.random.default_rng(12)
        x, end, k = xs[1] + t + 0.002, xs[2] - 0.004, 0
        gap = x + (end - x) * 0.62
        while x < end - 0.0035:
            thick = float(rng.uniform(0.0032, 0.0052)) if rng.random() > 0.08 else 0.009
            thick = min(thick, end - x)
            f, h = -d + 0.045 + float(rng.uniform(-0.0012, 0.0012)), 0.313
            dye = ink(LPS[int(rng.integers(len(LPS)))])
            lo = z0 + 0.0204
            edge = (x >= gap - 0.012 and x < gap + 0.02) or k == 0
            p.box((x, f, lo), (x + thick - 0.0004, f + 0.29, lo + h), "paper", dye, skip="kb" if edge else "kblr")
            s, m = lo + 0.05 + 0.1 * float(rng.random()), x + thick / 2
            quad(p, m - 0.0006, s, m + 0.0006, s + 0.06 + 0.07 * float(rng.random()), "paper", (0.75, 0.73, 0.66, 0) if sum(dye[:3]) < 0.9 else ink("#2a2a30"), f - 0.0003)
            x, k = x + thick, k + 1
            if gap is not None and x > gap:
                x, gap = x + 0.012, 9.0
        # The receiver on its shelf, a drawer under it
        x0, x1 = xs[2] + t, xs[3]
        shelf = z0 + 0.02 + 0.178
        soft(p, (x0, -d + 0.006, shelf), (x1, -0.012, shelf + t), 0.003, "walnut", WALNUT, "klr")
        with at(p, ((x0 + x1) / 2, -d + 0.035, shelf + t)):
            receiver(p, x1 - x0 - 0.018, 0.158, 0.31)
        soft(p, (x0 + 0.002, -d + 0.006, z0 + 0.0225), (x1 - 0.002, -d + 0.024, shelf - 0.0025), 0.003, "walnut", dim(WALNUT, 1.06), "k")
        with at(p, ((x0 + x1) / 2, -d + 0.006, shelf - 0.05), pitch=90):
            p.lathe([(0.0065, 0), (0.0055, 0.008), (0.0115, 0.013), (0.0115, 0.0165), (0.009, 0.0185), (0.0005, 0.0185)], "chrome", 14, tint=STEEL_C)
        # On it, and nothing else on it
        with at(p, (-0.235, -0.205, z1)):
            turntable(p)
            a.sound("music", (0, 0, 0.1))
        with at(p, (0.285, -0.038, z1 + 0.0006), pitch=-10.2):  # its sleeve, leaning at the wall
            s = 0.3145
            p.box((-s / 2, -0.0028, 0), (s / 2, 0, s), "paper", (0.86, 0.83, 0.74, 0), skip="f")
            with at(p, (0, -0.0029, s / 2)):
                hang(p, "wares", "lp_piano", s, s, 0.0)
    with on(p, "N", 2.2, 4.0, 0.3):
        plugged(p, hue="#4a3a2c")


# --- What nobody uses, the fire nobody lights
def sofa(a: Asset) -> None:
    p = a.near
    with on(p, "E", X1, 2.55), at(p, (0, -0.475, 0)):
        easy(p, 1.44, 2, srgb("#7a838c", "cloth_plain"), 0.0, 13)
        a.solid_box(-0.72, -0.34, 0.72, 0.44, 0.8)
        soft_blue = srgb("#64809e", "cloth_plain")
        with at(p, (-0.43, 0.125, 0.607), 5, pitch=-28):  # one as he sets it, on its edge
            scatter(p, 0.36, soft_blue, 2)
        with at(p, (0.405, 0.098, 0.590), -9, pitch=-38), at(p, roll=-13):  # one has slid, and leans
            scatter(p, 0.36, dim(soft_blue, 0.92), 4)


def scatter(p: Mesh, size: float, tint: Tint, seed: int) -> None:
    """A cushion, its middle at the origin, square to the axes: down in a cover of wool, thin at its seams, pinched at its corners."""
    line = np.array([0, 0.025, 0.085, 0.18, 0.32, 0.5, 0.68, 0.82, 0.915, 0.975, 1])
    n = len(line) - 1
    for s in (1, -1):
        def f(u: np.ndarray, v: np.ndarray, s: int = s) -> np.ndarray:
            a, b = (np.interp(q, np.linspace(0, 1, n + 1), line) * 2 - 1 for q in (u, v))
            pinch = lambda q, w: 1 - 0.09 * (1 - np.abs(q) ** 3) * np.abs(w) ** 3
            fat = 0.062 * ((1 - a**2) * (1 - b**2)).clip(0) ** 0.45 + 0.004 * np.sin(np.arctan2(b, a) * 8 + seed) * (a**2 + b**2) * (1 - np.maximum(np.abs(a), np.abs(b)) ** 6)
            return np.c_[a * size / 2 * pinch(a, b) * s, -fat * s, b * size / 2 * pinch(b, a)]
        p.grid(f, n, n, "cloth_plain", tint)


def hearth(a: Asset) -> None:
    """Laid for lighting: paper, kindling, three logs of birch. The matches are on the shelf over it. She always lit it."""
    p = a.near
    iron: Tint = (0.055, 0.053, 0.055, 0.2)
    with on(p, "W", 1.05, 3.10):
        with at(p, (0, 0.17, 0.0135)):
            for i in range(6):
                x = -0.2 + 0.08 * i
                p.tube(bend([(x, -0.135, 0.158), (x, -0.13, 0.1), (x, -0.11, 0.082), (x, 0.11, 0.078)], 2), 0.0068, "metal", 6, iron)
            for y in (-0.1, 0.09):
                p.tube([(-0.225, y, 0.07), (0.225, y, 0.07)], 0.008, "metal", 6, iron)
                for x in (-0.19, 0.19):
                    p.tube([(x, y, 0.07), (x * 1.06, y * 1.12, 0)], [0.008, 0.007], "metal", 6, iron)
            paper = srgb("#b8b2a2", "paper")
            for i, (x, y, r) in enumerate(((-0.135, -0.045, 0.046), (-0.03, -0.06, 0.05), (0.085, -0.045, 0.047), (0.155, 0.02, 0.04), (-0.08, 0.045, 0.045), (0.04, 0.04, 0.048))):
                with at(p, (x, y, 0.086 + r * 0.84), 57 * i):
                    crumple(p, r, dim(paper, (1.0, 0.92, 1.04)[i % 3]), 3 + i)
            rng = np.random.default_rng(6)
            pine: Tint = (0.95, 0.68, 0.42, 0)
            for k in range(2):  # split pine, crosswise in two courses
                for i in range(5):
                    c = (-0.15 + 0.075 * i, 0.0, 0.180) if k == 0 else (0.0, -0.075 + 0.036 * i, 0.194)
                    with at(p, c, (90 if k == 0 else 0) + float(rng.uniform(-7, 7)), roll=float(rng.uniform(-1.5, 1.5))):
                        g, r = float(rng.uniform(0.11, 0.128)) if k == 0 else float(rng.uniform(0.17, 0.205)), float(rng.uniform(0.0058, 0.0078))
                        p.box((-g, -r * 1.2, -r), (g, r * 1.2, r), "wood_raw", dim(pine, float(rng.uniform(0.75, 1.1))))
            for i, (y, z, r, yaw) in enumerate(((-0.052, 0.2475, 0.045, 3), (0.05, 0.2505, 0.048, -4), (0.0, 0.3265, 0.042, 9))):
                log(p, ((0.0, 0.022, -0.012)[i], y, z), r, (0.40, 0.335, 0.37)[i], yaw, i, ("bark_birch", "bark_maple", "bark_birch")[i], ((0.42, 0.40, 0.37, 0), (0.62, 0.52, 0.44, 0), (0.33, 0.31, 0.28, 0))[i])
        # The shelf
        with at(p, (0, 0, 1.185)):
            for s in (-1, 1):
                with at(p, (s * 0.53, -0.095, 0)):
                    candlestick(p, 0.165)
                    with at(p, (0, 0, 0.158)):
                        candle(a, "living", 0.2, 0.0105, srgb("#8ea4ba", "plastic"), lit=False)
            with at(p, (-0.02, -0.07, 0)):
                mantel_clock(p)
                a.sound("clock", (0, 0, 0.07))
            with at(p, (0.29, -0.088, 0), -7):
                framed(p, "snaps", "pier", 0.152, 0.19, "chrome", STEEL_C, 0.011, 0.012, stand=True)
            with at(p, (-0.30, -0.085, 0)):  # squared to the edge
                p.box((-0.058, -0.034, 0), (0.058, 0.034, 0.0205), "paper", ink("#8c2620"), skip="b")
                with flatly(p, 0, 0, 0.0208):
                    hang(p, "wares", "matches", 0.114, 0.0665, 0.0)
                for y, s in ((-0.0343, 1), (0.0343, -1)):
                    p.poly([(-0.055, y, 0.003), (0.055, y, 0.003), (0.055, y, 0.0175), (-0.055, y, 0.0175)][::s], "paper", ink("#2a2320"))


def log(p: Mesh, c: Sequence[float], r: float, long: float, yaw: float, seed: int, bark: str = "bark_birch", tint: Tint = PLAIN) -> None:
    """Sawn at both ends: rings, a dark heart. No two of a tree."""
    with at(p, c, yaw):
        n = 14
        t = np.arange(n) / n * 2 * math.pi
        k = r * (1 + 0.05 * np.sin(2 * t + seed) + 0.03 * np.sin(5 * t + seed * 2))
        ring = lambda x, q=1.0: np.c_[np.full(n, x), np.cos(t) * k * q, np.sin(t) * k * q]
        m = len(p.faces)
        xs = np.linspace(-long / 2, long / 2, 4)
        p.add(np.vstack([ring(x, 1 + 0.02 * math.sin(i * 2 + seed)) for i, x in enumerate(xs)]), [(j * n + i, j * n + n + i, j * n + n + (i + 1) % n, j * n + (i + 1) % n)[::-1] for j in range(3) for i in range(n)], bark, tint,
              np.vstack([np.c_[t * r, np.full(n, x + seed * 0.3)] for x in xs]), smooth=True)
        for s in (-1, 1):
            x = s * long / 2
            wood = dim((0.85, 0.66, 0.46, 0), (1.0, 0.72, 0.88)[seed % 3])
            rows = [ring(x, 1 + 0.02 * math.sin((0 if s < 0 else 3) * 2 + seed)), ring(x + s * 0.0004, 0.93), ring(x + s * 0.0006, 0.55), ring(x + s * 0.0006, 0.12)]
            loops(p, rows if s > 0 else [q[::-1] for q in rows], "wood_raw", [dim(wood, 0.4), wood, dim(wood, 0.86), dim(wood, 0.6)], cap=True)
        assert len(p.faces) > m


def candlestick(p: Mesh, h: float) -> None:
    p.lathe([(0.037, 0), (0.0385, 0.002), (0.0385, 0.007), (0.036, 0.0095), (0.009, 0.0125), (0.0062, 0.018), (0.0062, h - 0.03), (0.0085, h - 0.024), (0.0145, h - 0.02), (0.0145, h - 0.002), (0.0135, h), (0.0112, h), (0.0112, h - 0.008), (0.0005, h - 0.008)], "chrome", 16, tint=STEEL_C)


def mantel_clock(p: Mesh) -> None:
    """A block of teak with a steel dial let in. He winds it on Sundays. Eight minutes to twelve."""
    o = lambda g, y: np.c_[(q := oblong(-0.088 + g, 0.0 + g, 0.088 - g, 0.142 - g, 0.02 - g * 0.6, 4))[:, 0], np.full(len(q), y), q[:, 1]]
    loops(p, [o(0.004, 0.032), o(0, 0.028), o(0, -0.028), o(0.004, -0.032)], "oak", TEAK, cap=True, first=True)
    with at(p, (0, -0.0322, 0.071)):
        clock_face(p, 0.049, 11, 52, ("chrome", STEEL_C), "#c4c3bb", 0.006, 32)


def hung(p: Mesh, x0: float, x1: float, z0: float, z1: float, tint: Tint, *, y: float, folds: int, deep: float, seed: int, rings: float, lean: float = 0.0, sill: float | None = None) -> None:
    """One side of a pair, round in every fold: the room toward -y, its rod at y, by a ring to each fold. Gathered shallow under the rod, fuller further down; folds wander, two of them run together before the hem, none is like its neighbour.
    sill: the height of a stool 55 mm deep, over which it hangs clear of the wall. Laid out by a formula and not let fall, since cloth that falls in tight folds goes through itself."""
    rng = np.random.default_rng(seed)
    n, z = 18 * folds, z0 + (z1 - z0) * np.array([0.0, 0.028, 0.0295, 0.16, 0.34, 0.54, 0.72, 0.86, 0.95, 1.0])
    down = ((z1 - z) / (z1 - z0))[:, None]
    t = np.linspace(0, 1, n + 1)
    # Closer steps where it turns, longer ones on the flanks between two folds
    uneven = np.r_[0, np.cumsum(rng.uniform(0.62, 1.4, folds))]
    th = 2 * math.pi * np.interp(t, np.linspace(0, 1, folds + 1), np.arange(folds + 1))
    th = th + 0.22 * np.sin(2 * th)
    across = np.interp(t, np.linspace(0, 1, 6 * folds + 1), np.interp(np.linspace(0, folds, 6 * folds + 1), np.arange(folds + 1), uneven / uneven[-1]))
    across = np.convolve(np.pad(across, 6, mode="reflect", reflect_type="odd"), np.ones(13) / 13, "valid")
    big, late, wander = rng.uniform(0.72, 1.18, folds + 1), rng.uniform(0.35, 1.0, folds + 1), rng.normal(0, 0.24, folds + 1)
    ease = lambda q: np.interp(0.5 - 0.5 * np.cos(math.pi * ((t * folds) % 1)) + np.floor(np.minimum(t * folds, folds - 1e-9)), np.arange(folds + 1), q)
    fullness = 0.38 + 0.62 * np.clip(down * 2.2, 0, 1) ** 0.8 * (1 - 0.22 * np.outer(down, ease(late)))
    high = deep * ease(big) * fullness
    pitch = (x1 - x0) / folds
    x = x0 + (x1 - x0) * across + pitch * (0.13 * np.sin(2 * th) * fullness + down * ease(wander) * np.sin(math.pi * t)) + lean * down**2 + 0.004 * np.sin(down * 5 + 9 * t)
    out = -high * np.sin(th) + 0.10 * high * np.sin(3 * th + 0.4)
    room = np.clip(down * 3, 0, 1)
    line = y - (np.maximum(0.0, 0.066 + 1.18 * deep + y) if sill is not None else 0.0) * room
    c = np.stack([x, line + out, np.broadcast_to(z[:, None], x.shape)], -1)
    c[0, :, 2] += 0.0025 * np.sin(3 * t * folds + seed)
    way = np.cross(np.gradient(c, axis=1), np.gradient(c, axis=0))
    way /= np.linalg.norm(way, axis=-1, keepdims=True)
    rest = np.stack(np.broadcast_arrays(np.cumsum(np.r_[0, np.hypot(np.diff(c[4, :, 0]), np.diff(c[4, :, 1]))])[None], z[:, None]), -1)
    shade = np.tile(np.asarray(tint, float), (len(z), n + 1, 1)) * np.array([0.93, 0.93, 0.93, *[1.0] * 7])[:, None, None]
    shade[1:3] *= 0.8  # the hem's seam
    m = n + 1
    f = [(j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i) for j in range(len(z) - 1) for i in range(n)]
    p.add(c.reshape(-1, 3), f, "curtain", shade.reshape(-1, 4), rest.reshape(-1, 2), True)
    b = c - way * 0.0022
    p.add(b.reshape(-1, 3), [q[::-1] for q in f], "curtain", shade.reshape(-1, 4) * 0.96, rest.reshape(-1, 2), True)
    for i, s in ((0, 1), (n, -1)):  # its two edges, and below
        v = np.vstack([c[:, i], b[:, i]])
        k = len(z)
        p.add(v, [(j, j + 1, k + j + 1, k + j)[::s] for j in range(k - 1)], "curtain", tint)
    p.add(np.vstack([c[0], b[0]]), [(i, m + i, m + i + 1, i + 1) for i in range(n)], "curtain", tint)
    r = rings + 0.0055
    for q in range(folds):
        i = int(np.argmin(np.abs(th - (2 * q + 0.5) * math.pi)))
        a, u = c[-1, i], np.linspace(0, 2 * math.pi, 15)
        p.tube(np.c_[a[0] + 0.003 * np.sin(u), y + r * np.sin(u), z1 + 0.012 + r - r * np.cos(u)], 0.0017, "chrome", 6, STEEL_C, caps=False)
        p.tube([(a[0], a[1] + 0.001, z1 - 0.012), (a[0], (a[1] + y) / 2, z1 + 0.002), (a[0], y, z1 + 0.012)], 0.0013, "chrome", 5, STEEL_C, caps=False)


def window(a: Asset) -> None:
    """Curtains, pushed aside no further than one needs to see the walk; on the sill the glass balls she liked."""
    p = a.near
    dye = srgb("#8d99a6", "curtain")
    with on(p, "S", 2.65, Y0):
        first = len(p.faces)
        pole(p, -1.06, 1.06, 2.225, r=0.0095)
        hung(p, 0.50, 1.0, 0.285, 2.198, dye, folds=4, deep=0.026, seed=4, rings=0.0095, y=-0.082, sill=0.70)
        hung(p, -1.0, -0.715, 0.285, 2.198, dye, folds=3, deep=0.024, seed=9, rings=0.0095, y=-0.082, lean=-0.01, sill=0.70)
        for i in range(first, len(p.faces)):  # gcloth has everything in brass
            if p.mats[i] == "chrome":
                p.tints[i] = np.tile(np.asarray(STEEL_C, float), (len(p.tints[i]), 1))
    with at(p, (2.80, 0.148, 0.7032)):
        glass_bowl(p)


def glass_bowl(p: Mesh) -> None:
    prof = [(0.03, 0.0), (0.034, 0.002), (0.05, 0.012), (0.07, 0.04), (0.079, 0.075), (0.0785, 0.077), (0.0765, 0.075), (0.0675, 0.042), (0.047, 0.0155), (0.0005, 0.01)]
    if not p.clear(prof, 22):
        p.lathe(prof, "ice", 22)
    p.lathe([(0.0776, 0.0752), (0.0794, 0.0764), (0.0776, 0.0776)], "chrome", 22, tint=(0.6, 0.63, 0.68, 0))
    hues = ("#3f6cc4", "#5b92dc", "#345cb0", "#7ab0e8", "#4a7ed0", "#5688d4", "#8cbcec", "#3c66bc")
    spots = [(0.040 * math.cos(q), 0.040 * math.sin(q), 0.043) for q in (0.3, 1.58, 2.83, 4.05, 5.32)] + [(0.022, 0.018, 0.0835), (-0.026, 0.006, 0.0845), (0.006, -0.029, 0.083)]
    for i, (c, hue) in enumerate(zip(spots, hues, strict=True)):
        r = 0.0235 + 0.0012 * math.sin(i * 2.3)
        ball(p, c, r, "chrome", srgb(hue, "chrome"), 13, 7)
        w = np.array([math.sin(i * 2.1) * 0.7, math.cos(i * 1.7) * 0.7, 0.9 if i > 4 else 0.35])
        w /= np.linalg.norm(w)
        e = np.array(c) + w * (r - 0.001)
        p.tube([e, e + w * 0.005], 0.0048, "chrome", 8, STEEL_C)
        s = np.cross(w, (0.3, 0.9, 0.1))
        s /= np.linalg.norm(s)
        p.tube([e + w * 0.004 + s * 0.002, e + w * 0.011 + s * 0.003, e + w * 0.011 - s * 0.003, e + w * 0.004 - s * 0.002], 0.0006, "chrome", 3, STEEL_C, caps=False)


def living(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    his_place(a)
    her_place(a)
    hifi(a)
    sofa(a)
    hearth(a)
    window(a)
    with on(p, "E", X1, 2.55, 1.52):
        framed(p, "prints", "surf", 0.76, 0.52, "chrome", STEEL_C, 0.014, 0.07, board=srgb("#d9d8d2", "trim"))
    woven(p, first)


# --- Two places, one plate
TOP = 0.74
TABLE = (4.222, 5.445)


def dining_chair(p: Mesh) -> None:
    """Of the same workshop: four turned legs, a dished seat in grey blue wool, a back bent to a shoulder. One sits facing -y."""
    for s in (-1, 1):
        p.tube([(s * 0.212, -0.212, 0), (s * 0.211, -0.211, 0.006), (s * 0.19, -0.188, 0.32), (s * 0.186, -0.184, 0.43)], [0.0095, 0.0112, 0.0165, 0.0155], "oak", 10, TEAK)
        p.tube([(s * 0.205, 0.235, 0), (s * 0.2045, 0.234, 0.006), (s * 0.19, 0.195, 0.33), (s * 0.19, 0.195, 0.46), (s * 0.198, 0.222, 0.62), (s * 0.203, 0.247, 0.755)], [0.0095, 0.0112, 0.0165, 0.0165, 0.0135, 0.0105], "oak", 10, TEAK)
        limb(p, [(s * 0.188, -0.184, 0.4), (s * 0.19, 0.195, 0.4)], [(0.022, 0.0095)] * 2, (0, 0, 1), sides=8)
    for y in (-0.184, 0.195):
        limb(p, [(-0.188, y, 0.4), (0.188, y, 0.4)], [(0.022, 0.0095)] * 2, (0, 0, 1), sides=8)
    since = len(p.verts)
    puff(p, (-0.216, -0.222, 0.423), (0.216, 0.182, 0.468), 0.021, "cloth_plain", srgb("#5b6b7d", "cloth_plain"), 0.004, 5, shade=0.25, skip="b")
    warp(p, since, lambda v: v - np.c_[0 * v[:, 0], 0 * v[:, 0], (v[:, 2] > 0.455) * 0.013 * np.exp(-(v[:, 0] ** 2 / 0.02 + v[:, 1] ** 2 / 0.02))])
    k = np.linspace(-1, 1, 11)
    limb(p, np.c_[k * 0.232, 0.292 - 0.062 * k**2, 0.735 + 0.004 * k**2], [(0.05 - 0.024 * abs(q) ** 2.2, 0.0085) for q in k], (0, 0.12, 1), sides=12)


def table(p: Mesh) -> None:
    """Teak, its edge rolled; where two people had their elbows the oil is worn."""
    w, d = 0.362, 0.525
    o = lambda g, z: raise_(oblong(-w + g, -d + g, w - g, d - g, 0.04 - g * 0.5, 4), z)
    loops(p, [o(0.02, TOP - 0.024), o(0.004, TOP - 0.019), o(0.0, TOP - 0.011), o(0.0025, TOP - 0.003), o(0.009, TOP)], "oak", TEAK, cap=True, first=True)
    for sx in (-1, 1):
        for sy in (-1, 1):
            leg(p, (sx * 0.318, sy * 0.48, 0), (sx * 0.302, sy * 0.462, TOP - 0.02), 0.0125, 0.021, 12)
        limb(p, [(sx * 0.302, -0.46, TOP - 0.055), (sx * 0.302, 0.46, TOP - 0.055)], [(0.031, 0.009)] * 2, (0, 0, 1), sides=8, e=5)
    for sy in (-1, 1):
        limb(p, [(-0.3, sy * 0.462, TOP - 0.055), (0.3, sy * 0.462, TOP - 0.055)], [(0.031, 0.009)] * 2, (0, 0, 1), sides=8, e=5)


def runner(p: Mesh) -> None:
    """Linen with a blue border that she wove; it hangs a hand over both ends. Its middle at the origin, on the table's top."""
    linen, blue = srgb("#c4bfb2", "cloth_plain"), srgb("#3f5f88", "cloth_plain")
    xs = np.array([-0.165, -0.151, -0.129, -0.121, -0.115, 0.0, 0.115, 0.121, 0.129, 0.151, 0.165])
    half = [(0.0, 0.0022), (0.26, 0.0022), (0.508, 0.0022), (0.522, 0.0005), (0.5282, -0.006), (0.5295, -0.014), (0.531, -0.07), (0.533, -0.112), (0.5335, -0.126), (0.5345, -0.14)]
    line = np.array([(-y, z) for y, z in half[:0:-1]] + half)
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    n, m = len(xs), len(line)
    hang_ = np.clip(-line[:, 1] / 0.14, 0, 1)[:, None]
    x = np.stack([np.broadcast_to(xs, (m, n)) * (1 - 0.015 * hang_), line[:, :1] + np.sign(line[:, :1]) * hang_ * 0.006 * (1 + np.sin(xs * 38 + line[:, :1] * 3)), line[:, 1:] + 0.0 * xs], -1)
    rest = np.stack(np.meshgrid(xs, run), -1)
    hue = lambda i, j: blue if i in (1, 3, 6, 8) or j in (1, m - 3) else linen
    draped(p, x, rest, "cloth_plain", hue)
    for e in (slice(0, 7), slice(m - 7, m)):  # its other side, where it hangs
        draped(p, (x[e] * (1, 1, 1) - (0, 0.0018 * np.sign(line[e.start if e.start else 0, 0]), 0))[:, ::-1], rest[e][:, ::-1], "cloth_plain", dim(linen, 0.8))


def stoneware(p: Mesh, r: float = 0.132) -> None:
    """A dinner plate, heavy, off-white, a blue band thrown on the wheel."""
    p.lathe([(r * 0.58, 0), (r * 0.6, 0.003), (r * 0.97, 0.0165), (r, 0.0185), (r * 0.99, 0.0205)], "enamel", 32, tint=WHITE)
    p.lathe([(r * 0.99, 0.0205), (r * 0.955, 0.0195)], "glaze", 32, tint=srgb("#5a4a3a", "glaze"))
    p.lathe([(r * 0.955, 0.0195), (r * 0.87, 0.0165)], "glaze", 32, tint=BAND)
    p.lathe([(r * 0.87, 0.0165), (r * 0.7, 0.0085), (r * 0.6, 0.0068), (0.0005, 0.0066)], "enamel", 32, tint=WHITE)


def water(p: Mesh, full: float, r: float = 0.034, h: float = 0.112) -> None:
    """A plain glass, thick at its foot. full: how high the water stands."""
    prof = [(r * 0.8, 0.0), (r * 0.84, 0.0015), (r, h - 0.0012), (r * 0.985, h), (r * 0.962, h - 0.0012), (r * 0.8, 0.009), (0.0005, 0.0085)]
    if not p.clear(prof, 24):
        p.lathe(prof, "ice", 24)
    p.lathe([(r * 0.988, h - 0.0008), (r * 0.982, h + 0.0004), (r * 0.972, h - 0.0004)], "chrome", 24, tint=(0.75, 0.77, 0.8, 0))
    z = 0.009 + (h - 0.012) * full
    q = r * (0.8 + 0.162 * z / h) - 0.0002
    t = np.arange(24) / 24 * 2 * math.pi
    p.clear(points=[(q * math.cos(k), q * math.sin(k), z) for k in t])
    p.lathe([(q, z - 0.0004), (q + 0.0003, z + 0.0012), (q - 0.0012, z + 0.0002)], "chrome", 24, tint=(0.62, 0.65, 0.7, 0))


def napkin(p: Mesh, ringed: bool) -> None:
    """Linen, and a ring of steel with two letters nobody can read. ringed: rolled and put through it."""
    linen, blue = srgb("#bdb9ae", "cloth_plain"), srgb("#3f5f88", "cloth_plain")
    if ringed:
        ys = np.array([-0.092, -0.09, -0.06, -0.022, -0.011, 0.011, 0.022, 0.06, 0.09, 0.092])
        half = [(0.02, 0.004), (0.0265, 0.0095), (0.0255, 0.0115), (0.0205, 0.0145), (0.0172, 0.0162), (0.0172, 0.0162), (0.0205, 0.0145), (0.026, 0.0115), (0.0275, 0.0095), (0.021, 0.004)]
        limb(p, np.c_[0 * ys, ys, [0.0105, 0.0105, 0.0122, 0.0155, 0.0172, 0.0172, 0.0155, 0.0122, 0.0105, 0.0105]], half, (1, 0, 0), "cloth_plain", linen, 16, 2.2)
        for q, dye in ((0.0045, dim(linen, 0.7)), (0.0105, blue)):  # the edge it was rolled to
            for g in (-1, 1):
                p.tube([(q * 1.5, g * 0.0885, 0.0205), (q * 1.4, g * 0.06, 0.0235), (q, g * 0.022, 0.0302), (q, g * 0.0125, 0.0328)], 0.0011, "cloth_plain", 4, dye, caps=False)
        with at(p, (0, 0, 0.0172), pitch=90):
            napkin_ring(p)
        return
    n = 10  # unfolded, used, laid down again
    u, v = np.meshgrid(np.linspace(-1, 1, n + 1), np.linspace(-1, 1, n + 1))
    lift = 0.0065 * (1 + np.sin(u * 3.1 + v * 2 + 1)) * np.clip(1.15 - np.maximum(np.abs(u), np.abs(v)) ** 4, 0, 1) + 0.006 * np.exp(-(((u - 0.2 * v) / 0.16) ** 2)) + 0.0032
    x = np.stack([0.062 * u + 0.006 * np.sin(v * 3), 0.085 * v + 0.004 * np.sin(u * 4), lift], -1)
    draped(p, x, np.stack([u * 0.07, v * 0.09], -1), "cloth_plain", lambda i, j: blue if i == 1 else linen)
    rim = np.vstack([x[0], x[1:, -1], x[-1, -2::-1], x[-2:0:-1, 0]])
    m = len(rim)
    p.add(np.vstack([rim * (1, 1, 0) + (0, 0, 0.0003), rim]), [(i, (i + 1) % m, m + (i + 1) % m, m + i) for i in range(m)], "cloth_plain", dim(linen, 0.8), smooth=True)
    with at(p, (0.012, 0.128, 0.0202), 62, pitch=90):
        napkin_ring(p)


def napkin_ring(p: Mesh) -> None:
    turned(p, [(0.0178, -0.0105), (0.0192, -0.011), (0.02, -0.009), (0.0198, 0.0), (0.02, 0.009), (0.0192, 0.011), (0.0178, 0.0105), (0.0175, 0.0), (0.0178, -0.0105)], "chrome", 28, tint=STEEL_C)
    for i, (a, b, c, d) in enumerate(((-0.006, -0.004, -0.0045, 0.0045), (-0.0045, 0.0045, -0.0025, -0.004), (0.0015, -0.004, 0.0015, 0.0045), (0.0015, 0.0045, 0.0052, 0.002), (0.0052, 0.002, 0.0015, 0.0), (-0.0055, 0.0, -0.0032, 0.0002))):
        q = [(0.02015 * math.sin(k / 0.02), 0.02015 * math.cos(k / 0.02), z) for k, z in ((a, b), (c, d))]
        p.tube(q, 0.00035, "metal", 3, (0.12, 0.12, 0.13, 0), caps=False)
        assert i < 9


def dish(p: Mesh) -> None:
    """For two, half of it left, under a lid of glass."""
    r = 0.098
    p.lathe([(0.088, 0), (0.09, 0.002), (0.09, 0.008), (0.087, 0.01), (0.0005, 0.01)], "oak", 28, tint=dim(TEAK, 0.85))
    with at(p, (0, 0, 0.0102)):
        turned(p, [(r * 0.8, 0), (r * 0.88, 0.004), (r, 0.022), (r * 1.01, 0.04)], "enamel", 32, tint=WHITE)
        turned(p, [(r * 1.01, 0.04), (r * 1.01, 0.05)], "glaze", 32, tint=BAND)
        turned(p, [(r * 1.01, 0.05), (r * 1.02, 0.058), (r * 1.0, 0.0605), (r * 0.965, 0.058), (r * 0.95, 0.03), (r * 0.8, 0.008), (0.0005, 0.007)], "enamel", 32, tint=WHITE)
        for g in (-1, 1):
            p.tube(bend([(g * r * 0.98, -0.03, 0.049), (g * r * 1.2, -0.024, 0.052), (g * r * 1.27, 0.0, 0.053), (g * r * 1.2, 0.024, 0.052), (g * r * 0.98, 0.03, 0.049)], 2), 0.0062, "enamel", 7, WHITE, caps=False)
        gravy = srgb("#5c3418", "glaze")
        n = 26
        t = np.arange(n) / n * 2 * math.pi
        ring = lambda k, z: np.c_[r * k * np.cos(t), r * k * np.sin(t), z + 0.0018 * np.sin(3 * t + 1) * k]
        loops(p, [ring(0.93, 0.0295), ring(0.55, 0.031), ring(0.0, 0.03)], "glaze", [dim(gravy, 0.8), gravy, dim(gravy, 1.1)])
        for i in range(13):
            q, k = i * 2.4, r * 0.8 * math.sqrt((i + 0.5) / 13)
            hue = ("#8c5a30", "#b8702c", "#8c5a30", "#c0a468", "#7a4a28")[i % 5]
            with at(p, (k * math.cos(q), k * math.sin(q), 0.0315), 40 * i, scale=(1, 0.8, 0.7)):
                ball(p, (0, 0, 0), 0.0125 + 0.003 * math.sin(i), "glaze", srgb(hue, "glaze"), 7, 4)
        dome = [(r * 0.955, 0.0592), (r * 0.93, 0.066), (r * 0.72, 0.083), (r * 0.4, 0.093), (0.011, 0.096)]
        p.clear(dome, 28)
        p.lathe([(r * 0.99, 0.0604), (r * 0.985, 0.063), (r * 0.945, 0.0632), (r * 0.94, 0.0606)], "chrome", 32, tint=STEEL_C)
        p.lathe([(0.0125, 0.095), (0.0125, 0.097), (0.006, 0.099), (0.006, 0.106), (0.0145, 0.111), (0.0145, 0.117), (0.0115, 0.1195), (0.0005, 0.1195)], "chrome", 16, tint=STEEL_C)


def cutlery(p: Mesh, kind: str, long: float) -> None:
    """Of one piece of steel, brushed, straight: along y, its business end toward +y; middle at the origin, on z 0."""
    s = {"knife": [(-1, 0.0044), (-0.97, 0.0062), (-0.5, 0.0060), (0.02, 0.0052), (0.1, 0.0062), (0.5, 0.0092), (0.85, 0.0088), (0.97, 0.004), (1, 0.0006)],
         "fork": [(-1, 0.0044), (-0.97, 0.0062), (-0.5, 0.0056), (0.1, 0.0036), (0.36, 0.0034), (0.46, 0.0068), (0.55, 0.0105), (0.62, 0.0112)],
         "spoon": [(-1, 0.0044), (-0.97, 0.0062), (-0.5, 0.0056), (0.1, 0.0036), (0.36, 0.0034), (0.46, 0.0085), (0.58, 0.0165), (0.72, 0.0195), (0.86, 0.0165), (0.96, 0.0085), (1, 0.001)]}[kind]
    y, half = np.array(s).T
    y = y * long / 2
    t = np.where(half > 0, 0.0011, 0)
    rise = {"knife": 0.0004 + 0 * y, "fork": 0.0004 + 0.0055 * np.exp(-(((y / long * 2 - 0.3) / 0.28) ** 2)), "spoon": 0.0004 + 0.0055 * np.exp(-(((y / long * 2 - 0.3) / 0.22) ** 2))}[kind]
    bowl = np.where((y > 0.4 * long / 2) & (kind == "spoon"), 0.0045 * np.clip(half / 0.0195, 0, 1), 0)
    n = len(y)
    rows = [np.c_[-half, y, rise + bowl], np.c_[-half * 0.75, y, rise + 2 * t + bowl * 0.6], np.c_[half * 0, y, rise + 2 * t], np.c_[half * 0.75, y, rise + 2 * t + bowl * 0.6], np.c_[half, y, rise + bowl]]
    p.add(np.vstack(rows), [(j * n + i, (j + 1) * n + i, (j + 1) * n + i + 1, j * n + i + 1) for j in range(4) for i in range(n - 1)], "chrome", STEEL_C, smooth=True)
    if kind == "fork":
        y0, y1 = 0.61 * long / 2, long / 2
        for i in range(4):
            x = -0.0091 + 0.00607 * i
            v = np.array([(x + g * w, q, z) for q, z, w in ((y0, 0.0026, 0.0019), (y0 + (y1 - y0) * 0.5, 0.0024, 0.0015), (y1 - 0.003, 0.0046, 0.0012), (y1, 0.0056, 0.0003)) for g in (-1, 1)])
            p.add(v, [(2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2) for k in range(3)], "chrome", STEEL_C, smooth=True)


def star(p: Mesh) -> None:
    """Blue foil, folded and cut by a child, on a thread from the top of the window; one of its tips has bent."""
    n = 16
    t = np.arange(n) / n * 2 * math.pi + math.pi / 2
    r = np.where(np.arange(n) % 2, 0.036, 0.088)
    r[6] = 0.081
    o = np.c_[r * np.cos(t), 0.0015 * np.sin(t * 5), r * np.sin(t)]
    o[6, 1] = -0.014
    foil = srgb("#2b55a4", "chrome")
    for g in (-1, 1):
        v = np.vstack([o, (0, g * 0.0125, 0)])
        for i in range(n):  # each fold is a facet
            p.add(v[[i, (i + 1) % n, n]], [(0, 1, 2) if g < 0 else (1, 0, 2)], "chrome", dim(foil, (1.0, 0.8)[i % 2] * (1 + 0.06 * math.sin(i * 2.3))))


def dining(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    x, y = TABLE
    with at(p, (x, y, 0)):
        table(p)
        a.solid_box(-0.35, -0.51, 0.36, 0.51, TOP)
        with at(p, (0, 0, TOP)):
            runner(p)
            with at(p, (0, -0.352, 0.0026)):  # his: he has eaten
                stoneware(p)
                with at(p, (0, 0, 0.0069)):
                    gravy = srgb("#6a3c1c", "glaze")
                    for k, (u, w, r_, sq) in enumerate(((0.02, 0.03, 0.024, 0.5), (-0.03, 0.012, 0.016, 0.7), (0.036, -0.012, 0.009, 1.2))):
                        p.poly([(q, e, 0.0003 + 0.0001 * k) for q, e in blob(u, w, r_, k + 2, 12, sq)], "glaze", dim(gravy, 1 + 0.15 * k))
                    for i in range(6):
                        ball(p, (0.05 * math.cos(i * 2.2) - 0.012, 0.022 + 0.03 * math.sin(i * 2.2), 0.001), 0.0014 + 0.0005 * (i % 3), "trim", srgb("#a8804c", "trim"), 5, 3)
                with at(p, (-0.012, -0.052, 0.0142), 3, pitch=-4.2):
                    cutlery(p, "fork", 0.19)
                with at(p, (0.012, -0.055, 0.0142), 3, pitch=-4.2):
                    cutlery(p, "knife", 0.208)
            with at(p, (0.135, -0.205, 0.0005)):
                water(p, 0.12)
            with at(p, (-0.222, -0.36, 0.0003), 4):
                napkin(p, False)
            with at(p, (0, 0.352, 0.0026), 180):  # hers: laid as every evening, a little askew
                for kind, u, yaw, long in (("fork", -0.135, 2, 0.19), ("knife", 0.132, -3, 0.208), ("spoon", 0.166, 1, 0.19)):
                    with at(p, (u, 0.004 * math.sin(u * 50), 0.0 if abs(u) < 0.16 else -0.0018), yaw):
                        cutlery(p, kind, long)
                since = len(p.verts)
                with at(p, (-0.205, -0.012, -0.0024), 9):
                    napkin(p, True)
                answering(a, "napkin", since, "goes", "back", 0.0003)
                since = len(p.verts)
                with at(p, (-0.004, 0.012, 0.0006), -13):
                    napkin(p, False)
                answering(a, "napkin_used", since, "comes", "back", 0.0003)
                with at(p, (0.142, 0.156, -0.0002)):
                    water(p, 0.93)
            with at(p, (-0.075, 0.018, 0.0024)):
                candlestick(p, 0.085)
                with at(p, (0, 0, 0.078)):
                    candle(a, "kitchen", 0.074, 0.0108, srgb("#c9cdd4", "plastic"), 0.022)
            with at(p, (0.152, 0.02, 0.0003), 12):
                dish(p)
    with at(p, (x - 0.03, 4.695, 0), 180 + 17):  # pushed back a hand, and turned
        dining_chair(p)
        a.solid_box(-0.19, -0.18, 0.19, 0.2, 0.75)
    since = len(p.verts)
    with at(p, (x - 0.004, 6.25, 0.004), -1.5):
        dining_chair(p)
        a.solid_box(-0.19, -0.18, 0.19, 0.2, 0.75)
    # Pushed back a hand and turned, as his is: on a hinge a long way off, a turn is a push
    answering(a, "her_chair", since, "swings", "back", 0.0006, hinge=(x + 0.95, 6.1), turn=-11, takes=0.05)
    with on(p, "E", X1, 5.12, 1.62), at(p, (0, 0.038, 0)):
        p.tube([(0, 0, 0.087), (0.0006, 0, 0.25), (0, 0, 0.38)], 0.0005, "cloth_plain", 3, srgb("#b8b4a8", "cloth_plain"), caps=False)
        with at(p, (0, 0, 0), 7, roll=4):
            star(p)
    woven(p, first)


# --- The kitchen, washed up
def saucepan(p: Mesh, r: float, h: float, lid: bool = False, way: float = 0.0, over: bool = False) -> None:
    """Steel with a thick base, a handle of black bakelite. over: upside down."""
    steel = srgb("#b9b8b2", "chrome")
    with at(p, (0, 0, h if over else 0), way, pitch=180 if over else 0):
        p.lathe([(0.0005, 0), (r * 0.9, 0), (r * 0.95, 0.002), (r * 0.95, 0.007), (r * 0.985, 0.0085), (r, 0.013), (r, h - 0.003), (r * 1.03, h - 0.001), (r * 1.03, h + 0.0005), (r * 0.985, h - 0.001), (r * 0.98, 0.012), (r * 0.9, 0.0085), (0.0005, 0.008)], "chrome", 20, tint=steel)
        p.tube([(r * 0.99, 0, h * 0.74), (r + 0.03, 0, h * 0.8)], [0.0075, 0.006], "chrome", 8, steel)
        limb(p, [(r + 0.022, 0, h * 0.79), (r + 0.03, 0, h * 0.8), (r + 0.075, 0, h * 0.86), (r + 0.135, 0, h * 0.9), (r + 0.15, 0, h * 0.9)], [(0.0075, 0.006), (0.0095, 0.0075), (0.0105, 0.0075), (0.0115, 0.008), (0.006, 0.004)], (0, 1, 0), "plastic", BLACK, 10)
    if lid:
        with at(p, (0, 0, h)):
            pan_lid(p, r)


def pan_lid(p: Mesh, r: float) -> None:
    steel = srgb("#b9b8b2", "chrome")
    p.lathe([(r * 0.95, -0.005), (r * 0.96, 0.0012), (r * 1.05, 0.0012), (r * 1.055, 0.003), (r * 0.98, 0.0045), (r * 0.8, 0.012), (r * 0.4, 0.0175), (0.011, 0.019)], "chrome", 20, tint=steel)
    p.lathe([(0.0115, 0.0185), (0.007, 0.021), (0.0065, 0.027), (0.0155, 0.032), (0.0165, 0.038), (0.0125, 0.0415), (0.0005, 0.042)], "plastic", 16, tint=BLACK)


def draining(p: Mesh) -> None:
    """One pan, one lid, one spoon, on a rack of steel wire: what one person needs."""
    w, d = 0.185, 0.14
    tray = lambda g, z: raise_(oblong(-w - 0.012 + g, -d - 0.012 + g, w + 0.012 - g, d + 0.012 - g, 0.02 - g * 0.4, 3), z)
    loops(p, [tray(0.004, 0.0006), tray(0, 0.009), tray(0.002, 0.0105), tray(0.005, 0.0095), tray(0.01, 0.0025)], "chrome", srgb("#a3a29c", "chrome"), cap=True)
    wire = lambda q, r=0.0017: p.tube(q, r, "chrome", 5, STEEL_C, caps=False)
    for z, g in ((0.034, 0.0), (0.082, 0.007)):
        q = raise_(oblong(-w - g + 0.006, -d - g + 0.006, w + g - 0.006, d + g - 0.006, 0.02, 2), z)
        p.tube(np.vstack([q, q[:1]]), 0.0026, "chrome", 6, STEEL_C, caps=False)
    for sx in (-1, 1):
        for sy in (-1, 1):
            p.tube([(sx * (w - 0.014), sy * (d - 0.006), 0.0025), (sx * (w - 0.008), sy * (d - 0.006), 0.034), (sx * (w - 0.004), sy * (d + 0.0), 0.082)], 0.0026, "chrome", 6, STEEL_C, caps=False)
    for i in range(12):
        x = -w + 0.026 + (2 * w - 0.052) * i / 11
        wire([(x, -d + 0.006, 0.034), (x, d - 0.006, 0.034)])
        if i < 5:  # where plates would stand
            wire(bend([(x, 0.0, 0.034), (x, 0.012, 0.085), (x, 0.03, 0.1), (x, 0.048, 0.085), (x, 0.06, 0.034)], 2))
    with at(p, (0.082, -0.022, 0.0362), 0):
        saucepan(p, 0.082, 0.084, way=68, over=True)
    with at(p, (-0.103, 0.03, 0.125), 0, roll=-81), at(p, (0, 0, -0.004)):  # the lid between two of its wires
        pan_lid(p, 0.084)
    beech: Tint = (0.55, 0.52, 0.48, 0)
    with at(p, (-0.02, -0.106, 0.0402), 2):
        limb(p, [(-0.15, 0, 0), (-0.147, 0, 0), (0.03, 0, 0.0), (0.075, 0, 0.0), (0.1, 0, 0.001), (0.128, 0, 0.002), (0.143, 0, 0.003)], [(0.003, 0.003), (0.0048, 0.0042), (0.0042, 0.004), (0.0075, 0.0042), (0.0185, 0.0042), (0.0175, 0.0038), (0.005, 0.002)], (0, 1, 0), "oak", beech, 10, 2.2)


def mug(p: Mesh, dye: str, mark_: str) -> None:
    """Stoneware, hung by its handle from a hook at the origin. mark_: chip, or dust."""
    r, h, t = 0.041, 0.088, srgb(dye, "glaze")
    with at(p, roll=-97), at(p, (-r - 0.0235, 0, -h * 0.5)):
        p.lathe([(0.0005, 0.0012), (r * 0.76, 0.001), (r * 0.8, 0), (r * 0.94, 0.005), (r, 0.018), (r, h - 0.003), (r * 0.975, h), (r * 0.94, h - 0.003)], "glaze", 18, tint=t)
        inner = srgb("#8f8c84", "carpet") if mark_ == "dust" else dim(WHITE, 0.9)
        p.lathe([(r * 0.94, h - 0.003), (r * 0.93, h * 0.55), (r * 0.9, 0.012), (r * 0.7, 0.007), (0.0005, 0.007)], "enamel" if mark_ != "dust" else "carpet", 18, tint=inner)
        q = np.linspace(-1.35, 1.35, 8)
        p.tube(np.c_[r - 0.005 + 0.031 * np.cos(q) ** 0.75, q * 0, h * 0.5 + 0.029 * np.sin(q)], [0.0078, 0.0062, 0.0056, 0.0054, 0.0054, 0.0056, 0.0062, 0.0078], "glaze", 8, t, caps=False)
        if mark_ == "chip":
            for k, z in ((0, 0.0004), (1, 0.0007)):
                c = [(r * 0.957 * math.cos(2.9 + e) + (0.0008 - 0.0004 * k) * math.cos(2.9), r * 0.957 * math.sin(2.9 + e), h - 0.0012 + z + 0.001 * math.sin(e * 40)) for e in (-0.14, -0.05, 0.06, 0.15)]
                p.tube(c, [0.0004, 0.0016 - 0.0004 * k, 0.0018 - 0.0004 * k, 0.0004], "concrete", 5, (0.6, 0.52, 0.4, 0), caps=False)
    p.tube(bend([(0, 0, 0.036), (0, 0, 0.02), (0.0, -0.006, 0.006), (0, 0.0, -0.0025), (0, 0.0095, 0.002), (0, 0.0115, 0.01)], 2), 0.0018, "chrome", 6, STEEL_C)


def at_the_sink(p: Mesh) -> None:
    with on(p, "N", 0, Y1):
        with at(p, (2.80, -0.315, 0.9002)):
            draining(p)
        with at(p, (2.475, -0.088, 0.9002)):  # a jar, the brush upright in it
            p.clear([(0.031, 0), (0.033, 0.002), (0.033, 0.085), (0.031, 0.0865), (0.0305, 0.085), (0.0305, 0.004), (0.0005, 0.004)], 20)
            p.lathe([(0.0332, 0.0835), (0.0336, 0.085), (0.0326, 0.0868), (0.031, 0.0855)], "chrome", 20, tint=(0.7, 0.72, 0.74, 0))
            p.lathe([(0.0335, 0.0004), (0.0335, 0.003), (0.032, 0.0035)], "chrome", 20, tint=(0.6, 0.62, 0.64, 0))
            with at(p, (0.012, -0.004, 0.0052), 25, roll=-9.5):
                limb(p, [(0, 0, 0), (0, 0, 0.004), (0, 0, 0.06), (0, 0, 0.15), (0, 0, 0.175)], [(0.004, 0.003), (0.0055, 0.0045), (0.007, 0.0055), (0.0055, 0.0045), (0.0085, 0.007)], (1, 0, 0), "oak", (0.6, 0.56, 0.5, 0), 10)
                p.lathe([(0.0085, 0.172), (0.0245, 0.176), (0.026, 0.183), (0.024, 0.19)], "oak", 18, tint=(0.6, 0.56, 0.5, 0))
                p.lathe([(0.022, 0.19), (0.027, 0.2), (0.0275, 0.213), (0.021, 0.2175), (0.0005, 0.2165)], "wool", 18, tint=srgb("#c3bda8", "wool"))
        with at(p, (2.0, -0.182, 1.0716)):  # a cloth, folded in three, over the tap
            path = [(-0.0185, 0, -0.128), (-0.018, 0, -0.1265), (-0.0165, 0, -0.06), (-0.0148, 0, -0.012), (-0.0115, 0, 0.0055), (0.0, 0, 0.0145), (0.0115, 0, 0.0055), (0.0148, 0, -0.012), (0.017, 0, -0.06), (0.0195, 0, -0.1465), (0.02, 0, -0.148)]
            for y, wide, thick, dye in ((0.0, 0.046, 0.0045, "#c3bfb4"), (0.031, 0.0035, 0.0049, "#3f5f88"), (-0.031, 0.0035, 0.0049, "#3f5f88")):
                limb(p, np.array(path) + (0, y, 0), [(wide * (0.97 if k in (0, 10) else 1), thick * (0.5 if k in (0, 10) else 1)) for k in range(11)], (0, 1, 0), "cloth_plain", srgb(dye, "cloth_plain"), 8, 5)
        for x, dye, what, yaw in ((1.02, "#5d6f80", "chip", 38), (1.155, "#8fa3b8", "dust", 31)):
            with at(p, (x, -0.155, 1.3645), yaw):
                mug(p, dye, what)
        with at(p, (1.13, -0.315, 0.9002)):
            neighbours_tin(p)


def neighbours_tin(p: Mesh) -> None:
    """Biscuits from next door, in blue. The ribbon is undone, the lid is on again; none is missing."""
    r, h = 0.112, 0.072
    paint, gilt = srgb("#4c78b4"), srgb("#a3905c", "chrome")
    p.lathe([(r * 0.97, 0.001), (r, 0.004), (r, h - 0.017)], "paint", 36, tint=paint)
    for z in (0.012, 0.047):
        p.lathe([(r + 0.0003, z), (r + 0.0012, z + 0.001), (r + 0.0003, z + 0.002)], "chrome", 36, tint=gilt)
    p.lathe([(r + 0.0006, h - 0.0205), (r + 0.0026, h - 0.0195), (r + 0.0026, h - 0.004), (r + 0.001, h - 0.001), (r * 0.955, h), (r * 0.93, h - 0.0016)], "paint", 36, tint=dim(paint, 1.25))
    lid(p, "wares", "cookie_tin", r * 0.931, h - 0.0016, 36)
    way = bend([(-0.03, -0.195, 0.0015), (-0.09, -0.165, 0.0015), (-0.165, -0.175, 0.004), (-0.185, -0.125, 0.0065), (-0.14, -0.085, 0.0025), (-0.1, -0.055, 0.001), (0.0, 0.0, 0.001), (0.1, 0.03, 0.001), (0.165, 0.035, 0.0025), (0.215, -0.005, 0.0055), (0.265, -0.03, 0.0055), (0.31, 0.01, 0.0025), (0.36, 0.05, 0.0015)], 5)
    d = np.gradient(way, axis=0)
    n = np.c_[-d[:, 1], d[:, 0], 0 * d[:, 0]]
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    m, satin = len(way), srgb("#7f9cc0", "plastic")  # satin, creased where the bow was
    v = np.vstack([way - n * 0.0085, way + n * 0.0085])
    f = [(i, m + i, m + i + 1, i + 1)[::-1] for i in range(m - 1)]
    p.add(v, f, "plastic", satin, smooth=True)
    p.add(v - (0, 0, 0.0004), [q[::-1] for q in f], "plastic", dim(satin, 0.8), smooth=True)


def on_the_stove(a: Asset) -> None:
    p = a.near
    with on(p, "S", 0, 4.1):
        with at(p, (-2.46 - 0.19, -0.2, 0.9202)):
            saucepan(p, 0.076, 0.078, True, -118)
        with at(p, (-2.46, -0.689, 0.788)):  # squared to the door, both ends level
            white, blue = srgb("#c6c2b8", "cloth_plain"), srgb("#3f5f88", "cloth_plain")
            over_rail(p, 0.21, 0.27, 0.262, 0.0122, "cloth_plain", lambda i, j: blue if i in (1, 7) else white, 9, 12, 5, 0.0, 0.0045, wall=0.021)
        # On the refrigerator one magnet, and under it all there is to remember
        with at(p, (-1.44, -0.6955, 1.41)):
            a.sound("fridge", (0, 0.3, -1.0))
            p.grid(lambda u, v: np.c_[(u - 0.5) * 0.105, -0.0008 - 0.005 * (1 - v) ** 3, (v - 0.94) * 0.152], 2, 5, "paper", (0.94, 0.92, 0.85, 0))
            pen = ink("#2a3658")
            rng = np.random.default_rng(4)
            for i in range(9):  # small, square, upright; one line for each piano
                z = -0.012 - 0.0142 * i
                out = -0.0014 - 0.005 * (-z / 0.152) ** 3
                x = -0.044
                for long in rng.uniform(0.006, 0.017, 4 if i % 3 else 3):
                    quad(p, x, z, x + long, z + 0.0034, "paper", pen, out)
                    x += long + 0.0042
            with at(p, (0.034, -0.0024, -0.036), roll=-5):
                quad(p, -0.039, -0.051, 0.039, 0.051, "paper", (0.94, 0.92, 0.85, 0), 0)
                with at(p, (0, -0.0004, 0)):
                    hang(p, "wares", "card_candle", 0.074, 0.098, 0.0)
            with at(p, (0.012, -0.0035, 0.0), pitch=90):
                p.lathe([(0.0125, 0), (0.013, 0.002), (0.0115, 0.005), (0.0005, 0.0056)], "paint", 18, tint=srgb("#2f5288"))


def wall_telephone(p: Mesh) -> None:
    """Ivory, with keys, on the wall at the origin, the receiver at its left. Its cord is wound straight: he does that while he listens."""
    t = srgb("#bdb49c", "plastic")
    soft(p, (-0.052, -0.05, -0.108), (0.052, 0, 0.108), 0.013, "plastic", t, "k")
    soft(p, (-0.009, -0.0545, -0.096), (0.045, -0.049, 0.031), 0.003, "plastic", dim(t, 0.7), "k")
    for i in range(12):
        x, z = 0.0025 + 0.0155 * (i % 3), 0.012 - 0.0245 * (i // 3)
        p.add(np.array([(x + sx * w, y, z + sz * w * 1.2) for w, y in ((0.0062, -0.0545), (0.0052, -0.0595)) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]), [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)], "plastic", (0.62, 0.6, 0.53, 0))
        quad(p, x - 0.0016, z - 0.0025, x + 0.0016, z + 0.0028, "plastic", BLACK, -0.0597)
    quad(p, -0.006, 0.05, 0.042, 0.075, "paper", ink("#d8d0b8"), -0.0506)
    p.tube(bend([(-0.03, -0.058, -0.1), (-0.032, -0.084, -0.068), (-0.033, -0.096, 0.0), (-0.032, -0.084, 0.068), (-0.03, -0.058, 0.1)], 2), [0.019, 0.022, 0.0215, 0.0145, 0.0125, 0.0145, 0.0215, 0.022, 0.019], "plastic", 11, dim(t, 1.04))
    for z in (-0.082, 0.082):
        with at(p, (-0.031, -0.066, z), pitch=-70 if z < 0 else -110):
            p.lathe([(0.0225, 0.0), (0.0225, 0.012), (0.017, 0.016)], "plastic", 14, tint=dim(t, 0.9))
    way = bend([(-0.03, -0.058, -0.112), (-0.031, -0.055, -0.17), (-0.029, -0.045, -0.29), (-0.016, -0.036, -0.345), (-0.004, -0.034, -0.358), (0.008, -0.036, -0.345), (0.021, -0.036, -0.29), (0.022, -0.034, -0.17), (0.022, -0.03, -0.106)], 6)
    p.tube(coil(44, 0.0068, way, 9), 0.0019, "plastic", 5, dim(t, 0.95), caps=False)


def answering_machine(p: Mesh) -> None:
    """His one modern thing, bought last winter: charcoal plastic, falling away toward whoever stands before it, two small cassettes behind a smoked door. Its foot at the origin, the wall behind it at +y. The lamp for a message is `message_lamp`."""
    dark, edge, pale = srgb("#5a5d62", "plastic"), srgb("#3a3c40", "plastic"), srgb("#a9acb0", "plastic")
    w, d, back, front_ = 0.104, 0.074, 0.050, 0.030
    slope = lambda q: q * (1, 1, 0) + np.c_[0 * q[:, :2], np.interp(q[:, 1], [-d, d], [front_, back]) * q[:, 2]]
    ring = lambda g, k, r=0.014: slope(raise_(oblong(-w + g, -d + g, w - g, d - g, max(r - g, 0.004), 5), k))
    loops(p, [ring(0.004, 0.02), ring(0.001, 0.07), ring(0.0, 0.16)], "plastic", edge, cap=True, first=True)
    loops(p, [ring(0.0, 0.16), ring(-0.0004, 0.5), ring(0.0, 0.84), ring(0.001, 0.93), ring(0.0032, 0.985), ring(0.007, 1.0)], "plastic", dark, cap=True)
    for x in (-0.08, 0.08):
        for y in (-0.055, 0.055):
            p.lathe([(0.007, -0.0002), (0.0072, 0.0022)], "rubber", 12, (x, y, 0), PLAIN)
    tip_ = math.degrees(math.atan2(back - front_, 2 * d))
    with at(p, (0, 0, (back + front_) / 2 + 0.0002), pitch=tip_):  # on its slope: x to the right, y up it
        flat_ = lambda x0, y0, x1, y1, r, z: raise_(oblong(x0, y0, x1, y1, r, 4), z)
        # The door over the tapes: a frame, a sunk window, and behind it the two of them
        loops(p, [flat_(-0.0935, -0.012, 0.027, 0.063, 0.006, 0.0), flat_(-0.093, -0.0115, 0.0265, 0.0625, 0.0055, 0.0022), flat_(-0.0915, -0.010, 0.025, 0.061, 0.004, 0.003)], "plastic", dim(dark, 1.2))
        loops(p, [flat_(-0.0915, -0.010, 0.025, 0.061, 0.004, 0.003), flat_(-0.084, -0.002, 0.0175, 0.053, 0.003, 0.003), flat_(-0.0835, -0.0015, 0.017, 0.0525, 0.003, 0.0006)], "plastic", dim(dark, 1.2), cap=False)
        p.poly(flat_(-0.0835, -0.0015, 0.017, 0.0525, 0.003, 0.0006), "plastic", (0.012, 0.012, 0.013, 0))
        for cx in (-0.0585, -0.008):
            shell = srgb("#77736a", "plastic")
            loops(p, [flat_(cx - 0.0215, 0.007, cx + 0.0215, 0.044, 0.002, 0.0007), flat_(cx - 0.0212, 0.0073, cx + 0.0212, 0.0437, 0.002, 0.0014)], "plastic", shell, cap=True)
            loops(p, [flat_(cx - 0.0165, 0.017, cx + 0.0165, 0.040, 0.001, 0.00155)], "paper", srgb("#c8c2ae", "paper"), cap=True)
            loops(p, [flat_(cx - 0.0105, 0.0215, cx + 0.0105, 0.031, 0.002, 0.0017)], "plastic", (0.02, 0.018, 0.016, 0), cap=True)
            for g, r in ((-1, 0.0042), (1, 0.0033)):
                p.lathe([(r, 0.0018), (r * 0.96, 0.0019), (0.0021, 0.0019), (0.002, 0.0017)], "plastic", 14, (cx + g * 0.0072, 0.0262, 0), srgb("#4a2c1c", "plastic"))
                p.lathe([(0.0022, 0.0019), (0.0017, 0.0022), (0.0004, 0.0022)], "plastic", 10, (cx + g * 0.0072, 0.0262, 0), srgb("#cfcabb", "plastic"))
        p.clear(points=[tuple(q) for q in flat_(-0.0832, -0.0012, 0.0167, 0.0522, 0.003, 0.0027)])
        # Slots to speak through
        for i in range(9):
            y = 0.010 + 0.0062 * i
            c = np.array([(0.038 + 0.0012 * (abs(i - 4) ** 1.5), y, 0.00035), (0.0925 - 0.0012 * (abs(i - 4) ** 1.5), y, 0.00035)])
            p.tube([c[0], c[1]], 0.0012, "plastic", 6, (0.012, 0.012, 0.013, 0))
        # One large key, three small ones
        def key(x0: float, x1: float, y0: float, y1: float, tint: Tint, up: float = 0.0032) -> None:
            loops(p, [flat_(x0 - 0.0007, y0 - 0.0007, x1 + 0.0007, y1 + 0.0007, 0.003, 0.0001)], "plastic", (0.012, 0.012, 0.013, 0), cap=True)
            loops(p, [flat_(x0, y0, x1, y1, 0.0026, 0.0002), flat_(x0, y0, x1, y1, 0.0026, up - 0.0012), flat_(x0 + 0.0004, y0 + 0.0004, x1 - 0.0004, y1 - 0.0004, 0.0024, up - 0.0004), flat_(x0 + 0.0014, y0 + 0.0014, x1 - 0.0014, y1 - 0.0014, 0.002, up)], "plastic", tint, cap=True)
        key(-0.040, 0.027, -0.058, -0.031, pale, 0.0042)
        for k in range(3):
            key(0.038 + 0.0195 * k, 0.0535 + 0.0195 * k, -0.050, -0.039, dim(dark, 1.4))
        with at(p, (0, 0, 0), pitch=-90):  # what stands on the keys, in the maker's plain capitals
            write(p, "PLAY", -0.0065, -0.0475, 0.0062, srgb("#1b1b1e", "paper"), -0.0045, 0.14, middle=True)
            for k, word in enumerate(("REW", "STOP", "SAVE")):
                write(p, word, 0.0457 + 0.0195 * k, -0.0345, 0.0028, srgb("#b8b8b4", "paper"), -0.0004, 0.13, middle=True)
            write(p, "MESSAGE", -0.0725, -0.0285, 0.0034, srgb("#b8b8b4", "paper"), -0.0004, 0.13, middle=True)
        ring_ = lambda q, z: flat_(-0.0725 - q, -0.0455 - q, -0.0725 + q, -0.0455 + q, q, z)
        loops(p, [ring_(0.0118, 0.0001), ring_(0.0112, 0.0015), ring_(0.0100, 0.0015), ring_(0.0098, 0.0003)], "plastic", dim(dark, 1.5))
        p.poly(ring_(0.0098, 0.0003), "plastic", srgb("#3a0b0b", "plastic"))


def message_lamp(a: Asset, tip_: float) -> None:
    """A red lens on the machine: dull until somebody has rung, then it blinks for the rest of the night. The glowing one sits inside the dull one, and the dull one goes. In the frame of the machine's slope."""
    p = a.near
    c = (-0.0725, -0.0455, 0.0)
    dome = lambda r, h, z: [(r * math.cos(k), z + h * math.sin(k)) for k in np.linspace(0, math.pi / 2 - 0.02, 7)]
    p.lathe(dome(0.0033, 0.0026, 0.0009), "lit", 18, c, (1.0, 0.07, 0.03, 1.0))
    p.lathe([(0.0060, 0.0006), (0.0060, 0.0032), (0.0055, 0.0050), (0.0042, 0.0060), (0.0022, 0.0065), (0.0003, 0.0066)], "plastic", 18, c, srgb("#5a1210", "plastic"))
    lens = np.array([p.world((c[0] + sx * 0.0034, c[1] + sy * 0.0034, z)) for sx in (-1, 1) for sy in (-1, 1) for z in (0.0008, 0.0036)])
    cap = np.array([p.world((c[0] + sx * 0.0061, c[1] + sy * 0.0061, z)) for sx in (-1, 1) for sy in (-1, 1) for z in (0.0005, 0.0067)])
    never = (0.3, 6.0, 0.5, 6.2)
    a.deed("silence", never, after="silence")  # waits for itself: nobody can do it, so the lamp blinks on
    a.piece("message", lens.min(0), lens.max(0), "blinks", when="silence")
    a.piece("message_dull", cap.min(0), cap.max(0), "goes", when="call")


SHELF = (0.57, 0.93)
"""Under the wall telephone: x of its middle, height of its top."""


def telephone_shelf(a: Asset) -> None:
    """A board he put up when he bought the machine, level, its front edge rounded; the leaflet that came with it squared underneath."""
    p = a.near
    x, z = SHELF
    outlet(p, "S", x + 0.10, 4.1)
    with on(p, "S", x, 4.1, z):
        w, d = 0.175, 0.19
        o = lambda g, h: raise_(oblong(-w + g, -d + g, w - g, -0.0005, 0.012, 4), h)
        loops(p, [o(0.004, -0.020), o(0.0008, -0.0175), o(0, -0.010), o(0.0008, -0.0025), o(0.004, 0.0)], "oak", TEAK, cap=True, first=True)
        for g in (-1, 1):  # two arms of flat steel, screwed to the wall
            with at(p, (g * 0.125, 0, 0)):
                p.bevel_box((-0.011, -0.0028, -0.135), (0.011, 0, -0.020), 0.001, "metal", STEEL)
                p.bevel_box((-0.011, -0.155, -0.0232), (0.011, 0, -0.0202), 0.001, "metal", STEEL)
                limb(p, [(0, -0.002, -0.122), (0, -0.05, -0.092), (0, -0.105, -0.050), (0, -0.142, -0.0235)], [(0.0055, 0.0055)] * 4, (1, 0, 0), "metal", STEEL, 10, 2.0)
                for h in (-0.045, -0.118):
                    with at(p, (0, -0.0028, h), pitch=90):
                        p.lathe([(0.0042, 0), (0.0036, 0.0012), (0.0005, 0.0016)], "chrome", 10, tint=STEEL_C)
        first = (-0.012, -0.095, 0.0)
        with at(p, first):
            loops(p, [oblong_at(0.074, 0.105 * 0.82, k) for k in (0.0002, 0.0019)], "paper", srgb("#c9c6ba", "paper"), cap=True)
            loops(p, [oblong_at(0.0738, 0.105 * 0.818, 0.00195)], "paper", srgb("#35577f", "paper"), cap=True)
        with at(p, (first[0], first[1] + 0.008, 0.0022)):
            answering_machine(p)
            a.sound("answering", (0, 0, 0.04))
            tip_ = math.degrees(math.atan2(0.020, 0.148))
            with at(p, (0, 0, 0.0402), pitch=tip_):
                message_lamp(a, tip_)
            near = [p.world((k, 0.0735, 0.022)) for k in (-0.05, 0.03)]
            out = [p.world((k, 0.088, 0.012)) for k in (-0.05, 0.03)]
        a.solid_box(-w, -d, w, 0, 0.95)
    with on(p, "S", x + 0.10, 4.1, 0.3):  # the brick in the socket, and its thin lead up the wall
        p.bevel_box((-0.024, -0.047, -0.005), (0.024, -0.0066, 0.052), 0.005, "plastic", srgb("#1b1b1e", "plastic"))
        brick = p.world((0, -0.03, 0.054))
    flex(p, [near[0], out[0], (x + 0.10, 4.1055, z - 0.05), (x + 0.10, 4.106, 0.70), (x + 0.10, 4.107, 0.46), (x + 0.10, 4.118, 0.39), brick], r=0.0019)
    flex(p, [near[1], out[1], (x + 0.045, 4.1055, z + 0.06), (x + 0.045, 4.105, 1.20), (x + 0.02, 4.106, 1.325)], hue="#bdb49c", r=0.0016)


def oblong_at(w: float, d: float, z: float) -> np.ndarray:
    return raise_(oblong(-w, -d, w, d, 0.0012, 1), z)


def by_the_door(p: Mesh) -> None:
    """A broom and a dustpan on two hooks, a paper bag of salt for the step."""
    with on(p, "W", -0.35, 5.83, 1.52):  # he screwed a board to the wall for them: three pegs, one to spare
        soft(p, (-0.27, -0.0165, -0.032), (0.27, 0, 0.032), 0.005, "oak", (0.62, 0.58, 0.54, 0.05), "k")
        for x in (-0.17, 0.0, 0.17):
            with at(p, (x, -0.016, 0), pitch=84):
                p.lathe([(0.0095, -0.002), (0.0075, 0.008), (0.0065, 0.032), (0.0105, 0.043), (0.0115, 0.049), (0.007, 0.0555), (0.0005, 0.057)], "oak", 12, tint=(0.62, 0.58, 0.54, 0.05))
        for x in (-0.24, 0.24):
            with at(p, (x, -0.0165, 0), pitch=90):
                p.lathe([(0.0042, 0), (0.0036, 0.0012), (0.0005, 0.0016)], "chrome", 8, tint=STEEL_C)
    with on(p, "W", -0.35, 6.00), at(p, (0, -0.034, 1.52)):
        p.tube([(0, 0, 0.0095), (-0.0095, 0.0, 0.002), (-0.008, 0.0, -0.014), (0, 0, -0.024), (0.008, 0, -0.014), (0.0095, 0, 0.002), (0, 0, 0.0095)], 0.0012, "cloth_plain", 4, srgb("#8a7a5c", "cloth_plain"), caps=False)
        p.tube([(0, 0, -0.013), (0, 0, -0.016), (0, 0, -0.6), (0, 0, -1.28)], [0.0095, 0.0118, 0.0122, 0.0122], "oak", 10, (0.55, 0.5, 0.44, 0))
        p.lathe([(0.0135, -1.285), (0.0155, -1.28), (0.0145, -1.22), (0.0122, -1.215)], "plastic", 12, tint=srgb("#5a80b4", "plastic"))
        o = lambda g, z: raise_(oblong(-0.15 + g, -0.024 + g, 0.15 - g, 0.026 - g, 0.018 - g * 0.5, 3), z)
        loops(p, [o(0.002, -1.325), o(0, -1.32), o(0, -1.295), o(0.004, -1.287)], "plastic", srgb("#5a80b4", "plastic"), cap=True, first=True)
        rows = [np.c_[(q := oblong(-0.146 - s, -0.02 - s * 0.6, 0.146 + s, 0.022 + s * 0.6, 0.016, 3)), z + 0.003 * np.sin(np.arange(len(q)) * 2.3) * (s > 0.005)] for s, z in ((0.012, -1.392), (0.004, -1.35), (0.0, -1.323))]
        loops(p, rows, "wool", [dim(srgb("#8f8468", "wool"), k) for k in (0.75, 1.0, 0.7)], first=True)
    with on(p, "W", -0.35, 5.66, 1.52):
        blue = srgb("#5a80b4", "paint")
        with at(p, (0, -0.036, 0.0), roll=0.6):  # hung by the hole in its handle
            q = np.linspace(0, 2 * math.pi, 13)
            p.tube(np.c_[0.0125 * np.cos(q), 0 * q, -0.004 + 0.0125 * np.sin(q)], 0.003, "paint", 6, blue, caps=False)
            limb(p, [(0, 0, -0.016), (0, 0, -0.02), (0, -0.002, -0.07), (0, 0.0, -0.13)], [(0.006, 0.0035), (0.0105, 0.0055), (0.0125, 0.0062), (0.011, 0.005)], (1, 0, 0), "paint", blue, 10)
            w0, w1, z0, z1, deep = 0.085, 0.118, -0.125, -0.345, 0.05
            back = [(-w0, 0.006, z0), (w0, 0.006, z0), (w1, 0.012, z1), (-w1, 0.012, z1)]
            t = 0.0016
            p.poly([back[3], back[2], back[1], back[0]], "paint", blue)
            p.poly([(x, y + t, z) for x, y, z in back], "paint", dim(blue, 0.8))
            for g in (-1, 1):
                v = [(g * w0, 0.006, z0), (g * w1, 0.012, z1), (g * w0, 0.006 - deep, z0)]
                p.poly(v[:: g], "paint", dim(blue, 0.9))
                p.poly([(x - g * t, y, z) for x, y, z in v][:: -g], "paint", dim(blue, 0.7))
                p.tube([v[1], v[2]], 0.0016, "paint", 5, blue, caps=False)
            v = [(-w0, 0.006, z0), (w0, 0.006, z0), (w0, 0.006 - deep, z0), (-w0, 0.006 - deep, z0)]
            p.poly(v[::-1], "paint", blue)
            p.poly([(x, y, z - t) for x, y, z in v], "paint", dim(blue, 0.7))
            p.tube([v[3], v[2]], 0.0018, "paint", 5, blue, caps=False)
    with on(p, "W", -0.35, 5.63), at(p, (0, -0.115, 0), 6):
        salt_bag(p)


def salt_bag(p: Mesh) -> None:
    """Brown paper, ten pounds of it, its top rolled down three times; a tin scoop leans in the fold."""
    kraft = srgb("#7d6546", "paper")
    n = 28
    t = np.arange(n) / n * 2 * math.pi
    sq = lambda q: np.sign(q) * np.abs(q) ** 0.42
    rows, tones = [], []
    for z, w, d, k in ((0.001, 0.088, 0.055, 0.7), (0.006, 0.093, 0.06, 0.85), (0.06, 0.099, 0.066, 1.0), (0.12, 0.097, 0.063, 0.96), (0.17, 0.094, 0.052, 1.03), (0.21, 0.094, 0.034, 0.94), (0.235, 0.094, 0.018, 0.9), (0.252, 0.094, 0.013, 0.8)):
        crease = 1 + 0.03 * np.sin(t * 5 + z * 60) + 0.02 * np.sin(t * 9 - z * 90)
        rows.append(np.c_[w * sq(np.cos(t)) * (1 + 0.012 * np.sin(z * 70 + t)), d * sq(np.sin(t)) * crease, np.full(n, z)])
        tones.append(np.c_[np.outer(k * (0.95 + 0.09 * np.sin(t * 5 + z * 60 + 0.8)), kraft[:3]), np.zeros(n)])
    v = np.vstack(rows)
    p.add(v, [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(len(rows) - 1) for i in range(n)], "paper", np.vstack(tones), np.c_[np.tile(t * 0.09, len(rows)), v[:, 2]], True)
    limb(p, [(-0.0975, 0, 0.262), (-0.03, 0.001, 0.2635), (0.04, -0.001, 0.2625), (0.0975, 0, 0.263)], [(0.0165, 0.0125), (0.0175, 0.0135), (0.0165, 0.013), (0.017, 0.0125)], (0, 0, 1), "paper", dim(kraft, 1.06), 10, 3.2)
    with at(p, (0, -0.0672, 0.098)):
        quad(p, -0.06, -0.038, 0.06, 0.038, "paper", ink("#c9bfa4"), 0)
        write(p, "SALT", 0, -0.0105, 0.027, ink("#2f4a70"), -0.0006, 0.16, middle=True)


def answers(a: Asset) -> None:
    """The telephone rings for whoever has been in her room and comes out of it (docs/ROUND6.md)."""
    a.deed("music", (-4.72, Y0, -1.45, 3.05))
    a.deed("call", (-0.95, 2.0, -0.05, 5.11), after="music")
    a.deed("call", (0.05, 4.1, X1, Y1), after="music")
    a.deed("answered", (0.45, 4.3, X1, Y1), after="call")  # nothing of the entry is seen from there
    a.deed("away", (1.6, Y0, X1, 4.0), after="music")
    a.deed("away", (2.6, 4.1, X1, Y1), after="music")
    a.deed("back", (-4.72, Y0, -1.45, 3.05), after="away")
    a.deed("back", (-4.72, 4.0, -2.3, Y1), after="away")
    a.deed("back", (-1.9, 5.5, -0.45, Y1), after="away")


NEIGHBOURS = ("engineer", "candles", "grandmother", "ladder")


def honey(a: Asset) -> None:
    """Four jars of it stand ready, in a row, each with a cap of blue cloth and a tag: one for each of four doors. Whoever has stood at one of those tonight finds its jar gone, and in its place the ring it left."""
    p = a.near
    with on(p, "S", 0, 4.1):
        for i, house in enumerate(NEIGHBOURS):
            x = -1.99 + 0.083 * i
            with at(p, (x, -0.20, 0.9004)):
                t = np.linspace(0, 2 * math.pi, 29)
                for r, q in ((0.0285, 0.00012), (0.0268, 0.00014)):
                    p.poly([(r * math.cos(k), r * math.sin(k), q) for k in t[:-1]], "enamel" if r > 0.027 else "trim", (0.52, 0.45, 0.33, 0) if r > 0.027 else (0.60, 0.585, 0.54, 0))
                since = len(p.verts)
                with at(p, (0, 0, 0.0016)):
                    p.lathe([(0.0005, 0.0), (0.0275, 0.0), (0.0300, 0.0025), (0.0304, 0.007), (0.0304, 0.055), (0.0290, 0.0625), (0.0262, 0.0668)], "glaze", 28, tint=srgb("#8a4a0c", "glaze"))
                    cloth_ = srgb("#4b6a94", "cloth_plain")
                    k = np.linspace(0, 2 * math.pi, 57)
                    skirt = lambda r, z, d, k=k, i=i: np.c_[(r + d * np.cos(14 * k + i)) * np.cos(k), (r + d * np.cos(14 * k + i)) * np.sin(k), z + 0.4 * d * np.sin(14 * k + i)]
                    rows = np.vstack([skirt(0.0365, 0.0545, 0.0028), skirt(0.0330, 0.0605, 0.0018), skirt(0.0282, 0.0680, 0.0004), skirt(0.0286, 0.0705, 0.0002), skirt(0.0286, 0.0755, 0.0), skirt(0.0262, 0.0775, 0.0), skirt(0.0005, 0.0785, 0.0)])
                    p.add(rows, [(j * 57 + e, j * 57 + e + 1, (j + 1) * 57 + e + 1, (j + 1) * 57 + e) for j in range(6) for e in range(56)], "cloth_plain", cloth_, smooth=True)
                    p.add(rows[:114] * (0.985, 0.985, 1) - (0, 0, 0.0006), [(57 + e, 57 + e + 1, e + 1, e) for e in range(56)], "cloth_plain", dim(cloth_, 0.7), smooth=True)
                    p.tube(np.c_[0.0296 * np.cos(t), 0.0296 * np.sin(t), np.full(29, 0.0688)], 0.0011, "cloth_plain", 5, srgb("#b9a67c", "cloth_plain"), caps=False)
                    p.tube([(0.004, -0.0300, 0.0685), (0.006, -0.0375, 0.0600), (0.005, -0.0395, 0.0490)], 0.0007, "cloth_plain", 5, srgb("#b9a67c", "cloth_plain"), caps=False)
                    with at(p, (0.004, -0.0400, 0.036), 3 - 2 * i, pitch=-6):  # a tag, a name on it in his small hand, too small to read
                        quad(p, -0.0105, -0.0135, 0.0105, 0.0135, "paper", srgb("#d8cfb4", "paper"), 0)
                        for z, w in ((0.0035, 0.0075), (-0.0025, 0.0055)):
                            quad(p, -w, z - 0.0006, w, z + 0.0006, "paper", ink("#2a3658"), -0.0003)
                answering(a, f"honey_{house}", since, "goes", f"been:{house}", 0.0002)


def kitchen(a: Asset) -> None:
    answers(a)
    p, first = a.near, len(a.near.faces)
    at_the_sink(p)
    on_the_stove(a)
    honey(a)
    by_the_door(p)
    with on(p, "S", 0.57, 4.1, 1.42):
        wall_telephone(p)
    telephone_shelf(a)
    woven(p, first)
