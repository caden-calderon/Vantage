"""Furniture and small things, made by hand from the palette. Each stands on z 0 at the origin with its front toward -y, middle of its width at x 0, unless it says otherwise.
Put one somewhere with `with at(p, (x, y, z), yaw): sofa(p, ...)`. Yaw 0 looks at the window, 90 looks along +x, -90 along -x."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
from kit import PLAIN, Asset, Mesh, Tint, Vec, flat, srgb

Rng = np.random.Generator


@contextmanager
def at(p: Mesh, where: Vec = (0, 0, 0), yaw: float = 0, pitch: float = 0, roll: float = 0, scale: float | Vec = 1) -> Iterator[Mesh]:
    p.push(where, yaw, pitch, roll, scale)
    try:
        yield p
    finally:
        p.pop()


def dim(t: Sequence[float], k: float) -> Tint:
    return (*(min(1.0, v * k) for v in t[:3]), t[3] if len(t) > 3 else 0.0)


def glow(hex_: str, much: float) -> Tint:
    """For `lit` and `screen`: this colour (sRGB) at this strength, 0 to 8."""
    c = [int(hex_.lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    return (*(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c), min(1.0, much / 8))


def patch(p: Mesh, v: np.ndarray, faces: Sequence[Sequence[int]], mats: Sequence[str] | str, tints: Sequence[np.ndarray | Tint], smooth: bool = True, uv: np.ndarray | None = None) -> None:
    """Faces that share their corners though each has its own colour (and material), so a quilt stays one smooth cloth."""
    m = p.frames[-1]
    w = np.asarray(v, float) @ m[:3, :3].T + m[:3, 3]
    flip = np.linalg.det(m[:3, :3]) < 0
    for k, f in enumerate(faces):
        f = tuple(int(i) for i in f)
        t = np.asarray(tints[k], float)
        t = np.tile(t, (len(f), 1)) if t.ndim == 1 else t
        if flip:
            f, t = f[::-1], t[::-1]
        p.faces.append(tuple(i + p.count for i in f))
        p.uvs.append(uv[list(f)] if uv is not None else flat(w[list(f)]))
        p.tints.append(t)
        p.mats.append(mats if isinstance(mats, str) else mats[k])
        p.smooth.append(smooth)
    p.verts.append(w)
    p.count += len(w)


def cells(p: Mesh, fn: Callable[[np.ndarray, np.ndarray], np.ndarray], nu: int, nv: int, mat: str, tint: Callable[[int, int], Tint], smooth: bool = True, metres: tuple[float, float] | None = None) -> None:
    """A sheet as Mesh.grid makes it, each cell (i across, j up) in its own colour."""
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    q = np.asarray(fn(u.ravel(), v.ravel()), float)
    n = nu + 1
    faces = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(nv) for i in range(nu)]
    uv = np.stack([u.ravel() * metres[0], v.ravel() * metres[1]], -1) if metres else None
    patch(p, q, faces, mat, [tint(i, j) for j in range(nv) for i in range(nu)], smooth, uv)


def puff(p: Mesh, lo: Vec, hi: Vec, r: float, mat: str, tint: Tint = PLAIN, plump: float = 0.0, n: int = 1, skip: str = "", shade: float = 0.0, wob: float = 0.0, seed: int = 0) -> None:
    """A cushion: a box with round edges whose faces swell by `plump` metres. n: cells across the flat middle of each face. skip as in Mesh.box.
    shade: how much darker the corners' tint is toward the bottom."""
    a, b = np.asarray(lo, float), np.asarray(hi, float)
    mid, half = (a + b) / 2, (b - a) / 2
    r = min(r, half.min() * 0.98)
    line = [np.r_[-h, -(h - r * 0.7), np.linspace(-(h - r * 1.4) if n > 1 else 0, h - r * 1.4 if n > 1 else 0, n), h - r * 0.7, h] if h > r * 1.45 else np.array([-h, -h * 0.5, 0, h * 0.5, h]) for h in half]
    rng = np.random.default_rng(seed)
    wave = rng.uniform(0, 6.28, 3)
    for ax, names in enumerate(("lr", "fk", "bt")):
        i, j = (ax + 1) % 3, (ax + 2) % 3
        gi, gj = np.meshgrid(line[i], line[j])
        for side, letter in enumerate(names):
            if letter in skip:
                continue
            q = np.zeros((gi.size, 3))
            s = side * 2 - 1
            q[:, ax], q[:, i], q[:, j] = s * half[ax], gi.ravel(), gj.ravel()
            core = np.clip(q, -(half - r), half - r)
            way = q - core
            way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
            out = core + way * r
            belly = np.cos(np.clip(gi.ravel() / half[i], -1, 1) * math.pi / 2) * np.cos(np.clip(gj.ravel() / half[j], -1, 1) * math.pi / 2)
            out[:, ax] += s * plump * belly ** 0.7
            if wob:
                out += way * (wob * np.sin(out @ np.array([9.0, 7, 8]) + wave[0]) * np.sin(out @ np.array([-6.0, 8, 5]) + wave[1]))[:, None]
            ni, nj = len(line[i]), len(line[j])
            faces = [(y * ni + x, y * ni + x + 1, (y + 1) * ni + x + 1, (y + 1) * ni + x) for y in range(nj - 1) for x in range(ni - 1)]
            t: Tint | np.ndarray = tint
            if shade:
                up = np.clip((out[:, 2] + half[2]) / (2 * half[2]), 0, 1)
                t = np.c_[np.outer(1 - shade * (1 - up), tint[:3]), np.zeros(len(out))]
            p.add(out + mid, faces if side else [f[::-1] for f in faces], mat, t, smooth=True)


def ball(p: Mesh, c: Vec, r: float, mat: str, tint: Tint = PLAIN, sides: int = 8, rings: int = 4, tall: float = 1.0) -> None:
    prof = [(r * math.sin(t), -r * tall * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    p.lathe([(max(a, 1e-4), b) for a, b in prof], mat, sides, c, tint)


def quad(p: Mesh, x0: float, z0: float, x1: float, z1: float, mat: str, tint: Tint = PLAIN, y: float = 0) -> None:
    """Upright, facing -y."""
    p.poly([(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], mat, tint)


def level(p: Mesh, x0: float, y0: float, x1: float, y1: float, z: float, mat: str, tint: Tint = PLAIN) -> None:
    p.poly([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], mat, tint)


def disc(p: Mesh, c: Vec, r: float, mat: str, tint: Tint = PLAIN, sides: int = 12) -> None:
    a = np.arange(sides) / sides * 2 * math.pi
    p.poly([(c[0] + r * math.cos(t), c[1] + r * math.sin(t), c[2]) for t in a], mat, tint)


def slab(p: Mesh, outline: Sequence[tuple[float, float]], thick: float, mat: str, tint: Tint = PLAIN, back: bool = False) -> None:
    """A shape cut from a board: outline (x, z) counterclockwise from the front, front face at y 0, back at y thick."""
    o = np.asarray(outline, float)
    n = len(o)
    front, rear = np.c_[o[:, 0], np.zeros(n), o[:, 1]], np.c_[o[:, 0], np.full(n, thick), o[:, 1]]
    p.add(front, [range(n)], mat, tint)
    p.add(np.vstack([front, rear]), [((i + 1) % n, i, n + i, n + (i + 1) % n) for i in range(n)], mat, dim(tint, 0.8))
    if back:
        p.add(rear, [range(n)[::-1]], mat, tint)


# --- The shell of the room

def wall(p: Mesh, wide: float, h: float, style: dict, holes: Sequence[tuple[float, float, float, float]] = ()) -> None:
    """A wall along x at y 0, seen from -y. style: mat, tint, stripe (second tint), border (tint of a strip at the ceiling), rail (wainscot tint), base (skirting tint), crown.
    holes: (x0, z0, x1, z1) left open."""
    mat, tint = style.get("mat", "plaster"), style.get("tint", PLAIN)
    low = 0.86 if style.get("rail") else 0.0
    xs = sorted({0.0, wide, *(x for a, _, b, _ in holes for x in (a, b))})
    zs = sorted({low, h, *(z for _, a, _, b in holes for z in (a, b) if z > low)})
    for x0, x1 in pairwise(xs):
        for z0, z1 in pairwise(zs):
            if any(a <= (x0 + x1) / 2 <= b and c <= (z0 + z1) / 2 <= e for a, c, b, e in holes):
                continue
            if stripe := style.get("stripe"):
                n = max(1, round((x1 - x0) / 0.105))
                cells(p, lambda u, v, x0=x0, x1=x1, z0=z0, z1=z1: np.c_[x0 + (x1 - x0) * u, u * 0, z0 + (z1 - z0) * v], n, 1, mat, lambda i, j: tint if i % 2 else stripe, False)
            else:
                quad(p, x0, z0, x1, z1, mat, tint)
    if rail := style.get("rail"):
        for x0, x1 in pairwise(xs):
            if any(a <= (x0 + x1) / 2 <= b and c < 0.4 for a, c, b, _ in holes):
                continue
            quad(p, x0, 0, x1, low, style.get("rail_mat", "trim"), rail)
            n = max(1, round((x1 - x0) / 0.62))
            for i in range(n if style.get("rail_mat", "trim") == "trim" else 0):
                a, b = x0 + (x1 - x0) * (i + 0.12) / n, x0 + (x1 - x0) * (i + 0.88) / n
                for box in ((a, 0.2, b, 0.225), (a, 0.7, b, 0.725), (a, 0.225, a + 0.025, 0.7), (b - 0.025, 0.225, b, 0.7)):
                    p.box((box[0], -0.012, box[1]), (box[2], 0, box[3]), "trim", rail, skip="k")
        p.box((0, -0.028, low - 0.03), (wide, 0, low + 0.03), style.get("rail_mat", "trim"), rail, skip="klr")
    if border := style.get("border"):
        quad(p, 0, h - 0.24, wide, h - 0.06, "paper", border[0], -0.004)
        n = int(wide / 0.24)
        for i in range(n):  # a scalloped row of hearts and sprigs, as every such border had
            x = (i + 0.5) * wide / n
            t = border[1 + i % (len(border) - 1)]
            p.poly([(x, -0.007, h - 0.205), (x + 0.05, -0.007, h - 0.14), (x + 0.025, -0.007, h - 0.105), (x, -0.007, h - 0.125), (x - 0.025, -0.007, h - 0.105), (x - 0.05, -0.007, h - 0.14)], "paper", t)
    base = style.get("base", PLAIN)
    spans = [(x0, x1) for x0, x1 in pairwise(xs) if not any(a <= (x0 + x1) / 2 <= b and c < 0.1 for a, c, b, _ in holes)]
    for x0, x1 in spans:
        p.box((x0, -0.014, 0), (x1, 0, 0.09), style.get("base_mat", "trim"), base, skip="kblr")
    if style.get("crown"):
        p.poly([(0, -0.07, h), (0, 0, h - 0.08), (wide, 0, h - 0.08), (wide, -0.07, h)], "trim", base)


def door(p: Mesh, tint: Tint = PLAIN, mat: str = "trim", w: float = 0.76, h: float = 2.03, ajar: float = 0, dark: bool = False, knob: str = "#caa24a") -> None:
    """In its frame, against a wall at y 0. dark: standing open on an unlit passage."""
    for x0, x1, z0, z1 in ((-w / 2 - 0.06, -w / 2, 0, h + 0.06), (w / 2, w / 2 + 0.06, 0, h + 0.06), (-w / 2, w / 2, h, h + 0.06)):
        p.box((x0, -0.022, z0), (x1, 0, z1), mat, tint, skip="kb")
    if dark:
        quad(p, -w / 2, 0, w / 2, h, "paint", (0.03, 0.028, 0.03, 0), -0.002)
    with at(p, (-w / 2, -0.004, 0), yaw=-ajar):
        p.box((0, -0.012, 0.01), (w, 0.02, h), mat, tint, skip="b")
        for x0, x1 in ((0.1, w / 2 - 0.05), (w / 2 + 0.05, w - 0.1)):
            for z0, z1 in ((0.2, 0.8), (0.95, 1.55), (1.68, h - 0.12)):
                quad(p, x0, z0, x1, z1, mat, dim(tint, 0.62), -0.0125)
                quad(p, x0 + 0.025, z0 + 0.03, x1 - 0.012, z1 - 0.012, mat, dim(tint, 1.08), -0.013)
        ball(p, (w - 0.07, -0.05, 0.96), 0.028, "chrome", srgb(knob, "chrome"), 6, 3)


def window(p: Mesh, w: float, z0: float, z1: float, frame: Tint = PLAIN, bars: tuple[int, int] = (2, 2)) -> None:
    """The far wall's own window: night behind it, snow caught in the corners of its panes."""
    quad(p, -w / 2, z0, w / 2, z1, "glass_dark", (0.5, 0.6, 0.9, 0), -0.002)
    for i in range(bars[0] + 1):
        x, t = -w / 2 + w * i / bars[0], 0.035 if i in (0, bars[0]) else 0.012
        p.box((x - t, -0.03, z0 - 0.03), (x + t, 0, z1 + 0.03), "trim", frame, skip="kb")
    for j in range(bars[1] + 1):
        z, t = z0 + (z1 - z0) * j / bars[1], 0.035 if j in (0, bars[1]) else 0.014
        p.box((-w / 2, -0.028, z - t), (w / 2, 0, z + t), "trim", frame, skip="klr")
    p.box((-w / 2 - 0.06, -0.09, z0 - 0.05), (w / 2 + 0.06, 0, z0 - 0.02), "trim", frame, skip="k")
    for i in range(bars[0]):
        x0, x1 = -w / 2 + w * i / bars[0] + 0.02, -w / 2 + w * (i + 1) / bars[0] - 0.02
        p.poly([(x0, -0.006, z0 + 0.03), (x1, -0.006, z0 + 0.03), (x1, -0.006, z0 + 0.06), ((x0 + x1) / 2, -0.006, z0 + 0.045), (x0, -0.006, z0 + 0.1)], "snow", (0.3, 0.33, 0.42, 0))


def drape(p: Mesh, x0: float, x1: float, z0: float, z1: float, mat: str = "curtain", tint: Tint = PLAIN, folds: int = 5, deep: float = 0.035, tie: float = 0, side: int = 1, rows: int = 0, hem: Tint | None = None) -> None:
    """A curtain in folds on y 0, seen from both sides. tie: how far it is drawn in at two fifths of its height, toward side (-1 left, 1 right). hem: colour of its lowest cells."""
    n, rows = folds * 3, rows or (5 if tie else 2)

    def f(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        z = z0 + (z1 - z0) * v
        pull = tie * np.exp(-(((v - 0.42) / 0.2) ** 2)) + tie * 0.45 * (v < 0.42) * (1 - np.exp(-(((v - 0.42) / 0.2) ** 2)))
        edge = x0 if side < 0 else x1
        x = x0 + (x1 - x0) * u
        x = edge + (x - edge) * (1 - pull)
        return np.c_[x + 0.01 * np.sin(v * 5 + u * 9), deep * np.sin(u * folds * 2 * math.pi + 0.5 * np.sin(v * 3)) * (1.0 - 0.35 * v) * (1 - 0.4 * pull), z]

    cells(p, f, n, rows, mat, lambda i, j: hem if hem and j == 0 else dim(tint, 1.0 if i % 3 else 0.82), True, (x1 - x0, z1 - z0))


def rod(p: Mesh, x0: float, x1: float, z: float, tint: Tint = PLAIN, mat: str = "metal") -> None:
    p.tube([(x0 - 0.06, 0, z), (x1 + 0.06, 0, z)], 0.012, mat, 5, tint)
    for x in (x0 - 0.08, x1 + 0.08):
        ball(p, (x, 0, z), 0.024, mat, tint, 6, 3)


# --- Seats

def cloth_of(name: str) -> tuple[str, Tint, Tint]:
    """Material, tint of the body, tint of what is piped or worn."""
    return {
        "floral": ("floral", (0.44, 0.52, 0.46, 0), (0.42, 0.3, 0.26, 0)),
        "rose": ("floral", (0.62, 0.42, 0.44, 0), (0.45, 0.2, 0.22, 0)),
        "sage": ("floral", (0.36, 0.56, 0.4, 0), (0.24, 0.34, 0.22, 0)),
        "plaid": ("plaid", (1.0, 0.62, 0.46, 0), (0.6, 0.4, 0.28, 0)),
        "plaid_blue": ("plaid", (0.42, 0.52, 0.72, 0), (0.3, 0.36, 0.5, 0)),
        "rust": ("cloth_plain", srgb("#8a4a28", "cloth_plain"), srgb("#6a3418", "cloth_plain")),
        "blue": ("cloth_plain", srgb("#5673a2", "cloth_plain"), srgb("#40587f", "cloth_plain")),
        "green": ("cloth_plain", srgb("#3f5e44", "cloth_plain"), srgb("#2a4430", "cloth_plain")),
        "beige": ("cloth_plain", srgb("#a8906c", "cloth_plain"), srgb("#86704f", "cloth_plain")),
        "brown": ("cloth_plain", srgb("#6a4630", "cloth_plain"), srgb("#4a3020", "cloth_plain")),
        "burgundy": ("cloth_plain", srgb("#742c30", "cloth_plain"), srgb("#521c20", "cloth_plain")),
    }[name]


FLOWERS = {"floral": ("#8c4038", "#a8604c", "#7a3436", "#5f6844", "#74744a", "#a8604c"), "rose": ("#c8a094", "#d0b09c", "#7c8464", "#b88478"), "sage": ("#c0b48c", "#a8705c", "#4c6444", "#d0c4a0")}


def blossoms(p: Mesh, place: Callable[[float, float], tuple[np.ndarray, np.ndarray]], n: int, rng: Rng, size: float = 0.05, dyes: Sequence[str] = ()) -> None:
    """Printed flowers on a cloth: small many-cornered patches lying a hair above it. place(u, v) gives a point and the way out."""
    for _ in range(n):
        c, out = place(rng.uniform(0.06, 0.94), rng.uniform(0.08, 0.92))
        a = np.cross(out, (0.0, 0.3, 1.0))
        a /= max(np.linalg.norm(a), 1e-6)
        b = np.cross(out, a)
        turn, s = rng.uniform(0, 6.28), size * rng.uniform(0.6, 1.3)
        tint = srgb(dyes[int(rng.integers(len(dyes)))], "cloth_plain")
        k = 5
        ang = turn + np.arange(k) / k * 2 * math.pi
        rad = s * (1 if rng.random() < 0.6 else np.where(np.arange(k) % 2, 0.55, 1.2))
        ring = c + out * 0.004 + (np.cos(ang) * rad)[:, None] * a + (np.sin(ang) * rad)[:, None] * b
        if np.cross(ring[1] - ring[0], ring[2] - ring[0]) @ out < 0:
            ring = ring[::-1]
        p.poly(ring, "cloth_plain", tint)


def sofa(p: Mesh, rng: Rng, cloth: str = "floral", seats: int = 3, wide: float = 2.05, style: str = "rolled", flowers: int = 0) -> None:
    """style: rolled (skirt, fat round arms), square (loose cushions, thick arms), wood (the seventies one: oak arms and rails)."""
    mat, t, dark = cloth_of(cloth)
    deep, seat, top = 0.9, 0.44, 0.86
    arm = {"rolled": 0.2, "square": 0.2, "wood": 0.09}[style]
    x0, x1 = -wide / 2 + arm, wide / 2 - arm
    if style == "wood":
        for s in (-1, 1):
            x = s * (wide / 2 - arm / 2)
            p.bevel_box((x - 0.05, -deep / 2, 0.55), (x + 0.05, deep / 2 - 0.1, 0.61), 0.015, "oak")
            for y in (-deep / 2 + 0.08, deep / 2 - 0.2):
                p.box((x - 0.035, y - 0.04, 0), (x + 0.035, y + 0.04, 0.56), "oak", skip="bt")
            p.box((x - 0.03, -deep / 2 + 0.06, 0.2), (x + 0.03, deep / 2 - 0.14, 0.27), "oak")
        p.box((x0 - 0.05, -deep / 2 + 0.03, 0.17), (x1 + 0.05, -deep / 2 + 0.07, 0.28), "oak", skip="k")
    else:
        p.box((-wide / 2 + 0.02, -deep / 2 + 0.05, 0.02 if style == "rolled" else 0.06), (wide / 2 - 0.02, deep / 2, 0.3), mat, dim(t, 0.85), skip="bkt")
        for s in (-1, 1):
            a, b = sorted((s * wide / 2, s * (wide / 2 - arm)))
            if style == "rolled":
                puff(p, (a + 0.02, -deep / 2 + 0.03, 0.02), (b - 0.02, deep / 2 - 0.05, 0.52), 0.04, mat, t, skip="bkt", shade=0.25)
                y0, y1, c = -deep / 2 + 0.015, deep / 2 - 0.1, (a + b) / 2 + s * 0.02
                p.tube([(c, y0, 0.55), (c, (y0 + y1) / 2, 0.555), (c, y1, 0.57)], 0.115, mat, 10, t, caps=False)
                n = 10
                ang = np.arange(n) / n * 2 * math.pi
                p.poly([(c + 0.115 * math.cos(k), y0, 0.55 + 0.115 * math.sin(k)) for k in ang], mat, dim(t, 0.9))
                p.poly([(c + 0.05 * math.cos(k), y0 - 0.004, 0.55 + 0.05 * math.sin(k)) for k in ang[::2]], mat, dark)
            else:
                puff(p, (a, -deep / 2 + 0.02, 0.06), (b, deep / 2 - 0.05, 0.62), 0.07, mat, t, 0.012, skip="bk", shade=0.25)
    each = (x1 - x0) / seats
    for i in range(seats):
        a, b = x0 + each * i + 0.004, x0 + each * (i + 1) - 0.004
        sag = float(rng.uniform(-0.012, 0.006))
        unseen = "bk" + ("l" if i else "") + ("r" if i < seats - 1 else "")
        puff(p, (a, -deep / 2, 0.27), (b, deep / 2 - 0.22, seat + sag), 0.055, mat, dim(t, float(rng.uniform(0.95, 1.05))), 0.02, 2, skip=unseen, shade=0.2)
        with at(p, (0, deep / 2 - 0.2, seat - 0.02), pitch=-9):
            puff(p, (a, -0.1, 0), (b, 0.1, top - seat + 0.06 + sag), 0.07, mat, dim(t, float(rng.uniform(0.95, 1.05))), 0.03, 2, skip=unseen, shade=0.15)
    p.box((-wide / 2 + 0.03, deep / 2 - 0.12, 0.05), (wide / 2 - 0.03, deep / 2, top - 0.06), mat, dim(t, 0.8), skip="b")
    if flowers:
        def place(u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
            k = rng.random()
            x = x0 + (x1 - x0) * u
            if k < 0.42:  # backs
                lean = math.radians(9)
                z = 0.08 + v * 0.36
                return np.array([x, deep / 2 - 0.2 - 0.128 * math.cos(lean) + z * math.sin(lean), seat - 0.02 + z * math.cos(lean)]), np.array([0, -math.cos(lean), 0.16])
            if k < 0.75:
                return np.array([x, -deep / 2 + 0.05 + v * 0.45, seat + 0.012]), np.array([0, 0, 1.0])
            if k < 0.88:
                return np.array([x, -deep / 2 + 0.047 - 0.052 + (0.004 if v > 0.5 else 0.052), 0.3 + v * 0.1 if v > 0.5 else 0.08 + v * 0.3]), np.array([0, -1.0, 0])
            s = 1 if rng.random() < 0.5 else -1
            ang = rng.uniform(0.4, 2.7)
            return np.array([s * (wide / 2 - arm / 2 + 0.02) + 0.117 * math.cos(ang), -deep / 2 + 0.05 + v * 0.6, 0.555 + 0.117 * math.sin(ang)]), np.array([math.cos(ang), 0, math.sin(ang)])
        blossoms(p, place, flowers, rng, 0.034, FLOWERS[cloth])


def afghan(p: Mesh, x: float, wide: float, colours: Sequence[str], deep: float = 0.9, top: float = 0.92, front: float = 0.42, seat: bool = True) -> None:
    """Granny squares crocheted together, thrown over the back of a sofa (as `sofa` makes it) at x and hanging down its front."""
    path = [(deep / 2 + 0.02, top - 0.25), (deep / 2 + 0.015, top - 0.02), (deep / 2 - 0.09, top + 0.045), (deep / 2 - 0.22, top + 0.005), (deep / 2 - 0.3, top - 0.12), (deep / 2 - 0.355, top - 0.32), (deep / 2 - 0.39, 0.475)]
    path += [(deep / 2 - 0.55, 0.468), (deep / 2 - 0.55 - front * 0.5, 0.468)] if seat else []
    q = np.array(path)
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    long = run[-1]
    nu = max(8, round(wide / 0.066))
    nv = max(8, round(long / 0.066))
    dye = [srgb(c, "wool") for c in colours]

    def f(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        s = v * long
        lean = 0.05 * np.sin(v * 2.2)
        y, z = np.interp(s, run, q[:, 0]), np.interp(s, run, q[:, 1])
        ripple = 0.007 * np.sin(u * 23 + v * 6)
        return np.c_[x + wide / 2 - wide * u + lean, y - ripple - 0.006, z + ripple + 0.006]

    def hue(i: int, j: int) -> Tint:  # squares of four cells: dark joins, a coloured ring, a bright heart
        a, b = i % 4, j % 4
        if a == 3 or b == 3:
            return dye[0]
        if (a, b) == (1, 1):
            return dye[1]
        return dye[2 + (i // 4 * 2 + j // 4 * 3) % (len(dye) - 2)]

    cells(p, f, nu, nv, "wool", hue)


def pillow(p: Mesh, size: float, mat: str, tint: Tint, seed: int = 0) -> None:
    """Standing on its edge, face toward -y."""
    def f(u: np.ndarray, v: np.ndarray, s: float) -> np.ndarray:
        a, b = u * 2 - 1, v * 2 - 1
        pinch = 1 - 0.09 * (np.cos(a * math.pi / 2) + np.cos(b * math.pi / 2) - 1).clip(0)
        thick = 0.075 * (np.cos(a * math.pi / 2) * np.cos(b * math.pi / 2)) ** 0.5
        return np.c_[a * size / 2 * pinch * s, -thick * s, (b * pinch + 1) * size / 2]
    for s in (1, -1):
        cells(p, lambda u, v, s=s: f(u, v, s), 5, 5, mat, lambda i, j: tint, True, (size, size))


def beanbag(p: Mesh, tint: Tint, seed: int = 0, r: float = 0.46) -> None:
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 6.28, 3)
    sides, rings = 14, 8
    line = np.linspace(0, 1, 9)
    rad_, tall = [0, 0.8, 1.0, 1.02, 0.95, 0.8, 0.58, 0.3, 0], [0, 0.0, 0.07, 0.17, 0.29, 0.4, 0.48, 0.53, 0.54]

    def f(u: np.ndarray, v: np.ndarray) -> np.ndarray:  # a slumped drop, its top leaning back, the hollow of a sitter in front
        a = u * 2 * math.pi
        rad = r * np.interp(v, line, rad_) * (1 + 0.04 * np.sin(3 * a + ph[0]) + 0.035 * np.sin(7 * a + 9 * v + ph[1]))
        z = np.interp(v, line, tall) * r / 0.46 + 0.012 * np.sin(5 * a + ph[2]) * (v > 0.3)
        x, y = rad * np.cos(a), rad * np.sin(a) + 0.2 * r * np.clip(v - 0.35, 0, 1) / 0.65
        dent = 0.2 * np.exp(-((x + 0.02) ** 2 + (y + 0.13) ** 2) / 0.055) * (v > 0.4)
        return np.c_[x, y, np.maximum(z - dent, 0)]

    cells(p, f, sides, rings, "cloth_plain", lambda i, j: dim(tint, 1.12 if (i // 2) % 2 else 0.9), True)


def chair(p: Mesh, style: str = "windsor", mat: str = "oak", tint: Tint = PLAIN, seat: Tint | None = None) -> None:
    """windsor: bowed back with spindles; queen: the dining room's, with a splat and a padded seat; ladder: three slats."""
    z = 0.45
    if style == "windsor":
        p.lathe([(0.19, z - 0.03), (0.215, z - 0.01), (0.2, z)], mat, 10, (0, 0, 0), tint)
        disc(p, (0, 0, z), 0.2, mat, tint, 10)
        for sx in (-1, 1):
            for sy in (-1, 1):
                p.tube([(sx * 0.13, sy * 0.13, z - 0.02), (sx * 0.2, sy * 0.21, 0)], [0.018, 0.012], mat, 4, tint, caps=False)
        bow = [(0.19 * math.cos(t) * 1.06, 0.15 + 0.05 * math.sin(t), z + 0.5 * math.sin(t) ** 0.7) for t in np.linspace(0.02, math.pi - 0.02, 9)]
        p.tube(bow, 0.013, mat, 4, tint, caps=False)
        for x in np.linspace(-0.13, 0.13, 5):
            top = 0.5 * math.sin(math.acos(max(-1, min(1, x / 0.201)))) ** 0.7
            p.tube([(x * 0.75, 0.15, z), (x, 0.195, z + top)], 0.0065, mat, 3, tint, caps=False)
        return
    for sx in (-1, 1):
        p.tube([(sx * 0.2, -0.19, z - 0.03), (sx * 0.205, -0.21, z * 0.5), (sx * 0.2, -0.2, 0)], [0.024, 0.017, 0.013], mat, 4, tint, caps=False)
        p.tube([(sx * 0.185, 0.24, 0), (sx * 0.185, 0.2, z), (sx * 0.2, 0.24, 0.8), (sx * 0.17, 0.27, 1.0)], [0.015, 0.02, 0.017, 0.015], mat, 4, tint, caps=False)
    p.box((-0.2, -0.2, z - 0.075), (0.2, 0.2, z - 0.02), mat, tint, skip="bt")
    puff(p, (-0.225, -0.22, z - 0.03), (0.225, 0.2, z + 0.035), 0.03, "cloth_plain" if seat else mat, seat or tint, 0.012, skip="b")
    if style == "queen":
        crest = [(-0.2, 0.93), (-0.1, 0.945), (0, 0.93), (0.1, 0.945), (0.2, 0.93), (0.19, 1.0), (0.09, 1.045), (0, 1.02), (-0.09, 1.045), (-0.19, 1.0)]
        splat = [(-0.05, 0.47), (0.05, 0.47), (0.035, 0.6), (0.075, 0.76), (0.045, 0.95), (-0.045, 0.95), (-0.075, 0.76), (-0.035, 0.6)]
        with at(p, (0, 0.215, 0), pitch=0):
            slab(p, [(x, z_) for x, z_ in crest], 0.025, mat, tint, True)
            slab(p, splat, 0.014, mat, tint, True)
    else:
        for k in (0.6, 0.75, 0.9):
            p.box((-0.19, 0.215, k), (0.19, 0.235, k + 0.07), mat, tint)


# --- Tables, cupboards

def table(p: Mesh, w: float, d: float, h: float, mat: str = "oak", tint: Tint = PLAIN, shelf: bool = False, legs: str = "square", over: float = 0.04) -> None:
    p.bevel_box((-w / 2, -d / 2, h - 0.035), (w / 2, d / 2, h), 0.012, mat, tint)
    p.box((-w / 2 + over, -d / 2 + over, h - 0.11), (w / 2 - over, d / 2 - over, h - 0.034), mat, dim(tint, 0.9), skip="bt")
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = sx * (w / 2 - over - 0.03), sy * (d / 2 - over - 0.03)
            if legs == "turned":
                p.tube([(x, y, h - 0.05), (x, y, h * 0.7), (x, y, h * 0.6), (x, y, h * 0.3), (x, y, 0)], [0.03, 0.03, 0.018, 0.03, 0.016], mat, 6, tint, caps=False)
            else:
                p.box((x - 0.028, y - 0.028, 0), (x + 0.028, y + 0.028, h - 0.034), mat, tint, skip="bt")
    if shelf:
        p.box((-w / 2 + over, -d / 2 + over, 0.14), (w / 2 - over, d / 2 - over, 0.165), mat, tint)


def panel(p: Mesh, x0: float, z0: float, x1: float, z1: float, mat: str = "oak", tint: Tint = PLAIN, arch: bool = False, knob: int = 0, y: float = 0) -> None:
    """A cupboard door on a front at y: raised, with a sunk line round its middle field, arched if asked. knob: -1 left, 1 right, 0 none."""
    p.box((x0, y - 0.018, z0), (x1, y, z1), mat, dim(tint, 1.05), skip="k")
    m = min(0.055, (x1 - x0) * 0.2, (z1 - z0) * 0.25)
    a, b, c, e = x0 + m, x1 - m, z0 + m, z1 - m
    k, rise = (x1 - x0) * 0.5, min(0.05, (z1 - z0) * 0.1) if arch else 0

    def field(g: float, yy: float, t: Tint) -> None:
        top = [((a + b) / 2 + (k - m - g) * math.cos(s), e - g - rise + rise * math.sin(s) ** 0.8) for s in np.linspace(0, math.pi, 6)] if arch else [(b - g, e - g), (a + g, e - g)]
        p.poly([(a + g, yy, c + g), (b - g, yy, c + g), *[(x, yy, z) for x, z in top]], mat, t)

    field(0, y - 0.0185, dim(tint, 0.42))
    field(0.014, y - 0.0195, dim(tint, 1.12))
    if knob:
        x, z = (x1 - 0.03 if knob > 0 else x0 + 0.03), z0 + (z1 - z0) * (0.12 if z0 > 1 else 0.85)
        p.box((x - 0.008, y - 0.04, z - 0.008), (x + 0.008, y - 0.018, z + 0.008), "chrome", srgb("#b08a40", "chrome"), skip="k")


def books(p: Mesh, x0: float, x1: float, rng: Rng, tall: float = 0.24, deep: float = 0.16, tapes: bool = False, mat: str = "paper") -> None:
    """A row of spines on z 0 whose fronts are near y 0. tapes: video cassettes in their sleeves, all of one size."""
    x = x0
    dyes = ("#5a2420", "#23384f", "#7a6a48", "#2e4632", "#8a7a5c", "#3a2a22", "#9a4030", "#c8b890", "#4a4a55") if not tapes else ("#1c1c20", "#24242a", "#c4b8a0", "#8a2420", "#2a4a7a", "#1c1c20", "#d8d0c0")
    while x < x1 - 0.02:
        t = 0.027 if tapes else float(rng.uniform(0.018, 0.045))
        z = 0.19 if tapes else tall * float(rng.uniform(0.72, 1))
        if not tapes and rng.random() < 0.07:  # one leans, or is missing
            x += 0.05
            continue
        x2, y = min(x + t, x1), float(rng.uniform(0, 0.02))
        c = srgb(dyes[int(rng.integers(len(dyes)))], mat)
        p.box((x, y, 0), (x2 - 0.0015, y + deep, z), mat, dim(c, float(rng.uniform(0.7, 1.3))), skip="kb" if rng.random() < 0.5 else "kbl")
        if tapes or rng.random() < 0.5:
            quad(p, x + 0.003, z * 0.68, x2 - 0.004, z * (0.9 if tapes else 0.76), mat, srgb("#d8cfae" if tapes else "#b89a50", mat), y - 0.001)
        x = x2


def picture(p: Mesh, w: float, h: float, kind: str, rng: Rng, frame: str = "walnut", tint: Tint = PLAIN, border: float = 0.045) -> None:
    """Hung on a wall at y 0, middle at the origin. kind: landscape, snow, sea, family, wreath, or a plain colour as #hex."""
    b = border
    if b:
        for x0, z0, x1, z1 in ((-w / 2, -h / 2, w / 2, -h / 2 + b), (-w / 2, h / 2 - b, w / 2, h / 2), (-w / 2, -h / 2 + b, -w / 2 + b, h / 2 - b), (w / 2 - b, -h / 2 + b, w / 2, h / 2 - b)):
            p.box((x0, -0.028, z0), (x1, 0, z1), frame, tint, skip="k")
    a, c = w / 2 - b, h / 2 - b
    paint(p, a, c, kind, rng, -0.01)


def paint(p: Mesh, a: float, c: float, kind: str, rng: Rng, y: float = 0) -> None:
    """The painting itself, half sizes a and c: a sky that fades, and a few plain shapes before it, for three metres of night air lie between. All our own."""
    ink = lambda s: srgb(s, "paper")
    if kind.startswith("#"):
        quad(p, -a, -c, a, c, "paper", ink(kind), y)
        return
    if kind == "wreath":
        kind = "snow"
    low, high = {"landscape": ("#d8c08c", "#6f8a98"), "snow": ("#c4a8a4", "#44557e"), "sea": ("#e0c89c", "#5f86a0"), "family": ("#5a4a3c", "#857058")}[kind]
    t = np.array([ink(low), ink(low), ink(high), ink(high)])
    p.add(np.array([(-a, y, -c), (a, y, -c), (a, y, c), (-a, y, c)]), [range(4)], "paper", t)
    n = 0

    def shape(points: Sequence[tuple[float, float]], hue: str, k: float = 1.0) -> None:  # in halves of the picture, -1 to 1
        nonlocal n
        n += 1
        p.poly([(u * a, y - 0.0007 * n, v * c) for u, v in points], "paper", dim(ink(hue), k))

    def round_(u: float, v: float, r: float, hue: str, sides: int = 8) -> None:
        shape([(u + r / a * c * math.cos(q), v + r * math.sin(q)) for q in np.arange(sides) / sides * 2 * math.pi], hue)

    if kind == "family":  # best jumpers, a grey cloth behind them, one of them not looking
        for u, top, r, jumper, hair in ((-0.42, 0.42, 0.2, "#24344f", "#2a1c12"), (0.4, 0.36, 0.19, "#7a2a2a", "#6a4424"), (0.0, -0.08, 0.17, "#3c5a3e", "#8a6030")):
            w = r * 2.1 * c / a
            shape([(u - w, -1), (u + w, -1), (u + w * 0.9, top - r * 1.9), (u + w * 0.35, top - r * 1.15), (u - w * 0.35, top - r * 1.15), (u - w * 0.9, top - r * 1.9)], jumper)
            round_(u, top + r * 0.18, r * 1.12, hair)
            round_(u + 0.01, top - r * 0.12, r * 0.92, "#c09070")
        return
    far, near = {"landscape": ("#59694e", "#3f4424"), "snow": ("#6d7d9c", "#c2c8d4"), "sea": ("#41707e", "#b79f70")}[kind]
    wob = float(rng.uniform(-0.1, 0.1))
    if kind == "sea":
        shape([(-1, -1), (1, -1), (1, -0.05), (-1, -0.05)], far)
        shape([(-1, -1), (1, -1), (1, -0.72), (0.2, -0.6), (-1, -0.42)], near)
        shape([(-0.1, -0.16), (0.26, -0.16), (0.32, -0.04), (-0.18, -0.04)], "#4a2a1c")
        shape([(0.06, 0.0), (0.3, 0.02), (0.08, 0.62)], "#e0d8c4")
        shape([(0.02, 0.0), (0.03, 0.5), (-0.16, 0.02)], "#cfc4aa")
        return
    shape([(-1, -1), (1, -1), (1, 0.12), (0.62, 0.34 + wob), (0.2, 0.1), (-0.3, 0.42 - wob), (-0.7, 0.16), (-1, 0.26)], far)
    shape([(-1, -1), (1, -1), (1, -0.34), (0.3, -0.12), (-0.4, -0.3), (-1, -0.14)], near)
    shape([(-0.1, -1), (0.4, -1), (0.2, -0.45), (0.34, -0.2), (0.28, -0.2), (0.08, -0.5)], "#b3a87c" if kind == "landscape" else "#93a3bd")
    shape([(0.34, -0.3), (0.62, -0.3), (0.62, -0.04), (0.34, -0.04)], "#7a3a28")
    shape([(0.3, -0.06), (0.66, -0.06), (0.48, 0.16)], "#3a2a22" if kind == "landscape" else "#dde1e8")
    shape([(0.43, -0.22), (0.53, -0.22), (0.53, -0.1), (0.43, -0.1)], "#e8b050")
    for u, v, k in ((-0.72, -0.42, 0.62), (-0.5, -0.36, 0.46), (0.82, -0.4, 0.55)):
        shape([(u - k * 0.26, v), (u + k * 0.26, v), (u, v + k * 1.5)], "#24381f" if kind == "landscape" else "#33474a", 1 + k * 0.2)


# --- Light

def shade(p: Mesh, z: float, r0: float, r1: float, tall: float, hue: str = "#ffc070", much: float = 1.5, pleats: int = 22) -> None:
    """A pleated paper shade, lit from inside: brightest across its middle, each fold with a bright and a dim side. r0 below, r1 above."""
    n = pleats * 2
    a = np.arange(n + 1) / n * 2 * math.pi
    v, t = [], []
    rgb = np.array(glow(hue, 1)[:3])
    for k, (s, m) in enumerate(((0, 0.55), (0.45, 1.0), (1, 0.5))):
        r = r0 + (r1 - r0) * s + np.where(np.arange(n + 1) % 2, 0.004, -0.004)
        v.append(np.c_[r * np.cos(a), r * np.sin(a), np.full(n + 1, z + tall * s)])
        e = much * m * np.where(np.arange(n + 1) % 2, 1.12, 0.72)
        warm = rgb * np.where(m < 0.9, 1, 1)
        t.append(np.c_[np.tile(warm, (n + 1, 1)) * [1, 0.9 + 0.1 * m, 0.75 + 0.25 * m], np.clip(e / 8, 0, 1)])
    m_ = n + 1
    p.add(np.vstack(v), [(j * m_ + i, j * m_ + i + 1, (j + 1) * m_ + i + 1, (j + 1) * m_ + i) for j in range(2) for i in range(n)], "lit", np.vstack(t), smooth=True)
    for zz, r in ((z, r0 + 0.003), (z + tall, r1 + 0.003)):
        p.lathe([(r, zz - 0.004), (r, zz + 0.008)], "cloth_plain", 16, tint=srgb("#a08050", "cloth_plain"))


def lamp_table(a: Asset, room: str, base: str = "brass", tall: float = 0.66, much: float = 1.0, on: bool = True, hue: str = "#ffc070") -> None:
    p = a.near
    foot = {"brass": ("chrome", srgb("#a87c34", "chrome")), "ginger": ("plastic", srgb("#2f4f74", "plastic")), "white": ("trim", PLAIN), "wood": ("oak", PLAIN), "green": ("plastic", srgb("#2f5440", "plastic")), "rose": ("plastic", srgb("#b07a78", "plastic"))}[base]
    k = tall / 0.66
    if base in ("ginger", "green", "white", "rose"):
        prof = [(0.07, 0), (0.07, 0.02), (0.055, 0.03), (0.1, 0.11), (0.105, 0.18), (0.06, 0.27), (0.028, 0.3), (0.012, 0.33), (0.012, 0.42)]
    else:
        prof = [(0.085, 0), (0.085, 0.018), (0.03, 0.045), (0.022, 0.09), (0.055, 0.14), (0.05, 0.19), (0.018, 0.23), (0.026, 0.27), (0.01, 0.3), (0.01, 0.42)]
    p.lathe([(r * k, z * k) for r, z in prof], foot[0], 10, tint=foot[1])
    if on:
        shade(p, 0.38 * k, 0.205 * k, 0.12 * k, 0.26 * k, hue)
        a.lamp("table", (0, 0, 0.5 * k), much, room=room, size=0.03)
    else:
        p.lathe([(0.205 * k, 0.38 * k), (0.12 * k, 0.64 * k)], "curtain", 18, tint=PLAIN)


def candle(a: Asset, room: str, tall: float = 0.2, r: float = 0.011, tint: Tint = PLAIN, much: float = 0.016, lit: bool = True) -> None:
    """Burning. `candle` lamps are the page's to make flicker."""
    p = a.near
    p.lathe([(r, 0), (r * 0.96, tall), (0.001, tall - 0.002)], "plastic", 6, tint=tint)
    if lit:
        z = tall + 0.004
        p.lathe([(0.0008, z), (0.0052, z + 0.010), (0.0035, z + 0.022), (0.0002, z + 0.04)], "lit", 5, tint=glow("#ffb84a", 7))
        a.lamp("candle", (0, 0, z + 0.02), much, (1, 0.36, 0.06), 0.008, room)


def television(a: Asset, room: str, w: float = 0.7, on: str = "snowman", wood: bool = False, much: float = 0.1) -> None:
    """A tube in a box, w wide over all. on: static, snowman, tree, fire, blue (a stopped video recorder), or off."""
    p = a.near
    h, d = w * 0.8, w * 0.62
    body, t = ("walnut", PLAIN) if wood else ("plastic", srgb("#26262a", "plastic"))
    p.bevel_box((-w / 2, 0, 0), (w / 2, d * 0.45, h), 0.018, body, t)
    p.box((-w * 0.38, d * 0.44, h * 0.1), (w * 0.38, d, h * 0.84), "plastic", srgb("#1c1c20", "plastic"), skip="f")
    side = 0.17 * w if wood else 0.0
    sw, sh = (w - side) * 0.86, h * 0.76
    cx, cz = -side / 2, h * (0.53 if wood else 0.56)
    quad(p, cx - sw / 2 - 0.02, cz - sh / 2 - 0.02, cx + sw / 2 + 0.02, cz + sh / 2 + 0.02, "plastic", srgb("#0e0e10", "plastic"), -0.002)
    nu, nv = 11, 9
    u, v = np.meshgrid(np.linspace(-1, 1, nu + 1), np.linspace(-1, 1, nv + 1))
    q = np.c_[cx + (u * sw / 2 * (1 - 0.035 * v**2)).ravel(), (-0.026 + 0.022 * (u**2 + v**2) / 2).ravel(), cz + (v * sh / 2 * (1 - 0.045 * u**2)).ravel()]
    n = nu + 1
    faces = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(nv) for i in range(nu)]
    if on == "off":
        p.add(q, faces, "glass_dark", PLAIN, smooth=True)
    else:
        p.add(q, faces, "screen", programme(on, u, v).reshape(-1, 4), smooth=True)
        a.lamp("tv", (cx, -0.12, cz), much, (0.63, 0.75, 1.0) if on != "fire" else (1, 0.5, 0.2), 0.14, room)
        a.sound("tv", (cx, 0, cz))
    if wood:
        x = w / 2 - side * 0.62
        for k in range(2):
            with at(p, (x, -0.002, h * (0.78 - k * 0.2)), pitch=90):
                p.lathe([(0.03, 0), (0.026, 0.02), (0.001, 0.02)], "chrome", 8)
        for k in range(5):
            quad(p, x - 0.04, h * (0.2 + 0.05 * k), x + 0.04, h * (0.22 + 0.05 * k), "plastic", srgb("#0e0e10", "plastic"), -0.003)
    else:
        for k in range(5):
            quad(p, w * (0.12 + 0.05 * k), h * 0.06, w * (0.15 + 0.05 * k), h * 0.085, "plastic", srgb("#55555c", "plastic"), -0.003)
        if on != "off":
            quad(p, -w * 0.4, h * 0.065, -w * 0.385, h * 0.08, "lit", glow("#ff2010", 2), -0.004)


def programme(kind: str, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """What is on: an old film about a snowman, in few and soft corners. (..., 4) with the strength in the last."""
    s = np.zeros((*u.shape, 4))
    rng = np.random.default_rng(3)
    sky = np.array([0.05, 0.17, 0.85]) * (1.0 - 0.25 * v)[..., None]
    snow = np.array([0.24, 0.45, 1.0])
    if kind == "static":
        rgb = np.array([0.42, 0.55, 0.95]) * (0.72 + 0.55 * rng.random(u.shape))[..., None]
    elif kind == "blue":
        rgb = np.tile(np.array([0.03, 0.09, 1.0]), (*u.shape, 1))
    elif kind == "fire":
        k = np.clip(1.1 - (u**2 * 1.6 + (v + 0.55) ** 2 * 1.1) + 0.25 * rng.standard_normal(u.shape), 0.04, 1)
        rgb = np.stack([k, 0.42 * k**1.6, 0.06 * k**2], -1)
    else:
        rgb = sky * 0.75
        rgb = np.where((v < -0.42 + 0.12 * np.sin(u * 3))[..., None], snow * 0.95, rgb)
        if kind == "tree":
            inside = (np.abs(u) < (0.78 - v) * 0.36) & (v > -0.62)
            rgb = np.where(inside[..., None], np.array([0.05, 0.34, 0.30]) * (0.7 + 0.8 * rng.random(u.shape))[..., None], rgb)
            rgb = np.where(((np.abs(u) < 0.1) & (np.abs(v - 0.8) < 0.1))[..., None], np.array([1.0, 0.9, 0.5]), rgb)
        else:
            body = ((u - 0.15) ** 2 / 0.16 + (v + 0.35) ** 2 / 0.2 < 1) | ((u - 0.15) ** 2 / 0.055 + (v - 0.22) ** 2 / 0.075 < 1)
            rgb = np.where(body[..., None], np.array([0.55, 0.75, 1.0]), rgb)
            rgb = np.where(((np.abs(u - 0.15) < 0.2) & (v > 0.42) & (v < 0.75))[..., None], np.array([0.05, 0.06, 0.12]), rgb)
            rgb = np.where(((np.abs(u - 0.15) < 0.24) & (np.abs(v - 0.02) < 0.1))[..., None], np.array([0.75, 0.12, 0.14]), rgb)
    s[..., :3] = np.clip(rgb, 0, 1)
    s[..., 3] = (0.75 if kind != "blue" else 0.5) / 8 * (1 - 0.35 * (u**2 + v**2) / 2)
    return s


# --- Christmas, small

PAPERS = (("#8c1a1c", "#d8c07a"), ("#1e4a30", "#c8a850"), ("#c9b88c", "#8c1a1c"), ("#24406e", "#c8ccd4"), ("#a8262a", "#e6dcc8"), ("#b89040", "#8c1a1c"), ("#d8d2c4", "#2a5a3a"), ("#5a2a5e", "#d0b060"))


def present(p: Mesh, w: float, d: float, h: float, rng: Rng, paper: int | None = None, bow: bool = True, pattern: str = "") -> None:
    k = int(rng.integers(len(PAPERS))) if paper is None else paper % len(PAPERS)
    one, two = (srgb(c, "paper") for c in PAPERS[k])
    pattern = pattern or str(rng.choice(["plain", "stripes", "dots", "checks", "plain", "trees"]))
    p.box((-w / 2, -d / 2, 0), (w / 2, d / 2, h), "paper", one, skip="b")
    spots: list[tuple[float, float]] = []
    if pattern == "stripes":
        n = max(3, round(w / 0.05))
        for i in range(0, n, 2):
            x0, x1 = -w / 2 + w * i / n, -w / 2 + w * (i + 0.8) / n
            quad(p, x0, 0, x1, h, "paper", two, -d / 2 - 0.0012)
            level(p, x0, -d / 2, x1, d / 2, h + 0.0012, "paper", two)
    elif pattern in ("dots", "checks", "trees"):
        s = 0.062
        nx, nz = max(2, int(w / s)), max(1, int(h / s))
        spots = [((i + 0.5) / nx * w - w / 2, (j + 0.5) / nz * h) for i in range(nx) for j in range(nz) if (i + j) % 2 == 0][:26]
        shape = {"dots": [(0, -0.013), (0.013, 0), (0, 0.013), (-0.013, 0)], "checks": [(-0.022, -0.022), (0.022, -0.022), (0.022, 0.022), (-0.022, 0.022)], "trees": [(-0.018, -0.022), (0.018, -0.022), (0, 0.026)]}[pattern]
        for x, z in spots:
            p.poly([(x + a, -d / 2 - 0.0012, z + b) for a, b in shape], "paper", two)
    r = max(0.012, min(w, h) * 0.06)
    if bow:
        tie = srgb("#c8a24a" if k in (1, 4) else ("#b01c20" if k in (2, 3, 6) else "#d8c890"), "paper")
        p.box((-r, -d / 2 - 0.003, 0), (r, d / 2 + 0.003, h + 0.003), "paper", tie, skip="bk")
        p.box((-w / 2 - 0.003, -r, 0), (w / 2 + 0.003, r, h + 0.0035), "paper", tie, skip="b")
        for i in range(5):
            with at(p, (0, 0, h + 0.003), yaw=72 * i + 11):
                s = min(0.075, w * 0.24)
                p.add(np.array([(0, 0, 0), (s * 0.5, -r, s * 0.55), (s * 0.5, r, s * 0.55), (s, -r * 1.2, s * 0.15), (s, r * 1.2, s * 0.15), (s * 0.4, 0, 0.0)]),
                      [(0, 1, 2), (1, 3, 4, 2), (3, 5, 4)], "paper", np.array([dim(tie, 0.55), dim(tie, 1.3), dim(tie, 1.3), tie, tie, dim(tie, 0.5)]), smooth=True)


def stocking(p: Mesh, tint: Tint, cuff: Tint = (0.9, 0.86, 0.8, 0), tall: float = 0.42, full: float = 0.5, mat: str = "wool", stripes: Tint | None = None) -> None:
    """Hanging from the origin against a wall at y 0, toe to the right."""
    k = tall / 0.42
    left = [(-0.07, -0.07), (-0.068, -0.16), (-0.068, -0.25), (-0.08, -0.33), (-0.05, -0.41), (0.03, -0.425), (0.1, -0.41)]
    right = [(0.07, -0.07), (0.068, -0.16), (0.07, -0.24), (0.09, -0.27), (0.135, -0.295), (0.17, -0.335), (0.15, -0.395)]
    v = []
    for (ax, az), (bx, bz) in zip(left, right):
        m = ((ax + bx) / 2 * k, (az + bz) / 2 * k)
        v += [(ax * k, -0.004, az * k), (ax * k * 0.6 + m[0] * 0.4, -0.04 - 0.03 * full, az * k * 0.6 + m[1] * 0.4), (bx * k * 0.6 + m[0] * 0.4, -0.04 - 0.03 * full, bz * k * 0.6 + m[1] * 0.4), (bx * k, -0.004, bz * k)]
    faces = [(i * 4 + 4 + j, i * 4 + 5 + j, i * 4 + 1 + j, i * 4 + j) for i in range(6) for j in range(3)]
    n = len(v)
    faces.append((n - 4, n - 1, n - 2, n - 3)[::1])
    patch(p, np.array(v), faces, mat, [stripes if stripes and (f // 3) % 2 else tint for f in range(18)] + [tint])
    p.bevel_box((-0.083 * k, -0.078, -0.095 * k), (0.083 * k, -0.002, 0.0), 0.022, "wool", cuff)
    p.tube([(-0.05, -0.02, 0), (-0.055, -0.012, 0.035), (-0.04, -0.012, 0)], 0.004, mat, 3, tint, caps=False)


def mug(p: Mesh, tint: Tint = PLAIN, r: float = 0.04, h: float = 0.09, inside: str = "#3a2010") -> None:
    p.lathe([(r * 0.85, 0), (r, 0.01), (r, h)], "trim", 9, tint=tint)
    disc(p, (0, 0, h - 0.012), r, "paint", srgb(inside), 9)
    p.tube([(r, 0, h * 0.8), (r + 0.026, 0, h * 0.7), (r + 0.022, 0, h * 0.35), (r, 0, h * 0.25)], 0.006, "trim", 4, tint, caps=False)


def plate(p: Mesh, r: float = 0.11, tint: Tint = (0.55, 0.55, 0.53, 0), rim: Tint | None = None, sides: int = 14) -> None:
    n = sides
    disc(p, (0, 0, 0.007), r * 0.62, "trim", tint, n)
    p.lathe([(r, 0.018), (r * 0.62, 0.007)], "trim", n, tint=rim or tint)
    p.lathe([(r * 0.6, 0.0), (r, 0.0175)], "trim", n, tint=dim(tint, 0.7))


def cookies(p: Mesh, rng: Rng, n: int = 4) -> None:
    """On a plate, one with a bite out of it."""
    plate(p, 0.12, rim=srgb("#8a2a28", "trim"))
    for i in range(n):
        ang, r = i * 2.4 + 0.4, 0.02 + 0.045 * (i > 0)
        c = (r * math.cos(ang), r * math.sin(ang), 0.012 + 0.009 * (i // 2))
        k = 9
        bite = i == n - 1
        rad = [0.036 * (0.62 if bite and j in (2, 3) else 1) for j in range(k)]
        ring = [(c[0] + q * math.cos(j / k * 6.283), c[1] + q * math.sin(j / k * 6.283)) for j, q in enumerate(rad)]
        t = srgb("#9a6430", "paint")
        p.poly([(x, y, c[2] + 0.012) for x, y in ring], "paint", t)
        p.add(np.array([(x, y, c[2]) for x, y in ring] + [(x, y, c[2] + 0.012) for x, y in ring]), [(j, (j + 1) % k, k + (j + 1) % k, k + j) for j in range(k)], "paint", dim(t, 0.7))
        for j in range(3):
            x, y = c[0] + 0.018 * math.cos(j * 2.1 + i), c[1] + 0.018 * math.sin(j * 2.1 + i)
            level(p, x - 0.004, y - 0.004, x + 0.004, y + 0.004, c[2] + 0.0135, "paint", srgb("#2a1408"))
    for i in range(5):  # crumbs beside it
        x, y = rng.uniform(-0.17, 0.17), rng.uniform(-0.19, -0.12)
        level(p, x, y, x + 0.007, y + 0.006, 0.002, "paint", srgb("#9a6430"))


def milk(p: Mesh, full: float = 0.45) -> None:
    """A glass, drunk to `full`. The film the milk left on its side is what tells that it was just now."""
    r, h = 0.032, 0.125
    p.lathe([(r * 0.86, 0.004), (r * (0.86 + 0.14 * full), h * full)], "trim", 10, tint=(0.62, 0.61, 0.57, 0))
    disc(p, (0, 0, h * full), r * (0.86 + 0.14 * full), "trim", (0.68, 0.67, 0.62, 0), 10)
    p.lathe([(r * 1.0, h - 0.004), (r * 1.02, h)], "trim", 10, tint=(0.45, 0.45, 0.47, 0))
    for i in range(4):
        x = i * 1.57 + 0.4
        q = [(r * math.cos(x + s) * k, r * math.sin(x + s) * k, z) for s, k, z in ((0, 0.93, h * full), (0.12, 0.93, h * full), (0.12, 1.01, h), (0, 1.01, h))]
        p.poly(q, "trim", (0.3, 0.3, 0.31, 0))


def bear(p: Mesh, tint: Tint, k: float = 1.0, bow: Tint | None = None) -> None:
    """Sitting."""
    pale = dim(tint, 1.7)
    with at(p, scale=k):
        ball(p, (0, 0, 0.13), 0.115, "wool", tint, 9, 5, 1.15)
        ball(p, (0, -0.02, 0.325), 0.09, "wool", tint, 9, 5, 0.95)
        ball(p, (0, -0.095, 0.305), 0.038, "wool", pale, 6, 4)
        ball(p, (0, -0.13, 0.318), 0.012, "plastic", srgb("#101010", "plastic"), 5, 3)
        for s in (-1, 1):
            ball(p, (s * 0.07, 0, 0.395), 0.034, "wool", tint, 6, 3)
            ball(p, (s * 0.033, -0.1, 0.35), 0.0085, "plastic", srgb("#0a0a0a", "plastic"), 4, 2)
            p.tube([(s * 0.09, 0, 0.2), (s * 0.135, -0.05, 0.14), (s * 0.12, -0.1, 0.09)], [0.04, 0.036, 0.03], "wool", 6, tint)
            p.tube([(s * 0.06, -0.05, 0.05), (s * 0.095, -0.15, 0.045), (s * 0.1, -0.2, 0.06)], [0.05, 0.045, 0.042], "wool", 6, tint)
        if bow:
            for s in (-1, 1):
                p.poly([(0, -0.1, 0.23), (s * 0.06, -0.105, 0.205), (s * 0.06, -0.105, 0.26)][:: -s], "cloth_plain", bow)


def star_points(r: float, n: int = 5, inner: float = 0.42, turn: float = math.pi / 2) -> list[tuple[float, float]]:
    return [(r * (1 if i % 2 == 0 else inner) * math.cos(turn + i * math.pi / n), r * (1 if i % 2 == 0 else inner) * math.sin(turn + i * math.pi / n)) for i in range(2 * n)]


def star(p: Mesh, r: float, mat: str, tint: Tint, puffed: float = 0.0, n: int = 5) -> None:
    """Upright, facing -y, middle at the origin."""
    o = star_points(r, n)
    v = np.array([(x, 0, z) for x, z in o] + [(0, -puffed, 0)])
    p.add(v, [(i, (i + 1) % (2 * n), 2 * n) for i in range(2 * n)], mat, tint)


def crumple(p: Mesh, r: float, tint: Tint, seed: int) -> None:
    """A ball of torn wrapping paper."""
    rng = np.random.default_rng(seed)
    sides, rings = 6, 4
    v = [(r * math.sin(t) * math.cos(a) * k, r * math.sin(t) * math.sin(a) * k, max(0.0, r * 0.7 * (1 - math.cos(t) * k))) for t in np.linspace(0.05, math.pi - 0.05, rings + 1) for a in np.arange(sides) / sides * 6.283 for k in [float(rng.uniform(0.6, 1.3))]]
    faces = [(j * sides + i, j * sides + (i + 1) % sides, (j + 1) * sides + (i + 1) % sides, (j + 1) * sides + i) for j in range(rings) for i in range(sides)]
    patch(p, np.array(v), faces, "paper", [dim(tint, float(rng.uniform(0.6, 1.5))) if rng.random() < 0.65 else (0.7, 0.68, 0.62, 0) for _ in faces], smooth=False)


def slippers(p: Mesh, tint: Tint) -> None:
    """Stepped out of a moment ago: one straight, one not."""
    for x, y, yaw in ((-0.075, 0, 4), (0.085, -0.05, -24)):
        with at(p, (x, y, 0), yaw):
            puff(p, (-0.045, -0.13, 0), (0.045, 0.13, 0.03), 0.015, "wool", dim(tint, 0.7), skip="b")
            puff(p, (-0.05, -0.135, 0.02), (0.05, 0.0, 0.085), 0.035, "wool", tint, 0.006, skip="b")
            puff(p, (-0.05, -0.012, 0.06), (0.05, 0.018, 0.092), 0.014, "wool", (0.85, 0.82, 0.75, 0), skip="b")


def recorder(p: Mesh, clock: bool = True) -> None:
    """A video recorder whose clock has blinked 12:00 for years."""
    p.box((-0.21, 0, 0), (0.21, 0.28, 0.09), "plastic", srgb("#17171a", "plastic"), skip="kb")
    quad(p, -0.17, 0.045, 0.02, 0.075, "plastic", srgb("#2c2c31", "plastic"), -0.001)
    quad(p, 0.05, 0.03, 0.18, 0.07, "glass_dark", PLAIN, -0.001)
    if clock:
        for x, bars in ((0.075, "r"), (0.09, "tmbRl"), (0.115, "tblrLR"), (0.13, "tblrLR")):  # 1 2 0 0
            for c in bars:
                x0, z0, x1, z1 = {"t": (0, 0.018, 0.009, 0.02), "m": (0, 0.009, 0.009, 0.011), "b": (0, 0, 0.009, 0.002), "l": (0, 0, 0.002, 0.01), "L": (0, 0.01, 0.002, 0.02), "r": (0.007, 0, 0.009, 0.02), "R": (0.007, 0.01, 0.009, 0.02)}[c]
                quad(p, x + x0, 0.04 + z0, x + x1, 0.04 + z1, "lit", glow("#40ffb0", 2.2), -0.002)


def vase_plant(p: Mesh, rng: Rng, kind: str = "poinsettia", pot: Tint | None = None, k: float = 1.0) -> None:
    """kind: poinsettia, fern (hangs over its pot), ivy (long strands down the front)."""
    with at(p, scale=k):
        p.lathe([(0.06, 0), (0.085, 0.12), (0.09, 0.125), (0.08, 0.125), (0.075, 0.11)], "paint" if pot is None else "plastic", 9, tint=pot or srgb("#9a5a3a"))
        disc(p, (0, 0, 0.112), 0.078, "paint", srgb("#1e140e"), 8)

        def leaf(c: np.ndarray, way: np.ndarray, long: float, wide: float, tint: Tint, sag: float = 0.3) -> None:
            way = way / np.linalg.norm(way)
            side = np.cross(way, (0, 0, 1.0))
            side /= max(np.linalg.norm(side), 1e-6)
            m = c + way * long * 0.5 + (0, 0, 0.05 * long)
            e = c + way * long - (0, 0, sag * long)
            p.add(np.array([c, m - side * wide / 2, e, m + side * wide / 2, m - (0, 0, wide * 0.18)]), [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4), (4, 1, 0), (4, 2, 1), (4, 3, 2), (4, 0, 3)], "paint", np.array([dim(tint, 0.6), tint, dim(tint, 1.25), tint, dim(tint, 0.75)]), smooth=True)

        if kind == "poinsettia":
            for h in range(6):
                a = h * 2.4
                c = np.array([0.1 * math.cos(a) * (h > 0), 0.1 * math.sin(a) * (h > 0), 0.3 + 0.05 * math.sin(h * 1.7)])
                for i in range(6):
                    t = i * 1.047 + h
                    leaf(c, np.array([math.cos(t), math.sin(t), 0.16]), 0.095, 0.05, srgb("#b0181c"), 0.2)
                for i in range(3):
                    t = i * 2.1 + h * 0.7
                    leaf(c - (0, 0, 0.05), np.array([math.cos(t), math.sin(t), -0.05]), 0.12, 0.06, srgb("#28482a"), 0.35)
                ball(p, c + (0, 0, 0.012), 0.012, "paint", srgb("#c8a020"), 4, 2)
        elif kind == "fern":
            for i in range(20):
                t, up = i * 2.4, rng.uniform(0.1, 1.2)
                leaf(np.array([0, 0, 0.12]), np.array([math.cos(t), math.sin(t), up]), rng.uniform(0.2, 0.36), 0.055, dim(srgb("#3c6434"), rng.uniform(0.7, 1.3)), rng.uniform(0.2, 0.8))
        else:
            for i in range(7):
                t = -math.pi / 2 + rng.uniform(-1.5, 1.5)
                c, drop = np.array([0.08 * math.cos(t), 0.08 * math.sin(t), 0.13]), rng.uniform(0.15, 0.75)
                for j in range(max(3, int(drop / 0.07))):
                    s = j * 0.07
                    q = c + (rng.uniform(-0.03, 0.03) + 0.05 * math.cos(t) * min(1, j / 2), -0.05 * min(1, j / 2) + rng.uniform(-0.012, 0.012), 0.04 * (j < 2) - s)
                    w = rng.uniform(-1, 1)
                    leaf(q, np.array([w, -0.8, 0.1]), 0.075, 0.06, dim(srgb("#3a6236"), rng.uniform(0.6, 1.4)), 0.5)
