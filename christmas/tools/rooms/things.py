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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import plush
from drape import curtain, fall, rounder, shapes
from kit import PLAIN, TEX, Asset, Mesh, Tint, Vec, flat, srgb
from pictures import hung
from prints import SPINES, material, where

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


GRAIN = {"oak": 1, "walnut": 0}


def grained(p: Mesh, first: int) -> None:
    """Turns the wood on every face built since `first` so that its grain runs the long way of the piece, as boards are sawn: shelves, rails and mantels would else be striped across."""
    for i in range(first, len(p.faces)):
        up = GRAIN.get(p.mats[i])
        if up is None:
            continue
        q = p.uvs[i]
        wide, tall = np.ptp(q[:, 0]), np.ptp(q[:, 1])
        across, along = (wide, tall) if up else (tall, wide)
        if across > along * (2.5 if p.smooth[i] else 1.25):
            p.uvs[i] = q[:, ::-1] * (1, -1) + (0.31, 0.17)


def drift(p: Mesh, x0: float, x1: float, z0: float, z1: float, y: float, seed: float = 0.0, n: int = 9) -> None:
    """Snow blown into the corner of a pane, seen from the warm side: high on the left, thinning out along the bar."""
    u = np.linspace(0, 1, n)
    h = 0.16 * (1 - u) ** 2.4 + 0.035 + 0.02 * np.sin(u * 5 + seed) + 0.05 * np.clip(u - 0.72, 0, 1) ** 1.2
    top = z0 + np.minimum(h, 0.5 * (z1 - z0)) * (0.8 + 0.25 * math.sin(seed * 3 + 1))
    v = np.vstack([np.c_[x0 + (x1 - x0) * u, np.full(n, y), np.full(n, z0)], np.c_[x0 + (x1 - x0) * u, np.full(n, y), top]])
    ink = np.vstack([np.tile((0.34, 0.37, 0.46, 0), (n, 1)), np.tile((0.2, 0.23, 0.33, 0), (n, 1))])
    p.add(v, [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], "snow", ink, smooth=True)


DYES: dict[str, Tint] = {}


def spine_dye(name: str) -> Tint:
    """The colour of a book's cloth, as `paper` takes it, read off its back once."""
    if not DYES:
        import bpy
        im = bpy.data.images.load(str(TEX / f"{material('wares', name)}_c.png"), check_existing=True)
        w, h = im.size
        px = np.empty(w * h * im.channels, np.float32)
        im.pixels.foreach_get(px)
        px = px.reshape(h, w, -1)[..., :3]
        for n in SPINES:
            u0, v0, u1, v1 = where("wares", n, 0.15, 1)
            some = px[int(v0 * h) + 2 : int(v1 * h) - 2, int(u0 * w) + 1 : int(u1 * w) - 1].reshape(-1, 3)
            DYES[n] = srgb("#" + "".join(f"{int(np.clip(c, 0, 1) * 255):02x}" for c in np.median(some, 0)), "paper")
    return DYES[name]


def cassette(p: Mesh, x: float, y: float, w: float, z: float, deep: float, c: Tint, mat: str, own: Rng) -> None:
    """Its sleeve open at the back of the shelf; its narrow side carries a label, printed or written on."""
    p.box((x, y, 0), (x + w, y + deep, z), mat, c, skip="kb")
    lo, hi = (0.3, 0.92) if own.random() < 0.6 else (0.52, 0.94)
    quad(p, x + 0.003, z * lo, x + w - 0.003, z * hi, mat, srgb("#d8cfae" if own.random() < 0.7 else "#c8d0d4", mat), y - 0.0008)
    if own.random() < 0.65:
        for i in range(2):  # two lines of somebody's writing, running down
            u = x + w * (0.36 + 0.26 * i)
            quad(p, u, z * (lo + 0.05 + 0.2 * float(own.random())), u + 0.0022, z * (hi - 0.04), mat, srgb("#2a3a6a" if own.random() < 0.6 else "#28242a", mat), y - 0.0013)
    else:
        quad(p, x + 0.003, z * (hi - 0.12), x + w - 0.003, z * hi, mat, srgb(("#a82420", "#2a5a9a", "#c89a28")[int(own.integers(3))], mat), y - 0.0013)


def volume(p: Mesh, w: float, z: float, deep: float, c: Tint, name: str, mat: str, bound: bool = True) -> None:
    """One book standing, its left foot at the origin, its back at y 0. name: whose title it wears, one of prints.SPINES."""
    r = 0.0055 if bound else 0.0012
    u = np.linspace(0, 1, 4 if bound else 2)
    arch = r * (2 * u - 1) ** 2
    m = len(u)
    v = np.vstack([np.c_[u * w, arch, np.full(m, h)] for h in (0.0, z)])
    faces = [(i, i + 1, m + i + 1, m + i) for i in range(m - 1)]
    if name:
        u0, v0, u1, v1 = where("wares", name, w, z)
        p.add(v, faces, material("wares", name), PLAIN, np.vstack([np.c_[u0 + (u1 - u0) * u, np.full(m, h)] for h in (v0, v1)]), True)
    else:
        p.add(v, faces, mat, c, smooth=True)
        quad(p, w * 0.22, z * 0.76, w * 0.78, z * 0.84, mat, srgb("#a8884a", mat), -0.0004)  # a label stuck on it
    b, d = (0.0026, 0.004) if bound else (0.0008, 0.0)
    p.poly([(0, deep, 0), (0, r, 0), (0, r, z), (0, deep, z)], mat, dim(c, 0.92))
    p.poly([(w, r, 0), (w, deep, 0), (w, deep, z), (w, r, z)], mat, dim(c, 0.92))
    if d:  # the boards stand out over the paper
        for lo, hi in ((0, b), (w - b, w)):
            p.poly([(lo, r, z), (hi, r, z), (hi, deep, z), (lo, deep, z)], mat, c)
    p.poly([(b, r + 0.001, z - d), (w - b, r + 0.001, z - d), (w - b, deep - d, z - d), (b, deep - d, z - d)], mat, (0.9, 0.85, 0.7, 0))


def cells(p: Mesh, fn: Callable[[np.ndarray, np.ndarray], np.ndarray], nu: int, nv: int, mat: str, tint: Callable[[int, int], Tint], smooth: bool = True, metres: tuple[float, float] | None = None) -> None:
    """A sheet as Mesh.grid makes it, each cell (i across, j up) in its own colour."""
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    q = np.asarray(fn(u.ravel(), v.ravel()), float)
    n = nu + 1
    faces = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(nv) for i in range(nu)]
    uv = np.stack([u.ravel() * metres[0], v.ravel() * metres[1]], -1) if metres else None
    patch(p, q, faces, mat, [tint(i, j) for j in range(nv) for i in range(nu)], smooth, uv)


def puff(p: Mesh, lo: Vec, hi: Vec, r: float, mat: str, tint: Tint = PLAIN, plump: float = 0.0, n: int = 1, skip: str = "", shade: float = 0.0, wob: float = 0.0, seed: int = 0,
         piped: Sequence[str] = (), pipe: Tint | None = None) -> None:
    """A cushion: a box with round edges whose faces swell by `plump` metres. n: cells across the flat middle of each face. skip as in Mesh.box.
    shade: how much darker the corners' tint is toward the bottom. piped: edges with a cord sewn in, each by the letters of the two sides that meet there ("ft", "fb"), in the tint `pipe`."""
    a, b = np.asarray(lo, float), np.asarray(hi, float)
    mid, half = (a + b) / 2, (b - a) / 2
    r = min(r, half.min() * 0.98)
    # How far in from an edge the rows lie that make it round: a large one is turned in five flats, a small one in three.
    turn = np.array([0.0, 0.42, 0.73]) if r > 0.034 else np.array([0.0, 0.7])
    last = 1.4 if r <= 0.034 else 1.04
    line = [np.r_[-(h - r * turn), np.linspace(-(h - r * last) if n > 1 else 0, h - r * last if n > 1 else 0, n), (h - r * turn)[::-1]] if h > r * (last + 0.05) else -h * np.cos(np.linspace(0, math.pi, 5 if r <= 0.034 else 7)) for h in half]
    rng = np.random.default_rng(seed)
    wave = rng.uniform(0, 6.28, 3)
    corners, plain, faces, laid = [], [], [], []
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
            out[:, ax] += s * plump * np.clip(belly, 0, 1) ** 0.7
            if wob:
                out += way * (wob * np.sin(out @ np.array([9.0, 7, 8]) + wave[0]) * np.sin(out @ np.array([-6.0, 8, 5]) + wave[1]))[:, None]
            ni, nj, base = len(line[i]), len(line[j]), sum(map(len, corners))
            f = [(y * ni + x, y * ni + x + 1, (y + 1) * ni + x + 1, (y + 1) * ni + x) for y in range(nj - 1) for x in range(ni - 1)]
            across, up = (gj, gi) if ax == 1 else (gi, gj)  # cloth is laid straight over each side, so that its pattern runs on
            uv = np.stack([across.ravel() * (s if ax != 1 else -s), up.ravel()], -1)
            f = [g if side else g[::-1] for g in f]
            faces += [tuple(k + base for k in g) for g in f]
            laid += [uv[list(g)] for g in f]
            corners.append(out), plain.append(q)
    # Its sides share the corners where they meet, or every rounded edge would show a seam along its middle.
    v = np.vstack(corners)
    _, first, same = np.unique(np.round(v, 6), axis=0, return_index=True, return_inverse=True)
    v, same = v[first], same.ravel()
    t: Tint | np.ndarray = tint
    if shade:
        up = np.clip((v[:, 2] + half[2]) / (2 * half[2]), 0, 1)
        t = np.c_[np.outer(1 - shade * (1 - up), tint[:3]), np.zeros(len(v))]
    k = len(p.faces)
    p.add(v + mid, [tuple(int(same[k]) for k in f) for f in faces], mat, t, smooth=True)
    p.uvs[k:] = [u[::-1] for u in laid] if np.linalg.det(p.frames[-1][:3, :3]) < 0 else laid
    flat_ = np.vstack(plain)[first]
    for edge in piped:
        on = np.ones(len(v), bool)
        for letter in edge:
            ax = next(i for i, names in enumerate(("lr", "fk", "bt")) if letter in names)
            on &= np.abs(flat_[:, ax] - (half[ax] if letter in "rkt" else -half[ax])) < 1e-6
        along = v[on][np.argsort(flat_[on].sum(1))]
        p.tube(along[1:-1] + mid, 0.0046, mat, 6, pipe or dim(tint, 0.6), caps=False)


def cord(p: Mesh, points: Sequence[Vec], mat: str, tint: Tint, r: float = 0.0045, sides: int = 6) -> None:
    """Piping: the cord sewn into a seam."""
    p.tube(points, r, mat, sides, tint, caps=False)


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


def moulded(p: Mesh, outline: Callable[[float], Sequence[tuple[float, float]]], y: float, mat: str, tint: Tint, wide: float = 0.034, deep: float = 0.006) -> None:
    """A raised field on a door or a drawer whose face is at y: a bead, a groove, and a middle that rises out of it. outline(g): its corners (x, z), counterclockwise from the front, drawn in by g."""
    steps = ((0.0, -0.0004, 0.95), (0.006, -deep, 1.08), (0.013, -0.0008, 0.5), (wide, -deep * 0.9, 1.04))
    rows = [[(x, y + d, z) for x, z in outline(g)] for g, d, _ in steps]
    n = len(rows[0])
    v = np.array([q for row in rows for q in row])
    t = np.vstack([np.tile(dim(tint, k), (n, 1)) for *_, k in steps])
    p.add(v, [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(3) for i in range(n)], mat, t)
    p.poly(rows[-1], mat, dim(tint, 1.04))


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

HEART = [(0.0, -1.1), (0.55, -0.55), (0.98, 0.05), (0.95, 0.5), (0.62, 0.78), (0.24, 0.68), (0.0, 0.36), (-0.24, 0.68), (-0.62, 0.78), (-0.95, 0.5), (-0.98, 0.05), (-0.55, -0.55)]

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
            p.poly([(x + 0.0385 * u, -0.007, h - 0.15 + 0.0385 * q) for u, q in HEART], "paper", t)
            for sx in (-1, 1):  # and a leaf to either side of each
                p.poly([(x + sx * wide / n * 0.5 + e * sx, -0.007, h - 0.15 + g) for e, g in ((-0.03, 0.0), (0.0, -0.011), (0.0, 0.011))][::sx], "paper", dim(border[1 + (i + 1) % (len(border) - 1)], 0.8))
    base = style.get("base", PLAIN)
    spans = [(x0, x1) for x0, x1 in pairwise(xs) if not any(a <= (x0 + x1) / 2 <= b and c < 0.1 for a, c, b, _ in holes)]
    for x0, x1 in spans:
        p.box((x0, -0.014, 0), (x1, 0, 0.09), style.get("base_mat", "trim"), base, skip="kblr")
    if style.get("crown"):
        p.poly([(0, -0.07, h), (0, 0, h - 0.08), (wide, 0, h - 0.08), (wide, -0.07, h)], "trim", base)


def door(p: Mesh, tint: Tint = PLAIN, mat: str = "trim", w: float = 0.76, h: float = 2.03, ajar: float = 0, dark: bool = False, knob: str = "#caa24a") -> None:
    """In its frame, against a wall at y 0. dark: standing open on an unlit passage."""
    # Casing in three steps, mitred at its corners.
    prof = ((0.0, -0.012), (0.012, -0.018), (0.045, -0.024), (0.062, -0.022), (0.068, 0.0))
    path = lambda g: [(-w / 2 - g, 0.0), (-w / 2 - g, h + g), (w / 2 + g, h + g), (w / 2 + g, 0.0)]
    v = np.array([(x, y, z) for g, y in prof for x, z in path(g)])
    p.add(v, [(j * 4 + i, j * 4 + i + 1, j * 4 + 5 + i, j * 4 + 4 + i) for j in range(4) for i in range(3)], mat, tint)
    if dark:
        quad(p, -w / 2, 0, w / 2, h, "paint", (0.03, 0.028, 0.03, 0), -0.002)
    with at(p, (-w / 2, -0.004, 0), yaw=-ajar):
        p.box((0, -0.012, 0.01), (w, 0.02, h), mat, tint, skip="b")
        for x0, x1 in ((0.1, w / 2 - 0.05), (w / 2 + 0.05, w - 0.1)):
            for z0, z1 in ((0.2, 0.8), (0.95, 1.55), (1.68, h - 0.12)):
                moulded(p, lambda g, a=x0, b=z0, c=x1, d=z1: [(a + g, b + g), (c - g, b + g), (c - g, d - g), (a + g, d - g)], -0.012, mat, tint, 0.04, 0.007)
        with at(p, (w - 0.07, -0.012, 0.96), pitch=90):
            p.lathe([(0.032, 0), (0.028, 0.008), (0.011, 0.012), (0.012, 0.03), (0.029, 0.044), (0.021, 0.062), (0.0005, 0.065)], "chrome", 18, tint=srgb(knob, "chrome"))


def window(p: Mesh, w: float, z0: float, z1: float, frame: Tint = PLAIN, bars: tuple[int, int] = (2, 2)) -> None:
    """The far wall's own window: two sashes, the lower one a little nearer, night behind them, snow blown into the corners of the panes, a latch where they meet."""
    t, mid = 0.035, (z0 + z1) / 2
    quad(p, -w / 2, z0, w / 2, z1, "glass_dark", (0.5, 0.6, 0.9, 0), -0.002)
    for s in (-1, 1):  # casing, a stool that sticks out, an apron under it
        a, b = sorted((s * (w / 2 - 0.012), s * (w / 2 + 0.07)))
        p.bevel_box((a, -0.034, z0 - 0.03), (b, 0.0, z1 + 0.07), 0.006, "trim", frame)
    p.bevel_box((-w / 2 - 0.085, -0.04, z1 + 0.0), (w / 2 + 0.085, 0.0, z1 + 0.085), 0.006, "trim", frame)
    p.bevel_box((-w / 2 - 0.1, -0.095, z0 - 0.05), (w / 2 + 0.1, 0.0, z0 - 0.018), 0.008, "trim", frame)
    p.box((-w / 2 - 0.06, -0.022, z0 - 0.12), (w / 2 + 0.06, 0.0, z0 - 0.05), "trim", dim(frame, 0.96), skip="kt")
    for lo, hi, y in ((z0 - 0.018, mid + 0.018, -0.026), (mid - 0.018, z1, -0.012)):
        for s in (-1, 1):
            a, b = sorted((s * w / 2, s * (w / 2 - t - 0.008)))
            p.box((a, y, lo), (b, 0, hi), "trim", frame, skip="kbt")
        for z, k in ((lo, t + 0.012), (hi - 0.032, 0.032)):
            p.box((-w / 2, y, z), (w / 2, 0, z + k), "trim", frame, skip="klr")
        for i in range(1, bars[0]):
            x = -w / 2 + w * i / bars[0]
            p.box((x - 0.009, y + 0.004, lo + 0.03), (x + 0.009, 0, hi - 0.03), "trim", frame, skip="kbt")
        for j in range(1, max(1, bars[1] // 2)):
            z = lo + (hi - lo) * j / (bars[1] // 2)
            p.box((-w / 2, y + 0.004, z - 0.009), (w / 2, 0, z + 0.009), "trim", frame, skip="klr")
        for i in range(bars[0]):
            drift(p, -w / 2 + w * i / bars[0] + 0.01, -w / 2 + w * (i + 1) / bars[0] - 0.01, lo + t, hi, -0.005, i * 1.7 + lo * 3, 8)
    p.bevel_box((-0.03, -0.045, mid + 0.014), (0.03, -0.02, mid + 0.026), 0.005, "chrome", srgb("#a87c34", "chrome"))


def drape(p: Mesh, x0: float, x1: float, z0: float, z1: float, mat: str = "curtain", tint: Tint = PLAIN, folds: int = 5, deep: float = 0.035, tie: float = 0, side: int = 1, rows: int = 0, hem: Tint | None = None) -> None:
    """A curtain in folds on y 0, seen from the window. tie: how far it is drawn in at two fifths of its height, toward side (-1 left, 1 right). hem: colour of its lowest cells. Long ones hang by their own weight
    (tools/kit/drape.py); a short frill is a formula."""
    wide, tall = x1 - x0, z1 - z0
    seed = int(abs(x0 * 971 + x1 * 577 + z0 * 131 + folds * 17)) % 1000
    if tall > 0.75 and wide < 1.6:
        m = Mesh()
        x = curtain(m, x0, x1, z0, z1, mat, tint, folds=folds, deep=deep * 1.25, full=2.0, seed=seed, tied=z0 + 0.4 * tall if tie else None, tie_to=(x0 + 0.05 if side < 0 else x1 - 0.05), lean=0.012 * math.sin(seed))
        for _ in range(3 if not tie else 1):  # creases finer than its rows are wide would only break its folds
            x[1:-1] = (x[:-2] + 2 * x[1:-1] + x[2:]) / 4
        # It keeps to its place: neither into the glass nor past the wall beside it.
        x[..., 1] *= min(1.0, 0.085 / max(float(np.abs(x[..., 1]).max()), 1e-6))
        lo, hi = x[..., 0].min(1, keepdims=True), x[..., 0].max(1, keepdims=True)
        a, b = np.maximum(lo, x0 - 0.015), np.minimum(hi, x1 + 0.015)
        x[..., 0] = a + (x[..., 0] - lo) / np.maximum(hi - lo, 1e-6) * (b - a)
        nv, nu = x.shape[0] - 1, x.shape[1] - 1
        want = np.array([0, 0.05, 0.16, 0.3, 0.36, 0.42, 0.5, 0.62, 0.8, 0.94, 1] if tie else [0, 0.05, 0.22, 0.45, 0.7, 0.93, 1])
        j = np.unique(np.round(want * nv).astype(int))
        k = np.arange(nu + 1) if tie or folds < 4 else np.unique(np.round(np.linspace(0, nu, folds * 4 + 1)).astype(int))
        y = x[np.ix_(j, k)]
        rest = np.stack(np.meshgrid(k / nu * wide * 2.0, j / nv * tall), -1)
        # What light comes through comes through once on a ridge and through more cloth in a valley; its hem and its head are double.
        ridge = x[..., 1] - x[..., 1].mean(1, keepdims=True)
        tone = (0.86 - 0.24 * np.clip(ridge / (deep * 0.8), -1, 1))[np.ix_(j, k)] * np.interp(j / nv, [0, 0.05, 0.08, 0.92, 1], [0.78, 0.8, 1, 1, 0.72])[:, None]
        ink = np.outer(tone.ravel(), tint[:3])
        if hem:
            ink = np.where((np.repeat(j, len(k)) <= j[1])[:, None], np.outer(tone.ravel() * 1.2, hem[:3]), ink)
        sheets(p, y, rest, mat, np.c_[np.clip(ink, 0, 1), np.zeros(len(ink))], True)
        if tie:  # the band that holds it
            row = x[int(np.argmin(np.abs(x[:, nu // 2, 2] - (z0 + 0.4 * tall))))]
            c, a, q = row.mean(0), max(np.ptp(row[:, 0]) / 2, 0.03) + 0.004, np.linspace(0, 2 * math.pi, 9)
            p.tube(np.c_[c[0] + a * np.cos(q), c[1] + 0.045 * np.sin(q), c[2] + 0.018 * np.cos(q) * side], 0.011, "cloth_plain", 4, dim((*np.array(tint[:3]) * 0.8, 0), 1), caps=False)
        return
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 6.28, 4)
    n = folds * 4
    v_ = np.array([0, 0.2, 0.6, 0.86, 1.0]) if hem or rows > 2 else np.array([0, 0.5, 0.88, 1.0])
    u, v = (q.ravel() for q in np.meshgrid(np.linspace(0, 1, n + 1), v_))
    a = 2 * math.pi * folds * u + 0.9 * np.sin(u * 9 + ph[0]) + 0.5 * np.sin(u * 23 + ph[1]) + 0.35 * np.sin(v * 3 + ph[2])
    much = deep * (0.75 + 0.25 * np.sin(u * 11 + ph[3])) * np.interp(v, [0, 0.8, 0.88, 1], [1.25, 0.8, 0.45, 0.8])
    q = np.c_[x0 + wide * u + 0.25 * wide / folds * 0.3 * np.cos(a) * (1.2 - v), much * -np.sin(a), z0 + tall * v + 0.008 * np.sin(a * 0.5 + 1) * (1 - v)]
    tone = (0.86 + 0.16 * np.sin(a + 0.4)) * np.interp(v, [0, 0.8, 0.88, 1], [1, 1, 0.7, 0.9])
    ink = np.outer(tone, tint[:3])
    if hem:
        ink = np.where((v < 0.1)[:, None], np.outer(tone * 1.1, hem[:3]), ink)
    k = n + 1
    p.add(q, [(j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i) for j in range(len(v_) - 1) for i in range(n)], mat, np.c_[np.clip(ink, 0, 1), np.zeros(len(ink))], np.c_[u * wide * 1.8, v * tall], True)


def rod(p: Mesh, x0: float, x1: float, z: float, tint: Tint = PLAIN, mat: str = "metal") -> None:
    if mat == "metal":  # brass, or painted, but never raw: it has a sheen
        mat, tint = "chrome", (*(min(1.0, c * 0.6) for c in tint[:3]), 0)
    p.tube([(x0 - 0.03, 0, z), (x1 + 0.03, 0, z)], 0.012, mat, 12, tint, caps=False)
    for s, x in ((-1, x0 - 0.03), (1, x1 + 0.03)):
        with at(p, (x, 0, z), pitch=0, roll=90 * s):
            p.lathe([(0.012, 0), (0.0205, 0.003), (0.0205, 0.011), *lean(rounded([(0.0095, 0.018), (0.0245, 0.034), (0.0275, 0.046), (0.0185, 0.063), (0.0005, 0.075)], 4), 0.0012)], mat, 14, tint=tint)


def doily(p: Mesh, r: float, z: float = 0.002, wide: float = 1.0, sides: int = 20, tint: Tint = PLAIN) -> None:
    """Crochet, cut out of the palette's lace round the middle of one of its flowers. wide: how much longer it is along x."""
    n = sides
    a = np.arange(n) / n * 2 * math.pi
    rr = np.where(np.arange(n) % 2, r, r * 0.93)
    v = np.vstack([[(0, 0, z)], np.c_[rr * np.cos(a) * wide, rr * np.sin(a), np.full(n, z)]])
    p.add(v, [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)], "lace", tint, v[:, :2] + 0.06)


def tablecloth(p: Mesh, x0: float, y0: float, x1: float, y1: float, z: float, drop: float, mat: str, tint: Tint, seed: int = 0, cell: float = 0.085, stiff: float = 0.2) -> np.ndarray:
    """Laid over a table whose top reaches from x0, y0 to x1, y1 at height z, and hanging `drop` over all its edges, in folds at the corners. Wide cells where it lies flat, narrow ones where it falls. Gives where it lies."""
    rng = np.random.default_rng(seed)

    def lines(a: float, b: float) -> np.ndarray:
        n = max(3, round((b - a) / (cell * 1.25)))
        out = np.linspace(0, drop, 5)[1:]
        return np.r_[a - out[::-1], a - 0.004, a + 0.035, np.linspace(a + 0.035, b - 0.035, n + 1)[1:-1], b - 0.035, b + 0.004, b + out]

    xs, ys = lines(x0, x1), lines(y0, y1)
    rest = np.stack(np.meshgrid(xs, ys), -1)
    q = np.concatenate([rest, np.full((*rest.shape[:2], 1), z + 0.012)], -1)
    lift = np.maximum(np.maximum(x0 - q[..., 0], q[..., 0] - x1), np.maximum(y0 - q[..., 1], q[..., 1] - y1)).clip(0)
    q[..., 2] -= lift * 0.35
    q[..., :2] += rng.normal(0, 0.002, q.shape[:2] + (2,))
    board = np.array([(a, b, c) for c in (z - 0.5, z) for a, b in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
    x = fall(q, rest, np.zeros(q.shape[:2], bool), onto=(board, [(4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]), seconds=1.3, stiff=stiff, thick=0.003, rub=0.8, seed=seed)
    inner = (q[..., 0] > x0 - 0.001) & (q[..., 0] < x1 + 0.001) & (q[..., 1] > y0 - 0.001) & (q[..., 1] < y1 + 0.001)
    x[..., 2] = np.where(inner, z + 0.002, x[..., 2])  # on the board it lies as flat as it was ironed
    way = np.cross(np.gradient(x, axis=1), np.gradient(x, axis=0))
    way /= np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-9)
    tone = np.where(inner, 1.0, 0.93 + 0.08 * np.sin(np.arctan2(way[..., 1], way[..., 0]) * 2))
    # What lies flat is one face, round the edge of it.
    nv, nu = x.shape[:2]
    a, b, m = 5, nu - 6, nv - 6
    faces = [(j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i) for j in range(nv - 1) for i in range(nu - 1) if not (a <= i < b and a <= j < m)]
    faces.append((*(a * nu + i for i in range(a, b)), *(j * nu + b for j in range(a, m)), *(m * nu + i for i in range(b, a, -1)), *(j * nu + a for j in range(m, a, -1))))
    p.add(x.reshape(-1, 3), faces, mat, np.c_[np.clip(np.outer(tone.ravel(), tint[:3]), 0, 1), np.zeros(tone.size)], rest.reshape(-1, 2), True)
    return x


# --- Seats

def cloth_of(name: str) -> tuple[str, Tint, Tint]:
    """Material, tint of the body, tint of what is piped or worn. The flowered ones are brocade and chintz: woven like the wallpapers of the time, and so of their stuff."""
    return {
        "floral": ("wallpaper", (0.4, 0.33, 0.27, 0), (0.2, 0.1, 0.08, 0)),
        "rose": ("wallpaper_small", (0.42, 0.25, 0.26, 0), (0.22, 0.09, 0.1, 0)),
        "sage": ("wallpaper", (0.22, 0.32, 0.24, 0), (0.1, 0.15, 0.1, 0)),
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


def sheets(p: Mesh, x: np.ndarray, rest: np.ndarray, mat: str, tint: Tint | np.ndarray | Callable[[int, int], Tint], hanging: bool = False) -> None:
    """A fallen cloth, one side of it (drape.sheet makes both and an edge: twice as dear). tint: one for all, one for each corner, or fn(i, j) for each cell. hanging: seen from -y only, so where a fold turns its back
    that way it is that side which is drawn. Never both: light would have to come through it twice, and it would be black."""
    nv, nu = x.shape[:2]
    grid = lambda nv, nu: [(j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i) for j in range(nv - 1) for i in range(nu - 1)]
    if callable(tint):  # each cell keeps its colour, into however many it is cut
        x, rest, cell = rounder(x, rest, np.stack(np.meshgrid(np.arange(nu), np.arange(nv)), -1).astype(float), mm=2.0)
        nv, nu = x.shape[:2]
        at_ = lambda j, i: ((cell[j, i] + cell[j + 1, i + 1]) / 2).astype(int)
        patch(p, x.reshape(-1, 3), grid(nv, nu), mat, [tint(*map(int, at_(j, i))) for j in range(nv - 1) for i in range(nu - 1)], True, rest.reshape(-1, 2))
        return
    if np.ndim(tint) == 2:
        x, rest, tint = rounder(x, rest, tint, mm=3.0 if hanging else 1.5)
        tint = tint.reshape(-1, tint.shape[-1])
    else:
        x, rest = rounder(x, rest, mm=3.0 if hanging else 1.5)
    nv, nu = x.shape[:2]
    q, v, uv = grid(nv, nu), x.reshape(-1, 3), rest.reshape(-1, 2)
    away = np.cross(x[1:, 1:] - x[:-1, :-1], x[1:, :-1] - x[:-1, 1:]).reshape(-1, 3)[:, 1] > 0 if hanging else np.zeros(len(q), bool)
    p.add(v, [k for k, a in zip(q, away) if not a], mat, tint, uv, True)
    if away.any():
        p.add(v, [k[::-1] for k, a in zip(q, away) if a], mat, tint, uv, True)


def rolled_arm(p: Mesh, s: int, wide: float, deep: float, mat: str, t: Tint, dark: Tint, foot: float = 0.03) -> None:
    """The arm of a sofa at x = s * wide / 2: straight below, rolled outward above, padded, its front a flat piece with a cord round it. 0.2 across."""
    c, z, r = s * (wide / 2 - 0.09), 0.55, 0.112
    a = np.radians(np.linspace(-62, 238, 19))
    roll = [(c + s * r * math.cos(q) * 1.06, z + r * math.sin(q)) for q in a]
    line = np.array([(c + s * 0.052, foot), (c + s * 0.05, 0.3), *roll, (c - s * 0.062, 0.36), (c - s * 0.066, foot)])  # from the outside over the top to the seat
    y0, y1 = -deep / 2 + 0.012, deep / 2 - 0.06
    ys = [(y0, 0.965), (y0 + 0.028, 1.0), (y0 + 0.36, 1.03), (y0 + 0.62, 1.03), (y1, 1.0)]  # it swells a little between its ends
    mid = np.array([c, 0.44])
    rows = np.vstack([np.c_[mid[0] + (line[:, 0] - mid[0]) * k, np.full(len(line), y), mid[1] + (line[:, 1] - mid[1]) * (k if y > y0 else 0.985)] for y, k in ys])
    m = len(line)
    faces = [(j * m + i, (j + 1) * m + i, (j + 1) * m + i + 1, j * m + i + 1) for j in range(len(ys) - 1) for i in range(m - 1)]
    p.add(rows, faces if s > 0 else [f[::-1] for f in faces], mat, np.c_[np.outer(np.interp(rows[:, 2], [0, 0.5, 0.67], [0.72, 0.95, 1.06]), t[:3]), np.zeros(len(rows))], smooth=True)
    front = rows[:m]
    p.poly(front if s > 0 else front[::-1], mat, dim(t, 0.86))
    cord(p, front + (0, -0.002, 0), mat, dark, 0.0055)


def sofa(p: Mesh, rng: Rng, cloth: str = "floral", seats: int = 3, wide: float = 2.05, style: str = "rolled", flowers: int = 0, fine: int = 3) -> None:
    """style: rolled (skirt, fat round arms), square (loose cushions, thick arms), wood (the seventies one: oak arms and rails). fine: cells across a cushion; 6 where one can walk up to it."""
    mat, t, dark = cloth_of(cloth)
    deep, seat, top = 0.9, 0.44, 0.86
    first = len(p.faces)
    arm = {"rolled": 0.2, "square": 0.2, "wood": 0.09}[style]
    x0, x1 = -wide / 2 + arm, wide / 2 - arm
    if style == "wood":
        oak = (0.44, 0.36, 0.3, 0)
        for s in (-1, 1):
            x = s * (wide / 2 - arm / 2)
            p.bevel_box((x - 0.05, -deep / 2, 0.55), (x + 0.05, deep / 2 - 0.1, 0.61), 0.018, "oak", oak)
            for y in (-deep / 2 + 0.08, deep / 2 - 0.2):
                p.bevel_box((x - 0.035, y - 0.04, 0), (x + 0.035, y + 0.04, 0.56), 0.01, "oak", oak)
            p.bevel_box((x - 0.03, -deep / 2 + 0.06, 0.2), (x + 0.03, deep / 2 - 0.14, 0.27), 0.01, "oak", oak)
        p.bevel_box((x0 - 0.05, -deep / 2 + 0.03, 0.17), (x1 + 0.05, -deep / 2 + 0.07, 0.28), 0.01, "oak", oak)
    else:
        for s in (-1, 1):
            a, b = sorted((s * wide / 2, s * (wide / 2 - arm)))
            if style == "rolled":
                rolled_arm(p, s, wide, deep, mat, t, dark)
            else:
                puff(p, (a, -deep / 2 + 0.02, 0.06), (b, deep / 2 - 0.05, 0.62), 0.07, mat, t, 0.02, 2, skip="bk", shade=0.25)
                e = a + 0.022, b - 0.022
                cord(p, [(e[0], -deep / 2 + 0.036, 0.08), (e[0], -deep / 2 + 0.036, 0.56), *((e[0] + 0.035 * (1 - math.cos(q)), -deep / 2 + 0.035, 0.565 + 0.035 * math.sin(q)) for q in np.linspace(0.3, math.pi / 2, 4)), *((e[1] - 0.035 * (1 - math.sin(q)), -deep / 2 + 0.035, 0.565 + 0.035 * math.cos(q)) for q in np.linspace(0, math.pi / 2 - 0.3, 4)), (e[1], -deep / 2 + 0.036, 0.56), (e[1], -deep / 2 + 0.036, 0.08)], mat, dark)
        if style == "rolled":  # the rail, a cord, and a skirt with a pleat at each end and between the cushions
            y = -deep / 2 + 0.04
            quad(p, x0 - 0.02, 0.17, x1 + 0.02, 0.29, mat, dim(t, 0.9), y)
            cord(p, [(x0, y - 0.004, 0.175), (0, y - 0.004, 0.172), (x1, y - 0.004, 0.175)], mat, dark)
            xs, ys = [x0 - 0.03], [0.0]
            for i in range(1, seats):
                x = x0 + (x1 - x0) * i / seats
                xs += [x - 0.045, x - 0.004, x + 0.004, x + 0.045]
                ys += [-0.004, 0.022, 0.022, -0.004]
            xs, ys = np.r_[xs, x1 + 0.03], np.r_[ys, 0.0]
            m = len(xs)
            v = np.vstack([np.c_[xs, y - 0.012 + ys, np.full(m, 0.015)], np.c_[xs, y + ys * 0.3, np.full(m, 0.175)]])
            shade_ = np.where(np.tile(ys, 2) > 0.01, 0.5, 0.92) * np.repeat((0.85, 1.0), m)
            p.add(v, [(i, i + 1, m + i + 1, m + i) for i in range(m - 1)], mat, np.c_[np.outer(shade_, t[:3]), np.zeros(2 * m)])
        else:
            puff(p, (x0 - 0.02, -deep / 2 + 0.035, 0.09), (x1 + 0.02, 0.1, 0.29), 0.02, mat, dim(t, 0.88), skip="bklr")
            for s in (-1, 1):
                for y in (-deep / 2 + 0.09, deep / 2 - 0.09):
                    p.lathe([(0.02, 0), (0.03, 0.09)], "walnut", 6, (s * (wide / 2 - 0.09), y, 0))
    each = (x1 - x0) / seats
    last = style == "wood"
    for i in range(seats):
        a, b = x0 + each * i + 0.002, x0 + each * (i + 1) - 0.002
        sag = float(rng.uniform(-0.012, 0.006))
        ends = "" if last else ("l" if i == 0 else "") + ("r" if i == seats - 1 else "")
        tone = dim(t, float(rng.uniform(0.95, 1.05)))
        puff(p, (a, -deep / 2 + 0.004, 0.27), (b, deep / 2 - 0.2, seat + sag), 0.052, mat, tone, 0.026, fine, skip="bk" + ends, shade=0.2, wob=0.007, seed=i, piped=("ft", "fb"), pipe=dark)
        with at(p, (0, deep / 2 - 0.2, seat - 0.02), pitch=-9):
            tall = top - seat + 0.06 + sag
            puff(p, (a, -0.1, 0), (b, 0.1, tall), 0.065, mat, dim(t, float(rng.uniform(0.95, 1.05))), 0.042, fine, skip="bk" + ends, shade=0.15, wob=0.009, seed=7 + i, piped=("ft",), pipe=dark)
    puff(p, (-wide / 2 + 0.03, deep / 2 - 0.14, 0.05), (wide / 2 - 0.03, deep / 2, top - 0.05), 0.04, mat, dim(t, 0.85), skip="b")
    SEATS[:] = [(p.frames[-1].copy(), range(first, len(p.faces)))]
    if flowers:
        def place(u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
            k = rng.random()
            x = x0 + (x1 - x0) * u
            if k < 0.42:  # backs
                lean = math.radians(9)
                z = 0.08 + v * 0.36
                return np.array([x, deep / 2 - 0.2 - 0.14 * math.cos(lean) + z * math.sin(lean), seat - 0.02 + z * math.cos(lean)]), np.array([0, -math.cos(lean), 0.16])
            if k < 0.75:
                return np.array([x, -deep / 2 + 0.05 + v * 0.45, seat + 0.02]), np.array([0, 0, 1.0])
            s = 1 if rng.random() < 0.5 else -1
            ang = rng.uniform(0.4, 2.7)
            return np.array([s * (wide / 2 - 0.09) + 0.124 * math.cos(ang), -deep / 2 + 0.05 + v * 0.6, 0.55 + 0.119 * math.sin(ang)]), np.array([math.cos(ang), 0, math.sin(ang)])
        blossoms(Mesh(), place, flowers, rng, 0.034, FLOWERS[cloth])  # the pattern is woven now; only the dice are still thrown, for all that is placed after


SEATS: list[tuple[np.ndarray, range]] = []
"""The sofa built last: the frame it stands in and its faces, for whatever is thrown over it."""


def afghan(p: Mesh, x: float, wide: float, colours: Sequence[str], deep: float = 0.9, top: float = 0.92, front: float = 0.42, seat: bool = True, kind: str = "granny") -> None:
    """kind: granny, or knitted otherwise: stripes, plaid, chevron, band (a railway's grey blanket), rib, wine (ribbed too). Granny squares crocheted together, each as broad as a hand, thrown over the back of the sofa that was built last (as `sofa` makes it) at x, and hanging down its front."""
    path = [(deep / 2 + 0.05, top - 0.3), (deep / 2 + 0.05, top + 0.1), (deep / 2 - 0.09, top + 0.15), (deep / 2 - 0.27, top + 0.08), (deep / 2 - 0.42, top - 0.2)]
    path += [(deep / 2 - 0.47, 0.6), (deep / 2 - 0.55 - front * 0.55, 0.56)] if seat else [(deep / 2 - 0.44, top - 0.42)]
    q = np.array(path)
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    nu, nv = max(8, round(wide / 0.066)), max(8, round(run[-1] / 0.066))
    dye = [srgb(c, "wool") for c in colours]
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    start = np.stack([x + wide / 2 - wide * u + 0.07 * v * (0.4 + u), np.interp(v * run[-1], run, q[:, 0]) + 0.02 * u, np.interp(v * run[-1], run, q[:, 1]) + 0.015 * np.sin(u * 5 + v * 4)], -1)
    rest = np.stack([u * wide * 1.06, v * run[-1] * 1.05], -1)
    y = start
    for m, faces in SEATS:
        if np.allclose(m, p.frames[-1]):
            corners, f = shapes(p, faces)
            if np.linalg.det(m[:3, :3]) < 0:  # in a room built the other way round its faces were turned over, and here are looked at from within
                f = [q[::-1] for q in f]
            y = fall(start, rest, np.zeros(u.shape, bool), onto=(corners, f), wall=deep / 2 + 0.045, seconds=1.4, stiff=0.12, rub=0.8, thick=0.009, seed=4)
    # It fell in cells of a finger's length; its stitches want half of that.
    y, rest = finer(y), finer(rest)
    edge = np.minimum(np.arange(y.shape[1]), np.arange(y.shape[1])[::-1])
    y[..., 2] += 0.004 * np.cos(np.arange(y.shape[1]) * math.pi / 2)[None] * (edge > 0)

    def hue(i: int, j: int) -> Tint:  # squares of four cells: dark joins, a coloured ring, a bright heart; every other one the other way about
        a, b = i % 4, j % 4
        if a == 3 or b == 3 or i == 0 or j == 0:
            return dim(dye[0], 1.0 if (i + j) % 2 else 1.25)
        s = (i // 4 * 2 + j // 4 * 3) % (len(dye) - 2)
        if (a, b) == (1, 1):
            return dye[1] if (i // 4 + j // 4) % 2 else dye[2 + (s + 2) % (len(dye) - 2)]
        return dim(dye[2 + s], 1.0 if (a + b) % 2 else 0.84)

    nv, nu = y.shape[0] - 1, y.shape[1] - 1

    def woven(i: int, j: int) -> Tint:
        if kind == "stripes":
            return dim(dye[j // 3 % len(dye)], 1.0 if j % 3 else 0.86)
        if kind == "chevron":
            return dim(dye[(j + abs(i % 8 - 4)) // 2 % len(dye)], 1.0 if (i + j) % 2 else 0.92)
        if kind == "band":
            return dye[1] if j in (3, 4, nv - 5, nv - 4) else dye[2] if j in (2, 5, nv - 6, nv - 3) else dim(dye[0], 1.0 if (i + j) % 2 else 0.94)
        if kind in ("rib", "wine"):
            return dim(dye[0] if i % 4 else dye[1], (1.0, 1.06, 1.0, 0.9)[i % 4])
        a, b = i % 7, j % 7  # plaid: where two bars cross it is darkest
        return dye[2] if a == 5 or b == 5 else dim(dye[1] if (a < 2) != (b < 2) else dye[0], 0.62 if a < 2 and b < 2 else 1.0)

    sheets(p, y, rest, "wool", hue if kind == "granny" else woven)
    if kind in ("plaid", "band", "stripes"):  # its fringe
        for i in range(nu):
            a, b = y[-1, i], y[-1, i + 1]
            way = (y[-1, i] - y[-2, i]) * 0.9 + (0, 0, -0.012)
            m = a * 0.45 + b * 0.55
            p.poly([a + (b - a) * 0.12 + way, a + (b - a) * 0.75 + way * 1.1, m + (b - a) * 0.25, m - (b - a) * 0.25], "wool", dim(dye[i % 2 * (len(dye) - 1)], 0.9))


def pillow(p: Mesh, size: float, mat: str, tint: Tint, seed: int = 0) -> None:
    """Standing on its edge, face toward -y: fat in the middle, pinched at its corners, dented at the top where somebody set it straight, creases running in from its corners, a cord sewn round its edge."""
    own = np.random.default_rng(seed + 5)
    ph = own.uniform(0, 6.28, 3)

    def f(u: np.ndarray, v: np.ndarray, s: float) -> np.ndarray:
        a, b = u * 2 - 1, v * 2 - 1
        pinch = 1 - 0.11 * (1 - np.abs(a) ** 3) * np.abs(b) ** 3 - 0.11 * (1 - np.abs(b) ** 3) * np.abs(a) ** 3
        thick = 0.088 * ((1 - a**2) * (1 - b**2)).clip(0) ** 0.42
        crease = 0.007 * np.sin(np.arctan2(b, a) * 8 + ph[0]) * (a**2 + b**2) * (1 - np.maximum(np.abs(a), np.abs(b)) ** 6)
        dent = 0.05 * np.exp(-((a - 0.06) ** 2) / 0.09) * np.clip((b + 0.1) / 1.1, 0, 1) ** 1.6
        z = (b * pinch + 1) * size / 2 - dent * size / 0.42
        return np.c_[a * size / 2 * pinch * s, -(thick + crease) * s * (1 - 5 * dent) + 0.012 * np.sin(b * 2.2 + seed), z]

    line = np.array([0, 0.018, 0.06, 0.13, 0.22, 0.33, 0.45, 0.56, 0.68, 0.79, 0.88, 0.945, 0.984, 1])
    for s in (1, -1):
        q = lambda u, v, s=s: f(np.interp(u, np.linspace(0, 1, 14), line), np.interp(v, np.linspace(0, 1, 14), line), s)
        n = 13 if s > 0 else 6
        k = len(p.faces)
        p.grid(q, n, n, mat, tint)
        for i in range(k, len(p.faces)):  # its cloth is cut straight, whatever is stuffed into it
            p.uvs[i] = p.uvs[i] * (s, 1)
    t = np.linspace(0, 1, 11)[:-1]
    edge = np.vstack([np.c_[t, t * 0], np.c_[t * 0 + 1, t], np.c_[1 - t, t * 0 + 1], np.c_[t * 0, 1 - t], [(0, 0)]])
    cord(p, f(edge[:, 0], edge[:, 1], 1), "cloth_plain", dim((*np.array(tint[:3]) * 0.6, 0), 1) if mat == "cloth_plain" else (0.42, 0.2, 0.18, 0), 0.0055, 5)


def beanbag(p: Mesh, tint: Tint, seed: int = 0, r: float = 0.46) -> None:
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 6.28, 3)
    sides, rings = 28, 13
    line = np.linspace(0, 1, 9)
    rad_, tall = [0, 0.8, 1.0, 1.02, 0.95, 0.8, 0.58, 0.3, 0], [0, 0.0, 0.07, 0.17, 0.29, 0.4, 0.48, 0.53, 0.54]
    smooth = rounded([(r_ + 1e-3, z_) for r_, z_ in zip(rad_, tall)], 5)
    line, rad_, tall = np.linspace(0, 1, len(smooth)), [q[0] for q in smooth], [max(0.0, q[1]) for q in smooth]

    def f(u: np.ndarray, v: np.ndarray) -> np.ndarray:  # a slumped drop, its top leaning back, the hollow of a sitter in front
        a = u * 2 * math.pi
        rad = r * np.interp(v, line, rad_) * (1 + 0.04 * np.sin(3 * a + ph[0]) + 0.035 * np.sin(7 * a + 9 * v + ph[1]))
        z = np.interp(v, line, tall) * r / 0.46 + 0.012 * np.sin(5 * a + ph[2]) * (v > 0.3)
        x, y = rad * np.cos(a), rad * np.sin(a) + 0.2 * r * np.clip(v - 0.35, 0, 1) / 0.65
        dent = 0.2 * np.exp(-((x + 0.02) ** 2 + (y + 0.13) ** 2) / 0.055) * (v > 0.4)
        return np.c_[x, y, np.maximum(z - dent, 0)]

    cells(p, f, sides, rings, "cloth_plain", lambda i, j: dim(tint, 1.12 if (i // 4) % 2 else 0.9), True)


def chair(p: Mesh, style: str = "windsor", mat: str = "oak", tint: Tint = PLAIN, seat: Tint | None = None) -> None:
    """windsor: bowed back with spindles; queen: the dining room's, with a splat and a padded seat; ladder: three slats."""
    z = 0.45
    if style == "windsor":
        # A seat hollowed for whoever sits in it, wider in front, its edge round.
        n = 24
        a = np.arange(n) / n * 2 * math.pi
        rim = np.c_[0.212 * np.cos(a) * (1 - 0.06 * np.sin(a)), 0.2 * np.sin(a)]
        rows = [np.c_[rim * k, np.full(n, z + h)] for k, h in ((0.86, -0.036), (1.0, -0.016), (0.97, 0.0), (0.7, -0.009), (0.3, -0.013))]
        v = np.vstack([*rows, [(0, 0, z - 0.013)]])
        v[:, 2] -= 0.004 * np.clip(-v[:, 1] / 0.2, 0, 1) * (np.arange(len(v)) >= 2 * n)
        p.add(v, [*((j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(4) for i in range(n)), *((4 * n + i, 4 * n + (i + 1) % n, 5 * n) for i in range(n))], mat, tint, v[:, :2], True)
        for sx in (-1, 1):
            for sy in (-1, 1):
                f = np.array([(0.13, 0.13, z - 0.028), (0.139, 0.14, z * 0.8), (0.152, 0.156, z * 0.58), (0.168, 0.174, z * 0.36), (0.2, 0.21, 0)]) * (sx, sy, 1)
                p.tube(f, [0.0125, 0.0135, 0.0212, 0.0125, 0.0095], mat, 9, tint, caps=False)
            p.tube([(sx * 0.164, -0.17, z * 0.42), (sx * 0.164, 0, z * 0.43), (sx * 0.164, 0.17, z * 0.42)], [0.007, 0.0115, 0.007], mat, 6, tint, caps=False)
        p.tube([(-0.164, 0, z * 0.43), (0, 0, z * 0.43), (0.164, 0, z * 0.43)], [0.007, 0.0115, 0.007], mat, 6, tint, caps=False)
        bow_ = [(0.2014 * math.cos(t) * float(np.interp(math.sin(t), (0, 0.12, 0.45), (0.71, 0.86, 1))), 0.13 + 0.07 * math.sin(t) ** 0.8, z - 0.006 + 0.506 * math.sin(t) ** 0.7) for t in np.r_[0.0, np.linspace(0.08, math.pi - 0.08, 17), math.pi]]
        p.tube(bow_, 0.0125, mat, 7, tint, caps=False)
        for x in np.linspace(-0.13, 0.13, 6):
            s = math.sin(math.acos(max(-1, min(1, x / 0.201))))
            top, back = 0.5 * s**0.7, 0.13 + 0.07 * s**0.8
            p.tube([(x * 0.75, 0.148, z - 0.012), (x * 0.86, 0.148 + (back - 0.148) * 0.35, z + top * 0.35), (x, back, z + top)], [0.006, 0.008, 0.005], mat, 6, tint, caps=False)
        return
    for sx in (-1, 1):
        if style == "queen":  # knee and foot
            p.tube([(sx * 0.198, -0.19, z - 0.03), (sx * 0.211, -0.207, z * 0.8), (sx * 0.194, -0.191, 0.1), (sx * 0.203, -0.208, 0.016), (sx * 0.203, -0.208, 0.0)], [0.027, 0.028, 0.012, 0.022, 0.018], mat, 7, tint, caps=False)
        else:
            p.tube([(sx * 0.2, -0.19, z - 0.03), (sx * 0.203, -0.2, z * 0.5), (sx * 0.2, -0.2, 0.012), (sx * 0.2, -0.2, 0)], [0.02, 0.0205, 0.014, 0.012], mat, 8, tint, caps=False)
        top = 0.17 if style == "queen" else 0.192
        p.tube([(sx * 0.185, 0.255, 0), (sx * 0.185, 0.2, z), (sx * 0.196, 0.226, 0.7), (sx * 0.196, 0.246, 0.86), (sx * top, 0.27, 1.0 if style == "queen" else 1.02)], [0.014, 0.02, 0.018, 0.0165, 0.01], mat, 7, tint, caps=style != "queen")
    p.box((-0.2, -0.2, z - 0.075), (0.2, 0.2, z - 0.02), mat, tint, skip="bt")
    if style != "queen":  # rungs
        for y, h in ((-0.2, 0.2), (0.228, 0.24)):
            p.tube([(-0.2, y, h), (0, y, h), (0.2, y, h)], [0.0075, 0.0105, 0.0075], mat, 6, tint, caps=False)
        for sx in (-1, 1):
            p.tube([(sx * 0.2, -0.2, 0.15), (sx * 0.194, 0.02, 0.15), (sx * 0.186, 0.238, 0.15)], [0.0075, 0.0105, 0.0075], mat, 6, tint, caps=False)
    puff(p, (-0.225, -0.22, z - 0.03), (0.225, 0.2, z + 0.035), 0.03, "cloth_plain" if seat else mat, seat or tint, 0.016 if seat else 0.002, 1, skip="b", piped=("ft", "fb") if seat else ())
    if style == "queen":
        u = np.linspace(-1, 1, 11)
        lo, hi = 0.935 + 0.008 * np.cos(u * 2 * math.pi), 0.992 + 0.024 * np.cos(u * math.pi) + 0.024 * np.cos(u * 2 * math.pi + math.pi) * (1 - np.abs(u) ** 6)
        bend = 0.264 + 0.02 * (1 - u**2)
        front = np.vstack([np.c_[0.2 * u, bend - 0.013, lo], np.c_[0.2 * u, bend - 0.019, (lo + hi) / 2], np.c_[0.2 * u, bend - 0.013, hi]])  # a crest bent to a back, and rounded
        rear = front + (0, 0.024, 0)
        m = 11
        f = [(j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i) for j in range(2) for i in range(10)]
        p.add(front, f, mat, tint, smooth=True)
        p.add(rear, [(i + 1, i, 2 * m + i, 2 * m + i + 1) for i in range(10)], mat, tint, smooth=True)
        for row, turn in ((0, -1), (2, 1)):
            q = np.vstack([front[row * m : row * m + m], rear[row * m : row * m + m]])
            p.add(q, [(i, i + 1, m + i + 1, m + i)[::turn] for i in range(10)], mat, dim(tint, 1.06), smooth=True)
        half = lambda s: np.interp(s, [0, 0.1, 0.22, 0.42, 0.6, 0.76, 0.9, 1.0], [0.052, 0.046, 0.034, 0.06, 0.077, 0.052, 0.045, 0.05])  # a vase
        for turn, off in ((1, -0.006), (-1, 0.006)):
            s = np.linspace(0, 1, 9)
            y = np.interp(s, [0, 0.5, 1.0], [0.205, 0.222, 0.268]) + off
            v = np.vstack([np.c_[-half(s), y, 0.465 + 0.48 * s], np.c_[half(s), y, 0.465 + 0.48 * s]])
            p.add(v, [(i, 9 + i, 10 + i, i + 1)[::turn] for i in range(8)], mat, dim(tint, 0.95), np.c_[v[:, 0], v[:, 2]], True)
    else:
        for k in (0.6, 0.75, 0.9):  # slats bent to a back
            y = np.interp(k, [0.45, 0.7, 0.86, 1.0], [0.2, 0.226, 0.246, 0.27])
            u = np.linspace(-1, 1, 7)
            top = 0.07 - 0.012 * u**2
            for side in (1, -1):
                v = np.vstack([np.c_[0.19 * u, y + 0.022 * (1 - u**2) - side * 0.007, np.full(7, k)], np.c_[0.19 * u, y + 0.022 * (1 - u**2) - side * 0.007, k + top]])
                p.add(v, [(i, i + 1, 8 + i, 7 + i)[::side] for i in range(6)], mat, tint, smooth=True)
            for h, turn, tone in ((k + top, 1, 1.1), (np.full(7, k), -1, 0.8)):
                v = np.vstack([np.c_[0.19 * u, y + 0.022 * (1 - u**2) - 0.007, h], np.c_[0.19 * u, y + 0.022 * (1 - u**2) + 0.007, h]])
                p.add(v, [(i, i + 1, 8 + i, 7 + i)[::turn] for i in range(6)], mat, dim(tint, tone))


# --- Tables, cupboards

def table(p: Mesh, w: float, d: float, h: float, mat: str = "oak", tint: Tint = PLAIN, shelf: bool = False, legs: str = "square", over: float = 0.04) -> None:
    p.bevel_box((-w / 2, -d / 2, h - 0.035), (w / 2, d / 2, h), 0.012, mat, tint)
    p.box((-w / 2 + over, -d / 2 + over, h - 0.11), (w / 2 - over, d / 2 - over, h - 0.034), mat, dim(tint, 0.9), skip="bt")
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = sx * (w / 2 - over - 0.03), sy * (d / 2 - over - 0.03)
            if legs == "turned":
                k = h - 0.04
                p.lathe([(0.014, 0), (0.022, 0.035), (0.016, 0.07), (0.032, k * 0.4), (0.019, k * 0.52), (0.031, k * 0.57), (0.026, k * 0.62), (0.033, k * 0.66), (0.033, k)], mat, 6, (x, y, 0), tint)
            else:  # tapered toward the foot
                a, b = 0.028, 0.019 if not shelf else 0.026
                v = [(x + p_ * k, y + q * k, z) for z, k in ((0, b), (h - 0.034, a)) for p_, q in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                p.add(np.array(v), [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)], mat, tint)
    if shelf:
        p.box((-w / 2 + over, -d / 2 + over, 0.14), (w / 2 - over, d / 2 - over, 0.165), mat, tint)


def panel(p: Mesh, x0: float, z0: float, x1: float, z1: float, mat: str = "oak", tint: Tint = PLAIN, arch: bool = False, knob: int = 0, y: float = 0) -> None:
    """A cupboard door on a front at y: raised, with a sunk line round its middle field, arched if asked. knob: -1 left, 1 right, 0 none."""
    p.box((x0, y - 0.018, z0), (x1, y, z1), mat, dim(tint, 1.05), skip="k")
    m = min(0.05, (x1 - x0) * 0.17, (z1 - z0) * 0.2)
    a, b, c, e = x0 + m, x1 - m, z0 + m, z1 - m
    k, rise = (x1 - x0) * 0.5, min(0.05, (z1 - z0) * 0.1) if arch else 0

    def field(g: float) -> list[tuple[float, float]]:
        g = min(g, (e - c) * 0.3)
        top = [((a + b) / 2 + (k - m - g) * math.cos(s), e - g - rise + rise * max(0.0, math.sin(s)) ** 0.8) for s in np.linspace(0, math.pi, 6)] if arch else [(b - g, e - g), (a + g, e - g)]
        return [(a + g, c + g), (b - g, c + g), *top]

    moulded(p, field, y - 0.018, mat, tint)
    if knob:
        x, z = (x1 - 0.026 if knob > 0 else x0 + 0.026), z0 + (z1 - z0) * (0.12 if z0 > 1 else 0.85)
        with at(p, (x, y - 0.018, z), pitch=90):
            p.lathe([(0.006, 0), (0.006, 0.01), (0.012, 0.018), (0.0005, 0.027)], "chrome", 6, tint=srgb("#b08a40", "chrome"))


def books(p: Mesh, x0: float, x1: float, rng: Rng, tall: float = 0.24, deep: float = 0.16, tapes: bool = False, mat: str = "paper") -> None:
    """A row on z 0 whose backs are near y 0. Bound ones have a rounded back with a title on it, boards that stand out over the paper and a hollow where they hinge; paperbacks are flat and creased. Where there is room the
    last few have toppled against their neighbours. tapes: video cassettes in their sleeves, all of one size, some with a label written by hand."""
    x = x0
    own = np.random.default_rng(int(abs(x0 * 7919 + x1 * 104729 + tall * 31)) + 1)
    plain = ("#5a2420", "#23384f", "#7a6a48", "#2e4632", "#8a7a5c", "#3a2a22", "#9a4030", "#c8b890", "#4a4a55") if not tapes else ("#1c1c20", "#24242a", "#c4b8a0", "#8a2420", "#2a4a7a", "#1c1c20", "#d8d0c0")
    order = own.permutation(len(SPINES))
    k = 0
    gap = 0.0
    while x < x1 - 0.02:
        t = 0.027 if tapes else float(rng.uniform(0.018, 0.045))
        z = 0.19 if tapes else tall * float(rng.uniform(0.72, 1))
        if not tapes and rng.random() < 0.07:  # one is missing: the next leans over its place
            x += 0.05
            gap = 0.05
            continue
        x2, y = min(x + t, x1), float(rng.uniform(0, 0.02))
        c = dim(srgb(plain[int(rng.integers(len(plain)))], mat), float(rng.uniform(0.7, 1.3)))
        rng.random(), tapes or rng.random()
        w = x2 - 0.0012 - x
        if w < 0.012:
            break
        if tapes:
            cassette(p, x, y, w, z, deep, c, mat, own)
            x = x2
            continue
        bound = t > 0.026
        pick = [n for n in order if (n < 16) == bound]
        name = SPINES[pick[k % len(pick)]]
        k += 1
        titled = mat == "paper" and own.random() < 0.8
        if titled:
            c = spine_dye(name)
        if x2 > x1 - 0.03:  # the last stands straight against the side
            gap = 0.0
        lean = math.degrees(math.asin(min(0.05 / z, 0.4))) if gap else float(own.normal(0, 0.25))
        with at(p, (x if not gap else x - gap * 0.92, y, 0), roll=lean if gap else 0):
            volume(p, w, z, deep * float(own.uniform(0.9, 1.0)), c, name if titled else "", mat, bound)
        gap = 0.0
        x = x2


def picture(p: Mesh, w: float, h: float, kind: str, rng: Rng, frame: str = "walnut", tint: Tint = PLAIN, border: float = 0.045) -> None:
    """Hung on a wall at y 0, middle at the origin. kind: as pictures.paint takes them."""
    hung(p, w, h, kind, rng, frame, tint, border)


# --- Light

def shade(p: Mesh, z: float, r0: float, r1: float, tall: float, hue: str = "#ffc070", much: float = 1.5, pleats: int = 22, bulb: float = 0.42) -> None:
    """A pleated paper shade, lit from inside. Hot where the bulb stands behind it, `bulb` of the way up, and falling off by the square of the distance to its rims, which glow redder: paper lets less blue through the more
    of it there is. Each fold has a bright and a dim side. Its bulb and white lining show from below and above. r0 below, r1 above."""
    n = pleats * 2
    a = np.arange(n + 1) / n * 2 * math.pi
    v, t = [], []
    rgb = np.array(glow(hue, 1)[:3])
    levels = (0.0, 0.12, 0.27, bulb, 0.58, 0.75, 0.9, 1.0)
    near2 = ((r0 + r1) / 2) ** 2
    for s in levels:
        r = r0 + (r1 - r0) * s + np.where(np.arange(n + 1) % 2, 0.004, -0.004)
        v.append(np.c_[r * np.cos(a), r * np.sin(a), np.full(n + 1, z + tall * s)])
        m = (near2 / (near2 + ((s - bulb) * tall) ** 2 * 2.6)) ** 1.5
        # A seam down one side, and the paper is not the same all round.
        e = much * 1.12 * m * np.where(np.arange(n + 1) % 2, 1.1, 0.8) * (1 + 0.05 * np.sin(a * 3 + 1) + 0.03 * np.sin(a * 7))
        e[:2] *= 0.72
        t.append(np.c_[np.tile(rgb, (n + 1, 1)) * [1, 0.8 + 0.2 * m, 0.55 + 0.45 * m], np.clip(e / 8, 0, 1)])
    m_ = n + 1
    p.add(np.vstack(v), [(j * m_ + i, j * m_ + i + 1, (j + 1) * m_ + i + 1, (j + 1) * m_ + i) for j in range(len(levels) - 1) for i in range(n)], "lit", np.vstack(t), smooth=True)
    # Its inside, white and bright, and a sixty watt bulb on its stem.
    k = 24
    q = np.arange(k + 1) / k * 2 * math.pi
    rows, ink_ = [], []
    for s in (0.0, bulb, 1.0):
        r = r0 + (r1 - r0) * s - 0.007
        rows.append(np.c_[r * np.cos(q), r * np.sin(q), np.full(k + 1, z + tall * s)])
        ink_.append(np.tile((*rgb * [1, 0.95, 0.85], min(1.0, much * (1.9 if s == bulb else 0.9) / 8)), (k + 1, 1)))
    p.add(np.vstack(rows), [(j * (k + 1) + i, (j + 1) * (k + 1) + i, (j + 1) * (k + 1) + i + 1, j * (k + 1) + i + 1) for j in range(2) for i in range(k)], "lit", np.vstack(ink_), smooth=True)
    c = z + tall * bulb
    p.lathe([(0.013, c - 0.055), (0.016, c - 0.035), (0.03, c - 0.005), (0.027, c + 0.018), (0.0165, c + 0.0265), (0.0005, c + 0.03)], "lit", 12, tint=(1, 0.72, 0.4, 0.6))
    for zz, r in ((z, r0 + 0.0065), (z + tall, r1 + 0.0065)):  # tape over its rims, outside the deepest pleat; what light gets through it is little and brown
        p.lathe([(r - 0.004, zz - 0.005), (r, zz - 0.003), (r, zz + 0.0085)], "cloth_plain", 24, tint=srgb("#a08050", "cloth_plain"))


def rounded(prof: Sequence[tuple[float, float]], fine: int = 3) -> list[tuple[float, float]]:
    """A turned or thrown thing's outline without corners: a smooth line through the points given (Catmull and Rom)."""
    q = np.array([prof[0], *prof, prof[-1]], float)
    out = []
    for i in range(1, len(q) - 2):
        p0, p1, p2, p3 = q[i - 1 : i + 3]
        for u in np.arange(fine) / fine:
            out.append(0.5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u**2 + (3 * p1 - p0 - 3 * p2 + p3) * u**3))
    return [(max(float(r), 0.0004), float(z)) for r, z in [*out, q[-1]]]


def lean(prof: Sequence[tuple[float, float]], off: float = 0.0005) -> list[tuple[float, float]]:
    """The same outline with only as many points as it takes to stay within `off` metres of it: round where it bends, nothing spent where it is straight."""
    q = np.asarray(prof, float)
    keep, todo = {0, len(q) - 1}, [(0, len(q) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        d = q[b] - q[a]
        far = np.abs(d[0] * (q[a + 1 : b, 1] - q[a, 1]) - d[1] * (q[a + 1 : b, 0] - q[a, 0])) / max(float(np.hypot(*d)), 1e-9)
        k = a + 1 + int(far.argmax())
        if far.max() > off:
            keep.add(k)
            todo += [(a, k), (k, b)]
    return [tuple(q[i]) for i in sorted(keep)]


def globe(p: Mesh, c: Vec, r: float, mat: str, tint: Tint = PLAIN, sides: int = 14, rings: int = 7, tall: float = 1.0) -> None:
    """A ball whose poles are closed with single triangles: a seventh fewer than `ball` for the same outline."""
    a = np.arange(sides) / sides * 2 * math.pi
    t = np.linspace(0, math.pi, rings + 1)[1:-1]
    v = np.vstack([*(np.c_[r * math.sin(q) * np.cos(a), r * math.sin(q) * np.sin(a), np.full(sides, -r * tall * math.cos(q))] for q in t), [(0, 0, -r * tall), (0, 0, r * tall)]]) + np.asarray(c, float)
    n, low, high = sides, len(v) - 2, len(v) - 1
    top = (rings - 2) * n
    p.add(v, [*((j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(rings - 2) for i in range(n)), *(((i + 1) % n, i, low) for i in range(n)), *((top + i, top + (i + 1) % n, high) for i in range(n))], mat, tint, smooth=True)


def light_bulb(p: Mesh, c: Vec, much: float = 6.0, r: float = 0.03, down: bool = True, sides: int = 20) -> None:
    """A sixty watt pear, its middle at c: white where the wire is, yellower at its neck, in a brass socket. down: it hangs."""
    s = -1 if down else 1
    prof = [(0.0004, 1.05), (0.36, 0.98), (0.7, 0.74), (0.94, 0.36), (1.0, 0.0), (0.93, -0.36), (0.76, -0.75), (0.55, -1.13), (0.45, -1.4), (0.43, -1.55)]
    hot = [0.8, 0.86, 0.95, 1.0, 1.0, 0.88, 0.7, 0.5, 0.38, 0.3]
    a = np.arange(sides + 1) / sides * 2 * math.pi
    rows = prof if not down else prof[::1]
    v = np.vstack([np.c_[k * r * np.cos(a), k * r * np.sin(a), np.full(sides + 1, s * h * r)] for k, h in rows]) + np.asarray(c, float)
    t = np.vstack([np.tile((1.0, 0.5 + 0.18 * e, 0.12 + 0.26 * e, min(1.0, much * e / 8)), (sides + 1, 1)) for e in hot])
    n = sides + 1
    f = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(len(rows) - 1) for i in range(sides)]
    p.add(v, f if down else [g[::-1] for g in f], "lit", t, smooth=True)
    z0, z1 = sorted((-s * 1.5 * r, -s * 2.6 * r))
    p.lathe([(0.0005, z0), (0.45 * r, z0), (0.5 * r, z0 + 0.1 * r), (0.5 * r, z1), (0.0005, z1)], "chrome", 14, c, srgb("#b08a40", "chrome"))


def dome(p: Mesh, prof: Sequence[tuple[float, float]], bulb: Vec, hue: str, much: float, sides: int = 16, at_: Vec = (0, 0, 0), red: float = 0.45, inside: bool = True) -> None:
    """A shade of glass or parchment turned round the z axis, outline from bottom to top, lit by a bulb (radius, 0, height) behind it: hot where that is near, redder and dimmer toward its rims."""
    q = np.asarray(prof, float)
    a = np.arange(sides + 1) / sides * 2 * math.pi
    rgb = np.array(glow(hue, 1)[:3])
    far = np.hypot(q[:, 0] - bulb[0], q[:, 1] - bulb[2])
    near = max(float(far.min()), 0.02)
    m = (near / np.maximum(far, near)) ** 1.1
    v = np.vstack([np.c_[r * np.cos(a), r * np.sin(a), np.full(sides + 1, z)] for r, z in q]) + np.asarray(at_, float)
    k = np.repeat(m, sides + 1) * (1 + 0.05 * np.sin(np.tile(a, len(q)) * 3 + 1))
    t = np.c_[rgb * np.c_[np.ones(len(k)), 1 - red * 0.45 * (1 - k), 1 - red * (1 - k)], np.clip(much * k / 8, 0, 1)]
    n = sides + 1
    f = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(len(q) - 1) for i in range(sides)]
    p.add(v, f, "lit", t, smooth=True)
    if inside:
        t = t.copy()
        t[:, 3] = np.clip(t[:, 3] * 1.5, 0, 1)
        p.add(at_ + (v - at_) * (0.985, 0.985, 1), [g[::-1] for g in f], "lit", t, smooth=True)


def lamp_table(a: Asset, room: str, base: str = "brass", tall: float = 0.66, much: float = 1.0, on: bool = True, hue: str = "#ffc070") -> None:
    p = a.near
    foot = {"brass": ("chrome", srgb("#a87c34", "chrome")), "ginger": ("glaze", srgb("#2f4f74", "glaze")), "white": ("glaze", srgb("#d8d2c2", "glaze")), "wood": ("oak", PLAIN), "green": ("glaze", srgb("#2f5440", "glaze")), "rose": ("plastic", srgb("#b07a78", "plastic"))}[base]
    k = tall / 0.66
    brass = srgb("#a87c34", "chrome")
    if base in ("ginger", "green", "white", "rose"):
        prof = [(0.055, 0.02), (0.056, 0.03), (0.081, 0.068), (0.102, 0.118), (0.108, 0.168), (0.099, 0.216), (0.074, 0.258), (0.044, 0.285), (0.031, 0.297), (0.0305, 0.305)]
        p.lathe([(0.0725 * k, 0), (0.074 * k, 0.008 * k), (0.066 * k, 0.013 * k), (0.062 * k, 0.022 * k), (0.05 * k, 0.026 * k)], "walnut" if base != "white" else "chrome", 18, tint=(0.7, 0.6, 0.5, 0) if base != "white" else brass)
        p.lathe(lean(rounded([(r * k, z * k) for r, z in prof], 4), 0.0012), foot[0], 20, tint=foot[1])
        p.lathe([(0.028 * k, 0.3 * k), (0.029 * k, 0.309 * k), (0.014 * k, 0.314 * k), (0.011 * k, 0.33 * k), (0.011 * k, 0.42 * k)], "chrome", 10, tint=brass)
    else:
        prof = [(0.085, 0), (0.085, 0.018), (0.03, 0.045), (0.022, 0.09), (0.055, 0.14), (0.05, 0.19), (0.018, 0.23), (0.026, 0.27), (0.01, 0.3), (0.01, 0.42)]
        p.lathe(lean(rounded([(r * k, z * k) for r, z in prof], 4), 0.0014), foot[0], 16, tint=foot[1])
    if on:
        shade(p, 0.38 * k, 0.205 * k, 0.12 * k, 0.26 * k, hue)
        a.lamp("table", (0, 0, 0.5 * k), much, room=room, size=0.03)
    else:
        p.lathe([(0.205 * k, 0.38 * k), (0.12 * k, 0.64 * k)], "curtain", 24, tint=PLAIN)
    # The bow over the bulb and the knob that holds the shade down
    p.lathe([(0.0035 * k, 0.632 * k), (0.004 * k, 0.65 * k), (0.009 * k, 0.654 * k), (0.0095 * k, 0.664 * k), (0.005 * k, 0.676 * k), (0.0005, 0.681 * k)], "chrome", 9, tint=brass)
    for s in range(3):  # what the shade rests on
        q = s * 2.094 + 0.4
        p.tube([(0, 0, 0.632 * k), (0.119 * k * math.cos(q), 0.119 * k * math.sin(q), 0.6375 * k)], 0.0018, "chrome", 4, brass, caps=False)


def flex(p: Mesh, points: Sequence[Vec], plate: bool = True, tint: Tint | None = None) -> None:
    """The cord of a lamp, hanging as it was left, to a socket whose plate stands on a wall behind it (facing -y) at the last point."""
    q = np.array(points, float)
    s = np.linspace(0, len(q) - 1, 4 * (len(q) - 1) + 1)
    line = np.stack([np.interp(s, np.arange(len(q)), q[:, k]) for k in range(3)], -1)
    for _ in range(3):
        line[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
    p.tube(line, 0.0028, "plastic", 7, tint or srgb("#6a4a2a", "plastic"), caps=False)
    if plate:
        x, y, z = q[-1]
        p.bevel_box((x - 0.036, y + 0.012, z - 0.058), (x + 0.036, y + 0.02, z + 0.058), 0.003, "plastic", srgb("#d0c8b0", "plastic"))
        p.bevel_box((x - 0.014, y - 0.012, z - 0.012), (x + 0.014, y + 0.0125, z + 0.012), 0.004, "plastic", tint or srgb("#6a4a2a", "plastic"))
        for u in (-0.006, 0.006):
            quad(p, x + u - 0.0012, z + 0.024, x + u + 0.0012, z + 0.033, "plastic", (0.03, 0.03, 0.03, 0), y + 0.0116)


def flame_bulb(p: Mesh, z: float, k: float = 1.0, much: float = 6.0) -> None:
    """The bulb of a chandelier, drawn out to a point, its wire bright in its belly; foot at z."""
    prof = ((0.0045, 0.0, 0.25), (0.0082, 0.006, 0.55), (0.0113, 0.0135, 0.8), (0.0128, 0.024, 1.0), (0.0117, 0.035, 0.92), (0.0085, 0.0475, 0.76), (0.0048, 0.0595, 0.56), (0.0022, 0.069, 0.42), (0.0003, 0.076, 0.35))
    m = 12
    a = np.arange(m + 1) / m * 2 * math.pi
    v = np.vstack([np.c_[r * k * np.cos(a), r * k * np.sin(a), np.full(m + 1, z + h * k)] for r, h, _ in prof])
    p.add(v, [(j * (m + 1) + i, j * (m + 1) + i + 1, (j + 1) * (m + 1) + i + 1, (j + 1) * (m + 1) + i) for j in range(len(prof) - 1) for i in range(m)], "lit", np.vstack([np.tile((1.0, 0.36 + 0.2 * e, 0.07 + 0.2 * e, min(1.0, much * e / 8)), (m + 1, 1)) for *_, e in prof]), smooth=True)


def candle(a: Asset, room: str, tall: float = 0.2, r: float = 0.011, tint: Tint = PLAIN, much: float = 0.016, lit: bool = True) -> None:
    """Burning, if lit: the flame itself is the page's (src/world/flames.ts), which finds it by its lamp, 24 mm over the wax."""
    p = a.near
    # The last of it is soft, and the flame shines down into it.
    warm = tint if not lit else (*(min(1.0, c * 1.5 + 0.12 * k) for c, k in zip(tint[:3], (1.0, 0.45, 0.12))), 0)
    m = 18 if r > 0.02 else 11
    p.lathe([(r * (1.12 if tall > 0.08 else 1), 0), (r * 0.94, tall * 0.93)], "plastic", m, tint=tint)
    n = np.arange(m + 1)
    lip = 0.0022 * min(1.0, tall / 0.1) * np.sin(n / m * 2 * math.pi - 1.1) + 0.0007 * np.sin(n / m * 6 * math.pi)  # it never burns down level
    rows = np.vstack([np.c_[k * r * np.cos(n / m * 2 * math.pi), k * r * np.sin(n / m * 2 * math.pi), z + lip * e] for k, z, e in ((0.94, np.full(m + 1, tall * 0.93), 0.0), (0.985, np.full(m + 1, tall * 0.985), 0.7), (0.86, np.full(m + 1, tall), 1.0), (0.5, np.full(m + 1, tall - 0.0044), 0.2), (0.02, np.full(m + 1, tall - 0.005), 0.0))])
    p.add(rows, [(j * (m + 1) + i, j * (m + 1) + i + 1, (j + 1) * (m + 1) + i + 1, (j + 1) * (m + 1) + i) for j in range(4) for i in range(m)], "plastic", warm, smooth=True)
    if tall > 0.1:  # wax that ran over where its rim is lowest, and set
        for q, z1, w in ((tall * 90 % 1.6 - 2.3, 0.7, 1.0), (tall * 90 % 1.6 - 1.75, 0.86, 0.75)):
            z = np.array([tall * 0.985, tall * 0.95, tall * (z1 + 0.09), tall * (z1 + 0.02), tall * z1])
            p.tube(np.c_[r * 0.955 * math.cos(q) + z * 0, r * 0.955 * math.sin(q) + z * 0, z], np.array([0.0011, 0.0016, 0.0017, 0.0026, 0.0006]) * w, "plastic", 5, warm, caps=False)
    p.tube([(0, 0, tall - 0.005), (0.0002, 0, tall + 0.002), (0.0011, 0, tall + 0.0068)], [0.0009, 0.0009, 0.0006], "plastic", 4, (0.02, 0.015, 0.01, 0))
    if lit:
        a.lamp("candle", (0, 0, tall + 0.024), much, (1, 0.36, 0.06), 0.008, room)


def television(a: Asset, room: str, w: float = 0.7, on: str = "snowman", wood: bool = False, much: float = 0.1, deep: float = 0.0) -> None:
    """A tube in a box, w wide over all. on: a programme, or off. deep: how much room there is behind its front, if less than it would like."""
    p = a.near
    h, d = w * 0.8, min(w * 0.62, deep or 9)
    side = 0.17 * w if wood else 0.0
    sw, sh = (w - side) * 0.86, h * 0.76
    cx, cz = -side / 2, h * (0.53 if wood else 0.56)
    dark, face = srgb("#232327", "plastic"), srgb("#101012", "plastic")
    body, t = ("walnut", PLAIN) if wood else ("plastic", dark)
    # The case: rounded edges all round its front, then a bay that slopes in to the glass, and behind it the hump of the tube.
    b = 0.014 if not wood else 0.018
    rim = lambda x, z, y: [(-x, y, h / 2 - z), (x, y, h / 2 - z), (x, y, h / 2 + z), (-x, y, h / 2 + z)]
    e = 0.028
    lip = [(cx - sw / 2 - e, 0.0, cz - sh / 2 - e), (cx + sw / 2 + e, 0.0, cz - sh / 2 - e), (cx + sw / 2 + e, 0.0, cz + sh / 2 + e), (cx - sw / 2 - e, 0.0, cz + sh / 2 + e)]
    lip = [(float(np.clip(x, -w / 2 + b * 1.4, w / 2 - b * 1.4)), y, float(np.clip(z, b * 1.4, h - b * 1.4))) for x, y, z in lip]
    bend = [b * (1 - math.cos(q)) for q in np.linspace(0, math.pi / 2, 5)]  # how far in it has drawn, on its way round the edge
    rows = np.array(rim(w / 2, h / 2, d * 0.45) + [q for i, e_ in enumerate(bend) for q in rim(w / 2 - e_, h / 2 - e_, bend[4 - i])] + lip)
    p.add(rows, [(j * 4 + i, j * 4 + (i + 1) % 4, j * 4 + 4 + (i + 1) % 4, j * 4 + 4 + i) for j in range(1, 5) for i in range(4)], body, t, smooth=True)
    p.add(rows, [(j * 4 + i, j * 4 + (i + 1) % 4, j * 4 + 4 + (i + 1) % 4, j * 4 + 4 + i) for j in (0, 5) for i in range(4)], body, t)
    p.bevel_box((-w * 0.4, d * 0.42, h * 0.08), (w * 0.4, d, h * 0.86), 0.03, "plastic", srgb("#1a1a1d", "plastic"))
    for i in range(4):  # slits for the warmth to leave by
        p.box((-w * 0.3, d * 0.55 + 0.03 * i, h * 0.86), (w * 0.3, d * 0.55 + 0.03 * i + 0.012, h * 0.863), "plastic", dim(dark, 0.3), skip="b")
    # The picture: a square with its sides bowed and its corners rounded, on glass that bulges; round it the dark mask.
    nu, nv = {"off": (12, 10), "blue": (14, 10), "static": (20, 15), "fire": (22, 16)}.get(on, (28, 21))  # as fine as its picture needs, for one can zoom in on it
    u, v = np.meshgrid(np.linspace(-1, 1, nu + 1), np.linspace(-1, 1, nv + 1))
    ru, rv = u * (1 - 0.03 * v**2 - 0.045 * np.abs(v) ** 9 * np.abs(u) ** 3), v * (1 - 0.04 * u**2 - 0.055 * np.abs(u) ** 9 * np.abs(v) ** 3)
    bulge = lambda x, z: -0.012 + 0.02 * (x**2 + z**2) / 2
    q = np.c_[cx + (ru * sw / 2).ravel(), bulge(ru, rv).ravel(), cz + (rv * sh / 2).ravel()]
    n = nu + 1
    faces = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(nv) for i in range(nu)]
    if on == "off":  # grey green, and the room in it
        p.add(q, faces, "glass_dark", (0.9, 1.0, 0.9, 0), smooth=True)
    else:
        s = programme(on, u, v)
        s[..., 3] *= 1 - 0.55 * np.maximum(np.abs(u), np.abs(v)) ** 14  # dimmer at its very edge
        p.add(q, faces, "screen", s.reshape(-1, 4), smooth=True)
        a.lamp("tv", (cx, -0.12, cz), much, TV_LIGHT[on], 0.14, room)
        a.sound("tv", (cx, 0, cz))
    edge = np.array([*range(0, n, 2), *(j * n + nu for j in range(2, nv + 1, 2)), *(nv * n + i for i in range(nu - 2, -1, -2)), *(j * n for j in range(nv - 2, 0, -2))])
    m = len(edge)
    inner = q[edge] + (0, -0.0004, 0)
    mask = np.c_[cx + (inner[:, 0] - cx) * 1.035, np.full(m, 0.014), cz + (inner[:, 2] - cz) * 1.045]
    x_, z_ = (mask[:, 0] - cx) / (sw / 2), (mask[:, 2] - cz) / (sh / 2)
    big = np.maximum(np.abs(x_), np.abs(z_))
    lo, hi = np.array(lip[0]), np.array(lip[2])
    out = np.c_[np.clip(cx + x_ / big * (sw / 2 + e), lo[0], hi[0]), np.full(m, 0.0), np.clip(cz + z_ / big * (sh / 2 + e), lo[2], hi[2])]
    ring = [(i, (i + 1) % m, m + (i + 1) % m, m + i) for i in range(m)]
    p.add(np.vstack([mask, inner]), ring, "glass_dark", (0.6, 0.6, 0.6, 0), smooth=True)
    p.add(np.vstack([out, mask]), ring, "plastic", face, smooth=True)
    if wood:
        x = w / 2 - side * 0.62
        quad(p, x - 0.052, h * 0.13, x + 0.052, h * 0.9, "plastic", srgb("#2a2a2c", "plastic"), -0.0012)
        for k in range(2):
            with at(p, (x, -0.002, h * (0.78 - k * 0.2)), pitch=90):
                p.lathe([(0.034, 0), (0.032, 0.006), (0.024, 0.008), (0.022, 0.022), (0.018, 0.025), (0.0005, 0.025)], "chrome", 20, tint=(0.4, 0.4, 0.41, 0))
        for k in range(6):  # cloth over the loudspeaker
            quad(p, x - 0.04, h * (0.18 + 0.045 * k), x + 0.04, h * (0.205 + 0.045 * k), "cloth_plain", srgb("#6a5a40", "cloth_plain"), -0.003)
    else:
        for k in range(5):
            p.box((w * (0.12 + 0.05 * k), -0.005, h * 0.058), (w * (0.15 + 0.05 * k), 0, h * 0.082), "plastic", srgb("#55555c", "plastic"), skip="k")
        quad(p, -w * 0.06, h * 0.06, w * 0.06, h * 0.08, "chrome", (0.5, 0.5, 0.5, 0), -0.0012)  # a maker's plate without a maker
        if on != "off":
            quad(p, -w * 0.4, h * 0.065, -w * 0.385, h * 0.08, "lit", glow("#ff2010", 2), -0.0015)


TV_LIGHT = {"static": (0.62, 0.74, 1.0), "blue": (0.2, 0.36, 1.0), "snowman": (0.55, 0.72, 1.0), "tree": (0.6, 0.78, 0.8), "fire": (1.0, 0.45, 0.13), "carols": (1.0, 0.58, 0.28), "weather": (0.4, 0.75, 0.85),
            "film": (0.72, 0.8, 1.0), "game": (0.45, 0.72, 1.0)}

GLAZED = 3.0
"""What the set throws into the room, linear, by what is on."""


def programme(kind: str, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """What is on, as `drawn` has it, softened to what a tube and so few corners can show: each is the mean of what lies round it, or every edge would be a saw's."""
    nv, nu = u.shape
    k = 6
    fine = drawn(kind, *np.meshgrid(np.linspace(-1, 1, (nu - 1) * k + 1), np.linspace(-1, 1, (nv - 1) * k + 1)))
    weigh = np.cos(np.arange(-k, k + 1) / (k + 1) * math.pi / 2) ** 2
    for ax in (0, 1):
        fine = np.apply_along_axis(lambda q: np.convolve(np.pad(q, k, mode="edge"), weigh / weigh.sum(), "valid"), ax, fine)
    return fine[::k, ::k]


def drawn(kind: str, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """What is on, over the screen from -1 to 1; (..., 4) with the strength in the last. snowman: an old cartoon; tree; fire: the log that burns all night; carols: a choir by candlelight; weather: the map on which the
    late news follows a sleigh; film: black and white, a lamp on a bridge; game: paused; static; blue: a recorder that has stopped."""
    s = np.zeros((*u.shape, 4))
    rng = np.random.default_rng(3)
    grain = lambda f: np.repeat(np.repeat(f((u.shape[0] // 6 + 1, u.shape[1] // 6 + 1)), 6, 0), 6, 1)[: u.shape[0], : u.shape[1]]
    sky = np.array([0.05, 0.17, 0.85]) * (1.0 - 0.25 * v)[..., None]
    snow = np.array([0.24, 0.45, 1.0])
    on = lambda rgb, where, c: np.where(where[..., None], np.array(c), rgb)
    if kind == "static":
        rgb = np.array([0.42, 0.55, 0.95]) * (0.72 + 0.55 * grain(rng.random))[..., None]
    elif kind == "blue":
        rgb = on(np.tile(np.array([0.03, 0.09, 1.0]), (*u.shape, 1)), (v > 0.62) & (v < 0.8) & (u < -0.4) & (u > -0.85), (0.8, 0.85, 1.0))
    elif kind == "fire":
        k = np.clip(1.1 - (u**2 * 1.6 + (v + 0.55) ** 2 * 1.1) + 0.25 * grain(rng.standard_normal), 0.04, 1)
        rgb = np.stack([k, 0.42 * k**1.6, 0.06 * k**2], -1)
        rgb = on(rgb, (v < -0.42) & (v > -0.72) & (np.abs(u) < 0.75), (0.16, 0.03, 0.008))
        rgb = on(rgb, (np.abs(u) > 0.88) | (v > 0.86), (0.1, 0.035, 0.015))
    elif kind == "carols":
        rgb = np.array([0.16, 0.055, 0.03]) * (1.2 - 0.5 * v)[..., None]
        for row in range(3):  # robes, white collars, a light held before each
            top = 0.1 - 0.42 * row
            c = np.cos((u * 4.5 + 0.5 * row) * 2 * np.pi)
            rgb = on(rgb, v < top - 0.12 - 0.1 * (c < -0.2), (0.62, 0.05, 0.035))
            rgb = on(rgb, (c > 0.35) & (np.abs(v - top - 0.02) < 0.08), (0.85, 0.42, 0.24))
            rgb = on(rgb, (c > 0.72) & (np.abs(v - top + 0.2) < 0.055), (1.0, 0.75, 0.3))
        rgb = on(rgb, (np.abs(u) < 0.12 + 0.1 * (0.95 - v)) & (v > 0.42), (0.3, 0.2, 0.4))
    elif kind == "weather":  # a coast, a front coming in, two suns too many, the sleigh's track dotted over it, a line of text along the foot
        rgb = np.array([0.03, 0.17, 0.5]) * (0.9 + 0.2 * v)[..., None]
        land = (v > -0.5 + 0.16 * np.sin(u * 4 + 0.6) + 0.07 * np.sin(u * 11)) & (v < 0.72 + 0.1 * np.sin(u * 5 + 1)) & (u > -0.8 + 0.1 * np.sin(v * 6)) & (u < 0.78 + 0.12 * np.sin(v * 5 + 2))
        rgb = on(rgb, land, (0.07, 0.42, 0.16))
        rgb = on(rgb, land & (v > 0.18 + 0.22 * np.sin(u * 3 + 0.4)), (0.55, 0.68, 0.75))  # snow in the north
        rgb = on(rgb, np.abs(v - 0.18 - 0.22 * np.sin(u * 3 + 0.4)) < 0.035, (0.12, 0.25, 1.0))
        track = 0.62 - 0.55 * (u + 0.7) + 0.35 * (u + 0.7) ** 2
        rgb = on(rgb, (np.abs(v - track) < 0.05) & (np.sin(u * 34) > 0.1) & (u > -0.72) & (u < 0.36), (1.0, 0.92, 0.3))
        rgb = on(rgb, (np.abs(u - 0.42) < 0.07) & (np.abs(v - 0.44) < 0.07), (1.0, 0.1, 0.05))
        rgb = on(rgb, v < -0.72, (0.5, 0.05, 0.07))
        rgb = on(rgb, (np.abs(v + 0.85) < 0.06) & (u > -0.85) & (u < 0.5) & (np.sin(u * 40) > -0.6), (0.9, 0.9, 0.85))
    elif kind == "film":
        g = np.clip(0.2 + 0.16 * v + 0.55 * np.exp(-((u + 0.35) ** 2 + (v - 0.45) ** 2) / 0.09), 0, 1)
        g = np.where(v < -0.35 - 0.2 * np.sqrt(np.clip(1 - (u - 0.2) ** 2, 0, 1)), 0.05, g)
        g = np.where((np.abs(u + 0.35) < 0.05) & (v < 0.4), 0.03, g)
        g = np.where((np.abs(v + 0.45) < 0.05) | ((np.abs(np.sin(u * 9)) < 0.25) & (v > -0.75) & (v < -0.45)), 0.5, g)
        rgb = g[..., None] * np.array([0.85, 0.93, 1.1])
    elif kind == "game":  # hills, a ledge of blocks, coins, a small red figure in the middle of a leap, and two bars: stopped
        rgb = np.array([0.16, 0.4, 1.0]) * (1.05 - 0.2 * v)[..., None]
        rgb = on(rgb, v < -0.28 + 0.26 * np.cos(u * 3.1 + 0.5) ** 2, (0.05, 0.3, 0.12))
        rgb = on(rgb, ((u + 0.55) ** 2 / 0.05 + (v - 0.66) ** 2 / 0.012) < 1, (0.95, 0.95, 1.0))
        rgb = on(rgb, ((u - 0.62) ** 2 / 0.035 + (v - 0.74) ** 2 / 0.008) < 1, (0.95, 0.95, 1.0))
        rgb = on(rgb, (v < -0.66) & ((u < 0.18) | (u > 0.46)), (0.5, 0.2, 0.05))
        rgb = on(rgb, (np.abs(v + 0.63) < 0.05) & ((u < 0.18) | (u > 0.46)), (0.2, 0.75, 0.15))
        rgb = on(rgb, (np.abs(v - 0.06) < 0.07) & (u > 0.3) & (u < 0.9), (0.8, 0.36, 0.08))
        for k in range(4):
            rgb = on(rgb, ((u - 0.38 - 0.15 * k) ** 2 / 0.0016 + (v - 0.3) ** 2 / 0.0045) < 1, (1.0, 0.8, 0.12))
        rgb = on(rgb, (np.abs(u + 0.06) < 0.055) & (v > -0.34) & (v < -0.12), (0.9, 0.08, 0.06))
        rgb = on(rgb, (np.abs(u + 0.05) < 0.06) & (v > -0.12) & (v < 0.0), (0.95, 0.6, 0.38))
        rgb = on(rgb, (np.abs(u + 0.04) < 0.09) & (v > -0.02) & (v < 0.05), (0.9, 0.08, 0.06))
        rgb = on(rgb, ((np.abs(u + 0.14) < 0.05) | (np.abs(u - 0.02) < 0.05)) & (v > -0.44) & (v < -0.34), (0.1, 0.1, 0.5))
        rgb = on(rgb, (np.abs(v - 0.55) < 0.13) & ((np.abs(u - 0.0) < 0.03) | (np.abs(u - 0.12) < 0.03)), (1.0, 1.0, 1.0))
    else:
        rgb = sky * 0.75
        rgb = np.where((v < -0.42 + 0.12 * np.sin(u * 3))[..., None], snow * 0.95, rgb)
        if kind == "tree":
            inside = (np.abs(u) < (0.78 - v) * 0.36) & (v > -0.62)
            rgb = np.where(inside[..., None], np.array([0.05, 0.34, 0.30]) * (0.7 + 0.8 * grain(rng.random))[..., None], rgb)
            rgb = on(rgb, (np.abs(u) < 0.1) & (np.abs(v - 0.8) < 0.1), (1.0, 0.9, 0.5))
        else:
            body = ((u - 0.15) ** 2 / 0.16 + (v + 0.35) ** 2 / 0.2 < 1) | ((u - 0.15) ** 2 / 0.055 + (v - 0.22) ** 2 / 0.075 < 1)
            rgb = on(rgb, ((u + 0.62) ** 2 / 0.05 + (v + 0.25) ** 2 / 0.25 < 1), (0.04, 0.12, 0.3))
            rgb = on(rgb, body, (0.55, 0.75, 1.0))
            rgb = on(rgb, (np.abs(u - 0.15) < 0.2) & (v > 0.42) & (v < 0.75), (0.05, 0.06, 0.12))
            rgb = on(rgb, (np.abs(u - 0.15) < 0.24) & (np.abs(v - 0.02) < 0.08), (0.75, 0.12, 0.14))
            rgb = on(rgb, (np.abs(np.abs(u - 0.15) - 0.08) < 0.035) & (np.abs(v - 0.3) < 0.05), (0.02, 0.02, 0.05))
    s[..., :3] = np.clip(rgb, 0, 1)
    s[..., 3] = (0.75 if kind != "blue" else 0.5) / 8 * (1 - 0.35 * (u**2 + v**2) / 2)
    return s


# --- Christmas, small

PAPERS = (("#8c1a1c", "#d8c07a"), ("#1e4a30", "#c8a850"), ("#c9b88c", "#8c1a1c"), ("#24406e", "#c8ccd4"), ("#a8262a", "#e6dcc8"), ("#b89040", "#8c1a1c"), ("#d8d2c4", "#2a5a3a"), ("#5a2a5e", "#d0b060"))


def present(p: Mesh, w: float, d: float, h: float, rng: Rng, paper: int | None = None, bow: bool = True, pattern: str = "") -> None:
    """Wrapped by hand: soft edges, the paper folded to a point at both ends and taped, ribbon that lies on it and a bow of loops. Two of the papers are foil."""
    k = int(rng.integers(len(PAPERS))) if paper is None else paper % len(PAPERS)
    pattern = pattern or str(rng.choice(["plain", "stripes", "dots", "checks", "plain", "trees"]))
    foil = pattern == "plain" and k in (3, 5, 7)
    mat = "metal" if foil else "paper"
    one, two = srgb(PAPERS[k][0], mat), srgb(PAPERS[k][1], "paper")
    x, y, e = w / 2, d / 2, min(0.007, h * 0.12)
    own = np.random.default_rng(int(1e4 * (w + 3 * d + 7 * h)) + k)
    # Four long sides in one sheet, bent and not broken at the edges; its ends sink a little toward the middle.
    turn = [(-y + e, 0.0), (-y, e), (-y, h - e), (-y + e * 0.3, h - e * 0.3), (-y + e, h), (y - e, h), (y - e * 0.3, h - e * 0.3), (y, h - e), (y, 0.0)]
    m = len(turn)
    v = np.array([(s * x, a, b) for s in (-1, 1) for a, b in turn])
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(np.array(turn), axis=0).T))]
    p.add(v, [(i, m + i, m + i + 1, i + 1) for i in range(m - 1)], mat, one, np.c_[np.repeat((0, w), m), np.tile(along, 2)], smooth=True)
    for s in (-1, 1):  # the ends: two side flaps folded in, one from above and one from below over them, meeting in a point
        q = s * x
        c = [(q, -y, 0), (q, y, 0), (q, y, h), (q, -y, h)]
        f = [(q + s * 0.001, -y * 0.98, 0), (q + s * 0.001, y * 0.98, 0), (q + s * 0.003, y * 0.12, h * 0.56), (q + s * 0.003, -y * 0.12, h * 0.56)]
        g = [(q + s * 0.001, -y * 0.98, h), (q + s * 0.001, y * 0.98, h), (q + s * 0.0045, y * 0.1, h * 0.46), (q + s * 0.0045, -y * 0.1, h * 0.46)]
        o = 1 if s > 0 else -1
        p.poly(c[::o], mat, dim(one, 0.62))
        p.poly(f[::o], mat, dim(one, 0.86))
        p.poly(g[::-o], mat, one)
    spots: list[tuple[float, float]] = []
    if pattern == "stripes":
        n = max(3, round(w / 0.05))
        for i in range(0, n, 2):
            x0, x1 = -x + w * i / n, -x + w * (i + 0.8) / n
            v = np.array([(q, a, b) for q in (x0, x1) for a, b in ((-y - 0.0012, 0.002), (-y - 0.0012, h - e), (-y + e, h + 0.0012), (y - e, h + 0.0012))])
            p.add(v, [(0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3)], "paper", two, smooth=True)
    elif pattern in ("dots", "checks", "trees"):
        s = 0.062
        nx, nz = max(2, int(w / s)), max(1, int(h / s))
        spots = [((i + 0.5) / nx * w - x, (j + 0.5) / nz * h) for i in range(nx) for j in range(nz) if (i + j) % 2 == 0][:20]
        shape = {"dots": [(0.013 * math.cos(q), 0.013 * math.sin(q)) for q in np.arange(6) * math.pi / 3], "checks": [(-0.022, -0.022), (0.022, -0.022), (0.022, 0.022), (-0.022, 0.022)], "trees": [(-0.018, -0.022), (0.018, -0.022), (0, 0.026)]}[pattern]
        for a, z in spots:
            if e < z - 0.026 and z + 0.026 < h - e:
                p.poly([(a + b, -y - 0.0012, z + c) for b, c in shape], "paper", two)
        ny = max(1, int(d / s))
        for i, j in ((i, j) for i in range(nx) for j in range(ny) if (i + j) % 2):  # and on top, where one looks from the window
            p.poly([((i + 0.5) / nx * w - x + b, (j + 0.5) / ny * d - y + c * 0.8, h + 0.0012) for b, c in shape], "paper", two)
    if not bow:
        return
    r = max(0.011, min(w, h) * 0.055)
    tie = srgb("#c8a24a" if k in (1, 4) else ("#b01c20" if k in (2, 3, 6) else "#d8c890"), "plastic")  # it shines
    t = 0.0022
    over = [(-y - t, 0.0), (-y - t, h - e), (-y + e, h + t), (0, h + t * 1.6), (y - e, h + t), (y + t, h - e), (y + t, 0.0)]
    ends = [(-x - t - 0.004, 0.0), (-x - t - 0.004, h - e), (-x + e, h + t), (0, h + t * 2), (x - e, h + t), (x + t + 0.004, h - e), (x + t + 0.004, 0.0)]
    lean = 0.006 * float(own.uniform(-1, 1))
    for path, way in ((over, 0), (ends, 1)):
        n = len(path)
        v = np.array([((side * r + lean, a, b) if way == 0 else (a, side * r * -1 - lean, b)) for side in (-1, 1) for a, b in path])
        p.add(v, [(i, n + i, n + i + 1, i + 1) for i in range(n - 1)], "plastic", np.c_[np.outer(np.tile([0.8, 0.95, 1.1, 0.8, 1.1, 0.95, 0.8], 2), tie[:3]), np.zeros(2 * n)], smooth=True)
    # The bow: loops standing up out of the knot, lower ones flatter, and two tails cut on the slant.
    s = min(0.062, w * 0.22, d * 0.3)
    for i in range(7):
        low = i < 4
        with at(p, (lean, 0, h + t), yaw=(90 * i + 38 if low else 120 * i + 80) + float(own.uniform(-9, 9))):
            a = np.linspace(0, 1, 6)
            long, tall = (s * 1.1, s * 0.62) if low else (s * 0.72, s * 0.95)
            loop = np.c_[long * np.sin(a * math.pi) ** 0.85 * (0.35 + 0.65 * np.sin(a * math.pi)), a * 0, tall * (0.06 + 0.94 * a**1.2) * np.sin(a * math.pi * 0.96 + 0.1) ** 0.6]
            wide = r * 0.92 * np.array([0.35, 0.8, 1, 1, 0.8, 0.35])
            v = np.vstack([loop - np.c_[a * 0, wide, a * 0], loop + np.c_[a * 0, wide, a * 0]])
            f = [(j, j + 1, 7 + j, 6 + j) for j in range(5)]
            c = np.c_[np.outer(np.tile([0.45, 0.8, 1.15, 1.25, 1.0, 0.5], 2), tie[:3]), np.zeros(12)]
            p.add(v, f, "plastic", c, smooth=True)
            p.add(v * (0.95, 1, 0.95) + (0.0005, 0, 0.0008), [q[::-1] for q in f], "plastic", c * (0.7, 0.7, 0.7, 1), smooth=True)
    for q in (-1, 1):
        with at(p, (lean, 0, h + t), yaw=-90 + q * 24 + float(own.uniform(-8, 8))):
            z = np.array([0.012, 0.016, 0.004]) if d > 0.2 else np.array([0.01, 0.01, 0.003])
            v = np.array([(0, -r * 0.6, z[0]), (0, r * 0.6, z[0]), (s * 0.75, -r * 0.8, z[1]), (s * 0.75, r * 0.8, z[1]), (s * 1.5, -r * 0.8, z[2]), (s * 1.75, r * 0.8, z[2])])
            v[:, 0] = np.minimum(v[:, 0], y - 0.004)
            p.add(v, [(0, 2, 3, 1), (2, 4, 5, 3)], "plastic", np.array([dim(tie, k_) for k_ in (0.5, 0.5, 1.15, 1.15, 0.85, 0.85)]), smooth=True)


def stocking(p: Mesh, tint: Tint, cuff: Tint = (0.9, 0.86, 0.8, 0), tall: float = 0.42, full: float = 0.5, mat: str = "wool", stripes: Tint | None = None, cane: bool = False) -> None:
    """Hanging from the origin against a wall at y 0, toe to the right: a knitted leg, creased where the foot begins, heavy in the foot; heel and toe worked in the colour of the cuff. full: how much is in it already.
    cane: a sugar stick looks out of it."""
    k = tall / 0.42
    #        x       z      half   way it runs, degrees off straight down, and how thick it is
    marks = np.array([(0.0, -0.05, 0.068, 0, 0.55), (0.0, -0.13, 0.066, 0, 0.8), (0.001, -0.2, 0.064, 1, 0.76), (0.003, -0.255, 0.062, 5, 0.8), (0.009, -0.303, 0.071, 22, 0.92), (0.03, -0.34, 0.078, 50, 1.02),
                      (0.068, -0.357, 0.066, 76, 1.04), (0.108, -0.36, 0.056, 88, 1.0), (0.142, -0.359, 0.047, 92, 0.86), (0.163, -0.358, 0.031, 93, 0.6), (0.172, -0.358, 0.009, 93, 0.25)])
    n, sides = 16, 16
    s = np.linspace(0, len(marks) - 1, n)
    rings = np.stack([np.interp(s, np.arange(len(marks)), marks[:, c]) for c in range(5)], -1)
    rings[1:-1, :4] = (rings[:-2, :4] + 2 * rings[1:-1, :4] + rings[2:, :4]) / 4  # no corners: it is wool
    a = np.arange(sides) / sides * 2 * math.pi
    v = []
    for i, (x, z, half, way, thick) in enumerate(rings):
        q = math.radians(way)
        across = np.array([math.cos(q), math.sin(q)])  # in the plane of the wall
        crease = 1 + 0.07 * math.sin(i * 1.9) * (5 <= i <= 9) + (0.05 * math.sin(i * 1.1 + 1) if full else 0)
        deep = (0.013 + 0.036 * full) * thick * crease
        c, r = np.cos(a), np.sin(a)
        lumps = 1 + 0.12 * full * np.sin(a * 2 + i * 0.8)
        y = np.minimum(-0.003, -deep * (1 + r * lumps) - 0.002)
        v.append(np.c_[(x + half * c * across[0]) * k, y, (z + half * c * across[1]) * k])
    faces, tone = [], []
    for j in range(n - 1):
        for i in range(sides):
            o = (i + 1) % sides
            faces.append((j * sides + o, (j + 1) * sides + o, (j + 1) * sides + i, j * sides + i))
            pale = s[j] >= 7.5 or 4.0 <= s[j] + 0.3 < 6.0 and math.cos(a[i] + math.pi / sides) < -0.45  # toe, and a turned heel
            t = cuff if pale else stripes if stripes and int(s[j] * 0.9) % 2 else tint
            tone.append(dim(t, 0.66 + 0.36 * float(np.clip(-math.sin(a[i] + math.pi / sides) * 0.6 + 0.62, 0, 1)) if not pale else 0.96))
    faces.append(tuple((n - 1) * sides + i for i in range(sides))[::-1])
    tone.append(cuff)
    patch(p, np.vstack(v), faces, mat, tone)
    # Its cuff, turned down and fluffy, a little open at the top, its lower edge not cut with a ruler.
    m = 20
    a = np.arange(m) / m * 2 * math.pi
    rows = []
    for z, half, deep in ((-0.012, 0.064, 0.02), (0.004, 0.072, 0.029), (-0.004, 0.083, 0.038), (-0.045, 0.088, 0.042), (-0.088, 0.085, 0.039), (-0.096, 0.074, 0.03)):
        f = 1 + 0.035 * np.sin(a * 5 + z * 90) + 0.02 * np.sin(a * 11 + z * 200)
        rows.append(np.c_[half * k * np.cos(a) * f, np.minimum(-0.002, -(deep + 0.012 * full) * (1 + np.sin(a) * f)), np.full(m, z * k) + 0.004 * np.sin(a * 4 + 1) * (z < -0.05)])
    p.add(np.vstack(rows), [(j * m + (i + 1) % m, j * m + i, (j + 1) * m + i, (j + 1) * m + (i + 1) % m)[::-1] for j in range(5) for i in range(m)], "wool", np.c_[np.outer(np.repeat((0.3, 0.8, 1.05, 1.02, 0.92, 0.5), m), cuff[:3]), np.zeros(6 * m)], smooth=True)
    p.tube([((-0.0505 + 0.0155 * math.sin(q)) * k, -0.0155 + 0.0045 * math.cos(q), 0.013 - 0.023 * math.cos(q)) for q in np.linspace(0, 2 * math.pi, 13)], 0.0036, mat, 6, dim(tint, 0.9), caps=False)
    if cane:
        sugar(p, (0.022 * k, -0.034, -0.03 * k), 0.15, -9)


def sugar(p: Mesh, foot: Vec, tall: float = 0.14, lean: float = 0.0, r: float = 0.0058, fine: int = 2) -> None:
    """A sugar stick with its crook, red running round white; foot at its lower end, its crook to the left. fine: 1 on a tree."""
    t = np.linspace(0, 1, 37 if fine > 1 else 21)
    bend, crook = 0.68, tall * 0.17
    up = np.clip(t / bend, 0, 1) * (tall - crook)
    q = np.clip((t - bend) / (1 - bend), 0, 1) * math.pi * 1.08
    line = np.c_[-crook * (1 - np.cos(q)), t * 0, up + crook * np.sin(q)]
    sides, n = 10 if fine > 1 else 8, len(t)
    a = np.arange(sides) / sides * 2 * math.pi
    d = np.gradient(line, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    side = np.cross(d, (0, 1.0, 0))
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))] / (8.5 * r)  # each ring turned a little against the last, so the stripes wind round
    v = np.vstack([line[i] + r * (np.cos(a + 2 * math.pi * run[i])[:, None] * side[i] + np.sin(a + 2 * math.pi * run[i])[:, None] * np.array([0, 1.0, 0])) for i in range(n)])
    red, white = srgb("#b81420", "plastic"), srgb("#ece4d4", "plastic")
    faces = [(j * sides + i, j * sides + (i + 1) % sides, (j + 1) * sides + (i + 1) % sides, (j + 1) * sides + i) for j in range(n - 1) for i in range(sides)]
    mid = v.reshape(n, sides, 3)
    if np.cross(mid[0, 1] - mid[0, 0], mid[1, 0] - mid[0, 0]) @ (mid[0, 0] - line[0]) < 0:
        faces = [f[::-1] for f in faces]
    with at(p, foot, roll=lean):
        for j in (0, n - 1):
            p.poly(v[j * sides : (j + 1) * sides][:: 1 if j else -1], "plastic", white)
        patch(p, v, faces, "plastic", [red if i < 3 or i == 6 else white for j in range(n - 1) for i in range(sides)])


def mug(p: Mesh, tint: Tint = PLAIN, r: float = 0.04, h: float = 0.09, inside: str = "#3a2010") -> None:
    """Glazed, whoever's tint it was asked for in."""
    t = (*(min(1.0, c * GLAZED) for c in tint[:3]), 0)
    p.lathe([(r * 0.8, 0), (r * 0.93, 0.004), (r, 0.013), (r, h - 0.003), (r * 0.97, h), (r * 0.92, h - 0.003), (r * 0.91, h - 0.014)], "glaze", 18, tint=t)
    disc(p, (0, 0, h - 0.014), r * 0.92, "glaze", srgb(inside, "glaze"), 18)
    a = np.linspace(-1.25, 1.25, 8)
    p.tube(np.c_[r - 0.004 + 0.029 * np.cos(a) ** 0.8, a * 0, h * 0.52 + 0.028 * np.sin(a)], 0.005 + 0.0015 * (np.abs(a) / 1.25) ** 3, "glaze", 7, t, caps=False)


def plate(p: Mesh, r: float = 0.11, tint: Tint = (0.55, 0.55, 0.53, 0), rim: Tint | None = None, sides: int = 20) -> None:
    """Thick, its well sunk, its lip rolled, on a foot."""
    n, white = sides, (*(min(1.0, c * GLAZED) for c in tint[:3]), 0)
    edge = (*(min(1.0, c * GLAZED) for c in rim[:3]), 0) if rim else white
    disc(p, (0, 0, 0.006), r * 0.6, "glaze", white, n)
    p.lathe([(r * 1.004, 0.0172), (r * 0.992, 0.0196), (r * 0.72, 0.0112), (r * 0.6, 0.006)], "glaze", n, tint=white)
    p.lathe([(r * 0.6, 0.0), (r * 0.65, 0.0035), (r * 1.004, 0.0172)], "glaze", n, tint=dim(white, 0.85))
    if rim:
        p.lathe([(r * 0.978, 0.0198), (r * 0.9, 0.0174)], "glaze", n, tint=edge)


def glassware(p: Mesh, prof: Sequence[tuple[float, float]], sides: int = 14, lines: Sequence[float] = (-1.0, -2.25)) -> None:
    """Clear glass where there is none to be had (behind the windows of other people's houses): the light it gathers in its lip and its foot, and streaks down its wall, thin and tapering, on the side of the window and
    faintly on the far one. prof: its wall from the bottom to the lip, (radius, height)."""
    if p.through is not None:
        p.clear([*prof, *((max(r - 0.0012, 0.0004), z) for r, z in prof[::-1])], sides)
        return
    q = np.asarray(prof, float)
    r, z = q[-1]
    p.lathe([(r + 0.0004, z - 0.0012), (r + 0.0002, z + 0.0004), (r - 0.0014, z)], "chrome", sides, tint=(0.62, 0.63, 0.66, 0))
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    s = np.linspace(0.06, 0.94, 5)
    rr, zz = np.interp(s * run[-1], run, q[:, 0]), np.interp(s * run[-1], run, q[:, 1])
    wide = np.sin(s * math.pi) ** 0.7
    for a, k, tone in [(lines[0], 0.0022, 0.62), *((a, 0.0011, 0.5) for a in lines[1:]), (1.7, 0.0008, 0.32)]:
        way = np.array([math.cos(a), math.sin(a)])
        side = np.array([-way[1], way[0]])
        mid = np.c_[np.outer(rr, way), zz]
        off = np.c_[np.outer(k * wide, side), np.zeros(5)]
        v = np.vstack([mid - off, mid + off])
        f = [(i, 5 + i, 6 + i, i + 1) for i in range(4)]
        p.add(v, f if a > 0 else [g[::-1] for g in f], "chrome", (tone, tone, tone * 1.05, 0), smooth=True)  # each from the window's side


def finer(x: np.ndarray) -> np.ndarray:
    """A sheet with a row put between each two, on a smooth line through them."""
    for ax in (0, 1):
        q = np.moveaxis(x, ax, 0)
        far = np.concatenate([2 * q[:1] - q[1:2], q, 2 * q[-1:] - q[-2:-1]])
        mid = (9 * (far[1:-2] + far[2:-1]) - far[:-3] - far[3:]) / 16
        out = np.empty((2 * len(q) - 1, *q.shape[1:]))
        out[::2], out[1::2] = q, mid
        x = np.moveaxis(out, 0, ax)
    return x


def cookies(p: Mesh, rng: Rng, n: int = 4) -> None:
    """On a plate, baked by hand: each spread a little otherwise, brown at its rim, cracked on top, chips sunk in it; one with a bite out of it, crumbs beside the plate."""
    plate(p, 0.12, rim=srgb("#8a2a28", "trim"), sides=22)
    own = np.random.default_rng(n + 3)
    brown, gold = srgb("#8a5426"), srgb("#c48a48")
    for i in range(n):
        ang, r = i * 2.4 + 0.4, 0.02 + 0.045 * (i > 0)
        c = np.array((r * math.cos(ang), r * math.sin(ang), 0.012 + 0.0095 * (i // 2)))
        m = 18
        a = np.arange(m) / m * 2 * math.pi
        rad = 0.0355 * (1 + 0.045 * np.sin(a * 2 + i) + 0.03 * np.sin(a * 5 + 2 * i))
        if i == n - 1:  # bitten: three teeth wide, out of the side toward the window
            gone = np.abs((a - 4.4 + math.pi) % (2 * math.pi) - math.pi)
            rad = np.where(gone < 0.62, rad * (0.56 + 0.07 * np.abs(np.sin(gone * 9))), rad)
        ring = lambda k, z, a=a, rad=rad, c=c, m=m: np.c_[c[0] + rad * k * np.cos(a), c[1] + rad * k * np.sin(a), np.full(m, c[2] + z) + 0.0007 * np.sin(a * 7)]
        v = np.vstack([ring(0.93, 0.0), ring(1.0, 0.004), ring(0.93, 0.0085), ring(0.55, 0.0112), [c + (0, 0, 0.0118)]])
        ink = np.vstack([np.tile(dim(brown, 0.8), (m, 1)), np.tile(brown, (m, 1)), np.tile(dim(gold, 0.92), (m, 1)), np.tile(gold, (m, 1)), [dim(gold, 1.06)]])
        ink[2 * m : 4 * m, :3] *= 1 + 0.09 * np.sin(np.tile(a, 2) * 6 + i)[:, None]
        p.add(v, [*((j * m + k, j * m + (k + 1) % m, (j + 1) * m + (k + 1) % m, (j + 1) * m + k) for j in range(3) for k in range(m)), *((3 * m + k, 3 * m + (k + 1) % m, 4 * m) for k in range(m))], "paint", np.clip(ink, 0, 1), smooth=True)
        for j in range(6):
            t, e = j * 2.4 + i, 0.0055 + 0.0088 * math.sqrt(j)
            if i == n - 1 and abs((t % 6.283) - 4.4) < 0.9:
                continue
            p.lathe([(0.0043, -0.001), (0.0034, 0.0019), (0.0004, 0.0033)], "plastic", 7, (c[0] + e * math.cos(t), c[1] + e * math.sin(t), c[2] + 0.0112 - 9 * max(0.0, e - 0.02) ** 2), srgb("#241008", "plastic"))
    for _ in range(5):  # crumbs beside it
        x, y, s = float(rng.uniform(-0.17, 0.17)), float(rng.uniform(-0.19, -0.12)), float(own.uniform(0.0016, 0.0036))
        ball(p, (x, y, s * 0.6), s, "paint", dim(gold, float(own.uniform(0.6, 1.1))), 6, 3, 0.7)


def milk(p: Mesh, full: float = 0.45) -> None:
    """A glass, drunk to `full`. The film the milk left on its side is what tells that it was just now."""
    r, h = 0.032, 0.125
    p.lathe([(r * 0.8, 0.004), (r * 0.86, 0.008), (r * (0.86 + 0.14 * full), h * full)], "glaze", 24, tint=(1, 1, 0.95, 0))
    disc(p, (0, 0, h * full), r * (0.86 + 0.14 * full), "glaze", (1, 1, 0.97, 0), 24)
    p.lathe([(r * 1.0, h - 0.003), (r * 1.03, h - 0.001), (r * 1.0, h + 0.001)], "chrome", 24, tint=(0.6, 0.6, 0.62, 0))
    p.lathe([(r * 0.7, 0.0), (r * 0.84, 0.001), (r * 0.86, 0.005)], "chrome", 24, tint=(0.5, 0.5, 0.52, 0))
    for i in range(4):
        x = i * 1.57 + 0.4
        q = [(r * math.cos(x + s) * k, r * math.sin(x + s) * k, z) for s, k, z in ((0, 0.93, h * full), (0.12, 0.93, h * full), (0.12, 1.01, h), (0, 1.01, h))]
        p.poly(q, "chrome", (0.45, 0.45, 0.47, 0))


def bear(p: Mesh, tint: Tint, k: float = 1.0, bow: Tint | None = None, fine: int = 1, seed: int | None = None, **how: object) -> plush.Skin:
    """Sitting, legs out in front of him, loved for years: tools/kit/plush.py, where the rest of what he can be told is written. Without a seed each colour and size is one of his own."""
    return plush.bear(p, tint, k, bow, fine=fine, seed=round(1000 * (tint[0] + 2 * tint[1] + k)) % 97 if seed is None else seed, **how)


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
    n = 16
    a = np.arange(n) / n * 2 * math.pi
    sole = np.c_[(0.043 - 0.006 * np.sin(a)) * np.cos(a), 0.132 * np.sin(a)]
    for x, y, yaw in ((-0.075, 0, 4), (0.085, -0.05, -24)):
        with at(p, (x, y, 0), yaw):
            v = np.vstack([np.c_[sole, np.zeros(n)], np.c_[sole * 1.04, np.full(n, 0.016)], np.c_[sole * 0.9, np.full(n, 0.024)]])
            p.add(v, [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(2) for i in range(n)], "wool", dim(tint, 0.65), smooth=True)
            p.poly(v[2 * n :], "wool", dim(tint, 0.8))
            # Its upper: a vault over the toes, open behind, with a fur edge
            def upper(u: np.ndarray, w: np.ndarray) -> np.ndarray:
                y = -0.1335 + 0.1355 * w  # along the sole, from its toe to the instep
                under = 0.008 * np.clip(1 - w / 0.16, 0, 1)
                half = (0.047 - 0.0065 * y / 0.132) * np.sqrt(np.clip(1 - (y / 0.1365) ** 2, 0.0, 1))
                rise = 0.071 * np.sin(np.clip(w * 1.35, 0, 1) * math.pi / 2) ** 0.62 * (0.8 + 0.2 * w)
                return np.c_[-half * np.sign(np.cos(u * math.pi)) * np.abs(np.cos(u * math.pi)) ** 0.8, y, 0.014 - under + rise * np.sin(u * math.pi) ** 0.72]
            p.grid(upper, 11, 7, "wool", tint)
            p.grid(lambda u, w: upper(1 - u, 0.12 + 0.88 * w) * (0.93, 1, 0.93) + (0, 0.0006, 0), 8, 2, "wool", dim(tint, 0.4))
            q = np.linspace(0, math.pi, 10)
            p.tube(np.c_[-0.047 * np.sign(np.cos(q)) * np.abs(np.cos(q)) ** 0.8, np.full(10, 0.002), 0.015 + 0.071 * np.sin(q) ** 0.72], 0.0095 + 0.0012 * np.sin(q * 9), "wool", 7, (0.85, 0.82, 0.75, 0))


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
    """kind: poinsettia (red leaves in whorls over green ones), fern (fronds with their leaflets, arching over its pot), ivy (long strands down the front)."""
    with at(p, scale=k):
        t = pot or srgb("#9a5a3a")
        p.lathe([(0.058, 0), (0.06, 0.004), (0.078, 0.095), (0.0775, 0.097), (0.087, 0.098), (0.09, 0.124), (0.088, 0.128), (0.08, 0.126), (0.075, 0.11)], "paint" if pot is None else "plastic", 28, tint=t)
        disc(p, (0, 0, 0.112), 0.078, "paint", srgb("#1e140e"), 28)

        def leaf(c: np.ndarray, way: np.ndarray, long: float, wide: float, tint: Tint, sag: float = 0.3) -> None:
            """Pointed, folded along its rib, bent under its own weight; seen from above and below."""
            way = way / np.linalg.norm(way)
            side = np.cross(way, (0, 0, 1.0))
            side /= max(np.linalg.norm(side), 1e-6)
            s = np.array([0.0, 0.3, 0.62, 1.0])
            rib = c + np.outer(s * long, way) + np.c_[s * 0, s * 0, long * (0.12 * np.sin(s * math.pi) - sag * s**2)]
            half = wide * np.array([0.06, 0.5, 0.42, 0.0])
            up = np.cross(side, way)
            v = np.vstack([rib - half[:, None] * side + 0.16 * half[:, None] * up, rib, rib + half[:, None] * side + 0.16 * half[:, None] * up])
            f = [(i + 4 * j, i + 1 + 4 * j, i + 5 + 4 * j, i + 4 + 4 * j) for j in range(2) for i in range(3)]
            ink = np.vstack([np.tile(np.array(dim(tint, m)), (4, 1)) * np.c_[np.array([0.7, 0.95, 1.1, 1.2])[:, None].repeat(3, 1), np.ones(4)] for m in (1.05, 0.72, 0.95)])
            p.add(v, f + [g[::-1] for g in f], "paint", np.clip(ink, 0, 1), smooth=True)

        if kind == "poinsettia":
            green, red = srgb("#28482a"), srgb("#b0181c")
            for h in range(6):
                a = h * 2.4
                c = np.array([0.1 * math.cos(a) * (h > 0), 0.1 * math.sin(a) * (h > 0), 0.3 + 0.05 * math.sin(h * 1.7)])
                p.tube([(c[0] * 0.2, c[1] * 0.2, 0.11), (c[0] * 0.7, c[1] * 0.7, 0.2), c], [0.0045, 0.004, 0.003], "paint", 4, dim(green, 1.2), caps=False)
                for i in range(7):
                    t_ = i * 0.898 + h
                    leaf(c + (0, 0, 0.004 * (i % 2)), np.array([math.cos(t_), math.sin(t_), 0.2 if i % 2 else 0.05]), 0.098 if i % 2 else 0.075, 0.046, dim(red, 0.9 + 0.2 * (i % 3) / 2), 0.2)
                for i in range(3):
                    t_ = i * 2.1 + h * 0.7
                    leaf(c - (0, 0, 0.05), np.array([math.cos(t_), math.sin(t_), -0.05]), 0.125, 0.062, green, 0.35)
                for i in range(3):
                    ball(p, c + (0.007 * math.cos(i * 2.1), 0.007 * math.sin(i * 2.1), 0.011), 0.0052, "paint", srgb("#c8a020"), 5, 3)
        elif kind == "fern":
            base = srgb("#3c6434")
            for i in range(17):
                a, up, long = i * 2.4 + float(rng.uniform(-0.2, 0.2)), float(rng.uniform(0.35, 1.5)), float(rng.uniform(0.24, 0.38))
                flat_ = np.array([math.cos(a), math.sin(a), 0.0])
                n = 9
                s = np.linspace(0, 1, n)
                rise = np.sin(np.minimum(s * 1.25, 1.6)) * up * 0.32 - 0.42 * s**2.4 * long / 0.3
                stem = np.array([0, 0, 0.115]) + np.outer(s * long / math.sqrt(1 + 0.4 * up * up), flat_) + np.c_[s * 0, s * 0, rise * long]
                across = np.array([-flat_[1], flat_[0], 0.0])
                tint = dim(base, float(rng.uniform(0.7, 1.3)))
                reach = 0.036 * np.sin(np.clip(s * 0.95 + 0.1, 0, 1) * math.pi) ** 0.6
                d = np.gradient(stem, axis=0)
                for side in (-1, 1):  # a comb of leaflets to either side of its stem
                    pts, faces = [], []
                    for j in range(1, n):
                        b = len(pts)
                        tip = stem[j] + side * across * reach[j] + d[j] * 0.35 - (0, 0, 0.006 + 0.008 * s[j])
                        pts += [stem[j] - d[j] * 0.36, stem[j] + d[j] * 0.36, tip]
                        faces += [(b, b + 1, b + 2), (b + 2, b + 1, b)]
                    p.add(np.array(pts), faces, "paint", np.array([dim(tint, 0.75), dim(tint, 0.8), dim(tint, 1.3)] * (n - 1)), smooth=True)
        else:
            for _ in range(7):
                t_ = -math.pi / 2 + rng.uniform(-1.5, 1.5)
                c, drop = np.array([0.08 * math.cos(t_), 0.08 * math.sin(t_), 0.13]), rng.uniform(0.15, 0.75)
                strand = []
                for j in range(max(3, int(drop / 0.07))):
                    q = c + (rng.uniform(-0.03, 0.03) + 0.05 * math.cos(t_) * min(1, j / 2), -0.05 * min(1, j / 2) + rng.uniform(-0.012, 0.012), 0.04 * (j < 2) - j * 0.07)
                    strand.append(q)
                    w = rng.uniform(-1, 1)
                    leaf(q, np.array([w, -0.8, 0.1]), 0.072, 0.062, dim(srgb("#3a6236"), rng.uniform(0.6, 1.4)), 0.5)
                p.tube(strand, 0.0018, "paint", 3, srgb("#4a5a30"), caps=False)
