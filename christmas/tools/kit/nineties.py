"""What says 1996 in a house without a word: things of plastic with a lead that goes to a socket, and somebody's handwriting on them. Every one is a function with a frame, a colour and a seed; it stands on z 0 at the origin,
its front to -y, middle of its width at x 0, and is sound from 25 cm away. fine=False: the cheap one for a shelf nobody reaches or a room behind glass. How each is called, its size and its triangles: out/v6/nineties/THINGS.md.

    from nineties import answering_machine, lead, radio
    with at(p, (x, y, z), yaw):
        red = answering_machine(p)                                      # red.lo, red.hi: the lit lens alone, in the asset's axes, as Asset.piece wants them
        lead(p, [(0.05, 0.1, 0.012), (0.09, 0.14, 0.004), ...], rest=0.0)   # its cord, which never dips under `rest`

Makers there are none; what is printed on them lies on the sheet `nineties` (prints.py, out/v6/nineties/prints/sheet.py)."""

from __future__ import annotations

import math
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import numpy as np
from kit import PLAIN, Mesh, Tint, Vec, srgb
from prints import covered, hang

sys.path.append(str(Path(__file__).resolve().parents[1] / "rooms"))

Array = np.ndarray
JET, CHARCOAL, PUTTY, BONE, SILVER = "#19191c", "#2f3034", "#b9b19c", "#d6d0be", "#8d8f94"
"""What such things were made in: black, charcoal, the beige of offices, the white that has yellowed, painted silver."""


class Lens(NamedTuple):
    """The box round one small thing that shall be a piece of its own, in the asset's axes: a.piece("red", *lens, "comes", when="call"). Its dead twin under it lies outside of the box."""

    lo: tuple[float, float, float]
    hi: tuple[float, float, float]


# --- Frames, rings, skins
@contextmanager
def at(p: Mesh, where: Vec = (0, 0, 0), yaw: float = 0, pitch: float = 0, roll: float = 0, scale: float | Vec = 1) -> Iterator[Mesh]:
    p.push(where, yaw, pitch, roll, scale)
    try:
        yield p
    finally:
        p.pop()


def dye(hue: str | Tint, mat: str = "plastic", k: float = 1.0) -> Tint:
    t = srgb(hue, mat) if isinstance(hue, str) else hue
    return (*(min(1.0, c * k) for c in t[:3]), 0.0)


def moulded(hue: str) -> str:
    """Which plastic can be that light: tints end at twice a material's own colour."""
    return "trim" if max(int(hue.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4)) > 172 else "plastic"


def lit(hue: str, much: float) -> Tint:
    lin = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in (int(hue.lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4))]
    return (*lin, min(1.0, much / 8))


def ring(x0: float, y0: float, x1: float, y1: float, r: float = 0.0, n: int = 4) -> Array:
    """A rectangle with round corners, 4 (n + 1) points against the clock from its lower right one: two of the same n go corner to corner."""
    r = min(r, (x1 - x0) / 2, (y1 - y0) / 2)
    t = np.linspace(-math.pi / 2, 0, n + 1)
    return np.vstack([np.c_[cx + r * (sx + np.cos(t + k * math.pi / 2)), cy + r * (sy + np.sin(t + k * math.pi / 2))] for k, (cx, cy, sx, sy) in enumerate(((x1, y0, -1, 1), (x1, y1, -1, -1), (x0, y1, 1, -1), (x0, y0, 1, 1)))])


def up(q: Array, z: float | Array) -> Array:
    return np.c_[q, np.broadcast_to(z, len(q))]


def skin(p: Mesh, rings: Sequence[Array], mat: str, tint: Tint, cap: bool = False, foot: bool = False, smooth: bool = True) -> None:
    """Over rings of equally many points, from the lowest up."""
    n = len(rings[0])
    v, faces = np.vstack(rings), [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(len(rings) - 1) for i in range(n)]
    p.add(v, faces, mat, tint, smooth=smooth)
    if cap:
        p.add(rings[-1], [range(n)], mat, tint)
    if foot:
        p.add(rings[0], [range(n)[::-1]], mat, tint)


def hull(p: Mesh, w: float, h: float, deep: float | Array, r: float, e: float, mat: str, tint: Tint, n: int = 5, m: int = 4, back: float | None = None, seams: Sequence[float] = (), shut: bool = True, waist: float = 0.0) -> Array:
    """A moulded case whose face lies in z 0, middle at the origin, its body going down to -deep (one number, or one for each corner of the outline: what stands on a table with its face aslant). r: round corners of the face; e: how
    round the edge is; back: that of the other end; seams: depths at which two halves meet, a groove of 0.6 mm; waist: how much narrower it is at the back. Gives the rim that is left for `face`."""
    line = lambda g: ring(-w / 2 + g, -h / 2 + g, w / 2 - g, h / 2 - g, max(r - g, 0.0003), n)
    low = -np.broadcast_to(np.asarray(deep, float), 4 * (n + 1))
    b = e if back is None else back
    rows = [up(line(waist + b), low), *([up(line(waist + b * 0.29), low + b * 0.29)] if b > 0.002 else []), up(line(waist), low + b)]
    for s in sorted(seams, reverse=True):
        g = waist * s / float(np.max(-low))
        rows += [up(line(g), -s - 0.0007), up(line(g + 0.0007), -s - 0.0003), up(line(g + 0.0007), -s + 0.0003), up(line(g), -s + 0.0007)]
    rows += [up(line(e * (1 - math.cos(t))), -e * (1 - math.sin(t))) for t in np.linspace(0, math.pi / 2, m + 1)]
    skin(p, rows, mat, tint, foot=shut)
    return line(e)


class Hole(NamedTuple):
    """In a face: where, how round its corners, how deep, and what its floor is of."""

    x0: float
    y0: float
    x1: float
    y1: float
    r: float = 0.0015
    deep: float = 0.004
    mat: str = "plastic"
    tint: Tint = (0.02, 0.02, 0.022, 0)
    floor: bool = True


def face(p: Mesh, rim: Array, mat: str, tint: Tint, cells: Sequence[tuple[tuple[float, float, float, float], Hole | None]] = (), z: float = 0.0) -> None:
    """Closes a hull. cells: rectangles that together fill one rectangle inside the rim, each with a hole in it or none."""
    n = len(rim) // 4 - 1
    if not cells:
        p.add(up(rim, z), [range(len(rim))], mat, tint)
        return
    box = np.array([c for c, _ in cells])
    whole = ring(box[:, 0].min(), box[:, 1].min(), box[:, 2].max(), box[:, 3].max(), 0, n)
    between(p, rim, whole, z, mat, tint)
    for c, hole in cells:
        if hole is None:
            p.poly([(c[0], c[1], z), (c[2], c[1], z), (c[2], c[3], z), (c[0], c[3], z)], mat, tint)
            continue
        o, i = ring(*c, 0, n), ring(*hole[:4], hole.r, n)
        lip = 0.0004
        between(p, o, ring(hole.x0 - lip, hole.y0 - lip, hole.x1 + lip, hole.y1 + lip, hole.r + lip, n), z, mat, tint)
        rows = [up(ring(hole.x0 - lip, hole.y0 - lip, hole.x1 + lip, hole.y1 + lip, hole.r + lip, n), z), up(i, z - lip), up(i, z - hole.deep)]
        k = len(i)
        p.add(np.vstack(rows), [(j * k + (q + 1) % k, j * k + q, (j + 1) * k + q, (j + 1) * k + (q + 1) % k)[::-1] for j in range(2) for q in range(k)], mat, dye(tint, mat, 0.8))
        if hole.floor:
            p.add(rows[-1], [range(k)], hole.mat, hole.tint)


def between(p: Mesh, outer: Array, inner: Array, z: float, mat: str, tint: Tint) -> None:
    """The flat ring from one outline to another inside of it."""
    n = len(outer)
    faces = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    v = up(np.vstack([outer, inner]), z)
    # Corners that are not round fall together: what has no width is left out.
    faces = [f for f in ([k for q, k in enumerate(f) if np.abs(v[k] - v[f[q - 1]]).max() > 1e-7] for f in faces) if len(f) > 2]
    p.add(v, faces, mat, tint)


def bars(p: Mesh, x0: float, y0: float, x1: float, y1: float, many: int, mat: str, tint: Tint, share: float = 0.55, tall: float = 0.0022, upright: bool = False, z: float = 0.0, top: float = -0.0003) -> None:
    """The bars of a grille over a hole: round on top, one sees the dark between them."""
    a, b = (x0, x1) if upright else (y0, y1)
    step = (b - a) / many
    for k in range(many):
        c, w = a + (k + 0.5) * step, step * share / 2
        prof = ((-w, top - tall), (-w, top - 0.35 * w), (-0.5 * w, top), (0.5 * w, top), (w, top - 0.35 * w), (w, top - tall))
        v = np.array([(c + u, s, z + d) if upright else (s, c + u, z + d) for s in ((y0, y1) if upright else (x0, x1)) for u, d in prof])
        f = [(i, i + 1, 7 + i, 6 + i) for i in range(5)]
        p.add(v, f if upright else [q[::-1] for q in f], mat, tint, smooth=True)


def key(p: Mesh, x0: float, y0: float, x1: float, y1: float, tall: float, mat: str, tint: Tint, r: float = 0.0012, z: float = 0.0, e: float = 0.0006, n: int = 2) -> None:
    """A button that stands out by `tall`, its edge broken."""
    o = lambda g: ring(x0 + g, y0 + g, x1 - g, y1 - g, max(r - g, 0.0002), n)
    skin(p, [up(o(0), z), up(o(0), z + tall - e), up(o(e * 0.3), z + tall - e * 0.3), up(o(e), z + tall)], mat, tint, cap=True)


def knob(p: Mesh, x: float, y: float, r: float, tall: float, mat: str, tint: Tint, ribs: int = 0, sides: int = 24, z: float = 0.0, line: float | None = None) -> None:
    """A round one, turned; ribs: a rim to grip; line: the angle at which its mark stands, degrees."""
    with at(p, (x, y, z)):
        if ribs:
            t = np.arange(2 * ribs) / (2 * ribs) * 2 * math.pi
            e = np.where(np.arange(2 * ribs) % 2, 0.955, 1.0) * r
            o = np.c_[e * np.cos(t), e * np.sin(t)]
            skin(p, [up(o, 0), up(o, tall - 0.0008), up(o * 0.95, tall)], mat, tint, cap=True, smooth=False)
        else:
            p.lathe([(r * 1.04, 0), (r, tall * 0.35), (r * 0.985, tall - 0.0009), (r * 0.95, tall - 0.0003), (r * 0.9, tall), (r * 0.6, tall - 0.0002), (0.0001, tall - 0.0003)], mat, sides, tint=tint)
        if line is not None:
            with at(p, (0, 0, tall + 0.0002), line):
                p.poly([(-0.0005, r * 0.3, 0), (0.0005, r * 0.3, 0), (0.0005, r * 0.88, 0), (-0.0005, r * 0.88, 0)], "plastic", dye("#e8e4d8"))


def round_(p: Mesh, x: float, y: float, z: float, r: float, mat: str, tint: Tint, sides: int = 16) -> None:
    t = np.arange(sides) / sides * 2 * math.pi
    p.poly(np.c_[x + r * np.cos(t), y + r * np.sin(t), np.full(sides, z)], mat, tint)


def picture(p: Mesh, name: str, w: float, h: float, x: float = 0.0, y: float = 0.0, z: float = 0.0002, turn: float = 0.0, kind: str = "wares") -> None:
    """One of the sheet's, lying face up in the frame's z, its upper edge to +y."""
    with at(p, (x, y, z), turn), at(p, pitch=-90):
        hang(p, kind, name, w, h, 0.0)


def lens(p: Mesh, x: float, y: float, r: float, hue: str, on: bool, much: float = 5.0, z: float = 0.0) -> Lens:
    """A small lamp in a face: its bezel, the dead lens deep in it, and, if on, a burning one over that."""
    with at(p, (x, y, z)):
        p.lathe([(r * 2.0, 0.0), (r * 1.98, 0.0008), (r * 1.85, 0.0011), (r * 1.66, 0.0008), (r * 1.6, 0.0)], "plastic", 18, tint=dye("#0e0e10"))
        dead = [c * 0.12 for c in lit(hue, 1)[:3]]
        round_(p, 0, 0, 0.00025, r * 1.62, "plastic", (dead[0] + 0.02, dead[1] + 0.012, dead[2] + 0.012, 0), 14)
        rows = [(r, 0.0011), (r * 0.96, 0.0017), (r * 0.74, 0.0024), (r * 0.4, 0.0028), (0.0001, 0.0029)]
        if on:
            p.lathe(rows, "lit", 14, tint=lit(hue, much))
        q = np.array([p.world((a * math.cos(t), a * math.sin(t), b)) for a, b in rows for t in np.arange(16) / 16 * 2 * math.pi])
    return Lens(tuple(np.round(q.min(0) - 0.0002, 5).tolist()), tuple(np.round(q.max(0) + 0.0003, 5).tolist()))


SEGMENTS = {"0": "tblrLR", "1": "rR", "2": "tmbRl", "3": "tmbrR", "4": "mLRr", "5": "tmbLr", "6": "tmbLlr", "7": "tRr", "8": "tmblrLR", "9": "tmbrLR", " ": "", "-": "m"}


def digits(p: Mesh, text: str, x: float, y: float, tall: float, hue: str, much: float, z: float = 0.0003, mat: str = "lit") -> Lens:
    """Numbers in seven strokes, as a clock burns them, leaning a little; from their lower left corner. ':' between."""
    k, box = tall / 0.01, []
    ink = lit(hue, much) if mat == "lit" else dye(hue, mat)
    for ch in text:
        if ch == ":":
            for v in (0.3, 0.7):
                q = [(x + a + 0.14 * tall * v, y + v * tall + b, z) for a, b in ((0, 0), (0.0011 * k, 0), (0.0011 * k, 0.0011 * k), (0, 0.0011 * k))]
                p.poly(q, mat, ink)
                box += q
            x += 0.0032 * k
            continue
        w, h, s, g = 0.0052 * k, tall, 0.00105 * k, 0.00022 * k
        for c in SEGMENTS[ch]:
            if c in "tmb":
                m = {"b": s / 2, "m": h / 2, "t": h - s / 2}[c]
                q = [(g + s * 0.5, m), (g + s, m - s / 2), (w - g - s, m - s / 2), (w - g - s * 0.5, m), (w - g - s, m + s / 2), (g + s, m + s / 2)]
            else:
                a, lo = (s / 2 if c in "lL" else w - s / 2), (0 if c in "lr" else h / 2)
                q = [(a, lo + g + s * 0.5), (a + s / 2, lo + g + s), (a + s / 2, lo + h / 2 - g - s), (a, lo + h / 2 - g - s * 0.5), (a - s / 2, lo + h / 2 - g - s), (a - s / 2, lo + g + s)]
            q = [(x + a + 0.14 * b, y + b, z) for a, b in q]
            p.poly(q, mat, ink)
            box += q
        x += 0.0076 * k
    w_ = np.array([p.world(q) for q in box])
    return Lens(tuple(np.round(w_.min(0) - 0.0002, 5).tolist()), tuple(np.round(w_.max(0) + 0.0002, 5).tolist()))


# --- Leads
def curve(points: Sequence[Vec], fine: int = 5, rest: float | None = None) -> Array:
    """An easy line through the points that never dips under `rest`, not between them either."""
    q = np.asarray(points, float)
    s = np.linspace(0, len(q) - 1, (len(q) - 1) * fine + 1)
    e = np.vstack([2 * q[0] - q[1], q, 2 * q[-1] - q[-2]])
    i = np.minimum(s.astype(int), len(q) - 2)
    f = (s - i)[:, None]
    a, b, c, d = e[i], e[i + 1], e[i + 2], e[i + 3]
    out = 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f**2 + (3 * b - a - 3 * c + d) * f**3)
    if rest is not None:
        out[:, 2] = np.maximum(out[:, 2], rest)
    return out


def lead(p: Mesh, points: Sequence[Vec], r: float = 0.0022, tint: Tint | str = JET, rest: float | None = None, sides: int = 7, fine: int = 5) -> Array:
    """A cord through the points; rest: the height of what it lies on, its underside stays 0.3 mm over that. Gives its middle line."""
    q = curve(points, fine, None if rest is None else rest + r + 0.0003)
    p.tube(q, r, "plastic", sides, dye(tint), caps=False)
    return q


def coiled(p: Mesh, points: Sequence[Vec], r: float = 0.006, wire: float = 0.0015, turns: int = 40, tint: Tint | str = JET, rest: float | None = None, around: int = 9) -> None:
    """A lead wound like a spring along the points: receivers have them."""
    q = curve(points, 6, None if rest is None else rest + r + wire)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    s = np.linspace(0, run[-1], turns * around + 1)
    c = np.stack([np.interp(s, run, q[:, k]) for k in range(3)], -1)
    d = np.gradient(c, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    u = np.cross(d, (0.01, 0.02, 1.0))
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
    t = np.arange(len(s)) / around * 2 * math.pi
    ease = np.clip(np.minimum(s, run[-1] - s) / 0.012, 0, 1)[:, None]
    p.tube(c + ease * r * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * np.cross(d, u)), wire, "plastic", 5, dye(tint), caps=False)


def adapter(p: Mesh, tint: str = JET, plate: bool = False, turn: int = -1) -> Array:
    """A mains adapter, the black block, in a socket whose plate lies in the plane y 0 with its middle at the origin, the room at -y. plate: the plate too. Gives, in the frame that is current, where its lead begins."""
    if plate:
        with at(p, pitch=90):
            face(p, hull(p, 0.07, 0.115, 0.005, 0.004, 0.002, "plastic", dye(BONE), 3, 2, shut=False), "plastic", dye(BONE))
        for z in (-0.022, 0.022):
            for x, h in ((-0.0064, 0.0052), (0.0064, 0.0042)):
                p.poly([(x - 0.0012, -0.0004, z - h), (x + 0.0012, -0.0004, z - h), (x + 0.0012, -0.0004, z + h), (x - 0.0012, -0.0004, z + h)], "plastic", dye("#1a1814"))
    with at(p, (0, -0.041, -0.022), pitch=90):
        face(p, hull(p, 0.05, 0.062, 0.041, 0.005, 0.003, "plastic", dye(tint), 3, 2, back=0.0004, seams=(0.02,), shut=False), "plastic", dye(tint))
        p.poly([(-0.018, -0.02, 0.0002), (0.018, -0.02, 0.0002), (0.018, 0.012, 0.0002), (-0.018, 0.012, 0.0002)], "paper", dye("#a8a69c", "paper"))
        for k in range(5):
            p.poly([(-0.015, 0.006 - 0.005 * k, 0.0004), (0.006 + 0.004 * (k % 3), 0.006 - 0.005 * k, 0.0004), (0.006 + 0.004 * (k % 3), 0.0072 - 0.005 * k, 0.0004), (-0.015, 0.0072 - 0.005 * k, 0.0004)], "paper", dye("#2a2a2c", "paper"))
    z = -0.022 + turn * 0.031
    with at(p, (0, -0.022, z), pitch=0 if turn > 0 else 180):
        p.lathe([(0.004, -0.001), (0.0036, 0.005), (0.0027, 0.0054), (0.0027, 0.0068), (0.0033, 0.0072), (0.003, 0.012), (0.0022, 0.013)], "plastic", 10, tint=dye(tint))
    return np.array((0, -0.022, z + turn * 0.012))


# --- Tapes
def music_cassette(p: Mesh, label: str = "n_mc1", hue: str = "#2a2a2d", fine: bool = True) -> None:
    """A compact cassette lying on its back, the edge with the tape in it to -y: 0.1 by 0.064 by 0.009."""
    t = dye(hue)
    with at(p, (0, 0, 0.0088)):
        face(p, hull(p, 0.1004, 0.0638, 0.0088, 0.0022, 0.0007, "plastic", t, 3 if fine else 1, 2 if fine else 1, seams=(0.0044,) if fine else ()), "plastic", t)
        picture(p, label, 0.0895, 0.0425, 0, 0.0085)
        if not fine:
            return
        n = 3
        for q, z, w in ((ring(-0.0365, -0.0319, 0.0365, -0.0168, 0.001, n), 0.0, 1.0), (None, 0.0016, 0.93)):  # it is thicker where the heads come in
            foot = ring(-0.0365, -0.0316, 0.0365, -0.0166, 0.001, n) if q is None else None
            if foot is not None:
                top = np.c_[foot[:, 0] * np.where(foot[:, 1] > -0.024, 0.915, 0.985), foot[:, 1] * [1.0]]
                skin(p, [up(foot, 0), up(top, z - 0.0003), up(top * [0.99, 1] + [0, 0], z)], "plastic", dye(t, k=1.12), cap=True)
        win = ring(-0.0285, 0.0032, 0.0285, 0.0142, 0.0055, n)
        p.add(up(win, 0.0007), [range(len(win))], "plastic", (0.015, 0.015, 0.016, 0))
        p.poly([(-0.0115, 0.0045, 0.001), (0.0115, 0.0045, 0.001), (0.0115, 0.0129, 0.001), (-0.0115, 0.0129, 0.001)], "plastic", dye("#241812"))
        for s, turn in ((-1, 10), (1, 34)):
            a = np.arange(24) / 24 * 2 * math.pi
            tooth = np.where(np.arange(24) % 4 < 1, 0.0031, 0.0043)
            o, i = np.c_[0.0053 * np.cos(a), 0.0053 * np.sin(a)], np.c_[tooth * np.cos(a), tooth * np.sin(a)]
            with at(p, (s * 0.02125, 0.0087, 0), turn):
                between(p, o, i, 0.0012, "plastic", dye("#d8d4c8"))
        for x, y in ((-0.0465, 0.028), (0.0465, 0.028), (-0.0465, -0.0278), (0.0465, -0.0278)):
            round_(p, x, y, 0.0002, 0.0017, "metal", (0.32, 0.32, 0.33, 0), 8)


def answering_machine(p: Mesh, hue: str = CHARCOAL, lamp: bool = True, label: str = "n_mc2", fine: bool = True) -> Lens:
    """For the line: one cassette under a smoked lid, a loudspeaker, a bar to press, a red lamp. 0.17 wide, 0.205 deep, 0.035 high in front, 0.06 at the back. Its leads leave at (-0.05, 0.1, 0.014) for the telephone's
    wall and at (0.045, 0.1, 0.014) for the mains. lamp: whether the burning lens is there, over its dead twin. Gives the box round it."""
    t, w, d, tilt = dye(hue), 0.17, 0.206, 6.9
    s, c = math.sin(math.radians(tilt)), math.cos(math.radians(tilt))
    dark = dye(hue, k=0.55)
    with at(p, (0, 0, 0.0475), pitch=tilt):
        y = ring(-w / 2, -d / 2, w / 2, d / 2, 0.012, 5)[:, 1]
        rim = hull(p, w, d, (0.0475 - 0.0025 + y * s) / c, 0.012, 0.0045, "plastic", t, seams=(0.016,) if fine else (), back=0.001)
        well = Hole(-0.071, 0.006, 0.045, 0.086, 0.004, 0.0175, "plastic", (0.03, 0.03, 0.032, 0))
        horn = Hole(0.0535, 0.006, 0.0755, 0.086, 0.002, 0.004)
        face(p, rim, "plastic", t, [((-0.079, 0.0, 0.049, 0.093), well), ((0.049, 0.0, 0.079, 0.093), horn), ((-0.079, -0.097, 0.079, 0.0), None)])
        bars(p, horn.x0, horn.y0, horn.x1, horn.y1, 14 if fine else 7, "plastic", t)
        with at(p, (-0.013, 0.047, -0.0172)):
            music_cassette(p, label, "#3a3a3e", fine)
            for x in (-0.02125, 0.02125):  # what turns it
                round_(p, x, 0.0087, 0.0092, 0.0027, "plastic", dye("#b8b8b4"), 6)
        # The lid: a frame that stands 1.5 mm proud, hinged at the back, and clear smoked plastic in it
        i = ring(-0.0685, 0.0105, 0.0425, 0.0835, 0.0035, 5)
        q = lambda g: ring(-0.0745 + g, 0.0025 + g, 0.0485 - g, 0.0895 - g, 0.006 - g, 5)
        skin(p, [up(q(0), 0.0002), up(q(0), 0.0012), up(q(0.0003), 0.0018), up(q(0.0009), 0.0021)], "plastic", dark)
        between(p, q(0.0009), i, 0.0021, "plastic", dark)
        k = len(i)
        p.add(np.vstack([up(i, 0.0021), up(i, -0.001)]), [(j, (j + 1) % k, k + (j + 1) % k, k + j) for j in range(k)][::-1], "plastic", dark)
        p.clear(points=up(i, 0.0014))
        for x in (-0.05, 0.024):
            with at(p, (x - 0.007, 0.0905, 0.001), roll=90):
                p.lathe([(0.0001, 0), (0.0024, 0), (0.0024, 0.014), (0.0001, 0.014)], "plastic", 10, tint=dark)
        key(p, -0.021, 0.0008, -0.005, 0.0062, 0.0036, "plastic", dark)  # to lift it by
        # In front: what is printed, the long bar, four small ones, the lamp
        plate_ = ring(-0.074, -0.0405, 0.074, -0.0035, 0.002, 2)
        p.add(up(plate_, 0.0003), [range(len(plate_))], "plastic", dye("#101012"))
        picture(p, "n_machine", 0.142, 0.0345, 0, -0.022, 0.0005)
        key(p, -0.072, -0.0755, 0.006, -0.0525, 0.0042, "plastic", dye("#8f9094"), 0.004, e=0.0012, n=4 if fine else 2)
        p.poly([(-0.036, -0.0675, 0.0044), (-0.036, -0.0605, 0.0044), (-0.0295, -0.064, 0.0044)][::-1], "plastic", dye("#1c1c1f"))
        for j in range(4):
            x = 0.0165 + 0.0152 * j
            key(p, x, -0.073, x + 0.0115, -0.055, 0.003, "plastic", dye("#8f9094" if j < 3 else "#8a3a34", k=0.8), 0.0018)
        key(p, -0.012, -0.093, 0.012, -0.0885, 0.0006, "plastic", dark, 0.002)  # the microphone, a slit
        p.poly([(-0.008, -0.0913, 0.0008), (0.008, -0.0913, 0.0008), (0.008, -0.0902, 0.0008), (-0.008, -0.0902, 0.0008)], "plastic", (0.01, 0.01, 0.01, 0))
        red = lens(p, 0.0605, -0.0215, 0.003, "#ff2010", lamp, z=0.0007)
    if fine:
        with at(p, (w / 2 - 0.0012, 0.03, 0.03), roll=90):  # how loud: a wheel at its side
            knob(p, 0, 0, 0.011, 0.0032, "plastic", dark, 18)
        for x in (-0.05, 0.045):  # where the leads go in
            with at(p, (x, 0.0975, 0.014), pitch=-90):
                p.lathe([(0.0048, 0), (0.0046, 0.006), (0.0034, 0.0066), (0.0034, 0.009)], "plastic", 10, tint=dye("#0e0e10"))
    for x in (-0.068, 0.068):  # feet of rubber
        for y in (-0.085, 0.085):
            with at(p, (x, y, 0)):
                p.lathe([(0.0055, 0), (0.0055, 0.004)], "rubber", 10)
    return red


def keyboard_plan() -> list[tuple[float, float, float, float, str]]:
    """Every key of a home computer's keyboard: x0, y0, x1, y1 in units of a key (19 mm), y up from the space bar's row, and what is printed on it. Whoever draws the sheet reads it from here."""
    rows = (
        (0, 0, "Ctrl:1.5 _:1 Alt:1.5 :7 Alt:1.5 _:1 Ctrl:1.5"), (0, 1, "Shift:2.25 Z X C V B N M < > ? Shift:2.75"), (0, 2, "Caps:1.75 A S D F G H J K L ; ' Enter:2.25"), (0, 3, "Tab:1.5 Q W E R T Y U I O P [ ] \\:1.5"),
        (0, 4, "` 1 2 3 4 5 6 7 8 9 0 - = Back:2"), (0, 5.4, "Esc _:1 F1 F2 F3 F4 _:0.5 F5 F6 F7 F8 _:0.5 F9 F10 F11 F12"),
        (15.35, 0, "< v >"), (16.35, 1, "^"), (15.35, 3, "Del End PgD"), (15.35, 4, "Ins Hom PgU"), (15.35, 5.4, "Prt Scr Brk"), (18.7, 0, "0:2 ."), (18.7, 1, "1 2 3"), (18.7, 2, "4 5 6"), (18.7, 3, "7 8 9"), (18.7, 4, "Num / *"), (21.7, 4, "-"))
    out = []
    for x, y, line in rows:
        for word in line.split(" "):
            name, _, wide = word.rpartition(":") if ":" in word and len(word) > 1 else (word, "", "1")
            w = float(wide)
            if name != "_":
                out.append((x, float(y), x + w, y + 1.0, name))
            x += w
    return [*out, (21.7, 2.0, 22.7, 4.0, "+"), (21.7, 0.0, 22.7, 2.0, "Ent")]


KEYS_BOX = (-0.25, -0.25, 22.95, 6.65)
"""What the picture `n_keys` covers, in the same units."""


def video_tape(p: Mesh, label: int = 1, face_: int = 0, sleeve: str = "", fine: bool = True) -> None:
    """A cassette lying flat, its labelled back to -y: 0.188 by 0.104 by 0.025. label: 1 to 8, whose handwriting (n_spine1 ...); face_: 1 or 2, a label on top as well; sleeve: the colour of the card case it is in."""
    t = dye(sleeve or JET, "paper" if sleeve else "plastic")
    mat = "paper" if sleeve else "plastic"
    with at(p, (0, 0, 0.0252)):
        face(p, hull(p, 0.188, 0.104, 0.0252, 0.0015, 0.0012 if fine else 0.0007, mat, t, 2 if fine else 1, 2 if fine else 1, seams=(0.0125,) if fine and not sleeve else ()), mat, t)
        if not sleeve and fine:
            for s in (-1, 1):  # a window over each reel, the tape brown in it
                o = ring(s * 0.0605 - 0.024, -0.026, s * 0.0605 + 0.024, 0.02, 0.003, 2)
                p.add(up(o, 0.0004), [range(len(o))], "plastic", dye("#3c3c40"))
                with at(p, (s * 0.0605, 0.0, 0.0006)):
                    round_(p, 0, 0, 0, 0.0195, "plastic", dye("#1e1410"), 20)
                    round_(p, 0, 0, 0.0003, 0.0125, "plastic", dye("#d4d0c4"), 18)
                    round_(p, 0, 0, 0.0006, 0.0065, "plastic", (0.02, 0.02, 0.02, 0), 6)
            if face_:
                picture(p, f"n_vhs{face_}", 0.071, 0.042, 0, -0.003, 0.0008)
            for y in np.linspace(0.03, 0.045, 5):  # ribs to hold it by
                p.box((-0.09, y, 0), (0.09, y + 0.0012, 0.0005), "plastic", dye(JET, k=1.3), skip="b")
    if label:
        with at(p, (0, -0.0523, 0.0126)):
            hang(p, "wares", f"n_spine{label}", 0.148, 0.0188, 0.0)


def video_tapes(p: Mesh, labels: Sequence[int], stand: bool = True, seed: int = 0, sleeves: Sequence[str] = ("", "", "#b8b4a8", "", "#22407a"), fine: bool = False) -> float:
    """Several. stand: side by side on their short ends, backs to -y, written from top to bottom, the first at x 0; otherwise a pile, its first at the bottom. Gives how wide or how high they are together."""
    r, run = np.random.default_rng(seed), 0.0
    for k, n in enumerate(labels):
        off, turn = float(r.uniform(-0.006, 0.004)), float(r.normal(0, 3.0))
        if stand:
            with at(p, (run, 0.052 + off, 0.0943), roll=90):
                video_tape(p, n, 0, sleeves[k % len(sleeves)], fine)
        else:
            with at(p, (off, off * 0.7, run), turn):
                video_tape(p, n, 0, sleeves[k % len(sleeves)], fine)
        run += 0.0262 if stand else 0.0256
    return run


def video_recorder(p: Mesh, clock: str = "12:00", tape: bool = False, hue: str = "#1c1c1f", fine: bool = True) -> Lens:
    """0.4 wide, 0.3 deep, 0.092 high. clock: what it shows, in green; empty: nothing burns. tape: one sticks out of its flap. Gives the box round the burning numbers: one that never was set blinks. Leads leave at its back, y 0.15, z 0.03."""
    t, w, h, d = dye(hue), 0.4, 0.086, 0.3
    with at(p, (0, -d / 2, 0.006 + h / 2), pitch=90):
        flap = Hole(-0.175, 0.003, 0.03, 0.036, 0.0015, 0.012)
        eye = Hole(0.052, 0.0, 0.178, 0.034, 0.002, 0.0025, "glass_dark", (0.5, 0.5, 0.5, 0))
        rim = hull(p, w, h, d, 0.004, 0.0028, "plastic", t, 3, 3 if fine else 1, back=0.001)
        face(p, rim, "plastic", t, [((-0.19, -0.003, 0.04, 0.038), flap), ((0.04, -0.003, 0.19, 0.038), eye), ((-0.19, -0.038, 0.19, -0.003), None)])
        # The flap hangs from its upper edge; what is in there pushes it in
        a = 0.006 if not tape else 0.0105
        p.add(np.array([(-0.1742, 0.0036, -a), (0.0292, 0.0036, -a), (0.0292, 0.0354, -0.0012), (-0.1742, 0.0354, -0.0012)]), [range(4)], "plastic", dye(hue, k=1.35))
        if tape:
            with at(p, (-0.0725, 0.0065, 0.037), pitch=-90):
                video_tape(p, 0, 0, "", fine)
        picture(p, "n_screen", 0.115, 0.034, -0.11, -0.0195, 0.0004)
        for k in range(6):  # its keys lie under what is printed on it
            x = -0.11 - 0.0575 + 0.0115 + 0.0188 * k
            key(p, x - 0.0065, -0.0268, x + 0.0065, -0.0165, 0.0022, "plastic", dye("#3a3a3f" if k < 5 else "#7a2a26"), 0.0012)
        for k in range(3):
            key(p, 0.056 + 0.02 * k, -0.026, 0.07 + 0.02 * k, -0.02, 0.0014, "plastic", dye("#46464b"), 0.0008)
        for x, c in ((0.148, "#d8b020"), (0.16, "#d8d4c8"), (0.172, "#b02a22")):  # sockets for a camera
            with at(p, (x, -0.02, 0)):
                p.lathe([(0.0042, 0), (0.0042, 0.0012), (0.0028, 0.0012), (0.0026, -0.0004), (0.0001, -0.0004)], "plastic", 12, tint=dye(c))
        box = digits(p, clock, 0.082, 0.0105, 0.014, "#46ffb4", 2.6, z=-0.0018) if clock else Lens((0, 0, 0), (0, 0, 0))
        if tape:
            p.poly([(0.058, 0.0215, -0.0018), (0.0665, 0.0215, -0.0018), (0.0665, 0.0275, -0.0018), (0.058, 0.0275, -0.0018)], "lit", lit("#46ffb4", 1.6))
    if fine:
        for k in range(14):  # slits in its lid
            p.box((-0.13 + 0.02 * k, 0.05, 0.092), (-0.122 + 0.02 * k, 0.12, 0.0923), "plastic", (0.01, 0.01, 0.01, 0), skip="b")
    for x in (-0.17, 0.17):
        for y in (-0.12, 0.12):
            with at(p, (x, y, 0)):
                p.lathe([(0.011, 0), (0.0115, 0.006)], "rubber", 10)
    return box


def cassette_case(p: Mesh, card: bool = True, hue: str = "#c8642a") -> None:
    """A music cassette put away: 0.109 by 0.069 by 0.016, its back to -y, its card seen through the lid."""
    with at(p, (0, 0, 0.016)):
        face(p, hull(p, 0.109, 0.069, 0.016, 0.0012, 0.0006, "plastic", dye("#26262a"), 1, 1, seams=(0.011,)), "plastic", dye("#1c1c20"))
        if card:
            picture(p, "n_card", 0.1, 0.061, 0.003, 0, 0.0002)
    p.poly([(-0.05, -0.0349, 0.0035), (0.05, -0.0349, 0.0035), (0.05, -0.0349, 0.0135), (-0.05, -0.0349, 0.0135)], "paper", dye("#d8d2c0", "paper"))
    p.poly([(-0.05, -0.0351, 0.0035), (-0.042, -0.0351, 0.0035), (-0.042, -0.0351, 0.0135), (-0.05, -0.0351, 0.0135)], "paper", dye(hue, "paper"))


def tape_player(p: Mesh, hue: str = "#d8b62a", label: str = "n_mc1", phones: Sequence[Vec] | None = ((0.05, 0.13, 0.002), (0.1, 0.16, 0.002), (0.15, 0.13, 0.002), (0.14, 0.07, 0.002), (0.17, 0.03, 0.002)), fine: bool = True) -> None:
    """A portable one lying on its back, 0.09 by 0.116 by 0.034, its cassette in the window; phones: the way of their lead over what it lies on, to where they lie: a band of steel, two pads of orange foam."""
    mat = moulded(hue)
    t, dark = dye(hue, mat), dye(hue, mat, 0.6)
    w, h, z = 0.09, 0.116, 0.034
    with at(p, (0, 0, z)):
        hole = Hole(-0.031, -0.043, 0.024, 0.04, 0.005, 0.0135, "plastic", (0.02, 0.02, 0.022, 0))
        rim = hull(p, w, h, z, 0.009, 0.005, mat, t, 4, 4, seams=(0.02,), back=0.004)
        face(p, rim, mat, t, [((-0.036, -0.05, 0.03, 0.05), hole)])
        with at(p, (-0.0035, -0.0015, -0.0131), 90, scale=(0.8, 0.8, 1)):
            music_cassette(p, label, "#c8c4b8", fine)
        o, i = ring(-0.034, -0.047, 0.0275, 0.0445, 0.007, 4), ring(-0.0285, -0.0405, 0.0215, 0.0375, 0.0045, 4)
        skin(p, [up(o, 0.0001), up(o, 0.0012), up(o * 0.985, 0.0018)], mat, dark)
        between(p, o * 0.985, i, 0.0018, mat, dark)
        n = len(i)
        p.add(np.vstack([up(i, -0.0008), up(i, 0.0018)]), [(n + j, n + (j + 1) % n, (j + 1) % n, j) for j in range(n)], mat, dark)
        p.clear(points=up(i, 0.0012))
        for k in range(4):  # a stripe down its side, as they all had
            p.poly([(0.0325 + 0.002 * k, -0.045, 0.0003), (0.0337 + 0.002 * k, -0.045, 0.0003), (0.0337 + 0.002 * k, 0.045, 0.0003), (0.0325 + 0.002 * k, 0.045, 0.0003)], "plastic", dye("#2a2a2e"))
    for k in range(4):  # keys along its edge
        with at(p, (w / 2 - 0.0004, -0.036 + 0.019 * k, 0.02), pitch=0, roll=90):
            key(p, -0.006, 0, 0.006, 0.0155, 0.004, "chrome", dye(SILVER if k else "#b03a30", "chrome"), 0.0015)
    with at(p, (-0.02, h / 2 - 0.0004, 0.017), pitch=-90):
        knob(p, 0, 0, 0.008, 0.003, mat, dark, 14)
    if not phones:
        return
    with at(p, (0.028, h / 2 - 0.002, 0.017), pitch=-90):
        p.lathe([(0.0042, 0), (0.0042, 0.012), (0.0028, 0.014), (0.0016, 0.022)], "plastic", 10, tint=dye(JET))
    q = [(0.028, h / 2 + 0.02, 0.017), (0.029, h / 2 + 0.032, 0.009), *phones]
    line = lead(p, q, 0.0011, JET, 0.0, 6)
    with at(p, tuple(line[-1] * [1, 1, 0]), math.degrees(math.atan2(*(line[-1] - line[-4])[[1, 0]]))):
        for s in (-1, 1):
            lead(p, [(0, 0, 0.0014), (0.02, 0.014 * s, 0.0014), (0.036, 0.05 * s, 0.0014), (0.05, 0.074 * s, 0.004), (0.057, 0.0755 * s, 0.014)], 0.0009, JET, 0.0, 5)
        a = np.linspace(-0.25, math.pi + 0.25, 25)
        r = 0.066
        band = np.c_[0.075 + 1.12 * r * np.sin(a), r * np.cos(a) * 1.02, np.full(25, 0.0065) + 0.004 * np.sin(a)]
        for s in range(24):  # flat steel standing on edge
            u, v = band[s], band[s + 1]
            for j, sign in ((0, 1), (1, -1)):
                g = [(u[0], u[1], u[2] - 0.0045), (v[0], v[1], v[2] - 0.0045), (v[0], v[1], v[2] + 0.0045), (u[0], u[1], u[2] + 0.0045)]
                p.poly(g[::sign], "chrome", (0.42, 0.42, 0.44, 0))
        for s, e in ((-1, band[-1]), (1, band[0])):
            with at(p, (float(e[0]) + 0.004, float(e[1]), 0.0225), 14 * s, pitch=90 * s, roll=0):
                p.lathe([(0.0001, -0.004), (0.017, -0.0036), (0.0205, 0.0), (0.0205, 0.004)], "plastic", 22, tint=dye(JET))
                prof = [(0.0205, 0.003), (0.0232, 0.006), (0.0238, 0.0105), (0.0218, 0.0148), (0.0165, 0.0168), (0.0085, 0.0158), (0.0001, 0.0152)]
                p.lathe(prof, "cloth_plain", 22, tint=dye("#e0782a", "cloth_plain"))


def bar(p: Mesh, rows: Sequence[tuple[float, float, float, float]], mat: str, tint: Tint, n: int = 5, r: float = 0.5) -> None:
    """A thing long along y, moulded: rows of (y, half its width, lowest z, highest z), its section a rectangle whose corners are round by r of its half height."""
    rings = []
    for y, w, a, b in rows:
        q = ring(-w, a, w, b, (b - a) / 2 * r * 2 * 0.98, n)
        rings.append(np.c_[q[:, 0], np.full(len(q), y), q[:, 1]][::-1])
    skin(p, rings, mat, tint, cap=True, foot=True)


def cordless(p: Mesh, hue: str = BONE, lying: bool = False, on: bool = True, fine: bool = True) -> Lens:
    """A telephone without a cord: its base, 0.12 by 0.2 by 0.05, the handset in it, its aerial of rubber up behind. lying: the base is empty (the handset is yours to lay: `handset`). on: the red lamp that says it is being fed. Its leads leave at (-0.03, 0.1, 0.012) and (0.03, 0.1, 0.012)."""
    mat, tilt = moulded(hue), 9.0
    t = dye(hue, mat)
    s, c = math.sin(math.radians(tilt)), math.cos(math.radians(tilt))
    with at(p, (0, 0, 0.034), pitch=tilt):
        y = ring(-0.06, -0.1, 0.06, 0.1, 0.018, 6)[:, 1]
        rim = hull(p, 0.12, 0.2, (0.034 - 0.001 + y * s) / c, 0.018, 0.006, mat, t, 6, 4, back=0.001, seams=(0.012,))
        bed = Hole(-0.0315, -0.0885, 0.0315, 0.0885, 0.016, 0.009, mat, dye(hue, mat, 0.62))
        face(p, rim, mat, t, [((-0.045, -0.0925, 0.045, 0.0925), bed)])
        red = lens(p, 0.0475, -0.07, 0.0019, "#ff2010", on, 4.0)
        for x in (-0.012, 0.012):  # what feeds it
            p.box((x - 0.002, -0.08, -0.0089), (x + 0.002, -0.074, -0.006), "chrome", dye("#c8a850", "chrome"), skip="b")
        if not lying:
            with at(p, (0, 0, -0.0085)):
                handset(p, hue, fine)
    return red


def handset(p: Mesh, hue: str = BONE, fine: bool = True) -> None:
    """The cordless telephone's: lying on its back, the ear to +y, 0.058 by 0.17 and an aerial of 0.09."""
    mat = moulded(hue)
    t = dye(hue, mat)
    rows = ((-0.0862, 0.015, 0.0105, 0.0165), (-0.0855, 0.021, 0.0075, 0.0195), (-0.0835, 0.0255, 0.0045, 0.0235), (-0.079, 0.0285, 0.002, 0.0268), (-0.06, 0.029, 0.0005, 0.0272), (-0.02, 0.0275, 0.0, 0.0262), (0.03, 0.0275, 0.0, 0.0272), (0.06, 0.0285, 0.0005, 0.0302), (0.078, 0.028, 0.002, 0.031), (0.0835, 0.025, 0.0045, 0.0285), (0.0855, 0.02, 0.0085, 0.0235), (0.0862, 0.013, 0.012, 0.0195))
    bar(p, rows, mat, t, 4, 0.62)
    top = 0.0275
    plate = ring(-0.0195, -0.05, 0.0195, 0.026, 0.004, 3)
    p.add(up(plate, top + 0.0002), [range(len(plate))], mat, dye(hue, mat, 0.55))
    for k in range(12):
        x, y = -0.0125 + 0.0125 * (k % 3), 0.0155 - 0.0138 * (k // 3)
        key(p, x - 0.0044, y - 0.0036, x + 0.0044, y + 0.0036, 0.0021, "trim", dye("#e8e4d8", "trim"), 0.0024, z=top)
        digits(p, "123456789-0-"[k], x - 0.0012, y - 0.0019, 0.0038, "#2a2a2c", 0, top + 0.0024, "plastic")
    for x, c in ((-0.0125, "#4a8a5a"), (0.0125, "#9a948a")):
        key(p, x - 0.0052, -0.0465, x + 0.0052, -0.0405, 0.0021, "plastic", dye(c), 0.0024, z=top)
    if fine:
        for k in range(5):  # where the voice comes out, and where it goes in
            x = -0.008 + 0.004 * k
            q = ring(x - 0.0007, 0.061 - 0.005 * math.cos((k - 2) * 0.5), x + 0.0007, 0.061 + 0.005 * math.cos((k - 2) * 0.5), 0.0007, 1)
            p.add(up(q, 0.0307), [range(len(q))], "plastic", (0.02, 0.02, 0.02, 0))
        for x in (-0.004, 0.0, 0.004):
            round_(p, x, -0.068, 0.0273, 0.0008, "plastic", (0.02, 0.02, 0.02, 0), 6)
    with at(p, (0.0185, 0.083, 0.0145), pitch=-90):
        p.lathe([(0.0062, 0), (0.0058, 0.006), (0.0046, 0.009), (0.0042, 0.075), (0.0048, 0.078), (0.0048, 0.086), (0.0038, 0.0895), (0.0001, 0.0905)], "rubber", 12)


def drawn_snowman(n: int = 48, m: int = 36) -> Array:
    """What an eight-year-old has drawn with the mouse, in coarse squares: a night, a snowman, a ladder to a moon; under it a row of paints. (m, n, 3), sRGB, its first row at the bottom."""
    y, x = np.mgrid[0:m, 0:n]
    c = lambda s: np.array([int(s[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    q = np.empty((m, n, 3))
    q[:] = c("#10186a")
    q[(y < 10 + np.round(1.2 * np.sin(x / 6)))] = c("#e8eef4")
    q[(x - 38) ** 2 + (y - 28) ** 2 < 22] = c("#f4e070")
    for r, cy in ((5.6, 11), (4.1, 19), (3.1, 25)):
        q[(x - 14) ** 2 + (y - cy) ** 2 < r * r] = c("#ffffff")
    q[(y == 28) & (abs(x - 14) < 5)] = q[(y > 28) & (y < 33) & (abs(x - 14) < 3)] = c("#101010")
    for a, b in ((13, 26), (16, 26), (14, 20), (14, 17)):
        q[b, a] = c("#101010")
    q[24, 15:19] = c("#f08020")
    q[22, 11:18] = c("#e03030")
    for k in range(17):  # the ladder, not straight
        a, b = 25 + k // 2, 9 + k
        q[b, a] = q[b, a + 3] = c("#c87830")
        if k % 3 == 1:
            q[b, a : a + 4] = c("#c87830")
    for a, b in ((4, 31), (8, 24), (22, 30), (30, 33), (45, 20), (24, 22), (44, 34)):
        q[b, a] = c("#ffffff")
    q[:4] = c("#c0c0c0")
    for k, s in enumerate(("#101010", "#e03030", "#f08020", "#f4e070", "#30a040", "#2060e0", "#8030a0", "#ffffff")):
        q[1:3, 4 + 5 * k : 7 + 5 * k] = c(s)
    return q


def monitor(p: Mesh, picture_: Array | None = None, hue: str = PUTTY, much: float = 1.6, fine: bool = True) -> Array:
    """A deep one on its foot, 0.36 wide, 0.36 deep, 0.36 high, its face at y -0.18. picture_: colours as drawn_snowman gives them, a square each; None: it is off. Gives the middle of its glass, where a lamp of kind `tv` belongs."""
    mat = moulded(hue)
    t, inner = dye(hue, mat), dye(hue, mat, 0.72)
    with at(p, (0, 0, 0)):
        p.lathe([(0.115, 0), (0.12, 0.004), (0.12, 0.012), (0.1, 0.02), (0.07, 0.026), (0.07, 0.04)], mat, 40 if fine else 16, tint=t)
    w, h = 0.36, 0.315
    with at(p, (0, -0.18, 0.036 + h / 2), pitch=90 - 3):
        hole = Hole(-0.147, -0.1, 0.147, 0.127, 0.012, 0.016, floor=False)
        face(p, hull(p, w, h, 0.17, 0.012, 0.006, mat, t, 4, 4 if fine else 2, seams=(0.045,) if fine else (), back=0.012), mat, t, [((-0.165, -0.14, 0.165, 0.14), hole)])
        # The hump of the tube behind, with slits for the warmth
        with at(p, (0, 0.004, -0.166)):
            o = [up(ring(-0.15 * k, -0.13 * k, 0.15 * k, 0.13 * k, 0.03, 4), -z) for k, z in ((1.0, 0.0), (0.98, 0.05), (0.86, 0.13), (0.78, 0.185), (0.74, 0.19))]
            skin(p, o[::-1], mat, t, foot=True)
            for k in range(9 if fine else 0):
                za, zb = 0.02 + 0.011 * k, 0.025 + 0.011 * k
                ya, yb = (0.13 * float(np.interp(z, (0, 0.05, 0.13), (1.0, 0.98, 0.86))) + 0.0004 for z in (za, zb))
                p.poly([(-0.09, ya, -za), (0.09, ya, -za), (0.09, yb, -zb), (-0.09, yb, -zb)][::-1], "plastic", (0.02, 0.02, 0.02, 0))
        nu, nv = (picture_.shape[1], picture_.shape[0]) if picture_ is not None else (12, 9)
        u, v = np.meshgrid(np.linspace(-1, 1, nu + 1), np.linspace(-1, 1, nv + 1))
        x = u * (1 - 0.018 * v**2) * 0.139
        y = v * (1 - 0.022 * u**2) * 0.1055 + 0.0135
        z = -0.004 - 0.0075 * (u**2 + v**2)
        q, n = np.c_[x.ravel(), y.ravel(), z.ravel()], nu + 1
        cells = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(nv) for i in range(nu)]
        if picture_ is None:
            p.add(q, cells, "glass_dark", (0.8, 0.9, 0.85, 0), smooth=True)
        else:  # squares of one colour that lie side by side are one face
            for j in range(nv):
                i = 0
                while i < nu:
                    k = i
                    while k + 1 < nu and (picture_[j, k + 1] == picture_[j, i]).all() and (k + 1) % 8:
                        k += 1
                    c = picture_[j, i]
                    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
                    p.add(q[[j * n + i, j * n + k + 1, (j + 1) * n + k + 1, (j + 1) * n + i]], [range(4)], "screen", (*lin, much / 8), smooth=True)
                    i = k + 1
        edge = [*range(nu), *(j * n + nu for j in range(nv)), *(nv * n + i for i in range(nu, 0, -1)), *(j * n for j in range(nv, 0, -1))]
        # The dark rim between the glass and the case
        a = np.linspace(0, len(edge), 65)[:-1].astype(int)
        inside = q[np.array(edge)[a]]
        ang = [float(np.clip(1 / max(abs(px) / 0.147, abs(py - 0.0135) / 0.1135), 0, 9)) for px, py, _ in inside]
        outside = np.array([(px * g, (py - 0.0135) * g + 0.0135, -0.0004) for (px, py, _), g in zip(inside, ang)])
        nn = len(a)
        p.add(np.vstack([outside, inside + (0, 0, 0.0002)]), [(i, (i + 1) % nn, nn + (i + 1) % nn, nn + i) for i in range(nn)], mat, inner, smooth=True)
        key(p, 0.118, -0.128, 0.138, -0.116, 0.003, mat, dye(hue, mat, 0.9), 0.0015)
        if picture_ is not None:
            p.poly([(0.106, -0.1235, 0.0004), (0.111, -0.1235, 0.0004), (0.111, -0.1205, 0.0004), (0.106, -0.1205, 0.0004)], "lit", lit("#50ff60", 2.5))
        for k in range(3 if fine else 0):
            with at(p, (-0.12 + 0.02 * k, -0.1225, 0)):
                p.lathe([(0.0055, 0), (0.0055, 0.0008), (0.003, 0.0012), (0.0001, 0.0012)], mat, 14, tint=inner)
        return p.world((0, 0.0135, 0.02))


def keyboard(p: Mesh, hue: str = PUTTY, fine: bool = True) -> None:
    """101 keys, 0.455 by 0.165 by 0.03, its lead leaving at (0.12, 0.082, 0.012)."""
    mat, u = moulded(hue), 0.01905
    t, tilt, (x0, y0, x1, y1) = dye(hue, mat), 5.0, KEYS_BOX
    s, c = math.sin(math.radians(tilt)), math.cos(math.radians(tilt))
    w, d = (x1 - x0) * u + 0.016, (y1 - y0) * u + 0.028
    from prints import where
    a0, b0, a1, b1 = where("wares", "n_keys", x1 - x0, y1 - y0)
    with at(p, (0, 0, 0.0145), pitch=tilt):
        y = ring(-w / 2, -d / 2, w / 2, d / 2, 0.008, 4)[:, 1]
        rim = hull(p, w, d, (0.0145 - 0.0015 + y * s) / c, 0.008, 0.004, mat, t, 4, 3 if fine else 1, back=0.001)
        ox, oy = -(x0 + x1) / 2 * u, -(y0 + y1) / 2 * u - 0.005
        bed = Hole(x0 * u + ox + 0.003, y0 * u + oy + 0.003, x1 * u + ox - 0.003, y1 * u + oy - 0.003, 0.003, 0.0035, mat, dye(hue, mat, 0.42))
        face(p, rim, mat, t, [((bed.x0 - 0.003, bed.y0 - 0.003, bed.x1 + 0.003, bed.y1 + 0.003), bed)])
        v, f, uv = [], [], []
        for a, b, e, g, _ in keyboard_plan():
            n = len(v)
            for grow, z in ((0.03, -0.0035), (0.10, 0.0052), (0.17, 0.0060)):
                top = grow > 0.09
                v += [(px * u + ox, py * u + oy + (0.0008 if top else 0), z) for px, py in ((a + grow, b + grow), (e - grow, b + grow), (e - grow, g - grow * 0.8), (a + grow, g - grow * 0.8))]
                uv += [(a0 + (px - x0) / (x1 - x0) * (a1 - a0), b0 + (py - y0) / (y1 - y0) * (b1 - b0)) for px, py in ((a + 0.04, b + 0.04), (e - 0.04, b + 0.04), (e - 0.04, g - 0.04), (a + 0.04, g - 0.04))]
            f += [(n + 4 * r + i, n + 4 * r + (i + 1) % 4, n + 4 * r + 4 + (i + 1) % 4, n + 4 * r + 4 + i) for r in ((0, 1) if fine else (0,)) for i in range(4)]
            f.append((n + 8, n + 9, n + 10, n + 11) if fine else (n + 4, n + 5, n + 6, n + 7))
        p.add(np.array(v), f, "nineties", PLAIN, np.array(uv), smooth=False)


def mouse(p: Mesh, hue: str = PUTTY, mat_: str | None = "#34507a") -> None:
    """Two keys and a ball under it, 0.06 by 0.105 by 0.034, on a mat of foam (mat_: its colour, 0.22 by 0.19 by 0.005). Its lead leaves at (0, 0.055, 0.014)."""
    mat, lift = moulded(hue), 0.0
    if mat_:
        with at(p, (0, 0, 0.005)):
            face(p, hull(p, 0.22, 0.19, 0.005, 0.012, 0.0008, "cloth_plain", dye(mat_, "cloth_plain"), 4, 2), "cloth_plain", dye(mat_, "cloth_plain"))
        lift = 0.0052
    n, rows = 32, []
    for k, high in ((0.93, 0.0), (0.985, 0.003), (1.0, 0.008), (0.985, 0.42), (0.93, 0.66), (0.82, 0.85), (0.62, 0.96), (0.35, 1.0)):
        a = np.arange(n) / n * 2 * math.pi
        x, y = 0.031 * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.75, 0.0525 * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.75
        hump = 0.034 - 0.011 * np.clip((y * k + 0.01) / 0.06, 0, 1) ** 1.6 - 0.004 * np.clip((-y * k - 0.02) / 0.03, 0, 1) ** 2
        rows.append(np.c_[x * k, y * k, lift + 0.0006 + (np.full(n, high) if high < 0.01 else 0.008 + (high - 0.0) * (hump - 0.008))])
    skin(p, rows, mat, dye(hue, mat), cap=True)
    dark = dye(hue, mat, 0.32)
    top = lambda x, y: lift + 0.0009 + 0.008 + 0.985 * (0.034 - 0.011 * float(np.clip((y + 0.01) / 0.06, 0, 1)) ** 1.6 - 0.008)
    ys = np.linspace(0.006, 0.031, 5)
    p.add(np.array([(sx * 0.0005, y, top(0, y) - 0.0002) for y in ys for sx in (-1, 1)]), [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(4)], mat, dark)


def desktop_computer(p: Mesh, hue: str = PUTTY, on: bool = True, fine: bool = True) -> None:
    """The case a monitor stands on: 0.41 wide, 0.4 deep, 0.1 high; two drives, a key, two lamps."""
    mat = moulded(hue)
    t, dark = dye(hue, mat), dye(hue, mat, 0.72)
    w, h, d = 0.41, 0.094, 0.4
    with at(p, (0, -d / 2, 0.006 + h / 2), pitch=90):
        slot = Hole(0.052, 0.006, 0.152, 0.012, 0.001, 0.008)
        disc = Hole(0.03, -0.034, 0.178, 0.0, 0.0015, 0.0015, mat, t)
        face(p, hull(p, w, h, d, 0.005, 0.004, mat, t, 3, 3 if fine else 1, back=0.001, seams=(0.018,)), mat, t, [((0.02, 0.001, 0.19, 0.036), slot), ((0.02, -0.038, 0.19, 0.001), disc), ((-0.19, -0.038, 0.02, 0.036), None)])
        key(p, 0.156, 0.004, 0.166, 0.01, 0.0015, mat, dark, 0.0008)
        key(p, 0.158, -0.029, 0.17, -0.024, 0.001, mat, dark, 0.0008, z=-0.0014)
        p.poly([(0.034, -0.0185, -0.0012), (0.174, -0.0185, -0.0012), (0.174, -0.0177, -0.0012), (0.034, -0.0177, -0.0012)], mat, dye(hue, mat, 0.3))
        for k in range(12 if fine else 0):
            p.box((-0.175 + 0.009 * k, -0.03, -0.0002), (-0.171 + 0.009 * k, 0.012, 0.0004), "plastic", (0.05, 0.05, 0.05, 0), skip="b")
        key(p, -0.036, -0.03, -0.014, -0.014, 0.0035, mat, dark, 0.002)
        for x, c, much in ((-0.034, "#50ff60", 2.4), (-0.02, "#ffb020", 1.4)):
            q = [(x - 0.003, 0.0, 0.0006), (x + 0.003, 0.0, 0.0006), (x + 0.003, 0.003, 0.0006), (x - 0.003, 0.003, 0.0006)]
            p.poly(q, "lit" if on else "plastic", lit(c, much) if on else dye("#3a3a30"))
    for x in (-0.17, 0.17):
        for y in (-0.16, 0.16):
            with at(p, (x, y, 0)):
                p.lathe([(0.011, 0), (0.0115, 0.006)], "rubber", 10)


def console(p: Mesh, hue: str = "#8e9098", cartridge: bool = True, on: bool = True, fine: bool = True) -> None:
    """For games: 0.24 wide, 0.19 deep, 0.055 high, a cartridge in its lid. Controllers plug in at (-0.05, -0.095, 0.02) and (0.05, -0.095, 0.02); leads leave at its back, y 0.095."""
    mat = moulded(hue)
    t, dark = dye(hue, mat), dye("#3c3e48")
    with at(p, (0, 0, 0.052)):
        slot = Hole(-0.062, 0.006, 0.062, 0.03, 0.003, 0.012)
        face(p, hull(p, 0.24, 0.19, 0.049, 0.02, 0.007, mat, t, 6, 4 if fine else 2, seams=(0.026,), back=0.002, waist=0.004), mat, t, [((-0.1, -0.02, 0.1, 0.05), slot), ((-0.1, -0.08, 0.1, -0.02), None)])
        q = ring(-0.092, -0.076, 0.092, -0.03, 0.01, 4)
        skin(p, [up(q, 0), up(q, 0.0012), up(q * [0.99, 0.985], 0.0018)], "plastic", dark, cap=True)
        for x, c in ((-0.058, "#2f7f7a"), (0.058, "#2f7f7a")):  # two levers
            key(p, x - 0.013, -0.062, x + 0.013, -0.044, 0.0085, "plastic", dye(c), 0.003, z=0.0018, e=0.0015)
        p.poly([(-0.004, -0.054, 0.002), (0.004, -0.054, 0.002), (0.004, -0.051, 0.002), (-0.004, -0.051, 0.002)], "lit" if on else "plastic", lit("#ff2a18", 3) if on else dye("#401010"))
        for k in range(8 if fine else 0):
            p.box((-0.06 + 0.016 * k, 0.058, 0), (-0.052 + 0.016 * k, 0.08, 0.0003), "plastic", (0.02, 0.02, 0.02, 0), skip="b")
        if cartridge:
            with at(p, (0, 0.008, 0.042), pitch=90):
                g = dye("#a6a8ae")
                face(p, hull(p, 0.108, 0.088, 0.02, 0.004, 0.002, "plastic", g, 3, 2, back=0.002), "plastic", g)
                picture(p, "n_game", 0.056, 0.048, 0, 0.008, 0.0003)
                for s in (-1, 1):
                    for k in range(4):
                        p.box((s * 0.043 - 0.007, -0.02 + 0.008 * k, 0), (s * 0.043 + 0.007, -0.017 + 0.008 * k, 0.0006), "plastic", dye("#77797f"), skip="b")
    with at(p, (0, -0.0955, 0.022), pitch=90):
        for x in (-0.05, 0.05):
            o = ring(x - 0.024, -0.009, x + 0.024, 0.009, 0.006, 3)
            p.add(up(o, 0.0004), [range(len(o))], "plastic", (0.03, 0.03, 0.035, 0))


def game_pad(p: Mesh, hue: str = "#b4b6bc", way: Sequence[Vec] = (), rest: float = 0.0) -> None:
    """A controller lying on z 0, 0.145 by 0.064 by 0.022, its lead leaving at the back (0, 0.03); way: the points its lead runs through to the console, in the frame that is current."""
    mat = moulded(hue)
    t, dark = dye(hue, mat), dye("#3c3e48")
    a = np.arange(60) / 60 * 2 * math.pi
    a = a - 0.12 * np.sin(4 * a)
    c, s = np.cos(a), np.sin(a)
    wide = 0.072 * np.sign(c) * np.abs(c) ** 0.8
    tall = (0.0315 - 0.0065 * np.exp(-((wide / 0.026) ** 2))) * np.sign(s) * np.abs(s) ** 0.72  # two round ends, narrower between
    line = np.c_[wide, tall + 0.002 * (s > 0)]
    rows = [up(line * k, z) for k, z in ((0.9, 0.0004), (0.965, 0.002), (0.995, 0.0055), (1.0, 0.009), (0.985, 0.0135), (0.94, 0.0168), (0.88, 0.0178))]
    skin(p, rows, mat, t, cap=True)
    z = 0.0178
    round_(p, 0.044, 0.0005, z + 0.0002, 0.0205, "plastic", dark, 26)
    for x, y, k in ((0.0325, -0.0065, "#2f7f7a"), (0.044, -0.0005, "#2f7f7a"), (0.0555, 0.0065, "#c05a30")):
        with at(p, (x, y, z + 0.0002)):
            p.lathe([(0.0052, 0), (0.0051, 0.002), (0.0045, 0.003), (0.0025, 0.0034), (0.0001, 0.0035)], "plastic", 16, tint=dye(k))
    with at(p, (-0.044, 0.0005, z)):
        p.lathe([(0.0185, 0), (0.018, 0.0008), (0.0125, 0.0002), (0.0001, 0.0002)], mat, 26, tint=dye(hue, mat, 0.9))
        for turn in (0, 90):
            with at(p, (0, 0, 0.0002), turn):
                key(p, -0.0125, -0.0043, 0.0125, 0.0043, 0.0034 + turn * 1e-6, "plastic", dark, 0.001)
    for x in (-0.009, 0.009):
        with at(p, (x, -0.006, z), 40):
            key(p, -0.0055, -0.0018, 0.0055, 0.0018, 0.0014, "rubber", PLAIN, 0.0017)
    for x in (-1, 1):  # the two at the shoulders
        with at(p, (x * 0.046, 0.0305, 0.011)):
            key(p, -0.016, -0.004, 0.016, 0.0022, 0.0045, "plastic", dark, 0.002)
    if len(way):
        lead(p, [(0, 0.024, 0.01), (0, 0.034, 0.0085), *way], 0.0019, JET, rest, 6, 9)


def catalogue(p: Mesh, spread: bool = True, w: float = 0.205, tall: float = 0.275, fine: bool = True) -> None:
    """The mail-order one that comes in November. spread: lying open in the middle, things ringed in red; else shut, its cover up. 0.41 by 0.275 by 0.02 open."""
    if not spread:
        with at(p, (0, 0, 0.0005)):
            for k, (z, d) in enumerate(((0.0, 0.0), (0.006, 0.0006), (0.012, 0.0))):
                p.box((-w / 2 + d, -tall / 2 + d, z), (w / 2 - d - 0.001, tall / 2 - d, z + 0.006), "paper", dye("#c8c2b0", "paper", 1 - 0.06 * k), skip="bt")
            n = 10

            def lies(u: Array, v: Array) -> Array:
                x = (u - 0.5) * w
                return np.c_[x, (v - 0.5) * tall, 0.0121 + 0.006 * np.clip((u - 0.72) / 0.28, 0, 1) ** 2 * (0.3 + 0.7 * (1 - v)) - 0.003 * np.exp(-u / 0.03)]
            covered(p, "wares", "n_cover", w, tall, lies, n, 4)
        return
    half = 14 if fine else 6

    def page(side: int, high: float, drop: float):
        def lies(u: Array, v: Array) -> Array:
            # u from the left edge of its page; g from the gutter out
            g = u if side > 0 else 1 - u
            curve_ = high * np.sin(np.clip(g / 0.34, 0, 1) * math.pi / 2) ** 0.8 - (high - drop) * np.clip((g - 0.3) / 0.7, 0, 1) ** 1.7
            return np.c_[side * g * w * 0.985, (v - 0.5) * tall, 0.0012 + curve_ + 0.0008 * np.sin(v * 5 + side)]
        return lies
    for side, part, high, drop in ((-1, (0.0, 0.5), 0.017, 0.007), (1, (0.5, 1.0), 0.013, 0.004)):
        fn = page(side, high, drop)
        covered(p, "wares", "n_spread", w * 2, tall, fn, half, 3, part=part)
        for low in (True, False):  # the edges of its leaves, below and above, and at the side
            u = np.linspace(0, 1, half + 1)
            top = fn(u, np.full(half + 1, 0.0 if low else 1.0))
            foot = top * [1, 1, 0] + (0, 0, 0.0004)
            v = np.vstack([foot, top])
            f = [(i, i + 1, half + 2 + i, half + 1 + i) for i in range(half)]
            p.add(v, f if low else [q[::-1] for q in f], "paper", dye("#c4beac", "paper"))
        u = np.full(4, 1.0 if side > 0 else 0.0)
        v_ = np.linspace(0, 1, 4)
        top = fn(u, v_)
        v = np.vstack([top * [1, 1, 0] + (0, 0, 0.0004), top])
        f = [(i, i + 1, 5 + i, 4 + i) for i in range(3)]
        p.add(v, f if side > 0 else [q[::-1] for q in f], "paper", dye("#c4beac", "paper"))


def ball_pen(p: Mesh, hue: str = "#b02a22", long: float = 0.142) -> None:
    """Lying along x, its cap at the other end; z 0 is what it lies on."""
    with at(p, (-long / 2, 0, 0.0041), roll=90):
        p.lathe([(0.0004, 0), (0.0012, 0.004), (0.0036, 0.015), (0.0036, long - 0.012), (0.0026, long - 0.01)], "trim", 8, tint=dye("#d8d8d2", "trim"))
        p.lathe([(0.0041, long - 0.05), (0.0041, long - 0.002), (0.003, long), (0.0001, long)], "plastic", 10, tint=dye(hue))


def disposable_camera(p: Mesh, left: int = 9, fine: bool = True) -> None:
    """Of card and plastic, standing, 0.114 wide, 0.034 deep, 0.058 high, its lens to -y."""
    w, h, d = 0.114, 0.056, 0.026
    jet = dye(JET)
    with at(p, (0, -d / 2, h / 2 + 0.0004), pitch=90):
        face(p, hull(p, w, h, d, 0.006, 0.002, "plastic", jet, 4, 2, back=0.002), "plastic", jet)
        for x0, x1, part in ((-0.0555, 0.0555, 0),):
            picture(p, "n_camera", x1 - x0, 0.0475, 0, -0.001, 0.0004)
        with at(p, (0.0, -0.002, 0.0002)):
            p.lathe([(0.0165, 0), (0.0165, 0.0045), (0.0155, 0.0056), (0.0135, 0.0056), (0.0075, 0.0022), (0.0062, 0.002)], "plastic", 30 if fine else 14, tint=jet)
            p.lathe([(0.0064, 0.0019), (0.0045, 0.0026), (0.0001, 0.003)], "glass_dark", 20 if fine else 10)
        with at(p, (0.0415, 0.0135, 0.0004)):  # the flash
            key(p, -0.0125, -0.0085, 0.0125, 0.0085, 0.0022, "plastic", jet, 0.002)
            for k in range(7 if fine else 1):
                p.poly([(-0.0105 + 0.003 * k, -0.0065, 0.0024 + 0.0002 * (k % 2)), (-0.0075 + 0.003 * k, -0.0065, 0.0026 - 0.0002 * (k % 2)), (-0.0075 + 0.003 * k, 0.0065, 0.0026 - 0.0002 * (k % 2)), (-0.0105 + 0.003 * k, 0.0065, 0.0024 + 0.0002 * (k % 2))], "chrome", dye("#d8dce0", "chrome"))
        with at(p, (0.0, 0.0205, 0.0004)):  # what one looks through
            key(p, -0.0085, -0.0055, 0.0085, 0.0055, 0.0012, "plastic", jet, 0.0012)
            p.poly([(-0.0062, -0.0036, 0.0014), (0.0062, -0.0036, 0.0014), (0.0062, 0.0036, 0.0014), (-0.0062, 0.0036, 0.0014)], "glass_dark", PLAIN)
    top = h + 0.0004
    with at(p, (0.03, 0, top)):
        p.lathe([(0.0055, 0), (0.0055, 0.0012), (0.0045, 0.0017), (0.0001, 0.0018)], "plastic", 16, tint=dye("#b8362a"))
    p.poly([(-0.006, -0.004, top + 0.0003), (0.006, -0.004, top + 0.0003), (0.006, 0.004, top + 0.0003), (-0.006, 0.004, top + 0.0003)], "trim", dye("#e8e4d4", "trim"))
    digits(p, str(left), -0.0018, -0.0024, 0.005, "#202020", 0, top + 0.0005, "plastic")
    with at(p, (-0.046, d / 2 - 0.0035, h * 0.62 + 0.0095)):  # the wheel for the thumb
        knob(p, 0, 0, 0.0085, 0.004, "plastic", jet, 16)


def snapshots(p: Mesh, seed: int = 0, many: int = 4, envelope: bool = True) -> None:
    """An envelope from the laboratory, 0.2 by 0.15, photographs (n_photo) fanned out of its mouth toward +x."""
    r = np.random.default_rng(seed)
    w, h = 0.152, 0.102
    for k in range(many):
        x, y, turn, z = 0.05 + 0.034 * k + float(r.uniform(-0.006, 0.006)), float(r.uniform(-0.016, 0.016)), float(r.normal(0, 9)), 0.0008 + 0.0013 * k
        with at(p, (x, y, z), turn):
            face_up = k >= many - 2 or k % 2 == 1

            p.grid(lambda u, v: np.c_[(u - 0.5) * (w + 0.0), (v - 0.5) * h, 0.0012 * (2 * u - 1) ** 2 - 0.0002], 6, 1, "trim", dye("#e4e2da", "trim"))
            if face_up:
                covered(p, "wares", "n_photo", w - 0.006, h - 0.006, lambda u, v: np.c_[(u - 0.5) * (w - 0.006), (v - 0.5) * (h - 0.006), 0.0012 * (0.96 * (2 * u - 1)) ** 2 + 0.0002], 6, 1)
    if envelope:
        with at(p, (-0.06, 0, 0.0)):
            z = 0.0062
            puffed = lambda u, v: np.c_[(u - 0.5) * 0.2, (v - 0.5) * 0.148, 0.0006 + z * np.sin(np.clip(v, 0, 1) * math.pi) ** 0.5 * (0.45 + 0.55 * np.clip(u * 1.3, 0, 1))]
            covered(p, "wares", "n_envelope", 0.2, 0.148, puffed, 6, 8)
            v = np.linspace(0, 1, 9)
            lip = puffed(np.ones(9), v)
            q = np.vstack([lip * [1, 1, 0] + (0, 0, 0.0003), lip])
            p.add(q, [(i, i + 1, 10 + i, 9 + i) for i in range(8)], "paper", (0.05, 0.045, 0.035, 0))


def glow_stars(p: Mesh, spots: Sequence[tuple[float, float, float]], seed: int = 0, much: float = 0.4, hue: str = "#7dff9a") -> None:
    """Stars of plastic that glow for a while after the lamp is out, stuck under a ceiling: the frame's z 0 is the ceiling, they hang below it. spots: x, y, how large (0.018 to 0.04). They burn on in a power cut only if the page knows them as such."""
    r = np.random.default_rng(seed)
    for x, y, size in spots:
        a = np.arange(10) / 10 * 2 * math.pi + float(r.uniform(0, 1.2))
        e = np.where(np.arange(10) % 2, 0.46, 1.0) * size
        o = np.c_[x + e * np.cos(a), y + e * np.sin(a)]
        v = np.vstack([up(o, -0.0004), up((o - (x, y)) * 0.93 + (x, y), -0.0022), [(x, y, -0.0026)]])
        f = [((i + 1) % 10, i, 10 + i, 10 + (i + 1) % 10) for i in range(10)] + [((i + 1) % 10 + 10, i + 10, 20) for i in range(10)]
        p.add(v, f, "lit", lit(hue, much * float(r.uniform(0.75, 1.15))), smooth=False)


def baby_monitor(p: Mesh, listens: bool = False, hue: str = BONE, on: bool = True, fine: bool = True) -> Lens:
    """One of the pair, 0.07 wide, 0.034 deep, 0.115 high and an aerial of 0.09. listens: the one that stands with the baby, a single green lamp; else the one that stands where the grown-ups are, five lamps in a row that rise with
    what it hears. on: whether they burn. Gives the box round what burns: as a piece that "blinks" it breathes. Its lead leaves at (0, 0.017, 0.02)."""
    mat = moulded(hue)
    t = dye(hue, mat)
    w, h, d = 0.07, 0.115, 0.032
    with at(p, (0, -d / 2, 0.001 + h / 2), pitch=90):
        horn = Hole(-0.024, -0.044, 0.024, 0.004, 0.006, 0.004)
        face(p, hull(p, w, h, d, 0.014, 0.005, mat, t, 6, 4 if fine else 2, seams=(0.018,) if fine else (), back=0.003), mat, t, [((-0.026, -0.046, 0.026, 0.006), horn), ((-0.026, 0.006, 0.026, 0.05), None)])
        bars(p, horn.x0, horn.y0, horn.x1, horn.y1, 9 if fine else 5, mat, t)
        o = ring(-0.0245, 0.0125, 0.0245, 0.0245, 0.003, 2)
        p.add(up(o, 0.0003), [range(len(o))], "plastic", dye("#141416"))
        hot, box = [], []
        for k in range(1 if listens else 5):
            x, c = (0.0 if listens else -0.0184 + 0.0092 * k), "#40ff60" if listens or k < 3 else "#ff2a14"
            q = np.array([(x - 0.003, 0.0155), (x + 0.003, 0.0155), (x + 0.003, 0.0215), (x - 0.003, 0.0215)])
            p.poly(up(q, 0.0006), "plastic", (*(0.02 + 0.1 * v for v in lit(c, 1)[:3]), 0))
            if on:
                p.poly(up(q, 0.0014), "lit", lit(c, 2.6))
                hot.append(q)
            box += [p.world((*v, 0.0014)) for v in q]
        with at(p, (0.014, 0.0365, 0)):
            knob(p, 0, 0, 0.0085, 0.006, mat, dye(hue, mat, 0.72), 14, line=-40)
        with at(p, (-0.012, 0.0365, 0)):
            key(p, -0.008, -0.004, 0.008, 0.004, 0.0016, mat, dye(hue, mat, 0.72), 0.0035)
    with at(p, (-0.022, 0, h - 0.002)):
        p.lathe([(0.0062, 0), (0.0055, 0.008), (0.0042, 0.011), (0.0036, 0.084), (0.0046, 0.087), (0.0046, 0.091), (0.003, 0.0935), (0.0001, 0.094)], "rubber", 12)
    q = np.array(box)
    return Lens(tuple(np.round(q.min(0) - 0.0003, 5).tolist()), tuple(np.round(q.max(0) + 0.0003, 5).tolist()))
