"""Small things only this family has: handwriting, photographs, cables, clothes. Same habits as tools/rooms/things.py: on z 0, front toward -y, unless said otherwise."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise

import numpy as np
from kit import PLAIN, Asset, Mesh, Tint, srgb
from things import at, cells, dim, glow, level, puff, quad

Rng = np.random.Generator
WEAVE = {"curtain": 6.0, "cloth_plain": 4.0, "wool": 2.0, "wallpaper": 2.4}
"""How much finer than the palette has it, as in tools/rooms/rooms.py."""

ink = lambda s: srgb(s, "paper")
CARD: Tint = (0.82, 0.55, 0.3, 0)
PAPER: Tint = (1, 0.97, 0.88, 0)

# Strokes on a grid four wide and six high, as a felt pen would draw them.
LETTERS: dict[str, tuple[tuple[tuple[float, float], ...], ...]] = {
    "A": (((0, 0), (2, 6), (4, 0)), ((0.8, 2.2), (3.2, 2.2))), "B": (((0, 0), (0, 6), (3, 5.6), (3, 3.4), (0, 3.2), (3.6, 2.4), (3.4, 0.3), (0, 0)),), "C": (((3.8, 5), (2, 6), (0.2, 4), (0.2, 2), (2, 0), (3.8, 1)),),
    "D": (((0, 0), (0, 6), (2.6, 5.4), (3.8, 3), (2.6, 0.6), (0, 0)),), "E": (((3.8, 6), (0, 6), (0, 0), (3.8, 0)), ((0, 3), (3, 3))), "F": (((3.8, 6), (0, 6), (0, 0)), ((0, 3), (3, 3))),
    "G": (((3.8, 5), (2, 6), (0.2, 4), (0.2, 2), (2, 0), (3.8, 1), (3.8, 2.8), (2.2, 2.8)),), "H": (((0, 0), (0, 6)), ((4, 0), (4, 6)), ((0, 3), (4, 3))), "I": (((2, 0), (2, 6)),), "J": (((3, 6), (3, 1), (1.6, 0), (0.2, 1.2)),),
    "K": (((0, 0), (0, 6)), ((3.8, 6), (0, 2.6), (4, 0))), "L": (((0, 6), (0, 0), (3.6, 0)),), "M": (((0, 0), (0, 6), (2, 2.4), (4, 6), (4, 0)),), "N": (((0, 0), (0, 6), (4, 0), (4, 6)),),
    "O": (((2, 0), (0.2, 1.6), (0.2, 4.4), (2, 6), (3.8, 4.4), (3.8, 1.6), (2, 0)),), "P": (((0, 0), (0, 6), (3.4, 5.6), (3.4, 3.2), (0, 2.8)),), "R": (((0, 0), (0, 6), (3.4, 5.6), (3.4, 3.4), (0, 3), (4, 0)),),
    "S": (((3.7, 5.2), (2, 6), (0.3, 4.8), (3.6, 1.8), (2, 0), (0.2, 0.9)),), "T": (((0, 6), (4, 6)), ((2, 6), (2, 0))), "U": (((0, 6), (0, 1.4), (2, 0), (4, 1.4), (4, 6)),), "V": (((0, 6), (2, 0), (4, 6)),),
    "W": (((0, 6), (1, 0), (2, 4), (3, 0), (4, 6)),), "X": (((0, 0), (4, 6)), ((0, 6), (4, 0))), "Y": (((0, 6), (2, 3), (4, 6)), ((2, 3), (2, 0))), "Z": (((0, 6), (4, 6), (0, 0), (4, 0)),),
    "0": (((2, 0), (0.3, 1.6), (0.3, 4.4), (2, 6), (3.7, 4.4), (3.7, 1.6), (2, 0)),), "1": (((0.8, 4.8), (2.2, 6), (2.2, 0)),), "2": (((0.3, 4.8), (2, 6), (3.6, 4.4), (0.2, 0), (3.8, 0)),), "3": (((0.3, 5.6), (3.4, 5.6), (1.6, 3.4), (3.7, 1.8), (2, 0), (0.2, 0.8)),),
    "4": (((3, 0), (3, 6), (0, 2), (4, 2)),), "5": (((3.6, 6), (0.6, 6), (0.4, 3.4), (3, 3.6), (3.6, 1.4), (2, 0), (0.2, 0.7)),), "6": (((3.4, 5.6), (1, 4), (0.3, 1.6), (2, 0), (3.7, 1.6), (2, 3.2), (0.4, 2)),), "7": (((0.2, 6), (3.8, 6), (1.4, 0)),),
    "8": (((2, 3.2), (0.4, 4.6), (2, 6), (3.6, 4.6), (2, 3.2), (0.2, 1.5), (2, 0), (3.8, 1.5), (2, 3.2)),), "9": (((3.6, 4), (2, 3), (0.4, 4.4), (2, 6), (3.6, 4.4), (3, 0)),), "'": (((2, 6), (1.7, 4.8)),), "-": (((0.6, 3), (3.4, 3)),), ".": (((1.6, 0), (2.2, 0.5)),),
    "!": (((2, 6), (2, 1.8)), ((2, 0.4), (2, 0))), "*": (((2, 1), (0, 3.6), (1, 5), (2, 4), (3, 5), (4, 3.6), (2, 1)),),
}


def write(p: Mesh, text: str, x: float, z: float, tall: float, tint: Tint, y: float = -0.001, pen: float = 0.11, wob: float = 0.0, rng: Rng | None = None, mat: str = "paper", middle: bool = False) -> float:
    """Letters by hand on an upright sheet, from x to the right on the line z; pitch the frame by -90 for paper that lies. pen: its width against the height. Gives where it ended."""
    k, rng = tall / 6, rng or np.random.default_rng(len(text))
    step = 5.6 * k
    if middle:
        x -= step * len(text) / 2 - 0.8 * k
    for ch in text.upper():
        dz, lean = wob * tall * float(rng.uniform(-1, 1)), wob * float(rng.uniform(-0.6, 0.6))
        for line in LETTERS.get(ch, ()):
            for (a, b), (c, d) in pairwise(line):
                u, v = np.array([x + (a + b * lean) * k, z + b * k + dz]), np.array([x + (c + d * lean) * k, z + d * k + dz])
                way = (v - u) / max(np.linalg.norm(v - u), 1e-9)
                n, e = np.array([-way[1], way[0]]) * pen * tall / 2, way * pen * tall / 2
                q = [u - e - n, v + e - n, v + e + n, u - e + n]
                y -= 0.00004  # each stroke over the last: two faces in one place are black
                p.poly([(s[0], y, s[1]) for s in q], mat, tint)
        x += step * (0.62 if ch in "I' .!1" else 1)
    return x


def backed(p: Mesh, first: int, shift: Sequence[float], last: int = 0) -> None:
    """Gives the cloth added since face `first` its other side, moved by shift (plan axes): the page draws only the front of a face."""
    last = last or len(p.faces)
    used = sorted({i for f in p.faces[first:last] for i in f})
    index = {i: p.count + k for k, i in enumerate(used)}
    p.verts.append(np.vstack(p.verts)[used] + np.asarray(shift, float))
    p.count += len(used)
    for i in range(first, last):
        p.faces.append(tuple(index[k] for k in p.faces[i][::-1]))
        p.uvs.append(p.uvs[i][::-1])
        p.tints.append(np.asarray(p.tints[i])[::-1])
        p.mats.append(p.mats[i])
        p.smooth.append(p.smooth[i])


def flatly(p: Mesh, x: float, y: float, z: float, yaw: float = 0):
    """A frame for what lies on its back on a table: x to the right, z of the thing away from the viewer."""
    return at(p, (x, y, z), yaw, pitch=-90)


def sheet(p: Mesh, w: float, h: float, tint: Tint = PAPER, y: float = 0, curl: float = 0.0) -> None:
    """Paper, middle at the origin, upright; its lower edge stands off by curl."""
    if curl:
        p.grid(lambda u, v: np.c_[(u - 0.5) * w, y - curl * (1 - v) ** 2, (v - 0.5) * h], 1, 3, "paper", tint)
    else:
        quad(p, -w / 2, -h / 2, w / 2, h / 2, "paper", tint, y)


HAIR = ("#2a1c12", "#5a3a20", "#8a6030", "#a8843c", "#1c1410", "#6a4424")
SKIN = "#c49676"


def person(p: Mesh, u: float, base: float, tall: float, jumper: str, hair: str, y: float, long: bool = False, cap: bool = False, k: float = 1.0) -> None:
    """Head and shoulders in a photograph: a few plain shapes; u the middle, base the lower edge, tall up to the crown."""
    r = tall * 0.24
    top = base + tall
    shape = lambda pts, c, d: p.poly([(a, y - d, b) for a, b in pts], "paper", dim(ink(c), k))
    round_ = lambda cx, cz, rx, rz, c, d, n=8: shape([(cx + rx * math.cos(t), cz + rz * math.sin(t)) for t in np.arange(n) / n * 2 * math.pi], c, d)
    w = r * 1.75
    if long:
        shape([(u - r * 1.02, top - r * 2.5), (u + r * 1.02, top - r * 2.5), (u + r * 1.05, top - r * 0.9), (u - r * 1.05, top - r * 0.9)], hair, 0.0004)
    shape([(u - w, base), (u + w, base), (u + w * 0.92, top - r * 2.75), (u + w * 0.4, top - r * 2.15), (u - w * 0.4, top - r * 2.15), (u - w * 0.92, top - r * 2.75)], jumper, 0.0006)
    shape([(u - r * 0.3, top - r * 2.4), (u + r * 0.3, top - r * 2.4), (u + r * 0.3, top - r * 1.6), (u - r * 0.3, top - r * 1.6)], "#a87a5c", 0.0008)
    round_(u, top - r * 0.92, r * 0.98, r * 0.98, hair, 0.001)
    round_(u, top - r * 1.14, r * 0.78, r * 0.92, SKIN, 0.0014)
    if cap:
        shape([(u - r * 0.8, top - r * 0.35), (u + r * 0.8, top - r * 0.35), (u + r * 0.62, top + r * 0.25), (u - r * 0.62, top + r * 0.25)], "#e8e6e0", 0.0018)


def photo(p: Mesh, w: float, h: float, kind: str, frame: str = "walnut", tint: Tint = PLAIN, border: float = 0.02, mount: float = 0.0, stand: bool = False) -> None:
    """A framed photograph hung at y 0, middle at the origin (or standing on it, leaning back). kind: wedding, nurse, school1..school4, baby, four, camp, dog, old."""
    with at(p, (0, 0, h / 2 if stand else 0), pitch=-9 if stand else 0):
        b = border
        for x0, z0, x1, z1 in ((-w / 2, -h / 2, w / 2, -h / 2 + b), (-w / 2, h / 2 - b, w / 2, h / 2), (-w / 2, -h / 2 + b, -w / 2 + b, h / 2 - b), (w / 2 - b, -h / 2 + b, w / 2, h / 2 - b)):
            p.box((x0, -0.018, z0), (x1, 0, z1), frame, tint, skip="k")
        if stand:
            quad(p, w / 2, -h / 2, -w / 2, h / 2, "paper", ink("#3a3028"), 0.0002)
            p.box((-0.012, 0.0, -h / 2), (0.012, h * 0.35, -h / 2 + 0.004), "paper", ink("#3a3028"))
        a, c = w / 2 - b, h / 2 - b
        if mount:
            quad(p, -a, -c, a, c, "paper", ink("#d8cdb4"), -0.006)
            a, c = a - mount, c - mount
        y = -0.008
        low, high = {"wedding": ("#6a7a5c", "#a8b4b0"), "nurse": ("#3a4a6a", "#6a7a94"), "baby": ("#c8b8a8", "#e0d4c0"), "four": ("#5a4a3c", "#8a7458"), "camp": ("#4a5a34", "#8fb0c4"), "dog": ("#5a7a40", "#9ab8c8"), "old": ("#6a5a44", "#a89878")}.get(kind, ("#46607e", "#8aa0b4"))
        p.add(np.array([(-a, y, -c), (a, y, -c), (a, y, c), (-a, y, c)]), [range(4)], "paper", np.array([ink(low), ink(low), ink(high), ink(high)]))
        s = min(a * 1.25, c)
        if kind == "wedding":
            person(p, -a * 0.34, -c, s * 1.72, "#20242e", "#2a1c12", y)
            person(p, a * 0.32, -c, s * 1.5, "#e0dcd2", "#8a6030", y - 0.002, long=True)
        elif kind == "nurse":
            person(p, 0, -c, s * 1.65, "#e4e2dc", "#8a6030", y, cap=True)
        elif kind == "baby":
            with at(p, (0, y, -c * 0.1)):
                p.poly([(s * 0.75 * math.cos(t), -0.0006, s * 0.55 * math.sin(t) - s * 0.2) for t in np.arange(10) * 0.628], "paper", ink("#8ab0c0"))
                p.poly([(s * 0.36 * math.cos(t), -0.0012, s * 0.36 * math.sin(t) + s * 0.28) for t in np.arange(9) * 0.698], "paper", ink("#d0a084"))
        elif kind == "four":
            person(p, -a * 0.46, -c, s * 1.72, "#3a4a34", "#2a1c12", y)
            person(p, a * 0.34, -c, s * 1.58, "#7a2a2a", "#8a6030", y - 0.002, long=True)
            person(p, -a * 0.04, -c, s * 1.02, "#c8a848", "#6a4424", y - 0.004, long=True)
            person(p, a * 0.7, -c, s * 0.72, "#d8d4c8", "#a8843c", y - 0.004)
        elif kind == "camp":
            p.poly([(-a * 0.9, y - 0.0005, -c * 0.7), (a * 0.1, y - 0.0005, -c * 0.7), (-a * 0.4, y - 0.0005, c * 0.35)], "paper", ink("#c87028"))
            person(p, a * 0.42, -c, s * 1.35, "#7a3020", "#2a1c12", y - 0.001)
            person(p, a * 0.0, -c, s * 0.85, "#30507a", "#6a4424", y - 0.003, long=True)
        elif kind == "dog":
            p.poly([(-a * 0.5, y - 0.0005, -c), (a * 0.5, y - 0.0005, -c), (a * 0.3, y - 0.0005, 0), (-a * 0.3, y - 0.0005, 0)], "paper", ink("#a87838"))
            p.poly([(a * 0.42 * math.cos(t), y - 0.001, a * 0.42 * math.sin(t) + c * 0.2) for t in np.arange(8) * 0.785], "paper", ink("#b88848"))
            for q in (-1, 1):
                p.poly([(q * a * 0.3, y - 0.0015, c * 0.45), (q * a * 0.52, y - 0.0015, c * 0.35), (q * a * 0.44, y - 0.0015, -c * 0.1)][::q], "paper", ink("#6a4420"))
        elif kind == "old":
            person(p, -a * 0.36, -c, s * 1.6, "#4a4034", "#c8bca8", y, k=0.9)
            person(p, a * 0.36, -c, s * 1.45, "#7a6a54", "#d0c4b0", y - 0.002, k=0.9)
        else:  # one a year, the same smile, a tooth more or less
            n = int(kind[-1])
            person(p, 0, -c, s * (1.35 + 0.08 * n), ("#c85a5a", "#d8c050", "#4a7a5a", "#5a4a8a")[n - 1], "#6a4424", y, long=n > 1)


def cable(p: Mesh, points: Sequence[Sequence[float]], r: float = 0.003, tint: Tint | None = None, sides: int = 4, fine: int = 4, mat: str = "plastic") -> np.ndarray:
    """A flex through the points, in easy curves."""
    q = np.asarray(points, float)
    if len(q) > 2:
        s = np.linspace(0, len(q) - 1, (len(q) - 1) * fine + 1)
        ext = np.vstack([2 * q[0] - q[1], q, 2 * q[-1] - q[-2]])
        i = np.minimum(s.astype(int), len(q) - 2)
        f = (s - i)[:, None]
        a, b, c, d = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        q = 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f**2 + (3 * b - a - 3 * c + d) * f**3)
    p.tube(q, r, mat, sides, tint or srgb("#17171a", "plastic"), caps=False)
    return q


def coil(turns: float, r: float, drop: Sequence[Sequence[float]], per: int = 7) -> np.ndarray:
    """A telephone's curled cord along `drop`, for Mesh.tube: a true spiral of radius r."""
    q = np.asarray(drop, float)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    s = np.linspace(0, run[-1], round(turns * per))
    c = np.stack([np.interp(s, run, q[:, k]) for k in range(3)], -1)
    d = np.gradient(c, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    u = np.cross(d, (0.0, 1, 0.02))
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
    a = np.arange(len(s)) / per * 2 * math.pi
    return c + r * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * np.cross(d, u))


def lights_heap(a: Asset, rng: Rng, path: Sequence[Sequence[float]], every: float = 0.16, lit: tuple[float, float] = (0, 1), string: int = 40, dead: float = 0.12) -> None:
    """A string of C9 as it comes out of the box: green cord, sockets every which way. lit: the stretch of it, 0 to 1, that burns."""
    p = a.near
    green = srgb("#12301c", "plastic")
    q = cable(p, path, 0.0046, green, 4, 5)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    names = ("red", "blue", "green", "orange", "amber")
    for i in range(int(run[-1] / every)):
        s = (i + 0.5) * every
        c = np.array([np.interp(s, run, q[:, k]) for k in range(3)])
        t = float(rng.uniform(0, 2 * math.pi))
        way = np.array([math.cos(t), math.sin(t), float(rng.uniform(0.02, 0.5))])
        way /= np.linalg.norm(way)
        p.tube([c, c + way * 0.03], [0.009, 0.0125], "plastic", 6, green)
        on = lit[0] <= s / run[-1] <= lit[1]
        a.bulb("c9", names[(i * 3 + i // 5) % 5], c + way * 0.03 + (0, 0, 0.004), way, string=string if on else string + 1, dead=not on or bool(rng.random() < dead))


def garment(p: Mesh, w: float, long: float, tint: Tint, rng: Rng, mat: str = "cloth_plain", sleeves: float = 0.5, deep: float = 0.05, hanger: bool = True, trousers: bool = False) -> None:
    """On a hanger, hook at the origin, seen from -y, its shoulders 0.12 below: shirts, frocks, a uniform."""
    s = float(rng.uniform(0, 6))
    if hanger:
        p.tube([(0, 0, 0.0), (0.012, 0, 0.018), (0.02, 0, 0), (0, 0, -0.03), (0, 0, -0.07)], 0.0022, "metal", 3, caps=False)
        p.tube([(-w * 0.46, 0, -0.14), (0, 0, -0.07), (w * 0.46, 0, -0.14)], 0.0035, "metal", 3, caps=False)
    top = -0.1
    half = lambda v: w / 2 * np.interp(v, [0, 0.55, 0.86, 1], [1.12, 0.9, 1.0, 0.36]) if not trousers else w / 2 * np.interp(v, [0, 1], [0.72, 0.8])
    for side in (-1, 1):
        cells(p, lambda u, v, side=side: np.c_[(u * 2 - 1) * half(v) * -side, side * deep * np.sin(u * math.pi) ** 0.6 * np.interp(v, [0, 1], [1, 0.5]) + 0.008 * np.sin(u * 15 + s) * (1 - v), top - 0.05 * np.abs(u * 2 - 1) * (v > 0.93) - long * (1 - v)],
              6, 4, mat, lambda i, j: dim(tint, (1.0, 0.86, 1.06)[(i + j) % 3]))
    if sleeves:
        for x in (-1, 1):
            p.tube([(x * w * 0.44, 0, top - 0.05), (x * w * 0.56, 0, top - 0.05 - sleeves * 0.5), (x * w * 0.55, -0.02, top - 0.05 - sleeves)], [0.055, 0.05, 0.036], mat, 6, dim(tint, 0.92))


def carton(p: Mesh, w: float, d: float, h: float, tint: Tint = CARD, open_: float = 0.0, inside: Tint | None = None, flaps: Sequence[float] = (118, 105, 100, 125)) -> None:
    """A cardboard box, base on z 0. open_: how deep one looks into it (0: shut and taped)."""
    p.box((-w / 2, -d / 2, 0), (w / 2, d / 2, h), "paper", tint, skip="bt" if open_ else "b")
    if not open_:
        level(p, -w / 2, -0.024, w / 2, 0.024, h + 0.0008, "paper", ink("#b89a68"))
        return
    t, dark = 0.004, inside or dim(tint, 0.75)
    a, b = w / 2 - t, d / 2 - t
    z = h - open_
    for q in ([(-a, -b, z), (-a, -b, h), (a, -b, h), (a, -b, z)], [(a, b, z), (a, b, h), (-a, b, h), (-a, b, z)], [(-a, b, z), (-a, b, h), (-a, -b, h), (-a, -b, z)], [(a, -b, z), (a, -b, h), (a, b, h), (a, b, z)]):
        p.poly(q[::-1], "paper", dark)
    level(p, -a, -b, a, b, z, "paper", dim(dark, 0.7))
    for (x, y, yaw, wide, deep), ang in zip(((0, -d / 2, 0, w, d / 2), (w / 2, 0, 90, d, w / 2.2), (0, d / 2, 180, w, d / 2), (-w / 2, 0, -90, d, w / 2.2)), flaps, strict=True):
        with at(p, (x, y, h), yaw), at(p, pitch=-(180 - ang)):  # hinged at the rim, thrown outward
            p.poly([(-wide / 2, 0, 0), (wide / 2, 0, 0), (wide / 2, deep * 0.02 - deep, 0), (-wide / 2, deep * 0.02 - deep, 0)][::-1], "paper", tint)
            p.poly([(-wide / 2, 0, -0.003), (wide / 2, 0, -0.003), (wide / 2, deep * 0.02 - deep, -0.003), (-wide / 2, deep * 0.02 - deep, -0.003)], "paper", dark)


def tape(p: Mesh, label: str = "", tint: str = "#1a1a1e", spine: str = "#ddd6c2", pen: str = "#1c2a5a") -> None:
    """A video cassette lying flat, its spine to the front, with what it says there."""
    p.box((-0.0935, 0, 0), (0.0935, 0.102, 0.025), "plastic", srgb(tint, "plastic"), skip="b")
    if label or spine:
        quad(p, -0.078, 0.004, 0.078, 0.021, "paper", ink(spine), -0.0006)
        if label:
            write(p, label, 0, 0.0075, 0.0105, ink(pen), -0.0012, 0.17, 0.06, middle=True)


def folded(p: Mesh, w: float, d: float, h: float, tint: Tint, mat: str = "wool", seed: int = 0) -> None:
    puff(p, (-w / 2, -d / 2, 0), (w / 2, d / 2, h), min(h * 0.48, 0.03), mat, tint, 0.004, skip="b", wob=0.004, seed=seed)


def pencil(p: Mesh, x: float, y: float, yaw: float, hue: str, long: float = 0.15, z: float = 0.004) -> None:
    with at(p, (x, y, z), yaw):
        p.tube([(-long / 2, 0, 0), (long / 2 - 0.012, 0, 0), (long / 2, 0, 0)], [0.0036, 0.0036, 0.0006], "paint", 5, srgb(hue))


def spill(p: Mesh, outline: Sequence[tuple[float, float]], z: float, mat: str, tint: Tint) -> None:
    p.poly([(x, y, z) for x, y in outline], mat, tint)


def blob(x: float, y: float, r: float, seed: int, n: int = 14, squash: float = 1.0) -> list[tuple[float, float]]:
    """An uneven round, counterclockwise."""
    t = np.arange(n) / n * 2 * math.pi
    k = r * (1 + 0.16 * np.sin(2 * t + seed) + 0.11 * np.sin(3 * t + seed * 2.3) + 0.06 * np.sin(5 * t + seed * 1.1))
    return [(float(x + q * math.cos(s)), float(y + q * math.sin(s) * squash)) for q, s in zip(k, t)]


def lampshade(p: Mesh, z: float, r0: float, r1: float, tall: float, hue: str, much: float, sides: int = 20) -> None:
    """Plain cloth over a bulb: brighter low down than at its top, seen from inside and out."""
    t = np.arange(sides + 1) / sides * 2 * math.pi
    v = np.vstack([np.c_[r * np.cos(t), r * np.sin(t), np.full(sides + 1, z + tall * s)] for r, s in ((r0, 0), ((r0 + r1) / 2, 0.45), (r1, 1))])
    e = np.vstack([np.tile(glow(hue, much * k), (sides + 1, 1)) for k in (0.75, 1.0, 0.55)])
    n = sides + 1
    f = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(2) for i in range(sides)]
    p.add(v, f, "lit", e, smooth=True)
    p.add(v * (0.985, 0.985, 1), [q[::-1] for q in f], "lit", e, smooth=True)
