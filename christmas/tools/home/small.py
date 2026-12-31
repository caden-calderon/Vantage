"""Small things only this family has: handwriting, photographs, cables, clothes. Same habits as tools/rooms/things.py: on z 0, front toward -y, unless said otherwise."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from itertools import pairwise

import numpy as np
from drape import fall, shapes
from forms import bend, loops
from kit import PLAIN, Asset, Mesh, Tint, srgb
from prints import framed
from things import GLAZED, at, ball, cells, dim, glow, level, patch, quad

Rng = np.random.Generator
WEAVE = {"curtain": 6.0, "cloth_plain": 4.0, "wool": 2.0, "wallpaper": 1.2}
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


ALBUM = {"four": ("four", "cake", "ladder_snowman"), "camp": ("camp", "ladder_snowman"), "baby": ("baby", "ladder_newborn"), "dog": ("dog", "ladder_bike"), "nurse": ("nurse", "ladder_shoulders"), "school1": ("girl5",), "school2": ("girl6",), "school3": ("girl7",), "school4": ("girl8",), "old": ("old_wedding",)}
"""What else a kind of photograph may be when the house has it already; the rest are called as in tools/kit/prints.py."""


def photo(p: Mesh, w: float, h: float, kind: str, frame: str = "walnut", tint: Tint = PLAIN, border: float = 0.02, mount: float = 0.0, stand: bool = False) -> None:
    """A framed photograph hung at y 0, middle at the origin (or standing on it, leaning back). kind: wedding, nurse, school1..school4, baby, four, camp, dog, old, or any of prints.SNAPS. frame `paper`: a loose print."""
    of = ALBUM.get(kind, (kind,))
    seen: list[str] = p.__dict__.setdefault("hung", [])
    name = min(of, key=seen.count)
    seen.append(name)
    framed(p, "snaps", name, w, h, frame, tint, border, mount, stand=stand)


def eased(p: Mesh, points: Sequence[Sequence[float]], fine: int, low: float | None = None) -> np.ndarray:
    """An easy curve through the points, in the frame that is current. Level it is Catmull's and Rom's; its height over the ground never leaves what lies between two neighbouring points, or a flex that lies on a carpet
    would dip into it halfway (Fritsch and Carlson). low: its middle stays over this height, in the asset's axes."""
    m = p.frames[-1]
    q = np.asarray(points, float) @ m[:3, :3].T + m[:3, 3]
    n = len(q)
    if n > 2:
        s = np.linspace(0, n - 1, (n - 1) * fine + 1)
        ext = np.vstack([2 * q[0] - q[1], q, 2 * q[-1] - q[-2]])
        i = np.minimum(s.astype(int), n - 2)
        f = (s - i)[:, None]
        a, b, c, d = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        out = 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f**2 + (3 * b - a - 3 * c + d) * f**3)
        z, f = q[:, 2], f[:, 0]
        h = np.diff(z)
        both = h[:-1] * h[1:]
        k = np.r_[h[0], np.where(both > 0, 2 * both / np.where(both > 0, h[:-1] + h[1:], 1), 0), h[-1]]
        out[:, 2] = z[i] * (2 * f**3 - 3 * f**2 + 1) + k[i] * (f**3 - 2 * f**2 + f) + z[i + 1] * (3 * f**2 - 2 * f**3) + k[i + 1] * (f**3 - f**2)
        q = out
    if low is not None:
        q[:, 2] = np.maximum(q[:, 2], low)
    return (q - m[:3, 3]) @ np.linalg.inv(m[:3, :3]).T


CLEAR = 0.002
"""How far a flex lies over the pile it lies on: a carpet is not a plane."""


def cable(p: Mesh, points: Sequence[Sequence[float]], r: float = 0.003, tint: Tint | None = None, sides: int = 4, fine: int = 4, mat: str = "plastic", floor: float | None = None) -> np.ndarray:
    """A flex through the points, in easy curves that never sink between them. floor: the height, in the frame that is current, of what it lies on; its middle stays a radius and a little over that. Gives its middle line."""
    low = None if floor is None else float(p.world((0, 0, floor))[2]) + r + CLEAR
    q = eased(p, points, fine, low)
    p.tube(q, r, mat, sides, tint or srgb("#17171a", "plastic"), caps=False)
    return q


@contextmanager
def aimed(p: Mesh, where: Sequence[float], way: Sequence[float], roll: float = 0) -> Iterator[Mesh]:
    """A frame at `where` whose z points along `way`: for what is turned on a lathe and lies about."""
    x, y, z = np.asarray(way, float) / np.linalg.norm(way)
    with at(p, where, math.degrees(math.atan2(x, -y)), pitch=math.degrees(math.acos(np.clip(z, -1, 1)))), at(p, (0, 0, 0), roll):
        yield p


RCA = 0.0057
"""How thick a phono plug is at its grip, from its middle."""


def rca(p: Mesh, hue: str, sides: int = 12, plugged_in: bool = False) -> None:
    """A phono plug along z, its lead coming in at the origin: a boot in rings that lets the lead bend, a moulded grip with five ribs, the split collar and, 7 mm out of it, the pin. plugged_in: the metal is in the socket."""
    dye, jet = srgb(hue, "plastic"), srgb("#1b1b1e", "plastic")
    boot = [(0.0017, 0.0)]
    for i in range(4):  # rings, each a little wider than the last
        g = 0.00255 + 0.00032 * i
        boot += [(g, 0.0008 + 0.0026 * i), (g, 0.0022 + 0.0026 * i), (g - 0.0007, 0.0028 + 0.0026 * i)]
    p.lathe(boot, "plastic", sides, tint=jet)
    grip = [(0.0028, 0.0112), (0.0043, 0.0124), (0.0051, 0.0146)]
    for i in range(5):
        z = 0.0156 + 0.0021 * i
        grip += [(RCA, z), (RCA, z + 0.0011), (0.0051, z + 0.0016)]
    grip += [(0.0053, 0.0268), (0.0053, 0.0296), (0.0048, 0.0303), (0.0041, 0.0304)]
    p.lathe(grip, "plastic", sides, tint=dye)
    if plugged_in:
        return
    steel: Tint = (0.5, 0.49, 0.46, 0)
    p.lathe([(0.0041, 0.0303), (0.0041, 0.0368), (0.00425, 0.0372), (0.00425, 0.0384), (0.004, 0.0387), (0.0034, 0.0386), (0.0033, 0.0318)], "chrome", sides, tint=steel)
    p.lathe([(0.0034, 0.0322), (0.0017, 0.0323)], "plastic", sides, tint=(0.75, 0.74, 0.7, 0))
    p.lathe([(0.0016, 0.0322), (0.0016, 0.0435), (0.0012, 0.045), (0.0004, 0.0455)], "chrome", 8, tint=dim(steel, 1.15))
    for k in range(4):  # the slits that let the collar give
        with at(p, yaw=90 * k + 20):
            p.poly([(0.00432, -0.0004, 0.0322), (0.00432, 0.0004, 0.0322), (0.00438, 0.0004, 0.0386), (0.00438, -0.0004, 0.0386)], "plastic", (0.03, 0.03, 0.03, 0))


def split(p: Mesh, line: np.ndarray, r: float, up: Sequence[float] = (0, 0, 1)) -> np.ndarray:
    """Where one cord becomes three: a moulded sleeve on its end, flat where the three come out side by side. line: the cord's middle; up: which way its flat side looks. Gives the three ways out, left to right."""
    end, way = line[-1], line[-1] - line[-2]
    way = way / np.linalg.norm(way)
    aside = np.cross(up, way)
    aside /= np.linalg.norm(aside)
    t = np.arange(12) / 12 * 2 * math.pi
    rings = [end + way * s + np.outer(np.cos(t) * a, aside) + np.outer(np.sin(t) * b, np.cross(way, aside)) for s, a, b in ((-0.012, r * 1.1, r * 1.1), (-0.0105, r * 1.45, r * 1.35), (0.0, r * 1.7, r * 1.4), (0.012, 0.0074, r * 1.15), (0.0165, 0.0078, r * 1.1), (0.018, 0.0068, r * 0.85))]
    k = np.vstack(rings)
    p.add(k, [(j * 12 + (i + 1) % 12, j * 12 + i, (j + 1) * 12 + i, (j + 1) * 12 + (i + 1) % 12)[::-1] for j in range(5) for i in range(12)], "plastic", srgb("#1b1b1e", "plastic"), smooth=True)
    p.poly(rings[-1], "plastic", srgb("#101012", "plastic"))
    return np.array([end + way * 0.017 + aside * 0.0046 * s for s in (1, 0, -1)])


def cup(p: Mesh, tint: Tint = PLAIN, r: float = 0.04, h: float = 0.09, inside: str = "#3a2010", full: float = 0.86, sides: int = 22) -> float:
    """A mug one can go right up to, thrown and not turned: a foot, a belly, a lip as thick as a lip, an ear that grows out of its side toward +x. inside: what is in it. Gives how high that stands."""
    t = (*(min(1.0, c * GLAZED) for c in tint[:3]), 0)
    k = h / 0.09
    p.lathe([(r * 0.7, 0), (r * 0.76, 0.001), (r * 0.78, 0.003), (r * 0.88, 0.0065), (r * 0.97, 0.014), (r, 0.026 * k), (r * 0.995, 0.055 * k), (r * 0.985, h - 0.006), (r * 0.995, h - 0.0022), (r * 0.98, h - 0.0004), (r * 0.945, h), (r * 0.915, h - 0.0014), (r * 0.9, h - 0.006), (r * 0.895, h * full - 0.004)], "glaze", sides, tint=t)
    z = h * full
    a = np.arange(sides) / sides * 2 * math.pi
    ring = lambda g, d: np.c_[r * g * np.cos(a), r * g * np.sin(a), np.full(sides, d)]
    wet = srgb(inside, "glaze")
    v = np.vstack([ring(0.9, z + 0.0014), ring(0.86, z), [(0, 0, z)]])  # it climbs a little at the wall
    p.add(v, [(i, (i + 1) % sides, sides + (i + 1) % sides, sides + i) for i in range(sides)] + [(sides + i, sides + (i + 1) % sides, 2 * sides) for i in range(sides)], "glaze", np.vstack([np.tile(dim(wet, 1.5), (sides, 1)), np.tile(wet, (sides + 1, 1))]), smooth=True)
    s = np.linspace(0, 1, 10)
    ear = np.c_[r * 0.93 + 0.032 * k * np.sin(s * math.pi) ** 0.72, s * 0, h * (0.80 - 0.56 * s) + 0.005 * np.sin(s * math.pi)]
    d = np.gradient(ear, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    n = 8
    b = np.arange(n) / n * 2 * math.pi
    grow = 1 + 0.55 * np.exp(-((np.minimum(s, 1 - s) / 0.09) ** 2))
    rows = [c + np.outer(np.cos(b) * 0.0036 * g, np.cross(e, (0, 1, 0))) + np.outer(np.sin(b) * 0.0062 * g, (0, 1, 0)) for c, e, g in zip(ear, d, grow)]
    p.add(np.vstack(rows), [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i)[::-1] for j in range(len(s) - 1) for i in range(n)], "glaze", t, smooth=True)
    return z


def pad(p: Mesh, lo: Sequence[float], hi: Sequence[float], r: float, mat: str, tint: Tint, plump: float = 0.0, n: int | tuple[int, int, int] = 3, skip: str = "", wob: float = 0.0, seed: int = 0, shade: float = 0.0, k: int = 2, tuck: float = 0.0) -> None:
    """things.puff for what one sits down on: each edge rolled over in 2 k steps of the same angle, so that no outline has a corner. n: cells between two edges, or along x, y and z. tuck: how much cloth is drawn into its rounding in folds that run across it."""
    a, b = np.asarray(lo, float), np.asarray(hi, float)
    mid, half = (a + b) / 2, (b - a) / 2
    rs = np.minimum(r, half * 0.985)
    bow = np.tan(np.linspace(0, math.pi / 4, k + 1))
    line = [np.r_[-(h - q + q * bow[::-1]), np.linspace(-(h - q), h - q, m + 1)[1:-1], h - q + q * bow] for h, q, m in zip(half, rs, (n, n, n) if isinstance(n, int) else n)]
    phase = np.random.default_rng(seed).uniform(0, 6.28, 4)
    corners, faces, laid = [], [], []
    base = 0
    for ax, names in enumerate(("lr", "fk", "bt")):
        i, j = (ax + 1) % 3, (ax + 2) % 3
        gi, gj = np.meshgrid(line[i], line[j])
        for side, letter in enumerate(names):
            if letter in skip:
                continue
            s = side * 2 - 1
            q = np.zeros((gi.size, 3))
            q[:, ax], q[:, i], q[:, j] = s * half[ax], gi.ravel(), gj.ravel()
            core = np.clip(q, -(half - rs), half - rs)
            way = (q - core) / rs
            way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
            out = core + way * rs
            u, w = np.clip(gi.ravel() / half[i], -1, 1), np.clip(gj.ravel() / half[j], -1, 1)
            out[:, ax] += s * plump * np.clip(np.cos(u * math.pi / 2) * np.cos(w * math.pi / 2), 0, 1) ** 0.6
            if wob:
                out += way * (wob * np.sin(out @ np.array([9.0, 7, 8]) + phase[0]) * np.sin(out @ np.array([-6.0, 8, 5]) + phase[1]))[:, None]
            if tuck:  # deepest in the rounding itself
                turn = 1 - np.abs(way).max(1)
                out -= way * (tuck * turn / 0.42 * (0.5 + 0.5 * np.sin(out[:, 0] * 105 + phase[2] + 2 * np.sin(out[:, 0] * 23 + phase[3]))))[:, None]
            ni, nj = len(line[i]), len(line[j])
            across, up = (gj, gi) if ax == 1 else (gi, gj)
            uv = np.stack([across.ravel() * (s if ax != 1 else -s), up.ravel()], -1)
            for y in range(nj - 1):
                for x in range(ni - 1):
                    g = (y * ni + x, y * ni + x + 1, (y + 1) * ni + x + 1, (y + 1) * ni + x)
                    g = g if side else g[::-1]
                    faces.append(tuple(c + base for c in g))
                    laid.append(uv[list(g)])
            corners.append(out)
            base += len(out)
    v = np.vstack(corners)
    _, first, same = np.unique(np.round(v, 6), axis=0, return_index=True, return_inverse=True)
    v, same = v[first], same.ravel()
    t: Tint | np.ndarray = tint
    if shade:
        t = np.c_[np.outer(1 - shade * (1 - np.clip((v[:, 2] + half[2]) / (2 * half[2]), 0, 1)), tint[:3]), np.zeros(len(v))]
    start = len(p.faces)
    p.add(v + mid, [tuple(int(same[c]) for c in f) for f in faces], mat, t, smooth=True)
    p.uvs[start:] = [q[::-1] for q in laid] if np.linalg.det(p.frames[-1][:3, :3]) < 0 else laid


def loft(p: Mesh, way: Sequence[Sequence[float]], half: Sequence[float], thick: Sequence[float], mat: str, tint: Tint, up: Sequence[float] = (0, 0, 1), sides: int = 8, fine: int = 3) -> None:
    """A bar along `way` that is wider than it is thick, and not everywhere the same: spoons, forks, handles. half: half its width, thick: how thick, at each point; up: which way its flat side looks. Its ends are closed."""
    c = bend(way, fine)
    s = np.linspace(0, len(way) - 1, len(c))
    a, b = (np.interp(s, range(len(way)), k) for k in (half, thick))
    d = np.gradient(c, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    t = np.arange(sides) / sides * 2 * math.pi + math.pi / sides
    u, v = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.8, np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 0.8
    rings = []
    for q, e, w, h in zip(c, d, a, b):
        x = np.cross(up, e)
        x /= np.linalg.norm(x)
        rings.append(q + np.outer(u * w, -x) + np.outer(v * h / 2, np.cross(e, x)))
    loops(p, rings[::-1], mat, tint, cap=True, first=True)


def true_folds(x: np.ndarray, rest: np.ndarray, *cells: np.ndarray, mm: float | tuple[float, float] = 1.2, most: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """drape.rounder for a sheet whose cells are not all alike. x (nv, nu, 3) as it fell; rest (nv, nu, any): whatever goes along with its corners; cells (nv - 1, nu - 1, any): what goes by cell, colours or whether one sees it.
    mm: how far a chord may lie off the bend; two: across its rows, and down them (a curtain hangs nearly straight). More points where it bends sharply, fewer where it hangs straight or in one long easy curve, but where two neighbours differ in any of `cells` their line stays. Gives x, rest, and for each new column and row the old one it came from."""
    q = np.concatenate([x, rest], -1)
    came = []
    for axis, near in zip((1, 0), (mm, mm) if isinstance(mm, (int, float)) else mm, strict=True):
        w = np.moveaxis(q, axis, 0)
        n, stay = len(w), {0, len(w) - 1}
        for c in cells:
            c = np.moveaxis(np.asarray(c, float).reshape(x.shape[0] - 1, x.shape[1] - 1, -1), axis, 0)
            stay |= {int(k) + 1 for k in np.flatnonzero(np.abs(np.diff(c, axis=0)).reshape(n - 2, -1).max(1) > 1e-6)} if n > 2 else set()
        if n > 2:
            s = np.linspace(0, n - 1, (n - 1) * most + 1)
            ext = np.concatenate([2 * w[:1] - w[1:2], w, 2 * w[-1:] - w[-2:-1]])
            i = np.minimum(s.astype(int), n - 2)
            f = (s - i).reshape(-1, 1, 1)
            a, b, c, d = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
            fine = 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f**2 + (3 * b - a - 3 * c + d) * f**3)
        else:
            fine, most = w, 1
        run = np.diff(fine[..., :3], axis=0)
        run /= np.maximum(np.linalg.norm(run, axis=-1, keepdims=True), 1e-9)
        keep = [0]
        for end in sorted(stay)[1:]:
            at_, last = keep[-1], end * most
            while at_ < last:
                to = at_ + 1
                while to < last:
                    one, way = fine[at_, :, :3], fine[to + 1, :, :3] - fine[at_, :, :3]
                    way = way / np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-9)
                    away = fine[at_ + 1 : to + 1, :, :3] - one
                    away = np.linalg.norm(away - (away * way).sum(-1, keepdims=True) * way, axis=-1)
                    off = np.percentile(away.max(0), 90) * 1000  # one stray thread does not make the whole sheet finer
                    turn = (run[at_ : to] * run[at_ + 1 : to + 1]).sum(-1).clip(-1, 1)
                    turn = np.degrees(np.percentile(np.arccos(turn).sum(0), 90))
                    if off > near and (turn > 9 or off > min(4 * near, 3.5)):  # a long easy bend shows no corner, but may not go through what it lies on
                        break
                    to += 1
                keep.append(to)
                at_ = to
        came.append(np.minimum(np.array(keep[:-1]) // most, n - 2))
        q = np.moveaxis(fine[keep], 0, axis)
    return q[..., :3], q[..., 3:], came[0], came[1]


def draped(p: Mesh, x: np.ndarray, rest: np.ndarray, mat: str, tint: Tint | np.ndarray | Callable[[int, int], Tint], *, mm: float | tuple[float, float] = 1.2, back: Tint | bool = False, edge: Tint | None = None, thick: float = 0.005) -> None:
    """A fallen sheet in the mesh with its folds round. tint: one, one for each corner (as many rows as x has points), or fn(i, j) for each cell, whose lines stay sharp. back: its other side too, in a colour of its own or
    in the same; edge: the colour of the cut between the two, `thick` across. Without them it is one skin, where it fell."""
    nv, nu, was = *x.shape[:2], (x, rest)
    by_cell = callable(tint)
    if by_cell:
        table = np.array([[tint(i, j) for i in range(nu - 1)] for j in range(nv - 1)], float)
        x, uv, ci, cj = true_folds(x, rest, table, mm=mm)
    elif np.ndim(tint) == 2:
        x, more, ci, cj = true_folds(x, np.concatenate([rest, np.asarray(tint, float).reshape(nv, nu, -1)], -1), mm=mm)
        uv, tint = more[..., :2], np.clip(more[..., 2:], 0, 1).reshape(-1, more.shape[-1] - 2)
    else:
        x, uv, ci, cj = true_folds(x, rest, mm=mm)
    nv, nu = x.shape[:2]
    way = np.cross(np.gradient(x, axis=1), np.gradient(x, axis=0))
    way = way / np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-9) * thick / 2
    two = back is not False or edge is not None
    front, rear, flat = (x + way * two).reshape(-1, 3), (x - way).reshape(-1, 3), uv.reshape(-1, 2)
    q = [(j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i) for j in range(nv - 1) for i in range(nu - 1)]
    hues = [table[cj[j], ci[i]] for j in range(nv - 1) for i in range(nu - 1)] if by_cell else []
    if by_cell:
        patch(p, front, q, mat, hues, True, flat)
    else:
        p.add(front, q, mat, tint, flat, True)
    if back is not False:  # one hardly ever sees it: on a grid of its own, with fewer points
        dyes = table if by_cell and back is True else None
        far, far_uv, bi, bj = true_folds(*was, *([dyes] if dyes is not None else []), mm=3.0)
        m, k = far.shape[1], far.shape[0]
        out = np.cross(np.gradient(far, axis=1), np.gradient(far, axis=0))
        out /= np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-9)
        r = [(j * m + i, (j + 1) * m + i, (j + 1) * m + i + 1, j * m + i + 1) for j in range(k - 1) for i in range(m - 1)]
        if dyes is not None:
            patch(p, (far - out * thick / 2).reshape(-1, 3), r, mat, [dyes[bj[j], bi[i]] for j in range(k - 1) for i in range(m - 1)], True, far_uv[..., :2].reshape(-1, 2))
        else:
            p.add((far - out * thick / 2).reshape(-1, 3), r, mat, tint if back is True and np.ndim(tint) == 1 else back if back is not True else dim(tuple(np.mean(tint, 0)), 1), far_uv[..., :2].reshape(-1, 2), True)
    if edge is not None:
        rim = [*range(nu), *(j * nu + nu - 1 for j in range(1, nv)), *((nv - 1) * nu + i for i in range(nu - 2, -1, -1)), *(j * nu for j in range(nv - 2, 0, -1))]
        m = len(rim)
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(front[rim], axis=0), axis=1))]
        p.add(np.vstack([front[rim], rear[rim]]), [(k, m + k, m + (k + 1) % m, (k + 1) % m) for k in range(m)], mat, edge, np.c_[np.r_[run, run], np.repeat((0, thick), m)], True)


def let_go(p: Mesh, start: Callable[[np.ndarray, np.ndarray], np.ndarray], nu: int, nv: int, mat: str, tint: Tint | Callable[[int, int], Tint], *, onto: range | None = None, thick: float = 0.006, slack: float = 1.0, mm: float = 1.2, back: Tint | bool = False,
           edge: Tint | None = None, **how: float) -> np.ndarray:
    """drape.throw, put into the mesh by `draped`. Gives where it came to lie, on its own grid of nu by nv cells."""
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    q = np.asarray(start(u.ravel(), v.ravel()), float).reshape(nv + 1, nu + 1, 3)
    run = lambda line: np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))] * slack
    rest = np.stack(np.meshgrid(run(q[nv // 2]), run(q[:, nu // 2])), -1)
    x = fall(q, rest, np.zeros(u.shape, bool), onto=shapes(p, onto) if onto is not None else None, thick=thick * 0.8, **how)
    draped(p, x, rest, mat, tint, mm=mm, back=back, edge=edge, thick=thick)
    return x


def smoothed(outline: Sequence[tuple[float, float]], times: int = 2, keep: float = 0.25) -> np.ndarray:
    """A shut outline whose corners are cut off again and again (Chaikin). keep: how far from each corner."""
    q = np.asarray(outline, float)
    for _ in range(times):
        n = np.roll(q, -1, 0)
        q = np.stack([q + (n - q) * keep, n - (n - q) * keep], 1).reshape(-1, 2)
    return q


def yarn(p: Mesh, c: Sequence[float], r: float, tint: Tint, mat: str = "wool", turns: int = 12, seed: int = 0) -> None:
    """A ball of it, middle at c: the strands on top lie as they were wound."""
    rng = np.random.default_rng(seed)
    ball(p, c, r * 0.965, mat, dim(tint, 0.72), 14, 9)
    t = np.linspace(0, 2 * math.pi, 15)
    for i in range(turns):
        a = rng.normal(size=3)
        a /= np.linalg.norm(a)
        u = np.cross(a, (0.3, 0.5, 0.8))
        u /= np.linalg.norm(u)
        off = float(rng.uniform(-0.45, 0.45)) * r
        k = math.sqrt(r * r - off * off) * 0.985
        p.tube(np.asarray(c) + off * a + k * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * np.cross(a, u)), r * 0.062, mat, 3, dim(tint, float(rng.uniform(0.9, 1.12))), caps=False)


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


def lights_heap(a: Asset, rng: Rng, path: Sequence[Sequence[float]], every: float = 0.16, lit: tuple[float, float] = (0, 1), string: int = 40, dead: float = 0.12, floor: float | None = None) -> None:
    """A string of C9 as it comes out of the box: green cord, sockets every which way. lit: the stretch of it, 0 to 1, that burns. floor: what it lies on; then no bulb sinks into that either."""
    p = a.near
    green = srgb("#12301c", "plastic")
    q = cable(p, path, 0.0036, green, 5, 7, floor=floor)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    names = ("red", "blue", "green", "orange", "amber")
    for i in range(int(run[-1] / every)):
        s = (i + 0.5) * every
        c = np.array([np.interp(s, run, q[:, k]) for k in range(3)])
        t = float(rng.uniform(0, 2 * math.pi))
        way = np.array([math.cos(t), math.sin(t), float(rng.uniform(0.02, 0.5))])
        if floor is not None:  # the thick of the glass, 5 cm on, lies on the floor
            way[2] = max(way[2], (floor + 0.0165 - c[2]) / 0.05)
            c[2] = max(c[2], floor + 0.0115)
        way /= np.linalg.norm(way)
        with aimed(p, c, way):  # its socket: two lips that bite through the cord, a skirt with a rim
            p.lathe([(0.0055, -0.0065), (0.0095, -0.0045), (0.0095, 0.0045), (0.0112, 0.0065), (0.0122, 0.0275), (0.0135, 0.0295), (0.0108, 0.0315)], "plastic", 10, tint=green)
            p.poly([(0.0055 * math.cos(b), -0.0055 * math.sin(b), -0.0065) for b in np.arange(10) * math.pi / 5], "plastic", green)
        on = lit[0] <= s / run[-1] <= lit[1]
        a.bulb("c9", names[(i * 3 + i // 5) % 5], c + way * 0.03 + (0, 0, 0.004 if floor is None else 0), way, string=string if on else string + 1, dead=not on or bool(rng.random() < dead))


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
        p.poly(q, "paper", dark)
    level(p, -a, -b, a, b, z, "paper", dim(dark, 0.7))
    rim = np.array([(s * w / 2, q * d / 2, h) for s, q in ((-1, -1), (1, -1), (1, 1), (-1, 1))] + [(s * a, q * b, h) for s, q in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    p.add(rim, [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)], "paper", dim(tint, 1.1))  # the cut edge of the board
    for (x, y, yaw, wide, deep), ang in zip(((0, -d / 2, 0, w, d / 2), (w / 2, 0, 90, d, w / 2.2), (0, d / 2, 180, w, d / 2), (-w / 2, 0, -90, d, w / 2.2)), flaps, strict=True):
        with at(p, (x, y, h), yaw), at(p, pitch=-(180 - ang)):  # hinged at the rim, thrown outward
            p.poly([(-wide / 2, 0, 0), (wide / 2, 0, 0), (wide / 2, deep * 0.02 - deep, 0), (-wide / 2, deep * 0.02 - deep, 0)][::-1], "paper", tint)
            for q in ([(-wide / 2, 0), (-wide / 2, deep * 0.02 - deep)], [(-wide / 2, deep * 0.02 - deep), (wide / 2, deep * 0.02 - deep)], [(wide / 2, deep * 0.02 - deep), (wide / 2, 0)]):
                p.poly([(*q[0], 0), (*q[0], -0.003), (*q[1], -0.003), (*q[1], 0)], "paper", dim(tint, 1.1))
            p.poly([(-wide / 2, 0, -0.003), (wide / 2, 0, -0.003), (wide / 2, deep * 0.02 - deep, -0.003), (-wide / 2, deep * 0.02 - deep, -0.003)], "paper", dark)


def tape(p: Mesh, label: str = "", tint: str = "#1a1a1e", spine: str = "#ddd6c2", pen: str = "#1c2a5a") -> None:
    """A video cassette lying flat, its spine to the front, with what it says there."""
    p.box((-0.0935, 0, 0), (0.0935, 0.102, 0.025), "plastic", srgb(tint, "plastic"), skip="b")
    if label or spine:
        quad(p, -0.078, 0.004, 0.078, 0.021, "paper", ink(spine), -0.0006)
        if label:
            write(p, label, 0, 0.0075, 0.0105, ink(pen), -0.0012, 0.17, 0.06, middle=True)


def folded(p: Mesh, w: float, d: float, h: float, tint: Tint, mat: str = "wool", seed: int = 0) -> None:
    """Cloth laid together until it is h thick: two fat turns, the upper one not quite over the lower."""
    for i in range(2):
        s = 0.006 * math.sin(seed * 2.3 + i * 2)
        pad(p, (-w / 2 + s, -d / 2 + 0.006 * i, h * 0.49 * i), (w / 2 + s, d / 2 - 0.004 * i, h * (0.5 + 0.49 * i)), h * 0.24, mat, dim(tint, 0.92 + 0.12 * i), 0.004, 2, "b" if i == 0 else "", 0.003, seed + i, k=1)


def pencil(p: Mesh, x: float, y: float, yaw: float, hue: str, long: float = 0.15, z: float = 0.004) -> None:
    """Six flat sides, sharpened with a knife's scallops, a brass ring and what is left of the rubber."""
    with at(p, (x, y, z), yaw):
        a = np.arange(6) * math.pi / 3 + math.pi / 6
        ring = lambda q, r, turn=0.0: np.c_[np.full(6, q), r * np.cos(a + turn), r * np.sin(a + turn)]
        dye, wood = srgb(hue), srgb("#c8a070")
        h = long / 2
        skin = lambda r0, r1, mat, tint, smooth=False: p.add(np.vstack([r0, r1]), [(i, (i + 1) % 6, 6 + (i + 1) % 6, 6 + i) for i in range(6)], mat, tint, smooth=smooth)
        skin(ring(-h + 0.014, 0.0036), ring(h - 0.019, 0.0036), "paint", dye)
        skin(ring(h - 0.019, 0.0036), ring(h - 0.0045, 0.0011), "paint", wood, True)
        skin(ring(h - 0.0045, 0.0011), ring(h, 0.0002), "paint", srgb("#2a2a2c"), True)
        with at(p, (-h + 0.0145, 0, 0), roll=-90):
            p.lathe([(0.0037, 0), (0.0038, 0.002), (0.0035, 0.003), (0.0038, 0.004), (0.0038, 0.008), (0.0036, 0.0085)], "chrome", 10, tint=srgb("#b08a40", "chrome"))
            p.lathe([(0.0034, 0.0085), (0.0034, 0.0125), (0.0026, 0.0142), (0.0004, 0.0145)], "plastic", 10, tint=srgb("#b86a60", "plastic"))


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


def plugged(p: Mesh, lower: bool = True, hue: str = "#17171a", turn: int = -1) -> np.ndarray:
    """A plug in a socket of walls.outlet, in the frame of `on` at that socket's middle; its flex leaves downward (turn 1: up). Gives where, for `flex`."""
    z, t = -0.022 if lower else 0.022, srgb(hue, "plastic")
    p.bevel_box((-0.0125, -0.0105, z - 0.0125), (0.0125, -0.0062, z + 0.0125), 0.0018, "plastic", t)
    p.bevel_box((-0.0105, -0.029, z - 0.011), (0.0105, -0.0095, z + 0.011), 0.0042, "plastic", t)
    with aimed(p, (0, -0.0205, z + turn * 0.009), (0, -0.04, turn)):  # rings that let the flex bend
        p.lathe([(0.0058, 0), (0.0054, 0.004), (0.0042, 0.0044), (0.0042, 0.0062), (0.0049, 0.0066), (0.0047, 0.009), (0.0037, 0.0094), (0.0037, 0.0112), (0.0043, 0.0116), (0.004, 0.0145), (0.0026, 0.0155)], "plastic", 10, tint=t)
    return p.world((0, -0.021, z + turn * 0.023))


def flex(p: Mesh, points: Sequence[Sequence[float]], hue: str = "#17171a", r: float = 0.0026, sides: int = 6, fine: int = 6, floor: float = 0.0) -> None:
    """A flex through points given in the axes of the plan with their height over the floor, whatever frame is current; a point may be what `plugged` or Mesh.world gave. floor: what it lies on, over that floor."""
    m = np.linalg.inv(p.frames[-1])
    lift = p.frames[1][2, 3] if len(p.frames) > 1 else 0.0
    q = [np.asarray(c, float) + (0 if isinstance(c, np.ndarray) else (0, 0, lift)) for c in points]
    q = eased(p, [m[:3, :3] @ c + m[:3, 3] for c in q], fine, lift + floor + r + CLEAR)
    p.tube(q, r, "plastic", sides, srgb(hue, "plastic"), caps=False)
