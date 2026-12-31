"""The quiet man's night rooms: the passage and the back hall, their bedroom with its closet, the bath, and her music room, where he is tuning her piano as he does every Christmas Eve.
World axes of the plan, floor at 0. Every trace of him is squared to an edge; every trace of her lies as a hand left it. First come the tools of this file, then the piano, then the rooms."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path
from typing import ClassVar

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "gran"))
from bfit import grip
from bliving import answering, drum_shade, hung
from bplan import HOLES, X0, Y0, Y1
from bwalls import STEEL, STEEL_C, frame
from drape import fall
from forms import bend, loops, oblong, raise_, soft
from gbedroom import creases, cushion, ground, lying, swept
from gcloth import body, bulk, give, layer, mattress, outward, spot
from girl import pressed, slipper, wired
from kit import PLAIN, Asset, Mesh, Tint, srgb
from living import woven
from prints import framed, moulding
from small import LETTERS, pencil
from things import at, dim, disc, glow, grained, level, puff, quad, rounded
from walls import on

STEAM: list[list[float]] = []
WALNUT: Tint = (0.50, 0.40, 0.33, 0)
"""The piano's: French polish over figured veneer, gone brown."""
TEAK: Tint = (0.56, 0.47, 0.38, 0)
"""On `walnut`: what the two of them bought in 1978, oiled once a year."""
IVORY = srgb("#e6dcc0", "enamel")
EBONY: Tint = (0.055, 0.05, 0.05, 0)
FELT = srgb("#d8cfb4", "wool")
RED = srgb("#a3262a", "wool")
MAPLE: Tint = (0.62, 0.62, 0.60, 0)
"""On `oak`: the action's wood, never varnished."""
GOLD = srgb("#9c7c3c", "metal")
BRASS = srgb("#b08e48", "chrome")
LINEN: Tint = (0.94, 0.9, 0.83, 0)
PAGE: Tint = (0.98, 0.93, 0.80, 0)
INK, LEAD = srgb("#23211f", "paper"), srgb("#5c5a5c", "paper")


# --- Tools
class Heap:
    """Many small parts of one material, handed to the mesh all at once."""

    def __init__(self) -> None:
        self.v: list[np.ndarray] = []
        self.f: list[tuple[int, ...]] = []
        self.t: list[np.ndarray] = []
        self.n = 0

    def add(self, v: Sequence, faces: Sequence[Sequence[int]], tint: Tint | np.ndarray) -> None:
        q, t = np.asarray(v, float), np.asarray(tint, float)
        self.v.append(q)
        self.f += [tuple(i + self.n for i in f) for f in faces]
        self.t.append(np.tile(t, (len(q), 1)) if t.ndim == 1 else t)
        self.n += len(q)

    SIDES: ClassVar[dict[str, tuple[int, ...]]] = {"l": (0, 1, 3, 2), "r": (4, 6, 7, 5), "f": (0, 4, 5, 1), "k": (2, 3, 7, 6), "b": (0, 2, 6, 4), "t": (1, 5, 7, 3)}

    def box(self, lo: Sequence[float], hi: Sequence[float], tint: Tint, sides: str = "lrfkbt", move: Callable[[np.ndarray], np.ndarray] | None = None) -> None:
        v = np.array([(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        self.add(move(v) if move else v, [self.SIDES[s] for s in sides], tint)

    def prism(self, outline: Sequence[tuple[float, float]], x0: float, x1: float, tint: Tint | np.ndarray, sides: Sequence[int] | None = None, caps: str = "lr", move: Callable[[np.ndarray], np.ndarray] | None = None) -> None:
        """An outline (y, z), counterclockwise with y to the right, drawn along x. sides: which of its edges are made; tint: one, or one for each corner of the outline."""
        o, n = np.asarray(outline, float), len(outline)
        v = np.vstack([np.c_[np.full(n, x), o] for x in (x0, x1)])
        f = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in (range(n) if sides is None else sides)]
        f += [tuple(range(n))[::-1]] * ("l" in caps) + [tuple(range(n, 2 * n))] * ("r" in caps)
        t = np.asarray(tint, float)
        self.add(move(v) if move else v, f, np.vstack([t, t]) if t.ndim == 2 else tint)

    def into(self, p: Mesh, mat: str, smooth: bool = False) -> None:
        if self.f:
            p.add(np.vstack(self.v), self.f, mat, np.vstack(self.t), smooth=smooth)


def inset(o: np.ndarray, q: float) -> np.ndarray:
    """A counterclockwise outline drawn in by q."""
    way = np.roll(o, -1, 0) - o
    out = np.c_[way[:, 1], -way[:, 0]] / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    mitre = out + np.roll(out, 1, 0)
    mitre /= np.maximum((mitre * out).sum(1, keepdims=True), 0.35)
    return o - mitre * q


def cheek(p: Mesh, outline: Sequence[tuple[float, float]], x0: float, x1: float, r: float, mat: str, tint: Tint) -> None:
    """A board standing in the plane of y and z, cut to an outline, its edges rounded."""
    o, n = np.asarray(outline, float), len(outline)
    rows = [np.c_[np.full(n, x), inset(o, q)] for x, q in ((x0, r), (x0 + 0.3 * r, 0.3 * r), (x0 + r, 0), (x1 - r, 0), (x1 - 0.3 * r, 0.3 * r), (x1, r))]
    p.add(np.vstack(rows), [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(5) for i in range(n)], mat, tint, smooth=True)
    p.poly(rows[0][::-1], mat, tint)
    p.poly(rows[-1], mat, tint)


Place = Callable[[np.ndarray, np.ndarray], np.ndarray]


class Pen:
    """Strokes on a sheet that may be curved: place(x, z) gives its points, the outside toward the reader."""

    def __init__(self, place: Place) -> None:
        self.place = place
        self.v: list[np.ndarray] = []

    def line(self, points: Sequence[Sequence[float]], w: float) -> None:
        for a, b in pairwise(np.asarray(points, float)):
            d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
            n = np.array([-d[1], d[0]]) * w / 2
            q = np.array([a - n, b - n, b + n, a + n])
            self.v.append(self.place(q[:, 0], q[:, 1]))

    def quad(self, points: Sequence[Sequence[float]]) -> None:
        q = np.asarray(points, float)
        self.v.append(self.place(q[:, 0], q[:, 1]))

    def word(self, text: str, x: float, z: float, tall: float, w: float | None = None, lean: float = 0.12, seed: int = 0) -> float:
        """Capitals and figures by hand."""
        rng, k = np.random.default_rng(seed), tall / 6
        for ch in text.upper():
            dz = rng.uniform(-0.04, 0.04) * tall
            x -= 1.0 * k * (ch in "I'.!1")
            for q in LETTERS.get(ch, ()):
                self.line([(x + (a + b * lean) * k, z + b * k + dz) for a, b in q], w or tall * 0.1)
            x += 5.6 * k * (0.75 if ch in "I' .!1" else 1)
        return x

    def into(self, p: Mesh, tint: Tint, mat: str = "paper") -> None:
        if self.v:
            p.add(np.vstack(self.v), [range(4 * i, 4 * i + 4) for i in range(len(self.v))], mat, tint)


def upright(y: float = 0.0) -> Place:
    return lambda x, z: np.c_[x, np.full(len(x), y), z]


def lying_flat(z: float = 0.0) -> Place:
    """x to the right, the sheet's own z away from the viewer."""
    return lambda x, q: np.c_[x, q, np.full(len(x), z)]


@contextmanager
def cloth(p: Mesh) -> Iterator[None]:
    """Weaves of what is made within come out as fine as cloth is."""
    first = len(p.faces)
    yield
    woven(p, first)


def tumbler(p: Mesh, r: float, h: float, full: float = 0.0, sides: int = 16) -> None:
    """A plain glass on z 0; full: how high there is water in it."""
    p.clear([(r * 0.86, 0.0), (r, h), (r * 0.955, h), (r * 0.83, 0.008), (0.0005, 0.007)], sides)
    glass = srgb("#a9bcc4", "glaze")
    p.lathe([(r * 0.985, h - 0.0012), (r * 1.003, h - 0.0002), (r * 0.995, h + 0.001), (r * 0.955, h - 0.0006)], "glaze", sides, tint=glass)
    p.lathe([(r * 0.70, 0.0), (r * 0.87, 0.0004), (r * 0.878, 0.004)], "glaze", sides, tint=dim(glass, 0.8))
    if full:
        k = r * (0.84 + 0.14 * full / h) * 0.955
        p.clear([(k, full), (0.0005, full - 0.0006)], sides)
        p.lathe([(k * 1.004, full - 0.0008), (k * 0.985, full + 0.0004), (k * 0.95, full - 0.0004)], "glaze", sides, tint=glass)


# --- The piano. Its own axes: x 0 its middle, the wall at y 0, its front toward -y, 1.50 wide, 1.32 high, 0.63 deep.
PIANO = (-3.25, 3.05)
HALF, INNER, TOP = 0.75, 0.715, 1.30
BACK, FACE, LIDS = -0.022, -0.385, -0.20
"""Its back; the front edges of its sides over the keys; the lid's hinge."""
KEYS, WHITE, KEY, FRONT, TAIL = -0.611, 0.0235, 0.735, -0.598, -0.445
"""Where the lowest key begins; how wide a white one is; how high they lie; their front, and where the fall covers them."""
PLATE, WIRE, STRIKE = -0.150, -0.172, 1.097
"""The iron frame, the strings before it, the line where the hammers meet them."""
AT = 64
"""The note he is at, counted from the lowest: it has the lever on its pin, and its key stays down."""
SECTIONS = ((1, 28), (29, 52), (53, 70), (71, 88))
BREAKS = tuple(KEYS + 52 * WHITE * n / 88 for n in (28, 52, 70))


def note_x(n: int) -> float:
    """The middle of a note's hammer and strings: they draw together a little to leave room for the frame's bars."""
    pitch = 52 * WHITE / 88
    a, b = next(s for s in SECTIONS if s[0] <= n <= s[1])
    x0, x1 = KEYS + (a - 1) * pitch, KEYS + b * pitch
    g0, g1 = 0.004 if a == 1 else 0.011, 0.004 if b == 88 else 0.011
    return x0 + g0 + (x1 - x0 - g0 - g1) * (n - a + 0.5) / (b - a + 1)


def tip(v: np.ndarray, y: float, z: float, degrees: float) -> np.ndarray:
    """Turns points about a line along x."""
    a = math.radians(degrees)
    q = v.copy()
    q[:, 1] = y + (v[:, 1] - y) * math.cos(a) - (v[:, 2] - z) * math.sin(a)
    q[:, 2] = z + (v[:, 1] - y) * math.sin(a) + (v[:, 2] - z) * math.cos(a)
    return q


def keyboard(p: Mesh) -> None:
    """Fifty-two of ivory in two pieces each, a hairline between head and tail; thirty-six of ebony. Yellower where they were played least, two heads replaced."""
    rng = np.random.default_rng(1952)
    white, wood, black, lines = Heap(), Heap(), Heap(), Heap()
    off = {1: -0.0028, 3: 0.0028, 6: -0.0038, 8: 0.0, 10: 0.0038}
    count, edges = 0, {}
    rows = []
    for note in range(1, 89):
        pc = (note + 20) % 12
        if pc in off:
            c = KEYS + count * WHITE + off[pc]
            rows.append((note, None, c))
            edges[count] = c
        else:
            rows.append((note, count, 0.0))
            count += 1
    for note, i, c in rows:
        down = note == AT
        press = lambda v, down=down, d=float(rng.normal(0, 0.00025)): tip(v, -0.22, KEY, 1.55) if down else v + (0, 0, d)  # noqa: B008
        if i is None:
            t = dim(EBONY, rng.uniform(0.85, 1.25))
            w, u = 0.0058, 0.0044
            lo, hi, b, m = KEY - 0.004, KEY + 0.0118, FRONT + 0.0555, TAIL
            v = [(c - w, b, lo), (c + w, b, lo), (c + w, m, lo), (c - w, m, lo), (c - u, b + 0.0045, hi - 0.0025), (c + u, b + 0.0045, hi - 0.0025), (c + u, b + 0.0085, hi), (c - u, b + 0.0085, hi), (c + u, m, hi), (c - u, m, hi)]
            worn = np.array([dim(t, 1)] * 4 + [dim(t, 1.9)] * 4 + [dim(t, 1.1)] * 2)  # fingers have greyed them in front
            black.add(press(np.array(v)), [(0, 1, 5, 4), (4, 5, 6, 7), (7, 6, 8, 9), (1, 2, 8, 6, 5), (3, 0, 4, 7, 9)], worn)
            continue
        x0, x1 = KEYS + i * WHITE + 0.0005, KEYS + (i + 1) * WHITE - 0.0005
        a = max(x0, edges[i] + 0.0068) if i in edges else x0
        b = min(x1, edges[i + 1] - 0.0068) if i + 1 in edges else x1
        far = abs(note - 46) / 44
        t = np.array([IVORY[0] * (1 - 0.04 * far), IVORY[1] * (1 - 0.08 * far), IVORY[2] * (1 - 0.20 * far), 0]) * rng.uniform(0.96, 1.0)
        head = np.array(srgb("#ece6d6", "enamel")) if note in (32, 59) else t * (0.985, 0.98, 0.955, 1) * (1 - 0.05 * math.exp(-(((note - 45) / 13) ** 2)))
        mid, z, lip = FRONT + 0.0505, KEY, 0.0022
        g = 0.0022
        white.add(press(np.array([(x0 + g, FRONT, z), (x1 - g, FRONT, z), (x1, FRONT + g, z), (x1, mid, z), (x0, mid, z), (x0, FRONT + g, z)])), [range(6)], np.vstack([np.tile(head, (3, 1)) * (0.97, 0.96, 0.94, 1), np.tile(head, (3, 1))]))
        white.add(press(np.array([(a, mid, z), (b, mid, z), (b, TAIL, z), (a, TAIL, z)])), [range(4)], t)
        lines.add(press(np.array([(a, mid - 0.00022, z + 0.00006), (b, mid - 0.00022, z + 0.00006), (b, mid + 0.00022, z + 0.00006), (a, mid + 0.00022, z + 0.00006)])), [range(4)], srgb("#7a6a4c", "paper"))
        o = [(x0, FRONT + g), (x0 + g, FRONT), (x1 - g, FRONT), (x1, FRONT + g)]
        white.add(press(np.array([(x, y, q) for q in (z - lip, z) for x, y in o])), [(k, k + 1, 5 + k, 4 + k) for k in range(3)], head * (0.93, 0.92, 0.9, 1))
        white.add(press(np.array([(x0 + 0.0006, FRONT + 0.0016, z - 0.024), (x1 - 0.0006, FRONT + 0.0016, z - 0.024), (x1 - 0.0006, FRONT + 0.0016, z - lip), (x0 + 0.0006, FRONT + 0.0016, z - lip)])), [range(4)], t * (0.9, 0.88, 0.82, 1))
        for x, s in ((x0, 1), (x1, -1)):  # their sides, of pine: seen where a neighbour lies lower
            v = [(x, FRONT + g, z - 0.024), (x, mid, z - 0.024), (x, mid, z), (x, FRONT + g, z)]
            wood.add(press(np.array(v)), [(3, 2, 1, 0) if s > 0 else (0, 1, 2, 3)], MAPLE)
        for x, s in ((a, 1), (b, -1)):
            v = [(x, mid, z - 0.024), (x, TAIL, z - 0.024), (x, TAIL, z), (x, mid, z)]
            wood.add(press(np.array(v)), [(3, 2, 1, 0) if s > 0 else (0, 1, 2, 3)], MAPLE)
    white.into(p, "enamel")
    wood.into(p, "oak")
    lines.into(p, "paper")
    black.into(p, "plastic")
    e = KEYS + 52 * WHITE
    p.poly([(KEYS, FRONT + 0.004, KEY - 0.03), (e, FRONT + 0.004, KEY - 0.03), (e, TAIL, KEY - 0.03), (KEYS, TAIL, KEY - 0.03)], "wool", dim(RED, 0.4))  # the bushings' cloth, dark between them


def strung(p: Mesh) -> None:
    """The iron frame, bronzed; two hundred and twenty-six strings, each on its pin, the bass wound with copper and crossing over the rest."""
    rng = np.random.default_rng(7)
    iron, side = GOLD, dim(GOLD, 0.7)
    quad(p, -INNER, 1.172, INNER, TOP, "metal", iron, PLATE)
    quad(p, -INNER, 0.76, INNER, 1.172, "oak", (0.52, 0.5, 0.42, 0), PLATE + 0.045)  # the soundboard, spruce
    p.poly([(-INNER, PLATE, 1.172), (INNER, PLATE, 1.172), (INNER, PLATE + 0.045, 1.172), (-INNER, PLATE + 0.045, 1.172)][::-1], "metal", side)
    p.bevel_box((-INNER, PLATE - 0.004, TOP - 0.016), (INNER, PLATE + 0.01, TOP - 0.004), 0.003, "metal", iron)
    for x in (*BREAKS, -0.655, 0.655):  # its bars, and the bolts that hold it to the back
        q = [(-0.0085, PLATE), (-0.0052, PLATE - 0.02), (0.0052, PLATE - 0.02), (0.0085, PLATE)]
        p.add(np.array([(x + u, y, z) for z in (0.76, TOP - 0.016) for u, y in q]), [(i, i + 1, 5 + i, 4 + i) for i in range(3)], "metal", iron, smooth=True)
    for x in (-0.68, -0.43, -0.09, 0.24, 0.51, 0.68):
        with at(p, (x, PLATE, 1.277), pitch=90):
            p.lathe([(0.011, 0), (0.0105, 0.003), (0.0075, 0.0055), (0.0005, 0.0062)], "metal", 10, tint=dim(iron, 1.15))
    for (a, b), k in zip(SECTIONS, range(4), strict=True):  # the bar that presses the strings down, one to a section, its screws
        x0, x1 = note_x(a) - 0.006, note_x(b) + 0.006
        soft(p, (x0, WIRE - 0.0085, 1.174), (x1, PLATE, 1.187), 0.004, "chrome", srgb("#a49c88", "chrome"), "k")
        for x in np.linspace(x0 + 0.02, x1 - 0.02, 5 - (k > 1)):
            with at(p, (x, WIRE - 0.0085, 1.1805), pitch=90):
                p.lathe([(0.0042, 0), (0.0034, 0.0022), (0.0005, 0.003)], "metal", 7, tint=STEEL)
    pins, ends, steel, copper = Heap(), Heap(), Heap(), Heap()
    n = 5
    t = np.arange(n) / n * 2 * math.pi + 0.3
    for note in range(1, 89):
        x, many = note_x(note), 1 if note <= 10 else 2 if note <= 28 else 3
        low = note <= 28
        slant = 0.42 if low else -0.10 + 0.0011 * (note - 29)
        for j in range(many):
            s = x + (j - (many - 1) / 2) * (0.0046 if low else 0.0027)
            y = WIRE - (0.007 if low else 0)
            line = lambda z, s=s, slant=slant: s + (STRIKE - z) * slant
            px, pz = x + (j - (many - 1) / 2) * 0.0046 - (1.21 - STRIKE) * slant + 0.0033, 1.2055 + 0.0235 * j + (0.012 if many == 1 and note % 2 else 0) + rng.normal(0, 0.0004)
            blue = dim((0.30, 0.31, 0.35, 0), rng.uniform(0.85, 1.15))
            ring = [np.c_[px + r * np.cos(t), np.full(n, q), pz + r * np.sin(t)] for r, q in ((0.0044, PLATE - 0.004), (0.0043, PLATE - 0.0115), (0.0031, PLATE - 0.0125), (0.0029, PLATE - 0.029))]
            pins.add(np.vstack(ring[:2] + ring[2:]), [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i) for k in (0, 2) for i in range(n)], np.repeat([(0.62, 0.62, 0.62, 0), (0.5, 0.5, 0.5, 0), blue, dim(blue, 1.2)], n, 0))
            ends.add(ring[3], [range(n)], dim(blue, 1.5))
            w = 0.0006 if not low else 0.0007
            a, b = np.array([px - 0.0043, PLATE - 0.008, pz]), np.array([line(1.186), y - 0.002, 1.186])
            steel.add([b - (w, 0, 0), b + (w, 0, 0), a + (w, 0, 0), a - (w, 0, 0)], [range(4)], (0.66, 0.66, 0.64, 0))
            if low:  # bare for a finger's breadth, then wound
                r = 0.0024 - 0.0012 * note / 28
                steel.add([(line(1.15) - w, y, 1.15), (line(1.15) + w, y, 1.15), (line(1.176) + w, y, 1.176), (line(1.176) - w, y, 1.176)], [range(4)], (0.66, 0.66, 0.64, 0))
                v = [(line(z) + u * r, y - q * r, z) for z in (0.78, 1.152) for u, q in ((-1, 0), (-0.5, 0.87), (0.5, 0.87), (1, 0))]
                copper.add(v, [(i, i + 1, 5 + i, 4 + i) for i in range(3)], dim(srgb("#a5673a", "metal"), rng.uniform(0.85, 1.1)))
            else:
                steel.add([(line(0.78) - w, y, 0.78), (line(0.78) + w, y, 0.78), (line(1.176) + w, y, 1.176), (line(1.176) - w, y, 1.176)], [range(4)], (0.62, 0.62, 0.61, 0))
    pins.into(p, "chrome", True)
    ends.into(p, "metal")
    steel.into(p, "chrome")
    copper.into(p, "metal", True)


def action(p: Mesh) -> None:
    """Eighty-eight hammers at rest on their rail and what moves them: wippens, checks on their wires, white tapes with red tips, dampers against the strings. One hammer has come forward and is caught half way."""
    rng = np.random.default_rng(12)
    wood, felt, wires, tape, leather, keys = Heap(), Heap(), Heap(), Heap(), Heap(), Heap()
    pivot = (-0.262, 0.925)
    for n in range(1, 89):
        x, big = note_x(n), 1.12 - 0.42 * (n - 1) / 87
        up = n == AT
        swing = lambda v, d=-11.5 if up else float(rng.normal(0, 0.12)): tip(v, *pivot, d)  # noqa: B008
        lift = 0.007 if up else 0.0
        tone = dim(MAPLE, rng.uniform(0.86, 1.0))
        shank = WIRE - 0.103
        tall = 0.0062 * big
        wood.box((x - 0.0024, shank - 0.0024, 0.94), (x + 0.0024, shank + 0.0024, STRIKE), tone, "lrf", swing)
        wood.box((x - 0.0042, shank - 0.011, STRIKE - tall), (x + 0.0042, shank + 0.03, STRIKE + tall), tone, "lrft", swing)
        s, w = big, 0.0047 if n < 60 else 0.0042
        o = [(0.012, -0.0068), (0.026, -0.0128), (0.041, -0.0112), (0.0535, -0.0042), (0.0535, 0.0042), (0.041, 0.0112), (0.026, 0.0128), (0.012, 0.0068)]
        dye = np.array([dim(RED, 0.8), FELT, FELT, dim(FELT, 0.72), dim(FELT, 0.72), FELT, FELT, dim(RED, 0.8)]) * np.array([*([rng.uniform(0.92, 1.03)] * 3), 1])
        felt.prism([(shank + 0.0535 + (a - 0.0535) * (0.6 + 0.4 * s), STRIKE + b * s) for a, b in o], x - w, x + w, dye, (3, 4, 5, 6), "lr", swing)
        # Butt and catcher, turning about one pin
        wood.box((x - 0.0042, -0.279, 0.905), (x + 0.0042, -0.252, 0.948), tone, "ft", swing)
        wood.box((x - 0.0022, -0.322, 0.922), (x + 0.0022, -0.279, 0.928), tone, "ft", swing)
        leather.box((x - 0.0046, -0.331, 0.914), (x + 0.0046, -0.321, 0.937), dim(srgb("#b48a58", "wool"), rng.uniform(0.85, 1.1)), "ft", swing)
        # Below: the wippen, and on a wire of its own the check that catches what comes back
        wood.box((x - 0.0042, -0.36, 0.818 + lift), (x + 0.0042, -0.215, 0.832 + lift), dim(tone, 0.95), "ft")
        wires.add([(x - 0.0008, -0.352, 0.832 + lift), (x + 0.0008, -0.352, 0.832 + lift), (x + 0.0008, -0.346, 0.915 + lift), (x - 0.0008, -0.346, 0.915 + lift)], [range(4)], (0.55, 0.55, 0.55, 0))
        wood.box((x - 0.0046, -0.3525, 0.91 + lift), (x + 0.0046, -0.3465, 0.934 + lift), tone, "ft")
        felt.box((x - 0.0046, -0.3465, 0.91 + lift), (x + 0.0046, -0.3415, 0.934 + lift), srgb("#4c6a4c", "wool"), "t")
        u = x + 0.0012
        path = [(-0.335, 0.925), (-0.3375, 0.89), (-0.336, 0.862 + lift), (-0.341, 0.845 + lift)]
        tape.add([(u + s * 0.0024, y, z) for y, z in path for s in (-1, 1)], [(2 * k + 2, 2 * k + 3, 2 * k + 1, 2 * k) for k in range(3)], np.repeat([(0.94, 0.9, 0.8, 0), (0.9, 0.86, 0.76, 0), (0.88, 0.8, 0.7, 0), dim(srgb("#a3262a", "cloth_plain"), 1)], 2, 0))
        keys.box((KEYS + (n - 1) * 52 * WHITE / 88 + 0.001, TAIL + 0.03, 0.74), (KEYS + n * 52 * WHITE / 88 - 0.001, -0.2, 0.757 + lift), dim(MAPLE, rng.uniform(0.82, 0.95)), "t")
        if n <= 66:
            d = WIRE - (0.0085 if n <= 28 else 0.0015) - (0.006 if up else 0)
            felt.box((x - 0.0046, d - 0.006, 1.028), (x + 0.0046, d, 1.068), dim(FELT, 1.05), "lrt" if up else "t")
            wood.box((x - 0.0046, d - 0.013, 1.03), (x + 0.0046, d - 0.006, 1.066), tone, "ft")
            wires.add([(x - 0.0008, d - 0.02, 0.9), (x + 0.0008, d - 0.02, 0.9), (x + 0.0008, d - 0.013, 1.045), (x - 0.0008, d - 0.013, 1.045)], [range(4)], (0.5, 0.5, 0.5, 0))
    wood.into(p, "oak")
    keys.into(p, "oak")
    felt.into(p, "wool", False)
    leather.into(p, "wool")
    tape.into(p, "cloth_plain")
    wires.into(p, "metal")
    x0, x1 = KEYS - 0.012, KEYS + 52 * WHITE + 0.012
    rail = dim(MAPLE, 0.8)
    p.bevel_box((x0, -0.252, 0.872), (x1, -0.214, 0.938), 0.003, "oak", rail)  # what the butts are screwed to
    p.bevel_box((x0, -0.3, 1.028), (x1, -0.2835, 1.056), 0.003, "oak", rail)  # what the shanks rest on, a strip of felt behind it
    p.box((x0, -0.2835, 1.031), (x1, -0.2795, 1.054), "wool", srgb("#4c6a4c", "wool"), skip="fb")
    p.bevel_box((x0, -0.318, 0.858), (x1, -0.3, 0.882), 0.003, "oak", rail)  # let-off
    for x in (KEYS - 0.03, *BREAKS, -KEYS + 0.03):  # standards of iron, held at the top by a round nut one turns by hand
        p.tube(bend([(x, -0.33, 0.745), (x, -0.305, 0.84), (x, -0.232, 0.93), (x, -0.215, 1.03), (x, -0.206, 1.125)], 2), [0.0062] * 9, "metal", 6, srgb("#4a443a", "metal"))
        p.tube([(x, -0.215, 1.045), (x, -0.292, 1.043)], 0.004, "metal", 6, srgb("#4a443a", "metal"))
        with at(p, (x, -0.196, 1.127), pitch=90):
            p.lathe([(0.004, -0.045), (0.004, 0.01), (0.0125, 0.0105), (0.0135, 0.013), (0.0135, 0.0195), (0.0115, 0.0225), (0.0005, 0.0235)], "chrome", 14, tint=BRASS)


def muting(a: Asset) -> None:
    """What he has put in: the red strip woven through the middle strings, so that of every three one alone sounds; wedges of rubber beside the note he is at; the lever on its pin."""
    p, since = a.near, len(a.near.verts)
    path = []
    for n in range(30, 53):
        x = note_x(n)
        path += [(x - 0.0068, WIRE + 0.007, 1.147), (x - 0.003, WIRE - 0.0035, 1.147), (x + 0.003, WIRE - 0.0035, 1.147)]
    x = path[-1][0]
    path += [(x + 0.0045, WIRE - 0.010, 1.147), (x + 0.010, WIRE - 0.030, 1.147), (x + 0.022, WIRE - 0.052, 1.1468), (x + 0.040, WIRE - 0.062, 1.1466), (x + 0.060, WIRE - 0.056, 1.1467), (x + 0.074, WIRE - 0.040, 1.147), (x + 0.080, WIRE - 0.024, 1.1472)]
    q = np.array(path)
    k = len(q)
    wide = np.tile([0, 0, 0.0060], (k, 1))
    d = np.gradient(q, axis=0)
    out = np.cross(d, wide)
    out = out / np.linalg.norm(out, axis=1, keepdims=True) * 0.0011
    ring = [q - wide + out, q + wide + out, q + wide - out, q - wide - out]
    p.add(np.vstack(ring), [((j * k + i), (j * k + i + 1), ((j + 1) % 4 * k + i + 1), ((j + 1) % 4 * k + i)) for j in range(4) for i in range(k - 1)], "wool", RED)
    p.poly([r[-1] for r in ring], "wool", dim(RED, 0.8))
    answering(a, "felt", since, "goes", "away", 0.0002)
    x, since = note_x(AT), len(p.verts)
    grey = srgb("#5b5a5e", "rubber")
    for s, lean, z in ((-1, 6, 1.146), (1, -9, 1.143)):
        with at(p, (x + s * 0.0068, WIRE + 0.004, z), lean, pitch=-14):  # thin where it goes between, a thumb's breadth where one holds it
            v = [(a * w, y, h * t) for y, w, t in ((0.0, 0.0012, 0.006), (-0.05, 0.0058, 0.0075)) for a, h in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            p.add(np.array(v), [(1, 5, 4, 0), (2, 6, 5, 1), (3, 7, 6, 2), (0, 4, 7, 3), (5, 6, 7, 4)], "plastic", grey if s < 0 else srgb("#6d3a34", "plastic"))
    answering(a, "wedges", since, "goes", "away", 0.0002)
    since = len(p.verts)
    slant = -0.10 + 0.0011 * (AT - 29)
    px, pz = x - (1.21 - STRIKE) * slant + 0.0033, 1.2055 + 0.0235
    with at(p, (px, PLATE - 0.013, pz), pitch=90):  # a star-shaped socket over the pin, a head, and at a right angle the handle
        p.lathe([(0.0062, 0.0175), (0.0072, 0.0185), (0.0072, 0.026), (0.0098, 0.03), (0.0098, 0.056), (0.0112, 0.059), (0.0112, 0.071), (0.009, 0.0755), (0.0005, 0.077)], "chrome", 16, tint=STEEL_C)
    answering(a, "lever", since, "goes", "away", 0.0003)
    since = len(p.verts)
    with at(p, (px, PLATE - 0.0785, pz), roll=11), at(p, pitch=5):
        p.lathe([(0.0062, 0.017), (0.0062, 0.055), (0.0085, 0.058), (0.0095, 0.066), (0.0085, 0.07)], "chrome", 14, tint=STEEL_C)
        p.lathe(rounded([(0.0088, 0.07), (0.0108, 0.09), (0.0112, 0.13), (0.0135, 0.18), (0.0162, 0.225), (0.0145, 0.25), (0.008, 0.2595), (0.0005, 0.261)], 2), "walnut", 16, tint=(0.46, 0.30, 0.23, 0))
    answering(a, "lever_handle", since, "goes", "away", 0.0003)


def key_up(a: Asset) -> None:
    """The key that stays down is up again once somebody has gone on tuning: a head and a tail of ivory over the sunken one, and a front of its own, each in a box of its own between its neighbours."""
    p, i = a.near, sum((n + 20) % 12 not in (1, 3, 6, 8, 10) for n in range(1, AT))
    x0, x1, mid, z = KEYS + i * WHITE + 0.0005, KEYS + (i + 1) * WHITE - 0.0005, FRONT + 0.0505, KEY
    left, right = (AT + 19) % 12 in (1, 3, 6, 8, 10), (AT + 21) % 12 in (1, 3, 6, 8, 10)  # whether a black one stands on that side
    off = {1: -0.0028, 3: 0.0028, 6: -0.0038, 8: 0.0, 10: 0.0038}
    b0 = KEYS + i * WHITE + off[(AT + 19) % 12] + 0.0068 if left else x0
    b1 = KEYS + (i + 1) * WHITE + off[(AT + 21) % 12] - 0.0068 if right else x1
    t, g, k, back = dim(IVORY, 0.97), 0.0022, 0.0040, TAIL - 0.001
    since = len(p.verts)
    head = [(x0, FRONT + g), (x0 + g, FRONT), (x1 - g, FRONT), (x1, FRONT + g), (x1, mid), (x0, mid)]
    p.add(np.array([(x, y, q) for q in (z - k, z - 0.0004, z) for x, y in head]), [(0, 5, 4, 3, 2, 1), *((j * 6 + e, j * 6 + (e + 1) % 6, j * 6 + 6 + (e + 1) % 6, j * 6 + 6 + e) for j in (0, 1) for e in range(6)), tuple(range(12, 18))], "enamel", t)
    answering(a, "key_head", since, "comes", "away", 0.0002)
    since = len(p.verts)
    p.add(np.array([(x, y, q) for q in (z - k, z) for x, y in ((b0, mid + 0.0003), (b1, mid + 0.0003), (b1, back), (b0, back))]), [(0, 3, 2, 1), (4, 5, 6, 7), (3, 0, 4, 7), (1, 2, 6, 5)], "enamel", dim(IVORY, 0.95))
    answering(a, "key_tail", since, "comes", "away", 0.0001)
    since = len(p.verts)
    y = FRONT - 0.0009
    p.poly([(x0 + g, y, z - 0.0205), (x1 - g, y, z - 0.0205), (x1 - g, y, z - k), (x0 + g, y, z - k)], "enamel", dim(IVORY, 0.86))
    answering(a, "key_front", since, "comes", "away", 0.0002)
    # What was in the strings lies on the lid, squared to his roll: the strip wound up, the lever
    since = len(p.verts)
    with at(p, (0.205, -0.118, TOP + 0.0395)):
        q = np.linspace(0, 9.5 * math.pi, 90)
        w = np.c_[(0.006 + 0.00062 * q) * np.cos(q), (0.006 + 0.00062 * q) * np.sin(q), 0 * q]
        n = len(w)
        o = w * (1 + 0.0016 / np.linalg.norm(w, axis=1, keepdims=True))
        v = np.vstack([w, o, o + (0, 0, 0.017), w + (0, 0, 0.017)])
        p.add(v, [(j * n + e, (j + 1) % 4 * n + e, (j + 1) % 4 * n + e + 1, j * n + e + 1)[::-1] for j in range(4) for e in range(n - 1)], "wool", RED, smooth=False)
    answering(a, "felt_wound", since, "comes", "away", 0.0002)


def case(p: Mesh) -> None:
    """Sides with their arms, the bed under the keys, legs on castors in glass cups, the lower panel, three pedals, the lid folded back on itself."""
    first = len(p.faces)
    side = [(-0.375, 0.05), (BACK, 0.05), (BACK, TOP), (FACE + 0.004, TOP), (FACE, TOP - 0.004), (FACE, 0.945), (FACE - 0.003, 0.90), (FACE - 0.014, 0.862), (FACE - 0.035, 0.832), (FACE - 0.066, 0.811), (FACE - 0.10, 0.8035), (-0.55, 0.803), (-0.597, 0.8025), (-0.614, 0.797), (-0.6255, 0.785), (-0.63, 0.768), (-0.63, 0.64), (-0.625, 0.618), (-0.612, 0.606), (-0.595, 0.602), (-0.383, 0.60), (-0.375, 0.592)]
    for x0, x1 in ((-HALF, -INNER), (INNER, HALF)):
        cheek(p, side, x0, x1, 0.004, "walnut", WALNUT)
    p.box((-INNER, BACK - 0.02, 0.06), (INNER, BACK, TOP), "oak", dim(PLAIN, 0.5), skip="btlr")
    p.bevel_box((-INNER, -0.612, 0.602), (INNER, -0.36, 0.646), 0.004, "walnut", dim(WALNUT, 0.9))
    swept(p, [(-0.6235, 0.646), (-0.6245, 0.70), (-0.6225, 0.7065), (-0.617, 0.71), (-0.6085, 0.7095), (-0.6045, 0.706), (-0.6045, 0.648)], -INNER, INNER, "walnut", WALNUT, False)  # the slip before the keys
    for s in (-1, 1):  # blocks at both ends of the keyboard
        a, b = sorted((s * (INNER - 0.0005), s * 0.6125))
        soft(p, (a, -0.602, 0.646), (b, TAIL + 0.02, 0.772), 0.007, "walnut", dim(WALNUT, 1.05), "bk")
        # Leg and toe: a square column drawn in at its ends, a block that runs back to the case, a brass wheel in a cup
        c = s * 0.708
        o = lambda h, z, c=c: raise_(oblong(c - h, -0.585 - h, c + h, -0.585 + h, min(h * 0.35, 0.008), 2), z)
        loops(p, [o(0.031, 0.158), o(0.031, 0.17), o(0.024, 0.178), o(0.0215, 0.20), o(0.026, 0.40), o(0.0325, 0.545), o(0.03, 0.562), o(0.036, 0.572), o(0.036, 0.602)], "walnut", WALNUT)
        soft(p, (c - 0.040, -0.634, 0.056), (c + 0.040, -0.36, 0.158), 0.012, "walnut", WALNUT, "k")
        for y in (-0.585, -0.10):
            x = c if y < -0.3 else s * 0.70
            with at(p, (x, y, 0)):  # the cup, of pressed glass, to save the floor
                p.lathe([(0.030, 0), (0.037, 0.004), (0.036, 0.013), (0.031, 0.0135), (0.024, 0.006)], "glaze", 12, tint=srgb("#6d7c78", "glaze"))
                p.tube([(-0.007, 0, 0.0245), (0.007, 0, 0.0245)], 0.0185, "chrome", 14, dim(BRASS, 0.75))
                p.lathe([(0.013, 0.043), (0.021, 0.047), (0.021, 0.0565)], "chrome", 12, tint=dim(BRASS, 0.8))
    # Below the keys: a rail for the feet to scuff, a panel in a frame
    p.box((-INNER, -0.372, 0.056), (INNER, -0.34, 0.135), "walnut", dim(WALNUT, 0.82), skip="kb")
    p.box((-INNER, -0.366, 0.137), (INNER, -0.342, 0.602), "walnut", dim(WALNUT, 0.95), skip="kbt")
    with at(p, (0, -0.366, 0)):
        field(p, -INNER + 0.075, 0.205, INNER - 0.075, 0.535)
    for i in (-1, 0, 1):
        x = i * 0.088
        quad(p, x - 0.016, 0.074, x + 0.016, 0.106, "rubber", dim(PLAIN, 0.5), -0.3728)
        o = np.array([(-0.0085, 0), (-0.0085, -0.045), (-0.013, -0.075), (-0.0195, -0.098), (-0.019, -0.113), (-0.011, -0.122), (0.0, -0.1245), (0.011, -0.122), (0.019, -0.113), (0.0195, -0.098), (0.013, -0.075), (0.0085, -0.045), (0.0085, 0)])
        m = len(o)
        drop = lambda y: 0.092 - 0.10 * np.clip(-y - 0.05, 0, 1) ** 1.2
        g = inset(o, 0.0028)
        rows = [np.c_[x + a[:, 0], -0.37 + a[:, 1], drop(a[:, 1]) + z] for a, z in ((o * (0.9, 0.99), -0.0045), (o, 0.0), (g, 0.0045))]
        worn = (0.44, 0.42, 0.36, 0) if i > 0 else (0.42, 0.37, 0.27, 0)  # the right one's plating is gone where her foot was
        tone = np.vstack([np.tile(dim(BRASS, 0.7), (m, 1)), np.tile(BRASS, (m, 1)), np.where((o[:, 1] < -0.06)[:, None], worn, dim(BRASS, 0.85))])
        p.add(np.vstack(rows), [*((j * m + k, j * m + k + 1, (j + 1) * m + k + 1, (j + 1) * m + k) for j in (0, 1) for k in range(m - 1)), tuple(range(2 * m, 3 * m))], "chrome", tone, smooth=True)
    # The lid: its back half stays, its front half is folded over onto it, the raw side up
    p.bevel_box((-HALF - 0.012, LIDS, TOP), (HALF + 0.012, BACK + 0.004, TOP + 0.0185), 0.005, "walnut", WALNUT)
    p.bevel_box((-HALF - 0.012, LIDS + 0.001, TOP + 0.0205), (HALF + 0.012, BACK + 0.004, TOP + 0.039), 0.005, "walnut", (0.60, 0.53, 0.45, 0))
    p.poly([(x, y, TOP + 0.0393) for x, y in ((-HALF, LIDS + 0.013), (HALF, LIDS + 0.013), (HALF, BACK - 0.008), (-HALF, BACK - 0.008))], "oak", (0.62, 0.64, 0.68, 0))
    p.tube([(-HALF + 0.01, LIDS - 0.0025, TOP + 0.0195), (HALF - 0.01, LIDS - 0.0025, TOP + 0.0195)], 0.0034, "chrome", 8, BRASS)
    # The fall, open, standing behind the keys; the red strip under it
    fall_ = [(TAIL + 0.001, KEY + 0.0135), (TAIL - 0.001, KEY + 0.018), (TAIL, KEY + 0.026), (TAIL + 0.012, KEY + 0.062), (TAIL + 0.02, KEY + 0.105), (TAIL + 0.021, KEY + 0.146), (TAIL + 0.028, KEY + 0.156), (TAIL + 0.041, KEY + 0.157), (TAIL + 0.047, KEY + 0.15), (TAIL + 0.047, KEY + 0.02)]
    swept(p, fall_, -INNER + 0.001, INNER - 0.001, "walnut", dim(WALNUT, 1.08))
    p.box((KEYS, TAIL - 0.001, KEY + 0.0005), (-KEYS, TAIL + 0.008, KEY + 0.007), "wool", RED, skip="lrkb")
    grained(p, first)
    # In gold on the fall, where a maker's name would be, a sprig
    o = [(-0.02, 0), (-0.008, 0.0045), (0, 0.0015), (0.008, 0.0045), (0.02, 0), (0.008, -0.0045), (0, -0.0015), (-0.008, -0.0045)]
    slope = lambda a: [(x, TAIL + 0.0152 + z * 0.19 - 0.0008, KEY + 0.082 + z) for x, z in a]
    p.poly(slope(o[::-1]), "metal", srgb("#b08e4a", "metal"))
    for s in (-1, 1):
        p.poly(slope([(s * x, z) for x, z in ((0.024, 0), (0.036, 0.006), (0.052, 0.0045), (0.066, 0), (0.052, -0.0015), (0.036, 0.0005))][::-s]), "metal", srgb("#a8874a", "metal"))
    with at(p, (0.0, TAIL + 0.0212, KEY + 0.128), pitch=86):  # its lock
        p.lathe([(0.009, 0), (0.0085, 0.0015), (0.0005, 0.0018)], "chrome", 14, tint=BRASS)
    quad(p, -0.0011, KEY + 0.1235, 0.0011, KEY + 0.1315, "plastic", EBONY, TAIL + 0.0185)


def field(p: Mesh, x0: float, z0: float, x1: float, z1: float) -> None:
    """A panel's middle on a face at y 0: a bead laid round it, a band of straight grain, veneer cut from the crotch of a tree, its halves mirrored."""
    frame(p, x0, z0, x1, z1, 0.016, 0.0065, "walnut", dim(WALNUT, 0.85))
    g = 0.016
    band, inner = (x0 + g, z0 + g, x1 - g, z1 - g), (x0 + g + 0.022, z0 + g + 0.022, x1 - g - 0.022, z1 - g - 0.022)
    quad(p, *band, "walnut", dim(WALNUT, 0.72), -0.0006)
    a, b, c, d = inner
    m = (a + c) / 2
    for s, u, w in ((1, a, m), (-1, m, c)):
        n = len(p.faces)
        quad(p, u, b, w, d, "walnut", (0.62, 0.50, 0.40, 0), -0.0011)
        p.uvs[n] = np.array([(q[1] * 0.6 + abs(q[0] - m) * 0.55, s * (q[0] - m) * 0.9 + 0.3) for q in ((u, b), (w, b), (w, d), (u, d))])


def upper_panel(p: Mesh) -> None:
    """Out of the case for tonight: 1.42 by 0.385, its middle at the origin, its face toward -y. Where two candlesticks were screwed on until there was electric light the varnish has kept its first colour, and over it is a breath of soot."""
    w, h, t = 0.711, 0.1925, 0.019
    first = len(p.faces)
    p.bevel_box((-w, -t, -h), (w, 0, h), 0.0035, "walnut", WALNUT)
    with at(p, (0, -t, 0)):
        field(p, -w + 0.05, -h + 0.045, w - 0.05, h - 0.045)
        grained(p, first)
        for s in (-1, 1):
            x, z = s * 0.52, -0.03
            q = np.arange(20) / 20 * 2 * math.pi
            soot = np.array([(x + 0.021 * math.cos(k) * (1 - 0.35 * math.sin(k)), -0.0013, z + 0.088 + 0.055 * math.sin(k)) for k in q])
            p.add(np.vstack([soot, [(x, -0.0014, z + 0.07)]]), [(i, (i + 1) % 20, 20) for i in range(20)], "walnut", np.vstack([np.tile((0.60, 0.485, 0.39, 0), (20, 1)), [(0.17, 0.14, 0.12, 0)]]))
            for r, y, k in ((1.0, -0.0016, 0.42), (0.93, -0.0019, 1.5)):
                p.poly([(x + 0.0215 * r * math.cos(a), y, z + 0.0355 * r * math.sin(a)) for a in q], "walnut", dim((0.62, 0.50, 0.40, 0), k))
            for dz in (-0.022, 0.022):
                p.poly([(x + 0.0022 * math.cos(a), -0.0023, z + dz + 0.0022 * math.sin(a)) for a in q[::3]], "rubber", dim(PLAIN, 0.3))
    for x in (-0.6, 0.6):  # the pins it hangs by, at its lower edge
        p.tube([(x, -t / 2, -h + 0.002), (x, -t / 2, -h - 0.009)], 0.004, "oak", 8, MAPLE)


def score(p: Mesh) -> None:
    """Hers, open on the ledge, leaning back: middle of its spine at the origin, on z 0, leaves toward -y. Two pages of close print, fingerings all over them, one passage ringed in blue; a pencil in the fold."""
    w, h = 0.222, 0.302
    nodes = np.array([0, 0.05, 0.14, 0.34, 1.0])
    rise = np.array([0.0035, 0.0105, 0.0135, 0.011, 0.0055])
    for s in (-1, 1):
        def place(x: np.ndarray, z: np.ndarray, s: int = s, off: float = 0.0) -> np.ndarray:
            return np.c_[s * x, -np.interp(np.asarray(x) / w, nodes, rise) - off, z]
        for g in range(3):  # leaves under it, not quite even
            e = place(nodes * (w - 0.0015 * g), nodes * 0) + (0, 0.0012 * (g + 1), 0)
            e[:, 1] = np.minimum(e[:, 1], -0.0002)
            v = np.vstack([e + (0, 0, 0.0008 * g), e + (0, 0, h - 0.0012 * g)])
            f = [(i, i + 1, 6 + i, 5 + i)[::s] for i in range(4)]
            p.add(v, f, "paper", dim(PAGE, 0.9 - 0.06 * g), smooth=True)
        v = np.vstack([place(nodes * w, nodes * 0), place(nodes * w, nodes * 0 + h)])
        tone = np.tile(np.interp(nodes, [0, 0.05, 0.2, 0.9, 1], [0.6, 0.82, 1, 1, 0.94]), 2)[:, None] * np.array(PAGE)
        p.add(v, [(i, i + 1, 6 + i, 5 + i)[::s] for i in range(4)], "paper", np.clip(tone, 0, 1), smooth=True)
        first = len(p.faces)
        ink, lead, blue = (Pen(lambda x, z, k=k, place=place: place(x, z, off=k)) for k in (0.00035, 0.0006, 0.0007))
        rng = np.random.default_rng(31 + s)
        left = lambda x, s=s: x if s > 0 else w - x  # as read: from the left edge of the page
        stops = [0.026, *[q * w for q in nodes[1:-1] if q * w > 0.03], w - 0.014] if s > 0 else [0.014, *sorted(w - q * w for q in nodes[1:-1] if w - q * w < w - 0.03), w - 0.026]
        for r in range(4):
            top = h - 0.028 - r * 0.0675
            for stave in (0, 1):
                z = top - stave * 0.026
                for k in range(5):
                    ink.line([(left(x), z - k * 0.0017) for x in stops], 0.00028)
                x, down = stops[0] + 0.012, stave == 0
                while x < stops[-1] - 0.012:
                    many = int(rng.choice((2, 4, 4)))
                    if x + many * 0.0062 > stops[-1] - 0.004:
                        break
                    step = rng.choice((-1, 1)) * rng.uniform(0.3, 1.0)
                    base = z - 0.0034 + rng.uniform(-0.002, 0.002)
                    heads = [(x + i * 0.0062, base + step * i * 0.00085) for i in range(many)]
                    q = 1 if down else -1
                    beam = [b + q * 0.0068 for _, b in heads]
                    b0 = max(beam) if down else min(beam)
                    for a, b in heads:
                        ink.quad([(left(a - 0.0012), b - 0.0006), (left(a + 0.0006), b - 0.0009), (left(a + 0.0012), b + 0.0006), (left(a - 0.0006), b + 0.0009)])
                        e = left(a + q * 0.0010)
                        ink.line([(e, b), (e, b0)], 0.00026)
                    ink.line([(left(heads[0][0] + q * 0.001), b0), (left(heads[-1][0] + q * 0.001), b0)], 0.0009)
                    if rng.random() < 0.42:
                        a, b = heads[int(rng.integers(many))]
                        at_ = left(a - 0.001) if s > 0 else left(a + 0.0012)
                        text = Pen(lambda x, z, c=at_, place=place, s=s: place(c + (x - c) * s, z, off=0.0006))
                        text.word(str(int(rng.integers(1, 6))), at_, max(b0, b) + 0.0012 if down else min(b0, b) - 0.0046, 0.0034, 0.00036, seed=int(rng.integers(99)))
                        lead.v += text.v
                    x += many * 0.0062 + rng.uniform(0.004, 0.009)
                if stave == 0:
                    for x in (stops[0], stops[0] + 0.33 * (stops[-1] - stops[0]), stops[0] + 0.68 * (stops[-1] - stops[0]), stops[-1]):
                        ink.line([(left(x), z), (left(x), z - 0.0328)], 0.0004)
        if s > 0:
            a = np.linspace(0.3, 2 * math.pi + 0.75, 23)
            blue.line([(0.128 + (0.034 + 0.001 * k) * math.cos(k), 0.139 + (0.0155 + 0.0004 * k) * math.sin(k)) for k in a], 0.0008)
        for pen, tint in ((ink, INK), (lead, LEAD), (blue, srgb("#3a5486", "paper"))):
            pen.into(p, tint)
        # A mirrored page turns its strokes over: put them right
        v = []
        for q in p.verts[::-1]:
            v.insert(0, q)
            if sum(len(k) for k in v) >= p.count - min(min(f) for f in p.faces[first:]):
                break
        v, start = np.vstack(v), p.count - sum(len(k) for k in v)
        for i in range(first, len(p.faces)):
            c = v[[k - start for k in p.faces[i]]]
            if p.frames[-1][:3, 1] @ np.cross(c[1] - c[0], c[2] - c[0]) > 0:
                p.faces[i], p.uvs[i], p.tints[i] = p.faces[i][::-1], p.uvs[i][::-1], p.tints[i][::-1]
    p.box((-0.004, -0.0035, -0.0005), (0.004, 0.0, h + 0.001), "paper", srgb("#5e7186", "paper"), skip="f")
    p.poly([(-w - 0.003, 0, -0.001), (w + 0.003, 0, -0.001), (w + 0.003, 0, h + 0.002), (-w - 0.003, 0, h + 0.002)][::-1], "paper", srgb("#5e7186", "paper"))
    with at(p, (0.0005, -0.0075, 0.158), roll=2.5), at(p, roll=-90):
        pencil(p, 0, 0, 0, "#b8902c", 0.17, 0)


def desk(p: Mesh) -> None:
    """The ledge on the fall and an open frame hinged to it, wide enough for four sheets. He has slid her score to the left, off the strings he is at."""
    first, z, t = len(p.faces), KEY + 0.157, dim(WALNUT, 1.05)
    soft(p, (-0.53, TAIL - 0.012, z), (0.53, TAIL + 0.056, z + 0.0095), 0.004, "walnut", t)
    p.bevel_box((-0.53, TAIL - 0.012, z + 0.0085), (0.53, TAIL - 0.005, z + 0.0155), 0.0025, "walnut", t)
    with at(p, (0, TAIL + 0.032, z + 0.0095), pitch=-13):
        soft(p, (-0.51, -0.006, 0.0), (0.51, 0.006, 0.015), 0.003, "walnut", t, "b")
        soft(p, (-0.51, -0.006, 0.138), (0.51, 0.006, 0.157), 0.004, "walnut", t)
        for x in (-0.502, -0.25, 0.0, 0.25, 0.502):
            soft(p, (x - 0.008, -0.0045, 0.014), (x + 0.008, 0.0045, 0.139), 0.003, "walnut", t, "bt")
        grained(p, first)
        with at(p, (-0.262, -0.0066, 0.0008), roll=-0.7):
            score(p)
    with at(p, (0.36, TAIL + 0.004, z + 0.0095), 24):  # a third wedge, not needed yet
        v = [(x, a * w, 0.0058 + h * w) for x, w in ((-0.024, 0.0058), (0.026, 0.0015)) for a, h in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        p.add(np.array(v), [(1, 5, 4, 0), (2, 6, 5, 1), (3, 7, 6, 2), (0, 4, 7, 3), (0, 3, 2, 1), (4, 5, 6, 7)], "plastic", srgb("#5b5a5e", "plastic"))


def metronome(p: Mesh) -> None:
    """Stopped, its arm to one side: a steep pyramid of walnut on ball feet, its front taken off."""
    t = dim(WALNUT, 0.9)
    ring = lambda h, d, z, c=0.0: np.array([(-h, c - d, z), (h, c - d, z), (h, c + d, z), (-h, c + d, z)])
    for x in (-0.042, 0.042):
        for y in (-0.042, 0.042):
            p.lathe([(0.004, 0), (0.007, 0.004), (0.004, 0.0085)], "chrome", 8, (x, y, 0), BRASS)
    soft(p, (-0.056, -0.056, 0.008), (0.056, 0.056, 0.019), 0.003, "walnut", t)
    r = [ring(0.05, 0.05, 0.019), ring(0.0275, 0.0275, 0.205), ring(0.0225, 0.0225, 0.2065), ring(0.004, 0.004, 0.217)]
    v = np.vstack(r)
    p.add(v, [(j * 4 + i, j * 4 + (i + 1) % 4, j * 4 + 4 + (i + 1) % 4, j * 4 + 4 + i) for j in range(3) for i in range(4) if j or i], "walnut", t)
    p.poly(r[-1], "walnut", t)
    # In front a sill, two narrow stiles, the hollow with its scale
    lean = (0.0225) / 0.186
    e = lambda x, z, d=0.0: (x, -0.05 + (z - 0.019) * lean + d, z)
    half = lambda z: 0.05 - (z - 0.019) * lean
    z0, z1, g = 0.062, 0.196, 0.007
    for q in ([(-half(0.019), 0.019), (half(0.019), 0.019), (half(z0), z0), (-half(z0), z0)], [(-half(z1), z1), (half(z1), z1), (half(0.205), 0.205), (-half(0.205), 0.205)], [(-half(z0), z0), (-half(z0) + g, z0), (-half(z1) + g, z1), (-half(z1), z1)], [(half(z0) - g, z0), (half(z0), z0), (half(z1), z1), (half(z1) - g, z1)]):
        p.poly([e(*k) for k in q], "walnut", dim(t, 1.1))
    a, b = half(z0) - g, half(z1) - g
    p.poly([e(-a, z0, 0.016), e(a, z0, 0.016), e(b, z1, 0.016), e(-b, z1, 0.016)], "walnut", dim(t, 0.35))
    for s in (-1, 1):
        p.poly([e(s * a, z0), e(s * a, z0, 0.016), e(s * b, z1, 0.016), e(s * b, z1)][::s], "walnut", dim(t, 0.6))
    p.poly([e(-a, z0), e(a, z0), e(a, z0, 0.016), e(-a, z0, 0.016)], "walnut", t)
    p.poly([e(-0.011, z0, 0.0154), e(0.011, z0, 0.0154), e(0.011, z1, 0.0154), e(-0.011, z1, 0.0154)], "metal", srgb("#b09a62", "metal"))
    pen = Pen(lambda x, z: np.array([e(u, w, 0.0151) for u, w in zip(x, z, strict=True)]))
    for i in range(14):
        z = z0 + 0.012 + i * 0.0085
        pen.line([(-0.009 if i % 2 else 0.002, z), (-0.002 if i % 2 else 0.009, z)], 0.0008)
    pen.into(p, INK)
    with at(p, (0, -0.0425, 0.045)), at(p, pitch=-6.9), at(p, roll=15):
        p.tube([(0, 0.006, 0.004), (0, 0.006, 0.150)], 0.0011, "chrome", 6, STEEL_C)
        v = [(x, y, z) for y in (0.0025, 0.0085) for x, z in ((-0.0065, 0.098), (0.0065, 0.098), (0.010, 0.113), (-0.010, 0.113))]
        p.add(np.array(v), [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)], "chrome", BRASS)
    with at(p, (0.049, 0, 0.055), roll=83):  # the key it is wound with
        p.lathe([(0.003, 0), (0.003, 0.012)], "chrome", 8, tint=BRASS)
        soft(p, (-0.0015, -0.009, 0.011), (0.0015, 0.009, 0.023), 0.001, "chrome", BRASS)


def piano_lamp(a: Asset, x: float) -> None:
    """Of steel, its foot far back on the lid, a neck that carries a hood of green glass over keys and strings."""
    p, z = a.near, TOP + 0.039
    p.lathe(rounded([(0.0625, 0), (0.064, 0.006), (0.058, 0.013), (0.03, 0.019), (0.0115, 0.026), (0.0085, 0.036)], 1), "chrome", 20, (x, -0.112, z), STEEL_C)
    p.tube(bend([(x, -0.112, z + 0.03), (x, -0.112, z + 0.12), (x, -0.125, z + 0.175), (x, -0.175, z + 0.208), (x, -0.26, z + 0.205), (x, -0.345, z + 0.188)], 2), 0.0055, "chrome", 8, STEEL_C)
    c, r, w = np.array([x, -0.385, z + 0.148]), 0.052, 0.135
    p.tube([(x, -0.345, z + 0.188), (x, -0.385, z + 0.2)], [0.0055, 0.0055], "chrome", 10, STEEL_C)
    p.lathe([(0.013, 0.196), (0.013, 0.205), (0.0005, 0.210)], "chrome", 12, (x, -0.385, z), STEEL_C)
    t = np.linspace(-0.12, math.pi + 0.12, 11)
    xs = np.array([-1, -0.97, -0.5, 0, 0.5, 0.97, 1.0])
    k = np.array([0.93, 1, 1, 1, 1, 1, 0.93])
    v = np.array([(c[0] + w * u, c[1] + r * q * math.cos(s), c[2] + r * q * math.sin(s)) for u, q in zip(xs, k, strict=True) for s in t])
    n = len(t)
    heat = np.array([math.exp(-((u / 0.75) ** 2)) * (0.55 + 0.45 * math.sin(max(0, min(math.pi, s)))) for u in xs for s in t])
    green = np.c_[0.025 + 0.07 * heat, 0.27 + 0.13 * heat, 0.05 + 0.02 * heat, (0.2 + 0.6 * heat) / 8]
    f = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(len(xs) - 1) for i in range(n - 1)]
    p.add(v, f, "lit", green, smooth=True)
    inner = (v - c) * (0.985, 0.95, 0.95) + c
    p.add(inner, [q[::-1] for q in f], "lit", np.c_[np.tile(glow("#ffcf8c", 1)[:3], (len(v), 1)), (1.2 + 3.2 * heat) / 8], smooth=True)
    for j, s in ((0, 1), (len(xs) - 1, -1)):  # its ends, closed; its rim
        o = v[j * n : (j + 1) * n]
        p.add(o, [tuple(range(n))[::-s]], "lit", green[j * n : (j + 1) * n])
        o = inner[j * n : (j + 1) * n]
        p.add(o, [tuple(range(n))[::s]], "lit", (1.0, 0.7, 0.36, 0.2))
    for i in (0, n - 1):
        p.tube([v[j * n + i] for j in range(len(xs))], 0.0017, "chrome", 5, STEEL_C, caps=False)
    p.tube([(x - 0.07, c[1], c[2] + 0.012), (x + 0.07, c[1], c[2] + 0.012)], 0.0125, "lit", 10, (1.0, 0.72, 0.38, 0.8))
    for s in (-1, 1):
        p.tube([(x + s * 0.07, c[1], c[2] + 0.012), (x + s * 0.1, c[1], c[2] + 0.012)], 0.011, "chrome", 10, STEEL_C)
    a.lamp("table", (x, c[1], c[2] - 0.022), 0.46, size=0.035, room="music")  # as far as the boards of the passage, through the open door


def tools_(p: Mesh) -> None:
    """His roll of brown leather, open, squared to the lid's edge: a strap over nine loops, eight of them with something in it."""
    hide, w, d = srgb("#6e4a30", "cloth_plain"), 0.46, 0.158
    p.grid(lambda u, v: np.c_[(u - 0.5) * w, (v - 0.5) * d, 0.0022 + 0.0012 * np.sin(u * 23) * np.sin(v * 5 + 1) + 0.022 * np.clip((u - 0.93) / 0.07, 0, 1) ** 2], 14, 3, "cloth_plain", hide)
    e = 0.0
    p.add(np.array([(x, -d / 2, z) for x in (-w / 2, w / 2 - 0.035) for z in (e, 0.003)]), [(0, 2, 3, 1)], "cloth_plain", dim(hide, 0.7))
    steel, wood = STEEL_C, (0.50, 0.33, 0.24, 0)
    xs = np.linspace(-w / 2 + 0.035, w / 2 - 0.075, 9)
    path = []
    for i, x in enumerate(xs):
        r = (0.0085, 0.007, 0.0075, 0.006, 0.0, 0.0065, 0.0055, 0.0075, 0.008)[i]
        up = 0.0045 + 2 * r if r else 0.0075  # the empty one has kept a little of its shape
        path += [(x - r - 0.0055, 0.0045), (x - r * 0.8, up * 0.85), (x, up + 0.0008), (x + r * 0.8, up * 0.85), (x + r + 0.0055, 0.0045)]
        if not r:
            continue
        with at(p, (x, 0, 0.0035 + r * 0.92), pitch=90):  # lying, its business end away from whoever stands there: here z runs toward -y
            if i in (0, 7, 8):  # screwdrivers
                p.tube([(0, 0, -0.068), (0, 0, -0.004)], 0.0026, "chrome", 6, steel)
                p.lathe(rounded([(0.004, -0.006), (r * 0.8, 0.002), (r, 0.02), (r * 0.85, 0.048), (r * 0.9, 0.062), (0.0005, 0.068)], 2), "walnut", 10, tint=wood)
            elif i in (1, 5):  # a key bender, a hook
                p.tube([(0, 0, 0.066), (0, 0, -0.05), (0.004, 0, -0.062), (0.011, 0, -0.066)], [r * 0.62, r * 0.5, 0.0022, 0.0018], "chrome", 8, steel)
            elif i == 2:  # needles in a handle, for voicing
                p.lathe(rounded([(0.005, -0.045), (r, -0.02), (r * 0.8, 0.02), (r, 0.05), (0.0005, 0.064)], 2), "walnut", 10, tint=dim(wood, 1.2))
                for u in (-0.0022, 0, 0.0022):
                    p.tube([(u, 0, -0.045), (u, 0, -0.06)], 0.0004, "chrome", 3, steel)
            elif i == 3:  # tweezers
                for s in (-1, 1):
                    p.tube([(0, 0, 0.062), (s * 0.0046, 0, 0.02), (s * 0.003, 0, -0.03), (s * 0.0006, 0, -0.066)], [0.0022, 0.0025, 0.002, 0.0008], "chrome", 5, steel)
            else:  # a wire with a mute on it
                p.tube([(0, 0, 0.066), (0, 0, -0.03)], 0.0018, "chrome", 5, steel)
                p.lathe([(0.004, -0.066), (r, -0.028), (0.0005, -0.027)], "plastic", 8, tint=srgb("#5b5a5e", "plastic"))
    q = np.array(path)
    m = len(q)
    v = np.vstack([np.c_[q[:, 0], np.full(m, y), q[:, 1]] for y in (-0.013, 0.013)])
    p.add(v, [(i, i + 1, m + i + 1, m + i) for i in range(m - 1)], "cloth_plain", dim(hide, 1.18), smooth=True)
    p.add(np.vstack([v[:m] - (0, 0, 0.0016), v[:m]]), [(i, i + 1, m + i + 1, m + i) for i in range(m - 1)], "cloth_plain", dim(hide, 0.7), smooth=True)


def tallies(p: Mesh, x: float, y: float, z: float) -> None:
    """In pencil on the raw side of the lid, as tuners do: a day, and under it years, one after the other. This one is not there yet; the pencil is."""
    pen = Pen(lambda a, b: np.c_[x + a, y + b, np.full(len(a), z)])
    pen.word("24 DEC", 0.0, 0.056, 0.0105, 0.0011, seed=3)
    years = [str(k) for k in range(78, 96)]
    for r in range(3):
        for c in range(6):
            pen.word(years[r * 6 + c], c * 0.0275 + 0.0004 * r, 0.036 - r * 0.0185, 0.0088, 0.001, seed=r * 6 + c)
    pen.into(p, srgb("#3c3a3a", "paper"))
    pencil(p, x + 0.085, y - 0.043, 0, "#5a2a22", 0.12, z + 0.0036)


def piano(a: Asset) -> None:
    p = a.near
    with on(p, "N", *PIANO):
        case(p)
        keyboard(p)
        strung(p)
        action(p)
        muting(a)
        key_up(a)
        desk(p)
        z = TOP + 0.039
        with at(p, (-0.60, -0.108, z), 12):
            metronome(p)
        piano_lamp(a, -0.27)
        tallies(p, -0.135, -0.115, z + 0.0004)
        with at(p, (0.50, -0.105, z)), cloth(p):
            tools_(p)
        with at(p, (0.664, -0.53, 0.7722)):  # a cloth in four, his fork across it
            with cloth(p):
                pressed(p, 0.088, 0.128, 4, 0.0032, "wool", srgb("#8d8f92", "wool"), seed=3, ny=2, wob=0.0008, droop=0.0008, open_=0.003)
            with at(p, (0.0, 0.004, 0.0165), 90):
                fork(p)
        a.solid_box(-HALF, -0.63, HALF, 0)


def fork(p: Mesh) -> None:
    """Lying along x, 0.12 long, two tines and a stem with a ball."""
    for s in (-1, 1):
        p.tube([(-0.062, s * 0.0052, 0), (0.0, s * 0.0052, 0), (0.009, s * 0.0045, 0), (0.0145, 0, 0)], 0.0019, "chrome", 8, STEEL_C)
    p.tube([(0.0135, 0, 0), (0.046, 0, 0)], [0.0024, 0.0019], "chrome", 8, STEEL_C)
    p.lathe([(0.0005, -0.0032), (0.0027, -0.0018), (0.0032, 0), (0.0027, 0.0018), (0.0005, 0.0032)], "chrome", 8, (0.048, 0, 0), STEEL_C)


# --- Her room, round the piano
def stool(a: Asset) -> None:
    """A round seat on an iron screw, turned well up: whoever sat here was not tall. Four legs that end in a claw round a ball of glass."""
    p, t = a.near, dim(WALNUT, 0.95)
    iron, z = srgb("#4c4842", "metal"), 0.545
    p.lathe(rounded([(0.03, z - 0.052), (0.05, z - 0.046), (0.13, z - 0.04), (0.166, z - 0.031), (0.172, z - 0.018), (0.164, z - 0.004), (0.148, z)], 1), "walnut", 44, tint=t)
    p.lathe([(0.148, z), (0.12, z - 0.005), (0.06, z - 0.0085), (0.0005, z - 0.009)], "walnut", 44, tint=dim(t, 1.3))  # dished, and polished by skirts
    p.lathe([(0.055, z - 0.054), (0.055, z - 0.047)], "metal", 16, tint=iron)
    turns = np.linspace(0.385, z - 0.05, 22)
    p.lathe([(0.0105 if i % 2 else 0.0135, float(h)) for i, h in enumerate(turns)], "metal", 9, tint=dim(iron, 1.5))
    p.lathe(rounded([(0.012, 0.178), (0.03, 0.185), (0.044, 0.205), (0.036, 0.222), (0.052, 0.25), (0.05, 0.315), (0.036, 0.34), (0.042, 0.365), (0.034, 0.382), (0.0145, 0.386)], 1), "walnut", 16, tint=t)
    for i in range(4):
        with at(p, (0, 0, 0), 45 + 90 * i):
            p.tube(bend([(0.035, 0, 0.29), (0.085, 0, 0.268), (0.125, 0, 0.19), (0.15, 0, 0.105), (0.178, 0, 0.058)], 2), [0.022, 0.0235, 0.0235, 0.021, 0.0188, 0.017, 0.0155, 0.0145, 0.0138], "walnut", 9, t, caps=False)
            p.lathe([(0.0005, 0.0), (0.012, 0.003), (0.0195, 0.013), (0.0195, 0.024), (0.012, 0.034)], "glaze", 9, (0.183, 0, 0), srgb("#8a9a94", "glaze"))
            for q in (0, 90, 180, 270):  # the claw
                c, e = math.cos(math.radians(q)), math.sin(math.radians(q))
                p.tube([(0.180 + 0.004 * c, 0.004 * e, 0.056), (0.182 + 0.017 * c, 0.017 * e, 0.036), (0.183 + 0.0205 * c, 0.0205 * e, 0.019)], [0.007, 0.0045, 0.0022], "metal", 4, dim(BRASS, 0.7), caps=False)
    a.solid_circle((0, 0), 0.17, 0.55)


def bust(p: Mesh, k: float, hair: int, turn: float) -> None:
    """A composer in plaster, a hand high, cast so often that he has lost his face: a foot, a chest cut off below the shoulders, a head with much hair or little."""
    chalk = srgb("#cdc7b8", "trim")
    o = lambda rx, ry, z, cy=0.0, n=10: np.array([(rx * math.cos(t), cy + ry * math.sin(t), z) for t in np.arange(n) / n * 2 * math.pi])
    with at(p, (0, 0, 0), turn, scale=k):
        soft(p, (-0.021, -0.019, 0), (0.021, 0.019, 0.012), 0.003, "trim", dim(chalk, 0.95), "b")
        loops(p, [o(0.013, 0.012, 0.012), o(0.011, 0.010, 0.02), o(0.024, 0.016, 0.03), o(0.040, 0.021, 0.046), o(0.042, 0.022, 0.056), o(0.030, 0.019, 0.066), o(0.0145, 0.0145, 0.074, -0.001), o(0.0125, 0.013, 0.082, -0.003)], "trim", chalk)
        loops(p, [o(0.0125, 0.013, 0.080, -0.003), o(0.017, 0.0185, 0.088, -0.007), o(0.0205, 0.0215, 0.100, -0.006), o(0.021, 0.0225, 0.112, -0.004), o(0.017, 0.019, 0.123, -0.002), o(0.008, 0.009, 0.129, -0.001)], "trim", chalk, cap=True)
        v = [(0, -0.0335, 0.0985), (-0.0035, -0.0262, 0.0965), (0.0035, -0.0262, 0.0965), (0, -0.0262, 0.109)]
        p.add(np.array(v), [(0, 2, 3), (0, 3, 1), (0, 1, 2)], "trim", chalk)
        rows = {0: ((0.021, 0.092, 0.011, 0.0135), (0.019, 0.113, 0.004, 0.0145)), 1: ((0.0225, 0.079, 0.008, 0.010), (0.0245, 0.092, 0.007, 0.0115), (0.0235, 0.107, 0.005, 0.0115), (0.013, 0.123, 0.0, 0.0125)), 2: ((0.0215, 0.108, 0.006, 0.009),)}[hair]
        for x, z, y, r in rows:
            for s in (-1, 1):
                p.lathe([(0.0005, z - r), (r * 0.8, z - r * 0.55), (r, z), (r * 0.8, z + r * 0.55), (0.0005, z + r)], "trim", 5, (s * x * 0.82, y, 0), chalk)
        if hair != 2:
            p.lathe([(0.0005, 0.082), (0.014, 0.086), (0.019, 0.1), (0.016, 0.116), (0.0005, 0.127)], "trim", 7, (0, 0.012, 0), chalk)


def cabinet(a: Asset) -> None:
    """Teak on short legs, for music and nothing else: shallow shelves where sheets lie flat, folders on edge with coloured tabs, the pupils' books, one door. On it five composers and the jar that every lesson ended with."""
    p, w, d, foot, h = a.near, 0.59, 0.325, 0.13, 0.90
    first, rng = len(p.faces), np.random.default_rng(1978)
    t, back = TEAK, -0.018
    soft(p, (-w, -d, h - 0.022), (w, back, h), 0.004, "walnut", t)
    soft(p, (-w, -d + 0.004, foot), (w, back, foot + 0.02), 0.003, "walnut", t)
    for x in (-w, -0.215, 0.215, w - 0.018):
        soft(p, (x, -d + 0.002, foot + 0.018), (x + 0.018, back, h - 0.021), 0.003, "walnut", t, "bt")
    quad(p, -w + 0.01, foot + 0.02, w - 0.01, h - 0.02, "walnut", dim(t, 0.5), back - 0.002)
    for x in (-w + 0.06, w - 0.06):
        for y in (-d + 0.04, back - 0.035):
            p.lathe([(0.0095, 0), (0.0155, foot + 0.001)], "walnut", 12, (x, y, 0), t)
    # Left: six thin shelves, on each a little less or more, some of it hanging out a finger
    covers = ("#8d9aa3", "#b8a98a", "#6b7f93", "#a8b0a4", "#c9bfa6", "#8b5f55")
    x0, x1, lo, hi = -w + 0.018, -0.215, foot + 0.02, h - 0.022
    for i in range(6):
        z = lo + (hi - lo) * i / 6
        if i:
            p.box((x0, -d + 0.012, z - 0.004), (x1, back, z + 0.004), "walnut", t, skip="lrk")
        z += 0.0042 if i else 0.0004
        for _ in range(int(rng.integers(2, 5))):
            thick, off, yaw = rng.uniform(0.003, 0.012), rng.uniform(-0.022, 0.012), rng.uniform(-2.2, 2.2)
            with at(p, ((x0 + x1) / 2 + rng.uniform(-0.03, 0.03), -d / 2 - 0.004 + off, z), yaw):
                p.box((-0.150, -0.116, 0), (0.150, 0.116, thick), "paper", dim(PAGE, 0.84), skip="kb")
                level(p, -0.1503, -0.1163, 0.1503, 0.1163, thick + 0.0003, "paper", srgb(covers[int(rng.integers(6))], "paper"))
            z += thick + 0.0008
    # Middle: folders above, books below
    mid = foot + 0.02 + 0.345
    p.box((-0.197, -d + 0.012, mid - 0.009), (0.215, back, mid + 0.009), "walnut", t, skip="lrk")
    tabs = ("#3f6a9a", "#b8443a", "#c79a3a", "#4c7a56", "#8a5a86", "#d0c8b4")
    x = -0.194
    for i in range(17):
        thick, lean = rng.uniform(0.009, 0.0185), 0.0
        if x + thick > 0.165:
            break
        tall = 0.312 + rng.uniform(-0.004, 0.004)
        with at(p, (x, -d + 0.03 + rng.uniform(0, 0.012), mid + 0.0095), lean):
            card = srgb("#b7a27c", "paper")
            p.box((0, 0, 0), (0.0011, 0.235, tall), "paper", card, skip="b")
            p.box((thick - 0.0011, 0, 0), (thick, 0.235, tall * 0.985), "paper", dim(card, 0.93), skip="b")
            p.box((0.0011, 0.004, 0.001), (thick - 0.0011, 0.232, tall - 0.014), "paper", dim(PAGE, 0.8), skip="lrkb")
            k = 0.05 + 0.052 * (i % 5)
            p.box((-0.0002, -0.011, k), (0.0013, 0.001, k + 0.043), "paper", srgb(tabs[int(rng.integers(6))], "paper"), skip="k")
        x += thick + 0.0012
    x = -0.194
    for i in range(24):  # thin ones, limp at their corners; the last have sunk over
        thick, tall = rng.uniform(0.005, 0.0125), rng.uniform(0.268, 0.306)
        if x > 0.10:
            break
        lean = 0 if i < 14 else 5
        with at(p, (x + (0.012 if i == 14 else 0), -d + 0.026 + rng.uniform(0, 0.02), foot + 0.0204), roll=-lean):
            dye = srgb(("#5b7a99", "#b7563f", "#d0b25a", "#6d8a68", "#c9c0aa", "#93505a", "#46586c")[int(rng.integers(7))], "paper")
            p.box((0, 0, 0), (thick, 0.225, tall), "paper", dye, skip="kbt")
            p.poly([(0, 0, tall), (thick, 0, tall), (thick, 0.225, tall), (0, 0.225, tall)], "paper", dim(PAGE, 0.85))
        x += thick + (0.0125 if i == 14 else 0.0008)
    # Right: a door, its grip a groove in its edge
    soft(p, (0.236, -d - 0.013, foot + 0.022), (w - 0.003, -d + 0.003, h - 0.024), 0.003, "walnut", dim(t, 1.08), "k")
    soft(p, (0.246, -d - 0.021, 0.50), (0.258, -d - 0.012, 0.60), 0.003, "chrome", STEEL_C, "k")
    grained(p, first)
    for x, k, hair, turn in ((-0.50, 1.05, 1, 6), (-0.395, 0.95, 0, -4), (-0.29, 1.08, 2, 3), (-0.185, 1.0, 1, 10), (-0.07, 0.92, 0, -16)):
        with at(p, (x, -0.13, h)):
            bust(p, k, hair, turn)
    with at(p, (0.40, -0.17, h)):  # the jar, full; nobody has lifted its lid
        r, tall = 0.072, 0.15
        p.clear([(r * 0.9, 0), (r, 0.008), (r, tall - 0.012), (r * 0.8, tall)], 22)
        glass = srgb("#a4b5b8", "glaze")
        p.lathe([(r * 0.86, 0), (r * 0.965, 0.002), (r * 0.985, 0.006)], "glaze", 22, tint=glass)
        p.lathe([(r * 0.80, tall - 0.003), (r * 0.83, tall), (r * 0.80, tall + 0.002)], "glaze", 22, tint=glass)
        p.lathe([(r * 0.82, tall + 0.002), (r * 0.86, tall + 0.006), (r * 0.84, tall + 0.012), (r * 0.3, tall + 0.022), (0.009, tall + 0.026), (0.014, tall + 0.035), (0.010, tall + 0.044), (0.0005, tall + 0.047)], "enamel", 22, tint=srgb("#5f7a96", "enamel"))
        for z in range(8):
            for i in range(3):
                q = i * 2.094 + float(rng.uniform(0, 6))* 0.3 + z * 1.1
                with at(p, (0.032 * math.cos(q), 0.032 * math.sin(q), 0.0035 + z * 0.0155 + 0.003 * i), float(rng.uniform(0, 90)), pitch=float(rng.uniform(-11, 11))):
                    dough = dim(srgb("#b98d54", "wool"), float(rng.uniform(0.85, 1.12)))
                    p.lathe([(0.030, 0.0005), (0.033, 0.005), (0.029, 0.0105), (0.0005, 0.0125)] if z > 5 else [(0.030, 0.0005), (0.033, 0.005), (0.029, 0.0105)], "wool", 8, tint=dough)
    a.solid_box(-w, -d, w, 0)


def many_keys(p: Mesh) -> None:
    """By a pupil of six or so, in wax crayon, framed by her: a piano that did not have enough room for all its keys, so that they go on past the edge and round the corner; somebody in blue beside somebody small."""
    w, h, y = 0.40, 0.30, -0.007
    moulding(p, w + 0.05, h + 0.05, 0.025, 0.018, "walnut", TEAK)
    quad(p, -w / 2, -h / 2, w / 2, h / 2, "paper", PAGE, y)
    rng = np.random.default_rng(6)

    def crayon(points: Sequence[Sequence[float]], dye: str, wide: float = 0.0032, lift: float = 0.0004) -> None:
        pen = Pen(upright(y - lift))
        q = np.asarray(points, float)
        pen.line(q + rng.normal(0, 0.0007, q.shape), wide)
        pen.into(p, srgb(dye, "paper"))

    def scribble(x0: float, z0: float, x1: float, z1: float, dye: str, n: int) -> None:
        pen = Pen(upright(y - 0.0002))
        xs = np.linspace(x0, x1, n)
        pen.line([(x + rng.normal(0, 0.001), (z0, z1)[i % 2] + rng.normal(0, 0.0015)) for i, x in enumerate(xs)], abs(x1 - x0) / n * 0.72)
        pen.into(p, srgb(dye, "paper"))
    scribble(-0.12, 0.012, 0.13, 0.082, "#8a5a34", 58)
    crayon([(-0.125, -0.10), (-0.123, 0.086), (0.135, 0.088), (0.134, -0.098)], "#5e3a20", 0.0045)
    crayon([(-0.12, -0.03), (-0.12, -0.105)], "#5e3a20", 0.0045)
    # The keys: from one side of the paper to the other, and then up along it
    crayon([(-0.196, -0.004), (0.17, -0.002), (0.176, 0.132)], "#23211f", 0.002)
    crayon([(-0.196, -0.036), (0.196, -0.034), (0.197, 0.134)], "#23211f", 0.002)
    bars, black = Pen(upright(y - 0.0005)), Pen(upright(y - 0.0007))
    for i in range(43):
        x = -0.194 + i * 0.0087 + rng.normal(0, 0.0006)
        bars.line([(x, -0.036), (x + rng.normal(0, 0.0008), -0.004)], 0.0011)
        if i % 7 not in (2, 6) and x < 0.168:
            black.line([(x + 0.0086, -0.004), (x + 0.0086, -0.021)], 0.0042)
    for i in range(18):
        z = 0.0 + i * 0.0076
        bars.line([(0.172, z), (0.197, z + rng.normal(0, 0.0008))], 0.0011)
        if i % 7 not in (2, 6):
            black.line([(0.172, z + 0.004), (0.186, z + 0.004)], 0.0036)
    bars.into(p, INK)
    black.into(p, INK)
    for x, base, tall, dye, hair in ((-0.062, -0.138, 0.085, "#3a62a8", "#5a3a20"), (0.018, -0.138, 0.055, "#c8443a", "#d0a040")):
        scribble(x - tall * 0.2, base + tall * 0.25, x + tall * 0.2, base + tall * 0.68, dye, 15)
        t = np.linspace(0, 2 * math.pi, 11)
        crayon(np.c_[x + tall * 0.14 * np.cos(t), base + tall * 0.84 + tall * 0.14 * np.sin(t)], hair, 0.003)
        for s in (-1, 1):
            crayon([(x + s * tall * 0.09, base + tall * 0.25), (x + s * tall * 0.1, base)], "#23211f", 0.0022)
            crayon([(x + s * tall * 0.14, base + tall * 0.6), (x + s * tall * 0.36, base + tall * (0.92 if s > 0 else 0.45))], "#23211f", 0.0022)
    for x, z in ((-0.16, 0.115), (-0.105, 0.122), (-0.05, 0.112), (0.01, 0.124), (0.07, 0.114)):  # what comes out of it
        crayon([(x, z), (x + 0.001, z + 0.021), (x + 0.009, z + 0.016)], "#3a62a8", 0.0022)
        crayon([(x - 0.005, z - 0.001), (x + 0.0005, z + 0.0005)], "#3a62a8", 0.0055)


def listener(a: Asset) -> None:
    """The low chair in the corner where he sat when she played: no arms, a seat that has kept the shape of him, a rug for his knees half slid off, a cup on the floor."""
    p, t = a.near, TEAK
    cover = srgb("#99907c", "wool")
    with at(p, (-4.215, 0.80, 0), 142):
        for x in (-0.25, 0.25):
            p.tube([(x * 1.06, -0.30, 0.0035), (x, -0.27, 0.205)], [0.0125, 0.019], "walnut", 12, t)
            p.tube([(x * 1.06, 0.315, 0.0035), (x, 0.26, 0.205)], [0.0125, 0.019], "walnut", 12, t)
        with cloth(p):
            puff(p, (-0.31, -0.33, 0.195), (0.31, 0.30, 0.285), 0.022, "wool", dim(cover, 0.92), 0.0, 1)
            n = len(p.verts)
            puff(p, (-0.305, -0.345, 0.288), (0.305, 0.23, 0.405), 0.045, "wool", cover, 0.018, 4, piped=("ft", "lt", "rt"), pipe=dim(cover, 0.75))
            m = np.linalg.inv(p.frames[-1])
            for i in range(n, len(p.verts)):  # what twenty years of evenings have pressed into it
                q = p.verts[i] @ m[:3, :3].T + m[:3, 3]
                sag = 0.032 * np.exp(-((q[:, 0] / 0.17) ** 2) - ((q[:, 1] + 0.02) / 0.2) ** 2) * (q[:, 2] > 0.36)
                p.verts[i] = p.verts[i] - sag[:, None] * p.frames[-1][:3, 2]
            with at(p, (0, 0.215, 0.375), pitch=-15):
                puff(p, (-0.30, -0.02, -0.06), (0.30, 0.10, 0.46), 0.045, "wool", cover, 0.014, 3, piped=("ft", "lf", "rf"), pipe=dim(cover, 0.75))
        plaid(p)
        a.solid_poly([(-0.31, -0.34), (0.31, -0.34), (0.31, 0.36), (-0.31, 0.36)], 0.8)
    with at(p, (-3.76, 0.62, 0), 200):
        cup(p, srgb("#9fb0bd", "glaze"), srgb("#2a1a10", "glaze"))


def cup(p: Mesh, glaze: Tint, drink: Tint) -> None:
    """On its saucer, a third left in it, long cold: a ring where it once stood higher."""
    p.lathe([(0.024, 0), (0.042, 0.004), (0.069, 0.0135), (0.071, 0.0155), (0.068, 0.0158), (0.042, 0.0075), (0.0005, 0.0065)], "glaze", 16, tint=glaze)
    p.lathe([(0.02, 0.0068), (0.0225, 0.011), (0.034, 0.03), (0.039, 0.058), (0.0398, 0.066), (0.0385, 0.0672), (0.0368, 0.0655), (0.0345, 0.044)], "glaze", 16, tint=glaze)
    p.lathe([(0.0347, 0.045), (0.0342, 0.0405), (0.031, 0.029)], "glaze", 16, tint=dim(glaze, 0.55))
    disc(p, (0, 0, 0.0305), 0.0322, "glaze", drink, 22)
    a = np.linspace(-1.3, 1.3, 7)
    p.tube(np.c_[0.0345 + 0.022 * np.cos(a) ** 0.8, a * 0, 0.041 + 0.0175 * np.sin(a)], 0.0032, "glaze", 6, glaze, caps=False)


def plaid(p: Mesh) -> None:
    """Thrown over one side of the seat: down in front, its fringe on the floor on the other."""
    from drape import shapes
    hard = Mesh()  # the chair in one block: between its own cushions a thread would find its way in
    hard.bevel_box((-0.315, -0.357, 0.18), (0.315, 0.24, 0.413), 0.045, "wool")
    hard.box((-0.32, 0.15, 0.3), (0.32, 0.36, 0.8), "wool")
    for x_ in (-0.262, 0.262):
        hard.box((x_ - 0.032, -0.318, 0.0), (x_ + 0.032, -0.25, 0.2), "wool")
    nu, nv = 30, 44  # fine enough that no corner of the seat comes up between its threads
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    q = np.stack([-0.13 + 0.58 * u + 0.05 * v, -0.70 + 0.86 * v - 0.07 * u, 0.455 + 0.014 * np.sin(u * 9 + v * 7)], -1)
    flat = np.stack([0.61 * u, 0.90 * v], -1)
    x = fall(q, flat, np.zeros(u.shape, bool), onto=shapes(hard, range(len(hard.faces))), floor=0.0, seconds=1.5, stiff=0.12, rub=0.93, thick=0.009, seed=4)
    x[..., 2] = np.maximum(x[..., 2], 0.0085)
    p_ = len(p.faces)
    layer(p, x, flat, "plaid", (0.72, 0.84, 1.0, 0), 0.002, edge=0.008, mm=0.9)
    show_ = np.array([[x[j, i, 2] < 0.36 or j > nv - 4 for i in range(nu)] for j in range(nv)])  # its other side, where it hangs
    layer(p, (x - outward(x) * 0.005)[:, ::-1], flat[:, ::-1], "plaid", (0.6, 0.7, 0.86, 0), 0.0, lambda i, j: show_[j, nu - 1 - i], rims="", mm=1.4)
    assert len(p.faces) > p_


def bar(p: Mesh, x0: float, x1: float, z: float, y: float = -0.07) -> None:
    """A rod of brushed steel on two brackets, before a window whose wall is y 0."""
    p.tube([(x0, y, z), (x1, y, z)], 0.0075, "chrome", 12, STEEL_C)
    for s, x in ((-1, x0), (1, x1)):
        with at(p, (x, y, z), roll=90 * s):
            p.lathe([(0.0075, 0), (0.0125, 0.001), (0.0125, 0.014), (0.0005, 0.016)], "chrome", 12, tint=STEEL_C)
        q = x - s * 0.035
        p.tube([(q, 0, z - 0.016), (q, y, z - 0.016), (q, y, z - 0.006)], 0.0045, "chrome", 7, STEEL_C, caps=False)
        with at(p, (q, 0, z - 0.016), pitch=90):
            p.lathe([(0.015, 0), (0.014, 0.004), (0.0045, 0.005)], "chrome", 12, tint=STEEL_C)


def blind(p: Mesh, x0: float, x1: float, z: float, top: float, y: float, tint: Tint) -> None:
    """A shade on a spring roller inside its window, drawn down to z: linen, a slat sewn into its hem, a cord with a ring. One sees it from the street as well."""
    p.tube([(x0, y + 0.014, top - 0.018), (x1, y + 0.014, top - 0.018)], 0.0145, "curtain", 12, dim(tint, 0.9))
    for x in (x0 - 0.004, x1 + 0.004):
        p.box((min(x, x + 0.002), y, top - 0.036), (max(x, x + 0.002), y + 0.028, top), "metal", STEEL)
    def f(u: np.ndarray, v: np.ndarray, off: float = 0.0) -> np.ndarray:
        return np.c_[x0 + 0.006 + (x1 - x0 - 0.012) * u, y - 0.003 * np.sin(u * 7 + 1) * np.sin(v * 3) - off, z + (top - 0.018 - z) * v]
    p.grid(f, 6, 4, "curtain", tint)
    n = len(p.faces)
    p.grid(lambda u, v: f(1 - u, v, -0.0015), 6, 4, "curtain", dim(tint, 0.95))
    soft(p, (x0 + 0.005, y - 0.0045, z - 0.006), (x1 - 0.005, y + 0.0055, z + 0.026), 0.003, "curtain", dim(tint, 0.86))
    assert len(p.faces) > n
    m = (x0 + x1) / 2
    p.tube([(m, y - 0.004, z), (m, y - 0.004, z - 0.055)], 0.0012, "cloth_plain", 4, LINEN, caps=False)
    q = np.linspace(0, 2 * math.pi, 13)
    p.tube(np.c_[m + 0.011 * np.cos(q), np.full(13, y - 0.004), z - 0.066 + 0.011 * np.sin(q)], 0.0018, "plastic", 5, srgb("#d8d0bc", "plastic"), caps=False)


def amaryllis(p: Mesh) -> None:
    """In flower, four trumpets on one hollow stem, a second bud coming; the bulb half out of the earth. Somebody waters it: a little stands in the saucer."""
    pot, green, red = srgb("#a35f3f", "plaster"), srgb("#5d7d42"), srgb("#a81c18")
    p.lathe([(0.05, 0), (0.066, 0.004), (0.069, 0.013), (0.066, 0.014), (0.06, 0.007), (0.0005, 0.0065)], "plaster", 16, tint=dim(pot, 0.9))
    disc(p, (0, 0, 0.0092), 0.0615, "glass_dark", PLAIN, 22)
    p.lathe([(0.039, 0.0068), (0.05, 0.082), (0.0545, 0.083), (0.0565, 0.104), (0.053, 0.105), (0.048, 0.094)], "plaster", 16, tint=pot)
    disc(p, (0, 0, 0.095), 0.05, "wool", srgb("#2a1d14", "wool"), 18)
    p.lathe(rounded([(0.026, 0.09), (0.03, 0.105), (0.022, 0.125), (0.0125, 0.142)], 2), "wool", 12, tint=srgb("#7a5a38", "wool"))

    def blade(root: Sequence[float], way: Sequence[float], long: float, wide: float, sag: float, tint: Tint, n: int = 6, cup_: float = 0.25, point: float = 1.0) -> None:
        """A leaf or a petal from both sides: folded a little along its middle, bent by its weight."""
        d = np.asarray(way, float) / np.linalg.norm(way)
        side = np.cross(d, (0, 0, 1.0))
        side /= max(np.linalg.norm(side), 1e-6)
        up = np.cross(side, d)
        t = np.linspace(0, 1, n + 1)
        c = np.asarray(root, float) + np.outer(t * long, d) - np.outer(sag * long * t**2, (0, 0, 1.0))
        half = wide / 2 * np.sin(math.pi * (0.12 + 0.88 * t) ** point) ** 0.7
        half[-1] = 0.0006
        v = np.vstack([c - np.outer(half, side) + np.outer(half * cup_, up), c, c + np.outer(half, side) + np.outer(half * cup_, up)])
        m = n + 1
        f = [(k * m + i, (k + 1) * m + i, (k + 1) * m + i + 1, k * m + i + 1) for k in (0, 1) for i in range(n)]
        tone = np.vstack([np.outer(np.interp(t, [0, 0.3, 1], [0.8, 1, 1.12]) * k, tint[:3]) for k in (1.0, 0.86, 1.0)])
        tone = np.c_[np.clip(tone, 0, 1), np.zeros(len(tone))]
        p.add(v, f, "paint", tone, smooth=True)
        p.add(v - up * 0.0008, [q[::-1] for q in f], "paint", dim_all(tone, 0.8), smooth=True)
    for q, long, sag in ((-0.35, 0.36, 0.32), (0.3, 0.33, 0.42), (2.85, 0.38, 0.36), (3.4, 0.27, 0.3)):
        blade((0.012 * math.cos(q), 0.008 * math.sin(q), 0.13), (math.cos(q) * 0.62, math.sin(q) * 0.35, 1.0), long, 0.036, sag, green, 7, 0.3, 0.75)
    p.tube(bend([(0.0, 0, 0.13), (0.006, -0.002, 0.28), (0.004, 0.0, 0.43), (0.0, 0, 0.545)], 2), [0.0115, 0.011, 0.0105, 0.0102, 0.01, 0.0098, 0.0095], "paint", 10, green)
    top = np.array([0.0, 0, 0.545])
    for q in (0.2, 1.7, 3.3, 4.75):  # each on a short neck, looking out and a little down
        out = np.array([math.cos(q), 0.42 * math.sin(q), 0.12])
        out /= np.linalg.norm(out)
        neck = top + out * 0.034 + (0, 0, 0.012)
        p.tube([top, top + out * 0.016 + (0, 0, 0.012), neck], [0.0042, 0.004, 0.006], "paint", 6, green, caps=False)
        s1 = np.cross(out, (0, 0, 1.0))
        s1 /= np.linalg.norm(s1)
        s2 = np.cross(s1, out)
        for i in range(6):
            t = i * math.pi / 3 + 0.3
            blade(neck, out + 0.62 * (math.cos(t) * s1 + math.sin(t) * s2), 0.092 if i % 2 else 0.086, 0.046 if i % 2 else 0.036, 0.12, dim(red, 1.0 if i % 2 else 0.85), 3, 0.3, 0.8)
        for i in range(3):
            t = i * 2.1
            p.tube([neck, neck + out * 0.045 + 0.008 * (math.cos(t) * s1 + math.sin(t) * s2) - (0, 0, 0.004), neck + out * 0.068 + 0.012 * (math.cos(t) * s1 + math.sin(t) * s2)], [0.0009, 0.0009, 0.0024], "paint", 4, srgb("#d8b860"), caps=False)
    p.tube([(0.018, 0.008, 0.13), (0.03, 0.01, 0.2), (0.034, 0.01, 0.25)], [0.009, 0.0085, 0.008], "paint", 8, green)
    p.lathe(rounded([(0.008, 0.248), (0.0135, 0.27), (0.009, 0.3), (0.0005, 0.315)], 2), "paint", 8, (0.0345, 0.01, 0), dim(green, 1.2))


def dim_all(t: np.ndarray, k: float) -> np.ndarray:
    return t * (k, k, k, 1)


def music(a: Asset) -> None:
    p = a.near
    piano(a)
    x, foot, tall = -2.262, 0.212, 1.422
    with on(p, "N", x, PIANO[1]):
        with at(p, (0, -foot, 0.0215), pitch=-math.degrees(math.asin(foot / tall))), at(p, (0, 0, tall / 2), roll=90):
            upper_panel(p)
        with at(p, (0, -foot, 0)), cloth(p):  # a folded towel, so that neither floor nor varnish comes to harm
            pressed(p, 0.44, 0.13, 3, 0.007, "wool", srgb("#8d8f92", "wool"), seed=8, ny=3, wob=0.002, droop=0.001)
    # The lamp's flex: over the lid's back edge, down behind, out at the left
    lx = PIANO[0] - 0.27
    z = TOP + 0.039
    wired(p, "N", -4.35, PIANO[1], [(lx, PIANO[1] - 0.05, z + 0.008), (lx - 0.004, PIANO[1] - 0.022, z + 0.006), (lx - 0.006, PIANO[1] - 0.0075, z - 0.012), (lx - 0.05, PIANO[1] - 0.0085, 0.95), (lx - 0.25, PIANO[1] - 0.0085, 0.50), (-4.06, PIANO[1] - 0.012, 0.34), (-4.2, PIANO[1] - 0.03, 0.25)], tint=srgb("#3a3228", "plastic"))
    with at(p, (-3.17, 2.06, 0), 17):
        stool(a)
    with on(p, "E", -1.05, 0.95):
        cabinet(a)
        with at(p, (0.02, 0, 1.52), roll=0.6):
            many_keys(p)
    with cloth(p):
        listener(a)
        left, right, side = HOLES["w_shade"], HOLES["w_sheer"], HOLES["w_side"]
        linen = srgb("#cfc4a8", "curtain")
        with on(p, "S", (left.a + left.b) / 2, Y0):
            half = (left.b - left.a) / 2 - 0.012
            blind(p, -half, half, 1.165, left.z1 - 0.004, 0.045, linen)
        with on(p, "W", X0, (side.a + side.b) / 2):
            half = (side.b - side.a) / 2 - 0.012
            blind(p, -half, half, 1.66, side.z1 - 0.004, 0.045, linen)
        with on(p, "S", (right.a + right.b) / 2, Y0):
            bar(p, -0.565, 0.62, 2.20)  # the corner is near on that side
            for s, a0, a1 in ((-1, -0.505, -0.225), (1, 0.265, 0.575)):
                hung(p, a0, a1, 0.655, 2.178, srgb("#dcd9ce", "curtain"), y=-0.07, sill=0.70, folds=4, deep=0.019, seed=5 + s, rings=0.0075)
            with at(p, (0.02, 0.012, right.z0 + 0.0035), 25):
                amaryllis(p)


# --- The passage and the back hall
def night_light(a: Asset, side: str, x: float, y: float, z: float, much: float, room: str, upper: bool = True) -> None:
    """In a socket: four watts behind a small bell of opal glass. They bought the two of them together, for whoever got up at night."""
    p = a.near
    with on(p, side, x, y, z + (0.022 if upper else -0.022)):
        case_ = srgb("#cfcabb", "plastic")
        soft(p, (-0.019, -0.031, -0.017), (0.019, -0.0066, 0.017), 0.005, "plastic", case_)
        p.lathe([(0.0125, 0.016), (0.0125, 0.024), (0.0085, 0.026)], "chrome", 14, (0, -0.0325, 0), STEEL_C)
        n, prof = 20, ((0.0165, 0.026, 0.35), (0.0245, 0.034, 0.7), (0.0275, 0.048, 1.0), (0.0265, 0.064, 0.85), (0.0215, 0.079, 0.55), (0.0165, 0.086, 0.4))
        t = np.arange(n + 1) / n * 2 * math.pi
        flute = 1 + 0.018 * np.cos(t * 10)
        v = np.vstack([np.c_[r * flute * np.cos(t), r * flute * np.sin(t) - 0.0335, np.full(n + 1, h)] for r, h, _ in prof])
        k = np.repeat([q for *_, q in prof], n + 1)
        e = np.c_[np.ones(len(k)), 0.52 + 0.14 * k, 0.20 + 0.16 * k, 1.5 * k / 8]
        f = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(len(prof) - 1) for i in range(n)]
        p.add(v, f, "lit", e, smooth=True)
        c = np.array([0, -0.0335, 0])
        p.add((v - c) * (0.93, 0.93, 1) + c, [q[::-1] for q in f], "lit", e * (1, 1, 1, 1.4), smooth=True)
        a.lamp("table", (0, -0.105, 0.055), much, (1, 0.50, 0.17), 0.035, room)


def certificate(p: Mesh, w: float, h: float, seal: str, seed: int, words: Sequence[str]) -> None:
    """In a thin steel frame: a border of two lines, a word in capitals, a name somebody wrote with a broad nib, small print, a seal."""
    moulding(p, w, h, 0.0105, 0.013, "metal", STEEL)
    a, c, y = w / 2 - 0.0105, h / 2 - 0.0105, -0.005
    quad(p, -a, -c, a, c, "paper", PAGE, y)
    rng, ink, blue = np.random.default_rng(seed), Pen(upright(y - 0.0004)), Pen(upright(y - 0.0005))
    for g, t in ((0.010, 0.0014), (0.0135, 0.0005)):
        o = [(-a + g, -c + g), (a - g, -c + g), (a - g, c - g), (-a + g, c - g), (-a + g, -c + g)]
        ink.line(o, t)
    z = c - 0.042
    for word in words:
        tall = 0.0105 if word is words[0] else 0.006
        ink.word(word, -(len(word) * 5.6 - 1.6) * tall / 12, z, tall, seed=seed, lean=0.0)
        z -= 0.019
    t = np.linspace(0, 1, 34)
    blue.line(np.c_[-0.056 + 0.112 * t, z - 0.013 + 0.0065 * np.sin(t * 41 + seed) * (0.45 + 0.55 * np.sin(t * 9 + seed) ** 2) + 0.004 * np.sin(t * 13)], 0.0009)
    ink.line([(-0.062, z - 0.024), (0.062, z - 0.024)], 0.0004)
    for i in range(4):
        u = rng.uniform(0.045, 0.068)
        ink.line([(-u, z - 0.038 - i * 0.0072), (u, z - 0.038 - i * 0.0072)], 0.0011)
    blue.into(p, srgb("#2c3a5c", "paper"))
    ink.into(p, dim(INK, 1.8))
    n = 24
    q = np.arange(n) / n * 2 * math.pi
    r = 0.0145 * (1 + 0.07 * np.cos(q * 12))
    p.poly([(0.045 + k * math.cos(b), y - 0.0008, -c + 0.036 + k * math.sin(b)) for k, b in zip(r, q, strict=True)], "metal", srgb(seal, "metal"))


def programme(p: Mesh, w: float, h: float) -> None:
    """Of an evening in a school hall, folded once in somebody's bag: a sprig, a word, a row of pieces."""
    moulding(p, w, h, 0.0105, 0.013, "metal", STEEL)
    a, c, y = w / 2 - 0.0105, h / 2 - 0.0105, -0.005
    quad(p, -a, -c, a, c, "trim", srgb("#c8ccc8", "trim"), y)
    u, v = a - 0.026, c - 0.026
    quad(p, -u, -v, u, v, "paper", srgb("#b9c4cc", "paper"), y - 0.0008)
    pen = Pen(upright(y - 0.0013))
    pen.word("PIANO", -(5 * 5.6 - 1.6) * 0.013 / 12, v - 0.045, 0.013, 0.0013, lean=0.0)
    pen.word("RECITAL", -(7 * 5.6 - 4.0) * 0.0095 / 12, v - 0.064, 0.0095, 0.001, lean=0.0)
    rng = np.random.default_rng(5)
    for i in range(8):
        z = v - 0.098 - i * 0.0112
        pen.line([(-u + 0.012, z), (-u + 0.012 + rng.uniform(0.035, 0.062), z)], 0.0014)
        pen.line([(u - 0.012 - rng.uniform(0.018, 0.034), z), (u - 0.012, z)], 0.0014)
    pen.line([(-0.03, v - 0.018), (0.03, v - 0.018)], 0.0007)
    pen.into(p, srgb("#24324a", "paper"))
    quad(p, -u, -0.0006, u, 0.0002, "paper", srgb("#93a0aa", "paper"), y - 0.001)  # the fold


HANG = 1.50
ROW = (2.71, 3.01, 3.31, 3.61, 3.91)
"""Four frames and the place of a fifth on the passage's right wall."""


def wall_lamp(a: Asset) -> None:
    """At the corner where the passage begins, a tube of opal glass on a steel plate, turned low: so that nobody comes home to a dark hall."""
    p = a.near
    with on(p, "N", 0.004, 2.0, 1.76):
        soft(p, (-0.026, -0.011, -0.062), (0.026, 0, 0.062), 0.004, "chrome", STEEL_C, "k")
        p.tube([(0, -0.009, -0.035), (0, -0.045, -0.035), (0, -0.052, -0.030), (0, -0.052, -0.020)], 0.0055, "chrome", 10, STEEL_C, caps=False)
        p.lathe([(0.0005, -0.024), (0.0245, -0.022), (0.0265, -0.016), (0.0265, -0.008), (0.0235, -0.006)], "chrome", 20, (0, -0.052, 0), STEEL_C)
        n, prof = 20, ((0.0235, -0.007, 0.45), (0.0245, 0.012, 0.8), (0.0245, 0.040, 1.0), (0.0245, 0.066, 0.85), (0.0215, 0.080, 0.55), (0.012, 0.086, 0.45), (0.0005, 0.0875, 0.42))
        t = np.arange(n + 1) / n * 2 * math.pi
        v = np.vstack([np.c_[q * np.cos(t), q * np.sin(t) - 0.052, np.full(n + 1, z)] for q, z, _ in prof])
        k = np.repeat([q for *_, q in prof], n + 1)
        p.add(v, [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(len(prof) - 1) for i in range(n)], "lit", np.c_[np.ones(len(k)), 0.55 + 0.13 * k, 0.24 + 0.16 * k, 0.8 * k / 8], smooth=True)
        a.lamp("table", (0, -0.115, 0.045), 0.009, (1, 0.47, 0.14), 0.035, "hall")
    a.lamp("figure", (0.345, 0.60, 1.42), 0.03, (0.10, 0.30, 1.0), 0.09, "hall")  # what the wreath's own bulbs send into the house; it hangs on the open door (tools/houses/homes.py)


def hall(a: Asset) -> None:
    p, w, h = a.near, 0.215, 0.285
    for y, what in zip(ROW, ("recital", "street", "his", "", "hers"), strict=True):
        with on(p, "E", -0.05, y, HANG):
            if what == "recital":
                programme(p, w, h)
            elif what == "street":
                framed(p, "prints", "cottage", w, h, "metal", STEEL, 0.0105, 0.034, board=srgb("#c8ccc8", "trim"))
            elif what == "his":
                certificate(p, w, h, "#a8843c", 3, ("DIPLOMA", "TUNING AND REPAIR"))
            elif what == "hers":
                certificate(p, w, h, "#7a8ea6", 11, ("DIPLOMA", "PIANOFORTE"))
            else:  # where one was: the paint has stayed a shade lighter, the nail is still in
                quad(p, -w / 2, -h / 2, w / 2, h / 2, "plaster", srgb("#dedbd0", "plaster"), -0.0006)
                with at(p, (0, 0, h / 2 - 0.022), pitch=74):
                    p.lathe([(0.0011, 0), (0.0011, 0.015), (0.0029, 0.0152), (0.0029, 0.0165), (0.0005, 0.0168)], "metal", 8, tint=dim(STEEL, 0.75))
    # On the knob of the door to the stairs a tag, as one ties to a key
    kx, ky, kz = -0.9535, 3.792, 0.95
    q = np.linspace(-0.35, math.pi + 0.35, 11)
    ring = [(kx + 0.0015 * math.sin(k * 2), ky + 0.0133 * math.cos(k), kz + 0.0133 * math.sin(k)) for k in q]
    tail = (kx + 0.016, ky + 0.003, kz - 0.078)
    p.tube([tail, (kx + 0.010, ky + 0.012, kz - 0.035), *ring, (kx + 0.010, ky - 0.010, kz - 0.035), tail], 0.0009, "cloth_plain", 4, LINEN, caps=False)
    with at(p, (kx + 0.016, ky + 0.003, kz - 0.078), 90 - 14, pitch=-2):
        o = [(-0.0175, -0.066), (0.0175, -0.066), (0.0175, -0.004), (0.0105, 0.006), (-0.0105, 0.006), (-0.0175, -0.004)]
        for s in (1, -1):
            p.poly([(x, -0.0004 * s, z) for x, z in o][::s], "paper", srgb("#b8a077", "paper"))
        t = np.arange(12) / 12 * 2 * math.pi
        p.poly([(0.0042 * math.cos(k), -0.0007, -0.0015 + 0.0042 * math.sin(k)) for k in t], "paper", srgb("#8c4a38", "paper"))
        p.poly([(0.0018 * math.cos(k), -0.0009, -0.0015 + 0.0018 * math.sin(k)) for k in t[::2]], "paper", dim(INK, 1))
    wall_lamp(a)
    night_light(a, "N", -1.76, 5.11, 0.3, 0.035, "hall")
    with cloth(p), at(p, (-1.33, 4.56, 0.0)):  # a mat, flat, woven, squared to the boards
        first = len(p.faces)
        soft(p, (-0.37, -0.235, 0.0), (0.37, 0.235, 0.0075), 0.003, "wool", srgb("#55677c", "wool"), "b")
        for x in (-0.335, 0.335):
            for g, dye in ((0.0, "#aeb4b4"), (0.018, "#8b98a4")):
                x0 = x - math.copysign(g, x)
                level(p, x0 - 0.0045, -0.231, x0 + 0.0045, 0.231, 0.0078, "wool", srgb(dye, "wool"))
        assert len(p.faces) > first


# --- Their bedroom. The bed's own axes: x 0 its middle, the wall at y 0, its foot toward -y; x < 0 is her side, toward the door.
BED, WIDE, LONG, HIGH, HEAD = 5.9, 1.34, 1.94, 0.535, -0.50
"""Where along the wall; the mattress; how far up the covers reach."""
SPREAD, BLANKET = srgb("#6f8499", "wool"), srgb("#34517c", "wool")


def headboard(p: Mesh) -> None:
    first = len(p.faces)
    soft(p, (-0.72, -0.048, 0.20), (0.72, -0.020, 0.88), 0.008, "walnut", TEAK)
    soft(p, (-0.735, -0.052, 0.862), (0.735, -0.016, 0.892), 0.008, "walnut", dim(TEAK, 0.92))
    x = WIDE / 2 + 0.004
    for s in (-1, 1):
        a, b = sorted((s * x, s * (x + 0.024)))
        soft(p, (a, -LONG - 0.02, 0.185), (b, -0.047, 0.292), 0.005, "walnut", TEAK, "k")
    soft(p, (-x - 0.024, -LONG - 0.045, 0.185), (x + 0.024, -LONG - 0.02, 0.292), 0.006, "walnut", TEAK)
    grained(p, first)
    for s in (-1, 1):
        for y in (-0.10, -LONG + 0.06):
            p.lathe([(0.0135, 0), (0.021, 0.20)], "walnut", 12, (s * (x - 0.03), y, 0), dim(TEAK, 0.9))


def bed(p: Mesh) -> np.ndarray:
    """Slept in on one side. Hers is as she made it: the spread drawn up smooth, the pillow full. On his the covers are thrown back in one corner and his pillow has kept the hollow. Gives how the spread lies."""
    headboard(p)
    x, lean, s0 = WIDE / 2, 0.70, 0.03
    hard = Mesh()
    hard.box((-x - 0.028, -LONG - 0.045, 0.1), (x + 0.028, -0.02, 0.292), "walnut")
    hard.box((-0.735, -0.052, 0.2), (0.735, 0, 0.89), "walnut")
    for s in (-1, 1):
        hard.box((s * 0.94 - 0.2, -0.40, 0), (s * 0.94 + 0.2, 0, 0.5), "walnut")
    stuffed = mattress(WIDE, LONG, 0.285, HIGH, (0.31, 0.297, 0.274, 0))
    v = stuffed.verts[0]
    up = v[:, 2] > 0.48
    v[:, 2] -= up * 0.022 * np.exp(-(((v[:, 0] - 0.33) / 0.18) ** 2) - (((v[:, 1] + 0.95) / 0.5) ** 2))
    give(p, stuffed, lambda c: c[1] < -0.02)
    fold = lambda s: HEAD - lean * np.maximum(np.asarray(s, float) - s0, 0)
    under, rest = lying(lambda u, v: np.c_[-x - 0.02 + (2 * x + 0.075) * u, -1.42 + 1.36 * v, HIGH + 0.02 + 0.010 * np.sin(u * 9 + v * 6) * np.sin(v * 8 - u * 3)], 20, 21, bulk(stuffed, hard), slack=1.018, seconds=1.3, stiff=0.25, rub=0.75, thick=0.004, seed=3)
    under = under + (0, 0, 0.0045) + (0, 0, 1) * creases(under, 0.0034, 1)[..., None] * np.clip((under[..., 0:1] + 0.1) / 0.3, 0.1, 1)
    layer(p, under, rest, "cloth_plain", LINEN, 0.0, lambda i, j: under[j + 1, i, 1] > fold(under[j, i, 0]) - 0.08, rims="tr")
    high = ground(under)
    cushion(p, high, 0.335, -0.272, -2.0, 0.62, 0.42, 0.080, dim(LINEN, 0.97), (0.01, -0.02, 0.185, 0.155), 6, fine=(16, 11))
    cushion(p, high, -0.335, -0.268, 0.6, 0.62, 0.42, 0.098, LINEN, None, 1, fine=(16, 11))
    # The spread and what is under it are one thing as far as the corner that is turned back
    x0, x1, y0 = -x - 0.27, x + 0.27, -LONG - 0.27
    nu, nv = 27, 27
    place = lambda u, v: (x0 + (x1 - x0) * u, y0 + (fold(x0 + (x1 - x0) * u) - y0) * v)

    def start(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        s, y = place(u, v)
        return np.c_[s, y, HIGH + 0.04 + 0.008 * np.sin(s * 9 + y * 6) * np.sin(y * 8 - s * 5)]
    lies, rest = lying(start, nu, nv, bulk(stuffed, hard, body(under)), flat=lambda u, v: np.c_[place(u, v)], slack=1.012, seconds=1.7, stiff=0.2, rub=0.8, thick=0.013, seed=7)
    buried = lambda s, y: (abs(s) < 0.72 and -1.84 < y < -1.60) or (s > s0 + 0.12 and y > HEAD - 0.6 * (s - s0) - 0.10 and y > HEAD - 1.15 + 0.9 * abs(s - 0.45) and s < 0.62)
    layer(p, lies, rest, "wool", SPREAD, 0.003, lambda i, j: not buried(lies[j : j + 2, i : i + 2, 0].mean(), lies[j : j + 2, i : i + 2, 1].mean()) or j > nv - 3, edge=0.012, rims="lrtb")
    # Turned back: past its edge the blanket shows, on it lies the top sheet
    s = np.r_[s0 + 0.03, np.linspace(s0 + 0.03, x1 - 0.045, 16)[1:], x1 - 0.02, x1]
    far = lean * (s - s0)
    w = np.array([far * k for k in (1.0, 0.93, 0.82, 0.66, 0.5, 0.34, 0.18, 0.07, 0.0)])
    flat = np.stack([np.broadcast_to(s, w.shape), fold(s) + w], -1)
    along, root = np.array([1, -lean]) / math.hypot(1, lean), np.array([s0, HEAD])
    d = flat - root
    back = root + 2 * (d @ along)[..., None] * along - d
    out = outward(lies)
    i, j = (back[..., 0] - x0) / (x1 - x0) * nu, (back[..., 1] - y0) / (fold(back[..., 0]) - y0) * nv
    near = np.clip(w / 0.05, 0, 1)
    q = spot(lies, i, j) + spot(out, i, j) * (0.016 + 0.018 * near + 0.006 * np.sin(s * 8 + w * 9) * near)[..., None]
    held = np.zeros(w.shape, bool)
    held[-1] = True
    flap = fall(q, flat * 1.012, held, onto=bulk(stuffed, hard, body(lies)), seconds=1.1, stiff=0.32, rub=0.8, thick=0.018, seed=9)
    layer(p, flap, flat, "wool", dim(SPREAD, 0.8), -0.004, lambda i, j: j < 2 or i > len(s) - 4, 0.010, "br")
    layer(p, flap[:, :-1], flat[:, :-1], "wool", dim(BLANKET, 1.0), 0.003, lambda i, j: j < 2 or i > len(s) - 5, 0.007, "br")
    core = flap[1:, :-2]
    core = core + outward(core) * creases(core, 0.003, 5)[..., None] + outward(core) * 0.0155  # clear of the blanket's edge
    layer(p, core, flat[1:, :-2], "cloth_plain", LINEN, 0.0, edge=0.004, rims="br")
    # Round the fold, from the spread's upper edge to the flap's root
    c = (s[:-1] - x0) / (x1 - x0) * nu
    e, o = spot(np.stack([lies[-1]] * 2), c, c * 0), spot(np.stack([out[-1]] * 2), c, c * 0)
    ahead = np.array([lean, 1.0, 0]) / math.hypot(1, lean)
    turn = np.array([e + o * a + ahead * b for a, b in ((-0.010, 0.002), (0.0, 0.012), (0.012, 0.015), (0.022, 0.007))])
    turn = np.concatenate([turn, flap[-1:, :-1] + outward(flap)[-1:, :-1] * 0.0155])
    m = turn.shape[1]
    p.add(turn.reshape(-1, 3), [(j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i)[::-1] for j in range(len(turn) - 1) for i in range(m - 1)], "cloth_plain", LINEN, smooth=True)
    low = body(lies)
    for t in range(2):  # across the foot a blanket, folded lengthways: two leaves of it, one a little short of the other
        g = 0.012 * t
        put, r2 = lying(lambda u, v, g=g, t=t: np.c_[-0.84 + g + (1.68 - 2.5 * g) * u, -1.915 + 1.2 * g + (0.40 - 1.4 * g) * v, HIGH + 0.05 + 0.024 * t + 0.004 * np.sin(u * 11 + v * 4)], 20, 7, bulk(hard, low), slack=1.01, seconds=1.2, stiff=0.35, rub=0.8, thick=0.016 - 0.003 * t, seed=11 + t)
        low = body(put + outward(put) * 0.006)
        layer(p, put, r2, "wool", dim(BLANKET, 1.0 + 0.06 * t), 0.006, edge=0.013, rims="lrtb")
    return lies


def night_table(p: Mesh) -> None:
    """Teak, one drawer with a groove for the fingers, a shelf under it. 0.40 wide, its back at y 0."""
    first, w, d, h = len(p.faces), 0.20, 0.36, 0.50
    soft(p, (-w, -d, h - 0.02), (w, -0.018, h), 0.005, "walnut", TEAK)
    p.box((-w + 0.022, -d + 0.012, 0.36), (w - 0.022, -0.022, h - 0.019), "walnut", dim(TEAK, 0.8), skip="t")
    soft(p, (-w + 0.026, -d + 0.002, 0.366), (w - 0.026, -d + 0.016, 0.468), 0.003, "walnut", dim(TEAK, 1.08), "k")
    quad(p, -w + 0.026, 0.469, w - 0.026, 0.480, "walnut", dim(TEAK, 0.12), -d + 0.0115)
    soft(p, (-w + 0.02, -d + 0.03, 0.155), (w - 0.02, -0.03, 0.17), 0.003, "walnut", TEAK)
    for x in (-w + 0.022, w - 0.022):
        for y in (-d + 0.024, -0.042):
            p.lathe([(0.0095, 0), (0.0155, h - 0.0195)], "walnut", 10, (x, y, 0), TEAK)
    grained(p, first)


def hers(a: Asset) -> None:
    """Exactly where they were: a novel on its face at the middle, a brush, a watch that has stopped, a tube of cream, and the only lamp there is."""
    p, h = a.near, 0.50
    with at(p, (-0.115, -0.125, h)):  # he puts it on in the evening, as she did; its shade a little crooked where she turned it to her page
        p.lathe(rounded([(0.058, 0), (0.06, 0.005), (0.052, 0.012), (0.018, 0.019), (0.0085, 0.032), (0.0075, 0.30)], 2), "chrome", 20, tint=STEEL_C)
        with at(p, (0, 0, 0.305), roll=5):
            drum_shade(p, -0.04, 0.098, 0.074, 0.155, 1.0, "#ffbe74", 28)
            p.lathe([(0.011, -0.01), (0.013, 0.012)], "chrome", 12, tint=STEEL_C)
            a.lamp("table", (0, 0, 0.026), 0.12, (1, 0.45, 0.115), 0.03, "bedroom")
            for q in (0.3, 2.39, 4.49):
                p.tube([(0, 0, 0.076), (0.073 * math.cos(q), 0.073 * math.sin(q), 0.11)], 0.0014, "chrome", 4, STEEL_C, caps=False)
    with at(p, (0.085, -0.215, h + 0.001), -27):  # open at the middle, back up, its spine cracked white
        w, d, up = 0.108, 0.172, 0.021
        for s in (-1, 1):
            q = [(0, up), (s * 0.02, up - 0.0025), (s * 0.06, up - 0.011), (s * w, 0.0008)]
            v = np.array([(x, y, z) for y in (-d / 2, d / 2) for x, z in q])
            f = [(i, i + 1, 5 + i, 4 + i)[::s] for i in range(3)]
            if s > 0:  # its front board: the picture runs on over the bend
                from prints import where
                u0, v0, u1, v1 = where("wares", "cover_sea", w, d)
                uv = np.array([(u0 + (u1 - u0) * abs(x) / w, v0 + (v1 - v0) * (y + d / 2) / d) for x, y, _ in v])
                p.add(v, f, "wares2", PLAIN, uv, True)
            else:
                p.add(v, f, "paper", srgb("#2f4c5e", "paper"), smooth=True)
            v2 = v * (0.97, 0.972, 1) - (0, 0, 0.0096)  # the leaves under it
            v2[:, 2] = np.maximum(v2[:, 2], 0.0004)
            for y0 in (0, 4):
                e = np.vstack([v[y0 : y0 + 4] * (0.97, 0.972, 1) - (0, 0, 0.0004), v2[y0 : y0 + 4]])
                k = [(4 + i, 5 + i, 1 + i, i) for i in range(3)]
                p.add(e, [b[:: (1 if y0 == 0 else -1) * s] for b in k], "paper", dim(PAGE, 0.8))
            e = np.array([v[3], v[7], v2[7], v2[3]]) * (0.985, 0.972, 1)
            p.poly(e[::s], "paper", dim(PAGE, 0.8))
        p.poly([(-0.0035, -d / 2, up + 0.0003), (0.0035, -d / 2, up + 0.0003), (0.0035, d / 2, up + 0.0003), (-0.0035, d / 2, up + 0.0003)], "paper", srgb("#c9c2b0", "paper"))
    with at(p, (-0.135, -0.318, h), 7):  # the brush, on its back, bristles up, a silver-blue enamel worn at the grip
        o = [(-0.036, 0.019), (-0.012, 0.030), (0.018, 0.031), (0.040, 0.021), (0.052, 0.010), (0.075, 0.0075), (0.115, 0.0095), (0.128, 0.006)]
        ring = np.array([(x, -y) for x, y in o] + [(x, y) for x, y in o[::-1]])
        loops(p, [raise_(ring * 0.96, 0.0), raise_(ring, 0.004), raise_(ring, 0.0085), raise_(inset(ring, 0.003), 0.0115)], "walnut", dim(TEAK, 0.8), cap=True)
        tufts = Heap()
        for i in range(8):
            for j in range(5):
                x, y = -0.028 + i * 0.0092, (j - 2) * 0.0098
                if (x - 0.004) ** 2 / 0.0014 + y**2 / 0.00062 < 1:
                    tufts.box((x - 0.0018, y - 0.0018, 0.011), (x + 0.0018, y + 0.0018, 0.024), srgb("#3a2c22", "wool"), "lrft")
        tufts.into(p, "wool")
    with at(p, (0.055, -0.060, h), -8):  # hand cream, squeezed from the middle
        p.add(np.array([(-0.052, -0.017, 0.0012), (-0.052, 0.017, 0.0012), (-0.052, 0.017, 0.0024), (-0.052, -0.017, 0.0024), *[(x, y * k, z) for x, k, z0, z1 in ((-0.012, 0.0165, 0.0005, 0.011), (0.03, 0.0135, 0.0005, 0.0235)) for y, z in ((-1, z0), (1, z0), (1, z1), (-1, z1))]]),
              [f[::-1] for f in ((0, 4, 5, 1), (3, 2, 6, 7), (0, 3, 7, 4), (1, 5, 6, 2), (7, 6, 10, 11), (4, 7, 11, 8), (5, 9, 10, 6), (0, 1, 2, 3))], "enamel", srgb("#c5cfd6", "enamel"), smooth=False)
        with at(p, (0.03, 0, 0.012), roll=90):
            p.lathe([(0.0118, -0.001), (0.0125, 0.002), (0.0115, 0.017), (0.0005, 0.0175)], "plastic", 12, tint=srgb("#5d7d9c", "plastic"))
    with at(p, (0.150, -0.075, h), 62):  # a small watch on a strap of leather that has kept the round of her wrist
        t = np.linspace(-0.4, math.pi + 0.4, 13)
        r = np.array([(0.0235 * math.cos(k), 0.0208 + 0.0205 * math.sin(k)) for k in t])
        v = np.array([(x, y, z) for y in (-0.0055, 0.0055) for x, z in r])
        hide = srgb("#43301f", "cloth_plain")
        p.add(v, [(i, i + 1, 14 + i, 13 + i)[::-1] for i in range(12)], "cloth_plain", hide, smooth=True)
        p.add(v * (0.93, 1, 0.95) + (0, 0, 0.001), [(i, i + 1, 14 + i, 13 + i) for i in range(12)], "cloth_plain", dim(hide, 1.4), smooth=True)
        with at(p, (0, 0, 0.0408)):
            p.lathe([(0.0088, 0), (0.0105, 0.002), (0.0102, 0.0055), (0.0088, 0.0066)], "chrome", 18, tint=srgb("#c4a860", "chrome"))
            disc(p, (0, 0, 0.0064), 0.0089, "enamel", srgb("#e4decc", "enamel"), 18)
            pen = Pen(lying_flat(0.0068))
            for i in range(12):
                c, e = math.cos(i * math.pi / 6), math.sin(i * math.pi / 6)
                pen.line([(0.0072 * c, 0.0072 * e), (0.0083 * c, 0.0083 * e)], 0.0005)
            for deg, long, wide in ((90 - 4.33 * 30, 0.0045, 0.0007), (90 - 20 * 6, 0.0068, 0.0005)):  # twenty past four, of some day
                pen.line([(0, 0), (long * math.cos(math.radians(deg)), long * math.sin(math.radians(deg)))], wide)
            pen.into(p, INK)


def clock_radio(a: Asset) -> None:
    """Of the year they did the house up: walnut round a steel front, a dial with a light behind it, four leaves that fall over each minute. 0.23 wide, its back toward +y."""
    p, w, d, h = a.near, 0.115, 0.052, 0.082
    first = len(p.faces)
    soft(p, (-w, -d, 0.005), (w, d, h), 0.005, "walnut", TEAK, "f")
    grained(p, first)
    for x in (-w + 0.02, w - 0.02):
        p.box((x - 0.009, -d + 0.012, 0), (x + 0.009, d - 0.012, 0.0055), "rubber", skip="t")
    y = -d + 0.004
    quad(p, -w + 0.003, 0.008, w - 0.003, h - 0.003, "metal", srgb("#a8a69e", "metal"), y)
    # Left the hour, lit from above by a bulb as long as a grain of rice
    quad(p, -w + 0.014, 0.022, -0.012, h - 0.018, "plastic", EBONY, y - 0.0006)
    pen = Pen(upright(y - 0.0022))
    for k, digit in enumerate("1152"):
        x = -w + 0.0195 + k * 0.0205 + (0.004 if k > 1 else 0)
        p.box((x, y - 0.0016, 0.0265), (x + 0.0185, y - 0.0004, 0.0592), "plastic", (0.09, 0.09, 0.095, 0), skip="k")
        pen.word(digit, x + (0.0045 if digit == "1" else 0.0035), 0.0335, 0.0185, 0.0027, lean=0.0)
        quad(p, x, 0.0424, x + 0.0185, 0.0432, "plastic", (0.02, 0.02, 0.02, 0), y - 0.0026)
    pen.into(p, (1.0, 0.72, 0.42, 0.11), "lit")
    # Right the stations: a strip of amber, strokes, a red needle where he left it
    x0, x1, z0, z1 = 0.002, w - 0.014, 0.043, h - 0.018
    v = np.array([(x, y - 0.0008, z) for z in (z0, z1) for x in np.linspace(x0, x1, 6)])
    glow_ = np.array([(1.0, 0.44, 0.10, k / 8) for _ in (0, 1) for k in (0.7, 1.3, 1.6, 1.6, 1.3, 0.7)])
    p.add(v, [(i, i + 1, 7 + i, 6 + i) for i in range(5)], "lit", glow_)
    marks = Pen(upright(y - 0.0012))
    for i in range(17):
        x = x0 + 0.006 + (x1 - x0 - 0.012) * i / 16
        marks.line([(x, z0 + 0.002), (x, z0 + (0.0095 if i % 4 == 0 else 0.006))], 0.0007)
    marks.into(p, INK)
    quad(p, 0.061, z0, 0.0622, z1, "plastic", srgb("#b02a20", "plastic"), y - 0.0016)
    for x, r in ((0.018, 0.0085), (0.05, 0.0085), (0.082, 0.0105)):
        with at(p, (x, y, 0.0255), pitch=90):
            p.lathe([(r, 0), (r, 0.009), (r * 0.9, 0.0105), (0.0005, 0.0107)], "chrome", 14, tint=STEEL_C)


def his(a: Asset) -> None:
    """Squared to the edge: a clock with a radio in it, a glass of water, a book on how to keep bees with a ticket in it."""
    p, h = a.near, 0.50
    with at(p, (0.068, -0.098, h)):
        clock_radio(a)
    with at(p, (0.135, -0.275, h)):
        tumbler(p, 0.031, 0.105, 0.062)
    with at(p, (-0.085, -0.262, h)):  # it lies square to both edges
        w, d, t = 0.132, 0.186, 0.026
        cloth_ = srgb("#c4983c", "paper")
        p.box((-w / 2, -d / 2, 0), (w / 2, d / 2, 0.0025), "paper", cloth_, skip="")
        p.box((-w / 2 + 0.004, -d / 2 + 0.003, 0.0025), (w / 2 - 0.004, d / 2 - 0.003, t - 0.0025), "paper", dim(PAGE, 0.82), skip="lbt")
        p.box((-w / 2, -d / 2, t - 0.0025), (w / 2, d / 2, t), "paper", cloth_)
        k = np.linspace(-1, 1, 6)
        p.add(np.array([(-w / 2 - 0.004 * math.cos(q * math.pi / 2), y, t / 2 + q * t / 2) for y in (-d / 2, d / 2) for q in k]), [(i, 6 + i, 7 + i, i + 1)[::-1] for i in range(5)], "paper", dim(cloth_, 0.9), smooth=True)
        pen, cells = Pen(lying_flat(t + 0.0004)), Pen(lying_flat(t + 0.0003))
        pen.word("BEES", -0.043, 0.056, 0.02, 0.0028, lean=0.0)
        for i, (cx, cy) in enumerate(((0.0, 0.012), (0.0277, 0.028), (0.0277, -0.004), (0.0, -0.020), (-0.0277, -0.004), (-0.0277, 0.028), (0.0277, -0.036), (-0.0277, -0.036))):
            o = [(cx + 0.0158 * math.cos(b), cy + 0.0158 * math.sin(b)) for b in np.arange(7) * math.pi / 3]
            pen.line(o, 0.0016)
            if i in (0, 2, 5):
                cells.quad([o[0], o[1], o[2], o[3]])
                cells.quad([o[3], o[4], o[5], o[0]])
        cells.into(p, srgb("#e8c667", "paper"))
        pen.into(p, srgb("#3a2814", "paper"))
        p.box((0.02, d / 2 - 0.004, t * 0.55), (0.045, d / 2 + 0.022, t * 0.55 + 0.0006), "paper", srgb("#d9d4c6", "paper"))


def chest(a: Asset) -> None:
    """Four drawers of teak. On it her jewellery box, open, as it was one morning; his tray, for what a pocket holds; a small photograph between them."""
    p, w, d, h = a.near, 0.325, 0.40, 0.84
    first = len(p.faces)
    soft(p, (-w, -d, h - 0.022), (w, -0.018, h), 0.005, "walnut", TEAK)
    p.box((-w + 0.004, -d + 0.010, 0.13), (w - 0.004, -0.018, h - 0.021), "walnut", TEAK, skip="tk")
    z = 0.140
    for tall in (0.197, 0.177, 0.157, 0.130):
        quad(p, -w + 0.014, z - 0.004, w - 0.014, z + tall + 0.004, "walnut", dim(TEAK, 0.12), -d + 0.0096)
        soft(p, (-w + 0.017, -d - 0.006, z), (w - 0.017, -d + 0.0096, z + tall - 0.006), 0.004, "walnut", dim(TEAK, 1.06), "k")
        for s in (-1, 1):
            grip(p, s * 0.16, -d - 0.006, z + tall / 2, "chrome", STEEL_C, 0.9)
        z += tall + 0.004
    grained(p, first)
    for x in (-w + 0.035, w - 0.035):
        for y in (-d + 0.045, -0.06):
            p.lathe([(0.0105, 0), (0.0175, 0.131)], "walnut", 12, (x, y, 0), TEAK)
    a.solid_box(-w, -d, w, 0, h)
    with at(p, (-0.175, -0.205, h), 7):  # hers: a box covered in blue leather, lined with velvet, a tray of rings, pearls let fall
        blue, velvet = srgb("#3d5474", "cloth_plain"), srgb("#8f9fb4", "wool")
        bw, bd, bh, t = 0.105, 0.075, 0.062, 0.005
        soft(p, (-bw, -bd, 0), (bw, bd, bh), 0.004, "cloth_plain", blue, "t")
        o = [(-bw, -bd), (bw, -bd), (bw, bd), (-bw, bd)]
        i_ = [(-bw + t, -bd + t), (bw - t, -bd + t), (bw - t, bd - t), (-bw + t, bd - t)]
        v = np.array([(*q, bh - 0.004) for q in o] + [(*q, bh) for q in i_] + [(*q, bh - 0.028) for q in i_])
        p.add(v, [(k, (k + 1) % 4, 4 + (k + 1) % 4, 4 + k) for k in range(4)], "cloth_plain", blue)
        p.add(v, [*((4 + k, 4 + (k + 1) % 4, 8 + (k + 1) % 4, 8 + k) for k in range(4)), (8, 9, 10, 11)], "wool", velvet)
        p.box((-0.012, -bd + t, bh - 0.028), (-0.009, bd - t, bh - 0.004), "wool", dim(velvet, 1.1), skip="fkb")
        p.box((-0.009, -0.004, bh - 0.028), (bw - t, -0.001, bh - 0.004), "wool", dim(velvet, 1.1), skip="lrb")
        for k in range(4):  # rolls of velvet that hold rings; three do
            y = -bd + t + 0.0135 + k * 0.0085
            p.tube([(-0.008, y, bh - 0.0215), (bw - t - 0.001, y, bh - 0.0215)], 0.0046, "wool", 7, velvet, caps=False)
        for x, y, r, dye in ((0.022, -0.049, 0.0085, "#c0a050"), (0.046, -0.0405, 0.008, "#c4c2bc"), (0.075, -0.0575, 0.0082, "#c0a050")):
            q = np.linspace(-0.2, math.pi + 0.2, 9)
            p.tube(np.c_[np.full(9, x), y + r * np.cos(q), bh - 0.0225 + r * np.sin(q)], 0.0011, "chrome", 5, srgb(dye, "chrome"), caps=False)
            p.lathe([(0.0005, 0), (0.0024, 0.0016), (0.0014, 0.0032), (0.0005, 0.0034)], "glaze", 6, (x, y, bh - 0.0232 + r), srgb("#4a6a9a", "glaze"))
        rng = np.random.default_rng(4)
        q = np.linspace(0, 1, 30)
        c = np.c_[-0.056 + 0.031 * np.sin(q * 6.3 + 0.4) + 0.008 * np.sin(q * 15), 0.052 * np.cos(q * 6.6 + 0.8) + 0.007 * np.sin(q * 19)]
        for x, y in c:
            p.lathe([(0.0005, 0), (0.0033, 0.003), (0.0005, 0.006)], "glaze", 6, (x, y, bh - 0.028 + float(rng.uniform(0, 0.0012))), srgb("#e2dccb", "glaze"))
        x, y = 0.045, 0.034  # a brooch
        disc(p, (x, y, bh - 0.0245), 0.012, "chrome", srgb("#c4c2bc", "chrome"), 12)
        for k in range(6):
            p.lathe([(0.0042, 0), (0.0026, 0.0025), (0.0005, 0.003)], "glaze", 6, (x + 0.0085 * math.cos(k * 1.047), y + 0.0085 * math.sin(k * 1.047), bh - 0.0245), srgb("#5a7ab0", "glaze"))
        with at(p, (0, bd, bh - 0.002), pitch=-17):  # the lid, standing open on its hinge, a glass in it
            soft(p, (-bw, -0.010, 0.0), (bw, 0.010, 0.145), 0.004, "cloth_plain", blue, "f")
            with at(p, (0, -0.010, 0)):
                quad(p, -bw, 0.0, bw, 0.145, "cloth_plain", blue)
                quad(p, -bw + 0.007, 0.007, bw - 0.007, 0.138, "wool", velvet, -0.0006)
                quad(p, -bw + 0.018, 0.018, bw - 0.018, 0.127, "chrome", (0.62, 0.63, 0.64, 0), -0.0012)
    with at(p, (0.180, -0.245, h)):  # his
        first = len(p.faces)
        tw, td = 0.105, 0.07
        soft(p, (-tw, -td, 0), (tw, td, 0.006), 0.002, "walnut", TEAK)
        for q in ((-tw, -td, tw, -td + 0.007), (-tw, td - 0.007, tw, td), (-tw, -td + 0.007, -tw + 0.007, td - 0.007), (tw - 0.007, -td + 0.007, tw, td - 0.007), (0.024, -td + 0.007, 0.029, td - 0.007)):
            soft(p, (q[0], q[1], 0.005), (q[2], q[3], 0.02), 0.002, "walnut", dim(TEAK, 0.92))
        grained(p, first)
        for x, y, r, dye, up in ((-0.07, -0.03, 0.0122, "#b9b6ae", 0), (-0.052, -0.018, 0.0122, "#b9b6ae", 1), (-0.035, -0.041, 0.0106, "#b9b6ae", 0), (-0.028, 0.004, 0.0095, "#a2683c", 0), (-0.082, 0.012, 0.009, "#b9b6ae", 0), (-0.012, -0.028, 0.0095, "#a2683c", 0)):
            p.lathe([(r, 0.0062 + 0.0018 * up), (r, 0.0077 + 0.0018 * up), (r * 0.93, 0.0079 + 0.0018 * up), (0.0005, 0.0075 + 0.0018 * up)], "chrome", 14, (x, y, 0), srgb(dye, "chrome"))
        for i, x in enumerate((0.045, 0.058, 0.071, 0.084)):  # stays for four collars, in a row
            o = [(-0.0045, -0.028), (0.0045, -0.028), (0.0045, 0.018), (0, 0.027), (-0.0045, 0.018)]
            with at(p, (x, 0.004, 0.0066)):
                p.poly([(u, v, 0.0006) for u, v in o], "plastic", srgb("#d6d2c4", "plastic") if i != 2 else srgb("#b9b6ae", "plastic"))
    with at(p, (0.035, -0.10, h), 20):
        framed(p, "snaps", "bluecoat", 0.098, 0.124, "metal", STEEL, 0.007, stand=True)


MILK: Tint = (0.62, 0.61, 0.56, 0)


def bedroom(a: Asset) -> None:
    p = a.near
    with cloth(p), on(p, "W", X0, BED):
        bed(p)
        a.solid_box(-0.70, -LONG - 0.03, 0.70, 0, 0.56)
        with at(p, (-0.945, 0, 0)):
            night_table(p)
            hers(a)
            a.solid_box(-0.19, -0.36, 0.19, 0, 0.5)
        with at(p, (0.945, 0, 0)):
            night_table(p)
            his(a)
            a.solid_box(-0.19, -0.36, 0.19, 0, 0.5)
        with at(p, (0, 0, 1.46)):  # lakes and hills where they walked, year after year
            framed(p, "prints", "topo", 0.52, 0.52, "metal", STEEL, 0.012, 0.045, board=srgb("#cfd2ce", "trim"))
        for x, left in ((0.885, True), (0.995, False)):
            with at(p, (x, -0.60, 0.004)):
                slipper(p, srgb("#4a4d52", "wool"), left, 0.28, srgb("#a89f8c", "wool"))
    ly = BED - 0.945 - 0.115
    wired(p, "W", X0, 4.85, [(X0 + 0.125 - 0.05, ly, 0.506), (X0 + 0.03, ly - 0.002, 0.504), (X0 + 0.0095, ly - 0.004, 0.488), (X0 + 0.0125, ly - 0.004, 0.40), (X0 + 0.02, 4.85, 0.36)], tint=srgb("#b9b2a0", "plastic"))
    ry = BED + 0.945 + 0.068
    wired(p, "W", X0, 6.92, [(X0 + 0.047, ry, 0.525), (X0 + 0.026, ry, 0.520), (X0 + 0.0095, ry - 0.002, 0.488), (X0 + 0.0125, ry - 0.002, 0.40), (X0 + 0.02, 6.92, 0.36)], tint=srgb("#2a2622", "plastic"))
    with on(p, "S", -3.275, 4.0):
        chest(a)
    w = HOLES["w_bed"]
    with cloth(p), on(p, "N", (w.a + w.b) / 2, Y1):
        half = (w.b - w.a) / 2
        bar(p, -half - 0.19, half + 0.19, 2.17)
        for s in (-1, 1):
            a0, a1 = sorted((s * (half + 0.155), s * (half - 0.14)))
            hung(p, a0, a1, 0.70, 2.148, srgb("#7d8ea2", "curtain"), y=-0.07, sill=0.80, folds=4, deep=0.021, seed=15 + s, rings=0.0075)


def closet(a: Asset) -> None:
    """Hers at the right, in order of colour, close together; his at the left, with air between them. On the shelf two hat boxes and a present in blue paper, its ribbon gone flat."""
    from girl import pair_of
    p = a.near
    rod = lambda x: at(p, (x, 3.55, 1.68 + 0.0165 - 0.0125), 90)
    pale = ("#c9ccd2", "#b9c4d4", "#9db2cc", "#7f9cc0", "#6b8bb8", "#4f73a6", "#3f5f90", "#34507c", "#2b3f66", "#46495e")
    with cloth(p):
        for i, dye in enumerate(pale):
            x, long = -4.575 + i * 0.056, (0.98, 0.66, 1.02, 0.62, 1.0, 0.95, 0.68, 1.04, 0.98, 0.9)[i]
            with rod(x):
                mat = "wool" if i in (4, 9) else "cloth_plain"
                pair_of(p, 0.36, long, 0.055, mat, srgb(dye, mat), wide=0.62 if long > 0.8 else 0.44, seed=i, nu=9, deep=0.021, waist=0.34 if long > 0.8 else 0.0)
        for i, (dye, long, half) in enumerate((("#c9c8c0", 0.74, 0.024), ("#b4bcc4", 0.74, 0.024), ("#c4beb0", 0.74, 0.024), ("#8e9aa6", 0.74, 0.024), ("#2f3238", 0.76, 0.034))):
            with rod(-3.955 + i * 0.094):
                mat = "wool" if i == 4 else "cloth_plain"
                pair_of(p, 0.44, long, 0.055, mat, srgb(dye, mat), wide=0.58, seed=20 + i, nu=9, deep=half, sleeves=((0.02, -0.02, 0.60), (0.02, -0.02, 0.60)), round_=0.034)
        with at(p, (-4.013, 3.385, 1.5), scale=(0.62, 1, 1)):  # lavender in a bag of muslin, on a ribbon from the rod
            p.tube([(0, 0.165, 0.20), (0, 0.145, 0.19), (0, 0.143, 0.05)], 0.0016, "cloth_plain", 4, srgb("#8a86ac", "cloth_plain"), caps=False)
            p.lathe(rounded([(0.0005, -0.045), (0.022, -0.04), (0.027, -0.018), (0.012, 0.012), (0.0065, 0.022), (0.015, 0.045)], 2), "cloth_plain", 10, (0, 0.143, 0.03), srgb("#c9c4cf", "cloth_plain"))
        for x, r, tall, dye in ((-4.43, 0.145, 0.15, "#8b98a8"), (-4.43, 0.128, 0.125, "#b8b2a2")):
            z = 1.8005 + (0.151 if r < 0.14 else 0)
            p.lathe([(r * 0.985, 0), (r * 0.985, tall - 0.03)], "paper", 26, (x, 3.375, z), srgb(dye, "paper"))
            p.lathe([(r * 0.985, tall - 0.031), (r, tall - 0.031), (r, tall - 0.001), (r - 0.002, tall), (0.0005, tall)], "paper", 26, (x, 3.375, z), dim(srgb(dye, "paper"), 1.12))
        with at(p, (-3.80, 3.365, 1.8005), 8):
            w, d, h = 0.145, 0.10, 0.082
            soft(p, (-w, -d, 0), (w, d, h), 0.003, "paper", srgb("#3c62a0", "paper"), "b")
            silk = srgb("#b9c6d6", "cloth_plain")
            for q in (((-0.012 - 0.03, -d - 0.0007, 0), (0.012 - 0.03, d + 0.0007, h + 0.0007)), ((-w - 0.0007, -0.012, 0), (w + 0.0007, 0.012, h + 0.0009))):
                p.box(*q, "cloth_plain", silk, skip="b")
            for s, yaw in ((1, 20), (-1, 28), (1, 150), (-1, 205)):  # the bow lies as flat as if something had stood on it
                with at(p, (-0.03, 0, h + 0.0015), yaw):
                    v = [(0, -0.003, 0), (0.03, -0.0125, 0.0035), (0.056, -0.010, 0.002), (0.056, 0.010, 0.002), (0.03, 0.0125, 0.0035), (0, 0.003, 0)]
                    p.add(np.array(v), [(0, 1, 4, 5), (1, 2, 3, 4)], "cloth_plain", dim(silk, 1.0 if s > 0 else 0.9), smooth=True)


# --- The bath
def toothbrush(p: Mesh, dye: str, worn: bool) -> None:
    """Standing on z 0, bristles toward -y."""
    t = srgb(dye, "plastic")
    p.tube([(0, 0, 0), (0, 0.001, 0.05), (0, 0.0005, 0.115), (0, 0, 0.142), (0, 0, 0.178)], [0.0040, 0.0046, 0.0030, 0.0034, 0.0040], "plastic", 7, t)
    hair = Heap()
    rng = np.random.default_rng(3)
    for i in range(5):
        for j in (-1, 0, 1):
            x, z, s = j * 0.0028, 0.147 + i * 0.0066, 0.0011
            fan = (j * 0.0032 + rng.normal(0, 0.0011), (i - 2) * 0.0015 + rng.normal(0, 0.0012)) if worn else (0.0, 0.0)
            v = [(x + a * s, -0.0036, z + b * 0.0026) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))] + [(x + fan[0] + a * s * (1.5 if worn else 1), -0.0135 + (0.0022 if worn and j else 0), z + fan[1] + b * 0.0026) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            hair.add(v, [(4, 5, 6, 7), (0, 4, 7, 3), (5, 1, 2, 6), (7, 6, 2, 3)], srgb("#c9c4b0" if worn else "#e6e5df", "trim"))
    hair.into(p, "trim")


def over_rim(p: Mesh, half: float, tint: Tint, stripe: Tint) -> None:
    """A towel folded in three, laid over the front of the tub: down outside, across, a hand's breadth down within, as the iron goes. (y, z) of the plan."""
    way = bend([(6.3715, 0.205), (6.372, 0.225), (6.372, 0.245), (6.373, 0.32), (6.374, 0.376), (6.383, 0.402), (6.40, 0.4105), (6.43, 0.4115), (6.462, 0.411), (6.483, 0.401), (6.4965, 0.372), (6.507, 0.338), (6.516, 0.31)], 2)
    d = np.gradient(way, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    out = np.c_[-d[:, 1], d[:, 0]]
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))]
    nx, thick, rings = 6, 0.019, []
    u = np.linspace(-1, 1, nx + 1)
    for (y, z), (oy, oz), t in zip(way, out, run / run[-1], strict=True):
        fat = thick * (0.45 if t in (0.0, 1.0) else 1.0)
        up = fat * (1 - 0.35 * np.abs(u) ** 6) + 0.0022 * np.sin(u * 5 + t * 8)
        x = u * half * (1 + 0.015 * math.sin(t * 7))
        rings.append(np.vstack([np.c_[x, y + oy * up, z + oz * up], np.c_[x[::-1], np.full(nx + 1, y), np.full(nx + 1, z)]]))
    n, m = 2 * nx + 2, len(rings)
    f = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(m - 1) for i in range(n)]
    first = len(p.faces)
    p.add(np.vstack(rings), [*f, tuple(range(n))[::-1], tuple(range((m - 1) * n, m * n))], "wool", tint, np.stack(np.meshgrid(np.linspace(0, 0.5, n), run), -1).reshape(-1, 2), smooth=True)
    for i in range(first + 2 * n, first + 3 * n):
        p.tints[i] = np.tile(np.asarray(stripe, float), (4, 1))


def bath(a: Asset) -> None:
    p = a.near
    from girl import towel
    top = 0.80
    with on(p, "W", -1.90, 5.475):
        with at(p, (0.196, -0.075, top + 0.0005)):  # one glass, two brushes. His is wet, and splayed; hers is as straight as it came
            tumbler(p, 0.0315, 0.096)
            with at(p, (-0.010, -0.004, 0.0085), 14, roll=9.5):
                toothbrush(p, "#4f7fb4", False)
            with at(p, (0.010, 0.006, 0.0085), -20, roll=-9):
                toothbrush(p, "#c08a3c", True)
            for x, z in ((-0.0215, 0.150), (-0.0245, 0.166)):
                p.lathe([(0.0005, 0), (0.0013, 0.0012), (0.0005, 0.0032)], "glaze", 6, (x + 0.006, -0.0065, z), srgb("#c4d0d6", "glaze"))
        with at(p, (-0.196, -0.080, top + 0.0005), 82, scale=(1, 1, 1)):  # soap worn hollow, in its dish
            o = lambda k, z: np.array([(0.043 * k * math.cos(t), 0.029 * k * math.sin(t), z) for t in np.arange(16) / 16 * 2 * math.pi])
            loops(p, [o(0.8, 0), o(1.0, 0.009), o(0.96, 0.0095), o(0.76, 0.0035)], "glaze", srgb("#8fa9ba", "glaze"), cap=True)
            q = np.arange(16) / 16 * 2 * math.pi
            boat = lambda k, z, lift: np.c_[0.031 * k * np.cos(q) * (1 + 0.06 * np.cos(q)), 0.0185 * k * np.sin(q), z + lift * np.cos(q) ** 2]
            loops(p, [boat(0.75, 0.004, 0.002), boat(1.0, 0.009, 0.0035), boat(0.94, 0.0125, 0.0045), boat(0.6, 0.0125, 0.0022), boat(0.2, 0.0118, 0.0)], "trim", srgb("#d9d3bd", "trim"), cap=True)
    with on(p, "W", -1.90, 6.04):  # on the tank a cloth folded square, his razor on it, straight; the roll
        with cloth(p), at(p, (-0.085, -0.104, 0.7315)):
            pressed(p, 0.17, 0.115, 3, 0.004, "wool", srgb("#c4c2b6", "wool"), seed=2, ny=3, wob=0.0008, droop=0.0008, open_=0.004)
        with at(p, (-0.09, -0.104, 0.7315 + 0.0168)):
            p.tube([(-0.052, 0, 0), (-0.05, 0, 0), (0.03, 0, 0), (0.0335, 0, 0)], [0.0038, 0.0048, 0.0048, 0.003], "chrome", 10, STEEL_C)
            p.tube([(0.033, 0, 0), (0.0455, 0, 0.0015)], 0.0026, "chrome", 8, STEEL_C)
            soft(p, (0.0445, -0.021, -0.0032), (0.0545, 0.021, 0.0026), 0.0015, "chrome", STEEL_C)
        with at(p, (0.125, -0.100, 0.7315)):
            white = srgb("#d9d6cc", "trim")
            p.lathe([(0.050, 0), (0.0505, 0.002), (0.0505, 0.103), (0.050, 0.105), (0.021, 0.105), (0.0205, 0.10), (0.0205, 0.01)], "trim", 24, tint=white)
            p.poly([(0.0508 * math.cos(q), 0.0508 * math.sin(q), z) for q, z in ((-1.62, 0.001), (-1.05, 0.001), (-1.05, 0.104), (-1.62, 0.104))], "trim", dim(white, 1.05))
    with cloth(p):
        with on(p, "E", -0.45, 6.2, 1.22):  # the one that is used
            towel(p, -0.105, 0.112, 0.52, 0.47, srgb("#aeb6bd", "wool"), [(0.05, 0.075, srgb("#6d8298", "wool"))], y=-0.062, r=0.0095, nx=6, seed=3)
        with at(p, (-0.83, 0, 0)):  # the other lies over the tub's edge, folded, fresh since nobody knows when
            over_rim(p, 0.115, srgb("#7f9bbb", "wool"), srgb("#c4ccd4", "wool"))
        with at(p, (0, 6.42, 1.96), pitch=-2.6), at(p, (0, -6.42, -1.96)):  # a white curtain, pushed aside, outside the tub
            hung(p, -1.80, -1.44, 0.17, 1.936, srgb("#d9d9d4", "curtain"), y=6.42, folds=5, deep=0.034, seed=4, rings=0.0125)
        with at(p, (-1.07, 6.13, 0.0)):
            soft(p, (-0.29, -0.19, 0), (0.29, 0.19, 0.014), 0.005, "wool", srgb("#8fa5ba", "wool"), "b")
            for y in (-0.165, 0.165):
                level(p, -0.284, y - 0.004, 0.284, y + 0.004, 0.0143, "wool", srgb("#c4ccd4", "wool"))
    with on(p, "E", -0.45, 6.769, 0.80):  # her bathing cap, on the tap where it has always dripped dry
        cap(p)
    night_light(a, "S", -1.63, 5.21, 1.12, 0.045, "bath", upper=False)


def cap(p: Mesh) -> None:
    """Of blue rubber, hanging inside out of itself over the tap's handle by its rim, small petals on it; its strap swings free."""
    n, rubber = 18, srgb("#7299c8", "trim")
    q = np.arange(n) / n * 2 * math.pi
    ring = lambda rx, ry, z, cy, k=0.0: np.c_[rx * np.cos(q) * (1 + k * np.sin(q * 5)), cy + ry * np.sin(q) * (1 + k * np.cos(q * 4)), np.full(n, z) + 0.006 * np.sin(q * 3) * (z > 0)]
    rows = [ring(0.004, 0.003, -0.150, -0.047), ring(0.036, 0.014, -0.146, -0.045), ring(0.062, 0.024, -0.122, -0.042, 0.03), ring(0.074, 0.031, -0.075, -0.043, 0.05), ring(0.070, 0.033, -0.025, -0.045, 0.05), ring(0.052, 0.034, 0.012, -0.045, 0.04), ring(0.035, 0.033, 0.0305, -0.045)]
    with at(p, (-0.1, 0, 0)):
        loops(p, rows, "trim", rubber)
        loops(p, [rows[-1], ring(0.029, 0.031, 0.0325, -0.044), ring(0.030, 0.029, 0.018, -0.044)], "trim", dim(rubber, 0.8))
        v = np.array(rows)
        for k, (t, row) in enumerate(((13.4, 4.55), (11.6, 4.1), (15.0, 3.85), (13.1, 3.45), (10.5, 3.2), (14.6, 2.9), (12.2, 2.6), (16.2, 3.1), (13.7, 2.0), (10.9, 2.15), (15.5, 2.05), (12.4, 1.45))):  # small flowers, pressed out of the same rubber
            e = [spot(v, np.array([t + a]), np.array([row + b]))[0] for a, b in ((0, 0), (0.2, 0), (0, 0.1))]
            along, up = e[1] - e[0], e[2] - e[0]
            along /= np.linalg.norm(along)
            face = np.cross(along, up)
            face /= np.linalg.norm(face)
            up = np.cross(face, along)
            for size, off, dye in ((0.0125, 0.0022, ("#e2e0d8", "#c9d4e0")[k % 2]), (0.0032, 0.0034, "#d8c070")):
                b = np.arange(15) / 15 * 2 * math.pi + k
                far = size * (0.80 + 0.20 * np.cos(5 * (b - k))) if off < 0.003 else np.full(15, size)
                ring_ = e[0] + face * off * 0.6 + np.outer(far * np.cos(b), along) + np.outer(far * np.sin(b), up)
                p.add(np.vstack([ring_, e[0] + face * off * 1.35]), [(c, (c + 1) % 15, 15) for c in range(15)], "trim", srgb(dye, "trim"), smooth=True)
        p.tube([(0.045, -0.06, 0.012), (0.066, -0.079, -0.04), (0.058, -0.083, -0.12), (0.052, -0.080, -0.165)], 0.0026, "trim", 5, rubber)
