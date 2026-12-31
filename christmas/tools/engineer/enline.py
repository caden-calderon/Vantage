"""The line: one closed run of S-gauge track, kept as a chain of straights and bends, with its heights; what carries it: shelves, brackets, rods, a truss bridge over the hall, portals in the walls, a rack on the steep side.
Everything stands on z 0 = the floor, as in the rooms. `course()` gives its middle as points; build_engineer.py writes them to track.json for whoever lets a train run."""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import cache
from itertools import pairwise

import numpy as np
from enplan import CEIL, HIGH, HOLES, LOW_, SHELF, TABLE
from kit import Asset, Mesh, Tint, srgb
from things import at, ball, dim

GAUGE, RAIL, HEAD = 0.0225, 0.0028, 0.0020
"""Between the rails; how high a rail is; how wide its head."""
TIE = (0.046, 0.0062, 0.0034)
"""A sleeper: long, wide, high."""
BED = RAIL + TIE[2]
"""From the shelf's top up to the rails' top."""
BEND = 0.42
WOOD: Tint = (0.47, 0.51, 0.60, 0.03)
"""Clear pine, oiled: every shelf of it he sawed himself."""
STEEL, IRON = srgb("#8b8d8e", "metal"), srgb("#2c3032", "metal")
BRASS = srgb("#b08d48", "chrome")
CREOSOTE = srgb("#3a2c22", "wood_raw")
GREEN = srgb("#24402f", "paint")
"""The green of the railway: dado, lever stand, shades."""

Leg = tuple[float, float, float, float]


class Way:
    """Straights and bends put end to end."""

    def __init__(self, x: float, y: float, a: float) -> None:
        self.p, self.a, self.pts, self.turn = np.array([x, y], float), math.radians(a), [np.array([x, y], float)], [math.radians(a)]

    def go(self, long: float, step: float = 0.16) -> Way:
        d = np.array([math.cos(self.a), math.sin(self.a)])
        n = max(1, round(long / step))
        for i in range(1, n + 1):
            self.pts.append(self.p + d * long * i / n)
            self.turn.append(self.a)
        self.p = self.pts[-1]
        return self

    def bend(self, degrees: float, r: float = BEND, step: float = 7.5) -> Way:
        """To the left if degrees are above 0."""
        s, n = math.copysign(1, degrees), max(2, round(abs(degrees) / step))
        c = self.p + s * r * np.array([-math.sin(self.a), math.cos(self.a)])
        a0 = self.a
        for i in range(1, n + 1):
            a = a0 + math.radians(degrees) * i / n
            self.pts.append(c - s * r * np.array([-math.sin(a), math.cos(a)]))
            self.turn.append(a)
        self.p, self.a = self.pts[-1], a0 + math.radians(degrees)
        return self

    def to(self, x: float | None = None, y: float | None = None) -> Way:
        """Straight on until x or y is reached."""
        d = (math.cos(self.a), math.sin(self.a))
        return self.go((x - self.p[0]) / d[0] if x is not None else ((y or 0.0) - self.p[1]) / d[1])


TX0, TY0, TX1 = TABLE[0] + 0.085, TABLE[1] + 0.085, TABLE[2] - 0.085
STEM = 5.07
"""How far from the front (y) the line comes along the back wall."""
TURN, OUT, LOOP_X = 0.62, 8.2, -0.8
"""Where on the bridge (x) the garden's line turns off; the back wall's outer face (y); where in the garden (x) its loop closes."""
LOOP = 0.13 - 0.45
"""The rails' top out there: a hand over the snow, which lies 0.45 under the floor."""
FORK = (5.34, STEM)
"""Where the street's loop leaves the stem; its two legs go to either side."""
DROP = (6.35, 5.62)
"""Along the front wall (x) it begins to fall, along the back wall (x) it has come down."""


@cache
def parts() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The run in its pieces, each (points, headings), in the order a train takes them; `stem` and `bridge` are run both ways."""
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def keep(name: str, w: Way) -> None:
        out[name] = np.array(w.pts), np.array(w.turn)
    # From the fork in the workshop to the fork at the street: over the hall, over the opening, over the window, down the right wall, along the back one
    w = Way(-1.35, 2.45, 0).to(x=1.06).bend(-90).to(y=0.31 + BEND).bend(90).to(x=8.29 - BEND).bend(90).to(y=STEM - BEND).bend(90).to(x=FORK[0])
    keep("stem", w)
    # Round the street, against the clock's way as one sees it from the window: right edge, front, left edge, through the wall, past the kitchen table, back at a slant
    r = FORK[0] - TX1
    w = Way(*FORK, 180).bend(90, r).to(y=TY0 + 0.36).bend(-90, 0.36).to(x=TX0 + 0.36).bend(-90, 0.36).to(y=5.62 - 0.36).bend(-90, 0.36)
    off = 5.62 - STEM
    slant = math.degrees(math.acos(1 - off / 2 / BEND))
    w.to(x=FORK[0] - 0.17 - 2 * BEND * math.sin(math.radians(slant))).bend(-slant, BEND, 5).bend(slant, BEND, 5).to(x=FORK[0])
    keep("street", w)
    # The workshop: straight across, or round by the street window
    w = Way(-1.35, 2.45, 180).bend(90).to(y=0.31 + BEND).bend(-90).to(x=-3.59 + BEND).bend(-90).to(y=2.45 - BEND).bend(-90).to(x=-1.35)
    keep("shop", w)
    # Out into the garden: off the bridge, down the passage over one's head, through the back wall, down a trestle in two great bends to a loop in the snow (tools/backs/by_engineer.py builds what is outside)
    w = Way(TURN, 2.45, 0).bend(90, 0.42).to(y=OUT).go(1.0).bend(90, 2.6).go(3.2).bend(-90, 2.6).bend(-90, 2.0).to(x=LOOP_X)
    keep("garden", w)
    w = Way(LOOP_X, 16.4, 0).to(x=5.2).bend(-90, 2.0).bend(-90, 2.0).to(x=3.2).bend(-90, 2.0).bend(90, 2.0)
    keep("loop", w)
    return out


def run(q: np.ndarray) -> np.ndarray:
    return np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]


@cache
def fall() -> tuple[float, float]:
    """From where to where along the stem it goes down, metres."""
    q, _a = parts()["stem"]
    s = run(q)
    front = next(float(np.interp(DROP[0], q[i : i + 2, 0], s[i : i + 2])) for i in range(len(q) - 1) if abs(q[i, 1] - 0.31) < 1e-6 and q[i, 0] <= DROP[0] <= q[i + 1, 0])
    back = next(float(np.interp(-DROP[1], -q[i : i + 2, 0], s[i : i + 2])) for i in range(len(q) - 1) if abs(q[i, 1] - STEM) < 1e-6 and q[i + 1, 0] <= DROP[1] <= q[i, 0])
    return front, back


def height(s: np.ndarray | float) -> np.ndarray:
    """Of the rails' top along the stem: level, an easy bend over, the rack, an easy bend out."""
    a, b = fall()
    t = np.clip((np.asarray(s, float) - a) / (b - a), 0, 1)
    e = 0.09
    # a trapezoid of slope: grows over e, holds, dies over e
    k = 1 / (1 - e)
    z = np.where(t < e, k * t * t / (2 * e), np.where(t > 1 - e, 1 - k * (1 - t) ** 2 / (2 * e), k * (t - e / 2)))
    return HIGH + (LOW_ - HIGH) * z


def with_height(name: str) -> np.ndarray:
    q, _ = parts()[name]
    if name == "garden":
        s = run(q)
        a = s[int(np.argmax(q[:, 1] > OUT + 0.1))]
        t = np.clip((s - a) / (s[-1] - 0.8 - a), 0, 1)
        e = 0.06
        k = 1 / (1 - e)
        return np.c_[q, HIGH + (LOOP - HIGH) * np.where(t < e, k * t * t / (2 * e), np.where(t > 1 - e, 1 - k * (1 - t) ** 2 / (2 * e), k * (t - e / 2)))]
    z = height(run(q)) if name == "stem" else np.full(len(q), {"shop": HIGH, "loop": LOOP}.get(name, LOW_))
    return np.c_[q, z]


def course(step: float = 0.04) -> np.ndarray:
    """The whole closed run, evenly: x, y, and z of the rails' top over the floor. The last point is not the first again."""
    stem = with_height("stem")
    q = np.vstack([stem, with_height("street")[1:], stem[::-1][1:], with_height("shop")[1:]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    t = np.linspace(0, s[-1], round(s[-1] / step), endpoint=False)
    return np.stack([np.interp(t, s, q[:, k]) for k in range(3)], -1)


def garden(step: float = 0.04) -> np.ndarray:
    """A second closed run, for a train that goes out into the snow and comes back: the workshop's loop, the bridge, the passage, the trestle, once round the garden, and home. Closed like `course`; both share the bridge and the workshop."""
    stem = with_height("stem")
    near = np.vstack([stem[: int(np.argmax(stem[:, 0] >= TURN))], [TURN, 2.45, HIGH]])
    out = with_height("garden")
    q = np.vstack([near, out[1:], with_height("loop")[1:], out[::-1][1:], near[::-1][1:], with_height("shop")[1:]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    t = np.linspace(0, s[-1], round(s[-1] / step), endpoint=False)
    return np.stack([np.interp(t, s, q[:, k]) for k in range(3)], -1)


def place(name: str, s: float) -> tuple[np.ndarray, float, float]:
    """A spot s metres along a piece: where the rails' top is, which way it runs and how it climbs, degrees."""
    q, r = with_height(name), run(parts()[name][0])
    a, b = (np.array([np.interp(v, r, q[:, k]) for k in range(3)]) for v in (s - 0.02, s + 0.02))
    d = b - a
    return (a + b) / 2, math.degrees(math.atan2(d[1], d[0])), math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))


def sideways(q: np.ndarray) -> np.ndarray:
    """To the left of the way, level."""
    d = np.gradient(q[:, :2], axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    return np.c_[-d[:, 1], d[:, 0], np.zeros(len(q))]


# --- Track
def ribbon(p: Mesh, q: np.ndarray, u0: float, u1: float, z0: float, z1: float, mat: str, tint: Tint, sides: str = "tlr") -> None:
    """A bar along the points q, from u0 to u1 left of them and z0 to z1 above. sides: t b l r."""
    n, e = len(q), sideways(q)
    up = np.array([0, 0, 1.0])
    row = lambda u, z: q + e * u + up * z
    faces = lambda s: [(i, i + 1, n + i + 1, n + i)[::s] for i in range(n - 1)]
    for side, (lo, hi, s) in {"t": (row(u0, z1), row(u1, z1), 1), "b": (row(u0, z0), row(u1, z0), -1), "l": (row(u1, z0), row(u1, z1), -1), "r": (row(u0, z0), row(u0, z1), 1)}.items():
        if side in sides:
            p.add(np.vstack([lo, hi]), faces(s), mat, tint, smooth=True)


def rivets(p: Mesh, spots: Sequence[tuple[float, float]], y: float, s: int, tint: Tint, mat: str = "paint", r: float = 0.0006) -> None:
    """Heads in a plate that looks along y, to the side s; spots: (x, z)."""
    v, f = [], []
    for x, z in spots:
        n = len(v)
        v += [(x - r, y, z), (x, y, z - r), (x + r, y, z), (x, y, z + r), (x, y + s * r * 0.8, z)]
        f += [(n + a, n + b, n + 4)[:: -s] for a, b in ((0, 1), (1, 2), (2, 3), (3, 0))]
    p.add(np.array(v), f, mat, tint, smooth=True)


def rails(p: Mesh, q: np.ndarray, ties: float = 0.026, seed: int = 0, rack: tuple[int, int] | None = None, open_: bool = False) -> None:
    """Track whose rails' top is at q. ties: how far apart the sleepers lie, 0 where nobody can see them. rack: from which point to which it has a toothed bar in its middle. open_: one looks up at it from below."""
    for s in (-1, 1):
        u = s * GAUGE / 2
        a, b = sorted((u, u + s * HEAD))
        ribbon(p, q, a, b, -RAIL, 0, "trim", (0.52, 0.50, 0.47, 0), "t")  # worn bright; as metal it only mirrored the dark
        ribbon(p, q, a, b, -RAIL, 0, "metal", srgb("#6a4c3a", "metal"), "lr")
    if rack:
        ribbon(p, q[rack[0] : rack[1] + 1], -0.0016, 0.0016, -RAIL, 0.0002, "metal", srgb("#5a5046", "metal"))
    if open_:
        for s in (-1, 1):
            u = s * GAUGE / 2
            a, b = sorted((u - s * 0.0008, u + s * (HEAD + 0.0008)))
            ribbon(p, q, a, b, -RAIL, -RAIL + 0.0006, "chrome", (0.26, 0.24, 0.22, 0.05), "blr")
    if not ties:
        return
    rng = np.random.default_rng(seed)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    long, wide, tall = TIE
    for t in np.arange(ties / 2, s[-1], ties):
        c = np.array([np.interp(t, s, q[:, k]) for k in range(3)])
        d = np.array([np.interp(t + 0.01, s, q[:, k]) - np.interp(t - 0.01, s, q[:, k]) for k in range(3)])
        with at(p, c - (0, 0, RAIL + tall), math.degrees(math.atan2(d[1], d[0])) + float(rng.normal(0, 1.2)), roll=-math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))):
            p.box((-wide / 2, -long / 2, 0), (wide / 2, long / 2, tall), "wood_raw", dim(CREOSOTE, float(rng.uniform(0.75, 1.3))), skip="" if open_ else "b")


def board(p: Mesh, q: np.ndarray, u0: float, u1: float, thick: float = 0.018, tint: Tint = WOOD) -> None:
    """The shelf under a stretch of track, its edges dressed."""
    ribbon(p, q - (0, 0, BED), u0, u1, -thick, 0, "oak", tint, "tblr")
    n, e = len(q), sideways(q)
    for i, s in ((0, 1), (n - 1, -1)):
        c = q[i] - (0, 0, BED)
        v = [c + e[i] * u + (0, 0, z) for u, z in ((u0, -thick), (u1, -thick), (u1, 0), (u0, 0))]
        p.poly(v[::-s], "oak", tint)


def bracket(p: Mesh, side: str, x: float, y: float, z: float, out: float) -> None:
    """Under a shelf whose lower face is z: a plate at the wall, an arm, a curved stay of flat iron, painted green."""
    from walls import on
    with on(p, side, x, y, z):
        p.box((-0.009, -0.004, -0.11), (0.009, 0, 0), "paint", GREEN, skip="kt")
        p.box((-0.009, -out, -0.004), (0.009, 0, 0), "paint", GREEN, skip="kt")
        t = np.linspace(0, math.pi / 2, 5)
        v = [(-0.004 * s, -0.004 - (out - 0.02) * (1 - math.cos(a)), -0.1 + 0.096 * math.sin(a) - k) for a in t for k in (0, 0.006) for s in (1, -1)]
        f = [(4 * i, 4 * i + 1, 4 * i + 5, 4 * i + 4)[::-1] for i in range(4)] + [(4 * i + 2, 4 * i + 3, 4 * i + 7, 4 * i + 6) for i in range(4)]
        f += [g for i in range(4) for g in ((4 * i, 4 * i + 4, 4 * i + 6, 4 * i + 2), (4 * i + 1, 4 * i + 3, 4 * i + 7, 4 * i + 5))]
        p.add(np.array(v), f, "paint", GREEN)


def rod(p: Mesh, x: float, y: float, z: float) -> None:
    """What a shelf hangs by where there is no wall: threaded rod from the ceiling, a plate, a nut."""
    p.tube([(x, y, z), (x, y, CEIL)], 0.003, "chrome", 6, STEEL, caps=False)
    with at(p, (x, y, CEIL), pitch=180):
        p.lathe([(0.016, 0), (0.0155, 0.002), (0.004, 0.003)], "metal", 12, tint=STEEL)
    for a, b in ((z - 0.023, z - 0.018), (z, z + 0.005)):
        p.lathe([(0.0004, a), (0.0062, a), (0.0062, b), (0.0004, b)], "metal", 5, (x, y, 0), STEEL)


def portal(p: Mesh, name: str) -> None:
    """A hole for the trains, its jambs lined, and round it on both sides what a tunnel has: cut stones with a keystone, drawn in small and painted by him."""
    h = HOLES[name]
    stone = lambda k: dim(srgb("#8d897e", "concrete"), k)
    from walls import along
    with along(p, h):
        a, b, lo, hi, z0, z1 = h.a, h.b, h.lo, h.hi, h.z0, h.z1
        for v in ([(a, lo, z0), (a, hi, z0), (a, hi, z1), (a, lo, z1)], [(b, lo, z1), (b, hi, z1), (b, hi, z0), (b, lo, z0)], [(a, hi, z1), (b, hi, z1), (b, lo, z1), (a, lo, z1)], [(a, lo, z0), (b, lo, z0), (b, hi, z0), (a, hi, z0)]):
            p.poly(v, "concrete", stone(0.55))
        for y, s in ((lo, 1), (hi, -1)):
            with at(p, ((a + b) / 2, y, 0), 0 if s > 0 else 180):
                w, t = (b - a) / 2, 0.011
                top = z1 + 0.024
                n = 5
                for k in (-1, 1):  # jambs, course on course, long and short by turns
                    for i in range(n):
                        c0, c1 = z0 + (z1 - z0) * i / n, z0 + (z1 - z0) * (i + 1) / n
                        wide = 0.034 if i % 2 else 0.022
                        x0, x1 = sorted((k * w, k * (w + wide)))
                        p.box((x0, -t + 0.0015 * ((i + k) % 2), c0 + 0.0008), (x1, 0, c1 - 0.0008), "concrete", stone(0.9 + 0.2 * ((i * 7 + k) % 3) / 2), skip="k")
                m = max(5, round((2 * w + 0.068) / 0.034) | 1)
                for i in range(m):  # the lintel's stones; the middle one stands proud and higher
                    x0, x1 = (-w - 0.034 + (2 * w + 0.068) * (i + e) / m for e in (0, 1))
                    key = i == m // 2
                    p.box((x0 + 0.0008, -t - 0.004 * key - 0.0015 * (i % 2), z1), (x1 - 0.0008, 0, min(top + 0.012 * key, CEIL - 0.002)), "concrete", stone((1.12, 0.92, 1.02)[i % 3]), skip="k")


def bridge(p: Mesh) -> None:
    """Over the hall, from wall to wall: two trusses of eleven panels under the track, so that nothing stands between one's eyes and the train, and one looks up through its open floor at the wheels."""
    x0, x1, y, z = -1.05, 1.25, 2.45, HIGH - BED
    half, tall, n = 0.034, 0.088, 11
    paint = srgb("#5b2a22", "paint")
    """Red lead, one coat; the green over it is for next year."""
    for s in (-1, 1):
        v = y + s * half
        p.box((x0, v - 0.0035, z - 0.009), (x1, v + 0.0035, z - 0.0005), "paint", paint, skip="lr")
        p.box((x0 + 0.02, v - 0.003, z - tall - 0.003), (x1 - 0.02, v + 0.003, z - tall + 0.003), "paint", paint)
        step = (x1 - x0) / n
        for i in range(n + 1):
            x = x0 + i * step
            if 0 < i < n:
                p.box((x - 0.0024, v - 0.0026, z - tall), (x + 0.0024, v + 0.0026, z - 0.008), "paint", paint, skip="bt")
                for h in (z - 0.012, z - tall + 0.001):  # gusset plates, a rivet in each
                    with at(p, (x, v + s * 0.0036, h), 0 if s < 0 else 180):
                        p.box((-0.0085, -0.0009, -0.005), (0.0085, 0, 0.007), "paint", dim(paint, 1.15), skip="k")
                        rivets(p, [(a, b) for a in (-0.0062, 0.0062) for b in (-0.0028, 0.0010, 0.0048)], -0.0009, -1, dim(paint, 1.2), r=0.0008)
            if i < n:
                a, b = (x, x + step) if i < n / 2 else (x + step, x)
                for q0, q1 in [((a, v, z - 0.008), (b, v, z - tall))] if i != n // 2 else [((x, v, z - 0.008), (x + step, v, z - tall)), ((x + step, v, z - 0.008), (x, v, z - tall))]:
                    p.tube([q0, q1], 0.0022, "paint", 5, paint, caps=False)
    for i in range(1, n):  # struts from truss to truss, a cross of wire in every other bay
        x = x0 + (x1 - x0) * i / n
        for h in (z - 0.007, z - tall):
            p.box((x - 0.0022, y - half, h - 0.0018), (x + 0.0022, y + half, h + 0.0018), "paint", paint, skip="fk")
        if i % 2 and i < n - 1:
            for s in (-1, 1):
                p.tube([(x, y - s * half, z - tall), (x + (x1 - x0) / n, y + s * half, z - tall)], 0.0012, "metal", 4, IRON, caps=False)
    for s in (-1, 1):  # a plank to walk on, for somebody three centimetres tall
        p.box((x0, y + s * 0.0345 - 0.0055, z - 0.0004), (x1, y + s * 0.0345 + 0.0055, z + 0.0012), "wood_raw", srgb("#6a5a48", "wood_raw"), skip="lr")
    for x, s in ((x0, 1), (x1, -1)):  # what its ends rest on
        p.box((min(x, x + s * 0.045), y - 0.05, z - tall - 0.022), (max(x, x + s * 0.045), y + 0.05, z - tall - 0.003), "oak", WOOD, skip="l" if s > 0 else "r")
        p.box((min(x, x + s * 0.03), y - 0.04, z - tall - 0.06), (max(x, x + s * 0.03), y + 0.04, z - tall - 0.022), "oak", dim(WOOD, 0.9), skip="lt" if s > 0 else "rt")


# --- All of it
def stretch(name: str, a: float, b: float) -> np.ndarray:
    """A piece's points from a to b metres along it, its ends cut where they are asked for."""
    q, s = with_height(name), run(parts()[name][0])
    t = np.r_[a, s[(s > a + 1e-4) & (s < b - 1e-4)], b]
    return np.stack([np.interp(t, s, q[:, k]) for k in range(3)], -1)


def reach(name: str, axis: int, value: float, nth: int = 0) -> float:
    """How far along a piece its x (0) or y (1) comes to a value, the nth time."""
    q, _ = parts()[name]
    s, hits = run(q), []
    for i in range(len(q) - 1):
        u, v = q[i, axis], q[i + 1, axis]
        if u != v and min(u, v) - 1e-9 <= value <= max(u, v) + 1e-9:
            hits.append(float(s[i] + (value - u) / (v - u) * (s[i + 1] - s[i])))
    return sorted({round(h, 5) for h in hits})[nth]


def line(a: Asset) -> None:
    """All that is not in the street itself (entown.py) nor at the kitchen table (enkitchen.py uses `rails`)."""
    p = a.near
    for name in ("p_bench", "p_hall", "p_out", "p_back", "p_pass", "p_yard"):
        portal(p, name)
    # To the garden: a shelf that leaves the bridge in a bend, follows the passage's right wall, crosses the kitchen's end on rods, and goes out
    q = stretch("garden", 0.0, reach("garden", 1, OUT - 0.02))
    rails(p, q, 0.0, 6)
    board(p, stretch("garden", 0.16, reach("garden", 1, OUT - 0.09)), -0.056, 0.056)
    for y in (2.95, 3.75, 4.55, 5.35, 5.95):
        bracket(p, "E", 1.25, y, HIGH - BED - 0.018, 0.27)
    for y in (6.85, 7.5):
        for x in (0.995, 1.085):
            rod(p, x, y, HIGH - BED)
    fork(p, (TURN - 0.03, 2.45, HIGH), 180)
    bridge(p)
    long = run(parts()["stem"][0])[-1]
    west, east = reach("stem", 0, -1.15), reach("stem", 0, 1.35)
    d0, d1 = fall()
    # In the wall and over the hall
    over = stretch("stem", west, east)
    rails(p, over, 0.026, 3, open_=True)
    # The railway's room: a shelf a hand wide on brackets, down to the street
    hang = stretch("stem", east, long)
    i0, i1 = (int(np.argmin(abs(np.r_[0, np.cumsum(np.hypot(*np.diff(hang[:, :2], axis=0).T))] + east - d))) for d in (d0, d1))
    rails(p, hang, 0.0, 4, (i0, i1))
    seen = stretch("stem", d0 + 2.2, long)  # low enough to look down on
    rails_ties(p, seen)
    board(p, hang, -0.058, 0.085)
    for v in np.arange(0.62, 1.9, 0.58):
        bracket(p, "W", 1.35, float(v), HIGH - BED - 0.018, 0.17)
    s_at = lambda axis, value, nth=0: float(np.interp(reach("stem", axis, value, nth), run(parts()["stem"][0]), with_height("stem")[:, 2])) - BED - 0.018
    for x in (1.95, 2.75, 3.2, 4.3, 5.1, 6.2, 6.95, 7.7):
        if not 3.35 - 0.02 < x < 6.07:
            bracket(p, "S", x, 0.18, s_at(0, x), 0.17)
    for x in (3.9, 4.7, 5.5):  # over the window it hangs from the ceiling
        rod(p, x, 0.31 + 0.05, HIGH - BED)
    for y in (0.85, 1.65, 2.45, 3.25, 4.05, 4.6):
        bracket(p, "E", 8.42, y, s_at(1, y, -1), 0.17)
    for x in (7.8, 7.1, 6.4, 5.75):
        bracket(p, "N", x, 5.2, s_at(0, x, -1), 0.17)
    # The workshop's loop: along the street wall and the left one on brackets, across the room on rods
    q = with_height("shop")
    rails(p, q, 0.0, 5)
    board(p, q, -0.06, 0.06)
    tail = stretch("stem", 0, west)
    rails(p, tail, 0.0)
    board(p, tail, -0.06, 0.06)
    for x in (-3.1, -1.95):
        bracket(p, "S", x, 0.18, HIGH - BED - 0.018, 0.18)
    for y in (0.8, 1.4, 1.95):
        bracket(p, "W", -3.72, y, HIGH - BED - 0.018, 0.18)
    for x, y in ((-3.0, 2.40), (-3.0, 2.50), (-2.2, 2.40), (-2.2, 2.50), (-1.42, 2.50), (-1.42, 2.40), (-1.72, 1.5), (-1.82, 1.5), (-1.72, 0.8), (-1.82, 0.8)):
        rod(p, x, y, HIGH - BED)
    fork(p, np.array((-1.35, 2.45, HIGH)), 180)


def rails_ties(p: Mesh, q: np.ndarray, ties: float = 0.032) -> None:
    """Sleepers alone, under rails that are there."""
    rng = np.random.default_rng(11)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    long, wide, tall = TIE
    for t in np.arange(ties / 2, s[-1], ties):
        c = np.array([np.interp(t, s, q[:, k]) for k in range(3)])
        d = np.array([np.interp(t + 0.01, s, q[:, k]) - np.interp(t - 0.01, s, q[:, k]) for k in range(3)])
        with at(p, c - (0, 0, RAIL + tall), math.degrees(math.atan2(d[1], d[0])), roll=-math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))):
            p.box((-wide / 2, -long / 2, 0), (wide / 2, long / 2, tall), "wood_raw", dim(CREOSOTE, float(rng.uniform(0.75, 1.3))), skip="b")


def fork(p: Mesh, c: Sequence[float], a: float) -> None:
    """What a turnout has beside its rails: a throw rod, a small stand with a target, green to the straight way."""
    with at(p, np.asarray(c, float) - (0, 0, BED), a):
        p.box((-0.004, -0.03, 0.002), (0.004, 0.052, 0.004), "metal", IRON, skip="b")
        p.box((-0.008, 0.044, 0), (0.008, 0.06, 0.006), "metal", IRON, skip="b")
        p.tube([(0, 0.052, 0.006), (0, 0.052, 0.034)], 0.0012, "metal", 6, IRON, caps=False)
        with at(p, (0, 0.052, 0.034)):
            for s in (-1, 1):
                with at(p, (0, 0, 0), 90 * s, pitch=90):
                    p.lathe([(0.0062, 0.0009), (0.0004, 0.0012)], "paint", 14, tint=srgb("#2a7a44"))


def pole_wire(p: Mesh, q0: Sequence[float], q1: Sequence[float], sag: float, r: float, tint: Tint, sides: int = 5, n: int = 14) -> np.ndarray:
    """A wire in the air from one place to another, hanging by its own weight."""
    t = np.linspace(0, 1, n)
    a, b = np.asarray(q0, float), np.asarray(q1, float)
    q = a + (b - a) * t[:, None] - np.outer(4 * sag * t * (1 - t), (0, 0, 1.0))
    p.tube(q, r, "plastic", sides, tint, caps=False)
    return q


def insulator(p: Mesh, k: float = 1.0) -> None:
    """Pressed glass on a turned wooden pin, sea green, as they stood on every pole beside a railway: petticoat, groove for the wire, crown. Stands on z 0."""
    p.lathe([(0.0135 * k, 0), (0.0145 * k, 0.004 * k), (0.011 * k, 0.018 * k), (0.0095 * k, 0.034 * k)], "oak", 10, tint=(0.4, 0.38, 0.36, 0.1))
    glass = srgb("#4f8f86", "glaze")
    prof = [(0.024, 0.020), (0.0335, 0.022), (0.035, 0.028), (0.032, 0.046), (0.0268, 0.052), (0.0262, 0.057), (0.0205, 0.062), (0.0205, 0.068), (0.0258, 0.0725), (0.0255, 0.082), (0.0205, 0.093), (0.011, 0.0985), (0.0004, 0.0995)]
    p.lathe([(r * k, z * k) for r, z in prof], "glaze", 16, tint=glass)
    p.lathe([(0.010 * k, 0.026 * k), (0.024 * k, 0.020 * k)], "glaze", 16, tint=dim(glass, 0.5))


__all__ = ["BED", "BRASS", "FORK", "GREEN", "IRON", "SHELF", "STEEL", "WOOD", "ball", "board", "course", "fork", "garden", "insulator", "line", "pairwise", "parts", "place", "pole_wire", "portal", "rails", "reach", "run", "stretch", "with_height"]
