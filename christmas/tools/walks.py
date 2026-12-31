"""How each house has cleared its way to the door, or has not: shovel strokes, a neighbour's machine, the snow thrown beside them.

The plan's ground has a cell every 25 cm and cannot hold an edge. So a walk is made twice: tools/plan.py takes the ground down a little and heaps up what was thrown (`Cleared.low`, `.bank`, `.trodden`), and the cut
itself is a list of strokes (`Cleared.marks`) that the page presses into the snow before all prints (src/world/tracks.ts). Everything in a lot's own metres: x as in tools/houses, z out from the front.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import NamedTuple

import numpy as np

Array = np.ndarray
Point = tuple[float, float]
STROKE, TYRE, CLODS, PATCH = 8, 1, 5, 7
"""Pictures on the page's sheet of prints (src/world/boots.ts); 8 is a rectangle the shader draws."""

EDGE = 0.58
"""How much of a walk's depth is cut with an edge."""


class Walk(NamedTuple):
    """One stretch, cleared by one kind of hand. blade: how wide the shovel is; push: how far it goes at once; loose: how carelessly, 0 to 1; fill: how much has snowed on it since, 0 bare to 1 white;
    throw: how much lies to the left and to the right of the way."""

    way: Sequence[Point]
    wide: float = 0.9
    blade: float = 0.46
    push: float = 0.6
    loose: float = 0.3
    fill: float = 0.55
    deep: float = 0.085
    """How far down it goes; EDGE of it as an edge, the rest in the ground's own cells. The page looks for a floor step by step, so every centimetre of edge costs time on every pixel of it."""
    throw: tuple[float, float] = (1.0, 1.0)
    bank: float = 0.15
    joints: float = 0.0
    """Metres between the grooves of a concrete walk that is swept clean enough to show them."""


WALKS: dict[str, list[Walk]] = {
    # Three boys sent out with three shovels: three lanes that do not quite meet.
    "show": [Walk([(0.0, 1.85), (0.0, 2.5)], 1.6, 0.4, 0.42, 0.6, 0.6), Walk([(-0.3, 2.62), (2.0, 2.7)], 1.25, 0.4, 0.42, 0.75, 0.6)],
    # First house, first snow, no shovel: a dustpan. It stands where they gave up.
    "couple": [Walk([(0.1, 1.65), (0.16, 2.7), (0.36, 3.75)], 0.62, 0.25, 0.24, 1.0, 0.35, 0.075, (0.5, 0.8), 0.06)],
    # Paid for: straight as a ruler, down to the concrete, salted.
    "icicles": [Walk([(0, 1.8), (0, 12.0)], 1.2, 0.66, 1.1, 0.0, 0.08, 0.095, (0.9, 0.9), 0.16, 1.2), Walk([(0.6, 3.6), (4.8, 3.6)], 1.0, 0.56, 1.1, 0.0, 0.08, 0.095, (0.9, 0.9), 0.16, 1.2)],
    # Two shovels side by side, his and hers. And the hydrant, for somebody has to.
    "candles": [Walk([(-0.24, 2.3), (-0.22, 3.4), (0.35, 4.12), (7.4, 4.15)], 0.5, 0.5, 0.62, 0.12, 0.5, 0.085, (0.1, 1.0)), Walk([(0.24, 2.3), (0.22, 3.1), (0.6, 3.68), (7.4, 3.72)], 0.36, 0.36, 0.45, 0.35, 0.62, 0.075, (1.0, 0.1))],
    # Four children, sand shovels and one real one, and more snow thrown at each other than aside.
    "kids": [Walk([(0.05, 1.3), (-0.1, 2.3), (-1.3, 3.05), (-2.4, 2.6), (-3.9, 3.0)], 0.85, 0.27, 0.26, 1.0, 0.45, 0.07, (1.0, 1.0), 0.1)],
    # One shovel's width, as far as the shovel.
    "blue": [Walk([(0, 1.35), (0.05, 1.95), (0.5, 2.22), (2.85, 2.2)], 0.5, 0.47, 0.55, 0.18, 0.5, 0.09, (1.0, 0.15), 0.13)],
    # Measured. Right angles, one side for the snow, salt.
    "engineer": [Walk([(0.05, 1.8), (0.05, 3.55)], 1.0, 0.5, 0.75, 0.02, 0.12, 0.095, (1.0, 0.0), 0.15), Walk([(0.55, 3.55), (-4.0, 3.55)], 1.0, 0.5, 0.75, 0.02, 0.12, 0.095, (0.0, 1.0), 0.15)],
    # Shovelled this afternoon, before forty feet went over it (the feet: tracks.ts).
    "party": [Walk([(0.05, 1.5), (0.0, 2.6), (-1.2, 3.3), (-5.4, 3.4)], 1.2, 0.5, 0.6, 0.4, 0.8, 0.075), Walk([(0.05, 2.8), (0.2, 12.0)], 1.0, 0.5, 0.6, 0.4, 0.8, 0.075)],
    # Two passes of a machine that is not hers. Its tracks lead next door.
    "grandmother": [Walk([(0, 1.55), (0, 12.1)], 1.22, 0.63, 1.6, 0.0, 0.45, 0.1, (0.5, 0.45), 0.13)],
    # Two generations side by side, wide enough for a wheelchair.
    "dinner": [Walk([(0, 2.05), (0, 12.0)], 1.5, 0.52, 0.65, 0.2, 0.4, 0.09), Walk([(-0.75, 4.1), (-7.8, 4.1)], 1.0, 0.52, 0.65, 0.25, 0.5)],
    # Tidy where it shows.
    "ladder": [Walk([(0, 1.3), (0.05, 2.1), (0.7, 2.62), (4.4, 2.62)], 0.95, 0.5, 0.6, 0.12, 0.5)],
}
"""`dark` is not here: nobody clears it. Nor is `den`: he has done his neighbour's and not his own."""
DRIVES = {"show": 0.72, "icicles": 0.42, "candles": 0.6, "kids": 0.85, "blue": 0.7, "engineer": 0.45, "party": 0.85, "den": 0.9, "dinner": 0.6, "ladder": 0.6}
"""Drives somebody has cleared, and how much has snowed on them since."""


def smooth(a: float, b: float, x: Array) -> Array:
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def beside(way: Sequence[Point], x: Array, z: Array) -> tuple[Array, Array]:
    """How far each spot is from a line, and on which side of it (1 left, -1 right, going along it)."""
    best, side = np.full(np.shape(x), 1e9), np.zeros(np.shape(x))
    for (ax, az), (bx, bz) in pairwise(way):
        dx, dz = bx - ax, bz - az
        t = np.clip(((x - ax) * dx + (z - az) * dz) / (dx * dx + dz * dz), 0, 1)
        d = np.hypot(x - ax - t * dx, z - az - t * dz)
        nearer = d < best
        best, side = np.where(nearer, d, best), np.where(nearer, np.sign((x - ax) * dz - (z - az) * dx), side)
    return best, side


def along(way: Sequence[Point], s: float) -> tuple[float, float, float, float]:
    """A place s metres along a line, and which way it goes there."""
    p = np.array(way, float)
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    at = lambda q: np.array([np.interp(np.clip(q, 0, run[-1]), run, p[:, k]) for k in (0, 1)])
    d = at(s + 0.12) - at(s - 0.12)
    d /= max(math.hypot(*d), 1e-9)
    x, z = at(s)
    return float(x), float(z), float(d[0]), float(d[1])


def length(way: Sequence[Point]) -> float:
    return float(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in pairwise(way)))


class Cleared:
    """What all houses together have done to the ground."""

    def __init__(self, shape: tuple[int, int]) -> None:
        self.low, self.bank, self.trodden = np.zeros(shape), np.zeros(shape), np.zeros(shape)
        self.marks: list[tuple[float, ...]] = []
        """x, z, heading, width, length, depth, fill, picture: in the plan's metres, oldest first."""
        self._strokes: list[tuple[float, ...]] = []

    def cut(self, x: float, z: float) -> float:
        """How far below the ground's own height it has been cleared at a spot of the plan."""
        for a, b, h, w, l, deep in reversed(self._strokes):
            u, v = (x - a) * math.cos(h) - (z - b) * math.sin(h), -(x - a) * math.sin(h) - (z - b) * math.cos(h)
            if abs(u) < w / 2 and abs(v) < l / 2:
                return deep
        return 0.0

    def mark(self, x: float, z: float, heading: float, w: float, l: float, deep: float, fill: float, cell: int) -> None:
        self.marks.append((round(x, 3), round(z, 3), round(heading, 3), round(w, 3), round(l, 3), round(deep, 4), round(fill, 2), cell))
        if cell == STROKE and w > 0.1:
            self._strokes.append((x, z, heading, w, l, deep))

    def lay(self, lot: dict, place: Callable[[float, float], Point], lx: Array, lz: Array, where: tuple[slice, slice], lumps: Array, clear: Array) -> None:
        """One lot. place: from its metres to the plan's; lx, lz: its metres on the cells `where`; lumps: noise on them; clear: 1 where snow may be heaped, 0 against walls."""
        name, rng = lot["name"], np.random.default_rng([19, *lot["name"].encode()])
        low, bank, trodden = self.low[where], self.bank[where], self.trodden[where]

        def put(x: float, z: float, dx: float, dz: float, w: float, l: float, deep: float, fill: float, cell: int) -> None:
            X, Z = place(x, z)
            X1, Z1 = place(x + dx, z + dz)
            self.mark(X, Z, math.atan2(-(X1 - X), -(Z1 - Z)), w, l, deep, fill, cell)

        def strokes(o: Walk) -> None:
            long, lanes = length(o.way), max(1, round(o.wide / (o.blade * 0.94)))
            for k in range(lanes):
                off = (k - (lanes - 1) / 2) * (o.wide - o.blade) / max(1, lanes - 1)
                s = rng.uniform(0, 0.3) * o.loose
                while s < long - 0.05:
                    l = o.push * (1.22 + rng.uniform(-0.25, 0.3) * o.loose)
                    x, z, dx, dz = along(o.way, min(s + l / 2, long - l * 0.35))
                    side, turn = off + rng.normal(0, 0.05) * o.loose, rng.normal(0, 0.13) * o.loose
                    c, q = math.cos(turn), math.sin(turn)
                    put(x + dz * side, z - dx * side, dx * c - dz * q, dx * q + dz * c, o.blade * (1 + 0.1 * o.loose * rng.uniform(-1, 1)), l, EDGE * o.deep * (1 + 0.14 * o.loose * rng.uniform(-1, 1)), float(np.clip(o.fill + (0.03 + 0.07 * o.loose) * rng.normal(), 0, 1)), STROKE)
                    s += o.push * (0.92 + 0.16 * rng.uniform(-1, 1) * o.loose)
            if o.joints:
                for s in np.arange(o.joints, long, o.joints):
                    x, z, dx, dz = along(o.way, s)
                    put(x, z, dz, -dx, 0.028, o.wide * 0.96, EDGE * o.deep + 0.007, 0.0, STROKE)

        def thrown(o: Walk) -> None:
            """Clods beside it: large ones near, crumbs farther out."""
            long = length(o.way)
            for side, much in ((1, o.throw[0]), (-1, o.throw[1])):
                for _ in range(int(long * (9 + 9 * o.loose) * much)):
                    x, z, dx, dz = along(o.way, rng.uniform(0, long))
                    far = rng.random() < 0.6 * o.loose
                    off = side * (o.wide / 2 + (rng.uniform(0.5, 1.1) if far else 0.13 + abs(rng.normal(0.12, 0.13))))
                    size = rng.uniform(0.35, 0.8) if far else rng.uniform(1.0, 1.8)
                    turn = rng.uniform(0, 6.28)
                    if self.cut(*place(x + dz * off, z - dx * off)):
                        continue  # nobody throws it where he has just cleared
                    put(x + dz * off, z - dx * off, math.cos(turn), math.sin(turn), 0.24 * size, 0.42 * size, rng.uniform(0.035, 0.085) * (0.6 if far else 0.7 + 3 * o.bank), rng.uniform(0.15, 0.55), CLODS)

        def shape(o: Walk) -> None:
            nonlocal low, bank, trodden
            d, side = beside(o.way, lx, lz)
            half = o.wide / 2
            low[:] = np.maximum(low, smooth(half - 0.02, half - 0.24, d))
            trodden[:] = np.maximum(trodden, smooth(half - 0.04, half - 0.26, d) * (0.92 - 0.35 * o.fill))
            much = np.where(side > 0, o.throw[0], o.throw[1])
            bank[:] = np.maximum(bank, 1.25 * o.bank * much * np.exp(-(((d - half - 0.27) / 0.21) ** 2)) * np.clip(0.8 + 0.6 * lumps, 0.2, 1.8) * clear)

        for o in WALKS.get(name, []):
            shape(o)
        # What was thrown does not lie in what was cleared.
        bank[:] *= 1 - smooth(0.1, 0.6, low)
        if name in DRIVES:
            x0, half = lot["drive"], lot["wide"] / 2
            for k in range(n := round(lot["wide"] / 0.62)):
                x = x0 - half + (k + 0.5) * lot["wide"] / n
                for z in np.arange(0.9, 12.2, 1.35):
                    a = 1 if k % 2 else -1
                    # Toward the road, cars and the plough have carried snow over it again, and nobody's pushes ended in one line.
                    worn = float(smooth(8.6, 11.6, np.float64(z)))
                    if z > 11 and rng.random() < 0.5:
                        continue
                    put(x + rng.normal(0, 0.03), z + rng.normal(0, 0.08 + 0.3 * worn), rng.normal(0, 0.03 + 0.05 * worn), a, lot["wide"] / n + 0.06, 1.75, 0.034 * (1 - 0.45 * worn) * rng.uniform(0.9, 1.1),
                        float(np.clip(DRIVES[name] + (0.97 - DRIVES[name]) * worn + 0.05 * rng.normal(), 0, 1)), STROKE)
            for side in (-1, 1):
                for _ in range(100):
                    size, turn = rng.uniform(0.6, 1.7), rng.uniform(0, 6.28)
                    put(x0 + side * (half + 0.08 + abs(rng.normal(0.16, 0.2))), rng.uniform(1.8, 11.4), math.cos(turn), math.sin(turn), 0.24 * size, 0.42 * size, rng.uniform(0.03, 0.09), rng.uniform(0.2, 0.6), CLODS)
        for o in WALKS.get(name, []):
            strokes(o)
        for o in WALKS.get(name, []):
            thrown(o)
        if name == "candles":
            self._hydrant(put, low, trodden, lx, lz, rng)
        if name == "grandmother":
            self._plume(put, bank, lx, lz, rng)

    @staticmethod
    def _hydrant(put: Callable, low: Array, trodden: Array, lx: Array, lz: Array, rng: np.random.Generator) -> None:
        """Dug free all round and out to the road, as the notice in the paper asks one to."""
        x0, z0 = -0.3, 11.25
        d = np.hypot(lx - x0, lz - z0)
        low[:] = np.maximum(low, smooth(0.8, 0.5, d))
        trodden[:] = np.maximum(trodden, 0.7 * smooth(0.75, 0.5, d))
        for a in np.arange(0, 6.28, 0.42):
            put(x0 + 0.52 * math.cos(a), z0 + 0.52 * math.sin(a), math.cos(a + rng.normal(0, 0.1)), math.sin(a), 0.46, 0.62, 0.085, 0.5, STROKE)
        for _ in range(34):
            a, r, size, turn = rng.uniform(2.9, 6.6), rng.uniform(0.88, 1.25), rng.uniform(0.6, 1.3), rng.uniform(0, 6.28)
            put(x0 + r * math.cos(a), z0 + r * math.sin(a), math.cos(turn), math.sin(turn), 0.24 * size, 0.42 * size, rng.uniform(0.04, 0.09), rng.uniform(0.2, 0.5), CLODS)

    @staticmethod
    def _plume(put: Callable, bank: Array, lx: Array, lz: Array, rng: np.random.Generator) -> None:
        """What the machine's chute blew over the lawn: a low fan along the way, highest two metres off, and its chevrons down the middle of each lane."""
        d = -lx - 0.6
        bank[:] += 0.09 * np.clip(d / 0.5, 0, 1) * np.exp(-(((d - 1.5) / 0.8) ** 2)) * smooth(2.4, 3.4, lz) * smooth(11.6, 10.6, lz) * (0.8 + 0.2 * np.sin(lz * 2.1))
        for _ in range(210):
            size, turn = 0.35 + 0.7 * rng.random() ** 2, rng.uniform(0, 6.28)
            put(-0.75 - abs(rng.normal(1.35, 0.75)), rng.uniform(2.8, 11.2), math.cos(turn), math.sin(turn), 0.24 * size, 0.42 * size, rng.uniform(0.02, 0.06), rng.uniform(0.15, 0.5), CLODS)


def tyres(c: Cleared, way: Sequence[Point], half: float, fill: float, rng: np.random.Generator, deep: float = 0.028) -> None:
    """Two narrow wheels pushed along a line of the plan."""
    for s in np.arange(0, length(way), 0.2):
        x, z, dx, dz = along(way, float(s))
        for side in (-half, half):
            c.mark(x + dz * side + rng.normal(0, 0.006), z - dx * side + rng.normal(0, 0.006), math.atan2(-dx, -dz), 0.17, 0.42, deep, fill, TYRE)


def sledge(c: Cleared, way: Sequence[Point], fill: float, rng: np.random.Generator, wide: float = 0.44, deep: float = 0.036) -> None:
    """What a plastic sled leaves that somebody pulls: a smooth shallow lane, a little wider where it slewed round a corner. It wipes out the feet that went before it."""
    s, sway = 0.0, rng.uniform(0, 6)
    while s < length(way) - 0.6:
        x, z, dx, dz = along(way, s + 0.6)
        off = 0.16 * math.sin(s * 0.33 + sway) + 0.05 * math.sin(s * 1.3)
        turn = 0.05 * math.cos(s * 0.33 + sway)
        c.mark(x + dz * off, z - dx * off, math.atan2(-dx, -dz) + turn, wide * (1 + 0.08 * float(rng.uniform(-1, 1))), 1.45, deep * (1 + 0.2 * float(rng.uniform(-1, 1))), fill, STROKE)
        s += 0.95
