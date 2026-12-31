"""Roofs and what the snow does on them; gutters, chimneys, pipes, icicles.

A roof is told by its deck: x0..x1 along the ridge, y0..y1 across, overhangs included, z the height of the shingles at the eave. Snow is laid when all roofs of a house
are known, so that it fills the valleys between them and nobody pays for snow under another roof.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from kit import PLAIN, Mesh, srgb
from shell import BLACK, WHITE, House, Tint, hue, rimmed, ripple, smooth, square

SNOW = 0.225
"""How thick it lies on a cold roof, metres."""


@dataclass
class Roof:
    x0: float
    x1: float
    y0: float
    y1: float
    z: float
    pitch: float
    hips: tuple[bool, bool] = (False, False)
    shed: bool = False
    thick: float = SNOW
    over: tuple[float, float, float, float] = (0.17, 0.17, 0.06, 0.06)
    """How far snow hangs out past the deck: front (over the gutter), back, left, right."""
    warm: list[tuple[float, float, float]] = field(default_factory=list)
    """x, y, radius: pipes and flues with a ring melted round them"""
    slides: list[tuple[float, float, float]] = field(default_factory=list)
    """x, width, how far up from the front eave the snow has come away"""
    runs: list[tuple[float, float]] = field(default_factory=list)
    """where a gutter hangs along the front eave"""
    m: np.ndarray = field(default_factory=lambda: np.eye(4))
    seed: float = 0.0
    fascia: float = 0.16
    walls: tuple[float, float, float, float] = (0, 0, 0, 0)
    """what stands below it: x0, x1, y0, y1 in its own frame"""
    cut: Sequence[tuple[float, float, float, float]] = ()
    """x0, x1, y0, y1 left out of its front deck, under dormers one can look out of"""
    clear: float = 0.3
    """how far below its own snow that of another roof is left out within these walls"""

    def deck(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x, y = np.asarray(x, float), np.asarray(y, float)
        if self.shed:
            return self.z + self.pitch * (y - self.y0)
        h = np.minimum(y - self.y0, self.y1 - y)
        for hip, d in zip(self.hips, (x - self.x0, self.x1 - x)):
            if hip:
                h = np.minimum(h, d)
        return self.z + self.pitch * h

    def rounded(self, x: np.ndarray, y: np.ndarray, k: float = 0.13) -> np.ndarray:
        """The deck with its ridge and hips softened, as thick snow does."""
        if self.shed:
            return self.deck(x, y)
        parts = [y - self.y0, self.y1 - y]
        parts += [d for hip, d in zip(self.hips, (x - self.x0, self.x1 - x)) if hip]
        s = np.stack(parts)
        low = s.min(0)
        return self.z + self.pitch * (low - k * np.log(np.exp(-(s - low) / k).sum(0)))

    @property
    def front(self) -> float:
        """How high a wall under the front eave has to go."""
        return self.z - self.fascia + 0.03

    def gable(self, wide: float, start: float | None = None, turn: bool = False) -> list[tuple[float, float]]:
        """The upper edge of a gable wall `wide` from front to back that starts at y = start (the front wall), for House.wall's tops. turn: seen from the left end."""
        a = 0.0 if start is None else start
        ym = (self.y0 + self.y1) / 2
        t = [(0.0, a), *([(ym - a, ym)] if a < ym < a + wide and not self.shed else []), (wide, a + wide)]
        t = [(u, float(self.deck(np.array((self.x0 + self.x1) / 2), np.array(y))) - 0.03) for u, y in t]
        return [(wide - u, z) for u, z in t[::-1]] if turn else t

    @property
    def ridge(self) -> float:
        return self.z + self.pitch * ((self.y1 - self.y0) if self.shed else (self.y1 - self.y0) / 2)

    def above(self, xw: np.ndarray, yw: np.ndarray) -> np.ndarray:
        """Height of the snow over a place in the house's own axes; far below where the roof is not."""
        inv = np.linalg.inv(self.m)
        p = np.stack([xw, yw, np.zeros_like(xw), np.ones_like(xw)])
        x, y = np.tensordot(inv, p, 1)[:2]
        inside = (x > self.x0 + 0.02) & (x < self.x1 - 0.02) & (y > self.y0 + 0.02) & (y < self.y1 - 0.02)
        return np.where(inside, self.rounded(x, y) + self.m[2, 3] + self.thick, -1e3)

    def within(self, xw: np.ndarray, yw: np.ndarray) -> np.ndarray:
        """Places inside the walls under this roof, not just under its eaves."""
        x, y = np.tensordot(np.linalg.inv(self.m), np.stack([xw, yw, np.zeros_like(xw), np.ones_like(xw)]), 1)[:2]
        return (x > self.walls[0] + 0.12) & (x < self.walls[1] - 0.12) & (y > self.walls[2] + 0.12) & (y < self.walls[3] - 0.12)


def roof(h: House, x0: float, x1: float, y0: float, y1: float, z: float, pitch: float, hips: tuple[bool, bool] = (False, False), shed: bool = False, walls: tuple[float, float, float, float] | None = None, tint: Tint = PLAIN,
         trim: Tint = WHITE, gutters: Sequence[tuple[float, float]] | None = None, back_gutter: bool = True, fascia: float = 0.16, rakes: tuple[bool, bool] = (True, True), soffit: str = "siding", frieze: float = 0.11,
         cut: Sequence[tuple[float, float, float, float]] = (), **more: object) -> Roof:
    """Deck, fascia, soffits, rake boards and gutters. walls: the planes of the walls below (x0, x1, y0, y1), where soffits end. gutters: runs along the front eave.
    Under a gable's edge the soffit climbs with it; where it comes down to the eave's level one it ends in a box, whose cheek hangs below the edge board. soffit: `siding` for panels, `trim` for boards.
    frieze: how tall the board is that covers the joint between wall and soffit. cut: x0, x1, y0, y1 left out of the front deck, under dormers one can look out of."""
    m = h.m
    r = Roof(x0, x1, y0, y1, z, pitch, hips, shed, cut=cut, m=m.frames[-1].copy(), seed=len(h.roofs) * 1.7 + sum(map(ord, h.a.name)) % 17, fascia=fascia, **more)  # type: ignore[arg-type]
    if gutters is None:
        gutters = [(x0, x1)]
    if not gutters:
        r.over = (0.07, *r.over[1:])
    if not back_gutter:
        r.over = (r.over[0], 0.07, *r.over[2:])
    h.roofs.append(r)
    r.walls = wx0, wx1, wy0, wy1 = walls or (x0 + 0.3, x1 - 0.3, y0 + 0.4, y1 - 0.4)
    ym = y1 if shed else (y0 + y1) / 2
    top = r.ridge
    inset = (y1 - y0) / 2
    a, b = x0 + (inset if hips[0] else 0), x1 - (inset if hips[1] else 0)
    if cut:  # in strips from eave to ridge, each with its hole
        up = lambda y: z + pitch * (y - y0)
        edges = sorted({x0, x1, *(q for c in cut for q in c[:2])})
        for u0, u1 in itertools.pairwise(edges):
            holes = [(c[2], c[3]) for c in cut if c[0] < (u0 + u1) / 2 < c[1]]
            v = y0
            for c0, c1 in [*holes, (ym, ym)]:
                m.poly([(u0, v, up(v)), (u1, v, up(v)), (u1, c0, up(c0)), (u0, c0, up(c0))], "shingle", tint)
                v = c1
    else:
        m.poly([(x0, y0, z), (x1, y0, z), (b, ym, top), (a, ym, top)], "shingle", tint)
    if not shed:
        m.poly([(x1, y1, z), (x0, y1, z), (a, ym, top), (b, ym, top)], "shingle", tint)
        for hip, pts in zip(hips, ([(x0, y1, z), (x0, y0, z), (a, ym, top)], [(x1, y0, z), (x1, y1, z), (b, ym, top)])):
            if hip:
                m.poly(pts, "shingle", tint)
    low = z - fascia
    under = low + 0.015

    def face(q: list[tuple[float, float, float]], ahead: bool, mat: str = "trim", across: bool = False) -> None:
        """across: panels lie from the wall out, not along it."""
        q = q if ahead else q[::-1]
        m.poly(q, mat, trim, np.array([(v, u) for u, v, _ in q]) if across else None)

    # Eaves: a board on edge and a boxed underside.
    face([(x0, y0, low), (x1, y0, low), (x1, y0, z), (x0, y0, z)], True)
    face([(x0, wy0, under), (x1, wy0, under), (x1, y0, under), (x0, y0, under)], True, soffit, True)
    if not shed:
        face([(x1, y1, low), (x0, y1, low), (x0, y1, z), (x1, y1, z)], True)
        face([(x0, y1, under), (x1, y1, under), (x1, wy1, under), (x0, wy1, under)], True, soffit, True)
    if frieze and not shed:
        for y, s in ((wy0, -1), (wy1, 1)):
            q = [(wx0, y + s * 0.022, under - frieze), (wx1, y + s * 0.022, under - frieze), (wx1, y + s * 0.022, under), (wx0, y + s * 0.022, under)]
            face(q, s < 0)
            if h.fine:
                face([q[0], q[1], (wx1, y, under - frieze), (wx0, y, under - frieze)], s > 0)
    for hip, on, x, wx, s in zip(hips, rakes, (x0, x1), (wx0, wx1), (-1, 1)):
        out = wx + s * 0.022
        if hip:
            face([(x, y1, low), (x, y0, low), (x, y0, z), (x, y1, z)], s < 0)
            face([(x, wy0, under), (x, wy1, under), (wx, wy1, under), (wx, wy0, under)], s < 0, soffit)
            if frieze:
                face([(out, wy1, under - frieze), (out, wy0, under - frieze), (out, wy0, under), (out, wy1, under)], s < 0)
            continue
        if not on:
            continue
        for ya, yb, yw, zb in [(y0, ym, wy0, top)] + ([] if shed else [(y1, ym, wy1, top)]):
            ahead = (yb > ya) == (s > 0)
            zw = pitch * abs(yw - ya)  # how far the edge has climbed over the wall below
            face([(x, ya, low), (x, yb, zb - fascia), (x, yb, zb), (x, ya, z)], ahead)
            face([(x, ya, low), (x, yw, low), (x, yw, low + zw)], ahead)
            face([(x, yw, under), (wx, yw, under), (wx, yw, under + zw), (x, yw, under + zw)], ahead)
            face([(x, yw, under + zw), (wx, yw, under + zw), (wx, yb, zb - fascia + 0.015), (x, yb, zb - fascia + 0.015)], ahead, soffit)
            if frieze and not shed:
                b0, b1 = under + zw - frieze, zb - fascia + 0.015 - frieze
                face([(out, yw, b0), (out, yb, b1), (out, yb, b1 + frieze), (out, yw, b0 + frieze)], ahead)
                if h.fine:
                    face([(out, yw, b0), (out, yb, b1), (wx, yb, b1), (wx, yw, b0)], not ahead)
            if h.fine:  # a narrow moulding under the shingles
                g = x + s * 0.02
                face([(g, ya, z - 0.05), (g, yb, zb - 0.05), (g, yb, zb), (g, ya, z)], ahead)
                face([(x, ya, z - 0.05), (x, yb, zb - 0.05), (g, yb, zb - 0.05), (g, ya, z - 0.05)], ahead)
                face([(x, ya, z - 0.05), (g, ya, z - 0.05), (g, ya, z), (x, ya, z)], ahead)
    r.runs = list(gutters)
    for g0, g1 in gutters:
        gutter(h, g0, g1, y0, z - 0.012, trim)
    if back_gutter and not shed:
        with h.at((0, y0 + y1, 0), 0, 0, 0):
            m.push((0, 0, 0), 180)
            gutter(h, -x1, -x0, y0, z - 0.012, trim)
            m.pop()
    return r


def gutter(h: House, x0: float, x1: float, y: float, z: float, tint: Tint) -> None:
    """Five-inch K-profile along a fascia at y, its rim at z."""
    if h.fine and h.m.world((0, 0, z))[2] < 3.4:  # higher up nobody sees more than its outline
        from fittings import trough

        trough(h, x0, x1, y, z, tint)
        return
    section = [(0.0, -0.088), (-0.08, -0.088), (-0.124, 0.0)]
    n = len(section)
    v = np.array([(x, y + a, z + b) for x in (x0, x1) for a, b in section])
    f = [(k + 1, k, n + k, n + k + 1) for k in range(n - 1)]
    h.m.add(v, f, "trim", tint)
    for i, turn in ((0, 1), (n, -1)):
        cap = [(v[i][0], y, z), *map(tuple, v[i : i + n])]
        h.m.poly(cap if turn > 0 else cap[::-1], "trim", tint)
    h.m.poly([(x0, y - 0.12, z - 0.03), (x1, y - 0.12, z - 0.03), (x1, y, z - 0.03), (x0, y, z - 0.03)], "snow")


def downspout(h: House, x: float, y: float, z: float, wall: float, foot: float = 0.05, tint: Tint = WHITE, side: float = 0, step: tuple[float, float] | None = None) -> None:
    """From the gutter's outlet (x, y, z), back to the wall plane at y = wall, down, and kicked out at the foot (side: turned along x). step: (z, wall) where the wall below stands back."""
    w = wall - 0.045
    p = [(x, y, z), (x, y, z - 0.06), (x, w, z - 0.06 - abs(w - y) * 0.7)]
    if step:
        p += [(x, w, step[0]), (x, step[1] - 0.045, step[0] - 0.22)]
        w = step[1] - 0.045
    p += [(x, w, foot + 0.12), (x + side * 0.1, w - 0.1 * (side == 0), foot + 0.04), (x + side * 0.3, w - 0.3 * (side == 0), foot - 0.02)]
    q = np.array(p)
    if h.fine:
        from fittings import spout, strap

        spout(h, p, tint)
        for t in (0.12, 0.88) if q[-4][2] - q[-3][2] < 3 else (0.1, 0.5, 0.9):
            strap(h, x, w, q[-3][2] + (q[-4][2] - q[-3][2]) * t, tint)
        return
    for k in range(len(q) - 1):
        square(h.m, [q[k], q[k + 1]], 0.046, "trim", tint, 3)


def drain(h: House, r: Roof, x: float, front: bool = False, foot: float = 0.05, tint: Tint = WHITE) -> None:
    """The downspout of a roof's back gutter (or front one) at x along its ridge, against the wall below: for a gable that looks at the street x runs into the lot, front is its right eave, back its left one."""
    h.m.frames.append(r.m)
    if front:
        with h.at((0, r.walls[2], 0)):
            downspout(h, x, r.y0 - 0.06 - r.walls[2], r.z - 0.1, 0.0, foot, tint)
    else:
        with h.at((0, r.walls[3], 0), 180):
            downspout(h, -x, r.walls[3] - r.y1 - 0.06, r.z - 0.1, 0.0, foot, tint)
    h.m.frames.pop()


# --- Snow
def axis(lo: float, hi: float, c: float, over: tuple[float, float], cell: float, turns: Sequence[float], extra: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows of a sheet across one direction: places, how far each is pushed out past its place, and how much of the snow's height it has. The rim is rolled: it starts under
    itself, bulges out over the edge and comes round to the top."""
    t = np.radians(turns)
    a = c - c * np.cos(t)
    h = 0.5 + 0.5 * np.sin(t)
    n = max(1, round((hi - lo - 2 * c) / cell))
    mid = list(np.linspace(lo + c, hi - c, n + 1)[1:-1])
    for e in extra:
        if lo + c + 0.02 < e < hi - c - 0.02:
            mid = [q for q in mid if abs(q - e) > min(0.05, cell * 0.3)] + [e]
    mid = np.array(sorted(mid))
    return (np.r_[lo + a, mid, (hi - a)[::-1]], np.r_[-over[0] * np.cos(t), 0 * mid, over[1] * np.cos(t)[::-1]], np.r_[h, 0 * mid + 1, h[::-1]])


ROLL, ROLL_FAR = (-90, -52, -22, 10, 42, 68, 90), (-90, -5, 90)


def blanket(h: House, r: Roof, others: Sequence[Roof] = (), cell: tuple[float, float] = (0.36, 0.62), turns: Sequence[float] = ()) -> None:
    """The snow on one roof."""
    c = min(r.thick * 0.8, (r.y1 - r.y0) * 0.3, (r.x1 - r.x0) * 0.3)
    turns = (turns or ROLL) if h.fine else ROLL_FAR
    ex, ey = [], []
    if h.fine:
        ym = (r.y0 + r.y1) / 2
        if not r.shed:
            ey += [ym - 0.3, ym - 0.12, ym, ym + 0.12, ym + 0.3]
        for x, y, q in r.warm:
            ex += [x - q - 0.12, x - q, x, x + q, x + q + 0.12]
            ey += [y - q - 0.12, y - q, y, y + q, y + q + 0.12]
        for x, w, up in r.slides:
            ex += [x - w / 2 - 0.1, x - w / 2, x - w / 4, x, x + w / 4, x + w / 2, x + w / 2 + 0.1]
            ey += [r.y0 + up, r.y0 + up + 0.08, r.y0 + up + 0.16]
    else:
        cell = (1.7, 1.3)
        if not r.shed:
            ey.append((r.y0 + r.y1) / 2)
    X, ox, hx = axis(r.x0, r.x1, c, (r.over[2], r.over[3]), cell[0], turns, ex)
    Y, oy, hy = axis(r.y0, r.y1, c, (r.over[0], r.over[1]), cell[1], turns, ey)
    x, y = np.meshgrid(X, Y)
    dx, dy = np.meshgrid(ox, oy)
    a, b = np.meshgrid(hx, hy)
    # The rim is no ruler: it hangs further here, less there.
    wave = lambda s, k: 1 + 0.3 * np.sin(s * 1.9 + k + r.seed) + 0.2 * np.sin(s * 4.3 + 2 * k + r.seed * 1.9)
    px = x + dx * np.sqrt(b) * wave(y, 1.0)
    py = y + dy * np.sqrt(a) * wave(x, 4.0)
    keep = np.ones_like(x)
    for qx, qy, q in r.warm:
        keep = keep * smooth(q * 0.75, q + 0.17, np.hypot(x - qx, (y - qy) * math.hypot(1, r.pitch)))
    for sx, w, up in r.slides:
        edge = up * (0.8 + 0.2 * np.sin(x * 5 + r.seed)) + 0.06 * np.sin(x * 13)
        keep = np.where((np.abs(x - sx) < w / 2 + 0.05) & (y - r.y0 < edge + 0.12), np.maximum(1 - smooth(w / 2 + 0.1, w / 2 - 0.02, np.abs(x - sx)) * (1 - smooth(edge - 0.02, edge + 0.12, y - r.y0)), 0), keep)
    px, py = x + (px - x) * keep, y + (py - y) * keep
    lump = 1 + 0.17 * ripple(px, py, r.seed) + 0.05 * np.sin(px * 7.3 + r.seed) * np.sin(py * 6.1)
    up = r.thick * a * b * np.where(a * b > 0.95, lump, 1 + (lump - 1) * 0.6)
    z = r.rounded(np.clip(px, r.x0 - 0.3, r.x1 + 0.3), py) * 1.0
    z = np.where(a * b < 0.3, np.minimum(z, r.deck(px, py)), z) + up * keep - 0.03 * (1 - keep) - np.where(a * b < 0.01, 0.012, 0)
    # The lip has crept down here and there: thicker, lower, swollen.
    creep = smooth(0.15, 0.95, np.sin(px * 0.83 + r.seed * 2.1) * 0.7 + 0.45 * np.sin(px * 2.3 + r.seed)) * smooth(0.95, 0.1, np.abs(py - r.y0)) * (0 if r.shed else 1) * keep
    z = z + creep * (0.055 * a * b - 0.03 * (1 - b))
    p = np.stack([px, py, z, np.ones_like(z)], -1) @ r.m.T
    xw, yw, zw = p[..., 0], p[..., 1], p[..., 2]
    gone, cut = np.zeros_like(z, bool), np.zeros_like(z, bool)
    for o in others:
        d = zw - o.above(xw, yw)
        zw = zw + np.where(d < 50, 0.12 * np.log1p(np.exp(-np.abs(np.clip(d, -9, 9)) / 0.12)), 0) * (keep > 0.5)
        off = (d < -o.clear) & (d > -50) & o.within(xw, yw)
        gone |= off
        if o.clear < 0.1:  # a gable standing in it: not a corner of it may show
            cut |= off
    q = np.stack([xw, yw, zw], -1)
    nx, ny = len(X), len(Y)
    run = lambda ax: np.concatenate([np.zeros_like(q[:1, :, 0] if ax == 0 else q[:, :1, 0]), np.cumsum(np.linalg.norm(np.diff(q, axis=ax), axis=-1), axis=ax)], axis=ax)
    uv = np.stack([run(1), run(0)], -1).reshape(-1, 2)
    under = gone | (keep < 0.02)
    f = [(j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i) for j in range(ny - 1) for i in range(nx - 1)
         if not (under[j, i] and under[j, i + 1] and under[j + 1, i] and under[j + 1, i + 1]) and not cut[j : j + 2, i : i + 2].any()]
    h.m.frames.append(np.eye(4))
    first = len(h.m.faces)
    h.m.add(q.reshape(-1, 3), f, "snow", PLAIN, uv, smooth=True)
    # What one sees as its edge from below is the lowest line of the roll, not only where the sheet ends underneath.
    k, lowest = len(turns), []
    for rows in (np.arange(k), np.arange(ny - k, ny)):
        j = rows[np.argmin(zw[rows], axis=0)]
        lowest += [(int(j[i] * nx + i), int(j[i + 1] * nx + i + 1)) for i in range(nx - 1)]
    for columns in (np.arange(k), np.arange(nx - k, nx)):
        i = columns[np.argmin(zw[:, columns], axis=1)]
        lowest += [(int(j * nx + i[j]), int((j + 1) * nx + i[j + 1])) for j in range(ny - 1)]
    rimmed(h.m, first, lowest)
    h.m.frames.pop()


def heap(h: House, x0: float, x1: float, y0: float, y1: float, z: float | Callable, thick: float = 0.12, over: float = 0.02, cell: float = 0.35, warm: Sequence[tuple[float, float, float]] = (), seed: float = 0.0, pitch: float = 0.0,
         coarse: bool = False) -> None:
    """Snow on something level or leaning back a little: a stoop, a chimney's cap, a hood."""
    r = Roof(x0, x1, y0, y1, z, pitch, shed=True, thick=thick, over=(over,) * 4, warm=list(warm), m=h.m.frames[-1].copy(), seed=seed + x0 * 1.3 + y0)  # type: ignore[arg-type]
    blanket(h, r, (), (cell, cell), turns=(-90, -15, 35, 90) if coarse else ())


def snowfall(h: House) -> None:
    """Lays the snow on every roof: last thing to do for a house."""
    first = len(h.m.faces)
    for r in h.roofs:
        blanket(h, r, [o for o in h.roofs if o is not r])
        if h.fine and r.runs:  # a few icicles from every gutter, in no order
            rng = h.rand(f"drip{r.seed:.2f}{r.z:.2f}")
            h.m.frames.append(r.m)
            for a, b in r.runs:
                for _ in range(max(1, round((b - a) / 4.5))):
                    x, w = rng.uniform(a + 0.2, max(b - 1.0, a + 0.3)), rng.uniform(0.35, 0.9)
                    if x + w < b:
                        icicles(h, [(x, x + w)], r.y0 - 0.13, r.z - 0.07, f"{x:.2f}", float(rng.uniform(0.12, 0.3)))
            h.m.frames.pop()
    for r in h.roofs:
        if r.cut:  # under this one people walk about
            outdoors(h.m, first, r, 0.03, r.walls)
    from lights import fasten

    fasten(h)


def icicles(h: House, runs: Sequence[tuple[float, float]], y: float, z: float, tag: str, longest: float = 0.3, every: float = 0.11) -> None:
    """From a gutter's rim, in clusters below thin snow: never a neat row."""
    if not h.fine:
        return
    rng = h.rand("ice" + tag)
    for x0, x1 in runs:
        x = x0
        while x < x1:
            t = (x - x0) / max(x1 - x0, 1e-6)
            long = longest * (0.25 + 0.75 * math.sin(math.pi * t)) * rng.uniform(0.25, 1.0)
            r = 0.004 + long * 0.028
            lean = rng.uniform(-0.01, 0.01)
            h.m.tube([(x, y, z + 0.01), (x + lean * 0.3, y, z - long * 0.45), (x + lean, y, z - long)], [r, r * 0.62, 0.0012], "ice", 5, (0.75, 0.78, 0.8, 0), caps=False)
            x += every * rng.uniform(0.4, 1.9)


# --- What stands on roofs
def chimney(h: House, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, mat: str = "brick", tint: Tint = PLAIN, flues: int = 1, smoke: bool = False, cap: bool = True) -> None:
    m = h.m
    m.box((x0, y0, z0), (x1, y1, z1), mat, tint, skip="bt")
    for g, a, b in ((0.025, 0.24, 0.16), (0.05, 0.16, 0.0)):  # two courses stepping out
        m.box((x0 - g, y0 - g, z1 - a), (x1 + g, y1 + g, z1 - b), mat, tint, skip="t")
    m.box((x0 - 0.075, y0 - 0.075, z1), (x1 + 0.075, y1 + 0.075, z1 + 0.06), "concrete")
    xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
    places = [xm] if flues == 1 else [x0 + (x1 - x0) * t for t in (0.28, 0.72)]
    clay = srgb("#8a4a30", "paint")
    for x in places:
        m.box((x - 0.13, ym - 0.13, z1 + 0.05), (x + 0.13, ym + 0.13, z1 + 0.27), "paint", clay, skip="b")
        if h.fine:
            m.box((x - 0.1, ym - 0.1, z1 + 0.271), (x + 0.1, ym + 0.1, z1 + 0.272), "rubber", skip="blrfk")
    heap(h, x0 - 0.075, x1 + 0.075, y0 - 0.075, y1 + 0.075, z1 + 0.06, 0.1, 0.02, 0.2, warm=[(x, ym, 0.17 if smoke else 0.13) for x in places] if h.fine else (), coarse=True)
    if not smoke and h.fine:
        for x in places:
            heap(h, x - 0.13, x + 0.13, ym - 0.13, ym + 0.13, z1 + 0.27, 0.07, 0.015, 0.2, coarse=True)


def pipe(h: House, r: Roof, x: float, y: float, tall: float = 0.35, wide: float = 0.04, cap: bool = False, warm: bool = True) -> None:
    """A vent through the roof; warm ones have melted the snow round them. In the roof's own frame."""
    z = float(r.deck(np.array(x), np.array(y)))
    if warm:
        r.warm.append((x, y, wide + 0.05))
    n = 8 if h.fine else 4
    h.m.lathe([(wide + 0.03, 0), (wide, 0.03), (wide, tall)], "metal", n, (x, y, z - 0.02), hue("#8d8f90", "metal"))
    if cap:
        h.m.lathe([(wide * 1.1, 0), (wide * 1.9, 0.02), (wide * 1.9, 0.06), (wide * 0.4, 0.13), (0, 0.135)], "metal", n, (x, y, z + tall), hue("#8d8f90", "metal"))
    elif h.fine:
        h.m.lathe([(wide, 0), (0, 0.001)], "rubber", n, (x, y, z + tall - 0.03))


def dish(h: House, p: Sequence[float], yaw: float = 25) -> None:
    """The small satellite dish of 1996 or so, with a slice of snow in its lap."""
    with h.at(p, yaw):
        m = h.m
        m.tube([(0, 0, 0), (0, -0.05, 0.25), (0, -0.12, 0.4)], 0.02, "metal", 6 if h.fine else 3, hue("#777a7c", "metal"))
        with h.at((0, -0.14, 0.42), 0, 52):
            m.lathe([(0.0, 0.0), (0.12, 0.012), (0.2, 0.035), (0.23, 0.05)], "metal", 16 if h.fine else 8, tint=hue("#a9abab", "metal"))
            m.lathe([(0.23, 0.05), (0.2, 0.037), (0.12, 0.014), (0.0, 0.002)], "metal", 16 if h.fine else 8, tint=hue("#a9abab", "metal"))
            m.tube([(0, -0.22, 0.05), (0, -0.05, 0.3)], 0.01, "metal", 4, hue("#777a7c", "metal"))
            m.box((-0.03, -0.09, 0.28), (0.03, -0.03, 0.34), "metal", hue("#a9abab", "metal"))


def antenna(h: House, p: Sequence[float], tall: float = 1.9) -> None:
    """The kind for the evening news."""
    with h.at(p, 20):
        m, t = h.m, hue("#8f9294", "metal")
        n = 5 if h.fine else 3
        m.tube([(0, 0, -0.3), (0, 0, tall)], 0.018, "metal", n, t)
        m.tube([(-0.9, 0, tall - 0.12), (0.9, 0, tall - 0.12)], 0.012, "metal", n, t)
        for k, x in enumerate(np.linspace(-0.85, 0.85, 9)):
            w = 0.28 + 0.055 * k
            m.tube([(x, -w, tall - 0.12), (x, w, tall - 0.12)], 0.006, "metal", 3, t, caps=False)


__all__ = ["BLACK", "Roof", "antenna", "chimney", "dish", "downspout", "drain", "gutter", "heap", "icicles", "pipe", "roof", "snowfall"]


def outdoors(m: Mesh, first: int, r: Roof, deep: float = 0.05, within: tuple[float, float, float, float] | None = None) -> None:
    """Cuts off what has been drawn since face `first` where it runs on under the front slope of a roof: dormers in a house one can walk about in. deep: so far under the deck the cut lies.
    within: x0, x1, y0, y1; nothing beyond it is touched, and inside the dormers everything goes that lies lower than their lids: before their windows the snow ends at the wall."""
    v = np.vstack(m.verts)
    faces, mats, smooth = m.faces[first:], m.mats[first:], m.smooth[first:]
    data = [np.c_[v[list(f)], uv, t] for f, uv, t in zip(faces, m.uvs[first:], m.tints[first:], strict=True)]
    for part in (m.faces, m.uvs, m.mats, m.tints, m.smooth):
        del part[first:]

    def side(q: np.ndarray, d: np.ndarray) -> np.ndarray:
        """The part of a face where d is not below 0."""
        out = []
        for k in range(len(q)):
            j = (k + 1) % len(q)
            if d[k] >= 0:
                out.append(q[k])
            if (d[k] >= 0) != (d[j] >= 0):
                out.append(q[k] + (q[j] - q[k]) * d[k] / (d[k] - d[j]))
        return np.array(out)

    for f, q, mat, soft in zip(faces, data, mats, smooth, strict=True):
        pieces = [q]
        if not within or ((q[:, 0] > within[0]) & (q[:, 0] < within[1]) & (q[:, 1] > within[2] + 0.3) & (q[:, 1] < (r.y0 + r.y1) / 2)).all():
            pieces = [side(q, q[:, 2] - (r.z + r.pitch * (q[:, 1] - r.y0)) + deep)]
            for x0, x1, y0, y1 in r.cut if within else ():
                some, pieces = pieces, []
                for c in some:
                    if not len(c) or c[:, 0].max() <= x0 or c[:, 0].min() >= x1 or c[:, 1].max() <= y0 or c[:, 1].min() >= y1 or c[:, 2].mean() > r.z + r.pitch * (y1 - r.y0) - 0.22:
                        pieces.append(c)
                        continue
                    back = side(c, c[:, 1] - y0)
                    pieces += [side(c, y0 - c[:, 1]), side(back, x0 - back[:, 0]), side(back, back[:, 0] - x1)]
        for c in pieces:
            if c is q:
                m.faces.append(f)
            elif len(c) > 2:
                m.faces.append(tuple(range(m.count, m.count + len(c))))
                m.verts.append(c[:, :3])
                m.count += len(c)
            else:
                continue
            m.uvs.append(c[:, 3:5])
            m.tints.append(c[:, 5:])
            m.mats.append(mat)
            m.smooth.append(soft)


def gable_front(h: House, xa: float, xb: float, ya: float, yb: float, z: float, pitch: float, walls: tuple[float, float, float, float], rakes: tuple[bool, bool] = (True, False), gutters: tuple[bool, bool] = (True, True), **more: object) -> Roof:
    """A roof whose gable looks at the street: eaves at x = xa and xb, the ridge running back from ya to yb. walls: x0, x1, y0, y1 of what stands below."""
    wx0, wx1, wy0, wy1 = walls
    with h.at((0, 0, 0), 90):
        return roof(h, ya, yb, -xb, -xa, z, pitch, walls=(wy0, wy1, -wx1, -wx0), rakes=rakes, gutters=None if gutters[1] else [], back_gutter=gutters[0], **more)  # type: ignore[arg-type]


def peak(r: Roof, wide: float) -> list[tuple[float, float]]:
    """The upper edge of the wall under a street gable, `wide` across and centred under the ridge: for House.wall's tops."""
    over = (r.y1 - r.y0 - wide) / 2
    low = r.z + r.pitch * over - 0.03
    return [(0, low), (wide / 2, r.ridge - 0.03), (wide, low)]


def rake_line(r: Roof, xa: float, xb: float, y: float, drop: float = 0.09) -> list[tuple[float, float, float]]:
    """Where bulbs are clipped along a street gable's edges: up one side, over the top, down the other."""
    return [(xa, y - 0.045, r.z - drop), ((xa + xb) / 2, y - 0.045, r.ridge - drop), (xb, y - 0.045, r.z - drop)]


def shed_porch(h: House, x0: float, x1: float, y0: float, y1: float, z: float, pitch: float, ceiling: float | None = None, **more: object) -> Roof:
    """A porch roof leaning on the wall at y1, with a beam and a level ceiling."""
    r = roof(h, x0, x1, y0, y1, z, pitch, shed=True, soffit="trim", walls=(x0 + 0.12, x1 - 0.12, y0 + 0.2, y1), back_gutter=False, **more)  # type: ignore[arg-type]
    m, low = h.m, z - 0.36
    m.box((x0 + 0.12, y0 + 0.14, low), (x1 - 0.12, y0 + 0.26, z + pitch * 0.14 - 0.03), "trim", WHITE)
    c = ceiling or low + 0.18
    m.poly([(x0 + 0.12, y1, c), (x1 - 0.12, y1, c), (x1 - 0.12, y0 + 0.26, c), (x0 + 0.12, y0 + 0.26, c)], "trim", WHITE)
    for x, s in ((x0 + 0.12, -1), (x1 - 0.12, 1)):  # the ends, boarded
        q = [(x, y1, low), (x, y0 + 0.26, low), (x, y0 + 0.26, z + pitch * 0.26 - 0.04), (x, y1, r.ridge - 0.04)]
        m.poly(q if s < 0 else q[::-1], "trim", WHITE)
        g = x - s * 0.09
        q = [(g, y1, low), (g, y0 + 0.26, low), (g, y0 + 0.26, c), (g, y1, c)]
        m.poly(q if s > 0 else q[::-1], "trim", WHITE)
        q = [(x, y1, low), (x, y0 + 0.26, low), (g, y0 + 0.26, low), (g, y1, low)]
        m.poly(q if s > 0 else q[::-1], "trim", WHITE)
    return r
