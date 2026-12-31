"""The bathroom: pink tiles of 1965, and the baby's bath, with the water still in it. World axes of the plan, floor at 0."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise

import numpy as np
from forms import bend, flattened, loops, oblong, raise_
from girl import (
    body,
    bulk,
    drawn,
    front,
    garment,
    in_sight,
    knob,
    lay,
    seen_only,
    show,
    sleeve,
    towel,
)
from kit import Asset, Mesh, Tint, srgb
from layout import CEIL, FLOOR, ROOMS
from living import woven
from sills import roller
from small import blob, ink
from things import at, ball, dim, disc, glow, level, puff, quad, rounded, star_points
from walls import IVORY, holes_in, on

WHITE: Tint = (0.74, 0.72, 0.66, 0)
"""Enamel, thirty years old, on `enamel`."""
CLAY: Tint = (0.80, 0.79, 0.75, 0)
"""China, on `enamel` too: `glaze` starts from a grey that cannot be brought up to white."""
STEEL = (0.5, 0.5, 0.5, 0.0)
SMALL, SQUARE = 0.6 / (4 * 0.108), 0.6 / (4 * 0.05)
"""What brings the palette's tiles of 15 cm to those of a wall in 1965, four inches and a quarter, and to the two inches of its floor."""
BLUE: Tint = (0.12, 0.33, 0.95, 0)
"""On `tile`: dye that has run off somebody."""
PINK, INK = srgb("#c88a86", "tile"), srgb("#17171a", "tile")


def loft(p: Mesh, loops: Sequence[np.ndarray], mat: str, tint: Tint | np.ndarray, close: bool = False) -> None:
    """Rings of as many corners each, one skin over them all; the outside is where a ring, taken counterclockwise from above, goes up to the next. tint: one, or one for each ring."""
    n = len(loops[0])
    v = np.vstack(loops)
    f = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(len(loops) - 1) for i in range(n)]
    if close:
        f.append(tuple(range((len(loops) - 1) * n, len(loops) * n)))
    t = np.asarray(tint, float)
    p.add(v, f, mat, np.repeat(t, n, 0) if t.ndim == 2 else tint, smooth=True)


def finer_rings(rings: Sequence[np.ndarray] | np.ndarray, fine: int = 2) -> np.ndarray:
    """One more ring between each two, on a smooth line through them: a rolled rim, the swell of a bowl. Colours of rings go the same way."""
    q = np.asarray(rings, float)
    out = bend(q.reshape(len(q), -1), fine).reshape(-1, *q.shape[1:])
    return np.clip(out, 0, 1) if q.ndim == 2 else out


def oval(cx: float, cy: float, rx: float, ry: float, z: float, e: float = 2.0, t: np.ndarray | int = 24) -> np.ndarray:
    """A ring between an ellipse (e 2) and a box (e 6)."""
    t = np.arange(t) / t * 2 * math.pi if isinstance(t, int) else t
    c, s = np.cos(t), np.sin(t)
    r = ((np.abs(c) / rx) ** e + (np.abs(s) / ry) ** e) ** (-1 / e)
    return np.c_[cx + c * r, cy + s * r, np.full(len(t), z)]


def outer(x0: float, y0: float, x1: float, y1: float, cx: float, cy: float, z: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """A rectangle's rim as rays from a middle meet it, its corners among them; and the rays' angles, for the rings inside it."""
    corner = [math.atan2(b - cy, a - cx) % (2 * math.pi) for a in (x0, x1) for b in (y0, y1)]
    base = [q for q in np.arange(n) / n * 2 * math.pi if min(abs((q - c + math.pi) % (2 * math.pi) - math.pi) for c in corner) > 0.45 * math.pi / n]
    t = np.array(sorted([*base, *corner]))
    c, s = np.cos(t), np.sin(t)
    k = np.minimum(np.where(c > 0, x1 - cx, cx - x0) / np.maximum(np.abs(c), 1e-9), np.where(s > 0, y1 - cy, cy - y0) / np.maximum(np.abs(s), 1e-9))
    return np.c_[cx + c * k, cy + s * k, np.full(len(t), z)], t


def drop(p: Mesh, x: float, y: float, z: float, r: float, mat: str, tint: Tint, seed: int = 0) -> None:
    """Water standing up from what it lies on by its own skin."""
    o = blob(x, y, r, seed, 12)
    p.add(np.array([(u, v, z + 0.0002) for u, v in o] + [(x + (u - x) * 0.6, y + (v - y) * 0.6, z + r * 0.28) for u, v in o]), [*[(i, (i + 1) % 12, 12 + (i + 1) % 12, 12 + i) for i in range(12)], tuple(range(12, 24))], mat, tint, smooth=True)


def tiling(p: Mesh) -> None:
    """Pink to the shoulder, a black row, a rounded cap; two inch squares underfoot, a pink one here and there. Laid over what walls.tiled draws."""
    room, rows, top = ROOMS["bath"].poly, 11 * 0.108, 12 * 0.108
    y = -0.0098

    def face(x0: float, z0: float, x1: float, z1: float, t0: Tint, t1: Tint) -> None:
        q = np.array([(x0, z0), (x1, z0), (x1, z1), (x0, z1)])
        p.add(np.c_[q[:, 0], np.full(4, y), q[:, 1]], [(0, 1, 2, 3)], "tile", np.array([t0, t0, t1, t1]), q * SMALL)
    for (ax, ay), (bx, by) in zip(room, (*room[1:], room[0]), strict=True):
        wide, yaw = math.hypot(bx - ax, by - ay), math.degrees(math.atan2(ay - by, ax - bx))
        with at(p, (bx, by, 0), yaw):
            holes = holes_in(ax, ay, bx, by)
            xs = sorted({0.0, wide, *(x for a, _, b, _ in holes for x in (a, b))})
            for x0, x1 in pairwise(xs):
                tall = min([top, *(z0 for a, z0, b, _ in holes if a <= (x0 + x1) / 2 <= b)])
                if tall < 0.1:
                    continue
                face(x0, 0, x1, 0.324, dim(PINK, 0.72), PINK)  # thirty years of mops
                face(x0, 0.324, x1, min(rows, tall), PINK, PINK)
                if tall == top:
                    face(x0, rows, x1, top, INK, INK)
                    t = np.linspace(0, math.pi / 2, 4)
                    v = [(x, y * math.cos(q), top + 0.0085 * math.sin(q)) for x in (x0, x1) for q in t]
                    p.add(np.array(v), [(i, 4 + i, 5 + i, i + 1) for i in range(3)], "glaze", srgb("#17171a", "glaze"), smooth=True)
    first = len(p.faces)
    level(p, -6.0, 0.93, -4.5, 3.25, 0.0018, "tile", (0.62, 0.6, 0.54, 0))
    for j in range(5, 16):
        for i in range(8):
            if (i + j) % 2 == 0 and (i < 4 or not 1.72 < 0.2 * j + 0.05 < 2.5):
                x, yy = -6.0 + 0.2 * i + 0.05, 0.2 * j + 0.05
                level(p, x, yy, x + 0.05, yy + 0.05, 0.0021, "tile", srgb("#a8605e", "tile"))
    for q in range(first, len(p.faces)):
        p.uvs[q] = p.uvs[q] * SQUARE
    p.box((-5.9, 3.243, 0.0), (-5.1, 3.262, 0.0075), "trim", (0.6, 0.58, 0.52, 0), skip="b")


def wet(p: Mesh, outline: Sequence[tuple[float, float]], z: float = 0.0025, tint: Tint = (0.24, 0.33, 0.50, 0)) -> None:
    """Where the floor is wet it is darker and shines, blue as everything here tonight; its tiles go on under it."""
    q = np.array(outline)
    p.add(np.c_[q, np.full(len(q), z)], [range(len(q))], "tile", tint, q * SQUARE)


def tub(a: Asset) -> None:
    """Across the far end, its taps at the right; half full of night: two sheets were dyed in it, and then the baby was bathed in what was left."""
    p = a.near
    x0, y0, x1, y1, z = -5.995, 0.19, -4.505, 0.94, 0.42
    cx, cy = -5.25, 0.55
    rim, t = outer(x0, y0, x1, y1 - 0.008, cx, cy, z, 104)
    rings = [oval(cx + s, cy, rx, ry, h, e, t) for s, rx, ry, h, e in ((0, 0.688, 0.315, z, 5.5), (0, 0.676, 0.303, z - 0.004, 5.2), (0, 0.666, 0.293, z - 0.016, 5), (0.002, 0.655, 0.283, z - 0.05, 4.6), (0.012, 0.625, 0.262, 0.29, 4.2), (0.018, 0.608, 0.25, 0.236, 4), (0.02, 0.6, 0.246, 0.2, 4))]
    tone = [WHITE, WHITE, WHITE, WHITE, (0.66, 0.68, 0.72, 0), (0.42, 0.48, 0.64, 0), (0.20, 0.38, 0.80, 0), (0.14, 0.28, 0.66, 0)]  # a line where the dye has stood
    p.add(np.vstack([rim, rings[0]]), [(i, (i + 1) % len(t), len(t) + (i + 1) % len(t), len(t) + i) for i in range(len(t))], "enamel", WHITE)
    loft(p, [np.array(q) for q in finer_rings(rings)], "enamel", finer_rings(np.array(tone[1:])))
    # Its apron: rolled over at the rim, set back, a shallow field pressed into it
    way = np.array([(y1 - 0.008, z), (y1 + 0.005, z - 0.003), (y1 + 0.013, z - 0.012), (y1 + 0.015, z - 0.026), (y1 + 0.012, z - 0.04), (y1 + 0.002, z - 0.048), (y1, z - 0.07), (y1, 0.03), (y1 - 0.012, 0.022), (y1 - 0.012, 0.0)])
    n = len(way)
    p.add(np.vstack([np.c_[np.full(n, x), way] for x in (x0, x1)]), [(i, i + 1, n + i + 1, n + i)[::-1] for i in range(n - 1)], "enamel", np.array([WHITE] * 7 + [dim(WHITE, 0.9), dim(WHITE, 0.6), dim(WHITE, 0.5)] + [WHITE] * 7 + [dim(WHITE, 0.9), dim(WHITE, 0.6), dim(WHITE, 0.5)]), smooth=True)
    # The water, as blue as an evening, not quite still
    k = 60
    w = [oval(cx + 0.018, cy, 0.61 * s, 0.252 * s, 0.231, 4 if s > 0.5 else 2.6, k) + np.c_[np.zeros((k, 2)), 0.0018 * np.sin(np.arange(k) * 1.4 + s * 9)] for s in (1.0, 0.72, 0.4)]
    loft(p, w, "glaze", srgb("#3f80e4", "glaze"), close=True)
    # The overflow, the pull of its plug
    with at(p, (-4.605, 0.55, 0.335), 90, pitch=78):
        p.lathe([(0.036, 0), (0.034, 0.005), (0.02, 0.008), (0.0004, 0.0085)], "chrome", 10, tint=STEEL)
        p.bevel_box((-0.006, -0.02, 0.008), (0.006, 0.02, 0.016), 0.003, "chrome", STEEL)
    a.solid_box(-6.0, 0.18, -4.5, 0.95, 0.5)


def in_the_water(p: Mesh) -> None:
    """A duck, a boat, what is left of the foam."""
    z = 0.232
    for x, y, r, s in ((-5.47, 0.42, 0.085, 2), (-4.90, 0.42, 0.075, 5), (-4.80, 0.50, 0.035, 1), (-5.20, 0.70, 0.045, 9)):  # foam: a heap of bubbles run together, thin at its rim
        o = np.array(blob(0, 0, r, s, 22, 0.7))
        bump = lambda k, h, s=s, r=r: h * (0.65 + 0.35 * np.sin(np.arange(22) * 2.1 + k * 9 + s) * np.sin(np.arange(22) * 0.9 + k * 5))
        loops(p, [np.c_[o * k + (x, y), z + bump(k, h)] for k, h in ((1.0, 0.0012), (0.93, 0.0075), (0.78, 0.0125), (0.58, 0.0150), (0.34, 0.0175), (0.12, 0.0160))], "cloth_plain", [(0.46, 0.62, 0.92, 0), (0.64, 0.75, 0.94, 0), *[(0.80, 0.84, 0.94, 0)] * 4], cap=True)
    for x, y, r in ((-5.40, 0.40, 0.011), (-4.86, 0.45, 0.012), (-5.22, 0.68, 0.008), (-5.505, 0.455, 0.009), (-5.44, 0.375, 0.007)):  # and single bubbles on it
        ball(p, (x, y, z + 0.012), r, "glaze", (0.95, 0.95, 0.92, 0), 12, 6)
    yellow, beak = srgb("#e0b01c", "plastic"), srgb("#c8541a", "plastic")
    with at(p, (-4.98, 0.63, z - 0.012), -62, roll=-5):  # the duck, looking at the door; front to -y
        t = np.arange(14) / 14 * 2 * math.pi
        #        along, half its breadth, from, to: from its breast to the tip of its tail
        st = bend([(-0.066, 0.002, 0.024, 0.028), (-0.060, 0.018, 0.012, 0.040), (-0.042, 0.036, 0.0, 0.0525), (-0.010, 0.0455, -0.005, 0.0575), (0.028, 0.0400, -0.001, 0.0540), (0.052, 0.0260, 0.014, 0.0560), (0.068, 0.0140, 0.036, 0.0620), (0.078, 0.0050, 0.056, 0.0665), (0.080, 0.0008, 0.062, 0.0655)], 2)
        loops(p, [np.c_[w * np.cos(t), np.full(14, y), (lo + hi) / 2 + (hi - lo) / 2 * np.sin(t)] for y, w, lo, hi in st][::-1], "plastic", yellow)
        neck = bend([(-0.030, 0.045, 0.028), (-0.0315, 0.056, 0.0262), (-0.0325, 0.066, 0.0285), (-0.033, 0.080, 0.0328), (-0.0325, 0.096, 0.0285), (-0.031, 0.107, 0.0170), (-0.030, 0.1115, 0.0015)], 2)
        loops(p, [np.c_[r * np.cos(t), y + r * np.sin(t), np.full(14, z_)] for y, z_, r in neck], "plastic", yellow)
        for lift, open_ in ((0.0785, 1), (0.0745, -1)):  # two halves of its beak, a little apart
            q = bend([(-0.058, 0.0150, 0.0070), (-0.070, 0.0158, 0.0046), (-0.082, 0.0150, 0.0034), (-0.089, 0.0080, 0.0024), (-0.0905, 0.0010, 0.0010)], 2)
            loops(p, [np.c_[w * np.cos(t), np.full(14, y), lift + open_ * 0.12 * max(0.0, -y - 0.066) + np.where(np.sin(t) * open_ > 0, h, h * 0.25) * np.sin(t)] for y, w, h in q], "plastic", beak)
        for s in (-1, 1):
            ball(p, (s * 0.0195, -0.0585, 0.0905), 0.0046, "plastic", (0.9, 0.9, 0.88, 0), 12, 6)
            ball(p, (s * 0.0208, -0.0612, 0.0912), 0.0029, "plastic", srgb("#141414", "plastic"), 10, 5)
            wing = bend([(-0.022, 0.026), (-0.006, 0.043), (0.024, 0.047), (0.050, 0.058), (0.040, 0.036), (0.018, 0.020), (-0.008, 0.016), (-0.022, 0.026)], 2)[:-1]
            mid = wing.mean(0)

            def side(y: float, z_: float, off: float, s: int = s) -> tuple[float, float, float]:
                w, lo, hi = (float(np.interp(y, st[:, 0], st[:, c])) for c in (1, 2, 3))
                return s * (w * math.sqrt(max(0.0, 1 - ((z_ - (lo + hi) / 2) / max(1e-4, (hi - lo) / 2)) ** 2)) + off), y, z_
            rings = [np.array([side(*(mid + (w - mid) * k), off) for w in wing]) for k, off in ((1.0, -0.001), (0.96, 0.0030), (0.72, 0.0048), (0.3, 0.0052))]
            loops(p, [g[::s] for g in rings], "plastic", [dim(yellow, k) for k in (0.6, 0.9, 0.94, 0.94)], cap=True)
    with at(p, (-5.27, 0.46, z - 0.014), 24, roll=7):  # his boat
        red, white = srgb("#a82420", "plastic"), srgb("#ddd6c4", "plastic")
        deck = np.array(bend([(-0.085, 0.0), (-0.080, -0.026), (-0.055, -0.0365), (0.0, -0.0385), (0.050, -0.031), (0.084, -0.012), (0.099, 0.0), (0.084, 0.012), (0.050, 0.031), (0.0, 0.0385), (-0.055, 0.0365), (-0.080, 0.026), (-0.085, 0.0)], 2))[:-1]
        sheer = 0.038 + 0.010 * np.clip(deck[:, 0] / 0.099, 0, 1) ** 2
        rim = lambda k, z_: np.c_[deck[:, 0] * (k * 0.35 + 0.65), deck[:, 1] * k, z_ * np.ones(len(deck))]
        loops(p, [rim(0.55, 0.0), rim(0.82, 0.008), rim(0.96, 0.022), rim(1.0, sheer - 0.004)], "plastic", red)
        loops(p, [rim(1.0, sheer - 0.004), rim(1.03, sheer - 0.002), rim(1.03, sheer + 0.0015), rim(0.99, sheer + 0.003), rim(0.94, sheer + 0.002), rim(0.93, sheer - 0.003)], "plastic", white, cap=True)
        house = lambda s_, z_: raise_(oblong(-0.045 + s_, -0.020 + s_, 0.032 - s_, 0.020 - s_, max(0.010 - s_, 0.002), 4), z_)
        loops(p, [house(0, 0.034), house(0, 0.0645), house(0.0015, 0.0665), house(0.004, 0.067)], "plastic", white, cap=True)
        for s in (-1, 1):
            for x in (-0.030, -0.012, 0.006):
                with at(p, (x, s * 0.0200, 0.0530), pitch=-90 * s):
                    p.lathe([(0.0050, 0.0), (0.0050, 0.0010), (0.0036, 0.0012), (0.0004, 0.0006)], "plastic", 14, tint=srgb("#24406e", "plastic"))
        p.lathe([(0.0105, 0.066), (0.0112, 0.067), (0.0112, 0.090), (0.0118, 0.0915), (0.0118, 0.0965), (0.0108, 0.0975), (0.0085, 0.0970), (0.0080, 0.090), (0.0004, 0.090)], "plastic", 18, (-0.012, 0, 0), srgb("#24406e", "plastic"))
        p.lathe([(0.0116, 0.0800), (0.0116, 0.0865)], "plastic", 18, (-0.012, 0, 0), white)


def tap(p: Mesh, long: float, letter: str, turn: float = 20) -> None:
    """A cross to turn it by, out along z from what it is screwed to: rose, stem, four arms with round ends, a china button that says which it is."""
    p.lathe([(0.026, 0), (0.0235, 0.005), (0.009, 0.013), (0.0085, long - 0.014), (0.0125, long - 0.008), (0.0125, long + 0.006), (0.009, long + 0.01)], "chrome", 12, tint=STEEL)
    for k in (0, 90):
        with at(p, (0, 0, long - 0.001), turn + k):
            p.tube([(x, 0, 0) for x in (-0.038, -0.033, -0.024, 0.024, 0.033, 0.038)], [0.004, 0.0078, 0.0052, 0.0052, 0.0078, 0.004], "chrome", 12, STEEL)
    disc(p, (0, 0, long + 0.0101), 0.0092, "enamel", CLAY, 12)
    disc(p, (0, 0, long + 0.0104), 0.0032, "glaze", srgb({"h": "#b02420", "c": "#2450a0"}[letter], "glaze"), 5)


def bottle(p: Mesh, where: tuple[float, float, float], r: float, h: float, hue: str, cap: str, label: str = "#e4dcc8", *, slim: float = 0.42, sides: int = 18, turn: float = 0, flat: float = 1.0) -> None:
    """With shoulders, a neck, a ribbed cap, and a label with a band and some lines on it toward -y. flat: how deep against how wide."""
    with at(p, where, turn, scale=(1, flat, 1)):
        p.lathe([(r, 0), (r, h * 0.62), (r * 0.88, h * 0.71), (r * slim, h * 0.8)] if sides < 9 else rounded([(r * 0.92, 0), (r, 0.006), (r, h * 0.6), (r * 0.9, h * 0.7), (r * slim, h * 0.8)], 2), "plastic", sides, tint=srgb(hue, "plastic"))
        p.lathe([(r * slim * 1.12, h * 0.8), (r * slim * 1.12, h * 0.985), (0.0004, h)], "plastic", sides, tint=srgb(cap, "plastic"))
        t = np.linspace(-1.05, 1.05, 5) - math.pi / 2  # five places round its front
        rows = ((0.14, 0.52, label), (0.40, 0.46, hue), (0.28, 0.295, "#4a4640"), (0.22, 0.232, "#4a4640"))
        for k, (z0, z1, dye) in enumerate(rows if sides > 8 else rows[:2]):
            q = t * (1 if k < 2 else 0.7) - (0 if k < 2 else 0.3 * math.pi / 2)
            rr = r + 0.0004 + 0.0003 * k
            v = np.array([(rr * math.cos(b), rr * math.sin(b), h * z) for z in (z0, z1) for b in q])
            p.add(v, [(i, i + 1, 6 + i, 5 + i) for i in range(4)], "paper", ink(dye), smooth=True)


def fittings_of_tub(p: Mesh) -> None:
    with on(p, "E", -4.5, 0.555), at(p, (0, -0.0098, 0)):  # taps, spout, the pipe of the shower: at the right end
        with at(p, (0, 0, 0.56), pitch=90):
            p.lathe([(0.03, 0), (0.028, 0.004), (0.02, 0.008)], "chrome", 10, tint=STEEL)
        p.tube([(0, 0, 0.56), (0, -0.05, 0.562), (0, -0.095, 0.559), (0, -0.122, 0.545), (0, -0.127, 0.518)], [0.0165, 0.017, 0.0185, 0.0185, 0.0155], "chrome", 12, STEEL)
        p.lathe([(0.006, 0), (0.006, 0.014), (0.009, 0.02), (0.0004, 0.024)], "chrome", 7, (0, -0.105, 0.575), STEEL)
        drop(p, 0.0, -0.127, 0.512, 0.0045, "glaze", (0.7, 0.74, 0.74, 0))
        for s, letter in ((-1, "h"), (1, "c")):
            with at(p, (s * 0.1, 0, 0.68), pitch=90):
                tap(p, 0.05, letter, 24 * s)
        with at(p, (0, 0, 1.92), pitch=90):
            p.lathe([(0.026, 0), (0.02, 0.007), (0.01, 0.009)], "chrome", 9, tint=STEEL)
        p.tube([(0, 0, 1.92), (0, -0.07, 1.93), (0, -0.115, 1.918), (0, -0.14, 1.89)], 0.009, "chrome", 6, STEEL, caps=False)
        with at(p, (0, -0.135, 1.895), pitch=-38):
            p.lathe([(0.034, -0.056), (0.034, -0.048), (0.024, -0.03), (0.013, -0.012), (0.012, 0.004)], "chrome", 11, tint=STEEL)
            p.poly([(0.032 * math.cos(q), 0.032 * math.sin(q), -0.0545) for q in np.arange(11) * -0.5712], "plastic", srgb("#5a5a5c", "plastic"))
        # A dish of the same clay let into the tiles, a worn cake of soap in it
        with at(p, (0.235, 0, 0.72)):
            p.bevel_box((-0.07, -0.012, -0.05), (0.07, 0.004, 0.06), 0.007, "glaze", srgb("#c88a86", "glaze"))
            loft(p, [oval(0, -0.036, rx, ry, h, 3.2, 14) for rx, ry, h in ((0.04, 0.026, -0.04), (0.056, 0.036, -0.03), (0.06, 0.04, -0.016), (0.056, 0.036, -0.013), (0.05, 0.03, -0.022))], "glaze", srgb("#c88a86", "glaze"), close=True)
            loft(p, [oval(0.004, -0.038, rx, ry, h, 2.6, 10) for rx, ry, h in ((0.03, 0.02, -0.021), (0.034, 0.023, -0.013), (0.027, 0.017, -0.004))], "glaze", srgb("#d8d0a8", "glaze"), close=True)
    # On the rim: shampoo that does not sting, a flannel over the edge
    bottle(p, (-4.565, 0.26, 0.42), 0.027, 0.175, "#c9a032", "#e0dccc", "#e8e0c4", turn=205)
    bottle(p, (-4.65, 0.245, 0.42), 0.025, 0.2, "#3a6a74", "#d8d0bc", "#c8d8d0", turn=170, slim=0.5)
    edge = Mesh()
    puff(edge, (-5.3, 0.822, 0.2), (-4.8, 0.968, 0.432), 0.02, "enamel")
    path = np.array([(1.0, 0.31), (0.992, 0.40), (0.965, 0.452), (0.86, 0.462), (0.82, 0.41), (0.815, 0.34)])
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    x, rest = lay(lambda u, v: np.c_[-4.96 - 0.17 * u + 0.03 * v, np.interp(v * run[-1], run, path[:, 0]), np.interp(v * run[-1], run, path[:, 1]) + 0.004 * np.sin(u * 9)], 5, 10, bulk(edge), 1.04, seconds=1.2, stiff=0.2, rub=0.8, thick=0.006, seed=4)
    show(p, x, rest, "wool", hue=lambda i, j: dim(srgb("#6f9a94", "wool"), 0.8 if j in (1, 8) or i in (0, 4) else 1.0), thick=0.006, back=False)


def ready(p: Mesh) -> None:
    """In front of the tub: the mat, the baby's towel spread on it with its hood; and he is off: two steps, some drops."""
    pile = srgb("#4f7a78", "wool")
    with at(p, (-5.455, 1.27, 0), 2):  # pushed up into two waves by whoever knelt there
        start = lambda u, v: np.c_[(u - 0.5) * 0.64 + 0.02 * np.sin(v * 5), (v - 0.5) * 0.45, 0.02 + 0.022 * np.exp(-(((u - 0.86 + 0.16 * v) / 0.05) ** 2)) + 0.014 * np.exp(-(((u - 0.1 - 0.06 * v) / 0.05) ** 2))]
        mat, rest = lay(start, 16, 9, None, 1.0, floor=0.0, seconds=0.7, stiff=0.6, rub=0.95, thick=0.012, seed=5)
        show(p, mat, rest, "wool", hue=lambda i, j: dim(pile, (1.0, 1.08)[(i + j) % 2]), thick=0.02, back=False)
        low = body(mat + (0, 0, 0.008))
    with at(p, (-5.47, 1.29, 0), 11):
        under = Mesh()
        turn = math.radians(-9)
        q = low.verts[0]
        under.add(np.c_[q[:, 0] * math.cos(turn) - q[:, 1] * math.sin(turn) + 0.012, q[:, 0] * math.sin(turn) + q[:, 1] * math.cos(turn) - 0.022, q[:, 2]], low.faces, "wool")
        cream, trim = srgb("#d6c48e", "wool"), srgb("#5f8f8a", "wool")
        start = lambda u, v: np.c_[(u - 0.5) * 0.52 + 0.02 * np.sin(v * 8), (v - 0.5) * 0.47 + 0.02 * np.sin(u * 7 + 1), 0.07 + 0.045 * np.sin(u * 9 + v * 6) * np.sin(v * 8 + 1) + 0.12 * np.exp(-((u - 0.96) ** 2 + (v - 0.1) ** 2) * 14)]
        x, rest = lay(start, 11, 10, bulk(under), 1.17, floor=0.0, seconds=1.4, stiff=0.08, rub=0.85, thick=0.008, seed=8)

        first = len(p.faces)
        show(p, x, rest, "wool", hue=lambda i, j: trim if i in (0, 10) or j in (0, 9) else cream, thick=0.008, back=False)
        c, all_ = p.world(tuple(x[5, 6])), np.vstack(p.verts)
        for k in range(first, len(p.faces)):  # blue where he sat, two half moons of it, fading out
            d = (all_[list(p.faces[k])] - c)[:, :2]
            s = 0.85 * np.clip(np.exp(-((np.hypot(d[:, 0] - 0.045, d[:, 1]) / 0.062) ** 4)) + np.exp(-((np.hypot(d[:, 0] + 0.045, d[:, 1] - 0.004) / 0.060) ** 4)), 0, 1)[:, None]
            p.tints[k] = p.tints[k] * (1 - s) + np.array([(*srgb("#5a94e4", "wool")[:3], 0.0)]) * s
        with at(p, (-0.19, 0.165, float(x[9:, :5, 2].max()) + 0.002), 45):  # the hood, a corner sewn double, with two round ears
            hood = lambda u, v: np.c_[(u - 0.5) * 0.25 * (1 - v) ** 0.9, -0.10 + 0.125 * v, 0.003 + 0.024 * np.sin(u * math.pi) ** 0.8 * (1 - v) ** 0.5 * (1 + 0.2 * np.sin(u * 13 + v * 4))]
            p.grid(hood, 12, 6, "wool", dim(trim, 0.95))
            p.tube([tuple(q) for q in hood(np.linspace(0, 1, 13), np.zeros(13))], 0.0055, "wool", 8, dim(cream, 1.05), caps=True)
            t = np.arange(18) / 18 * 2 * math.pi
            for s in (-1, 1):  # ears of terry, sewn on by their lower edge, fallen outward
                with at(p, (s * 0.058, -0.056, 0.0215), s * -24, pitch=-62 if s < 0 else -70):
                    ear = lambda k, y_: np.c_[0.0265 * k * np.cos(t), np.full(18, y_), 0.020 + 0.0255 * k * np.sin(t)]
                    loops(p, [ear(0.94, 0.0035), ear(1.0, 0.0), ear(0.95, -0.0040), ear(0.80, -0.0052), ear(0.70, -0.0040)], "wool", dim(cream, 1.05), round_=True)
                    loops(p, [ear(0.72, -0.0041), ear(0.55, -0.0034), ear(0.2, -0.0030)], "wool", dim(trim, 1.2), cap=True, round_=True)
                    p.poly([tuple(q) for q in ear(0.94, 0.0035)[::-1]], "wool", cream)
    for x, y, r, s, k in ((-5.34, 1.03, 0.09, 3, 0.55), (-5.03, 1.08, 0.11, 6, 0.7), (-5.62, 1.60, 0.055, 2, 0.8), (-5.06, 1.22, 0.035, 8, 1.0)):
        wet(p, blob(x, y, r, s, 34, k))
    for x, y, yaw, left in ((-5.50, 1.71, 8, True), (-5.37, 1.90, -6, False)):  # his feet are eleven centimetres long, and blue
        m = -1 if left else 1
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        place = lambda pts, x=x, y=y, m=m, c=c, s=s: [(x + (m * u) * c - v * s, y + (m * u) * s + v * c) for u, v in pts][::m]
        wet(p, place([(-0.017, -0.05), (0.0, -0.057), (0.017, -0.05), (0.02, -0.03), (0.016, -0.005), (0.026, 0.022), (0.02, 0.036), (-0.018, 0.04), (-0.024, 0.025), (-0.010, -0.005), (-0.02, -0.032)]), 0.0028, BLUE)
        for k, r in enumerate((0.0085, 0.006, 0.0055, 0.005, 0.0045)):
            wet(p, place([(-0.018 + 0.0112 * k + r * math.cos(q), 0.053 - 0.0024 * k * k * 0.7 + r * math.sin(q)) for q in np.arange(10) * 0.6283]), 0.0028, BLUE)
    for x, y, r in ((-5.60, 1.60, 0.010), (-5.43, 1.62, 0.013), (-5.56, 1.83, 0.007), (-5.44, 1.99, 0.010), (-5.31, 1.80, 0.006), (-5.40, 2.12, 0.007), (-5.10, 1.05, 0.008)):
        drop(p, x, y, 0.0022, r, "tile", (0.5, 0.49, 0.46, 0), round(r * 999))


def basin(a: Asset, w: float, d: float, h: float) -> None:
    """In its cupboard, back at y 0: two doors under a sheet of laminate, an oval bowl let into it."""
    p = a.near
    paint: Tint = (0.5, 0.47, 0.40, 0)
    for s in (-1, 1):
        x0, x1 = sorted((s * w / 2, s * (w / 2 - 0.018)))
        p.box((x0, -d + 0.02, 0.0), (x1, 0, h - 0.03), "trim", paint, skip="bkt")
    p.box((-w / 2, -d + 0.07, 0), (w / 2, -d + 0.08, 0.09), "trim", dim(paint, 0.35), skip="bktlr")
    for x0, z0, x1, z1 in ((-w / 2 + 0.018, 0.09, w / 2 - 0.018, 0.115), (-w / 2 + 0.018, h - 0.075, w / 2 - 0.018, h - 0.03), (-0.014, 0.115, 0.014, h - 0.075)):
        quad(p, x0, z0, x1, z1, "trim", dim(paint, 0.97), -d + 0.02)
    for s in (-1, 1):
        x0, x1 = sorted((s * 0.014, s * (w / 2 - 0.018)))
        front(p, x0, 0.115, x1, h - 0.075, -d + 0.02, "trim", dim(paint, 1.04), field=True)
        knob(p, s * 0.05, -d + 0.0135, h - 0.15, 0.015)
    # The sheet: its front edge rounded over, a strip of it up the wall
    x0, x1, y0, top = -w / 2 - 0.012, w / 2 + 0.012, -d - 0.022, "linoleum"
    lam: Tint = (0.62, 0.6, 0.54, 0)
    cx, cy = 0.0, -0.265
    rim, t = outer(x0 + 0.006, y0 + 0.008, x1 - 0.006, -0.012, cx, cy, h, 60)
    hole = oval(cx, cy, 0.248, 0.188, h, 2.15, t)
    m = len(t)
    p.add(np.vstack([rim, hole]), [(i, (i + 1) % m, m + (i + 1) % m, m + i) for i in range(m)], top, lam)
    prof = ((0.0, 0.0), (-0.0056, -0.0024), (-0.008, -0.008), (-0.008, -0.03))
    for (ax, ay), (bx, by) in (((x0 + 0.006, -0.002), (x0 + 0.006, y0 + 0.008)), ((x0 + 0.006, y0 + 0.008), (x1 - 0.006, y0 + 0.008)), ((x1 - 0.006, y0 + 0.008), (x1 - 0.006, -0.002))):
        out = np.array([by - ay, ax - bx]) / math.hypot(bx - ax, by - ay)
        v = [(ex - out[0] * o * 0.78, ey - out[1] * o * 0.78, h + z) for ex, ey in ((ax, ay), (bx, by)) for o, z in prof]
        p.add(np.array(v), [(i, i + 1, 5 + i, 4 + i)[::1] for i in range(3)], top, dim(lam, 0.97), smooth=True)
    p.bevel_box((x0 + 0.006, -0.024, h), (x1 - 0.006, -0.002, h + 0.085), 0.004, top, lam)
    rings = [oval(cx, cy, rx, ry, h + z, 2.15, t) for rx, ry, z in ((0.249, 0.189, 0.0), (0.244, 0.184, 0.0105), (0.23, 0.17, 0.0135), (0.214, 0.154, 0.002), (0.2, 0.141, -0.04), (0.155, 0.108, -0.097), (0.075, 0.055, -0.126), (0.024, 0.024, -0.131))]
    loft(p, list(finer_rings(rings)), "enamel", finer_rings(np.array([CLAY] * 5 + [dim(CLAY, 0.96), dim(CLAY, 0.9), dim(CLAY, 0.72)])))
    p.lathe([(0.025, -0.1312), (0.022, -0.1285), (0.017, -0.131), (0.0004, -0.1312)], "chrome", 10, (cx, cy, h), STEEL)
    p.poly([(0.011 * math.cos(q), cy + 0.1385 - 0.0045 * math.sin(q), h - 0.034 + 0.0035 * math.sin(q)) for q in np.arange(8) * 0.785], "rubber")  # where it runs over
    with at(p, (0, 0, h)):
        basin_things(a)
    # Splashes on both, and one long run down the bowl to where it drips
    for x, y, r in ((-0.19, -0.075, 0.007), (0.13, -0.062, 0.005), (-0.275, -0.36, 0.006), (0.262, -0.17, 0.0075), (-0.05, -0.475, 0.006)):
        drop(p, x, y, h, r, "glaze", (0.8, 0.8, 0.76, 0), round(r * 9999))


def basin_things(a: Asset) -> None:
    """In the frame of the cupboard's wall, z 0 its top; x to the right is toward the tub."""
    p = a.near
    for s, letter in ((-1, "h"), (1, "c")):
        with at(p, (s * 0.1, -0.055, 0.0)):
            tap(p, 0.05, letter, 35 * s)
    p.lathe([(0.025, 0), (0.023, 0.006), (0.0145, 0.012), (0.0135, 0.05)], "chrome", 9, (0, -0.052, 0), STEEL)
    p.tube([(0, -0.052, 0.045), (0, -0.054, 0.075), (0, -0.075, 0.098), (0, -0.115, 0.1), (0, -0.15, 0.088), (0, -0.158, 0.068)], [0.0135, 0.0135, 0.013, 0.012, 0.0115, 0.0115], "chrome", 12, STEEL)
    drop(p, 0.0, -0.158, 0.0635, 0.004, "glaze", (0.75, 0.78, 0.78, 0))
    with at(p, (-0.335, -0.11, 0)):  # four brushes: one is very small, and has never been much use
        p.lathe([(0.026, 0), (0.028, 0.004), (0.032, 0.092), (0.026, 0.012), (0.0005, 0.012)], "glaze", 16, tint=srgb("#a8c0c4", "glaze"))
        for q, lean, long, c in ((0.6, 14, 0.185, "#24508a"), (2.4, 16, 0.185, "#a82838"), (3.9, 15, 0.155, "#7a4a9a"), (5.3, 13, 0.125, "#d8a820")):
            with at(p, (-0.012 * math.cos(q), -0.012 * math.sin(q), 0.013), math.degrees(q), roll=lean):
                p.tube([(0, 0, 0), (0, 0, long * 0.5), (0, 0, long * 0.78), (0, 0, long)], [0.0046, 0.0052, 0.0030, 0.0042], "plastic", 9, srgb(c, "plastic"))
                for k in range(5):  # tufts, splayed by use
                    z = long - 0.0245 + 0.0050 * k
                    p.tube([(0.0028, 0, z), (0.0095, 0, z + 0.0002 * (k - 2)), (0.0142, 0, z + 0.0006 * (k - 2))], [0.0024, 0.0026, 0.0030], "cloth_plain", 7, (0.8, 0.79, 0.75, 0))
    with at(p, (-0.335, -0.315, 0), 38):  # paste, and where is its cap
        t = np.arange(16) / 16 * 2 * math.pi
        tube_ = [np.c_[w * np.cos(t), np.full(16, y), z + k * np.sin(t) * (1 + 0.12 * np.sin(t * 2 + y * 60))] for y, w, k, z in ((-0.066, 0.009, 0.009, 0.013), (-0.058, 0.0155, 0.0135, 0.0145), (-0.02, 0.019, 0.0115, 0.0125), (0.015, 0.0205, 0.006, 0.007), (0.05, 0.022, 0.0045, 0.0055), (0.076, 0.0225, 0.0014, 0.0022))]
        red, white = srgb("#b02828", "plastic"), (0.86, 0.86, 0.83, 0)
        loft(p, tube_[::-1], "plastic", np.array([dim(white, 0.8), white, white, white, white, dim(white, 0.9)]))
        p.add(np.vstack([np.c_[tube_[k][2:7, 0] * 0.9, tube_[k][2:7, 1], tube_[k][2:7, 2] + 0.0009] for k in (3, 2, 1)]), [(j * 5 + i, j * 5 + i + 1, (j + 1) * 5 + i + 1, (j + 1) * 5 + i) for j in (0, 1) for i in range(4)], "plastic", red, smooth=True)
        p.tube([(0, -0.064, 0.013), (0, -0.078, 0.013)], 0.0062, "plastic", 7, (0.7, 0.7, 0.68, 0))
        p.tube([(0.001, -0.078, 0.012), (0.004, -0.088, 0.006), (0.012, -0.099, 0.0045), (0.022, -0.1, 0.004)], [0.0045, 0.005, 0.0048, 0.002], "glaze", 6, srgb("#9fd0c4", "glaze"))
    with at(p, (0.345, -0.32, 0), 62):  # razor
        p.tube([(0, -0.055, 0.007), (0, -0.02, 0.007), (0, 0.01, 0.007), (0, 0.04, 0.012)], [0.006, 0.0056, 0.0042, 0.004], "chrome", 7, STEEL)
        p.bevel_box((-0.021, 0.034, 0.008), (0.021, 0.046, 0.016), 0.003, "chrome", STEEL)
    p.lathe([(0.025, 0), (0.0265, 0.004), (0.031, 0.10), (0.025, 0.035), (0.0005, 0.034)], "glaze", 16, (0.335, -0.12, 0), srgb("#8fb0ae", "glaze"))
    with at(p, (0.31, -0.43, 0), -10):  # soap, worn thin, in its dish, in a little of its own water
        loft(p, [oval(0, 0, rx, ry, z, 2.2, 22) for rx, ry, z in ((0.034, 0.022, 0.0), (0.052, 0.036, 0.011), (0.054, 0.038, 0.0145), (0.05, 0.034, 0.0135), (0.034, 0.022, 0.006))], "glaze", srgb("#b88a88", "glaze"), close=True)
        loft(p, [oval(0.002, 0.001, rx, ry, z, 2.4, 20) for rx, ry, z in ((0.034, 0.022, 0.0065), (0.037, 0.0245, 0.013), (0.031, 0.0195, 0.0185), (0.016, 0.009, 0.0165))], "glaze", srgb("#d8d4b0", "glaze"), close=True)
    # Mirror cabinet: two doors, the one by the window ajar
    with at(p, (0, 0, 0.55)):
        w, h, d = 0.33, 0.56, 0.115
        white: Tint = (0.56, 0.55, 0.51, 0)
        for box in ((-w, -d, 0, -w + 0.012, 0, h), (w - 0.012, -d, 0, w, 0, h), (-w + 0.012, -d, 0, w - 0.012, 0, 0.012), (-w + 0.012, -d, h - 0.012, w - 0.012, 0, h)):
            p.box(box[:3], box[3:], "enamel", white, skip="k")
        quad(p, -w, 0, w, h, "enamel", dim(white, 0.8), -0.012)

        def pane(gx: float, drawn_: bool = False) -> None:  # from its hinge along x, its glass to -y: a steel edge, a bevel; fogged from the bath, and somebody has drawn on it with a finger
            p.bevel_box((0, -0.018, 0.002), (0.327, 0, h - 0.002), 0.003, "chrome", (0.42, 0.42, 0.42, 0))
            a0, c0, a1, c1 = 0.008, 0.01, 0.319, h - 0.01
            v = [(x, -0.0183, z) for x, z in ((a0, c0), (a1, c0), (a1, c1), (a0, c1))] + [(x, -0.0195, z) for x, z in ((a0 + 0.012, c0 + 0.012), (a1 - 0.012, c0 + 0.012), (a1 - 0.012, c1 - 0.012), (a0 + 0.012, c1 - 0.012))]
            p.add(np.array(v), [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)], "chrome", (0.8, 0.81, 0.8, 0))
            fog, thin = (0.80, 0.84, 0.86, 0), (0.62, 0.66, 0.68, 0)
            q = np.array(v[4:])
            p.add(np.vstack([q, (q + q.mean(0)) / 2]), [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)] + [(4, 5, 6, 7)], "metal", np.array([thin, thin, fog, fog] + [fog] * 4))
            if drawn_:
                def line(pts: Sequence[tuple[float, float]], pen: float = 0.0036, shut: bool = False) -> None:  # where a finger went, the glass is bare
                    w_ = np.array(pts, float)
                    d = (np.roll(w_, -1, 0) - np.roll(w_, 1, 0)) if shut else np.gradient(w_, axis=0)
                    n_ = np.c_[-d[:, 1], d[:, 0]] / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9) * pen
                    k = len(w_)
                    row = lambda s_: np.c_[(w_ + n_ * s_)[:, 0], np.full(k, -0.0199), (w_ + n_ * s_)[:, 1]]
                    p.add(np.vstack([row(1), row(-1)]), [(i, k + i, k + (i + 1) % k, (i + 1) % k) for i in range(k if shut else k - 1)], "chrome", (0.16, 0.17, 0.19, 0))
                o = lambda x_, z_, r_: [(x_ + r_ * math.cos(a_) * (1 + 0.05 * math.sin(2 * a_)), z_ + r_ * math.sin(a_)) for a_ in np.arange(22) / 22 * 2 * math.pi]
                line(o(0.155, 0.235, 0.034), shut=True)
                line(o(0.158, 0.294, 0.025), shut=True)
                line(o(0.154, 0.338, 0.018), shut=True)
                line([(0.128, 0.357), (0.150, 0.3575), (0.180, 0.356)])
                line([(0.139, 0.359), (0.140, 0.382), (0.168, 0.381), (0.169, 0.358)])
                line([(0.143, 0.202), (0.139, 0.180), (0.137, 0.163), (0.121, 0.161)])
                line([(0.169, 0.203), (0.176, 0.185), (0.188, 0.174), (0.176, 0.166)])
                line([(0.182, 0.300), (0.202, 0.318), (0.214, 0.345)])
                line([(0.134, 0.296), (0.114, 0.286), (0.099, 0.290)])
                for x_, z_ in ((0.139, 0.160), (0.214, 0.343)):  # and drops have run from it
                    line([(x_, z_), (x_ + 0.001, z_ - 0.03), (x_ - 0.001, z_ - 0.075), (x_, z_ - 0.09)], 0.0014)
            knob(p, gx, -0.018, 0.03, 0.008, STEEL, "chrome", 6)
        with at(p, (-w, -d, 0)):
            pane(0.31, True)
        with at(p, (w, -d, 0), 48, scale=(-1, 1, 1)):
            pane(0.31)
        for z in (0.19, 0.37):
            p.box((0.0, -d + 0.012, z), (w - 0.012, -0.012, z + 0.005), "glaze", (0.7, 0.78, 0.74, 0), skip="klr")
        for x, z, r, t, c, cap in ((0.05, 0.012, 0.02, 0.10, "#8a4a18", "#e0dcd0"), (0.17, 0.012, 0.025, 0.085, "#3f6a50", "#d8d4c8"), (0.24, 0.012, 0.018, 0.12, "#c8bca4", "#a82838"), (0.06, 0.195, 0.02, 0.07, "#8a4a18", "#e0dcd0"), (0.2, 0.195, 0.028, 0.055, "#2a4a7a", "#c8c8c4"), (0.09, 0.375, 0.022, 0.11, "#c89088", "#e0dcd0"), (0.19, 0.375, 0.016, 0.08, "#c8c4b8", "#4a8a80")):
            bottle(p, (x, -0.058, z), r, t, c, cap, sides=11, turn=x * 200 - 25, slim=0.6)
        with at(p, (0.27, -0.06, 0.375)):  # a roll of gauze
            p.lathe([(0.006, 0.0), (0.019, 0.0), (0.019, 0.03), (0.006, 0.03)], "cloth_plain", 9, tint=(0.85, 0.83, 0.77, 0))
    # A strip of round bulbs over it, off
    with at(p, (0, 0, 1.2)):
        p.bevel_box((-0.3, -0.03, -0.035), (0.3, 0, 0.035), 0.006, "chrome", STEEL)
        for x in (-0.2, 0.0, 0.2):
            with at(p, (x, -0.03, 0), pitch=90):
                p.lathe([(0.017, 0.0), (0.020, 0.006), (0.031, 0.020), (0.0372, 0.038), (0.0350, 0.056), (0.0245, 0.071), (0.0110, 0.0780), (0.0004, 0.0792)], "enamel", 18, tint=(0.86, 0.83, 0.74, 0))
    # The night light, a shell in the socket beside the cabinet
    with at(p, (0.44, 0, 0.36)):
        p.box((-0.035, -0.0165, -0.075), (0.035, -0.009, 0.04), "plastic", IVORY, skip="k")
        for z in (-0.056,):
            for dx in (-0.007, 0.007):
                quad(p, dx - 0.0015, z - 0.006, dx + 0.0015, z + 0.006, "plastic", srgb("#1a1814", "plastic"), -0.0169)
        p.box((-0.016, -0.036, -0.03), (0.016, -0.016, 0.0), "plastic", (0.85, 0.83, 0.76, 0), skip="k")
        n, rows = 23, ((0.0, 0.0), (0.25, 0.0165), (0.5, 0.0205), (0.78, 0.0150), (0.94, 0.0062), (1.0, 0.0))
        v, e = [], []
        for k, belly in rows:  # ribs fan out from its hinge; behind it a bulb of four watts, hot low down in the middle
            for i, q in enumerate(np.linspace(-0.25, math.pi + 0.25, n)):
                rib = 1 if i % 2 == 0 else 0.965
                x, z = 0.054 * math.cos(q) * rib * k, -0.006 + 0.072 * max(math.sin(q), -0.3) * rib * k
                v.append((x, -0.036 - belly * (1 if i % 2 == 0 else 0.88), z))
                far = math.hypot(x, z - 0.016) / 0.03
                e.append(glow("#ff9a48" if far > 0.9 else "#ffb468", (7.0 / (1 + far**2 * 1.3)) * (1 if i % 2 == 0 else 0.72)))
        v, e = np.array(v), np.array(e)
        f = [(j * n + i, (j + 1) * n + i, (j + 1) * n + i + 1, j * n + i + 1) for j in range(5) for i in range(n - 1)]
        p.add(v, [q[::-1] for q in f], "lit", e, smooth=True)
        p.add(v + (0, 0.001, 0), f, "lit", e, smooth=True)
        a.lamp("table", (0, -0.12, 0.04), 0.15, (1, 0.6, 0.3), 0.03, "bath")


def walls_and_corners(a: Asset) -> None:
    p = a.near
    # Towels on the left wall, their rail between two posts
    with on(p, "W", -6.0, 1.62, 1.18):
        for s in (-1, 1):
            with at(p, (s * 0.42, -0.0098, 0), pitch=90):
                p.lathe([(0.026, 0), (0.024, 0.006), (0.013, 0.01), (0.012, 0.045), (0.015, 0.05), (0.014, 0.062), (0.0004, 0.065)], "chrome", 14, tint=STEEL)
        p.tube([(-0.42, -0.06, 0), (0.42, -0.06, 0)], 0.0085, "chrome", 7, STEEL, caps=False)
        for x0, x1, long, back, c, band, seed in ((-0.385, -0.035, 0.62, 0.52, "#3f6f74", "#d0c4a8", 3), (0.05, 0.345, 0.44, 0.37, "#c9b08a", "#8a4a50", 8)):
            dye, stripe = srgb(c, "wool"), srgb(band, "wool")
            towel(p, x0, x1, long, back, dye, ((0.055, 0.062, dim(dye, 0.75)), (0.075, 0.102, stripe), (0.112, 0.139, stripe), (0.152, 0.159, dim(dye, 0.75))), seed=seed)
    with at(p, (-5.80, 1.93, 0), 84):  # scales
        p.bevel_box((-0.14, -0.13, 0.008), (0.14, 0.13, 0.045), 0.01, "enamel", srgb("#b8b2a0", "enamel"))
        p.box((-0.115, -0.115, 0.044), (0.115, 0.055, 0.0475), "rubber", (0.9, 0.9, 0.9, 0), skip="b")
        for k in range(6):
            level(p, -0.105, -0.104 + 0.028 * k, 0.105, -0.095 + 0.028 * k, 0.0478, "rubber", (0.45, 0.45, 0.45, 0))
        dial = [(0.05 * math.cos(q), 0.075 + 0.036 * math.sin(q)) for q in np.linspace(0, math.pi, 20)]
        p.tube([(x, y, 0.0455) for x, y in [*dial, dial[0]]], 0.003, "chrome", 6, STEEL, caps=False)
        p.poly([(x, y, 0.0458) for x, y in dial], "paper", ink("#e0dcd0"))
        for q in np.linspace(0.35, math.pi - 0.35, 5):
            c, s = math.cos(q), math.sin(q)
            p.poly([(0.036 * c + 0.0006 * s, 0.075 + 0.026 * s - 0.0006 * c, 0.0461), (0.045 * c + 0.0006 * s, 0.075 + 0.032 * s - 0.0006 * c, 0.0461), (0.045 * c - 0.0006 * s, 0.075 + 0.032 * s + 0.0006 * c, 0.0461), (0.036 * c - 0.0006 * s, 0.075 + 0.026 * s + 0.0006 * c, 0.0461)], "paper", ink("#2a2620"))
        p.poly([(-0.0012, 0.077, 0.0464), (0.0012, 0.077, 0.0464), (0.0004, 0.105, 0.0464), (-0.0004, 0.105, 0.0464)], "paper", ink("#a82020"))
    # The step she needs for the basin, painted by her father, trodden bare
    with at(p, (-5.09, 2.12, 0), 91):
        t, bare = srgb("#3f6a86"), (0.62, 0.5, 0.36, 0)
        p.bevel_box((-0.17, -0.10, 0.175), (0.17, 0.10, 0.197), 0.006, "paint", t)
        for s in (-1, 1):
            p.bevel_box((s * 0.145 - 0.009, -0.085, 0), (s * 0.145 + 0.009, 0.085, 0.176), 0.003, "paint", dim(t, 0.85))
        p.box((-0.136, 0.05, 0.05), (0.136, 0.065, 0.176), "paint", dim(t, 0.7), skip="bt")
        p.poly([(x, y, 0.1974) for x, y in star_points(0.055)], "paint", srgb("#d8b448"))
        for x, y, r, s in ((-0.075, -0.045, 0.03, 3), (0.07, -0.05, 0.034, 7)):  # two small heels
            p.poly([(u, v, 0.1977) for u, v in blob(x, y, r, s, 26, 1.35)], "oak", bare)
        p.poly([(-0.12, -0.1002, 0.188), (0.1, -0.1002, 0.186), (0.09, -0.0965, 0.1972), (-0.1, -0.0965, 0.1974)], "oak", dim(bare, 0.9))
    hamper(a)
    robe(p)
    with at(p, (-5.25, 1.9, CEIL), pitch=180):
        p.lathe([(0.135, 0), (0.137, 0.012), (0.128, 0.02)], "chrome", 28, tint=STEEL)
        p.lathe([(0.126, 0.018), (0.118, 0.048), (0.09, 0.075), (0.045, 0.09), (0.0005, 0.094)], "glaze", 26, tint=srgb("#e0d8c4", "glaze"))


def woven_cane(p: Mesh, wide: float, tall: float, off: float, n: int, rows: int, tint: Tint, flat_: bool = False) -> None:
    """A panel at y -off, facing -y, x from -wide to wide, z 0 to tall: flat canes going over one stake and under the next, each row the other way round."""
    u = np.linspace(-1, 1, 2 * n + 1)
    step = tall / rows
    for k in range(rows):
        over = 0.0034 * np.cos(np.arange(2 * n + 1) * math.pi / 2 * 1.0 + (k % 2) * math.pi)
        z0, z1 = k * step + step * 0.06, (k + 1) * step - step * 0.06
        prof = ((z0, 0.0, 0.8), (z1, 0.0, 0.98)) if flat_ else ((z0, -0.0010, 0.72), ((z0 + z1) / 2, 0.0012, 1.06), (z1, -0.0010, 0.86))
        v = np.vstack([np.c_[u * wide, -off - over - bulge, np.full(2 * n + 1, z)] for z, bulge, _ in prof])
        m = 2 * n + 1
        dark = np.tile(1.0 + 0.16 * over / 0.0034, len(prof)) * np.repeat([q[2] for q in prof], m) * (1 + 0.10 * math.sin(k * 2.7))
        p.add(v, [(j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i) for j in range(len(prof) - 1) for i in range(2 * n)], "paint", np.c_[np.clip(np.outer(dark, tint[:3]), 0, 1), 0 * dark], v[:, [0, 2]], True)
    quad(p, -wide, 0, wide, tall, "paint", dim(tint, 0.12), -off + 0.0036)


def hamper(a: Asset) -> None:
    """Of cane, woven over and under its stakes; more in it than it holds."""
    p = a.near
    with on(p, "E", -4.5, 2.80):
        cane = srgb("#b08a58", "paint")
        w, d, h = 0.17, 0.29, 0.56
        for yaw, wide, off, n in ((0, w, d, 10), (90, d / 2, w, 6), (-90, d / 2, w, 6)):
            with at(p, (0, -d / 2 if yaw else 0, 0), yaw):
                woven_cane(p, wide, h, off, n, 16, cane, flat_=yaw != 0)
        for x0, y0, x1, y1 in ((-w, -d, w, -d), (-w, -d, -w, 0), (w, -d, w, 0)):  # its rims, two canes wound round each other
            for z in (0.010, h - 0.006):
                if z < 0.1:
                    p.tube([(x0, y0, z), (x1, y1, z)], 0.009, "paint", 7, dim(cane, 0.8), caps=False)
                    continue
                t = np.linspace(0, 1, 13)
                for k in (0, math.pi):
                    c, s_ = np.cos(t * 28 + k) * 0.0042, np.sin(t * 28 + k) * 0.0042
                    p.tube(np.c_[x0 + (x1 - x0) * t + c * (x0 == x1), y0 + (y1 - y0) * t + c * (y0 == y1), z + s_], 0.0058, "paint", 5, dim(cane, 1.0 if k else 0.8), caps=False)
        for x in (-w, w):
            p.tube([(x, -d, 0), (x, -d, h)], 0.0078, "paint", 9, dim(cane, 0.85))
        u, v = np.meshgrid(np.linspace(-1, 1, 13), np.linspace(-1, 1, 11))  # what fills it: sheets, sunk in on themselves
        heap = h - 0.020 + 0.014 * np.sin(u * 5 + 1.5 * np.sin(v * 4)) * np.sin(v * 5 + u * 2) + 0.010 * np.sin(u * 9 - v * 6) - 0.022 * np.maximum(np.abs(u), np.abs(v)) ** 4
        p.add(np.stack([u * (w - 0.006), -d / 2 + v * (d / 2 - 0.006), heap], -1).reshape(-1, 3), [(j_ * 13 + i_, j_ * 13 + i_ + 1, (j_ + 1) * 13 + i_ + 1, (j_ + 1) * 13 + i_) for j_ in range(10) for i_ in range(12)], "cloth_plain", srgb("#a8a294", "cloth_plain"), np.stack([u * w, v * d / 2], -1).reshape(-1, 2), True)
        hard = Mesh()  # its rim, and a heap in it
        hard.box((-w - 0.006, -d - 0.006, 0), (w + 0.006, 0, h - 0.03), "oak")
        hard.box((-w - 0.008, -d - 0.008, h - 0.06), (w + 0.008, -d + 0.012, h + 0.006), "oak")
        for x, y, r in ((-0.085, -0.17, 0.08), (0.075, -0.12, 0.085), (0.02, -0.2, 0.07)):
            ball(hard, (x, y, h - 0.03), r, "oak", sides=10, rings=6)
        for hue, seed, wool, (cx, cy, wx, wy) in (("#4a5a78", 3, 0, (-0.02, -0.17, 0.31, 0.32)), ("#c4b8a4", 5, 1, (-0.045, -0.24, 0.21, 0.46))):  # what was thrown in last lies on top, a towel with its end over the edge
            x, rest = lay(lambda u, v, cx=cx, cy=cy, wx=wx, wy=wy, seed=seed: np.c_[cx + (u - 0.5) * wx + 0.03 * np.sin(v * 5 + seed), cy + (v - 0.5) * wy, h + 0.085 + 0.02 * np.sin(u * 9 + seed) * np.sin(v * 8 + seed)], 13, 15, bulk(hard), 1.22, seconds=1.4, stiff=0.12, rub=0.8, thick=0.014 if wool else 0.008, floor=0.0, seed=seed)
            x[..., 1] = np.minimum(x[..., 1], -0.006)
            show(p, x, rest, "wool" if wool else "cloth_plain", srgb(hue, "wool" if wool else "cloth_plain"), thick=0.008 if wool else 0.005, back=False)
            hard.add(x.reshape(-1, 3), body(x).faces, "oak")
        with at(p, (0, -0.052, h + 0.004), pitch=-4):  # its lid stands open against the wall: it will not shut
            for x0, z0, x1, z1 in ((-w, 0, w, 0), (-w, d, w, d), (-w, 0, -w, d), (w, 0, w, d)):
                p.tube([(x0, -0.012, z0 + 0.008), (x1, -0.012, z1 + 0.008)], 0.008, "paint", 9, dim(cane, 0.9), caps=False)
            with at(p, (0, 0, 0.008)):
                woven_cane(p, w - 0.004, d, 0.012, 12, 10, cane)
        a.solid_box(-w, -d, w, 0, 0.6)


def robe(p: Mesh) -> None:
    """Her mother's, on a hook that hangs over the door's edge."""
    with at(p, (-5.88, 3.272, 0), -86), at(p, (0.38, 0.0175, 1.70), 180):
        p.tube([(0, 0.036, 0.29), (0, 0.036, 0.322), (0, -0.004, 0.322), (0, -0.004, 0.03), (0, -0.03, 0.02), (0, -0.04, 0.045)], 0.004, "chrome", 5, STEEL, caps=False)
        dye = srgb("#8a6a86", "cloth_plain")
        rows = ((0.008, 0.03, 0.014, 0.0, -0.03), (-0.012, 0.085, 0.026, 0.0, -0.034), (-0.07, 0.142, 0.036, 0.003, -0.046), (-0.2, 0.165, 0.044, 0.008, -0.053), (-0.38, 0.158, 0.044, 0.010, -0.053), (-0.51, 0.14, 0.036, 0.010, -0.05), (-0.66, 0.178, 0.046, 0.016, -0.056), (-0.9, 0.2, 0.05, 0.022, -0.06), (-1.13, 0.215, 0.05, 0.028, -0.06))
        p.tube([(-0.014, -0.034, 0.002), (-0.006, -0.0365, 0.026), (0.006, -0.0365, 0.026), (0.014, -0.034, 0.002)], 0.0025, "cloth_plain", 4, dim(dye, 0.7), caps=False)  # its loop, over the hook
        lies = garment(p, rows, "cloth_plain", dye, n=28, fine=2, seed=4, drapes=4, wall=-0.003)[:, 7:22]
        at_ = lambda s, z, out=0.012: (s, float(lies[int(np.argmin(np.abs(lies[:, 7, 2] - z)))][int(np.argmin(np.abs(lies[int(np.argmin(np.abs(lies[:, 7, 2] - z)))][:, 0] - s)))][1]) - out, z)
        for s in (-1, 1):
            sleeve(p, [(s * 0.135, -0.03, -0.09), (s * 0.195, -0.05, -0.2), (s * 0.205, -0.062, -0.38), (s * 0.2, -0.075, -0.56)], [0.05, 0.058, 0.055, 0.052], "cloth_plain", dim(dye, 0.95), 2 + s, 12, 2, 0.5)
            sleeve(p, [(s * 0.2005, -0.0735, -0.535), (s * 0.1995, -0.0765, -0.592)], [0.0575, 0.0590], "wool", dim(dye, 1.25), 0, 12, 2, 0.55, shut=True)  # turned back
        pale, belt = dim(dye, 1.25), dim(dye, 0.75)
        for s, path in ((-1, ((-0.052, -0.030, 0.004), at_(-0.066, -0.06), at_(-0.060, -0.16), at_(-0.028, -0.30), at_(0.006, -0.42), at_(0.014, -0.505))), (1, ((0.052, -0.030, 0.004), at_(0.066, -0.06), at_(0.062, -0.16), at_(0.040, -0.30), at_(0.022, -0.42), at_(0.018, -0.505)))):
            q = bend(path, 3)
            flattened(p, q + (0, -0.002 * (s > 0), 0), (1.0, 0.0, 0.28 * s), np.interp(np.arange(len(q)), (0, 4, 9, len(q) - 1), (0.012, 0.021, 0.020, 0.012)), 0.0052, "wool", pale, n=10, creased=0.05)
        q = np.array([at_(v_, -0.515 + 0.006 * math.sin(v_ * 30), 0.010) for v_ in np.linspace(-0.155, 0.155, 11)])
        flattened(p, q, (0, 0, 1.0), 0.0165, 0.0032, "cloth_plain", belt, n=8, creased=0.5, seed=2)
        for s in (-1, 1):  # its belt, tied once
            path = bend([at_(0.025, -0.512, 0.024), at_(0.025 + s * 0.014, -0.545, 0.026), at_(0.03 + s * 0.017, -0.64, 0.019), at_(0.03 + s * 0.019, -0.74 - 0.05 * s, 0.018), at_(0.03 + s * 0.022, -0.84 - 0.06 * s, 0.018)], 3)
            flattened(p, path, (1.0, 0.0, 0.12 * s), np.interp(np.arange(len(path)), (0, 3, len(path) - 1), (0.007, 0.0145, 0.0165)), 0.0030, "cloth_plain", belt, n=8, creased=0.5, seed=s + 3)
        c = np.array(at_(0.025, -0.515, 0.0225))
        flattened(p, np.array([c + (0.004, 0.006, 0.019), c + (0.002, -0.003, 0.012), c + (0, -0.0065, 0), c + (-0.002, -0.003, -0.012), c + (-0.003, 0.006, -0.018)]), (1.0, 0, 0), np.array([0.012, 0.0155, 0.017, 0.0155, 0.012]), 0.0055, "cloth_plain", belt, n=10, creased=0.35)


def curtain_and_blind(a: Asset) -> None:
    p = a.near
    p.tube([(-6.0, 0.985, 1.98), (-4.5, 0.985, 1.98)], 0.0125, "chrome", 7, STEEL, caps=False)
    for x, yaw in ((-6.0, 90), (-4.5, -90)):
        with at(p, (x, 0.985, 1.98), yaw), at(p, pitch=90):
            p.lathe([(0.03, 0), (0.028, 0.006), (0.017, 0.012)], "chrome", 9, tint=STEEL)
    x0, x1 = -5.975, -5.40
    aqua, pale = srgb("#8fb4aa", "curtain"), (0.52, 0.52, 0.48, 0)
    with at(p, (0, 0.985, 0), 180):  # its good side to the room
        x = drawn(p, -x1, -x0, 0.17, 1.945, lambda u: aqua if int(u * 14) % 2 else pale, full=1.9, folds=7, seed=6, lean=-0.02, frill=0.0, cells_=(30, 5))
        for i in range(7):
            q = x[-1, round((x.shape[1] - 1) * i / 6)]
            p.tube([(q[0] + 0.021 * math.sin(k), q[1] * (0.5 - 0.5 * math.cos(k)), 1.966 + 0.029 * math.cos(k)) for k in np.linspace(0.6, 2 * math.pi - 0.6, 5)], 0.0028, "plastic", 3, (0.8, 0.8, 0.77, 0), caps=False)
    with on(p, "S", -5.25, 0.18):
        roller(p, True, -0.54, 0.54, 1.42, 2.08, -0.075, (0.42, 0.40, 0.33, 0), 0.012)
    a.lamp("window", (-5.25, -0.35, 1.7), 0.03, (1, 0.5, 0.18), 0.3)


def toilet(p: Mesh) -> None:
    """Its tank at the wall on y 0; a cover of long pile, and the spare roll in its hat."""
    pile = srgb("#4f7a78", "wool")
    with on(p, "E", -4.5, 1.35):
        t = np.arange(60) / 60 * 2 * math.pi
        loft(p, [oval(0, -0.1, rx, ry, z, 7, t) for rx, ry, z in ((0.17, 0.066, 0.365), (0.196, 0.078, 0.375), (0.21, 0.084, 0.42), (0.222, 0.0885, 0.695))], "enamel", CLAY)
        loft(p, [oval(0, -0.1, rx, ry, z, 7, t) for rx, ry, z in ((0.226, 0.092, 0.696), (0.236, 0.0985, 0.702), (0.238, 0.0995, 0.722), (0.23, 0.0935, 0.733), (0.2, 0.066, 0.736))], "enamel", dim(CLAY, 1.02), close=True)
        with at(p, (-0.165, -0.1865, 0.64), pitch=90):
            p.lathe([(0.014, 0), (0.013, 0.007), (0.007, 0.01), (0.0065, 0.02)], "chrome", 8, tint=STEEL)
        p.tube([(-0.166, -0.206, 0.64), (-0.14, -0.21, 0.638), (-0.105, -0.212, 0.63)], [0.0065, 0.0055, 0.0085], "chrome", 7, STEEL)
        # Foot, waist, bowl, thrown in one: (half width, half length, height, middle, squareness)
        prof = ((0.122, 0.225, 0.0, -0.27, 3.2), (0.12, 0.222, 0.018, -0.27, 3.2), (0.104, 0.205, 0.04, -0.272, 3), (0.092, 0.19, 0.11, -0.28, 2.8), (0.102, 0.2, 0.19, -0.305, 2.6), (0.138, 0.225, 0.27, -0.355, 2.4), (0.176, 0.245, 0.335, -0.395, 2.2), (0.186, 0.25, 0.372, -0.402, 2.15), (0.184, 0.248, 0.386, -0.402, 2.15))
        loft(p, list(finer_rings([oval(0, cy, rx, ry, z, e, t) for rx, ry, z, cy, e in prof])), "enamel", finer_rings(np.array([dim(CLAY, 0.7), dim(CLAY, 0.85), *[CLAY] * 7])))
        puff(p, (-0.125, -0.24, 0.26), (0.125, -0.03, 0.372), 0.02, "enamel", CLAY, skip="tbk")
        for s in (-1, 1):  # the caps over its bolts, the hinges
            p.lathe([(0.016, 0), (0.014, 0.012), (0.0004, 0.017)], "glaze", 7, (s * 0.112, -0.215, 0.03), CLAY)
            p.tube([(s * 0.075 - 0.018, -0.178, 0.405), (s * 0.075 + 0.018, -0.178, 0.405)], 0.0095, "plastic", 6, dim(WHITE, 1.1))
        loft(p, [oval(0, -0.405, rx, ry, z, 2.2, t) for rx, ry, z in ((0.183, 0.243, 0.388), (0.191, 0.25, 0.393), (0.191, 0.25, 0.404), (0.184, 0.244, 0.408))], "plastic", (0.95, 0.93, 0.86, 0))
        loft(p, [oval(0, -0.405, rx, ry, z, 2.2, t) for rx, ry, z in ((0.182, 0.241, 0.41), (0.189, 0.248, 0.414), (0.19, 0.249, 0.42))], "plastic", (0.95, 0.93, 0.86, 0))
        t2 = np.arange(48) / 48 * 2 * math.pi  # long pile, pulled over the lid by an elastic, parted where hands go
        shag = lambda k, h: 1 + k * (0.010 * np.sin(t2 * 11 + h * 90) + 0.007 * np.sin(t2 * 19 + h * 50))
        loops(p, [oval(0, -0.405, rx, ry, z, 2.2, t2) * np.c_[shag(1, z), 0 * t2 + 1, 0 * t2 + 1] + np.c_[0 * t2, 0 * t2, up * np.sin(t2 * 7 + z * 300)] for rx, ry, z, up in ((0.186, 0.245, 0.411, 0), (0.197, 0.256, 0.417, 0.001), (0.200, 0.259, 0.428, 0.0015), (0.196, 0.255, 0.440, 0.0015), (0.183, 0.241, 0.450, 0.0016), (0.150, 0.203, 0.4555, 0.0018), (0.095, 0.130, 0.4575, 0.0016), (0.035, 0.050, 0.4580, 0.0006))], "wool", [dim(pile, k) for k in (0.55, 0.75, 0.92, 1.0, 1.05, 1.1, 1.06, 1.08)], cap=True, round_=True)
        # The water's way in: a valve at the wall, a flex to the tank
        p.tube([(-0.2, -0.008, 0.17), (-0.2, -0.05, 0.17)], [0.011, 0.009], "chrome", 7, STEEL)
        with at(p, (-0.2, -0.05, 0.17), pitch=90):
            p.lathe([(0.006, 0), (0.017, 0.006), (0.017, 0.014), (0.004, 0.018)], "chrome", 8, tint=STEEL)
        p.tube([(-0.2, -0.042, 0.178), (-0.205, -0.05, 0.25), (-0.18, -0.075, 0.31), (-0.165, -0.09, 0.372)], 0.0045, "chrome", 5, STEEL, caps=False)
        with at(p, (0.06, -0.10, 0.736)):  # crocheted by somebody's mother: a roll under a hat, its brim in waves
            pink, cream = srgb("#b87a80", "wool"), srgb("#d8ccb0", "wool")
            q = np.arange(24) / 24 * 2 * math.pi
            ring = lambda r, z, w=0.0, r2=0.0: np.c_[r * np.cos(q) * (1 + r2 * np.sin(q * 6)), r * np.sin(q) * (1 + r2 * np.sin(q * 6)), z + w * (1 + np.sin(q * 3))]
            loft(p, [ring(0.104, 0.001, 0.008), ring(0.1, 0.008, 0.008), ring(0.066, 0.016)], "wool", pink)
            loft(p, [ring(0.065, 0.015), ring(0.065, 0.045)], "wool", cream)
            loft(p, [ring(0.063, 0.044), ring(0.0645, 0.07, 0, 0.012), ring(0.063, 0.097, 0, 0.012), ring(0.048, 0.117, 0, 0.02), ring(0.02, 0.126)], "wool", np.array([dim(pink, 0.85), pink, pink, dim(pink, 1.08), pink]), close=True)
            ball(p, (0.0, -0.068, 0.034), 0.014, "wool", cream, 7, 4)
        with at(p, (0.275, -0.12, 0)):  # the plunger, where it is hoped nobody looks
            p.lathe([(0.055, 0), (0.061, 0.006), (0.058, 0.03), (0.045, 0.058), (0.022, 0.075), (0.017, 0.1)], "rubber", 22, tint=srgb("#6a2018", "rubber"))
            p.tube([(0, 0, 0.09), (-0.012, 0.045, 0.52)], [0.0095, 0.0085], "oak", 12, (0.5, 0.42, 0.32, 0))


def bath(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    tiling(p)
    tub(a)
    in_the_water(p)
    fittings_of_tub(p)
    ready(p)
    walls_and_corners(a)
    curtain_and_blind(a)
    y0, y1, d, h = 1.72, 2.52, 0.47, 0.8
    with on(p, "E", -4.5, (y0 + y1) / 2):
        w = y1 - y0
        basin(a, w, d, h)
        with at(p, (w / 2 + 0.002, -0.33, 0.60), 90):  # the roll in use, on the cupboard's side
            p.tube([(-0.065, 0, 0), (-0.065, -0.055, 0), (0.065, -0.055, 0), (0.065, 0, 0)], 0.005, "chrome", 5, STEEL, caps=False)
            white = (0.95, 0.93, 0.88, 0)
            p.tube([(-0.052, -0.06, 0), (0.052, -0.06, 0)], 0.042, "paper", 26, white, caps=False)
            for s in (-1, 1):
                t = np.arange(26) / 26 * 2 * math.pi * s
                p.add(np.vstack([np.c_[np.full(26, s * 0.052), -0.06 + r * np.cos(t), r * np.sin(t)] for r in (0.042, 0.02)]), [(i, (i + 1) % 26, 26 + (i + 1) % 26, 26 + i) for i in range(26)], "paper", dim(white, 0.92))
                p.add(np.vstack([np.c_[np.full(26, s * x_), -0.06 + 0.02 * np.cos(t), 0.02 * np.sin(t)] for x_ in (0.052, 0.030)]), [(i, (i + 1) % 26, 26 + (i + 1) % 26, 26 + i) for i in range(26)], "paper", ink("#6a5238"), smooth=True)
            p.grid(lambda u, v: np.c_[(u - 0.5) * 0.104, -0.103 + 0.01 * (1 - v) ** 2 - 0.004 * np.sin(v * 9) * (1 - v), 0.005 - 0.15 * (1 - v) + 0.006 * np.sin(u * 14) * (v < 0.05)], 4, 4, "paper", white)
    a.solid_box(-4.99, y0, -4.5, y1, 0.85)
    toilet(p)
    a.solid_box(-5.16, 1.13, -4.5, 1.57, 0.75)
    woven(p, first)
    in_sight(p, first, (-5.85, 1.1, FLOOR + 1.0, -4.65, 3.15, FLOOR + 1.8), (-5.85, 3.4, FLOOR + 1.2, -5.15, 4.2, FLOOR + 1.8), (-6.5, -3, 1.3, -4, -0.5, 2.1), lamps=[k for k in a.lamps if k["room"] == "bath"], step=0.3)
    seen_only(p, first, (-5.95, 0.25, FLOOR + 0.9, -4.55, 3.2, FLOOR + 1.9), (-6.2, 3.3, FLOOR + 1.2, -4.7, 4.3, FLOOR + 1.9), (-8, -9, 1.2, -3, 0, 2.1))
