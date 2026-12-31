"""Behind the signalman's house: his railway goes out through the kitchen's wall over the back door's shoulder, down a trestle in two bends, round a loop he has cleared, and on, under snow nobody has touched, to a platform a hand long at the edge of the wood.
Whoever has seen the small street indoors, and the prints finer than a needle in it, may find where they begin: they lie on the snow by that platform and on the trestle's plank, and go in at the hole in the wall.

The way itself is kept in tools/engineer/enline.py (`garden`, `loop`), so that what is outside meets what is inside; heights over the ground here are those of the house's own floor of the plan (kit axes: x right, y into the lot).
Three assets, each at a spot of its own; the snow's height there is taken off, for the plan sets things down on it."""

from __future__ import annotations

import importlib
import itertools
import json
import math
import sys
from collections.abc import Sequence

import numpy as np
from kit import ROOT, Asset, Mesh, Tint, srgb


def ours() -> tuple:
    """The railway's own helpers. They want the `things` of tools/rooms; the props have a file of the same name, which is put back afterwards."""
    twice = ("things", "shapes", "cars", "street")
    kept = {n: sys.modules.pop(n) for n in twice if n in sys.modules}
    path = sys.path[:]
    sys.path[:0] = [str(ROOT / "tools" / d) for d in ("engineer", "rooms", "home", "blue", "gran", "houses")]
    try:
        return tuple(importlib.import_module(n) for n in ("enline", "encars", "things", "enstairs"))
    finally:
        sys.path[:] = path
        for n in twice:
            sys.modules.pop(n, None)
        sys.modules.update(kept)


enline, encars, things, enstairs = ours()
at, ball, dim, glow = things.at, things.ball, things.dim, things.glow
FLOOR = 0.45
SNOW: Tint = srgb("#e8edf2", "snow")
CEDAR = srgb("#b9ab97", "wood_raw")
"""Gone grey in the weather: brown, it was black against the wood at night."""
IRON = srgb("#26282a", "metal")
GRIT = srgb("#4a4642", "concrete")

PLAN = json.loads((ROOT / "plan/plan.json").read_text())
LOT = next(q for q in PLAN["lots"] if q["name"] == "engineer")
GROUND = np.load(ROOT / "plan/ground.npy")


def height(x: float, y: float) -> float:
    """The snow there, over the house's zero."""
    c, s = math.cos(LOT["yaw"]), math.sin(LOT["yaw"])
    wx, wz = LOT["x"] + x * c - y * s, LOT["z"] - x * s - y * c
    h, k = GROUND.shape
    u, v = (wx / PLAN["tile"][0] + 0.5) % 1 * k - 0.5, (wz / PLAN["tile"][1] + 0.5) % 1 * h - 0.5
    i, j = math.floor(u), math.floor(v)
    q = lambda jj, ii: float(GROUND[jj % h, ii % k])
    return (q(j, i) * (1 - u + i) + q(j, i + 1) * (u - i)) * (1 - v + j) + (q(j + 1, i) * (1 - u + i) + q(j + 1, i + 1) * (u - i)) * (v - j) - LOT["y"]


def even(q: np.ndarray, step: float) -> np.ndarray:
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    t = np.linspace(0, s[-1], max(2, round(s[-1] / step) + 1))
    return np.stack([np.interp(t, s, q[:, k]) for k in range(q.shape[1])], -1)


def outside() -> np.ndarray:
    """The garden's line from the wall to where the loop closes: x, y, z of the rails' top."""
    q = enline.with_height("garden") + (0, 0, FLOOR)
    first = int(np.argmax(q[:, 1] > enline.OUT))
    return np.vstack([[q[first, 0], enline.OUT - 0.10, q[first - 1, 2]], q[first:]])


def spur() -> np.ndarray:
    """From the trestle's foot straight on where the loop bends away: to the platform. Nobody has cleared it."""
    q = np.array(enline.Way(-0.3, 16.4, 0).bend(60, 1.6).go(2.5).bend(30, 1.0).go(0.95).pts)
    z = np.interp(np.linspace(0, 1, len(q)), (0, 0.15, 1), (enline.LOOP + FLOOR, enline.LOOP + FLOOR, height(*q[-1]) + 0.12))
    return np.c_[q, z]


def ends(p: Mesh, q: np.ndarray, step: float, long: float = 0.046, wide: float = 0.0075, tall: float = 0.0045, below: bool = False, seed: int = 0, white: float = 0.0) -> None:
    """Sleepers under the points q; white: how many of them still have snow on their ends."""
    rng = np.random.default_rng(seed)
    e = enline.sideways(q)
    n = max(1, round(step / float(np.linalg.norm(q[1] - q[0]))))
    for i in range(0, len(q), n):
        a = math.degrees(math.atan2(-e[i, 0], e[i, 1])) + float(rng.normal(0, 1.4))
        k = min(len(q) - 1, i + 1)
        d = q[k] - q[k - 1]
        with at(p, tuple(q[i] - (0, 0, enline.RAIL + tall)), a, roll=-math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))):
            p.box((-wide / 2, -long / 2, 0), (wide / 2, long / 2, tall), "wood_raw", dim(enline.CREOSOTE, float(rng.uniform(0.7, 1.3))), skip="" if below and float(q[i, 2]) > 1.35 else "b")
            for s in (-1, 1):
                if rng.random() < white:
                    y0, y1 = sorted((s * 0.0135, s * (long / 2 + 0.001)))
                    p.box((-wide / 2 - 0.0008, y0, tall), (wide / 2 + 0.0008, y1, tall + float(rng.uniform(0.002, 0.005))), "snow", SNOW, skip="bf" if s > 0 else "bk")


def track(p: Mesh, q: np.ndarray, below: bool = False) -> None:
    for s in (-1, 1):
        a, b = sorted((s * enline.GAUGE / 2, s * (enline.GAUGE / 2 + enline.HEAD)))
        enline.ribbon(p, q, a, b, -enline.RAIL, 0, "trim", (0.52, 0.50, 0.47, 0), "t")
        enline.ribbon(p, q, a, b, -enline.RAIL, 0, "metal", srgb("#6a4c3a", "metal"), "blr" if below else "lr")


def steps(p: Mesh, q: np.ndarray, side: float, up: float, seed: int, every: float = 0.0175, size: float = 1.4) -> None:
    """Prints of somebody three centimetres tall, along the points q; a third too large, or the tape would swallow them."""
    rng = np.random.default_rng(seed)
    f = even(q, every)
    e = enline.sideways(f)
    for i in range(1, len(f) - 1):
        c = f[i] + e[i] * (side + (0.0027 if i % 2 else -0.0027) + float(rng.normal(0, 0.0004)))
        d = np.array([e[i, 1], -e[i, 0], 0])
        d[2] = (f[i + 1, 2] - f[i - 1, 2]) / max(float(np.hypot(*(f[i + 1] - f[i - 1])[:2])), 1e-6)
        w, d = e[i] * 0.00105 * size, d * size
        p.poly([c - d * 0.0025 - w + (0, 0, up), c - d * 0.0025 + w + (0, 0, up), c + d * 0.0025 + w * 1.3 + (0, 0, up), c + d * 0.0025 - w * 1.3 + (0, 0, up)][::-1], "snow", (0.17, 0.21, 0.29, 0))


def bank(p: Mesh, q: np.ndarray, sides: Sequence[int], seed: int, reach: float = 0.40, fade: tuple[bool, bool] = (True, True)) -> None:
    """What he shovelled and what the rails melted: a bed of wet stone, a sharp edge, a wall of thrown snow, and its long back down to where nobody has been. fade: which of its ends sink into the ground."""
    rng = np.random.default_rng(seed)
    e, n = enline.sideways(q), len(q)
    top = -enline.RAIL - 0.0036
    full = np.ones(n)
    for on, k in zip(fade, (np.arange(n), np.arange(n)[::-1]), strict=True):
        full = np.minimum(full, np.clip(k / 4, 0, 1) ** 0.7) if on else full
    wave = lambda k: np.convolve(np.r_[rng.normal(0, 1, n + 8)], np.ones(5) / 5, "same")[4 : 4 + n] * k
    for s in sides:
        rows = [(0.0 * wave(1), np.full(n, top)), (0.040 + wave(0.002), np.full(n, top - 0.001)), (0.056 + wave(0.007), np.full(n, top - 0.010))]
        v = np.vstack([q + e * (s * u)[:, None] + np.c_[0 * u, 0 * u, z] for u, z in rows])
        fs = lambda m, s=s: [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i)[:: s] for j in range(m - 1) for i in range(n - 1)]
        p.add(v, fs(3), "concrete", GRIT, smooth=True)
        u1, lip = rows[2][0], 0.042 + wave(0.050)
        out = [(u1, rows[2][1]), (u1 + 0.006, top + 0.010 + 0 * u1), (u1 + 0.030 + wave(0.012), lip), (u1 + 0.085 + wave(0.03), lip * 0.92 + rng.normal(0, 0.011, n)), (u1 + 0.17 + wave(0.05), lip * 0.35 - 0.015 + rng.normal(0, 0.012, n)), (reach - 0.07 + (edge := wave(0.05)), "foot"), (reach - 0.02 + edge, None)]
        rowsv = []
        for u, z in out:
            c = q + e * (s * u)[:, None]
            under = np.array([height(a, b) - 0.09 for a, b in c[:, :2]])  # steep where it meets the ground: a shallow edge is cut by the snow into teeth
            if isinstance(z, str):
                c[:, 2] = under + 0.125 * full
                rowsv.append(c)
                continue
            c[:, 2] = np.maximum(under, (q[:, 2] + z) * full + under * (1 - full)) if z is not None else under
            rowsv.append(c)
        p.add(np.vstack(rowsv), fs(len(out)), "snow", SNOW, smooth=True)


def crumbs(p: Mesh, w: float, z: float, rng: np.random.Generator) -> None:
    """What the night has left on a girt: a strip of snow, high and low, broken off here and there."""
    n = max(4, round(w / 0.045))
    y = np.linspace(-w, w, n + 1)
    up = rng.uniform(0.006, 0.022, n + 1) * (rng.random(n + 1) > 0.12)
    v = np.vstack([np.c_[np.full(n + 1, x), y, z + k * up] for x, k in ((-0.0225, 0.0), (-0.013, 0.85), (0.013, 1.0), (0.0225, 0.0))])
    m = n + 1
    p.add(v, [(j * m + i, (j + 1) * m + i, (j + 1) * m + i + 1, j * m + i + 1) for j in range(3) for i in range(n)], "snow", SNOW, smooth=True)


def lumps(p: Mesh, q: np.ndarray, sides: Sequence[int], every: float, seed: int) -> None:
    """Clods that rolled where he threw them: here a heap of six, there one, then none for a while; the largest five times the smallest."""
    rng = np.random.default_rng(seed)
    f = even(q, every)
    e = enline.sideways(f)
    for i in range(1, len(f) - 1):
        for s in sides:
            if rng.random() < 0.35:
                continue
            many, u0, along = int(rng.integers(1, 7)), float(rng.uniform(0.16, 0.42)), float(rng.uniform(-0.3, 0.3)) * every
            d = np.array([e[i, 1], -e[i, 0], 0])
            for n in range(many):
                u = u0 + float(rng.normal(0, 0.055))
                c = f[i] + e[i] * (s * u) + d * (along + float(rng.normal(0, 0.085)))
                r = 0.008 * 5 ** float(rng.random() ** (0.6 if n == 0 else 1.7))
                z = max(height(float(c[0]), float(c[1])) + 0.3 * r + 0.012, float(f[i, 2]) + 0.03 - 0.5 * abs(u - 0.08))
                t = np.arange(5) * 2 * math.pi / 5 + rng.uniform(0, 6)
                k = rng.uniform(0.75, 1.2, (2, 5)) * r
                ring = [np.c_[c[0] + k[0] * np.cos(t), c[1] + k[0] * np.sin(t), np.full(5, z - 0.6 * r)], np.c_[c[0] + 0.8 * k[1] * np.cos(t + 0.3), c[1] + 0.8 * k[1] * np.sin(t + 0.3), z + 0.45 * k[1]]]
                p.add(np.vstack([*ring, [(c[0], c[1], z + 0.85 * r)]]), [(a, (a + 1) % 5, 5 + (a + 1) % 5, 5 + a) for a in range(5)] + [(5 + a, 5 + (a + 1) % 5, 10) for a in range(5)], "snow", SNOW, smooth=True)


def bent(p: Mesh, x: float, y: float, z: float, yaw: float, tall: float, seed: int) -> None:
    """One frame of the trestle under a cap whose top is z: two posts upright, two that lean out, girts, braces; its feet in the snow."""
    rng = np.random.default_rng(seed)
    tone = lambda: dim(CEDAR, float(rng.uniform(0.75, 1.2)))
    with at(p, (x, y, z), yaw):  # y across the line
        p.box((-0.015, -0.070, -0.026), (0.015, 0.070, 0), "wood_raw", tone())
        foot = -tall - 0.35
        lean = lambda h: 0.050 + 0.105 * -h  # how far out a leaning post is at a height below the cap
        post = lambda y0, y1: p.add(np.array([(sx * 0.0110, yy + sy * 0.0110, zz) for yy, zz in ((y0, -0.026), (y1, foot)) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]), [(4 + i, 4 + (i + 1) % 4, (i + 1) % 4, i) for i in range(4)], "wood_raw", tone())
        for s in (-1, 1):
            post(s * 0.050, s * lean(foot))
            if tall > 0.55:
                post(s * 0.019, s * 0.019)
        floors = [-0.020, *np.arange(-0.46, -tall + 0.12, -0.42), -tall + 0.03]
        for h0, h1 in itertools.pairwise(floors):
            w = lean(h1) + 0.018
            if h1 < -0.2 and h1 > -tall + 0.05:
                for s in (-1, 1):
                    x0, x1 = sorted((s * 0.0110, s * 0.0220))
                    p.box((x0, -w, h1 - 0.015), (x1, w, h1 + 0.015), "wood_raw", tone())
                    if tall > 0.9:  # a bolt through every post
                        with at(p, (0, 0, 0), 90):
                            enline.rivets(p, [(y_, h1) for y_ in (-lean(h1), -0.019, 0.019, lean(h1))], -s * 0.0220, -s, IRON, "metal", 0.0050)
                crumbs(p, w, h1 + 0.015, rng)
            if h0 - h1 > 0.16:
                for s in (-1, 1):  # a cross, one board in front, one behind
                    a, b = np.array((s * 0.0165, -s * lean(h0) * 0.95, h0 - 0.016)), np.array((s * 0.0165, s * lean(h1) * 0.95, h1 + 0.016))
                    o = np.array((0, 0, 0.0130))
                    t = np.array((s * 0.0052, 0, 0))
                    v = np.array([a - o - t, b - o - t, b + o - t, a + o - t, a - o + t, b - o + t, b + o + t, a + o + t])
                    p.add(v, [f if s * s > 0 and ((b - a)[1] > 0) else f[::-1] for f in ((0, 3, 2, 1), (4, 5, 6, 7), (3, 7, 6, 2), (0, 1, 5, 4))], "wood_raw", tone())
                    p.add(v, [f[::-1] if (b - a)[1] > 0 else f for f in ((3, 7, 6, 2), (0, 1, 5, 4))], "wood_raw", tone())


def engineer_trestle() -> Asset:
    """Out of the wall at two metres seventy and down, thirteen centimetres in each metre, a toothed bar between the rails; cedar, bolted; the plank beside the track has its snow yet."""
    a = Asset("engineer_trestle")
    ox, oy = -1.6, 11.8
    o = np.array((ox, oy, height(ox, oy)))
    q = outside()
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q[:, :2], axis=0).T))]
    low = next(i for i in range(len(q)) if q[i, 2] - height(*q[i, :2]) < 0.36)
    p = a.near
    p.push(tuple(-o))
    fine = even(q[: low + 1], 0.062)
    beam = even(q[: low + 1], 0.22)
    track(p, beam, below=True)
    enline.ribbon(p, beam, -0.0016, 0.0016, -enline.RAIL, 0.0002, "metal", srgb("#5a5046", "metal"), "t")
    ends(p, fine, 0.062, 0.070, 0.0095, 0.005, below=True, seed=1, white=0.35)
    under = -enline.RAIL - 0.005
    for k in (-1, 1):  # stringers under the rails, a plank outside them with the night's snow on it
        y0, y1 = sorted((k * 0.008, k * 0.020))
        enline.ribbon(p, beam, y0, y1, under - 0.030, under, "wood_raw", dim(CEDAR, 1.0 + 0.12 * k), "blr")
    enline.ribbon(p, beam, -0.060, -0.030, under, under + 0.004, "wood_raw", CEDAR, "tblr")
    rng = np.random.default_rng(7)
    e = enline.sideways(beam)
    v = []
    for u, z in ((-0.0595, 0.004), (-0.0560, 0.0095), (-0.0335, 0.0100), (-0.0305, 0.004)):
        v.append(beam + e * u + np.outer(under + z + rng.uniform(-0.0004, 0.0004, len(beam)) * (z > 0.005), (0, 0, 1.0)))
    m = len(beam)
    p.add(np.vstack(v), [(j * m + i, (j + 1) * m + i, (j + 1) * m + i + 1, j * m + i + 1) for j in range(3) for i in range(m - 1)], "snow", SNOW, smooth=True)
    # Someone small has gone up it, on the plank
    steps(p, beam[int(m * 0.45) :][::-1], 0.0448, under + 0.0104, 3)
    # Frames: far apart while one can walk under, closer where nobody will
    t, k = 1.02, 0
    while t < s[low] - 0.1:
        c = np.array([np.interp(t, s, q[:, j]) for j in range(3)])
        c1 = np.array([np.interp(t + 0.02, s, q[:, j]) for j in range(3)])
        tall = float(c[2] + under - 0.030 - height(c[0], c[1]))
        bent(p, c[0], c[1], float(c[2] + under - 0.030), math.degrees(math.atan2(c1[1] - c[1], c1[0] - c[0])), tall, 30 + k)
        if tall > 1.92:  # a post is all that stops one here
            a.solid_circle((float(c[0]), float(c[1])), 0.13)
        t += 1.28 if tall > 1.92 else 0.62 if tall > 0.9 else 0.5
        k += 1
    solid(a, q, s, 1.90, 0.46)
    # Under the beam between the second frame and the third a works lamp, so that whoever goes under it sees the legs
    c = np.array([np.interp(2.94, s, q[:, j]) for j in range(3)])
    with at(p, (float(c[0]), float(c[1]), float(c[2]) + under - 0.030)):
        p.tube([(0, 0, 0), (0, 0, -0.10)], 0.0055, "metal", 8, IRON, caps=False)
        shade = [(0.112, -0.178), (0.110, -0.170), (0.066, -0.130), (0.026, -0.110), (0.024, -0.090), (0.0060, -0.086)]
        p.lathe(shade, "enamel", 26, tint=srgb("#2c5140", "enamel"))
        p.lathe([(0.109, -0.177), (0.063, -0.133), (0.022, -0.114)][::-1], "lit", 26, tint=np.repeat([(1.0, 0.70, 0.38, 0.30), (1.0, 0.64, 0.30, 0.20), (1.0, 0.60, 0.26, 0.10)], 27, 0))  # type: ignore[arg-type]
        ball(p, (0, 0, -0.150), 0.024, "lit", (1.0, 0.74, 0.44, 0.9), 14, 8)
        p.lathe([(0.090, -0.150), (0.060, -0.118), (0.024, -0.098)], "snow", 18, tint=SNOW)
        a.lamp("porch", (0, 0, -0.186), 0.20, (1.0, 0.52, 0.19), 0.04)
    # Where it leaves the wall: a frame of its own boards, a lid against the weather, dark behind
    x, w, z0, z1 = q[0, 0], 0.085, FLOOR + 2.19, FLOOR + 2.375
    y = enline.OUT
    p.poly([(x + w, y + 0.004, z0), (x - w, y + 0.004, z0), (x - w, y + 0.004, z1), (x + w, y + 0.004, z1)], "rubber", (0.12, 0.10, 0.09, 0))
    white = srgb("#d8d4c8", "trim")
    for x0, x1, a0, a1 in ((x - w - 0.03, x - w, z0 - 0.03, z1 + 0.03), (x + w, x + w + 0.03, z0 - 0.03, z1 + 0.03), (x - w, x + w, z1, z1 + 0.03), (x - w, x + w, z0 - 0.03, z0)):
        p.box((x0, y - 0.01, a0), (x1, y + 0.024, a1), "trim", white, skip="f")
    with at(p, (x, y + 0.012, z1 + 0.032), pitch=-52):  # the lid, held up on a hook
        p.bevel_box((-w - 0.026, 0, 0), (w + 0.026, 0.012, 0.215), 0.003, "trim", srgb("#3a5a48", "trim"))
        p.box((-w - 0.02, 0.012, 0.0), (w + 0.02, 0.034, 0.205), "snow", SNOW, skip="f")
    for r in (-1, 1):  # two stays down to the wall
        p.tube([(x + r * 0.05, y + 0.30, FLOOR + 2.24 + under - 0.030), (x + r * 0.05, y + 0.005, FLOOR + 1.86)], 0.008, "wood_raw", 6, CEDAR, caps=False)
    p.pop()
    a.far_from_near(0.22)
    return a


def solid(a: Asset, q: np.ndarray, s: np.ndarray, high: float, low: float) -> None:
    """A fence along the line where it is too low to walk under and too high to step over."""
    t = np.arange(0, s[-1], 0.55)
    c = np.stack([np.interp(t, s, q[:, j]) for j in range(3)], -1)
    over = [float(v[2]) - height(v[0], v[1]) for v in c]
    for i in range(len(c) - 1):
        if low < min(over[i], over[i + 1]) and max(over[i], over[i + 1]) < high + 0.06:
            d = (c[i + 1] - c[i])[:2]
            n = np.array((-d[1], d[0])) / np.hypot(*d) * 0.06
            a.solid_poly([tuple(c[i, :2] - n), tuple(c[i + 1, :2] - n), tuple(c[i + 1, :2] + n), tuple(c[i, :2] + n)], max(over[i], over[i + 1]))


def engineer_loop() -> Asset:
    """The loop he keeps clear, its stones dark and wet, the snow thrown up on both sides; a small plough with its lamp on, stopped where the line goes on to the wood; his lantern on a crook, a crate, a whisk."""
    a = Asset("engineer_loop")
    ox, oy = 3.2, 14.4
    o = np.array((ox, oy, height(ox, oy)))
    p = a.near
    p.push(tuple(-o))
    q = outside()
    low = next(i for i in range(len(q)) if q[i, 2] - height(*q[i, :2]) < 0.36)
    stem, loop = even(q[low - 1 :], 0.15), even(enline.with_height("loop") + (0, 0, FLOOR), 0.15)
    for r, w in ((stem, 1), (loop, 2)):
        track(p, r)
        ends(p, even(r, 0.06), 0.06, wide=0.0085, seed=w)
    enline.ribbon(p, stem, -0.0016, 0.0016, -enline.RAIL, 0.0002, "metal", srgb("#5a5046", "metal"))
    # The beds; on the inner side of the turnout, and where the line to the wood leaves, they give way to one another
    side = spur()
    bank(p, stem[: len(stem) - 3], (-1, 1), 11)
    k = int(np.argmin(np.hypot(*(loop[:, :2] - (1.5, 16.4)).T)))
    bank(p, loop[k:-12], (-1, 1), 13)
    lumps(p, loop[k:-12], (-1, 1), 0.85, 41), lumps(p, stem, (-1, 1), 0.85, 42)
    enline.fork(p, (enline.LOOP_X, 16.4, float(loop[0, 2])), 0)
    # On to the wood
    way = even(side, 0.10)
    cut = 13
    track(p, way[: cut + 3]), ends(p, even(way[: cut + 3], 0.05), 0.05, seed=5)
    bank(p, way[8 : cut + 2], (1, -1), 15, reach=0.34)
    pad(p, np.vstack([stem, loop, way[: cut + 1]]), (stem[-8:], loop[: k + 9], loop[-20:], way[:13]))
    ridge(p, way[cut:], 17)
    plough(p, a, way, cut)
    steps(p, way[cut + 4 : -8][::-1], -0.034, 0.0172, 5)  # from the platform to the plough
    platform(p, a, way)
    # Where the line leaves for the wood stands the dwarf from the foot of the stairs once more, and this one says that the way is clear
    x, y = -0.12, 17.02
    with at(p, (x, y, height(x, y) + 0.05), 14):
        enstairs.dwarf(a, 0, 0, clear=True, room="")
        p.lathe([(0.060, 0.4), (0.052, 0.424), (0.030, 0.438), (0.0004, 0.443)], "snow", 14, (0, 0.012, 0), SNOW)
    lantern(p, a, 0.35, 12.75)
    crate(p, a, 0.72, 13.35)
    p.pop()
    a.far_from_near(0.2)
    return a


def pad(p: Mesh, line: np.ndarray, parts: Sequence[np.ndarray]) -> None:
    """Where three tracks run together he has cleared a whole field: trodden flat up to the sleepers, thrown up round its edge."""
    x0, y0, x1, y1, cell = -1.7, 14.7, 2.3, 17.7, 0.125
    nu, nv = round((x1 - x0) / cell), round((y1 - y0) / cell)
    rng = np.random.default_rng(23)
    bumps = rng.normal(0, 1, (nv + 3, nu + 3))
    bumps = (bumps[1:-1, 1:-1] * 2 + bumps[:-2, 1:-1] + bumps[2:, 1:-1] + bumps[1:-1, :-2] + bumps[1:-1, 2:]).ravel() / 4

    def fn(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        x, y = x0 + (x1 - x0) * u, y0 + (y1 - y0) * v
        far = np.hypot(x[:, None] - line[None, :, 0], y[:, None] - line[None, :, 1])
        near, d = line[far.argmin(1), 2], far.min(1)
        ground = np.array([height(a, b) for a, b in zip(x, y, strict=True)]) - 0.03
        flat, lip = near - 0.0125, near + 0.018 + 0.016 * bumps
        t = np.clip((d - 0.075) / 0.10, 0, 1)
        z = flat * (1 - t) + lip * t + 0.002 * bumps * (1 - t) * (d > 0.05)
        w = np.clip((d - 0.20) / 0.28, 0, 1)
        w = np.maximum(w * w * (3 - 2 * w), np.clip(1 - np.minimum.reduce([x - x0, x1 - x, y - y0, y1 - y]) / 0.12, 0, 1))
        return np.c_[x, y, z * (1 - w) + (ground - 0.02) * w]
    p.grid(fn, nu, nv, "snow", SNOW)
    top = -enline.RAIL - 0.0042
    for q in parts:  # and between the rails the stones are bare here too
        enline.ribbon(p, q, -0.034, 0.034, top - 0.001, top, "concrete", GRIT, "t")


def ridge(p: Mesh, q: np.ndarray, seed: int) -> None:
    """The line under its snow: a long soft back, two faint lines on it where the rails are, tops of telegraph poles to one side."""
    rng = np.random.default_rng(seed)
    e, n = enline.sideways(q), len(q)
    rows = []
    for u, z in ((-0.60, None), (-0.55, "foot"), (-0.40, -0.105), (-0.17, -0.030), (-0.075, 0.008), (-0.026, 0.0165), (-0.0125, 0.0205), (0.0, 0.0165), (0.0125, 0.0205), (0.026, 0.0165), (0.075, 0.008), (0.17, -0.030), (0.40, -0.105), (0.55, "foot"), (0.60, None)):
        c = q + e * u
        if isinstance(z, str):
            c[:, 2] = [height(a, b) + 0.025 for a, b in c[:, :2]]
            c[-4:, 2] -= (0.01, 0.04, 0.09, 0.12)
            rows.append(c)
            continue
        c[:, 2] = q[:, 2] + z + (rng.normal(0, 0.004, n) if abs(u) > 0.05 else 0) if z is not None else [height(a, b) - 0.05 for a, b in c[:, :2]]
        c[-4:, 2] += (np.array([height(a, b) - 0.05 for a, b in c[-4:, :2]]) - c[-4:, 2]) * (0.12, 0.45, 0.85, 1.0)
        if abs(u) > 0.05:
            c[:3, 2] += (np.array([height(a, b) - 0.05 for a, b in c[:3, :2]]) - c[:3, 2]) * (1.0, 0.7, 0.25)
        rows.append(c)
    p.add(np.vstack(rows), [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(len(rows) - 1) for i in range(n - 1)], "snow", SNOW, smooth=True)
    for i in range(5, n - 12, 6):
        c = q[i] + e[i] * 0.062
        with at(p, tuple(c), math.degrees(math.atan2(e[i, 1], e[i, 0])), roll=float(rng.normal(0, 4))):
            p.tube([(0, 0, -0.03), (0, 0, 0.098)], [0.0024, 0.0017], "wood_raw", 6, srgb("#4a3626", "wood_raw"))
            for h in (0.084, 0.072):
                p.box((-0.015, -0.0012, h), (0.015, 0.0012, h + 0.0024), "wood_raw", srgb("#4a3626", "wood_raw"))
                p.box((-0.014, -0.0014, h + 0.0024), (0.014, 0.0014, h + 0.0060), "snow", SNOW, skip="b")


def plough(p: Mesh, a: Asset, way: np.ndarray, cut: int) -> None:
    """A black box on eight wheels, a red wedge before it, a lamp on its roof: it has pushed a drift as high as itself and stands."""
    c = way[cut - 1]
    d = way[cut] - way[cut - 1]
    with at(p, tuple(c), math.degrees(math.atan2(d[1], d[0]))):  # its nose toward x
        black = srgb("#1f2022", "paint")
        encars.truck(p, -0.028), encars.truck(p, 0.022)
        p.box((-0.055, -0.020, 0.0125), (0.045, 0.020, 0.0165), "metal", black)
        p.box((-0.052, -0.019, 0.0165), (0.030, 0.019, 0.0480), "paint", black, skip="b")
        for s in (-1, 1):
            for x in (-0.040, -0.018, 0.006):
                y = s * 0.0193
                p.poly([(x, y, 0.031), (x + 0.012, y, 0.031), (x + 0.012, y, 0.042), (x, y, 0.042)][:: 1 if s < 0 else -1], "lit", glow("#ff9a40", 0.7))
        u = np.linspace(-1, 1, 11)
        arch = np.c_[u * 0.0215, 0.0480 + 0.0052 * (1 - np.abs(u) ** 2.2)]
        v = np.vstack([np.c_[np.full(11, x), arch] for x in (-0.056, 0.034)])
        p.add(v, [(i, i + 1, 12 + i, 11 + i)[::-1] for i in range(10)], "snow", SNOW, smooth=True)
        for x, t in ((-0.052, -1), (0.030, 1)):
            p.poly([(x, *r) for r in arch][::-t], "paint", black)
        red = srgb("#8a2a20", "paint")  # the blade: two hollow cheeks that meet in an edge
        for s in (-1, 1):
            g = np.linspace(0, 1, 6)
            edge = np.c_[0.082 - 0.030 * g**1.6, 0 * g, 0.0035 + 0.040 * g]
            back = np.c_[0.034 + 0.006 * g, np.full(6, s * 0.027), 0.0035 + 0.044 * g]
            mid = (edge + back) / 2 + np.c_[-0.004 * np.sin(math.pi * g), -s * 0.004 * np.ones(6), 0 * g]
            w = np.vstack([edge, mid, back])
            f = [(j * 6 + i, (j + 1) * 6 + i, (j + 1) * 6 + i + 1, j * 6 + i + 1)[::s] for j in range(2) for i in range(5)]
            p.add(w, f, "paint", red, smooth=True)
            p.add(w - (0.001, 0, 0), [r[::-1] for r in f], "paint", dim(red, 0.5), smooth=True)
        with at(p, (0.020, 0, 0.0530)):
            encars.along(p, 0.0, 0.0050, [(0.0003, 0.0), (0.0042, 0.0004), (0.0044, 0.0075), (0.0048, 0.0085)], "metal", black, 14)
            encars.along(p, 0.0, 0.0050, [(0.0043, 0.0080), (0.0022, 0.0092), (0.0002, 0.0095)], "lit", glow("#ffd48a", 7.5), 14)
        a.lamp("figure", (0.10, 0, 0.085), 0.010, (1.0, 0.62, 0.25), 0.008)
        rng = np.random.default_rng(3)  # what it pushed
        for i in range(14):
            r = float(rng.uniform(0.009, 0.022))
            x, y = 0.070 + abs(float(rng.normal(0, 0.028))), float(rng.normal(0, 0.030))
            ball(p, (x + 0.012 * (abs(y) < 0.012), y, max(0.004, 0.030 - abs(y) * 0.6 - (x - 0.07) * 0.25)), r, "snow", SNOW, 7, 4)


def platform(p: Mesh, a: Asset, way: np.ndarray) -> None:
    """At the line's end, a hand long: planks, a shelter with a bench in it, a lamp that burns, a signal at green; somebody has set a case down there, and gone. The snow on it has been trodden."""
    c, d = way[-9], way[-6] - way[-9]
    with at(p, tuple(c), math.degrees(math.atan2(d[1], d[0]))):  # the line runs along x, the platform lies to its right
        wood = srgb("#7a6550", "wood_raw")
        p.box((-0.12, -0.105, -0.12), (0.13, -0.030, 0.010), "wood_raw", dim(wood, 0.6), skip="b")
        for i in range(5):  # its boards lie along the line, the front one proud
            p.box((-0.124, -0.1060 + 0.0156 * i, 0.010), (0.134, -0.0916 + 0.0156 * i, 0.0145), "wood_raw", dim(wood, 0.9 + 0.12 * (i % 3)), skip="b")
        p.box((-0.121, -0.104, 0.0145), (0.131, -0.0335, 0.018), "snow", SNOW, skip="b")
        with at(p, (0.045, -0.088, 0.018)):  # the shelter
            green = srgb("#2f5a44", "paint")
            p.box((-0.034, -0.016, 0), (0.034, -0.0145, 0.044), "paint", green)
            for s in (-1, 1):
                x0, x1 = sorted((s * 0.034, s * 0.0325))
                p.box((x0, -0.016, 0), (x1, 0.012, 0.042), "paint", green)
            p.add(np.array([(-0.040, -0.021, 0.041), (0.040, -0.021, 0.041), (0.040, 0.020, 0.047), (-0.040, 0.020, 0.047), (-0.040, -0.021, 0.050), (0.040, -0.021, 0.050), (0.040, 0.020, 0.056), (-0.040, 0.020, 0.056)]),
                  [(4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (3, 2, 1, 0)], "snow", SNOW)
            p.box((-0.026, -0.0145, 0.0065), (0.026, -0.0075, 0.0078), "wood_raw", wood)
            for x in (-0.022, 0.022):
                p.box((x - 0.001, -0.0140, 0), (x + 0.001, -0.008, 0.0065), "wood_raw", wood, skip="tb")
        p.tube([(-0.055, -0.072, 0.016), (-0.055, -0.072, 0.062), (-0.055, -0.066, 0.069), (-0.055, -0.058, 0.068)], 0.0011, "metal", 6, IRON)  # its lamp
        p.lathe([(0.0062, 0.0625), (0.0026, 0.0675), (0.0004, 0.0685)], "enamel", 12, (-0.055, -0.0565, 0), srgb("#2c5140", "enamel"))
        ball(p, (-0.055, -0.0565, 0.0622), 0.0026, "lit", glow("#ffc070", 7), 8, 5)
        a.lamp("figure", (-0.055, -0.0565, 0.055), 0.0050, (1.0, 0.42, 0.10), 0.006)
        p.tube([(0.112, 0.036, -0.03), (0.112, 0.036, 0.074)], 0.0015, "metal", 6, srgb("#8e9294", "metal"))  # and the green one
        with at(p, (0.112, 0.036, 0.068), -90):
            p.box((-0.0052, -0.0060, -0.010), (0.0052, 0.0, 0.010), "metal", IRON)
            ball(p, (0, -0.0066, -0.0042), 0.0024, "lit", glow("#35ff70", 7), 8, 5)
        a.lamp("figure", (0.098, 0.036, 0.064), 0.0009, (0.10, 1.0, 0.30), 0.005)
        with at(p, (0.026, -0.058, 0.0182), 9):  # the mark of a case that was set down, and taken up again (it stands in the passage when one comes home: tools/engineer/endeeds.py)
            p.poly([(-0.0070, -0.0025, 0), (0.0070, -0.0025, 0), (0.0070, 0.0025, 0), (-0.0070, 0.0025, 0)], "snow", (0.22, 0.27, 0.36, 0))
        # From the bench to the edge, and along the ridge toward the house
        s = np.array([(0.052, -0.066, 0), (0.030, -0.052, 0), (-0.02, -0.044, 0), (-0.118, -0.0385, 0)])
        steps(p, s, 0.0, 0.0183, 8)


def lantern(p: Mesh, a: Asset, x: float, y: float) -> None:
    """A shepherd's crook in the snow, and on it a trackman's lantern, burning: by it one finds the loop from the back door."""
    z = height(x, y)
    with at(p, (x, y, z), 28):
        q = things_bend([(0, 0, -0.3), (0.004, 0, 0.6), (0, 0, 1.12), (0.02, 0, 1.26), (0.085, 0, 1.30), (0.145, 0, 1.25), (0.150, 0, 1.19), (0.165, 0, 1.175), (0.178, 0, 1.19)])
        p.tube(q, 0.0055, "metal", 8, IRON)
        a.solid_circle((0.03, 0), 0.05, 1.35)
        with at(p, (0.158, 0, 0.865), 12):
            t = np.linspace(-0.1, math.pi + 0.1, 15)
            p.tube(np.c_[0.070 * np.cos(t), 0 * t, 0.190 + 0.122 * np.sin(t)], 0.0022, "metal", 6, IRON, caps=False)
            tin = srgb("#5a5e5a", "metal")
            p.lathe([(0.0004, 0.0), (0.055, 0), (0.060, 0.004), (0.060, 0.035), (0.045, 0.045)], "metal", 24, tint=tin)
            p.lathe([(0.042, 0.044), (0.047, 0.070), (0.047, 0.100), (0.040, 0.125)], "lit", 24, tint=np.repeat([(1.0, 0.44, 0.12, 0.05), (1.0, 0.54, 0.18, 0.11), (1.0, 0.50, 0.16, 0.08), (1.0, 0.38, 0.09, 0.035)], 25, 0))  # type: ignore[arg-type]
            p.lathe([(0.041, 0.124), (0.050, 0.128), (0.050, 0.140), (0.030, 0.160), (0.028, 0.172), (0.0004, 0.178)], "metal", 24, tint=tin)
            p.lathe([(0.050, 0.1405), (0.046, 0.152), (0.030, 0.170), (0.0004, 0.186)], "snow", 14, tint=SNOW)
            for i in range(5):
                g = i * 2 * math.pi / 5 + 0.3
                p.tube([(0.058 * math.cos(g), 0.058 * math.sin(g), 0.036), (0.058 * math.cos(g), 0.058 * math.sin(g), 0.085), (0.049 * math.cos(g), 0.049 * math.sin(g), 0.134)], 0.0018, "metal", 5, tin, caps=False)
            g = np.linspace(0, 2 * math.pi, 25)
            p.tube(np.c_[0.0585 * np.cos(g), 0.0585 * np.sin(g), np.full(25, 0.085)], 0.0018, "metal", 5, tin, caps=False)
            a.lamp("porch", (0, 0, 0.085), 0.42, (1.0, 0.50, 0.16), 0.03)


def things_bend(q: Sequence[Sequence[float]]) -> np.ndarray:
    return importlib.import_module("forms").bend(q, 4) if "forms" in sys.modules else np.asarray(q, float)


def crate(p: Mesh, a: Asset, x: float, y: float) -> None:
    """What he sat on: an apple crate on its side, a flask with its cup off, a whisk stuck in the snow, one glove."""
    with at(p, (x, y, height(x, y) - 0.02), -24):
        pine = lambda k: dim(srgb("#a88a5c", "wood_raw"), k)
        for i in range(4):  # slats above, with gaps
            y0 = -0.150 + 0.077 * i
            p.box((-0.24, y0, 0.292), (0.24, y0 + 0.068, 0.302), "wood_raw", pine(0.9 + 0.08 * (i % 3)))
        for i in range(3):
            for s in (-1, 1):
                y0, y1 = sorted((s * 0.150, s * 0.160))
                p.box((-0.24, y0, 0.012 + 0.092 * i), (0.24, y1, 0.092 + 0.092 * i), "wood_raw", pine(1.05 - 0.07 * ((i + s) % 3)))
        for s in (-1, 1):
            x0, x1 = sorted((s * 0.24, s * 0.222))
            p.box((x0, -0.150, 0), (x1, 0.150, 0.292), "wood_raw", pine(0.85), skip="b")
        p.grid(lambda u, v: np.c_[-0.24 + 0.17 * u, -0.150 + 0.30 * v, 0.3025 + 0.022 * np.sin(math.pi * u) ** 0.6 * np.sin(math.pi * v) ** 0.5], 6, 8, "snow", SNOW)  # brushed off where he sat
        a.solid_box(-0.24, -0.16, 0.24, 0.16, 0.44)
        green = srgb("#2f4f42", "enamel")
        with at(p, (0.15, 0.07, 0.302)):
            p.lathe([(0.0, 0.0), (0.040, 0.0), (0.043, 0.004), (0.043, 0.205), (0.038, 0.222), (0.027, 0.232)], "enamel", 26, tint=green)
            p.lathe([(0.0265, 0.230), (0.0265, 0.250), (0.024, 0.254), (0.0, 0.255)], "plastic", 20, tint=srgb("#a8957a", "plastic"))
        with at(p, (0.06, 0.08, 0.302)):
            p.lathe([(0.0, 0.003), (0.030, 0.0), (0.033, 0.003), (0.037, 0.050), (0.038, 0.052), (0.035, 0.051), (0.031, 0.012), (0.0, 0.010)], "metal", 24, tint=srgb("#a8aaa8", "metal"))
            p.lathe([(0.0342, 0.040), (0.0, 0.040)], "glaze", 20, tint=srgb("#2a1a10", "glaze"))
    with at(p, (x - 0.42, y + 0.20, height(x - 0.42, y + 0.20)), 40, roll=11):  # the whisk, handle down
        straw = srgb("#b8924e", "wood_raw")
        p.tube([(0, 0, -0.10), (0, 0, 0.09)], [0.013, 0.012], "wood_raw", 10, dim(straw, 0.8))
        rows = [np.array([(w * math.cos(g) * 1.0, t * math.sin(g), z) for g in np.arange(17) * math.pi / 8]) for w, t, z in ((0.014, 0.013, 0.085), (0.030, 0.015, 0.125), (0.052, 0.018, 0.20), (0.066, 0.020, 0.285))]
        v = np.vstack(rows)
        p.add(v, [(j * 17 + i, j * 17 + i + 1, (j + 1) * 17 + i + 1, (j + 1) * 17 + i) for j in range(3) for i in range(16)], "wood_raw", straw, smooth=True)
        p.poly(rows[-1][:16], "wood_raw", dim(straw, 1.15))
        for z, w, t in ((0.130, 0.033, 0.0165), (0.155, 0.041, 0.0175)):
            g = np.linspace(0, 2 * math.pi, 17)
            p.tube(np.c_[w * np.cos(g), t * np.sin(g), np.full(17, z)], 0.0016, "cloth_plain", 5, srgb("#a83a2c", "cloth_plain"), caps=False)


SPOTS = {"engineer_trestle": (-1.6, 11.8), "engineer_loop": (3.2, 14.4)}
"""Where they are set down (tools/backs/engineer.json has the same, z the other way round)."""
ASSETS = [engineer_trestle, engineer_loop]
