"""Behind the house of the girl who films: the ninth sheet over her desk is white, and this is it. Her snowman has come up his ladder and stands on the moon, on two legs, and looks at the Earth.
What these five yards share is here as well: `land` and `over`, how high the snow lies at a place behind a house, so that what is long follows it.

An asset stands level on the ground of its own origin. Kit axes: x as in the lot, y away from the street, so that somebody who looks out of the kitchen looks toward +y.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from functools import cache

from boots import boot
from card import carton
from drape import fall
from kit import ROOT, Mesh, Tint
from lying import stamp
from shape import Array, Asset, Fine, Sculpt, Vec, both, clay, lay, np, plain
from snowmen import STICK, carrot, on_skin, packed, patted, rolled
from things import ridge, wire
from yards import sheet

LINE = 2.18
"""Height of the washing line's cross arms."""


# --- Shared
@cache
def ground(house: str) -> tuple[dict, Array]:
    plan = json.loads((ROOT / "plan/plan.json").read_text())
    return next(o for o in plan["lots"] if o["name"] == house), np.load(ROOT / "plan/ground.npy")


def land(house: str, x: float | Array, z: float | Array) -> Array:
    """How high the snow lies over the lot's level, at a place in the lot's own metres."""
    lot, g = ground(house)
    c, s = math.cos(lot["yaw"]), math.sin(lot["yaw"])
    x, z = np.asarray(x, float), np.asarray(z, float)
    u, v = (lot["x"] + x * c + z * s + 160) % 320 * 4 - 0.5, (lot["z"] - x * s + z * c + 144) % 288 * 4 - 0.5
    i, j = np.floor(v).astype(int), np.floor(u).astype(int)
    a, b = v - i, u - j
    at = lambda p, q: g[p % g.shape[0], q % g.shape[1]]
    return (at(i, j) * (1 - b) + at(i, j + 1) * b) * (1 - a) + (at(i + 1, j) * (1 - b) + at(i + 1, j + 1) * b) * a - lot["y"]


def over(house: str, x0: float, z0: float, yaw: float = 0.0) -> Callable[[Array, Array], Array]:
    """The same for an asset that stands at x0, z0 of its lot: fn(x, y) in its own axes, 0 at its origin."""
    c, s, own = math.cos(yaw), math.sin(yaw), float(land(house, x0, z0))
    return lambda x, y: land(house, x0 + np.asarray(x) * c - np.asarray(y) * s, z0 - np.asarray(x) * s - np.asarray(y) * c) - own


def rim(m: Fine, at: Sequence[float], r: float, tall: float, wide: float, far: bool, seed: int = 0, n: int = 0, low: Callable[[Array, Array], Array] | None = None, gap: Sequence[tuple[float, float]] = ()) -> None:
    """Snow heaped in a ring: steep within, running out under the lawn's own snow without, never twice as high. gap: angle and half width (radians) where somebody has stepped over it."""
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 6.28, 6)
    n = max(n, 12) if far else max(n, 24 if r < 0.12 else 34, round(r * 46))  # on the page fewer than that shows as corners
    a = np.arange(n + 1) / n * 2 * np.pi
    lump = 1 + 0.16 * np.sin(2 * a + ph[0]) + 0.10 * np.sin(5 * a + ph[1]) + (0 if far else 1) * (0.09 * np.sin(11 * a + ph[2]) + 0.05 * np.sin(23 * a + ph[3]))
    for t, w in gap:
        d = np.abs((a - t + np.pi) % (2 * np.pi) - np.pi)
        lump = lump * (1 - 0.75 * np.clip(1.4 - d / w, 0, 1))
    way = 1 + 0.03 * np.sin(3 * a + ph[4]) + 0.02 * np.sin(7 * a + ph[5])
    rows = [(-0.62, -0.05), (-0.30, 0.42), (0.0, 1.0), (0.45, 0.45), (1.0, -0.06)] if far else [(-0.62, -0.06), (-0.42, 0.28), (-0.2, 0.8), (0.0, 1.0), (0.2, 0.87), (0.55, 0.32), (1.05, -0.07)]
    v = []
    for k, (d, h) in enumerate(rows):
        q = (r + d * wide * (1 + 0.1 * np.sin(4 * a + k))) * way
        x, y = at[0] + q * np.cos(a), at[1] + q * np.sin(a)
        z = (h * tall * lump if h > 0 else np.full(n + 1, h)) + (low(x, y) if low is not None else 0)
        v.append(np.stack([x, y, z], -1))
    p, k = np.vstack(v), n + 1
    m.add(p, [(i * k + j, (i + 1) * k + j, (i + 1) * k + j + 1, i * k + j + 1) for i in range(len(rows) - 1) for j in range(n)], "snow", uv=p[:, :2] + 0.3 * p[:, 2:], smooth=True)


def crumbs(m: Fine, spots: Array, sizes: Array, seed: int = 0) -> None:
    """Lumps of snow, each of twelve faces: what was thrown out of a hole, or fell off a boot."""
    rng = np.random.default_rng(seed)
    base = np.array([(1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0), (0, 0, 1), (0.7, 0.7, 0.55), (-0.7, 0.7, 0.5), (-0.7, -0.7, 0.55), (0.7, -0.7, 0.5)], float)
    faces = [(0, 5, 4), (5, 1, 4), (1, 6, 4), (6, 2, 4), (2, 7, 4), (7, 3, 4), (3, 8, 4), (8, 0, 4), (0, 1, 5), (1, 2, 6), (2, 3, 7), (3, 0, 8)]
    for at, s in zip(spots, sizes):
        t = rng.uniform(0, 6.28)
        c, q = math.cos(t), math.sin(t)
        v = base * rng.uniform(0.7, 1.15, (9, 1)) * s
        v = np.stack([v[:, 0] * c - v[:, 1] * q, v[:, 0] * q + v[:, 1] * c, v[:, 2] * 0.9], -1) + at
        m.add(v, faces, "snow", smooth=True)


def clods(m: Fine, at: Sequence[float], r: float, tall: float, wide: float, many: int, low: Callable[[Array, Array], Array], seed: int = 0, size: tuple[float, float] = (0.02, 0.055)) -> None:
    """What a spade or two hands threw there: lumps lying half in one another on the crest of a `rim`, the largest highest."""
    rng = np.random.default_rng(seed)
    t, d = rng.uniform(0, 6.28, many), np.clip(rng.normal(0.12, 0.26, many), -0.35, 0.95)
    s = rng.uniform(*size, many) * (1.15 - 0.6 * np.abs(d))
    x, y = at[0] + (r + d * wide) * np.cos(t), at[1] + (r + d * wide) * np.sin(t)
    h = np.interp(d, (-0.62, -0.42, -0.2, 0.0, 0.2, 0.55, 1.05), (-0.06, 0.28, 0.8, 1.0, 0.87, 0.32, 0.0)) * tall
    crumbs(m, np.stack([x, y, low(x, y) + h * 0.94 - 0.10 * s], -1), s, seed + 1)


def star(m: Mesh, r: float, mat: str, tint: Tint, thick: float = 0.0, both_: bool = True, dent: float = 0.38) -> None:
    """Cut with scissors, middle at the origin, facing -y, pressed along its points so that each half throws another light."""
    q = [(r * (1 if k % 2 == 0 else dent) * math.sin(k * math.pi / 5), r * (1 if k % 2 == 0 else dent) * math.cos(k * math.pi / 5)) for k in range(10)]
    deep = 0.12 * r
    for s in (-1, 1) if both_ else (-1,):
        v = np.array([(0, s * (deep if s < 0 else -deep) + (thick if s > 0 else 0), 0), *((x, thick if s > 0 else 0, z) for x, z in q)])
        for k in range(10):
            f = (0, 1 + k, 1 + (k + 1) % 10)
            m.add(v, [f if s > 0 else f[::-1]], mat, tuple(c * (1.12 if k % 2 else 0.86) for c in tint[:3]) + (0.0,))


def lead(m: Mesh, points: Sequence[Sequence[float]], low: Callable[[Array, Array], Array], far: bool, color: str = "#c25a1c", r: float = 0.0045, wander: float = 0.05, seed: int = 0) -> None:
    """A lead put out this afternoon: over the snow, here and there a hand's breadth of it under what has come down since. points: x, y."""
    p = clay.smooth([(*q, 0.0) for q in points], (len(points) - 1) * (4 if far else 9) + 1)
    s = np.linspace(0, 1, len(p)) * (len(points) - 1)
    ph = np.random.default_rng(seed).uniform(0, 6.28, 3)
    p[1:-1, 0] += wander * np.sin(s[1:-1] * 2.3 + ph[0])
    p[:, 2] = low(p[:, 0], p[:, 1]) + r + 0.004 - 0.02 * np.clip(np.sin(s * 3.1 + ph[1]) - 0.72, 0, 1)
    m.tube(p, r if not far else r * 1.6, "rubber", 3 if far else 5, plain(color, "rubber"), caps=False)


def cane(m: Mesh, a: Vec, b: Vec, r: float, far: bool, tint: str = "#b49a62") -> None:
    """Bamboo, a knot every hand's breadth."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = 1 if far else max(2, round(float(np.linalg.norm(b - a)) / 0.19))
    p, w = [a], [r]
    for k in range(1, n):
        q = a + (b - a) * k / n
        for d, e in ((-0.006, 1.0), (0.0, 1.22), (0.006, 0.98)):
            p.append(q + (b - a) / np.linalg.norm(b - a) * d)
            w.append(r * e)
    m.tube([*p, b], [*w, r * 0.92], "paint", 4 if far else 8, plain(tint, "paint"), caps=not far)


# --- The sky
SHEETS = ((-2.52, 0.06, 2), (0.02, 2.62, 0))
"""From and to along the line, and the first of six pegs that still holds."""
EARTH = (1.30, -0.6, 1.60)
"""Its middle; the line it hangs on runs at y -0.6."""
HOOK = 1.993
"""Where its string is tied to that line."""


def hung_sheet(u0: float, u1: float, line: Callable[[Array], Array], first: int, seed: int) -> Array:
    """A bed sheet on its pegs, fallen into its own folds (rows from the hem up). Before peg `first` nothing holds it any more."""
    nu, nv, tall = 41, 17, 1.80
    x, z = np.meshgrid(np.linspace(u0, u1, nu), np.linspace(-tall, 0, nv))
    start = np.stack([x, 0.2 + 0.035 * np.sin(x * 6.3 + seed) * (0.3 - z) + 0.012 * np.sin(x * 15 + 2 * z), z + line(x) - 0.004], -1)
    pins = np.zeros((nv, nu), bool)
    for k in range(first, 6):
        pins[-1, k * (nu - 1) // 5] = True
    if first:  # it was let go toward the house
        start[:, : first * 8, 1] -= 0.05
    # Wider than the line gives it room for: between the pegs it hangs in bights.
    return fall(start, np.stack([x * 1.045, z], -1), pins, seconds=1.6, stiff=0.5, wind=0.10, seed=seed)


def pole(m: Fine, x: float, far: bool, seed: int) -> None:
    """Of the washing line: gas pipe welded to a T, silver paint gone where the lines were wiped every Monday."""
    tin, rust = plain("#b9bdb8", "metal"), plain("#7a5238", "metal")
    n = 5 if far else 14
    m.push((x, 0, 0), roll=(1.4, -1.1)[seed % 2], pitch=0.6)
    m.tube([(0, 0, -0.3), (0, 0, LINE + 0.02)], 0.030, "metal", n, tin)
    m.tube([(0, -0.72, LINE), (0, 0.72, LINE)], 0.021, "metal", n, tin)
    if not far:
        m.tube([(0, 0, 0.02), (0, 0, 0.11)], 0.0307, "metal", n, rust, caps=False)
        m.lathe([(0.030, LINE - 0.06), (0.036, LINE - 0.045), (0.036, LINE + 0.03), (0.02, LINE + 0.04), (0.0004, LINE + 0.041)], "metal", n, tint=tin)
        for s in (-1, 1):
            m.tube([(0, s * 0.30, LINE - 0.015), (0, s * 0.03, LINE - 0.30)], 0.010, "metal", 8, tin, caps=False)
        for y in (-0.6, -0.2, 0.2, 0.6):  # an eye for each line
            t = np.linspace(0, 2 * np.pi, 11)
            q = 1 if x < 0 else -1
            m.tube([(q * (0.021 + 0.013 - 0.013 * math.cos(k)), y, LINE + 0.013 * math.sin(k)) for k in t], 0.003, "metal", 5, rust, caps=False)
        for s in (-1, 1):
            ridge(m, [(0, y, LINE + 0.018) for y in np.linspace(s * 0.04, s * 0.72, 7)], 0.040, 0.030, far, seed + s + 2)
        rim(m, (0, 0), 0.10, 0.07, 0.13, far, seed, 14)
    m.pop()


def back_ladder_sky() -> Asset:
    """Two bed sheets dyed blue on the washing line, foil stars pinned to one of them, the other still bare and off its last peg. Before them on the front line, on a lead from the garage, hangs the Earth, a paper lantern in poster paint."""
    a = Asset("back_ladder_sky")
    low = over("ladder", 0.5, -17.0)
    x0, x1 = -3.9, 3.9

    def hang(y: float, dip: float, at: float = 9.0, pull: float = 0.0) -> Callable[[float | Array], Array]:
        """How high a line runs at x: it sags, and something heavy draws it to a corner."""
        def fn(x: float | Array) -> Array:
            x = np.asarray(x, float)
            t = (x - x0) / (x1 - x0)
            v = np.where(x < at, (x - x0) / max(at - x0, 1e-6), (x1 - x) / max(x1 - at, 1e-6)) if x0 < at < x1 else 0
            return LINE - dip * 4 * t * (1 - t) - pull * v
        return fn
    lines = {-0.6: hang(-0.6, 0.03, EARTH[0], 0.16), -0.2: hang(-0.2, 0.07), 0.2: hang(0.2, 0.14), 0.6: hang(0.6, 0.07)}
    dye, rng = np.array(plain("#1c2a5c", "cloth_plain")), np.random.default_rng(9)
    ph = rng.uniform(0, 6.28, 8)
    worn = np.array(plain("#5c76b6", "cloth_plain"))  # the bare one went into the tub second, when the dye was nearly spent: no lamp shines on it, and as dark as the other it is a hole

    skin = [hung_sheet(u0, u1, lines[0.2], first, k) for k, (u0, u1, first) in enumerate(SHEETS)]

    def cloth(k: int) -> Callable[[Array, Array], Array]:
        """A sheet as it hangs: u along the line, v from its hem up."""
        x = skin[k]
        nv, nu = x.shape[:2]

        def fn(u: Array, v: Array) -> Array:
            i, j = np.clip(np.asarray(u) * (nu - 1), 0, nu - 1.0001), np.clip(np.asarray(v) * (nv - 1), 0, nv - 1.0001)
            a_, b_ = i.astype(int), j.astype(int)
            s, t = (i - a_)[:, None], (j - b_)[:, None]
            return (x[b_, a_] * (1 - s) + x[b_, a_ + 1] * s) * (1 - t) + (x[b_ + 1, a_] * (1 - s) + x[b_ + 1, a_ + 1] * s) * t
        return fn

    def draw(m: Fine, far: bool) -> None:
        for i, x in enumerate((x0, x1)):
            pole(m, x, far, i)
        for y, fn in lines.items():
            q = np.linspace(x0 + 0.03, x1 - 0.03, 5 if far else 27)
            m.tube([(x, y, float(fn(x))) for x in q], 0.0024 if not far else 0.004, "cloth_plain", 3 if far else 5, plain("#c8c2b0", "cloth_plain"), caps=False)
            if abs(y) > 0.5 and not far:  # snow on the two that carry no sheet, in lengths, as it has dropped off since
                for b, c in ((-3.7, -2.1), (-1.8, -0.4), (1.9, 2.5), (2.7, 3.75)) if y < 0 else ((-3.7, -0.9), (-0.6, 1.4), (1.8, 3.8)):
                    ridge(m, [(x, y, float(fn(x))) for x in np.linspace(b, c, 9)], 0.014, 0.017, far, int(b * 10) % 7)
        for k in (0, 1):
            fn = cloth(k)
            nu, nv = (8, 3) if far else ((54, 10), (30, 8))[k]

            tub = worn if k == 0 else dye

            def tone(u: Array, v: Array, tub: Array = tub) -> Array:  # dyed in a tub: uneven, paler on every fold
                w = 0.86 + 0.16 * np.sin(u * 9 + ph[3] + 3 * v) * np.sin(v * 6 + ph[4]) + 0.12 * np.sin(u * 31 + ph[5]) * (1 - v)
                return np.clip(tub[None, :3] * w[:, None], 0, 1)
            u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
            u, v = u.ravel(), v.ravel()
            p, j = fn(u, v), nu + 1
            uv = np.stack([u * 2.6, v * 1.8], -1)
            f = [(b * j + i, b * j + i + 1, (b + 1) * j + i + 1, (b + 1) * j + i) for b in range(nv) for i in range(nu)]
            c = np.c_[tone(u, v), np.zeros(len(u))]
            m.add(p, f, "cloth_plain", c, uv, smooth=True)
            m.add(p + (0, 0.0016, 0), [q[::-1] for q in f], "cloth_plain", c * (0.8, 0.8, 0.8, 1), uv, smooth=True)
            if far:
                continue
            for i, t in enumerate(np.linspace(0.012, 0.988, 6)):  # pegs
                if i < SHEETS[k][2]:
                    continue
                x = float(fn(np.array([t]), np.array([1.0]))[0, 0])
                m.push((x, 0.2, float(lines[0.2](x))), roll=float(rng.uniform(-6, 6)))
                for s in (-1, 1):
                    m.push(pitch=s * 3)
                    m.box((-0.0055, s * 0.0065 - 0.004, -0.052), (0.0055, s * 0.0065 + 0.004, 0.026), "wood_raw", (0.85, 0.7, 0.5, 0.0))
                    m.pop()
                m.pop()
            ridge(m, [(x, 0.2, float(lines[0.2](x)) + 0.004) for x in np.linspace(SHEETS[k][0] + (1.12 if k == 0 else 0.05), SHEETS[k][1] - 0.05, 16)], 0.016, 0.012, far, k + 3)
        if not far:  # her stars: a dipper, as on the ceiling over her bed, and whatever the roll of foil still gave
            gold, silver = plain("#d8c070", "tinsel"), plain("#d0d4da", "tinsel")
            dipper = ((0.14, 0.60), (0.22, 0.68), (0.30, 0.66), (0.38, 0.73), (0.41, 0.87), (0.52, 0.88), (0.53, 0.72))
            more = [(float(u), float(v)) for u, v in zip((np.arange(17) * 0.618 + 0.07) % 0.94 + 0.03, 0.10 + 0.84 * ((np.arange(17) * 0.7549 + 0.21) % 1))]
            fn = cloth(1)
            for i, (u, v) in enumerate([*dipper, *more]):
                if i > 6 and min(math.hypot(2.6 * (u - c), 1.8 * (v - d)) for c, d in dipper) < 0.16:
                    continue
                e = 0.004
                q = fn(np.array([u, u + e, u]), np.array([v, v, v + e]))
                d, up = (q[1] - q[0]) / np.linalg.norm(q[1] - q[0]), (q[2] - q[0]) / np.linalg.norm(q[2] - q[0])
                n = np.cross(d, up)
                n /= np.linalg.norm(n)
                r = 0.062 if i < 7 else float(rng.uniform(0.024, 0.058))
                t = float(rng.uniform(0, 1.25))
                fr = np.eye(4)
                fr[:3, :3] = np.stack([d * math.cos(t) + up * math.sin(t), -n, up * math.cos(t) - d * math.sin(t)], -1)
                fr[:3, 3] = q[0] + n * (0.006 + 0.10 * r)
                m.frames.append(m.frames[-1] @ fr)
                star(m, r, "tinsel", gold if i % 3 else silver, both_=False)
                m.pop()
            # The box they came out of, on the snow under the seam, and what is still in it
            z = float(low(-0.35, -0.42))
            m.push((-0.35, -0.42, z - 0.012), yaw=17)
            carton(m, (0.31, 0.19, 0.105), plain("#b8b0a0", "paper"), far, flaps=(3, 3, 3, 3))
            for i in range(9):
                m.push((float(rng.uniform(-0.12, 0.12)), float(rng.uniform(-0.06, 0.06)), 0.055 + 0.012 * i), yaw=40 * i, pitch=-90 + float(rng.uniform(-28, 28)))
                star(m, float(rng.uniform(0.026, 0.05)), "tinsel", (gold, silver)[i % 2])
                m.pop()
            m.pop()
            for x, y, r, w in ((-0.66, -0.55, 0.045, 12), (-0.08, -0.78, 0.034, 50), (-1.1, -0.2, 0.052, 31)):
                m.push((x, y, float(low(x, y)) + 0.006), yaw=w, pitch=-84)
                star(m, r, "tinsel", gold)
                m.pop()
            for i, (x, y) in enumerate(((-1.55, -0.12), (-1.78, 0.02))):  # the two pegs that let go
                m.push((x, y, float(low(x, y)) + 0.006), yaw=70 * i + 20, pitch=88)
                for s in (-1, 1):
                    m.bevel_box((-0.0055, s * 0.0065 - 0.004, -0.04), (0.0055, s * 0.0065 + 0.004, 0.038), 0.0015, "wood_raw", (0.85, 0.7, 0.5, 0.0))
                m.pop()
        # The lead: down out of the lantern's mouth to its line, along it to the pole, down that, over to the garage and in under its door.
        cord = "#c25a1c"
        up = lines[-0.6]
        q = [(EARTH[0], EARTH[1], EARTH[2] + 0.24), (EARTH[0] + 0.02, EARTH[1], EARTH[2] + 0.36)]
        q += [(x, -0.6 + 0.007 * math.sin(9 * x), float(up(x)) - 0.008) for x in np.linspace(EARTH[0] + 0.12, x1 - 0.12, 4 if far else 12)]
        q += [(x1 - 0.02, -0.5, LINE - 0.05), (x1 - 0.034, -0.14, LINE - 0.10), (x1 - 0.038, -0.02, LINE - 0.35), (x1 - 0.037, 0, 1.2), (x1 - 0.040, -0.01, 0.35), (x1 - 0.04, -0.10, float(low(x1, -0.1)) + 0.03), (x1 - 0.02, -0.4, float(low(x1, -0.4)) + 0.01)]
        wire(m, q, 0.0045 if not far else 0.008, far, cord, 26 if far else 70, 5)
        lead(m, [(x1 - 0.02, -0.4), (x1 + 0.35, -2.2), (x1 + 0.2, -4.6), (x1 + 1.1, -7.2), (x1 + 1.75, -8.9), (5.85, -9.66)], low, far, cord, seed=2)
    both(a, draw, 0)
    a.lamp("figure", EARTH, 0.36, (0.50, 0.86, 1.0), 0.2)
    for x in (x0, x1):
        a.solid_circle((x, 0), 0.05, 2.2)
    a.solid_box(-1.9, 0.12, 2.62, 0.28, 2.0)
    a.sound("back_line", (x0, 0, 2.1))
    a.sound("back_lantern", EARTH)
    return a


LANDS = (  # latitude and longitude of the middle, half sizes, turn: as somebody of eight has them in her head
    (48, -100, 17, 30, 0.2), (30, -103, 12, 13, 0.3), (62, -60, 9, 14, 0.0), (16, -88, 9, 5, 0.7), (-8, -60, 15, 17, 0.0), (-28, -66, 16, 9, 0.1), (72, -40, 8, 14, 0),
    (22, 2, 14, 17, 0), (2, 20, 18, 13, 0), (-22, 24, 13, 9, 0), (50, 12, 8, 14, 0.1), (55, 60, 14, 42, 0), (28, 80, 13, 13, 0), (38, 105, 14, 24, 0), (-25, 134, 11, 18, 0), (66, 110, 9, 40, 0), (-84, 0, 9, 180, 0),
)


def earth(m: Fine, far: bool) -> None:
    """A paper lantern on eleven wire hoops, painted all round, a bulb in it."""
    r, hoops = 0.245, 6 if far else 13
    rows, n = (hoops if far else hoops * 2), 14 if far else 40
    q = np.linspace(0.0, 1.0, rows + 1)
    lat = np.radians(-79 + 158 * q)
    bulge = 1 - (0 if far else 0.030) * np.abs(np.cos(np.pi * q * hoops)) ** 5  # paper between two hoops stands out
    lon = np.arange(n + 1) / n * 2 * np.pi
    A, O = np.meshgrid(lat, lon, indexing="ij")
    R = r * bulge[:, None] * (1 + 0.006 * np.sin(5 * O + 3 * A))
    v = np.stack([R * np.cos(A) * np.cos(O), R * np.cos(A) * np.sin(O), R * 0.97 * np.sin(A)], -1).reshape(-1, 3)
    la, lo = np.degrees(A).ravel(), (np.degrees(O).ravel() + 5) % 360 - 180
    is_land = np.full(len(la), -9.0)
    for a0, o0, da, do, t in LANDS:
        u, w = (lo - o0 + 180) % 360 - 180, la - a0
        u, w = u * math.cos(t) + w * math.sin(t), -u * math.sin(t) + w * math.cos(t)
        is_land = np.maximum(is_land, 1 - np.sqrt((u / do) ** 2 + (w / da) ** 2) + 0.12 * np.sin(la * 0.31) * np.sin(lo * 0.23))
    k = np.clip(is_land * 5 + 0.5, 0, 1)[:, None]
    ph = np.random.default_rng(5).uniform(0, 6.28, 4)
    brush = 0.82 + 0.18 * np.sin(la * 0.42 + 0.10 * lo + ph[0]) * np.sin(lo * 0.19 + ph[1])
    sea, soil, ice, cloud = np.array((0.004, 0.075, 0.55)), np.array((0.085, 0.215, 0.035)), np.array((0.50, 0.70, 0.90)), np.array((0.50, 0.58, 0.72))
    dry = np.clip(np.sin(la * 0.09 + 1.0) * np.sin(lo * 0.05 + 2), 0, 1)[:, None]
    c = sea * (1 - k) * brush[:, None] + (soil * (1 - 0.75 * dry) + np.array((0.33, 0.185, 0.055)) * 0.75 * dry) * k
    w = np.clip((np.abs(la) - 71) / 6, 0, 1)[:, None]
    c = c * (1 - w) + ice * w
    swirl = np.clip(np.sin(la * 0.16 + 0.9 * np.sin(np.radians(lo * 2) + ph[2]) + ph[3]) * np.sin(np.radians(lo * 3) + la * 0.05) * 2.4 - 1.02, 0, 0.85)[:, None]
    c = c * (1 - swirl) + cloud * swirl
    # Brightest where the bulb hangs behind the paper, dark along the hoops.
    much = (0.50 + 0.50 * np.exp(-(((la + 6) / 46) ** 2))) * (1 if far else 1 - 0.5 * np.abs(np.cos(np.pi * (la + 79) / 158 * hoops)) ** 14)
    m.push((0, 0, EARTH[2] - HOOK), yaw=128, roll=-9)
    j = n + 1
    f = [(i * j + q_, i * j + q_ + 1, (i + 1) * j + q_ + 1, (i + 1) * j + q_) for i in range(rows) for q_ in range(n)]
    m.add(v, f, "lit", np.c_[np.clip(c, 0, 1), 0.085 * much], smooth=True)
    if not far:
        for z, s in ((v[-1][2], 1), (v[0][2], -1)):  # the wire that keeps its mouth open
            m.tube([(0.050 * math.cos(t), 0.050 * math.sin(t), z) for t in np.linspace(0, 2 * np.pi, 15)], 0.0022, "metal", 5, plain("#9a9a98", "metal"), caps=False)
        for s in (-1, 1):
            m.tube([(s * 0.050, 0, r * 0.95), (s * 0.02, 0, r * 0.95 + 0.05), (0, 0, r * 0.95 + 0.075)], 0.0016, "metal", 5, plain("#9a9a98", "metal"), caps=False)
    m.pop()


def back_ladder_earth() -> Asset:
    """The Earth by itself, for it turns in the wind: origin where its string is tied to the line, at x 1.80, z -16.40 of the lot and HOOK over the snow at x 0.5, z -17.0. Its light stays with back_ladder_sky."""
    a = Asset("back_ladder_earth")

    def draw(m: Fine, far: bool) -> None:
        earth(m, far)
        m.tube([(0, 0, 0.001), (0, 0, EARTH[2] + 0.245 * 0.95 + 0.073 - HOOK)], 0.0012, "cloth_plain", 4, plain("#c8c2b0", "cloth_plain"), caps=False)
    both(a, draw, 0)
    return a


# --- The moon
MAN = (0.28, -0.12)
SMALL = ((-1.35, -1.75, 0.20, 0.085, 0.13), (-0.78, -2.05, 0.115, 0.05, 0.085), (2.28, 0.72, 0.27, 0.10, 0.16), (1.92, -1.32, 0.15, 0.06, 0.10), (2.6, -0.35, 0.095, 0.045, 0.075), (-2.25, 0.5, 0.24, 0.09, 0.15), (-2.3, -0.75, 0.13, 0.055, 0.09))


def pebble(m: Fine, f: object, from_: Vec, way: Vec, r: float, rng: np.random.Generator, far: bool) -> None:
    """A bit of coal, pressed half in; he is looked at from two metres."""
    p, n = on_skin(f, from_, way)
    a = 0.5 + rng.uniform(0, 1)
    u = np.cross(n, (0.3 * a, 1.0, 0.2))
    u /= np.linalg.norm(u)
    w, k = np.cross(n, u), 5 if far else 8
    t = np.arange(k) / k * 2 * np.pi
    rows = [p + n * h * r + e * r * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * w) * rng.uniform(0.88, 1.1, (k, 1)) for e, h in ((1.0, -0.3), (0.95, 0.35), (0.55, 0.75))]
    v = np.stack([q for ring_ in rows for q in ring_] + [p + n * 0.85 * r])
    v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], -1)
    faces = [(i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j) for i in range(2) for j in range(k)] + [(2 * k + j, 2 * k + (j + 1) % k, 3 * k) for j in range(k)]
    mid = v.mean(0)
    q = v[list(faces[0])]
    if np.cross(q[1] - q[0], q[2] - q[0]) @ (q.mean(0) - mid) < 0:
        faces = [g[::-1] for g in faces]
    m.add(v, faces, "plastic", plain("#1b1a1c"), smooth=True)


def back_ladder_moon() -> Asset:
    """A crater trodden round and heaped up, smaller ones pressed with a wash tub, a cake tin, a pan. The upper end of a ladder comes up out of a hole. He who climbed it stands on his two legs, in moon boots, his hat on, one arm up toward the Earth."""
    a = Asset("back_ladder_moon")
    low = over("ladder", 0.6, -14.4)
    c = Sculpt((-0.36, 0.26, -0.36), (0.36, 1.32, 0.36), 0.0105)
    c.blob((0, 0.58, 0), (0.235, 0.215, 0.23), k=0.05)
    c.blob((0.008, 0.90, 0.0), (0.175, 0.165, 0.17), k=0.03)
    c.blob((0.0, 1.135, -0.012), (0.130, 0.124, 0.128), k=0.02)
    for at, rr, q in (((0, 0.58, 0), (0.235, 0.215, 0.23), 31), ((0.008, 0.90, 0), (0.175, 0.165, 0.17), 32), ((0, 1.135, -0.012), (0.13, 0.124, 0.128), 33)):
        rolled(c, at, rr, q, 0.019 if q < 33 else 0.012)
    patted(c, 0.755, (0.14, 0.14), (0, 0), 8, 34)
    f = packed(c, 35, 0.0085)
    skull = (0.0, 1.135, -0.012)
    way = lambda x, y, z: (x, y * math.cos(0.42) + z * math.sin(0.42), z * math.cos(0.42) - y * math.sin(0.42))  # his face, tilted up

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(4)
        rim(m, (0, 0), 1.55, 0.25, 0.62, far, 3, 22 if far else 80, low, ((-1.55, 0.20), (2.45, 0.16)))
        if not far:
            clods(m, (0, 0), 1.55, 0.25, 0.62, 74, low, 41, (0.022, 0.06))
            clods(m, (-0.72, 0.30), 0.27, 0.12, 0.17, 46, low, 43, (0.018, 0.042))
            for i, (x, y, r, tall, wide) in enumerate(SMALL):
                rim(m, (x, y), r, tall, wide, far, 10 + i, low=low)
            t, d = rng.uniform(0, 6.28, 40), 1.9 + rng.exponential(0.42, 40)
            p = np.stack([d * np.cos(t), d * np.sin(t), 0 * t], -1)
            p[:, 2] = low(p[:, 0], p[:, 1]) - 0.004
            crumbs(m, p, rng.uniform(0.012, 0.045, 40), 5)
        else:
            for x, y, r, tall, wide in SMALL[:3]:
                rim(m, (x, y), r, tall, wide, far, 1, 8, low)
        # The hole, blacker the further in, and the ladder's end
        hx, hy = -0.72, 0.30
        z = float(low(hx, hy))
        rim(m, (hx, hy), 0.27, 0.12, 0.17, far, 21, 10 if far else 32, low)
        n = 10 if far else 34
        t = np.arange(n) / n * 2 * np.pi
        rows = ((0.244, 0.108, 0.40), (0.226, 0.078, 0.17), (0.20, 0.048, 0.06), (0.15, 0.022, 0.018))
        v = np.vstack([np.stack([hx + r * np.cos(t), hy + r * np.sin(t), np.full(n, z + h)], -1) for r, h, _ in rows] + [np.array([(hx, hy, z + 0.011)])])
        tone = np.r_[np.repeat([g for *_, g in rows], n), 0.008]
        faces = [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for i in range(len(rows) - 1) for k in range(n)] + [((len(rows) - 1) * n + k, (len(rows) - 1) * n + (k + 1) % n, len(v) - 1) for k in range(n)]
        m.add(v, faces, "snow", np.c_[tone, tone, tone, 0 * tone], smooth=True)
        m.push((hx, hy + 0.03, z), yaw=-18, pitch=-13)
        wood = (0.92, 0.72, 0.46, 0.2)
        for s in (-1, 1):
            m.push((s * 0.185, 0, 0), roll=-s * 1.2)
            if far:
                m.box((-0.012, -0.03, -0.05), (0.012, 0.03, 0.96), "wood_raw", wood, skip="b")
            else:
                m.bevel_box((-0.0125, -0.031, -0.1), (0.0125, 0.031, 0.93), 0.006, "wood_raw", wood)
                m.lathe([(0.0126, 0.925), (0.0126, 0.93)], "wood_raw", 8, tint=wood)
                for k in range(3):  # pegged and glued, and a drop of paint from every ceiling in the house
                    m.box((s * 0.0126 - 0.0008, -0.010, 0.215 + 0.27 * k), (s * 0.0126 + 0.0008, 0.010, 0.235 + 0.27 * k), "wood_raw", (0.55, 0.42, 0.28, 0))
            m.pop()
        for k in range(3):
            q = 0.225 + 0.27 * k
            m.tube([(-0.19, 0, q), (-0.09, 0, q + 0.001), (0.09, 0, q), (0.19, 0, q)] if not far else [(-0.19, 0, q), (0.19, 0, q)], [0.0125, 0.0155, 0.0155, 0.0125] if not far else 0.015, "wood_raw", 4 if far else 12, (1.0, 0.82, 0.55, 0.1), caps=False)
        m.pop()
        # He
        m.push((*MAN, float(low(*MAN)) + 0.004), yaw=166)
        for s in (-1, 1):
            m.push((s * 0.085, 0.01 - s * 0.075, 0), yaw=s * 9, scale=(s * 0.9, 0.9, 0.9))
            if far:
                m.tube([(0, 0.05, 0), (0, 0.055, 0.26)], 0.07, "plastic", 6, plain("#3a5a9a"))
            else:
                stamp(m, boot("moon", "#30508a", 0.265, 0.1, near=300))
            m.pop()
            x, y = s * 0.085, 0.045 - s * 0.075
            p = [(x, y, 0.20), (x * 0.92, y * 0.8, 0.34), (x * 0.8, y * 0.5, 0.52)]  # a leg of firewood
            m.tube(p, 0.043, "bark_birch", 6 if far else 14, (0.5, 0.5, 0.5, 0))
        for s in (-1, 1):
            pebble(m, f, skull, way(s * 0.40, 0.24, 1), 0.0145, rng, far)
        for t in np.linspace(-0.55, 0.55, 2 if far else 5):
            pebble(m, f, skull, way(t, -0.32 - 0.2 * (1 - (t / 0.55) ** 2), 1), 0.0088, rng, far)
        carrot(m, f, skull, way(0.03, 0.0, 1), 0.125, 0.0165, far, 0.006)
        for h in (0.97, 0.88, 0.60):
            pebble(m, f, (0.004, h, 0), (0.02, 0, 1), 0.0145, rng, far)
        lay(m, f, 220 if far else 1700, "snow", far=far)
        for arm, r in (([(-0.13, 0.94, 0.02), (-0.27, 1.08, 0.07), (-0.36, 1.25, 0.12), (-0.42, 1.43, 0.19)], 0.0115), ([(-0.385, 1.33, 0.15), (-0.45, 1.41, 0.13), (-0.50, 1.44, 0.15)], 0.0065), ([(-0.40, 1.38, 0.17), (-0.385, 1.47, 0.22)], 0.006),
                       ([(0.14, 0.92, 0.0), (0.27, 0.84, 0.02), (0.37, 0.71, 0.05), (0.46, 0.62, 0.05)], 0.0115), ([(0.40, 0.68, 0.05), (0.47, 0.70, 0.08), (0.52, 0.67, 0.1)], 0.0065)):
            p = clay.smooth(arm, len(arm) if far else 2 * len(arm) + 1) if len(arm) > 2 else np.array(arm)
            if not far:
                p[1:-1] += rng.normal(0, 0.004, p[1:-1].shape)
            m.tube(np.stack([p[:, 0], -p[:, 2], p[:, 1]], -1), r * np.linspace(1, 0.5, len(p)), "bark_maple", 4 if far else 8, STICK)
        # A hat of black card, rolled and taped, as he has it in all nine
        m.push((0, 0.045, 1.232), pitch=25, roll=4)
        n, black = 10 if far else 28, plain("#17161a", "paper")
        m.lathe([(0.078, 0.004), (0.142, 0.002), (0.1425, 0.0035), (0.078, 0.0055)], "paper", n, tint=black)
        m.lathe([(0.083, 0.0), (0.0845, 0.15)], "paper", n, tint=black)
        m.lathe([(0.0835, 0.15), (0.0004, 0.150)], "paper", n, tint=tuple(q * 1.25 for q in black[:3]) + (0.0,))
        if not far:
            m.add(np.array([(0.0855 * math.sin(t), -0.0855 * math.cos(t), z) for z in (0.004, 0.146) for t in (2.95, 3.12, 3.30)]), [(0, 1, 4, 3), (1, 2, 5, 4)], "plastic", plain("#b8a878"), smooth=True)
        m.pop()
        m.pop()
        # Her flag, held out by a coat hanger, for there is no wind up here
        fx, fy = 1.02, 0.78
        z = float(low(fx, fy))
        m.push((fx, fy, z), yaw=-14, roll=4)
        cane(m, (0, 0, -0.15), (0, 0, 1.22), 0.0062, far)
        m.tube([(-0.012, 0, 1.19), (0.44, 0, 1.196)], 0.0018, "metal", 3 if far else 6, plain("#8a8c8e", "metal"))
        flag = lambda u, v: np.stack([0.006 + 0.42 * u, 0.012 * np.sin(u * 9 + 1) * (1.15 - v) + 0.006 * np.sin(u * 21), 1.192 - 0.30 * (1 - v) - 0.012 * np.sin(u * 9) * (1 - v)], -1)
        white = plain("#d8d2c4", "cloth_plain")
        sheet(m, flag, 3 if far else 16, 1 if far else 5, "cloth_plain", white, tuple(q * 0.85 for q in white[:3]) + (0.0,))
        if not far:
            for s in (-1, 1):
                m.push((0.225, s * 0.0145 + 0.004, 1.044), yaw=0 if s < 0 else 180, roll=7)
                star(m, 0.092, "wool", plain("#e8c84a", "wool"), both_=False)
                m.pop()
            rim(m, (0, 0), 0.05, 0.05, 0.09, far, 8, 12)
        m.pop()
    both(a, draw, 0)
    a.solid_circle(MAN, 0.26, 1.3)
    a.solid_circle((-0.72, 0.32), 0.2, 0.9)
    return a


def back_ladder_mark() -> Asset:
    """Where the camera belongs: the side of a carton trodden flat, an X of red tape on it, three small holes in the snow behind it, and the clapper, face down."""
    a = Asset("back_ladder_mark")

    def draw(m: Fine, far: bool) -> None:
        card, red = plain("#a98a60", "paper"), plain("#b0281e", "paper")
        sag = lambda x, y: 0.012 + 0.010 * np.sin(4.1 * x + 1) * np.sin(3.7 * y) + 0.012 * np.clip(np.hypot(x, y) / 0.36, 0, 1.3) ** 3
        n = 2 if far else 9
        m.push(yaw=6)
        fn = lambda u, v: np.stack([-0.31 + 0.62 * u, -0.26 + 0.52 * v, sag(-0.31 + 0.62 * u, -0.26 + 0.52 * v)], -1)
        m.grid(fn, n, n, "paper", card)
        if not far:
            edge = np.vstack([fn(np.linspace(0, 1, 10), np.zeros(10)), fn(np.ones(10), np.linspace(0, 1, 10)), fn(np.linspace(1, 0, 10), np.ones(10)), fn(np.zeros(10), np.linspace(1, 0, 10))])
            k = len(edge)
            m.add(np.vstack([edge, edge - (0, 0, 0.006)]), [(i, k + i, k + (i + 1) % k, (i + 1) % k) for i in range(k)], "paper", tuple(q * 0.75 for q in card[:3]) + (0.0,))
        for t in (0.72, 0.72 + 1.62):
            d, e = np.array((math.cos(t), math.sin(t))), np.array((-math.sin(t), math.cos(t))) * 0.0245
            s = np.linspace(-0.235, 0.235, 3 if far else 13)
            p = np.vstack([np.c_[s[:, None] * d + k * e, 0 * s] for k in (-1, 1)])
            p[:, 2] = sag(p[:, 0], p[:, 1]) + (0.0014 if t < 1 else 0.0022)
            k = len(s)
            m.add(p, [(i, i + 1, k + i + 1, k + i) for i in range(k - 1)], "paper", red, smooth=True)
        m.pop()
        if far:
            return
        for t in (0.3, 0.3 + 2.094, 0.3 + 4.189):  # the feet of its tripod
            x, y = 0.02 + 0.46 * math.cos(t), -0.02 + 0.46 * math.sin(t)
            rim(m, (x, y), 0.021, 0.014, 0.022, far, 2, 12)
            m.add(np.array([(x + 0.019 * math.cos(q), y + 0.019 * math.sin(q), 0.0035) for q in np.arange(10) * 0.628]), [range(10)], "snow", (0.05, 0.05, 0.05, 0))
        crumbs(m, np.array([(-0.2, 0.17, 0.018), (-0.17, 0.2, 0.02), (0.24, -0.16, 0.02), (0.1, 0.24, 0.02)]), np.array((0.012, 0.008, 0.013, 0.007)), 3)
    both(a, draw, 0)
    return a


def back_ladder_star() -> Asset:
    """A star of foil over a wire, on a garden cane: when the sheet was full she went on out of doors."""
    a = Asset("back_ladder_star")

    def draw(m: Fine, far: bool) -> None:
        cane(m, (0, 0, -0.25), (0.02, 0, 1.36), 0.006, far)
        m.push((0.021, -0.012, 1.42), roll=9)
        star(m, 0.115, "tinsel", plain("#d0c48c", "tinsel"), 0.012)
        m.pop()
        if not far:
            m.tube([(0.021, -0.004, 1.30 + 0.0035 * k + 0.0) for k in range(8)], 0.0082, "metal", 8, plain("#8a8c8e", "metal"), caps=False)
            rim(m, (0, 0), 0.035, 0.035, 0.07, far, 5, 12)
    both(a, draw, 0)
    return a


ASSETS: list[Callable[[], Asset]] = [back_ladder_sky, back_ladder_earth, back_ladder_moon, back_ladder_mark, back_ladder_star]
