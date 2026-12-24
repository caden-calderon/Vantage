"""Clipped evergreens under snow, wreaths and garlands."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np
from lights import FACTORY, pick, socket
from shell import House, Tint, hue, smooth

NEEDLE = (0.5, 0.5, 0.5, 0.0)


def lumps(p: np.ndarray, size: float, seed: int) -> np.ndarray:
    """Noise in space, about -1 to 1, with lumps of about this size."""
    rng = np.random.default_rng(seed)
    k = rng.normal(size=(6, 3))
    k *= (6.28 / size / np.linalg.norm(k, axis=1) * rng.uniform(0.75, 1.3, 6))[:, None]
    return np.sin(p @ k.T + rng.uniform(0, 6.28, 6)).sum(-1) / 2.6


def sprig(m: object, at: np.ndarray, way: np.ndarray, long: float, wide: float, tint: Tint, turn: float) -> None:
    """A shoot: three narrow faces to a point."""
    way = way / np.linalg.norm(way)
    u = np.cross(way, (0.3, 0.2, 1.0))
    u /= np.linalg.norm(u)
    w = np.cross(way, u)
    a = turn + np.arange(3) * 2.0944
    base = at + wide * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * w)
    t = math.pi / 2 + (np.arange(4) - 1.5) * wide * 1.7 / long
    uv = np.vstack([np.stack([np.cos(t), np.sin(t)], -1) * long, [(0, 0)]])  # the three laid out as a fan
    m.add(np.vstack([base, base[:1], at + way * long]), [(0, 1, 4), (1, 2, 4), (2, 3, 4)], "needles", tint, uv)  # type: ignore[attr-defined]


def clump(m: object, at: np.ndarray, out: np.ndarray, r: float, rng: np.random.Generator) -> None:
    """A handful of snow lodged on the shoots: a lopsided dome sunk into the green, leaning the way the bush does there."""
    yaw, lean = math.degrees(math.atan2(out[1], out[0])), math.degrees(math.acos(float(np.clip(out[2], -1, 1))))
    n = 8 if r > 0.075 else 6
    a = np.arange(n) / n * 2 * math.pi
    wob = 1 + 0.16 * np.sin(a * 2 + rng.uniform(0, 6)) + 0.1 * np.sin(a * 3 + rng.uniform(0, 6))
    rings = [np.stack([q * wob * np.cos(a), q * wob * np.sin(a), z + 0 * a], -1) for q, z in ((1.02, -0.45), (0.95, 0.12), (0.58, 0.56))]
    v = np.vstack([*rings, [(rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), 0.72)]]) * r
    f = [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i) for k in (0, 1) for i in range(n)] + [(2 * n + i, 2 * n + (i + 1) % n, 3 * n) for i in range(n)]
    m.push(at, yaw + rng.uniform(-20, 20), 0, lean * rng.uniform(0.45, 0.75), (rng.uniform(0.9, 1.2), rng.uniform(1.0, 1.6), rng.uniform(0.75, 1.05)))  # type: ignore[attr-defined]
    m.add(v, f, "snow", uv=np.stack([v[:, 0], v[:, 1]], -1), smooth=True)  # type: ignore[attr-defined]
    m.pop()  # type: ignore[attr-defined]


def bush(h: House, x: float, y: float, w: float, d: float, tall: float, power: float = 2.4, snow: float = 0.07, cover: float = 0.0, lights: dict | None = None, seed: int = 0, solid: bool = True, shoots: float = 1.0, tint: Tint = NEEDLE) -> None:
    """A foundation bush. power: 2 a ball, 5 a clipped box, 1.5 pointed. cover: more (+) or less snow down its sides. lights: kind, n, colors, space, spread (degrees either side of the front), tilt."""
    m, fine = h.m, h.fine
    e, zc = 2 / power, tall * 0.42
    s = seed * 13 + int(abs(x) * 100)
    if not fine:  # the handfuls on the tips, all in one skin
        snow, cover = snow + 0.045, cover + 0.16
    size = min(w, d, tall)

    def body(phi: np.ndarray, el: np.ndarray, rough: float = 1.0) -> np.ndarray:
        q = lambda v: np.sign(v) * np.abs(v) ** e
        r = q(np.cos(el))
        up = q(np.sin(el))
        p = np.stack([w / 2 * r * q(np.cos(phi)), d / 2 * r * q(np.sin(phi)), zc + np.where(up > 0, (tall - zc) * up, zc * 1.75 * up)], -1)
        out = np.stack([np.cos(el) * np.cos(phi), np.cos(el) * np.sin(phi), np.sin(el)], -1)
        return p + out * ((0.05 * lumps(p, 0.75, s) + 0.022 * rough * lumps(p, 0.3, s + 1)) * min(1, size))[..., None]

    def normal(phi: np.ndarray, el: np.ndarray) -> np.ndarray:
        """Outward, from the plain shape: the lumps would make the snow cross itself."""
        p = body(phi, el, 0) - (0, 0, zc)
        g = np.sign(p) * np.abs(p / (w / 2, d / 2, tall - zc)) ** min(power - 1, 2.0) / (w / 2, d / 2, tall - zc)
        return g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-9)

    hot: list[np.ndarray] = []

    def lies(p: np.ndarray, n: np.ndarray) -> np.ndarray:
        """How thick snow is over a place; under zero where there is none."""
        c = n[..., 2] + 0.3 * lumps(p, 0.45, s + 2) + 0.18 * lumps(p, 0.3, s + 3) + cover
        t = -0.05 + (snow + 0.05) * smooth(0.3, 0.95, c) * (1 + 0.16 * lumps(p, 0.33, s + 4))
        for q in hot:
            t = t - 0.04 * np.exp(-(((p - q) ** 2).sum(-1)) / 0.006) * (t > 0)
        return t

    # Bulbs first: C9s melt a hollow for themselves.
    where = []
    if lights:
        kind, n, space = lights.get("kind", "c9"), lights.get("n", 25), lights.get("space", 0.28)
        spread = math.radians(lights.get("spread", 105))
        sweeps = max(2, round(n * space / (spread * max(w, d) * 0.62)))
        t = np.linspace(0, 1, 60 * sweeps)
        leg = t * sweeps
        k = np.floor(leg)
        f = leg - k
        phi = -math.pi / 2 + spread * (2 * np.where(k % 2 == 0, f, 1 - f) - 1)
        el = np.radians(lights.get("low", -14) + (lights.get("high", 72) - lights.get("low", -14)) * t ** 0.9) + 0.16 * np.sin(leg * 5.1 + s) + 0.1 * np.sin(leg * 11.7 + s)
        line = body(phi, el)
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        rng = h.rand(f"bush{x:.2f}")
        put = np.cumsum(space * rng.uniform(0.75, 1.2, n))
        put = put[put < run[-1]]
        phi, el = np.interp(put, run, phi), np.interp(put, run, el)
        p, nn = body(phi, el), normal(phi, el)
        if kind in ("c9", "c7"):
            deep = lies(p, nn)
            # Four in ten of those the snow reaches are under a handful of it and light it from inside; the others have melted themselves free.
            under = (deep > 0.012) & (rng.random(len(p)) < 0.42)
            hot = list(p[~under])
        else:
            under = np.zeros(len(p), bool)
        where = [p, nn, lies(p, nn), under]

    # The snow's skin and what shows of the green under it.
    ring = 2 * (w + d) * 0.8
    if fine:
        nu, nv = max(14, round(ring / 0.14)), max(6, round((tall * 1.1 + size / 2) / 0.14))
    else:
        nu, nv = 13, 7
    phi, el = np.meshgrid(np.linspace(0, 2 * np.pi, nu + 1), np.linspace(-0.75, math.pi / 2 - 1e-3, nv + 1))
    p, n = body(phi, el), normal(phi, el)
    t = lies(p, n)
    q = p + n * t[..., None] + np.stack([0 * t, 0 * t, 0.25 * np.maximum(t, 0)], -1)
    q[:, -1], t[:, -1] = q[:, 0], t[:, 0]
    faces = lambda keep: [(j * (nu + 1) + i, j * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i) for j in range(nv) for i in range(nu) if keep(j, i)]
    corner = lambda v, j, i: (v[j, i], v[j, i + 1], v[j + 1, i], v[j + 1, i + 1])
    uv = np.stack([phi * ring / 6.28, el * size * 0.8], -1).reshape(-1, 2)
    with h.at((x, y, 0)):
        m.add(q.reshape(-1, 3), faces(lambda j, i: max(corner(t, j, i)) > -0.02), "snow", uv=uv, smooth=True)
        shade = np.clip(0.2 + 0.09 * lumps(p, 0.3, s + 5) + 0.08 * (p[..., 2] / tall), 0.06, 0.5)[..., None]
        green = np.concatenate([np.array(tint[:3]) * shade * 2, 0 * shade], -1).reshape(-1, 4)
        if fine:  # every second row and column would do for the dark, but its edge with the snow wants the same corners
            m.add(p.reshape(-1, 3), faces(lambda j, i: min(corner(t, j, i)) < 0.03 and max(corner(p[..., 2], j, i)) > -0.02), "needles", green, uv, smooth=True)
            rng = h.rand(f"shoots{x:.2f}")
            area = ring * tall / 3.0
            many = round(2600 * area)
            a, b = rng.uniform(0, 2 * np.pi, many), np.arcsin(rng.uniform(-0.6, 0.995, many))
            pp, nn = body(a, b), normal(a, b)
            tt = lies(pp, nn)
            seen = (pp[:, 2] > 0.0) & ~((y + pp[:, 1] > -0.02) & (y > -1.2))  # against the wall nobody looks
            # Snow in handfuls on the tips, larger on top, fewer and smaller down the sides.
            took = np.empty((0, 3))
            size_of: list[float] = []
            if lights:
                for q, n_, u in zip(where[0], where[1], where[3], strict=True):
                    if u:
                        took, r = np.vstack([took, q + n_ * 0.03]), rng.uniform(0.085, 0.11)
                        size_of.append(r)
                        clump(m, q + n_ * 0.03, n_, r, rng)
            want = nn[:, 2] + 0.25 * lumps(pp, 0.6, s + 7) + cover
            for k in np.flatnonzero(seen & (want > 0.05) & (tt < snow * 0.93)):
                r = (0.056 + 0.06 * float(smooth(0.1, 0.9, want[k])) + rng.uniform(-0.016, 0.022)) * max(1.0, area) ** 0.25
                if len(took) and np.linalg.norm(took - pp[k], axis=1).min() < r * 1.7:
                    continue
                if hot and min(np.linalg.norm(q - pp[k]) for q in hot) < r + 0.012:
                    continue
                took = np.vstack([took, pp[k]])
                size_of.append(r)
                clump(m, pp[k] + nn[k] * max(tt[k], 0) * 0.8, nn[k], r, rng)
                if tt[k] < 0.02:  # the shoots that carry it
                    side = np.array([-nn[k][1], nn[k][0], 0])
                    for t in rng.uniform(-1, 1, 2):
                        g = float(np.clip(rng.normal(0.72, 0.18), 0.3, 1.0))
                        way = nn[k] + side * t * 0.9 - (0, 0, rng.uniform(-0.1, 0.5))
                        sprig(m, pp[k] + side * t * r * 0.8 - (0, 0, r * 0.35), way, r + rng.uniform(0.02, 0.06), rng.uniform(0.012, 0.02), (g * tint[0] * 2, g * tint[1] * 2, g * tint[2] * 2, 0), rng.uniform(0, 6))
                if len(took) > 36 * area**0.7:
                    break
            tips = np.flatnonzero(seen & (tt < 0.0))
            for k in tips[: round(170 * shoots * area**0.8)]:
                g = float(np.clip(rng.normal(0.62, 0.2), 0.2, 1.0))
                way = nn[k] + (0, 0, 0.5) + rng.normal(0, 0.45, 3)
                sprig(m, pp[k] - nn[k] * 0.012, way, rng.uniform(0.06, 0.125), rng.uniform(0.009, 0.016), (g * tint[0] * 2, g * tint[1] * 2, g * tint[2] * 2, 0), rng.uniform(0, 6))
        else:
            m.add(p.reshape(-1, 3), faces(lambda j, i: min(corner(t, j, i)) < 0.03), "needles", green, uv, smooth=True)
        if lights and fine:
            _thrown(h, where, lights, took, np.array(size_of))
    if solid and fine:
        h.a.solid_circle((x, y), min(w, d) / 2 * 0.9 if max(w, d) < 1.4 * min(w, d) else min(w, d) / 2, 2.0)
        if max(w, d) >= 1.4 * min(w, d):
            h.a.solid_box(x - w / 2 + 0.05, y - d / 2 + 0.05, x + w / 2 - 0.05, y + d / 2 - 0.05, 2.0)


def _thrown(h: House, where: list, o: dict, clumps: np.ndarray, sizes: np.ndarray) -> None:
    """A string thrown over a bush: bulbs at all angles, the cord in and out of the snow."""
    p, n, t, under = where
    kind, colors = o.get("kind", "c9"), o.get("colors", FACTORY)
    rng = h.rand(f"thrown{p[0][0]:.3f}{p[0][1]:.3f}")
    sid, count = h.next_string(), 0
    mini = kind == "mini"
    wire = hue("#17301c", "plastic")
    line: list[np.ndarray] = []
    for k in range(len(p)):
        if count and count % (50 if mini else 25) == 0:
            sid = h.next_string()
        way = n[k] + rng.normal(0, 0.45, 3) + (0, 0, 0.15 if t[k] > 0 else -0.25)
        if under[k]:  # pressed flat by the snow on it
            way = way - n[k] * (way @ n[k]) * 0.75
        way /= np.linalg.norm(way)
        base = p[k] + n[k] * (0.012 if mini else 0.02)
        color, dead = pick(rng, colors, count, o.get("wrong", 0.12), o.get("dead", 0.03))
        socket(h, base, way, kind, wire)
        out = 0.018 if mini else 0.034
        tip = base + way * out * 1.4
        depth = float(np.clip((t[k] - (0.006 if mini else 0.035)) / 0.07, 0, 1))
        if len(clumps):  # how far inside a handful of snow the glass is
            depth = max(depth, float(np.clip(1.15 - np.linalg.norm(clumps - tip, axis=1) / sizes, 0, 1).max()))
        if not mini and not under[k] and depth < 0.3:
            depth = 0.0
        h.a.bulb(kind, color, base + way * out, way, sid, dead, o.get("blink", 0), depth, clear=mini)
        count += 1
        shows = t[k] < 0.03
        if line and k and not mini:
            mid = (p[k - 1] + p[k]) / 2 + (n[k - 1] + n[k]) * 0.03 - (0, 0, 0.015)
            line.append(mid)
        line.append(base)
        if not shows or k == len(p) - 1:
            if len(line) > 1:
                h.m.tube(line, 0.0022 if mini else 0.0036, "plastic", 3, wire, caps=False)
            line = [base]


def wreath(h: House, x: float, z: float, y: float = -0.04, r: float = 0.25, bow: str | None = "#a11218", lights: dict | None = None, thick: float = 0.055) -> None:
    """On the wall in front of us, facing out."""
    m = h.m
    n, k = (20 if r > 0.2 else 14, 6 if r > 0.2 else 5) if h.fine else (8, 3)
    a, b = np.linspace(0, 2 * np.pi, n + 1), np.linspace(0, 2 * np.pi, k + 1)
    ring = [np.stack([x + (r + thick * 0.9 * np.cos(b)) * math.cos(t), y - thick * 0.6 - thick * 0.8 * np.sin(b), z + (r + thick * 0.9 * np.cos(b)) * math.sin(t)], -1) for t in a]
    m.add(np.vstack(ring), [(i * (k + 1) + j, i * (k + 1) + j + 1, (i + 1) * (k + 1) + j + 1, (i + 1) * (k + 1) + j) for i in range(n) for j in range(k)], "needles", (0.36, 0.36, 0.36, 0), smooth=True)
    rng = h.rand(f"wreath{x:.2f}{z:.2f}")
    if h.fine:
        for t in np.linspace(0, 2 * np.pi, round(340 * r), endpoint=False):
            f = rng.uniform(-0.6, 3.7)
            c = np.array([x + r * math.cos(t), y - thick * 0.6, z + r * math.sin(t)])
            out = np.array([math.cos(t) * math.cos(f), -abs(math.sin(f)) - 0.15, math.sin(t) * math.cos(f)])
            along = np.array([-math.sin(t), 0, math.cos(t)])
            g = float(np.clip(rng.normal(0.5, 0.13), 0.2, 0.85))
            sprig(m, c + out * thick * 0.6, out + along * rng.uniform(0.3, 0.9), rng.uniform(0.045, 0.075), 0.011, (g, g, g, 0), rng.uniform(0, 6))
        for t in rng.uniform(0, 2 * np.pi, 9):  # berries
            c = (x + r * math.cos(t), y - thick * 1.45, z + r * math.sin(t))
            m.lathe([(0, -0.011), (0.011, 0), (0, 0.011)], "plastic", 5, c, hue("#a51015", "plastic"))
    if bow:
        ribbon(h, x, y - thick * 1.7, z - r * 0.86, 0.115, hue(bow, "cloth_plain"))
    if lights and h.fine:
        c, sid = lights.get("n", 20), h.next_string()
        for i in range(c):
            t = 2 * math.pi * (i + rng.uniform(-0.3, 0.3)) / c
            q = r + rng.uniform(-0.04, 0.04)
            color, dead = pick(rng, lights.get("colors", ("white",)), i, 0, 0.02)
            h.a.bulb("mini", color, (x + q * math.cos(t), y - thick * 1.45, z + q * math.sin(t)), (rng.normal(0, 0.4), -1, rng.normal(0, 0.4)), sid, dead, clear=True)


def ribbon(h: House, x: float, y: float, z: float, w: float, tint: Tint) -> None:
    """A bow: two loops, two tails, a knot."""
    m, n = h.m, 6 if h.fine else 3
    for s in (-1, 1):
        t = np.linspace(0, 1, n + 1)
        out = np.stack([x + s * w * np.sin(t * np.pi * 0.62) * 1.05, y - 0.03 * np.sin(t * np.pi), z + w * 0.42 * np.sin(t * np.pi * 2 * 0.78) * 0.9 + w * 0.12], -1)
        half = np.stack([0 * t, 0 * t, 0.022 + 0.012 * np.sin(t * np.pi)], -1)
        v = np.vstack([out - half, out + half])
        f = [(k, k + 1, n + 2 + k, n + 1 + k) for k in range(n)]
        m.add(v, f if s > 0 else [q[::-1] for q in f], "cloth_plain", tint, smooth=True)
        m.poly([(x + s * 0.005, y - 0.004, z), (x + s * (w * 0.32), y, z - w * 1.45), (x + s * (w * 0.62), y, z - w * 1.3), (x + s * 0.028, y - 0.004, z)][:: s], "cloth_plain", tint)
    m.box((x - 0.018, y - 0.028, z - 0.012), (x + 0.018, y, z + 0.03), "cloth_plain", tint, skip="k")


def garland(h: House, path: Sequence[Sequence[float]], r: float = 0.045, sag: float = 0.0, tag: str = "") -> None:
    """Artificial pine along a path; sag: drop in the middle of each leg."""
    p = np.asarray(path, float)
    pts = []
    for a, b in itertools.pairwise(p):
        n = max(2, round(np.linalg.norm(b - a) / (0.16 if h.fine else 0.7)))
        t = np.linspace(0, 1, n + 1)[: -1 if b is not p[-1] else None]
        pts.append(a + (b - a) * t[:, None] - np.stack([0 * t, 0 * t, sag * 4 * t * (1 - t)], -1))
    q = np.vstack([*pts, p[-1:]])
    q = q[np.r_[True, np.linalg.norm(np.diff(q, axis=0), axis=1) > 1e-4]]
    rng = h.rand(f"garland{tag}{p[0][0]:.2f}")
    h.m.tube(q, r * 0.8 * (1 + 0.15 * np.sin(np.arange(len(q)) * 2.1)), "needles", 5 if h.fine else 3, (0.34, 0.34, 0.34, 0))
    if not h.fine:
        return
    d = np.gradient(q, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    for s in np.arange(0, run[-1], 0.034):
        c = np.array([np.interp(s, run, q[:, k]) for k in range(3)])
        t = np.array([np.interp(s, run, d[:, k]) for k in range(3)])
        way = np.cross(t, rng.normal(size=3))
        way /= max(np.linalg.norm(way), 1e-6)
        if way[1] > 0.5:
            way[1] *= -1
        g = float(np.clip(rng.normal(0.5, 0.13), 0.2, 0.85))
        sprig(h.m, c + way * r * 0.5, way + t * 0.5, rng.uniform(0.04, 0.07), 0.011, (g, g, g, 0), rng.uniform(0, 6))


def little_tree(h: House, x: float, y: float, z: float, tall: float, lights: Sequence[tuple[str, int, Sequence[str]]] = (), star: bool = True) -> None:
    """A tree for a table by the window. lights: (kind, how many, colours); bubble lights stand upright on their branches."""
    m, n = h.m, 10 if h.fine else 6
    r = tall * 0.36
    tiers = 5 if h.fine else 3
    m.lathe([(0.03, 0), (0.03, tall * 0.12)], "bark_spruce", 6 if h.fine else 3, (x, y, z))
    for k in range(tiers):
        a, b = 0.1 + 0.8 * k / tiers, 0.1 + 0.8 * (k + 1.5) / tiers
        m.lathe([(0.0, z + tall * (a + 0.03)), (r * (1.02 - a), z + tall * a), (0.02, z + tall * min(b, 1))], "needles", n, (x, y, 0), (0.4, 0.4, 0.4, 0))
    if star:
        m.lathe([(0, -0.035), (0.03, 0), (0, 0.045)], "lit", 5, (x, y, z + tall * 1.02), (1.0, 0.55, 0.16, 0.3))
    if not h.fine:
        return
    rng = h.rand(f"little{x:.2f}")
    for _ in range(170):
        t, f = rng.uniform(0.1, 0.97) ** 1.3, rng.uniform(0, 2 * np.pi)
        out = np.array([math.cos(f), math.sin(f), 0])
        g = float(np.clip(rng.normal(0.55, 0.15), 0.25, 0.95))
        sprig(m, np.array([x, y, z + tall * t]) + out * r * (1 - t) * 0.86, out + (0, 0, 0.25) + rng.normal(0, 0.25, 3), rng.uniform(0.04, 0.075), 0.011, (g, g, g, 0), rng.uniform(0, 6))
    for kind, count, colors in lights:
        sid = h.next_string()
        for k in range(count):
            t = 0.12 + 0.76 * (k + 0.5) / count
            f = k * 2.4 + rng.uniform(-0.3, 0.3)
            out = np.array([math.cos(f), math.sin(f), 0])
            at = np.array([x, y, z + tall * t]) + out * (r * (1 - t) + 0.02)
            way = np.array([0, 0, 1.0]) if kind == "bubble" else out + (0, 0, 0.3)
            if kind == "bubble":
                m.lathe([(0.004, -0.022), (0.02, -0.012), (0.022, 0), (0.006, 0.008)], "plastic", 6, tuple(at), hue(("#a01818", "#1c6a30", "#c08a1c")[k % 3], "plastic"))
            h.a.bulb(kind, colors[k % len(colors)], at + way * 0.006, way, sid, clear=kind == "mini")
