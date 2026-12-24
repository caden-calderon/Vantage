"""Clipped evergreens under snow, wreaths and garlands."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence

import numpy as np
from lights import FACTORY, GREEN_WIRE, REACH, pick, socket
from shell import House, Tint, hue

NEEDLE = (0.46, 0.62, 0.48, 0.0)
Shape = Callable[..., np.ndarray]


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


def broom(m: object, root: np.ndarray, way: np.ndarray, out: np.ndarray, long: float, tint: Tint, rng: np.random.Generator, many: int = 5, wide: float = 0.017) -> None:
    """A twig end: long needles fanning out of one place, their faces turned `out`, dark at the root and light at the points."""
    way = way / np.linalg.norm(way)
    side = np.cross(way, out)
    side /= max(np.linalg.norm(side), 1e-6)
    up = np.cross(side, way)
    angles = np.linspace(-0.85, 0.85, many) + rng.normal(0, 0.09, many)
    # The needles share their feet, so that a twig is one piece on the map of light.
    v = [root + side * wide * (k - many / 2) * 0.8 + way * long * 0.03 for k in range(many + 1)]
    uv, shade = [(k * wide * 0.8, 0.0) for k in range(many + 1)], [0.3] * (many + 1)
    for k, a in enumerate(angles):
        d = way * math.cos(a) + side * math.sin(a) + up * rng.normal(0.08, 0.16)
        r = long * (1 - 0.34 * abs(a)) * rng.uniform(0.8, 1.15)
        v.append(root + d * r - np.array([0, 0, 0.09 * r]))
        uv.append(((k + 0.5) * wide * 0.8, r))
        shade.append(rng.uniform(0.85, 1.2))
    c = np.minimum(np.array(shade)[:, None] * np.array(tint[:3]), 1)
    f = [(k, k + 1, many + 1 + k) for k in range(many)]
    if np.dot(np.cross(v[1] - v[0], v[many + 1] - v[0]), out) < 0:
        f = [t[::-1] for t in f]
    m.add(np.array(v), f, "needles", np.c_[c, np.zeros(len(c))], np.array(uv), smooth=True)  # type: ignore[attr-defined]


def bush(h: House, x: float, y: float, w: float, d: float, tall: float, power: float = 2.4, snow: float = 0.125, cover: float = 0.0, lights: dict | None = None, seed: int = 0, solid: bool = True, shoots: float = 1.0, tint: Tint = NEEDLE) -> None:
    """A foundation bush: a ragged mass of twigs under one soft sagging cap of snow that rolls over at its edge, runs down in tongues and lets a few twigs through.
    power: 2 a ball, 5 a clipped box, 1.5 pointed. cover: snow further down its sides (+) or less far. lights: kind, n, colors, space, spread (degrees either side of the front), low, high."""
    m, fine = h.m, h.fine
    e, zc = 2 / power, tall * 0.42
    s = seed * 13 + int(abs(x) * 100)
    size = min(w, d, tall)
    rng = h.rand(f"shape{x:.2f}")
    ring = 1.6 * (w + d)

    def body(phi: np.ndarray, el: np.ndarray, grow: float = 0.0) -> np.ndarray:
        """The outline, at an angle round and an angle up. grow: metres further out."""
        q = lambda v: np.sign(v) * np.abs(v) ** e
        r, up = q(np.cos(el)), q(np.sin(el))
        p = np.stack([(w / 2 + grow) * r * q(np.cos(phi)), (d / 2 + grow) * r * q(np.sin(phi)), zc + np.where(up > 0, (tall - zc + grow) * up, zc * 1.75 * up)], -1)
        out = np.stack([np.cos(el) * np.cos(phi), np.cos(el) * np.sin(phi), np.sin(el)], -1)
        return p + out * (0.07 * lumps(p, 0.7, s) * min(1, size))[..., None]

    def normal(phi: np.ndarray, el: np.ndarray) -> np.ndarray:
        p = body(phi, el) - (0, 0, zc)
        g = np.sign(p) * np.abs(p / (w / 2, d / 2, tall - zc)) ** min(power - 1, 2.0) / (w / 2, d / 2, tall - zc)
        return g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-9)

    # Where the cap ends, all the way round: lobes, and tongues where it has begun to slide.
    f1, f2, f3 = rng.uniform(0, 6.28, 3)
    tongues = [(a, rng.uniform(0.1, 0.27), rng.uniform(0.3, 0.5)) for a in rng.uniform(0, 6.28, 5)]
    pointed = power < 1.9  # keeps a cap on its tip only, and shelves of snow on the boughs below

    def edge(phi: np.ndarray) -> np.ndarray:
        e_ = (0.98 if pointed else 0.34) - 0.6 * cover + (0.05 if pointed else 0.11) * np.sin(2 * phi + f1) + (0.05 if pointed else 0.09) * np.sin(3 * phi + f2) + 0.05 * np.sin(6 * phi + f3)
        for a, deep, wide in tongues:
            e_ = e_ - deep * (0.5 if pointed else 1) * np.exp(-((np.abs((phi - a + math.pi) % (2 * math.pi) - math.pi) / wide) ** 4))
        return e_

    def deep(p: np.ndarray) -> np.ndarray:
        """How thick the cap is: swollen in soft lobes, thin in the creases between them."""
        q = lumps(p, 0.52, s + 4)
        return snow * (1.36 - 0.88 * np.exp(-((q / 0.34) ** 2)) + 0.12 * lumps(p, 0.45, s + 6))

    # The string first: some of its bulbs lie under the snow and light it, some have come to rest on it.
    where = None
    if lights:
        _kind, n, space = lights.get("kind", "c9"), lights.get("n", 25), lights.get("space", 0.28)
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
        put = np.cumsum(space * rng.uniform(0.75, 1.2, n))
        put = put[put < run[-1]]
        phi, el = np.interp(put, run, phi), np.interp(put, run, el)
        p, nn = body(phi, el), normal(phi, el)
        thick = np.where(el > edge(phi) - 0.05, deep(p), 0.0)
        where = (p, nn, thick, (thick > 0) & (rng.random(len(p)) < 0.5))

    with h.at((x, y, 0)):
        _cap(h, body, normal, edge, deep, ring, snow)
        # The dark inside, smaller than the outline: twigs make the outline.
        nu, nv = (max(12, round(ring / 0.3)), 6) if fine else (13, 6)
        phi, el = np.meshgrid(np.linspace(0, 2 * np.pi, nu + 1), np.linspace(-0.75, 1.0, nv + 1))
        p = body(phi, el, -0.075 if fine else -0.03)
        if not fine:
            p = p + normal(phi, el) * (0.035 * lumps(p, 0.22, s + 8))[..., None]
            p[:, -1] = p[:, 0]
        shade = (0.12 if fine else 0.27) + (0.04 if fine else 0.1) * lumps(p, 0.3, s + 5)[..., None]
        green = np.concatenate([np.array(tint[:3]) * shade * 1.3, 0 * shade], -1).reshape(-1, 4)
        low = el < edge(phi) + (0.35 if fine else 0.12)
        faces = [(j * (nu + 1) + i, j * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i) for j in range(nv) for i in range(nu) if low[j, i] or low[j, i + 1]]
        m.add(p.reshape(-1, 3), faces, "needles", green, np.stack([phi * ring / 6.28, el * size * 0.8], -1).reshape(-1, 2), smooth=True)
        area = ring * tall / 3.0
        if pointed:
            _shelves(h, x, body, normal, max(4, round(3.1 * tall)))
        if fine:
            _twigs(h, x, y, e, body, normal, edge, deep, tint, round(270 * shoots * area**0.65))
            if where:
                _thrown(h, where, lights or {})
    if solid and fine:
        h.a.solid_circle((x, y), min(w, d) / 2 * 0.9 if max(w, d) < 1.4 * min(w, d) else min(w, d) / 2, 2.0)
        if max(w, d) >= 1.4 * min(w, d):
            h.a.solid_box(x - w / 2 + 0.05, y - d / 2 + 0.05, x + w / 2 - 0.05, y + d / 2 - 0.05, 2.0)


def _cap(h: House, body: Shape, normal: Shape, edge: Callable, deep: Callable, ring: float, snow: float) -> None:
    """One sheet from the middle of the top out to the edge, round it and back in under: laid out like the rays of a wheel, so no facet can show."""
    n = max(30, min(56, round(ring / 0.085))) if h.fine else 16
    rows = np.linspace(0, 1, 9 if h.fine else 4)[1:] ** 0.85
    roll = np.radians((32, 62, 92, 125, 165) if h.fine else (90, 170))
    phi = np.arange(n) / n * 2 * math.pi
    end = edge(phi)
    for _ in range(2 if h.fine else 0):  # no tongue ends in a point
        end = (np.roll(end, 1) + 2 * end + np.roll(end, -1)) / 4
    top = np.array([0.0, 0, 0]) + body(np.array(0.0), np.array(math.pi / 2 - 1e-3))
    v = [top[None] + (0, 0, float(deep(top[None])[0]))]
    for t in rows:
        el = math.pi / 2 - (math.pi / 2 - end) * t
        p, nn = body(phi, el), normal(phi, el)
        v.append(p + nn * (deep(p) * (1 - 0.22 * t**3))[:, None])
    p, nn, thick = body(phi, end), normal(phi, end), deep(body(phi, end)) * 0.78
    down = body(phi, end - 0.05) - p
    down /= np.maximum(np.linalg.norm(down, axis=1, keepdims=True), 1e-9)
    for q in roll:  # half a circle from the top of the snow round to the twigs under it
        v.append(p + nn * (thick * (0.5 + 0.5 * np.cos(q)) - 0.03 * (q > 2.5))[:, None] + down * (thick * 0.62 * np.sin(q))[:, None])
    r = len(v) - 1
    run = np.zeros(n)
    uv = [np.zeros((1, 2))]
    for a, b in itertools.pairwise(v):
        run = run + np.linalg.norm(b - a, axis=1).mean()
        uv.append(np.stack([run * np.cos(phi), run * np.sin(phi)], -1))
    ix = lambda k, i: 1 + (k - 1) * n + i % n
    faces: list[tuple] = [(ix(1, i), ix(1, i + 1), 0) for i in range(n)]
    faces += [(ix(k + 1, i), ix(k + 1, i + 1), ix(k, i + 1), ix(k, i)) for k in range(1, r) for i in range(n)]
    h.m.add(np.vstack(v), faces, "snow", uv=np.vstack(uv), smooth=True)


def _shelves(h: House, x: float, body: Shape, normal: Shape, many: int) -> None:
    """Snow on the boughs of an upright bush: long drapes, one above another out of step, thin above, scalloped and rolled over below, sagging toward their ends."""
    rng = h.rand(f"shelves{x:.2f}")
    k = 15 if h.fine else 5
    t = np.linspace(-1, 1, k)
    section = ((1.0, -0.12), (0.6, 0.5), (0.1, 0.95), (-0.5, 1.0), (-0.95, 0.62), (-1.0, 0.18), (-0.7, -0.3)) if h.fine else ((1.0, -0.12), (-0.1, 1.0), (-1.0, 0.1))
    levels = np.linspace(0.93, -0.12, many)
    for row, high in enumerate(levels):
        for side in (-1, 1):
            phi0 = 1.5 * math.pi + (side * 0.85 + (0.42 if row % 2 else -0.42)) + rng.normal(0, 0.1)
            el0 = math.asin(float(np.clip(high + rng.normal(0, 0.05), -0.3, 0.97)))
            if rng.random() < 0.12:
                continue
            step = float(np.linalg.norm(body(np.array(phi0 + 0.05), np.array(el0)) - body(np.array(phi0 - 0.05), np.array(el0)))) * 10
            lift = float(np.linalg.norm(body(np.array(phi0), np.array(el0 + 0.05)) - body(np.array(phi0), np.array(el0 - 0.05)))) * 10
            half = min(rng.uniform(0.17, 0.27) / max(step, 0.12), 0.8)
            tall, thick = rng.uniform(0.045, 0.065), rng.uniform(0.045, 0.06)
            full = np.sqrt(np.clip(1 - np.abs(t) ** 2.4, 0.0, 1))
            wave = 1 + 0.4 * np.sin(t * rng.uniform(4, 6.5) + rng.uniform(0, 6)) + 0.2 * np.sin(t * 11 + rng.uniform(0, 6))
            sag = -0.045 * t**2 + 0.012 * np.sin(t * 5 + rng.uniform(0, 6))
            v, uv, run = [], [], 0.0
            for up, out in section:
                drop = np.where(up < 0, up * tall * wave * 1.25, up * tall) * full + sag
                el = np.clip(el0 + drop / max(lift, 0.15), -0.7, 1.45)
                phi = phi0 + half * t
                v.append(body(phi, el) + normal(phi, el) * (thick * out * full + 0.008)[:, None])
                uv.append(np.stack([t * half * step, np.full(k, -run)], -1))
                run += tall * 0.6
            n = len(v)
            faces = [((j + 1) * k + i, (j + 1) * k + i + 1, j * k + i + 1, j * k + i) for j in range(n - 1) for i in range(k - 1)]
            h.m.add(np.vstack(v), faces, "snow", uv=np.vstack(uv), smooth=True)


def _twigs(h: House, x: float, y: float, e: float, body: Shape, normal: Shape, edge: Callable, deep: Callable, tint: Tint, many: int) -> None:
    """The green: twigs all over below the snow, longest under its edge, a few up through it."""
    m, rng = h.m, h.rand(f"twigs{x:.2f}")
    shut = lambda p: y + p[1] > -0.03 or (y > -1.2 and p[1] > 0.12 and rng.random() < 0.85)  # against the wall nobody sees them
    done = 0
    for _ in range(many * 14):
        # Evenly over the shape as it is, not over the angles it is made from: those leave its middle bare.
        a, u = rng.uniform(0, 2 * np.pi), rng.uniform(-0.72, 0.85)
        bent = lambda v: math.copysign(abs(v) ** (1 / e), v)
        phi, el = math.atan2(bent(math.sin(a)), bent(math.cos(a))), math.asin(bent(u))
        if el > float(edge(np.array(phi))) + 0.12:
            continue
        p, n = body(np.array(phi), np.array(el), -rng.uniform(0.02, 0.075)), normal(np.array(phi), np.array(el))
        if shut(p) or p[2] < 0.0:
            continue
        side = np.array([-n[1], n[0], 0.0])
        way = n * rng.uniform(0.25, 0.75) + side * rng.normal(0, 0.6) + np.array([0, 0, rng.uniform(-0.35, 1.0)])
        long = rng.uniform(0.11, 0.19)
        if p[2] + way[2] / np.linalg.norm(way) * long < 0.01:
            way[2] = 0.15
        g = float(np.clip(rng.normal(1.1, 0.35), 0.45, 1.9))
        broom(m, p, way, n + (0, 0, 0.2), long, (g * tint[0], g * tint[1], g * tint[2], 0), rng, 5, rng.uniform(0.014, 0.022))
        done += 1
        if done >= many:
            break
    for _ in range(max(5, many // 18)):  # through the snow
        phi = rng.uniform(math.pi, 2 * math.pi)
        el = rng.uniform(float(edge(np.array(phi))) + 0.12, 1.35)
        p, n = body(np.array(phi), np.array(el)), normal(np.array(phi), np.array(el))
        t = float(deep(p[None])[0])
        for _ in range(int(rng.integers(2, 4))):
            way = n + rng.normal(0, 0.32, 3) + (0, 0, 0.25)
            broom(m, p + n * (t - 0.03) + rng.normal(0, 0.012, 3), way, np.array([rng.normal(0, 0.5), -1.0, 0.5]), rng.uniform(0.09, 0.15), (0.8 * tint[0], 0.8 * tint[1], 0.8 * tint[2], 0), rng, 4, 0.013)


def _thrown(h: House, where: tuple[np.ndarray, ...], o: dict) -> None:
    """A string thrown over a bush: bulbs at all angles, the cord in and out of the snow."""
    p, n, thick, under = where
    kind, colors = o.get("kind", "c9"), o.get("colors", FACTORY)
    rng = h.rand(f"thrown{p[0][0]:.3f}{p[0][1]:.3f}")
    sid = h.next_string()
    mini = kind == "mini"
    line: list[np.ndarray] = []
    for k in range(len(p)):
        if k and k % (50 if mini else 25) == 0:
            sid = h.next_string()
        way = n[k] + rng.normal(0, 0.45, 3) + (0, 0, 0.15 if thick[k] > 0 else -0.25)
        if thick[k] > 0:  # lying down, on the snow or in it
            way = way - n[k] * (way @ n[k]) * 0.7
        way /= np.linalg.norm(way)
        # Under the snow; sunk half into it; or out among the ends of the twigs.
        lift = 0.012 if under[k] else thick[k] - 0.004 if thick[k] > 0 else 0.035
        base = p[k] + n[k] * lift
        color, dead = pick(rng, colors, k, o.get("wrong", 0.12), o.get("dead", 0.03))
        socket(h, base, way, kind, GREEN_WIRE)
        depth = float(np.clip((thick[k] - lift) / 0.12, 0.3, 0.95)) if under[k] else 0.0
        h.a.bulb(kind, color, base + way * REACH[kind], way, sid, dead, o.get("blink", 0), depth, clear=mini)
        if under[k]:
            if len(line) > 1:
                h.m.tube(line, 0.0022 if mini else 0.0042, "plastic", 3, GREEN_WIRE, caps=False)
            line = []
            continue
        if line and not mini:
            line.append((line[-1] + base) / 2 + n[k] * 0.02 - (0, 0, 0.012))
        line.append(base)
    if len(line) > 1:
        h.m.tube(line, 0.0022 if mini else 0.0042, "plastic", 3, GREEN_WIRE, caps=False)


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
