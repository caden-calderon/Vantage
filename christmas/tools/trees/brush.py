"""What stands between the trees: thickets of young stems, dry weeds and grass, brambles, a fallen trunk. Each is a list of lines, drawn three times over like the bare trees: the thinner
levels take fewer of them, the longest first, and draw them wider by what is missing. Their snow lies at z = GROUND, as if tools/plan.py had planted them like trees, but without a heap."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from bare import OLD, YOUNG, Stroke, colour, lie, thread
from heap import UP, Asset, Heap, dome, lumps, unit
from wood import RIDGED, Slivers, limb, rows

GROUND = 0.2
STRAW, RUST, CANE = np.array([0.165, 0.122, 0.070]), np.array([0.105, 0.062, 0.038]), np.array([0.092, 0.050, 0.044])


def line(at: np.ndarray, go: np.ndarray, long: float, n: int, rng: np.random.Generator, turn: float = 0.0, loose: float = 0.08) -> np.ndarray:
    """A stem from a spot: `turn` pulls it down (over 0) or up."""
    d, p = unit(go), [np.asarray(at, float)]
    for j in range(n):
        d = unit(d - UP * turn * (j + 1) / n + rng.normal(0, loose, 3))
        p.append(p[-1] + d * long / n)
    return np.array(p)


def draw(strokes: list[tuple[Stroke, np.ndarray]], heaps: tuple[Heap, Heap, Heap], room: tuple[int, int], rng: np.random.Generator, high: float) -> None:
    """strokes with their colours. room: triangles for the two thinner levels. high: of the snow on them, metres; 0 for none."""
    mass = sum(t.area for t, _ in strokes)
    order = sorted(strokes, key=lambda s: -s[0].area * (0.5 + rng.uniform()))
    for level, h in enumerate(heaps):
        dark, white = Slivers(rng), Slivers(rng)
        some, used = [], 0
        for t, c in strokes if level == 0 else order:
            p, w = t.p, t.wide
            if level:
                keep = [0, len(p) // 2, len(p) - 1] if len(p) > 3 and level == 1 else [0, int(np.argmax(np.linalg.norm(p - p[0], axis=1)))]
                p, w = p[keep], np.r_[w[keep[:-1]], 0]
                used += 2 * len(p) - 3
                if used > room[level - 1] * (0.8 if high else 1):
                    break
            some.append((Stroke(p, w, t.out, []), c))
        own = sum(t.area for t, _ in some)
        wider = max(0.0, mass - own) / max(1e-6, sum(t.long * (0.5 if len(t.p) == 2 else 0.68) for t, _ in some)) if level else 0.0
        for t, c in some:
            w = t.wide + wider * np.r_[np.ones(len(t.p) - 1), 0] if level else t.wide
            dark.add(t.p, w, c, t.out)
            if high and (level == 0 or len(white.v) < room[level - 1] * 0.2) and t.long > 0.2:
                thread(white, t.p, np.maximum(w, 0.004) / 2, high * (1, 1.6, 2.4)[level], rng, (0.35, 0.2, 0.1)[level], 1.0, level > 0)
        dark.put(h, "bark_maple")
        white.put(h, "snow")


def out_of(p: np.ndarray) -> np.ndarray:
    return unit(p[-1] * [1, 1, 0.2] + 1e-6)


def thicket(heaps: tuple[Heap, Heap, Heap], seed: int, stems: int, tall: float, wide: float) -> None:
    """Shoots from old roots and seedlings that never got away: long, thin, leaning out for light."""
    rng, all_ = np.random.default_rng(seed), []
    for i in range(stems):
        a, r = i * 2.4 + rng.uniform(0, 0.8), wide * np.sqrt(rng.uniform(0.02, 1))
        at = np.array([np.cos(a) * r, np.sin(a) * r, GROUND - 0.12])
        long = tall * rng.uniform(0.45, 1.0)
        p = line(at, np.array([np.cos(a) * 0.28, np.sin(a) * 0.28, 1]), long, 7, rng, 0.10, 0.11)
        w0 = 0.010 + 0.0065 * long
        all_.append((Stroke(p, np.r_[np.linspace(w0, w0 * 0.3, 7), 0], out_of(p), []), np.array(YOUNG["maple"])))
        for j in range(2, 8):
            for _ in range(rng.integers(1, 4)):
                t = rng.uniform(0, 1)
                q = p[j - 1] * (1 - t) + p[j] * t
                o = rng.uniform(0, 6.28)
                b = line(q, np.array([np.cos(o) * 0.8, np.sin(o) * 0.8, 0.75]), long * rng.uniform(0.12, 0.30), 3, rng, -0.12, 0.16)
                all_.append((Stroke(b, np.array([0.010, 0.0075, 0.005, 0]), out_of(b), []), np.array(YOUNG["maple"])))
                for k in (1, 2):
                    for s in (-1, 1):
                        if rng.uniform() < 0.7:
                            e = line(b[k], unit(b[k + 1] - b[k]) + rng.normal(0, 0.45, 3) + UP * 0.2 * s, rng.uniform(0.08, 0.24), 1, rng)
                            all_.append((Stroke(e, np.array([0.006, 0]), out_of(e), []), np.array(YOUNG["maple"])))
    draw(all_, heaps, (330, 60), rng, 0.007)


def weeds(heaps: tuple[Heap, Heap, Heap], seed: int, stalks: int, blades: int, wide: float) -> None:
    """What was a meadow in August: goldenrod with its plumes gone brown, wild carrot closed up like birds' nests with a cap of snow on each, and grass bent over all one way."""
    rng, all_, caps = np.random.default_rng(seed), [], []
    wind = np.array([0.8, 0.5, 0])
    spot = lambda: np.array([*(rng.normal(0, 0.42, 2) * wide), GROUND - 0.08])
    for i in range(stalks):
        at, long = spot(), rng.uniform(0.6, 1.25)
        p = line(at, UP + wind * rng.uniform(0, 0.25) + rng.normal(0, 0.10, 3), long, 4, rng, 0.05, 0.06)
        c = RUST * rng.uniform(0.8, 1.5)
        all_.append((Stroke(p, np.array([0.008, 0.007, 0.006, 0.0045, 0.003]), out_of(p), []), c))
        if i % 3:
            # A plume: short arched sprays to one side, thick with old seed.
            for j in range(8):
                q = p[-1] - (p[-1] - p[-2]) * j * 0.16
                o = unit(wind + rng.normal(0, 0.5, 3))
                e = line(q, o * 0.9 + UP * 0.6, 0.05 + 0.014 * j, 2, rng, 0.55, 0.1)
                all_.append((Stroke(e, np.array([0.006, 0.016, 0]), out_of(e), []), STRAW * rng.uniform(0.75, 1.1)))
        else:
            top = p[-1]
            for j in range(9):
                a = j * 0.698
                o = np.array([np.cos(a), np.sin(a), 1.5])
                e = line(top, o, 0.075, 2, rng, -0.35, 0.04)
                all_.append((Stroke(e, np.array([0.004, 0.012, 0]), out_of(e), []), c))
            caps.append(top + UP * 0.05)
        for j in (1, 2):
            if rng.uniform() < 0.6:
                e = line(p[j], np.array([*rng.normal(0, 1, 2), 0.3]), rng.uniform(0.07, 0.16), 2, rng, 0.7)
                all_.append((Stroke(e, np.array([0.006, 0.012, 0]), out_of(e), []), RUST))
    for _ in range(blades):
        at, long = spot() * [1.15, 1.15, 1], rng.uniform(0.25, 0.75)
        p = line(at, UP + wind * rng.uniform(0.1, 0.7) + rng.normal(0, 0.22, 3), long, 3, rng, rng.uniform(0.15, 0.8), 0.05)
        all_.append((Stroke(p, np.array([0.0055, 0.0055, 0.004, 0]), out_of(p), []), STRAW * rng.uniform(0.7, 1.35)))
    draw(all_, heaps, (210, 34), rng, 0.0)
    for c in caps:
        dome(heaps[0], c, UP, 0.045, 0.04, rng, 6, 1)
        dome(heaps[1], c, UP, 0.05, 0.045, rng, 3, 1)


def bramble(heaps: tuple[Heap, Heap, Heap], seed: int, canes: int, wide: float) -> None:
    """Canes that go up, over and down to root again, each with its line of snow."""
    rng, all_ = np.random.default_rng(seed), []
    for _ in range(canes):
        a, r = rng.uniform(0, 6.28), wide * 0.55 * np.sqrt(rng.uniform())
        at, o = np.array([np.cos(a) * r, np.sin(a) * r, GROUND - 0.1]), rng.uniform(0, 6.28)
        p = line(at, np.array([np.cos(o) * 0.5, np.sin(o) * 0.5, 1.15]), rng.uniform(1.4, 2.9), 9, rng, 0.62, 0.05)
        p = p[: max(4, int(np.argmax(np.r_[p[1:, 2] < GROUND - 0.08, True])) + 2)]
        all_.append((Stroke(p, np.r_[np.linspace(0.011, 0.006, len(p) - 1), 0], out_of(p), []), CANE * rng.uniform(0.8, 1.25)))
        for j in range(2, len(p) - 1):
            if rng.uniform() < 0.75:
                e = line(p[j], np.array([*rng.normal(0, 1, 2), 0.35]), rng.uniform(0.12, 0.42), 2, rng, 0.35, 0.12)
                all_.append((Stroke(e, np.array([0.006, 0.0045, 0]), out_of(e), []), CANE))
            for _ in range(2):
                # Thorns, and here and there a leaf that stayed on.
                e = line(p[j] + (p[j + 1] - p[j]) * rng.uniform(), rng.normal(size=3), rng.uniform(0.012, 0.022), 1, rng)
                all_.append((Stroke(e, np.array([0.006, 0]), out_of(e), []), CANE))
            if rng.uniform() < 0.22:
                e = line(p[j], np.array([*rng.normal(0, 1, 2), -0.9]), 0.06, 2, rng, 0.2)
                all_.append((Stroke(e, np.array([0.004, 0.016, 0]), out_of(e), []), RUST))
    draw(all_, heaps, (330, 52), rng, 0.016)


def log(heaps: tuple[Heap, Heap, Heap], seed: int, long: float, r: float) -> None:
    """A trunk that came down some winters ago, sunk in, with the stubs of its limbs still up and a bolster of snow along it."""
    rng = np.random.default_rng(seed)
    x = np.linspace(-long / 2, long / 2, 9)
    p = np.stack([x.copy(), 0.10 * np.sin(x * 1.1 + 0.4), GROUND + r * 0.55 + 0.02 * np.sin(x * 2) + np.linspace(0.16, -0.06, 9)], -1)
    w = np.linspace(r, r * 0.62, 9)
    rot: Callable = lambda a, z: lumps(np.stack([np.cos(a), np.sin(a), z * 2], -1), 0.8, seed) - 0.25
    bumps = lambda a, z, o, s: (o * (0.07 * np.sin(2 * a + s * 0.8) + 0.05 * np.sin(3 * a - s * 1.7)), 1 + 0.2 * np.sin(s * 2.1 + 2 * a))
    q, v = rows(p, w, 0.13)
    limb(heaps[0], q, v, RIDGED, np.array(OLD["maple"]) * 0.8, 26, 0.02, bumps, 1.2, 0.0, (False, False), ((0.15, 0.125, 0.10), rot, -0.012))
    limb(heaps[1], p[[0, 4, 8]], w[[0, 4, 8]], RIDGED, np.array(OLD["maple"]) * 0.8, 7)
    limb(heaps[2], p[[0, 8]], w[[0, 8]], RIDGED, np.array(OLD["maple"]) * 0.8, 3)
    lie(heaps[0], q, v, rng, 1.25)
    lie(heaps[1], p[[0, 2, 4, 6, 8]], w[[0, 2, 4, 6, 8]], rng, 1.4, False)
    white = Slivers(rng)
    thread(white, p[[0, 8]], w[[0, 8]], 0.14, rng, 0.0)
    white.put(heaps[2], "snow")
    for end, way, much in ((p[0], unit(p[0] - p[1]), r), (p[-1], unit(p[-1] - p[-2]), r * 0.62)):
        # Splinters round a rotten heart.
        for h, n in ((heaps[0], 15), (heaps[1], 5)):
            for j in range(n):
                a = j / n * 6.28 + rng.uniform(0, 0.3)
                o = np.array([0, np.cos(a), np.sin(a)])
                b, s = end + o * much * 0.86, np.array([0, -np.sin(a), np.cos(a)]) * much * 3.8 / n
                tip = b + way * much * rng.uniform(0.5, 2.0) - o * much * 0.15
                h.put(np.array([b - way * 0.05 - s, b - way * 0.05 + s, tip]), np.array([(0, 1, 2)]), "wood_raw", rng.uniform(0.35, 0.65), None, np.repeat(unit(o + way * 0.4)[None], 3, 0))
        heaps[0].put(np.vstack([end - way * 0.03, *(end - way * 0.03 + much * 0.93 * np.array([0, np.cos(a), np.sin(a)]) for a in np.arange(9) * 0.698)]),
                     np.array([(0, 1 + j, 1 + (j + 1) % 9) for j in range(9)]), "wood_raw", 0.16, None, np.repeat(way[None], 10, 0))
    dark = Slivers(rng)
    for i, up, much in ((2, 0.9, 0.055), (4, 0.75, 0.04), (5, 1.0, 0.035), (7, 0.6, 0.03)):
        o = rng.choice([-1, 1])
        b = line(p[i], np.array([0.5, o * 0.7, up]), rng.uniform(0.35, 1.1), 3, rng, -0.1, 0.12)
        g = np.array([much * 1.4, much, much * 0.8, much * 0.6])
        limb(heaps[0], b, g, RIDGED, colour("maple", g), 6)
        limb(heaps[1], b[[0, 3]], g[[0, 3]], RIDGED, colour("maple", g[[0, 3]]), 3)
        e = unit(b[-1] - b[-2])
        for _ in range(4):
            v_ = unit(rng.normal(size=3))
            dark.add(np.array([b[-1] - e * 0.01 + v_ * much * 0.3, b[-1] + e * rng.uniform(0.03, 0.09)]), np.array([much * 0.7, 0]), np.array([0.12, 0.10, 0.07]), e)
        lie(heaps[0], b, g, rng, 1.0)
    dark.put(heaps[0], "bark_maple")
    for x_ in np.linspace(-long / 2, long / 2, 8):
        # Drifted up along one side.
        c = np.array([np.interp(x_, x, p[:, k]) for k in range(3)])
        dome(heaps[0], np.array([c[0] + rng.normal(0, 0.1), c[1] - r * 0.7, GROUND - 0.045]), UP, rng.uniform(0.45, 0.75), rng.uniform(0.06, 0.12), rng, 11, 3)


MADE: dict[str, Callable[[tuple[Heap, Heap, Heap]], None]] = {
    "brush_1": lambda h: thicket(h, 301, 9, 2.6, 0.55),
    "brush_2": lambda h: thicket(h, 302, 5, 3.6, 0.35),
    "weeds_1": lambda h: weeds(h, 311, 17, 95, 1.0),
    "weeds_2": lambda h: weeds(h, 312, 6, 130, 0.75),
    "bramble_1": lambda h: bramble(h, 321, 19, 1.3),
    "log_1": lambda h: log(h, 331, 5.2, 0.23),
}


def solid(name: str, a: Asset) -> None:
    """One walks through weeds; round a thicket's middle and over or round a trunk."""
    if name == "log_1":
        a.solid_poly([(-2.6, -0.22), (2.6, -0.16), (2.6, 0.16), (-2.6, 0.22)], 0.55)
    elif name.startswith("brush"):
        a.solid_circle((0, 0), 0.22)
