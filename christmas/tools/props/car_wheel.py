"""Wheels: a tyre pressed a little flat where it stands, a rim one can look through, the brake behind it. Turned round x; the asset's own pages say which kind each car has."""

from __future__ import annotations

from collections.abc import Sequence

from car_parts import curved, sheet
from shape import Array, Fine, blender, np, plain

DARK = (0.16, 0.16, 0.17, 0.0)


def ring(m: Fine, rows: Sequence[Array], mat: str, tint: Sequence[float] | Array, smooth: bool = True) -> None:
    """Rows of closed rings (n, 3), each further out along the axle or further in toward the hub; its outside is where the wheel is seen from."""
    p = np.array(rows)
    r, k = p.shape[:2]
    j, i = np.meshgrid(np.arange(r - 1), np.arange(k), indexing="ij")
    n = (i + 1) % k
    f = np.stack([j * k + i, j * k + n, (j + 1) * k + n, (j + 1) * k + i], -1).reshape(-1, 4)
    t = np.asarray(tint, float)
    m.add(p.reshape(-1, 3), f.tolist(), mat, t.reshape(-1, 4) if t.ndim == 3 else t, smooth=smooth)


def turned(m: Fine, line: Sequence[tuple[float, float]], a: Array, mat: str, tint: Sequence[float]) -> None:
    """(radius, height) from the tyre toward the hub."""
    ring(m, [np.stack([q * np.cos(a), q * np.sin(a), np.full(len(a), h)], -1) for q, h in line], mat, tint)


def windows(m: Fine, many: int, inner: float, outer: float, line: Sequence[tuple[float, float]], hole: tuple[float, float, float], deep: float, mat: str, tint: Sequence[float], spin: float, square: float = 0.7) -> tuple[Array, Array]:
    """A disc with openings one looks through. line: its height by radius; hole: from, to (radii) and how much of its share of the circle each takes. Returns the angles its rim is cut into, and those round its hub."""
    rr, hh = np.array(line).T
    order = np.argsort(rr)
    high = lambda q: np.interp(q, rr[order], hh[order])
    # Each opening is a square with round corners, bent round the hub; along the rim it has so many places that the wheel is round, fewer along the hub. What lies about it reaches out to its share of the disc.
    o = curved([(-1, -1, square), (1, -1, square), (1, 1, square), (-1, 1, square)], 9.0, 4)
    # Toward the hub two places a corner fewer: that side is small.
    diagonal = np.abs(np.abs(o[:, 0]) - np.abs(o[:, 1])) < 1e-6
    o = o[~((o[:, 0] < 0) & (np.abs(o) < 1 - 1e-6).all(1) & ~diagonal)]
    some = []
    for p_, q_ in zip(o, np.roll(o, -1, 0), strict=True):
        cuts = 1 if np.linalg.norm(q_ - p_) < 1.01 * 2 * square * np.sin(np.pi / 16) else max(1, round(42 / many) - 4) if p_[0] > 0.99 and q_[0] > 0.99 else 2 if many < 6 and p_[0] < -0.99 and q_[0] < -0.99 else 1
        some += [p_ + (q_ - p_) * k / cuts for k in range(cuts)]
    o = np.array(some)
    at = o / np.abs(o).max(1, keepdims=True)
    n = len(at)
    share = np.pi / many
    mid, half = (inner + outer) / 2, (outer - inner) / 2
    # The tyre is laid before; what follows is the disc itself.
    out_r, out_a = mid + half * at[:, 0], share * at[:, 1]
    in_r = (hole[0] + hole[1]) / 2 + (hole[1] - hole[0]) / 2 * o[:, 0]
    # Openings keep the width of the spokes between them, so they widen outward.
    in_a = share * (1 - (1 - hole[2]) * mid / in_r) * o[:, 1]
    v, f, walls, wall_f = [], [], [], []
    for i in range(many):
        t = spin + i * 2 * share
        p = lambda r_, a_, h: np.stack([r_ * np.cos(a_ + t), r_ * np.sin(a_ + t), h], -1)  # noqa: B023
        k = len(v) * n
        bevel = 0.004
        v += [p(out_r, out_a, high(out_r)), p(in_r, in_a, high(in_r))]
        f += [(k + j, k + (j + 1) % n, k + n + (j + 1) % n, k + n + j) for j in range(n)]
        k = len(walls) * n
        c = np.array([in_r.mean(), 0.0])
        s_r, s_a = c[0] + (in_r - c[0]) * (1 - bevel / half), in_a * (1 - bevel / half)
        walls += [p(in_r, in_a, high(in_r)), p(s_r, s_a, high(in_r) - deep)]
        wall_f += [(k + j, k + (j + 1) % n, k + n + (j + 1) % n, k + n + j) for j in range(n)]
    a = np.vstack(v)
    # Neighbours share their corners, or every spoke would have a seam down its middle.
    _, first, same = np.unique(np.round(a, 5), axis=0, return_index=True, return_inverse=True)
    same = same.reshape(-1)
    m.add(a[first], [tuple(same[j] for j in q) for q in f], mat, tint, smooth=True)
    t = np.tile(np.array([[*np.array(tint[:3]) * s, 0.0] for s in (0.7, 0.05)])[:, None], (many, n, 1)).reshape(-1, 4)
    m.add(np.vstack(walls), wall_f, mat, t, smooth=True)
    round_ = lambda side: (spin + np.arange(many)[:, None] * 2 * share + np.sort(share * at[(np.abs(at[:, 0] - side) < 1e-6) & (at[:, 1] < 1 - 1e-6), 1])[None]).ravel()
    return round_(1), round_(-1)


def wheel(m: Fine, r: float, kind: str, at: tuple[float, float], far: bool, rng: np.random.Generator, color: Sequence[float] = (0.42, 0.42, 0.43, 0.0)) -> None:
    """at: x and z of its middle, page axes. It stands on the origin's height; the page heaps its own snow against it."""
    x, z = at
    side = 1 if x > 0 else -1
    w = 0.195 if r < 0.35 else 0.225
    sink = 0.012
    # Its own z points outward along the axle, its own x down on the one side, up on the other.
    m.push((x, -z, r - sink), roll=90 * side)
    n = 14 if far else 36
    a = np.arange(n) * 2 * np.pi / n
    down = np.where(np.cos(a) * side > 0, np.exp(-((np.arccos(np.clip(np.cos(a) * side, -1, 1)) / 0.42) ** 2)), 0)

    def tyre(q: float, h: float, bulge: float = 0.0) -> Array:
        """A ring of the tyre: flat where the car's weight stands on it, and bulging above that."""
        v = np.stack([q * r * np.cos(a), q * r * np.sin(a), h * w + bulge * down], -1)
        v[:, 0] = np.where(v[:, 0] * side > r - 0.013, (r - 0.013) * side, v[:, 0])
        return v
    grey, black = np.array((0.98, 0.97, 0.95, 0.0)), np.array((0.62, 0.62, 0.62, 0.0))
    if far:
        ring(m, [tyre(0.97, -0.5), tyre(1.0, -0.36), tyre(1.0, 0.34), tyre(0.95, 0.49, 0.01), tyre(0.68, 0.46)], "rubber", (0.8, 0.8, 0.8, 0))
    else:
        rows = [tyre(0.985, -0.44, -0.01), tyre(1.0, 0.36)]
        ring(m, rows, "rubber", np.repeat(np.array([black * 0.9, black])[:, None], n, 1) * (1, 1, 1, 1))
        # Shoulder: its blocks stand out one by one, salt and snow dust in what is between them.
        lug = np.repeat(np.array([[1.0], [0.0]]), n // 2, 1).T.reshape(-1)
        shoulder = tyre(0.972, 0.47, 0.004)
        for i in range(n):
            j = (i + 1) % n
            k = 0.62 if lug[i] else 0.40
            m.add(np.array([rows[-1][i], rows[-1][j], shoulder[j], shoulder[i]]), [(0, 1, 2, 3)], "rubber", (k, k, k, 0), smooth=False)
        salt = 1 + 0.12 * np.sin(3 * a + rng.uniform(0, 6)) + 0.08 * np.sin(7 * a + rng.uniform(0, 6))
        tone = np.array([np.clip(np.outer(salt * s, grey[:3]), 0, 1) for s in (0.72, 0.90, 0.95, 0.75)])
        wall = [shoulder, tyre(0.925, 0.528, 0.009), tyre(0.80, 0.546, 0.011), tyre(0.672, 0.455)]
        ring(m, wall, "rubber", np.concatenate([tone, np.zeros((4, n, 1))], -1))
        if kind == "wire":  # A thin white line round the wall.
            turned(m, [(r * 0.80, w * 0.548), (r * 0.765, w * 0.549)], a, "plastic", plain("#9f9c90"))
    back = np.stack([r * 0.985 * np.cos(a), r * 0.985 * np.sin(a), np.full(n, -w * 0.44)], -1)
    back[:, 0] = np.where(back[:, 0] * side > r - 0.013, (r - 0.013) * side, back[:, 0])
    m.add(back if far else back[::4], [range(len(back if far else back[::4]))[::-1]], "rubber", (0.3, 0.3, 0.3, 0))
    spin = float(rng.uniform(0, 6.28))
    if far:
        turned(m, [(r * 0.68, w * 0.45), (r * 0.645, w * 0.49), (r * 0.58, w * 0.40), (r * 0.30, w * 0.45), (0.0005, w * 0.47)], a, "chrome" if kind in ("wire", "flute") else "metal", np.array(color) * (0.55, 0.55, 0.55, 0))
        if kind in ("cast", "steel", "cover"):
            k = {"cast": 5, "steel": 6, "cover": 6}[kind]
            half = {"cast": 0.36, "steel": 0.16, "cover": 0.12}[kind]
            for i in range(k):
                t = spin + i * 2 * np.pi / k
                q = [(r * q_ * np.cos(t + d), r * q_ * np.sin(t + d), w * h) for q_, d, h in ((0.36, -half * 0.8, 0.462), (0.55, -half, 0.432), (0.55, half, 0.432), (0.36, half * 0.8, 0.462))]
                m.add(np.array(q), [(0, 1, 2, 3)], "rubber", (0.3, 0.3, 0.3, 0))
        m.pop()
        return
    dull = np.array(color, float)
    # The rim's flange, and inside it a trough in the dark that parts it from what follows: at a distance that ring is the wheel.
    turned(m, [(r * 0.684, w * 0.440), (r * 0.650, w * 0.520)], a, "metal", dull * 1.2)
    turned(m, [(r * 0.650, w * 0.520), (r * 0.612, w * 0.28)], a, "rubber", (0.22, 0.22, 0.22, 0))
    lip = [(r * 0.612, w * 0.28), (r * 0.600, w * 0.450)]
    if kind in ("cast", "steel", "cover"):
        many, inner, line, hole, deep, square = {
            "cast": (5, 0.24, [(0.24, 0.50), (0.42, 0.515), (0.60, 0.45)], (0.30, 0.56, 0.66), 0.045, 0.60),
            "steel": (6, 0.36, [(0.36, 0.43), (0.46, 0.40), (0.56, 0.30), (0.60, 0.45)], (0.41, 0.555, 0.68), 0.012, 0.55),
            "cover": (6, 0.27, [(0.27, 0.53), (0.45, 0.545), (0.60, 0.45)], (0.39, 0.555, 0.58), 0.02, 0.6),
        }[kind]
        b, c = windows(m, many, inner * r, 0.60 * r, [(q * r, h * w) for q, h in line], (hole[0] * r, hole[1] * r, hole[2]), deep, "metal", dull, spin, square)
        turned(m, lip, b, "metal", dull)
        # Drum or disc, a dark barrel round it, the nuts.
        turned(m, [(r * 0.66, w * 0.26), (r * 0.42, w * 0.0), (r * 0.41, w * 0.14), (r * 0.2, w * 0.16)], a[::3], "rubber", (0.22, 0.2, 0.19, 0))
        if kind == "steel":  # A pressed dish in the middle, chromed.
            turned(m, [(r * 0.358, w * 0.42), (r * 0.350, w * 0.51), (r * 0.27, w * 0.625), (0.0005, w * 0.68)], a, "chrome", (0.44, 0.44, 0.44, 0))
        else:
            top = line[0][1] * w
            turned(m, [(inner * r, top), (r * 0.15, top - 0.010), (r * 0.14, top + 0.010), (0.0005, top + 0.014)] if kind == "cast" else [(inner * r, top), (r * 0.235, top + 0.008), (r * 0.12, top + 0.012), (0.0005, top + 0.012)], c, "metal", dull * (0.95, 0.95, 0.95, 0))
            if kind == "cast":
                for i in range(5):
                    t = spin + i * 2 * np.pi / 5
                    m.lathe([(0.011, top - 0.006), (0.0005, top + 0.004)], "chrome", 5, at=(0.195 * r * np.cos(t), 0.195 * r * np.sin(t), 0), tint=(0.3, 0.3, 0.3, 0))
    elif kind == "flute":
        # A stamped steel cover: slots all round its shoulder, a step, a small chromed dome in the middle.
        turned(m, [*lip, (r * 0.40, w * 0.545), (r * 0.375, w * 0.50), (r * 0.225, w * 0.535)], a, "metal", dull)
        for i in range(14):
            t = spin + i * np.pi / 7
            q = [(q_ * r * np.cos(t + d), q_ * r * np.sin(t + d), h * w) for q_, d, h in ((0.445, -0.060, 0.5345), (0.445, 0.060, 0.5345), (0.565, 0.072, 0.471), (0.565, -0.072, 0.471))]
            m.add(np.array(q)[::-1], [(0, 1, 2, 3)], "rubber", (0.14, 0.14, 0.14, 0))
        turned(m, [(r * 0.228, w * 0.525), (r * 0.215, w * 0.59), (r * 0.14, w * 0.655), (0.0005, w * 0.675)], a[::2], "chrome", (0.42, 0.42, 0.42, 0))
    else:  # wire: crossed spokes over a dark dish
        turned(m, [(r * 0.60, w * 0.33), (r * 0.46, w * 0.20), (r * 0.18, w * 0.28)], a[::2], "rubber", (0.2, 0.2, 0.2, 0))
        for i in range(18):
            t = spin + i * np.pi / 9
            d = 0.20 if i % 2 else -0.20
            p, q = np.array([r * 0.20 * np.cos(t), r * 0.20 * np.sin(t), w * (0.53 if i % 2 else 0.45)]), np.array([r * 0.635 * np.cos(t + d), r * 0.635 * np.sin(t + d), w * 0.47])
            s = np.cross(q - p, (0, 0, 1.0))
            s = s / np.linalg.norm(s) * 0.0042
            m.add(np.array([p - s, p + (0, 0, 0.004), p + s, q - s, q + (0, 0, 0.004), q + s]), [(0, 3, 4, 1)[::-1], (1, 4, 5, 2)[::-1]], "chrome", (0.40, 0.40, 0.40, 0), smooth=True)
        turned(m, [(r * 0.24, w * 0.30), (r * 0.225, w * 0.50), (r * 0.17, w * 0.59), (0.0005, w * 0.605)], a[::2], "chrome", (0.40, 0.40, 0.40, 0))
    # Snow lies in the lower rim, thin at its ends.
    k = 7
    u = np.linspace(-1, 1, k)
    t = u * 0.62 + 0.22 * np.sin(spin)
    deep = r * (0.062 * np.sqrt(np.clip(1 - u**2, 0, 1)) * (1 + 0.22 * np.sin(4.5 * u + side + spin)) + 0.002)
    rows = []
    for v in (0.0, 1.0):
        q = r * 0.652 - deep * v
        rows.append(np.stack([side * q * np.cos(t), q * np.sin(t), w * (0.53 - 0.13 * v**2) + 0.0 * t], -1))
    p = np.array(rows)
    j, i = np.meshgrid(np.arange(1), np.arange(k - 1), indexing="ij")
    f = np.stack([j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i], -1).reshape(-1, 4)
    q = p.reshape(-1, 3)
    if np.cross(q[f[0][1]] - q[f[0][0]], q[f[-1][2]] - q[f[0][0]])[2] < 0:
        f = f[:, ::-1]
    m.add(q, f.tolist(), "snow", (0.36, 0.355, 0.5, 0), smooth=True)
    m.pop()


__all__ = ["blender", "ring", "sheet", "turned", "wheel", "windows"]
