"""What children made of snow: snowmen, each somebody, a fort, angels."""

from __future__ import annotations

from drape import throw
from shape import (
    Asset,
    Field,
    Fine,
    Sculpt,
    Vec,
    both,
    clay,
    lay,
    np,
    plain,
    rough,
    settled,
    snowed,
    strand,
    thin,
)
from things import icicle, leaf_lines, turned

COAL = "#1b1a1c"
CARROT = "#d8641c"
STICK = (0.42, 0.36, 0.32, 0.0)


def packed(c: Sculpt, seed: int, lumps: float = 0.012) -> Field:
    """Rolled snow: broad dents from being rolled, small lumps from being patted, a rough skirt where it stands."""
    rough(c, lumps, 0.17, seed)
    rough(c, lumps * 0.8, 0.07, seed + 1)
    rough(c, lumps * 0.5, 0.034, seed + 2)
    # Torn loose and trodden round the foot, so it grows out of the lawn instead of standing on a plate.
    n = clay.noise(c.shape, 0.09, c.h, np.random.default_rng(seed + 3)) + 0.6 * clay.noise(c.shape, 0.2, c.h, np.random.default_rng(seed + 4))
    low = np.clip((0.11 - c.axes()[1]) / 0.11, 0, 1)
    c.f = c.f + 0.014 * n * low
    return c.field()


def rolled(c: Sculpt, at: Vec, r: Vec, seed: int, high: float = 0.013, bands: float = 3.3) -> None:
    """The marks of rolling: a ball picks the lawn's snow up in strips, one lapped over the last, so a ragged step winds round it from one cheek to the other. at, r: the ball's, page axes."""
    rng = np.random.default_rng(seed)
    x, y, z = c.axes()
    d = np.stack(np.broadcast_arrays((x - at[0]) / r[0], (y - at[1]) / r[1], (z - at[2]) / r[2]), -1).astype(np.float32)
    far = np.linalg.norm(d, axis=-1)
    axis = np.array([1.0, rng.uniform(-0.35, 0.35), rng.uniform(-0.6, 0.6)])
    axis /= np.linalg.norm(axis)
    u = np.cross(axis, (0, 1.0, 0))
    u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    d /= np.maximum(far, 1e-3)[..., None]
    turn = np.arctan2(d @ w.astype(np.float32), d @ u.astype(np.float32)) / (2 * np.pi)
    lap = (d @ axis.astype(np.float32)) * bands / 2 + turn + rng.uniform() + 0.13 * clay.noise(c.shape, 0.11, c.h, rng) + 0.05 * clay.noise(c.shape, 0.04, c.h, rng)
    lap = lap - np.floor(lap)
    # Only on this ball's own skin, and not where it was pressed onto the next.
    mine = np.clip((far - 0.8) / 0.12, 0, 1) * np.clip((1.22 - far) / 0.12, 0, 1)
    c.f = (c.f - high * (lap - 0.5) * mine * (0.65 + 0.5 * clay.noise(c.shape, 0.3, c.h, rng))).astype(np.float32)


def patted(c: Sculpt, y: float, r: tuple[float, float], at: tuple[float, float], n: int, seed: int) -> None:
    """Where one ball sits on another: snow pushed into the joint by hand and smeared up and down, four fingers at a time. r: how wide the neck is there, along x and z."""
    rng = np.random.default_rng(seed)
    for k in range(n):
        t = (k + rng.uniform(-0.3, 0.3)) / n * 2 * np.pi
        out = np.array([np.sin(t), 0, np.cos(t)])
        p = np.array([at[0], y, at[1]]) + out * (r[0], 0, r[1])
        c.blob(tuple(p + (0, rng.uniform(-0.01, 0.02), 0)), (rng.uniform(0.06, 0.1), rng.uniform(0.035, 0.055), 0.05), clay.rotation(yaw=float(np.degrees(t)), roll=rng.uniform(-15, 15)), k=0.05)
        if k % 2:
            continue
        side = np.array([np.cos(t), 0, -np.sin(t)])
        lean = rng.uniform(-0.03, 0.03)
        for j in range(4):  # the fingers' grooves
            q = p + side * (j - 1.5) * 0.021
            a = c.skin(tuple(q * (0.55, 1, 0.55)), tuple(out + (0, 0.12, 0)))
            b = a - (0, 0.055 + 0.012 * (j in (1, 2)), 0) + side * lean + out * 0.012
            c.limb([(*(a + out * 0.004), 0.006), (*((a + b) / 2 + out * 0.004), 0.0105), (*(b + out * 0.006), 0.007)], 0.008, "carve")


def litter(m: Fine, f: Field, middle: Vec, low: float, high: float, n: int, seed: int) -> None:
    """What the lawn gave up with its snow: blades of grass, bent and pressed on, a few brown maple leaves."""
    rng = np.random.default_rng(seed)
    for k in range(n):
        t, y = rng.uniform(0, 2 * np.pi), rng.uniform(low, high)
        q, out = on_skin(f, (middle[0], y, middle[2]), (np.sin(t), 0, np.cos(t)))
        side = np.cross(out, rng.normal(size=3))
        side /= np.linalg.norm(side)
        way = np.cross(side, out)
        if k % 7 == 3:
            size = rng.uniform(0.02, 0.032)
            x, z, up = leaf_lines(rng)
            p = q + size * (x[:, None] * side + z[:, None] * way) + (0.003 + size * 0.7 * up)[:, None] * out
            v = np.vstack([p, q + out * 0.004])
            brown = np.array([0.34, 0.17, 0.07]) * rng.uniform(0.7, 1.2)
            right = np.dot(np.cross(p[0] - v[12], p[1] - v[12]), out) > 0
            m.add(blender_(v), [(i, (i + 1) % 12, 12) if right else ((i + 1) % 12, i, 12) for i in range(12)], "cloth_plain", (*brown, 0.4), smooth=True)
            continue
        long, wide = rng.uniform(0.03, 0.085), rng.uniform(0.0012, 0.0022)
        bend = rng.uniform(-0.4, 0.4)
        s = np.linspace(-0.5, 0.5, 4)
        line = q + (s * long)[:, None] * way + (bend * s * s * long)[:, None] * side
        line = np.array([on_skin(f, (middle[0], float(e[1]), middle[2]), (e[0] - middle[0], 0, e[2] - middle[2]))[0] for e in line]) + out * 0.0022
        line[-1] += out * rng.uniform(0, 0.016)
        v = np.vstack([line - side * wide, line + side * wide])
        straw = np.array([0.36, 0.30, 0.13]) * rng.uniform(0.6, 1.25) if rng.random() < 0.7 else np.array([0.16, 0.24, 0.08])
        quad = [(i, i + 1, i + 5, i + 4) for i in range(3)]
        if np.dot(np.cross(v[1] - v[0], v[4] - v[0]), out) < 0:
            quad = [g[::-1] for g in quad]
        m.add(blender_(v), quad, "cloth_plain", (*straw, 0.3), smooth=True)


def blender_(p: np.ndarray) -> np.ndarray:
    return np.stack([p[:, 0], -p[:, 2], p[:, 1]], -1)


def topped(m: Fine, profile: list[tuple[float, float]], n: int, seed: int, bare: float = -9.0, torn: float = 0.012) -> None:
    """Snow on something round that was put down by hand: no two sides of it alike, and thin or gone round the angle `bare`."""
    ph = np.random.default_rng(seed).uniform(0, 6.28, 5)
    mid = float(np.mean([z for _, z in profile]))

    def warp(a: np.ndarray, z: np.ndarray) -> np.ndarray:
        return torn * (np.sin(2 * a + ph[0]) + 0.7 * np.sin(3 * a + ph[1]) + 0.45 * np.sin(7 * a + ph[2])) * np.clip((z - mid) * 60 + 0.5, 0.25, 1)
    first = len(m.verts)
    turned(m, profile, "snow", n, lambda a, z, r: np.full((len(a), 3), 0.5), warp)
    # Up and down as well: heaped on one side, sunk on the other.
    v = m.verts[first]
    inv = np.linalg.inv(m.frames[-1])
    q = v @ inv[:3, :3].T + inv[:3, 3]
    a, base = np.arctan2(q[:, 1], q[:, 0]), min(z for _, z in profile)
    much = 1 + 0.28 * np.sin(a + ph[3]) + 0.16 * np.sin(4 * a + ph[4])
    if bare > -8:
        much *= 1 - 0.95 * np.exp(-((np.angle(np.exp(1j * (a - bare))) / 0.55) ** 2))
    even = np.clip(np.hypot(q[:, 0], q[:, 1]) / (0.6 * max(x for x, _ in profile)), 0, 1)  # one height at its middle, seen from every side
    q[:, 2] = base + (q[:, 2] - base) * (1 + (much - 1) * even)
    m.verts[first] = q @ m.frames[-1][:3, :3].T + m.frames[-1][:3, 3]


def hollows(field: Field) -> object:
    """Snow is a touch darker and bluer where it was pressed in."""
    return lambda p, n: 0.72 + 0.28 * np.clip(field.at(p + n * 0.035) / 0.035, 0, 1)


def on_skin(f: Field, from_: Vec, way: Vec) -> tuple[np.ndarray, np.ndarray]:
    """Where a line from inside comes out, and which way the surface looks there."""
    d = np.asarray(way, float) / np.linalg.norm(way)
    p = np.asarray(from_, float) + np.arange(0, 0.7, 0.003)[:, None] * d
    q = p[np.argmax(f.at(p) > 0)]
    return q, f.out(q[None], 4)[0]


def coal(m: Fine, f: Field, from_: Vec, way: Vec, r: float, rng: np.random.Generator, far: bool, color: str = COAL) -> None:
    """A lump pressed into the snow."""
    q, _ = on_skin(f, from_, way)
    if far:
        m.push((q[0], -q[2], q[1]), yaw=float(rng.uniform(0, 90)))
        t = r * 0.9
        m.add(np.array([(t, 0, 0), (-t, 0, 0), (0, t, 0), (0, -t, 0), (0, 0, t), (0, 0, -t)]), [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)], "plastic", plain(color))
        m.pop()
        return
    m.push((q[0], -q[2], q[1]), yaw=float(rng.uniform(0, 360)), pitch=float(rng.uniform(0, 360)))
    lo = -r * rng.uniform(0.7, 1.05, 3)
    m.bevel_box(lo, r * rng.uniform(0.7, 1.05, 3), r * 0.55, "rubber", plain(color, "rubber"))
    m.pop()


def carrot(m: Fine, f: Field, from_: Vec, way: Vec, long: float, r: float, far: bool, droop: float = 0.0) -> None:
    q, _ = on_skin(f, from_, way)
    d = np.asarray(way, float) / np.linalg.norm(way)
    t = np.linspace(0, 1, 3 if far else 9)
    p = q + (t[:, None] * (long + 0.03) - 0.03) * d
    p[:, 1] -= droop * t**2
    rings = np.where(np.arange(len(t)) % 2, 0.93, 1.0) if not far else 1.0
    m.tube([(a[0], -a[2], a[1]) for a in p], r * (1 - 0.86 * t**1.15) * rings, "plastic", 5 if far else 9, plain(CARROT))


def stick(m: Fine, points: list[Vec], r: float, far: bool, twigs: list[list[Vec]] = [], seed: int = 0) -> None:  # noqa: B006
    """An arm: a crooked branch with a few twigs and a little snow on it; points in page axes."""
    rng = np.random.default_rng(seed)
    for k, line in enumerate([points, *twigs]):
        p = clay.smooth(line, len(line) if far else len(line) * 2 + 1)
        if not far:
            p[1:-1] += rng.normal(0, 0.004, p[1:-1].shape)
        thick = r * (1.0 if k == 0 else 0.6) * np.linspace(1.0, 0.45, len(p))
        m.tube([(a[0], -a[2], a[1]) for a in p], thick, "bark_maple", 4 if far else 6, STICK)
        if not far and k == 0:
            s = p[len(p) // 3 : -1]
            m.tube([(a[0], -a[2], a[1] + r * 0.9) for a in s], np.sin(np.linspace(0.2, 2.95, len(s))) * r * 0.95, "snow", 6)


def scarf(m: Fine, f: Field, y: float, middle: Vec, tint: tuple[float, ...], far: bool, wide: float = 0.095, thick: float = 0.022, tail: tuple[float, float, float] = (0.25, 0.42, 0.0), tilt: float = 0.0,
          stripe: tuple[float, ...] | None = None, seed: int = 0, skin: range = range(0)) -> None:
    """Knitted, wound once round the neck and hanging down in front. tail: turn from the front (radians), length, how much it drifts sideways."""
    n = 12 if far else 40
    rng = np.random.default_rng(seed)
    a = np.linspace(0, 2 * np.pi, n + 1)
    # How far out the neck reaches all round.
    r = np.min([[np.linalg.norm(on_skin(f, (middle[0], h, middle[2]), (np.sin(t), 0, np.cos(t)))[0] - np.array([middle[0], h, middle[2]])) for t in a[:-1]] for h in (y - 0.025, y, y + 0.025)], 0)
    for _ in range(2):
        r = 0.5 * r + 0.25 * np.roll(r, 1) + 0.25 * np.roll(r, -1)
    r = np.append(r, r[0])
    wob = 0.012 * np.sin(a * 3 + rng.uniform(0, 6)) + tilt * np.cos(a)

    def loop(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        t = u * 2 * np.pi
        c = (v - 0.5) * np.pi * 1.5
        out = np.interp(t, a, r) + thick * (0.2 + 1.0 * np.cos(c)) + 0.004 * np.sin(c * 6)
        h = y + wide * 0.5 * np.sin(c) * 1.05 + np.interp(t, a, wob)
        return np.stack([middle[0] + np.sin(t) * out, -(middle[2] + np.cos(t) * out), h], -1)
    m.grid(loop, n, 3 if far else 8, "wool", tint)
    if not far:
        # A little caught on top of the fold, where the shoulders are.
        for k0, k1 in ((0.05, 0.3), (0.42, 0.62), (0.7, 0.93)):
            t = np.linspace(k0, k1, 9) * 2 * np.pi
            out = np.interp(t, a, r) + thick * 0.75
            m.tube(np.stack([middle[0] + np.sin(t) * out, -(middle[2] + np.cos(t) * out), y + wide * 0.44 + np.interp(t, a, wob)], -1), np.sin(np.linspace(0.15, 3.0, 9)) * 0.021, "snow", 6)
    turn, long, drift = tail
    for which in range(1 if far else 2):
        t0, long_ = turn + which * 0.36, long * (1 - 0.35 * which)
        out, side = np.array([np.sin(t0), 0, np.cos(t0)]), np.array([np.cos(t0), 0, -np.sin(t0)])
        neck = float(np.interp(t0 % (2 * np.pi), a, r)) + thick * (1.5 - 0.5 * which)
        # Held out in front of the belly, then let go.
        belly = max(np.linalg.norm(on_skin(f, (middle[0], h, middle[2]), out)[0] - (middle[0], h, middle[2])) for h in np.linspace(max(0.05, y - long_), y, 6)) + 0.035
        w = wide * (0.92 + 0.12 * which)

        def held(u: np.ndarray, v: np.ndarray, out: np.ndarray = out, side: np.ndarray = side, neck: float = neck, long_: float = long_, belly: float = belly, w: float = w) -> np.ndarray:
            away = neck + (max(belly, neck) - neck) * np.clip(v * 2.5, 0, 1)
            q = np.array([middle[0], y, middle[2]]) + away[:, None] * out + ((u - 0.5) * w * np.clip(0.62 + v, 0, 1) + drift * v * long_ * 0.6)[:, None] * side
            q[:, 1] = y + 0.012 - v * long_
            return blender_(q)
        nu, nv = (2, 5) if far else (6, 18)
        if far:
            m.grid(lambda u, v, g=held: g(u, 1 - v), nu, nv, "wool", tint)
            continue
        band = lambda _, j, nv=nv: stripe if stripe is not None and nv - j in (3, 4, 6) else tint
        first = len(m.faces)
        x = throw(m, held, nu, nv, "wool", tint, onto=skin, hue=band, pins=lambda u, v: v < 0.06, thick=0.012, seconds=1.4, stiff=0.55, seed=seed + which)
        assert len(m.faces) > first
        # Fringe
        for u in range(nu + 1):
            p, q = x[-1, u], x[-2, u]
            down = (p - q) / max(np.linalg.norm(p - q), 1e-6) * 0.6 + (0, 0, -0.4)
            for s_ in (0, 0.5) if u < nu else (0,):
                p1 = p + (x[-1, min(u + 1, nu)] - p) * s_
                m.tube([p1 - down * 0.008, p1 + down * 0.03 + rng.normal(0, 0.003, 3), p1 + down * 0.058 + rng.normal(0, 0.006, 3)], [0.0046, 0.0044, 0.002], "wool", 3, tint, caps=False)


def body(m: Fine, f: Field, n: int, far: bool) -> None:
    lay(m, f, n, "snow", far=far, shade=hollows(f))


def snowman_a() -> Asset:
    """The proper one: father's height of care, top hat, plaid-red scarf, a wide smile, a little off plumb."""
    a = Asset("snowman_a")
    c = Sculpt((-0.62, -0.1, -0.6), (0.62, 1.6, 0.62), 0.013)
    c.blob((0, 0.0, 0), (0.38, 0.14, 0.37), k=0.12)
    c.blob((0, 0.33, 0), (0.42, 0.38, 0.41), k=0.1)
    c.blob((0.015, 0.83, 0.01), (0.315, 0.29, 0.3), k=0.05)
    c.blob((-0.01, 1.235, 0.025), (0.215, 0.205, 0.21), k=0.035)
    for at, rr, q in (((0, 0.33, 0), (0.42, 0.38, 0.41), 101), ((0.015, 0.83, 0.01), (0.315, 0.29, 0.3), 102), ((-0.01, 1.235, 0.025), (0.215, 0.205, 0.21), 103)):
        rolled(c, at, rr, q, 0.026 if q < 103 else 0.013)
    patted(c, 0.6, (0.27, 0.265), (0.005, 0.005), 9, 104)
    patted(c, 1.075, (0.165, 0.16), (0, 0.02), 7, 105)
    f = packed(c, 11, 0.007)

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(1)
        body(m, f, 260 if far else 2230, far)
        skin = range(len(m.faces))
        if not far:
            litter(m, f, (0, 0, 0), 0.08, 0.6, 24, 106)
            litter(m, f, (0.015, 0, 0.01), 0.65, 1.0, 12, 107)
        for s in (-1, 1):
            coal(m, f, (0, 1.235, 0.02), (s * 0.40, 0.24, 1), 0.021, rng, far)
        for t in np.linspace(-0.62, 0.62, 3 if far else 6):
            coal(m, f, (0, 1.235, 0.02), (t, -0.27 - 0.24 * (1 - (t / 0.62) ** 2), 1), 0.0135, rng, far)
        carrot(m, f, (0, 1.235, 0.02), (0.06, 0.0, 1), 0.17, 0.023, far, 0.012)
        for h in (0.96, 0.83, 0.69):
            coal(m, f, (0.015, h, 0), (0.02, 0, 1), 0.021, rng, far)
        scarf(m, f, 1.055, (0, 0, 0.015), plain("#8a1f22", "wool"), far, 0.1, 0.026, (0.42, 0.44, -0.06), 0.01, plain("#d9c9a0", "wool"), 2, skin)
        stick(m, [(-0.24, 0.92, 0.0), (-0.42, 1.0, 0.03), (-0.6, 1.02, 0.08), (-0.74, 1.13, 0.1)], 0.013, far, [[(-0.6, 1.02, 0.08), (-0.7, 1.0, 0.12), (-0.79, 1.03, 0.16)], [(-0.68, 1.08, 0.09), (-0.7, 1.17, 0.08)]], 3)
        stick(m, [(0.25, 0.9, 0.0), (0.44, 0.92, 0.04), (0.6, 0.87, 0.07), (0.76, 0.92, 0.1)], 0.013, far, [[(0.6, 0.87, 0.07), (0.7, 0.82, 0.1), (0.78, 0.83, 0.11)], [(0.67, 0.89, 0.08), (0.74, 0.98, 0.07)]], 4)
        # A felt hat from the dressing-up box, crushed a little.
        m.push((-0.01, -0.01, 1.393), yaw=10, roll=-9, pitch=6)
        n = 10 if far else 22
        m.lathe([(0.155, 0.0), (0.225, 0.004), (0.232, 0.013), (0.225, 0.02), (0.14, 0.02)] if not far else [(0.12, 0), (0.23, 0.01), (0.13, 0.02)], "cloth_plain", n, tint=plain("#1d1b1e", "cloth_plain"))
        m.lathe([(0.136, 0.018), (0.133, 0.06), (0.134, 0.13), (0.142, 0.2), (0.137, 0.212), (0.0, 0.206)] if not far else [(0.136, 0.018), (0.14, 0.21), (0, 0.208)], "cloth_plain", n, tint=plain("#1d1b1e", "cloth_plain"))
        m.lathe([(0.1385, 0.022), (0.1375, 0.06)], "cloth_plain", n, tint=plain("#7a1a1e", "cloth_plain"))
        if far:
            m.lathe([(0.142, 0.208), (0.1, 0.255), (0, 0.27)], "snow", n)
        else:
            topped(m, [(0.139, 0.204), (0.146, 0.222), (0.137, 0.244), (0.1, 0.262), (0.05, 0.27), (0.0, 0.271)], 20, 21, torn=0.004)
            # On the brim, heaped against the crown where the wind was and gone where somebody's sleeve went.
            topped(m, [(0.226, 0.016), (0.236, 0.03), (0.222, 0.05), (0.18, 0.066), (0.137, 0.07)], 26, 22, 2.3, 0.006)
            for t in (0.4, 0.62, 4.1):
                icicle(m, (0.228 * np.cos(t), 0.228 * np.sin(t), 0.006), 0.022 + 0.02 * (t < 0.5), 0.0036, 4)
        m.pop()
    both(a, draw, 0)
    a.solid_circle((0, 0), 0.42, 1.6)
    return a


def snowman_b() -> Asset:
    """Built in a hurry by two of them: fat, leaning back, laughing, a knitted cap with a bobble, odd arms."""
    a = Asset("snowman_b")
    c = Sculpt((-0.64, -0.1, -0.62), (0.64, 1.4, 0.64), 0.013)
    c.blob((0, 0.0, 0), (0.43, 0.14, 0.41), k=0.12)
    c.blob((0.0, 0.31, 0), (0.46, 0.36, 0.44), k=0.1)
    c.blob((-0.03, 0.75, -0.02), (0.33, 0.27, 0.32), clay.rotation(roll=8), k=0.05)
    c.blob((-0.075, 1.09, -0.045), (0.215, 0.195, 0.205), clay.rotation(pitch=8, roll=10), k=0.03)
    for at, rr, q in (((0, 0.31, 0), (0.46, 0.36, 0.44), 111), ((-0.03, 0.75, -0.02), (0.33, 0.27, 0.32), 112), ((-0.075, 1.09, -0.045), (0.215, 0.195, 0.205), 113)):
        rolled(c, at, rr, q, 0.028 if q < 113 else 0.013)
    patted(c, 0.545, (0.3, 0.29), (-0.015, -0.01), 8, 114)
    patted(c, 0.955, (0.17, 0.165), (-0.06, -0.035), 6, 115)
    c.tube([(-0.17, 1.045, 0.135, 0.012), (-0.12, 1.0, 0.16, 0.021), (-0.045, 0.985, 0.17, 0.024), (0.015, 1.005, 0.155, 0.02), (0.05, 1.05, 0.13, 0.011)], 0.01, "carve")
    f = packed(c, 23, 0.009)

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(5)
        body(m, f, 260 if far else 2400, far)
        skin = range(len(m.faces))
        if not far:
            litter(m, f, (0, 0, 0), 0.08, 0.55, 26, 116)
            litter(m, f, (-0.03, 0, -0.02), 0.6, 0.9, 12, 117)
        head = (-0.075, 1.09, -0.045)
        coal(m, f, head, (-0.42, 0.33, 1), 0.026, rng, far)
        coal(m, f, head, (0.36, 0.40, 1), 0.02, rng, far)
        carrot(m, f, head, (-0.02, 0.12, 1), 0.1, 0.027, far, -0.01)
        for h, x in ((0.86, 0.0), (0.72, -0.07), (0.45, 0.03)):
            coal(m, f, (-0.03, h, -0.02), (x, 0, 1), 0.026, rng, far, "#5a2f1a")
        scarf(m, f, 0.93, (-0.055, 0, -0.03), plain("#2f6a3c", "wool"), far, 0.085, 0.026, (-0.5, 0.33, 0.1), 0.02, plain("#d8b64a", "wool"), 6, skin)
        stick(m, [(-0.3, 0.8, 0.0), (-0.47, 0.95, 0.05), (-0.55, 1.13, 0.06), (-0.67, 1.28, 0.04)], 0.0125, far, [[(-0.55, 1.13, 0.06), (-0.52, 1.25, 0.09), (-0.54, 1.32, 0.1)], [(-0.6, 1.2, 0.05), (-0.72, 1.2, 0.07)]], 7)
        stick(m, [(0.24, 0.78, 0.0), (0.44, 0.74, 0.1), (0.6, 0.79, 0.2)], 0.0155, far, [[(0.44, 0.74, 0.1), (0.52, 0.66, 0.17)]], 8)
        m.push((-0.105, 0.055, 1.165), roll=-13, pitch=10)
        n = 10 if far else 24
        red, white = plain("#a32626", "wool"), plain("#e6e0d0", "wool")
        m.lathe([(0.2, 0.0), (0.222, 0.012), (0.226, 0.04), (0.215, 0.066), (0.195, 0.072)] if not far else [(0.2, 0), (0.226, 0.04), (0.19, 0.072)], "wool", n, tint=white)
        m.lathe([(0.2, 0.066), (0.2, 0.11), (0.178, 0.165), (0.12, 0.212), (0.03, 0.235)] if not far else [(0.2, 0.06), (0.175, 0.165), (0.03, 0.235)], "wool", n, tint=red)
        t = np.linspace(-1.2, np.pi / 2, 3 if far else 7)
        m.lathe([(0.052 * np.cos(u), 0.262 + 0.05 * np.sin(u)) for u in t], "wool", 7 if far else 12, tint=white)
        m.pop()
    both(a, draw, 0)
    a.solid_circle((0, 0), 0.45, 1.4)
    return a


def snowman_small() -> Asset:
    """The youngest one's: two balls, bottle-cap eyes, a plastic bucket."""
    a = Asset("snowman_small")
    c = Sculpt((-0.36, -0.08, -0.36), (0.36, 0.72, 0.36), 0.009)
    c.blob((0, 0.0, 0), (0.215, 0.09, 0.21), k=0.07)
    c.blob((0, 0.19, 0), (0.235, 0.215, 0.23), clay.rotation(roll=5), k=0.05)
    c.blob((0.02, 0.475, 0.015), (0.155, 0.14, 0.15), k=0.03)
    for at, rr, q in (((0, 0.19, 0), (0.235, 0.215, 0.23), 121), ((0.02, 0.475, 0.015), (0.155, 0.14, 0.15), 122)):
        rolled(c, at, rr, q, 0.012, 2.6)
    patted(c, 0.36, (0.13, 0.13), (0.01, 0.01), 6, 123)
    f = packed(c, 31, 0.007)

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(9)
        body(m, f, 170 if far else 2100, far)
        if not far:
            litter(m, f, (0, 0, 0), 0.05, 0.3, 16, 124)
        head = (0.02, 0.475, 0.015)
        coal(m, f, head, (-0.42, 0.12, 1), 0.017, rng, far, "#2a4f9a")
        coal(m, f, head, (0.45, 0.2, 1), 0.02, rng, far, "#a32020")
        carrot(m, f, head, (0.1, -0.05, 1), 0.055, 0.014, far, 0.006)
        if not far:
            for t in np.linspace(-0.4, 0.42, 5):
                coal(m, f, head, (t, -0.42 + 0.05 * np.cos(t * 9), 1), 0.0085, rng, far)
        stick(m, [(-0.18, 0.3, 0.03), (-0.31, 0.33, 0.08), (-0.4, 0.29, 0.12)], 0.008, far, [[(-0.31, 0.33, 0.08), (-0.38, 0.39, 0.1)]], 10)
        stick(m, [(0.18, 0.28, 0.03), (0.3, 0.38, 0.05), (0.37, 0.5, 0.06)], 0.007, far, [], 11)
        # A sand bucket, upside down.
        m.push((0.022, 0.0, 0.575), roll=14, pitch=4)
        n = 10 if far else 20
        blue = plain("#2458b0")
        m.lathe([(0.118, 0.0), (0.124, 0.004), (0.124, 0.016), (0.114, 0.019), (0.088, 0.15), (0.08, 0.156), (0, 0.156)] if not far else [(0.122, 0), (0.088, 0.15), (0, 0.156)], "plastic", n, tint=blue)
        if not far:
            t = np.linspace(0, np.pi, 13)
            m.tube([(0.122 * np.cos(u), -0.122 * np.sin(u) * 0.9, 0.008 - 0.07 * np.sin(u)) for u in t], 0.0032, "plastic", 5, plain("#e8e4da"))
        if far:
            m.lathe([(0.087, 0.153), (0.06, 0.19), (0, 0.203)], "snow", n)
        else:
            topped(m, [(0.085, 0.15), (0.092, 0.164), (0.084, 0.183), (0.055, 0.2), (0.0, 0.205)], 16, 125, torn=0.004)
        m.pop()
    both(a, draw, 0)
    a.solid_circle((0, 0), 0.24, 0.72)
    return a


def snowman_watching() -> Asset:
    """Alone in the park, facing the houses. Nothing about him is wrong: he only stands very straight, is very smooth, has both eyes exactly level and a little too deep, no mouth to speak of,
    and his head is bent forward by a few degrees, as one does to see better."""
    a = Asset("snowman_watching")
    c = Sculpt((-0.56, -0.1, -0.56), (0.56, 1.9, 0.6), 0.013)
    c.blob((0, 0.0, 0), (0.34, 0.14, 0.335), k=0.12)
    c.blob((0, 0.36, 0), (0.37, 0.42, 0.365), k=0.1)
    c.blob((0, 0.95, 0.0), (0.275, 0.32, 0.265), k=0.09)
    c.push((0, 1.43, 0.06), clay.rotation(pitch=-11))
    c.blob((0, 0, 0), (0.185, 0.215, 0.19), k=0.05)
    for s in (-1, 1):
        c.blob((s * 0.07, 0.035, 0.18), (0.042, 0.036, 0.05), k=0.035, mode="carve")
    eyes = [c.world((s * 0.07, 0.035, 0.137)) for s in (-1, 1)]
    head, way = c.world((0, 0, 0)), c.stack[-1][0] @ np.array([0, 0.08, 1.0])
    c.pop()
    f = packed(c, 47, 0.008)

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(12)
        body(m, f, 300 if far else 2000, far)
        for e in eyes:
            m.push((e[0], -e[2], e[1]))
            t = np.linspace(-np.pi / 2, np.pi / 2, 3 if far else 7)
            m.lathe([(0.0235 * np.cos(u), 0.0235 * np.sin(u)) for u in t], "glass_dark", 6 if far else 12, tint=(0.5, 0.5, 0.5, 0))
            m.pop()
        carrot(m, f, head, way, 0.21, 0.0195, far, 0.02)
        if not far:
            for t in np.linspace(-0.21, 0.21, 4):
                coal(m, f, head, way + np.array([t, -0.43, 0]), 0.008, rng, far)
        for h in (1.1, 0.95, 0.8, 0.65):
            coal(m, f, (0, h, 0), (0, 0, 1), 0.017, rng, far)
        scarf(m, f, 1.235, (0, 0, 0.025), plain("#3a3f4c", "wool"), far, 0.095, 0.022, (0.12, 0.5, 0.0), 0.0, None, 13, range(len(m.faces)) if not far else range(0))
        # Arms straight down, long, with too many fingers.
        for s in (-1, 1):
            stick(m, [(s * 0.22, 1.09, 0.0), (s * 0.36, 0.98, 0.04), (s * 0.44, 0.76, 0.07), (s * 0.45, 0.5, 0.12)], 0.0135, far,
                  [[(s * 0.45, 0.52, 0.12), (s * (0.45 + dx), 0.42, 0.14 + dz), (s * (0.45 + dx * 1.5), 0.33 + 0.02 * abs(dx) * 20, 0.17 + dz)] for dx, dz in ((-0.035, 0.02), (0.0, 0.03), (0.03, 0.02), (0.05, -0.01))], 14 + s)
        # An old man's hat, set dead straight.
        m.push((0, -0.085, 1.565), pitch=-5)
        n = 10 if far else 24
        felt, dark = plain("#4a4038", "cloth_plain"), plain("#1c1a1b", "cloth_plain")
        m.lathe([(0.1, -0.004), (0.2, -0.012), (0.247, 0.004), (0.252, 0.012), (0.2, 0.008), (0.14, 0.012)] if not far else [(0.1, -0.004), (0.25, 0.006), (0.14, 0.012)], "cloth_plain", n, tint=felt)
        m.lathe([(0.152, 0.008), (0.146, 0.045), (0.143, 0.09), (0.13, 0.125), (0.09, 0.138), (0.0, 0.118)] if not far else [(0.15, 0.008), (0.135, 0.12), (0, 0.125)], "cloth_plain", n, tint=felt)
        m.lathe([(0.1535, 0.012), (0.149, 0.045)], "cloth_plain", n, tint=dark)
        m.lathe([(0.134, 0.115), (0.137, 0.14), (0.12, 0.17), (0.07, 0.19), (0, 0.192)] if not far else [(0.135, 0.115), (0.12, 0.17), (0, 0.19)], "snow", n)
        if not far:
            m.lathe([(0.248, 0.008), (0.254, 0.026), (0.235, 0.046), (0.19, 0.054), (0.145, 0.05)], "snow", n)
        m.pop()
    both(a, draw, 0)
    a.solid_circle((0, 0), 0.38, 1.9)
    return a


def snowfort() -> Asset:
    """A curved wall of blocks cut with a bucket, a gap to duck through, a heap of snowballs, a hockey stick for a flag."""
    a = Asset("snowfort")
    c = Sculpt((-1.75, -0.12, -1.15), (1.75, 1.15, 1.25), 0.0185)
    rng = np.random.default_rng(17)
    # The wall runs round the front in a horseshoe; blocks in courses, higher at the corners.
    for row in range(4):
        n = 13
        for i in range(n):
            t = (i + 0.5 * (row % 2)) / (n - 1) * 3.7 - 1.85
            if abs(t) > 1.9:
                continue
            crest = 3.1 + 0.8 * (abs(abs(t) - 0.85) < 0.35) - 1.5 * (abs(t) > 1.55) - 1.3 * (abs(t) < 0.2)
            if row > crest + rng.uniform(-0.35, 0.35):
                continue
            rx, rz = 1.38, 1.0
            at = (rx * np.sin(t) + rng.normal(0, 0.012), 0.1 + row * 0.205, rz * np.cos(t) - 0.15 + rng.normal(0, 0.012))
            own = np.random.default_rng(1000 + row * 40 + i)  # what the plan of the wall draws stays as it was
            slump = own.uniform(0.2, 1.0) * max(0, row - 0.5)
            at = (at[0] * (1 + 0.012 * slump), at[1] - 0.012 * slump, at[2] * (1 + 0.012 * slump))
            c.block(at, (0.178 + own.uniform(-0.02, 0.012), 0.099 - 0.004 * slump, 0.14 - 0.012 * row), clay.rotation(yaw=np.degrees(np.arctan2(np.sin(t) / rx, np.cos(t) / rz)) + own.normal(0, 4.5), roll=own.normal(0, 2 + 2.2 * slump), pitch=own.normal(0, 2) - 3.5 * slump),
                    round_=0.017 + 0.007 * row, k=0.004)
            # Behind the joints it is one wall: no daylight between blocks.
            c.block((at[0] * 0.985, at[1] - 0.02, at[2] * 0.985), (0.2, 0.108, 0.06), clay.rotation(yaw=np.degrees(np.arctan2(np.sin(t) / rx, np.cos(t) / rz))), round_=0.03, k=0.02)
    # A bank thrown up against its foot.
    for t in np.linspace(-1.85, 1.85, 22):
        c.blob((1.5 * np.sin(t), 0.0, 1.1 * np.cos(t) - 0.14), (0.25, 0.13 + rng.uniform(-0.03, 0.04), 0.24), k=0.1)
    c.block((0.62, 0.075, 1.12), (0.17, 0.095, 0.115), clay.rotation(yaw=34, roll=17, pitch=-9), round_=0.024, k=0.03)
    c.blob((0.92, 0.0, 1.09), (0.12, 0.075, 0.09), k=0.05)
    f = packed(c, 19, 0.0055)
    cap = settled(f, 0.04, round_=0.05, lip=0.012, steep=0.8, seed=20, least=0.07, ragged=0.03, keep=lambda x, z, y: (y > 0.16) * 1.0)
    soft_ = Field(clay.blur(f.f, 5) - 0.006, f.lo, f.h)

    def draw(m: Fine, far: bool) -> None:
        body(m, soft_ if far else f, 900 if far else 3900, far)
        if not far:
            snowed(m, f, 760, cap)
        if not far:
            # The pail the blocks were cut with, one block still in it.
            m.push((-0.55, 0.05, 0.10), yaw=30, roll=94)
            blue = plain("#2c5f9c")
            m.lathe([(0.085, 0.0), (0.112, 0.21), (0.118, 0.212), (0.118, 0.224), (0.108, 0.222)], "plastic", 14, (0, 0, 0), blue)
            m.lathe([(0.0, 0.0), (0.085, 0.0)][::-1], "plastic", 14, (0, 0, 0), blue)
            m.lathe([(0.108, 0.19), (0.06, 0.2), (0.0, 0.195)], "snow", 14, (0, 0, 0))
            m.pop()
        r = np.random.default_rng(3)
        heap = [(x, y, 0.045) for x in (0.42, 0.54, 0.66) for y in (0.02, 0.14)] + [(0.48, 0.08, 0.135), (0.6, 0.08, 0.135), (0.54, 0.08, 0.22)]
        for x, y, z in heap[: 9 if not far else 3]:
            s = 0.062 * r.uniform(0.9, 1.1) * (1.5 if far else 1)
            t = np.linspace(-np.pi / 2, np.pi / 2, 4 if far else 7)
            m.push((x + r.normal(0, 0.008), y, z), yaw=r.uniform(0, 360), pitch=r.uniform(0, 40), scale=(1, r.uniform(0.88, 1), 1))
            m.lathe([(s * np.cos(u), s * np.sin(u)) for u in t], "snow", 6 if far else 11)
            m.pop()
        # Hockey stick with a red mitten on top.
        m.push((-1.08, -0.6, 0.5), roll=9, pitch=-6)
        m.box((-0.012, -0.009, 0.2), (0.012, 0.009, 0.86), "oak")
        if not far:
            m.box((-0.0125, -0.0095, 0.62), (0.0125, 0.0095, 0.84), "cloth_plain", plain("#1c1c20", "cloth_plain"))
        m.push((0, 0, 0.86))
        red = plain("#a02a2a", "wool")
        m.lathe([(0.034, -0.07), (0.037, -0.06), (0.036, -0.02), (0.043, 0.0), (0.045, 0.05), (0.036, 0.09), (0.0, 0.104)] if not far else [(0.034, -0.07), (0.045, 0.04), (0, 0.1)], "wool", 5 if far else 12, tint=red)
        if not far:
            m.tube([(0.035, 0, 0.0), (0.062, 0, 0.025), (0.068, 0, 0.05)], [0.017, 0.017, 0.009], "wool", 7, red)
        m.pop()
        m.pop()
    both(a, draw, 0)
    for t0, t1 in ((-1.85, -1.2), (-1.2, -0.5), (-0.5, 0.5), (0.5, 1.2), (1.2, 1.85)):
        o = [(1.38 * np.sin(t) * k, -(1.0 * np.cos(t) * k - 0.15)) for t, k in ((t0, 1.13), (t1, 1.13), (t1, 0.87), (t0, 0.87))]
        a.solid_poly(o, 0.85)
    return a


def make_angel(name: str, size: float, seed: int) -> Asset:
    """Pressed into the lawn. The ground picture is flat here, so the dent is built upward: a rim of pushed-up snow about 4 cm high that runs out to nothing, and inside it the
    print's floor a hair above the ground, darker where it was packed."""
    a = Asset(name)
    h = 0.0164
    x, y = np.meshgrid(np.arange(-1.15, 1.151, h), np.arange(-1.15, 1.151, h), indexing="ij")
    p = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], -1)
    shapes = [strand([(0, 0.80, 0, 0.125), (0, 0.83, 0, 0.125)]), strand([(0, 0.52, 0, 0.19), (0, 0.1, 0, 0.175), (0, -0.1, 0, 0.17)])]
    # Wings: arms swept from hip to over the shoulder; gown: legs opened and closed.
    for s in (-1, 1):
        for deg in np.linspace(-38, 36, 9):
            t = np.radians(deg)
            shapes.append(strand([(s * 0.13, 0.55, 0, 0.075), (s * (0.13 + 0.62 * np.cos(t)), 0.55 + 0.62 * np.sin(t), 0, 0.072 + 0.012 * (abs(deg) > 30))]))
        for deg in np.linspace(3, 27, 5):
            t = np.radians(deg)
            shapes.append(strand([(s * 0.07, -0.02, 0, 0.1), (s * (0.07 + 0.82 * np.sin(t)), -0.02 - 0.82 * np.cos(t), 0, 0.085)]))
    d = np.min([s(p) for s in shapes], 0).reshape(x.shape)
    rng = np.random.default_rng(seed)
    big, small = clay.noise((*x.shape, 1), 0.23, h, rng)[..., 0], clay.noise((*x.shape, 1), 0.07, h, rng)[..., 0]
    fine = clay.noise((*x.shape, 1), 0.036, h, rng)[..., 0]
    d = d + 0.022 * big + 0.013 * small + 0.005 * fine
    # Thrown up in crumbs, high where a heel or a hand pushed, almost nothing elsewhere.
    push = np.clip(0.62 + 0.75 * big + 0.45 * small + 0.3 * fine, 0.12, 1.9)
    rim = 0.042 * np.exp(-(((d - 0.032) / np.where(d < 0.032, 0.026, 0.052)) ** 2)) * push + 0.016 * np.exp(-(np.maximum(d, 0) / 0.1) ** 2)
    # Ridges left between the strokes, and the floor.
    stroke = np.zeros_like(d)
    for s in (-1, 1):
        ax, ay = x * s - 0.13, y - 0.55
        r, t = np.hypot(ax, ay), np.degrees(np.arctan2(ay, ax))
        stroke += np.clip((r - 0.12) / 0.2, 0, 1) * (np.abs(t) < 44) * (0.5 + 0.5 * np.cos(np.radians(t) * 21))
        bx, by = x * s - 0.07, -(y + 0.02)
        r2, t2 = np.hypot(bx, by), np.degrees(np.arctan2(bx, by))
        stroke += np.clip((r2 - 0.15) / 0.2, 0, 1) * (t2 > 0) * (t2 < 32) * (0.5 + 0.5 * np.cos(np.radians(t2) * 26))
    floor = 0.004 + 0.011 * stroke * (1 + 0.4 * small) + 0.003 * (1 + small)
    # The gown's middle, where the legs never went.
    k = np.clip((d + 0.012) / 0.03, 0, 1)
    k = k * k * (3 - 2 * k)
    z = floor * (1 - k) + rim * k
    out = d > 0.19
    z = np.where(out, -0.02, z - 0.012 * np.clip((d - 0.1) / 0.09, 0, 1))

    def draw(m: Fine, far: bool) -> None:
        step = 3 if far else 1
        n = x.shape[0]
        i = np.arange(0, n - step, step)
        zz, dd = z, d
        keep = lambda i_, j_: dd[i_ : i_ + step + 1, j_ : j_ + step + 1].min() < 0.17
        idx = np.arange(n * n).reshape(n, n)
        quads = [(idx[u, v], idx[u + step, v], idx[u + step, v + step], idx[u, v + step]) for u in i for v in i if keep(u, v)]
        used, q = np.unique(np.array(quads), return_inverse=True)
        v3 = np.stack([x.ravel(), y.ravel(), zz.ravel()], -1)[used] * (size, size, 1)
        v3, f3 = thin(v3, q.reshape(-1, 4), 480 if far else 4600)
        gx, gy = np.gradient(zz, h * size)
        def sample(q_: np.ndarray, w: np.ndarray) -> np.ndarray:
            c = np.clip((v3[:, :2] / size + 1.15) / h, 0, n - 1.001)
            b = c.astype(int)
            u = c - b
            return sum(w[b[:, 0] + e0, b[:, 1] + e1] * (u[:, 0] if e0 else 1 - u[:, 0]) * (u[:, 1] if e1 else 1 - u[:, 1]) for e0 in (0, 1) for e1 in (0, 1))
        nx, ny = sample(v3, gx), sample(v3, gy)
        normal = np.stack([-nx, -ny, np.ones(len(v3))], -1)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        dark = 1 - 0.22 * np.clip(-sample(v3, d) / 0.04, 0, 1)
        tint = np.concatenate([np.repeat((0.5 * dark)[f3][..., None], 3, 2), np.zeros((len(f3), 3, 1))], -1)
        m.triangles_of(v3, f3, ["snow"] * len(f3), tint, normal)
    both(a, draw, 0)
    return a


def angel() -> Asset:
    return make_angel("angel", 0.86, 41)


def angel_small() -> Asset:
    return make_angel("angel_small", 0.6, 43)


ASSETS = [snowman_a, snowman_b, snowman_small, snowman_watching, snowfort, angel, angel_small]
