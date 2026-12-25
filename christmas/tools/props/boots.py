"""Boots: six kinds, hollow, left and right, each standing, sagging in the ankle or fallen on its side. A boot is sculpted once and set down as often as it is needed (`stamp`); its sole, laces and loops are put on by hand.

The outside is sculpted, solid; rim and lining are turned inside it, rolled over its edge. All of them are cut for a foot of 0.29 m; children's are the same, smaller. Toe toward -y, sole on z = 0, the outer side of a left boot at +x.
"""

from __future__ import annotations

from functools import cache

from lying import laid, stamp
from shape import (
    Array,
    Coat,
    Field,
    Fine,
    Fn,
    Sculpt,
    Vec,
    blender,
    clay,
    lay,
    np,
    plain,
    rgb,
    settled,
    snowed,
)

KINDS = ("rubber", "pac", "work", "cowboy", "moon", "fur")
WALL = 0.0085
"""How thick a shaft is, lining and all."""
OUTLINE = ((0.116, 0.0, 0.0), (0.108, 0.020, 0.020), (0.075, 0.032, 0.031), (0.025, 0.030, 0.028), (-0.03, 0.036, 0.029), (-0.085, 0.046, 0.036), (-0.13, 0.041, 0.038), (-0.162, 0.024, 0.029), (-0.180, 0.002, 0.008))
"""The sole seen from above: y, and how far it reaches to the outer and to the inner side."""


def outline(wide: float, n: int, point: float) -> Array:
    """Its edge, counterclockwise from above. point: how much longer and narrower the toe is."""
    y, a, b = np.array(OUTLINE).T
    t = np.linspace(0, len(y) - 1, n)
    s = clay.smooth(np.stack([y, a, b], -1), n)
    del t
    toe = np.clip((-s[:, 0] - 0.08) / 0.1, 0, 1)
    y = s[:, 0] - point * toe**1.5
    a, b = (np.maximum(q, 0) * wide * (1 - 9 * point * toe) for q in (s[:, 1], s[:, 2]))
    return np.vstack([np.stack([-b, y], -1), np.stack([a, y], -1)[-2:0:-1]])


def sole(m: Fine, wide: float, thick: float, tint: tuple[float, ...], welt: tuple[float, ...] | None, n: int, point: float = 0.0, heel: float = 0.007, lugs: float = 0.004, below: bool = False) -> None:
    """Welt, edge and tread; the arch does not touch the ground. below: bars across it, for one that shows them."""
    o = outline(wide, n, point)
    k = len(o)
    mid = np.array((0.0, -0.03))
    arch = heel * np.clip(1 - np.abs((o[:, 1] - 0.018) / 0.052) ** 4, 0, 1)
    # Notched all the way round where the tread comes out at the side.
    notch = lugs * (np.arange(k) % 2)
    ring = lambda grow, z: np.c_[mid + (o - mid) * (1 + grow / 0.09)[:, None], np.broadcast_to(z, k)]
    one = np.ones(k)
    rows = [ring(-notch * 1.3, arch), ring(one * 0.0015, np.maximum(arch, 0.004) + 0.005), ring(one * 0.0015, thick - 0.006), ring(one * 0.0028, thick - 0.004), ring(one * 0.0028, thick), ring(-one * 0.012, thick + 0.0015)]
    v = np.vstack(rows)
    f = [(j * k + i, j * k + (i + 1) % k, (j + 1) * k + (i + 1) % k, (j + 1) * k + i) for j in range(len(rows) - 1) for i in range(k)]
    m.add(v, f[: 3 * k], "rubber", tint)
    m.add(v, f[3 * k :], "rubber", welt or tint, smooth=True)
    m.add(rows[0], [range(k)[::-1]], "rubber", tuple(q * 0.8 for q in tint[:3]) + (0.0,))
    if below:
        reach = lambda y: np.interp(-y, -np.array(OUTLINE)[:, 0], np.array(OUTLINE)[:, 1:].min(1)) * wide * 0.8
        for y in (0.096, 0.08, 0.064, -0.045, -0.064, -0.083, -0.102, -0.121, -0.14):
            w = reach(y)
            m.box((-w, y - 0.0052, -0.0035), (w, y + 0.0052, 0.001), "rubber", tint, skip="t")


def shaft_line(tall: float, sag: float, fat: float) -> list[Vec]:
    """The leg of a boot, page axes and radius. sag: from 0, standing, to 1, folded over at the ankle."""
    p = [(0, 0.075, -0.052, 0.044 * fat), (0, 0.125, -0.056 - 0.012 * sag, 0.0415 * fat)]
    for q in (0.42, 0.7, 1.0):
        y = 0.125 + (tall - 0.125) * q
        p.append((0.045 * sag * q**1.5, y - 0.055 * sag * q, -0.060 + 0.055 * sag * q**1.4, (0.0445 + 0.0095 * q) * fat))
    return p


def shell(kind: str, tall: float, sag: float) -> tuple[Field, list[Coat], list[Vec], Fn]:
    """The outside of the upper: a foot, an instep, a leg, its paints, the leg's own line, and where its open end is."""
    fat = {"moon": 1.34, "fur": 0.98, "cowboy": 0.94, "work": 0.95, "pac": 1.06}.get(kind, 1.04)
    wide = {"moon": 1.25, "cowboy": 0.86, "fur": 0.9, "pac": 1.06}.get(kind, 1.0)
    h = 0.0046
    c = Sculpt((-0.095, 0.0, -0.17), (0.135, tall + 0.07, 0.235), h)
    r = lambda q: q * wide
    c.limb([(0, 0.050, -0.075, r(0.037)), (0, 0.050, -0.03, r(0.035)), (0.003, 0.047, 0.035, r(0.038)), (0.004, 0.044, 0.09, r(0.043)), (0.0, 0.040, 0.13, r(0.036)), *([(-0.002, 0.034, 0.17, 0.022)] if kind == "cowboy" else [])], 0.02)
    if kind != "cowboy":  # A toe box is square in front and low.
        c.blob((-0.001, 0.036, 0.132), (r(0.037), 0.028, 0.036), k=0.02)
    c.limb([(0, 0.105, -0.045, 0.042 * wide), (0, 0.086, 0.012, 0.036 * wide), (0.002, 0.062, 0.062, 0.031 * wide)], 0.035)
    line = shaft_line(tall, sag, fat)
    c.limb(line, 0.022)
    x, y, z = c.axes()
    top = line[-1]
    way = np.array(line[-1][:3]) - np.array(line[-2][:3])
    way /= np.linalg.norm(way)
    end = np.array(top[:3])

    def over(p: Array) -> Array:
        """How far past the end of the leg, square to it; a cowboy's dips in front and behind."""
        d = np.where(np.linalg.norm(p - end, axis=1) < 0.1, (p - end) @ way, -1.0)  # A leg folded over must not have its foot cut off by the same stroke.
        return d + (dip(np.arctan2(p[:, 0] - end[0], p[:, 2] - end[2])) * np.clip(np.hypot(p[:, 0] - end[0], p[:, 2] - end[2]) / 0.045, 0, 1) if kind == "cowboy" else 0)
    gone = (x - top[0]) * way[0] + (y - top[1]) * way[1] + (z - top[2]) * way[2]
    gone = np.where((x - top[0]) ** 2 + (y - top[1]) ** 2 + (z - top[2]) ** 2 < 0.01, gone, -1.0)
    if kind == "cowboy":
        gone = gone + dip(np.arctan2(x - top[0], z - top[2])) * np.clip(np.hypot(x - top[0], z - top[2]) / 0.045, 0, 1)
    # Folds: across the front of the ankle and across the ball, where every step bends it.
    deep = {"rubber": 0.0030, "moon": 0.0, "cowboy": 0.0026, "fur": 0.0036, "pac": 0.0024}.get(kind, 0.0026) * (1 + 1.2 * sag)
    for at, amount, wave in (((0.13, 0.012), 1.0, 150), ((0.078, 0.082), 0.55, 170)):
        d = (y - at[0]) * 0.75 - (z - at[1]) * 0.66
        near = np.exp(-(((y - at[0]) / 0.034) ** 2 + ((z - at[1]) / 0.05) ** 2))
        c.f = c.f + (deep * amount * np.sin(d * wave + 9 * x) * near).astype(np.float32)
    if kind == "moon":  # Quilted: soft rolls one above the other.
        c.f = c.f + (0.0048 * np.abs(np.sin((y - 0.03) * np.pi / 0.042)) ** 0.6 - 0.0048).astype(np.float32) * np.clip((0.1 - z) / 0.05, 0, 1)
    if kind == "rubber":  # A thicker rim, a rand round the foot, a strip up the heel.
        c.f = c.f - (0.0024 * (np.abs(gone + 0.012) < 0.010) + 0.0020 * (y < 0.047)).astype(np.float32)
    if kind == "pac":
        c.f = c.f - (0.0034 * (y < 0.074 + 0.014 * np.clip((z - 0.03) / 0.05, 0, 1) + 0.012 * np.clip((-0.05 - z) / 0.04, 0, 1))).astype(np.float32)
    c.f = np.maximum(c.f, gone.astype(np.float32))
    c.f = np.maximum(c.f, (0.021 - y).astype(np.float32))
    coats: list[Coat] = []
    if kind == "pac":
        coats.append(Coat(lambda p: p[:, 1] - 0.0745 - 0.014 * np.clip((p[:, 2] - 0.03) / 0.05, 0, 1) - 0.012 * np.clip((-0.05 - p[:, 2]) / 0.04, 0, 1), "plastic", rgb("#241a14"), 0.012))
    if kind == "moon":
        coats.append(Coat(lambda p: np.abs(p[:, 1] - tall * 0.66) - 0.021, "plastic", rgb("#d8d6d0"), 0.02))
    coats.append(Coat(lambda p: -0.0042 - over(p), "lace", (0, 0, 0), 0.02))  # The lid: taken off again in `boot`.
    return c.field(), coats, line, over


def dip(t: Array) -> Array:
    return 0.021 * np.cos(2 * t)


LINING = {"pac": "#a9a393", "moon": "#4c4a55", "fur": "#b5a78f", "cowboy": "#7c5a3a", "work": "#4a3626"}


def collar(m: Fine, kind: str, line: list[Vec], mat: str, tint: tuple[float, ...], n: int = 14) -> None:
    """What one sees from above: the rim, rolled over, the lining, and a dark foot at its end."""
    q = clay.smooth(line, 13)
    end, r = q[-1][:3], q[-1][3]
    way = q[-1][:3] - q[-2][:3]
    way /= np.linalg.norm(way)
    wool, own = plain(LINING.get(kind, "#8d8676"), "wool"), tint
    # How far out from the leg's own skin, how far up, and what of.
    rows = {
        "pac": [(0.0010, -0.006, own, mat), (0.0014, 0.001, own, mat), (-0.0010, 0.002, wool, "wool"), (0.0008, 0.012, wool, "wool"), (-0.0025, 0.019, wool, "wool"), (-0.0085, 0.016, wool, "wool")],
        "fur": [(0.0010, -0.043, wool, "wool"), (0.0100, -0.038, wool, "wool"), (0.0125, -0.022, wool, "wool"), (0.0115, -0.005, wool, "wool"), (0.0050, 0.007, wool, "wool"), (-0.0070, 0.004, wool, "wool")],
    }.get(kind, [(0.0008, -0.009, own, mat), (0.0022, -0.006, own, mat), (0.0022, -0.001, own, mat), (-0.0010, 0.0025, own, mat), (-0.0055, 0.0015, own, mat), (-0.0080, -0.005, wool, "wool")])
    rng = np.random.default_rng(4)
    t = np.arange(n) / n * 2 * np.pi
    rings, look = [], []
    for k, (out, up, col, stuff) in enumerate(rows):
        x = np.cross((0, 0, 1.0), way) if abs(way[2]) < 0.9 else np.array((1.0, 0, 0))
        x /= np.linalg.norm(x)
        w = np.cross(x, way)
        rough = rng.uniform(-0.0028, 0.0028, (n, 2)) if kind == "fur" and 0 < k < 5 else np.zeros((n, 2))
        a = end + way * up
        ring = a + (r + out + rough[:, 0])[:, None] * (np.sin(t)[:, None] * x + np.cos(t)[:, None] * w) + rough[:, 1:] * way
        if kind == "cowboy":
            ring = ring - dip(np.arctan2(ring[:, 0] - end[0], ring[:, 2] - end[2]))[:, None] * way
        rings.append(ring)
        look.append((col, stuff))
    for i, dark in ((8, 0.6), (3, 0.24)):
        way_ = q[i + 1][:3] - q[i - 1][:3]
        way_ /= np.linalg.norm(way_)
        x = np.cross((0, 0, 1.0), way_)
        x /= np.linalg.norm(x)
        w = np.cross(x, way_)
        rings.append(q[i][:3] + (q[i][3] - WALL) * (np.sin(t)[:, None] * x + np.cos(t)[:, None] * w))
        look.append((tuple(v * dark for v in wool[:3]) + (0.0,), "wool"))
    v = blender(np.vstack(rings))
    for k in range(len(rings) - 1):
        c = np.vstack([np.tile(look[k + 1][0] if k < len(rows) else look[k][0], (n, 1)), np.tile(look[k + 1][0], (n, 1))])
        run = np.stack([np.tile(t * r, 2), np.repeat((0.0, 0.02), n)], -1)
        m.add(np.vstack([v[k * n : (k + 1) * n], v[(k + 1) * n : (k + 2) * n]]), [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], look[k + 1][1], c, run, smooth=True)
    m.add(v[-n:], [range(n)], "wool", (0.05, 0.045, 0.04, 0.0))


STUFF = {"rubber": "plastic", "moon": "plastic", "cowboy": "paint", "work": "paint", "pac": "paint", "fur": "cloth_plain"}


@cache
def boot(kind: str, colour: str, tall: float, sag: float = 0.0, snowy: bool = False, below: bool = False, near: int = 250) -> Fine:
    """One left boot in a mesh of its own."""
    f, coats, line, _ = shell(kind, tall, sag)
    m = Fine()
    mat = STUFF[kind]
    base = rgb(colour, mat)

    def grime(p: Array, n: Array) -> Array:  # Darker where it is wet above the welt, and in the folds.
        return np.clip(0.70 + 0.3 * np.clip((p[:, 1] - 0.03) / 0.05, 0, 1) + 9 * np.clip(f.at(p - n * 0.006) + 0.0055, -0.012, 0.01), 0.55, 1.08)
    lay(m, f, near, mat, base, coats, shade=grime)
    lid = {i for i, q in enumerate(m.mats) if q == "lace"}
    m.faces, m.uvs, m.tints, m.mats, m.smooth, m.normals = ([q for i, q in enumerate(w) if i not in lid] for w in (m.faces, m.uvs, m.tints, m.mats, m.smooth, m.normals))
    collar(m, kind, line, mat, (*base, 0.0))
    heel = {"cowboy": 0.030, "fur": 0.012, "work": 0.010}.get(kind, 0.007)
    dark, pale = plain("#17120f", "rubber"), plain({"work": "#8a6a3e", "moon": "#d8d4ca", "fur": "#5b4632"}.get(kind, "#2a221c"), "rubber")
    wide = {"moon": 1.24, "cowboy": 0.84, "fur": 0.9, "pac": 1.1}.get(kind, 1.03)
    sole(m, wide, 0.026, pale if kind in ("moon", "fur") else dark, pale if kind in ("work", "pac") else None, 9, 0.022 if kind == "cowboy" else 0.0, 0.007 if kind != "cowboy" else 0.004, 0.0 if kind in ("cowboy", "fur") else 0.004, below)
    top, prev = np.array(line[-1][:3]), np.array(line[-2][:3])
    way = (top - prev) / np.linalg.norm(top - prev)

    def on(x: float, y: float, z: float, out: float = 0.0022) -> Array:
        """The spot on the boot nearest to a place, a little over it."""
        p = f.rest(np.array([(x, y, z)]), 14)
        return (p + f.out(p) * out)[0]
    if kind in ("pac", "work"):
        # Laced over its tongue, hooks and all, the ends hanging.
        cord = plain({"pac": "#c8b88a", "work": "#b88a34"}[kind], "cloth_plain")
        rows = 5 if kind == "pac" else 6
        lo, hi = (0.092, tall - 0.02) if kind == "pac" else (0.074, tall - 0.012)
        left, right = [], []
        for i in range(rows):
            y = lo + (hi - lo) * i / (rows - 1)
            z = 0.055 - 0.045 * np.clip((y - 0.07) / 0.06, 0, 1) + (0.03 if y < 0.08 else 0)
            left.append(on(-0.0165, y, z + 0.012))
            right.append(on(0.0165, y, z + 0.012))
        for i in range(rows):
            for a, b in (((left[i], right[i + 1]), (right[i], left[i + 1])) if i < rows - 1 else ()):
                mid = (a + b) / 2
                m.tube(blender(np.array([a, on(*(mid + (0, 0, 0.004)), 0.0034), b])), 0.0021, "cloth_plain", 3, cord, caps=False)
            for q in (left[i], right[i]):
                w = f.out(q[None])[0]
                u = np.cross(w, (0, 1.0, 0))
                u *= 0.0038 / np.linalg.norm(u)
                a = np.arange(6) / 6 * 2 * np.pi
                ring = blender(q - w * 0.0008 + np.cos(a)[:, None] * u + np.sin(a)[:, None] * np.cross(w, u))
                m.add(ring if np.cross(ring[1] - ring[0], ring[2] - ring[0]) @ blender(w) > 0 else ring[::-1], [range(6)], "metal", plain("#b09a62", "metal"))
        for q, s in ((left[-1], -1), (right[-1], 1)):
            ends = clay.smooth([tuple(q), tuple(q + (s * 0.014, 0.004, 0.014)), tuple(on(s * 0.036, q[1] - 0.05, 0.02, 0.003)), tuple(on(s * 0.043, q[1] - 0.095, 0.01, 0.003))], 7)
            m.tube(blender(ends), 0.0021, "cloth_plain", 3, cord, caps=False)
    if kind in ("pac", "cowboy", "work"):
        # Loops to pull it on by: one behind, or one at each side.
        for x, z in (((0.0, -1.0),) if kind != "cowboy" else ((-1.0, 0.0), (1.0, 0.0))):
            side = np.array((x, 0, z))
            r = line[-1][3]
            a = top + side * (r + 0.0015) - way * (0.05 if kind == "cowboy" else 0.035)
            b = top + side * (r + 0.002) + way * (0.016 if kind == "cowboy" else 0.018)
            d = top + side * (r - WALL - 0.002) - way * 0.028
            run = np.array([a, a * 0.3 + b * 0.7, b, b * 0.45 + d * 0.55 + side * 0.001, d])
            across = np.cross(way, side) * 0.0105
            v = np.vstack([run - across, run + across])
            q = [(i, i + 1, 6 + i, 5 + i) for i in range(4)]
            for turn in (1, -1):
                m.add(blender(v), [w[::turn] for w in q], "cloth_plain", plain("#5a4630" if kind != "cowboy" else "#8a5a34", "cloth_plain"), smooth=True)
    if kind == "moon":
        # A cord wound round the ankle and tied.
        t = np.linspace(0, 2 * np.pi, 13)
        r = line[1][3]
        q = np.array([on((r + 0.008) * np.sin(u), 0.105 + 0.012 * np.cos(u), -0.052 + (r + 0.02) * np.cos(u), 0.003) for u in t])
        m.tube(blender(q), 0.0032, "cloth_plain", 4, plain("#d8d6d0", "cloth_plain"), caps=False)
        for s in (-1, 1):
            e = np.array([q[0], q[0] + (s * 0.03, 0.012, 0.014), q[0] + (s * 0.034, -0.012, 0.012), q[0]])
            m.tube(blender(e), 0.003, "cloth_plain", 4, plain("#d8d6d0", "cloth_plain"), caps=False)
    if kind == "fur":  # A zip up the inner side.
        q = np.array([on(-0.07, y, -0.045, 0.0008) for y in np.linspace(0.05, tall - 0.055, 6)])
        m.tube(blender(q), 0.0022, "metal", 4, plain("#a89a78", "metal"), caps=False)
    if snowy:  # What it brought along, on the toes and the instep.
        w = settled(f, 0.017, round_=0.02, lip=0.0, steep=1.3, seed=5, keep=lambda x, z, y: np.clip((z - 0.028) / 0.02, 0, 1) * (y < 0.105), ragged=0.012, sink=0.006)
        snowed(m, f, 70, w)
    if heel > 0.012:  # Up on its heel: all that stands behind the ball goes up with it.
        def lift(y: Array) -> Array:
            t = np.clip((y + 0.07) / 0.115, 0, 1)
            return heel * t * t * (3 - 2 * t)
        got = Fine()
        got.normals = []
        stamp(got, m, lambda v: v + np.stack([0 * v[:, 0], 0 * v[:, 0], lift(v[:, 1])], -1))
        got.normals = m.normals
        # The heel itself, raked in behind.
        y0, y1, w = 0.052, 0.110, 0.030
        lo = np.array([(-w * 0.8, y0 - 0.002, 0), (w * 0.8, y0 - 0.002, 0), (w * 0.66, y1 - 0.012, 0), (-w * 0.66, y1 - 0.012, 0)])
        hi = np.array([(-w, y0 - 0.006, heel + 0.006), (w, y0 - 0.006, heel + 0.006), (w * 0.72, y1, heel + 0.006), (-w * 0.72, y1, heel + 0.006)])
        got.add(np.vstack([lo, hi]), [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (3, 2, 1, 0)], "rubber", dark)
        return got
    return m


@cache
def fallen(kind: str, colour: str, tall: float, side: int = 1) -> Fine:
    """The same on its side, its leg gone flat by its own weight. side: 1, on its outer side."""
    b = boot(kind, colour, tall, 0.35, False, True)

    def flat(v: Array) -> Array:
        k = np.clip((v[:, 2] - 0.10) / 0.14, 0, 1) * 0.42
        w = v.copy()
        mid = 0.012 * np.clip((v[:, 2] - 0.1) / 0.2, 0, 1)
        w[:, 0] = mid + (v[:, 0] - mid) * (1 - k)
        w[:, 1] = v[:, 1] + (v[:, 1] - 0.05) * k * 0.3
        w[:, 0] += side * 0.02 * np.clip((v[:, 2] - 0.12) / 0.16, 0, 1) ** 1.3
        return w
    return laid(b, (side, 0, 0), 0.004, flat)


def low(m: Fine, colour: str, sole_: str, tall: float) -> None:
    """From far away: a leg and a foot."""
    t, d = plain(colour), plain(sole_, "rubber")
    m.tube([(0, 0.05, 0.05), (0, 0.055, tall)], [0.045, 0.054], "plastic", 6, t)
    m.box((-0.042, -0.17, 0.02), (0.042, 0.1, 0.085), "plastic", t, skip="b")
    m.box((-0.045, -0.178, 0.0), (0.045, 0.112, 0.022), "rubber", d, skip="bt")


__all__ = ["KINDS", "boot", "fallen", "low"]
