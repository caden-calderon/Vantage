"""Small things that several rooms of the retired teachers' house share: their two hands, paper in all its states, the electric candles, lace, flowered curtains, lamps, an easy chair."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from cahand import penned
from cawalls import BRASS, BRASS_C
from drape import fall, rounder
from kit import Asset, Mesh, Tint, srgb
from prints import hang
from small import aimed, cable, pad, write
from things import at, dim, lean, light_bulb, quad, rounded
from walls import on

Rng = np.random.Generator
INK, PENCIL, RED = srgb("#1c2644", "paper"), srgb("#4a4844", "paper"), srgb("#a02a24", "paper")
PAGE, CREAM_, BLUE_, MANILA = srgb("#e6dfca", "trim"), srgb("#d9cba6", "trim"), srgb("#bcc8d2", "trim"), srgb("#c9ac74", "trim")
"""Paper that must be light: `paper` ends at a mid grey, so this lies on `trim`."""
IVORY = srgb("#ece2ca", "plastic")
LACE: Tint = (0.62, 0.60, 0.53, 0)
CORD = "#5a4632"
"""Old brown flexes, woven."""


def hers(p: Mesh, text: str, x: float, z: float, tall: float, y: float = -0.0008, seed: int = 0, tint: Tint = INK, pen: float = 0.085, middle: bool = False) -> None:
    """Round, upright, blue-black: the hand in which thirteen hundred children learnt to write."""
    penned(p, text, x, z, tall, tint, y, pen, 0.03, np.random.default_rng(seed), "paper", middle)


def his(p: Mesh, text: str, x: float, z: float, tall: float, y: float = -0.0008, seed: int = 0, middle: bool = False) -> None:
    """Pencil, small square figures."""
    write(p, text, x, z, tall, PENCIL, y, 0.075, 0.015, np.random.default_rng(seed + 50), "paper", middle)


def lines(p: Mesh, x0: float, x1: float, z: float, n: int, step: float, rng: Rng, tint: Tint = INK, y: float = -0.0008, thick: float = 0.0009) -> None:
    """Handwriting too small to be read: words along lines, each a wavering stroke, broken where words end."""
    v, f = [], []
    for k in range(n):
        x, zz = x0 + (0.012 if k == 0 else 0), z - k * step
        end = x1 - float(rng.uniform(0, 0.25 if k < n - 1 else 0.6)) * (x1 - x0)
        while x < end - 0.006:
            w = min(float(rng.uniform(0.007, 0.024)), end - x)
            m = max(1, round(w / 0.0055))
            a = np.linspace(x, x + w, m + 1)
            up = np.where(np.arange(m + 1) % 2, 1, -1) * step * 0.13 * rng.uniform(0.6, 1.5, m + 1)
            base = len(v)
            v += [(q, y, zz + u - thick) for q, u in zip(a, up, strict=True)] + [(q, y, zz + u + thick) for q, u in zip(a, up, strict=True)]
            f += [(base + i, base + i + 1, base + m + 2 + i, base + m + 1 + i) for i in range(m)]
            x += w + 0.004
    if v:
        p.add(np.array(v), f, "paper", tint)


def letter(p: Mesh, w: float, h: float, rng: Rng, tint: Tint = PAGE, ink: Tint = INK, n: int = 0, y: float = 0.0, fold: bool = True) -> None:
    """One written sheet, upright, middle at the origin, facing -y; a crease across it."""
    if fold:
        d = float(rng.uniform(0.002, 0.005))
        for z0, z1, a, b in ((-h / 2, -h / 6, d * 0.2, d), (-h / 6, h / 6, d, 0.0), (h / 6, h / 2, 0.0, d * 0.8)):
            q = [(-w / 2, y - a, z0), (w / 2, y - a, z0), (w / 2, y - b, z1), (-w / 2, y - b, z1)]
            p.poly(q, "trim", dim(tint, 1.0 if z0 != -h / 6 else 0.97))
            p.poly([(u, v + 0.0006, w_) for u, v, w_ in q[::-1]], "trim", dim(tint, 0.92))
        y -= d
    else:
        quad(p, -w / 2, -h / 2, w / 2, h / 2, "trim", tint, y)
    step = 0.0085
    lines(p, -w * 0.42, w * 0.42, h / 2 - 0.02, n or max(3, round((h - 0.045) / step)), step, rng, ink, y - 0.0012)


def envelope(p: Mesh, w: float = 0.16, h: float = 0.105, tint: Tint = CREAM_, *, back: bool = False, stamp: str = "", rng: Rng | None = None, thick: float = 0.0016) -> None:
    """Upright, middle at the origin, facing -y. back: its flap toward one; else an address in three lines and a stamp."""
    p.box((-w / 2, -thick, -h / 2), (w / 2, 0, h / 2), "trim", tint)
    if back:
        y = -thick - 0.0005
        p.poly([(-w / 2, y, h / 2), (0, y, -h * 0.08), (w / 2, y, h / 2)][::1], "trim", dim(tint, 1.05))
        for s in (-1, 1):
            a, b = (s * w / 2, h / 2), (0.0, -h * 0.08)
            n = np.array([-(b[1] - a[1]), b[0] - a[0]]) / math.hypot(b[0] - a[0], b[1] - a[1]) * 0.0006
            q = [(a[0] - n[0], y - 0.0002, a[1] - n[1]), (b[0] - n[0], y - 0.0002, b[1] - n[1]), (b[0] + n[0], y - 0.0002, b[1] + n[1]), (a[0] + n[0], y - 0.0002, a[1] + n[1])]
            p.poly(q if s > 0 else q[::-1], "trim", dim(tint, 0.7))
        return
    y = -thick - 0.0004
    lines(p, -w * 0.12, w * 0.40, 0.0, 3, 0.014, rng or np.random.default_rng(3), INK, y, 0.0010)
    if stamp:
        with at(p, (w / 2 - 0.020, y, h / 2 - 0.021)):
            quad(p, -0.0125, -0.0145, 0.0125, 0.0145, "trim", dim(PAGE, 1.05))
            hang(p, "prints", stamp, 0.021, 0.025, -0.0004)


def sheaf(p: Mesh, n: int, rng: Rng, w: float = 0.16, d: float = 0.11, h: float = 0.0, tints: Sequence[Tint] = (PAGE, CREAM_, BLUE_), band: str = "") -> float:
    """Envelopes and letters in a pile, lying on z 0, each a little askew; band: tied round with a ribbon of that colour. Gives its height."""
    t = h / n if h else 0.0042
    for i in range(n):
        k = 0.88 + 0.12 * float(rng.random())
        with at(p, (float(rng.normal(0, 0.003)), float(rng.normal(0, 0.003)), i * t), float(rng.normal(0, 2.2))):
            c = dim(tints[int(rng.integers(len(tints)))], float(rng.uniform(0.9, 1.03)))
            p.box((-w * k / 2, -d * k / 2, 0.0003), (w * k / 2, d * k / 2, t), "trim", c, skip="b" if i else "")
    z = n * t
    if band:
        c = srgb(band, "cloth_plain")
        e = 0.0012
        for a, b, x, y in ((0.0045, d / 2 + 0.002, 0, 1), (w / 2 + 0.002, 0.0045, 1, 0)):
            p.box((-a, -b, 0.0), (a, b, z + e), "cloth_plain", c, skip="b")
            del x, y
        for s in (-1, 1):  # a bow, pressed flat
            q = np.linspace(0, 2 * math.pi, 12)
            p.tube(np.c_[s * (0.016 - 0.016 * np.cos(q)), 0.009 * np.sin(q) * (1 - 0.3 * np.cos(q)), z + 0.004 + 0.003 * np.sin(q / 2)], 0.0019, "cloth_plain", 6, c, caps=False)
            p.tube([(0, 0, z + 0.003), (s * 0.02, -0.018, z + 0.003), (s * 0.026, -0.034, z + 0.002)], [0.002, 0.0022, 0.0018], "cloth_plain", 6, c)
    return z


def electric_candle(a: Asset, x: float, y: float, z: float, way: Sequence[Sequence[float]], string: int, side: str = "S", lit: bool = True) -> None:
    """On a sill, as `House.candle` has it from outside: ivory plastic, a drip that never ran, a C7. way: its flex from the foot down to its socket, plan and height over the floor."""
    p = a.near
    with at(p, (x, y, z)):
        base = [(0.0, 0.0), (0.037, 0.0), (0.0375, 0.004), (0.036, 0.008), (0.026, 0.0115), (0.0165, 0.018), (0.0125, 0.028), (0.0112, 0.036), (0.0112, 0.128), (0.0128, 0.133), (0.0132, 0.140), (0.0135, 0.152), (0.0125, 0.158), (0.0105, 0.160), (0.0105, 0.172), (0.0004, 0.1725)]
        p.lathe(base, "plastic", 20, tint=IVORY)
        for q, long in ((0.6, 0.035), (3.9, 0.052)):  # wax that never ran
            c, s = math.cos(q), math.sin(q)
            p.tube([(0.0118 * c, 0.0118 * s, 0.152), (0.0126 * c, 0.0126 * s, 0.140), (0.0118 * c, 0.0118 * s, 0.152 - long)], [0.002, 0.0026, 0.0014], "plastic", 6, IVORY)
        if lit:
            a.bulb("candle", "white", (0, 0, 0.170), (0, 0, 1), string=string)
    if way:
        cable(p, [(x + 0.035, y, z + 0.006), *way], 0.0021, srgb("#d8cfb8", "plastic"), 5, 3)
    del side


def cloth_panel(p: Mesh, x0: float, x1: float, z0: float, z1: float, mat: str, tint: Tint | np.ndarray, *, full: float = 1.8, tied: float | None = None, tie_to: float = 0.0, seed: int = 0, deep: float = 0.024, fold: float = 0.085, mm: float = 1.5, both: bool = True, cell: float = 0.042) -> None:
    """One curtain hanging in the frame that is current (x along the wall, the room toward -y), fallen as drape.curtain has it, but as one thin sheet with its other side and no edge: a window has two, and there are many windows."""
    span = abs(x1 - x0)
    folds = max(3, round(span / fold))
    nu, nv = max(folds * 5, round(span * full / cell)), max(8, round((z1 - z0) / 0.13))
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    rng = np.random.default_rng(seed)
    even = np.interp(u[0], np.linspace(0, 1, folds + 1), np.r_[0, np.sort(np.linspace(0, 1, folds + 1)[1:-1] + rng.normal(0, 0.16 / folds, folds - 1)), 1])
    wave = np.sin(even * folds * 2 * math.pi + rng.uniform(0, 6))
    q = np.stack([x0 + (x1 - x0) * np.broadcast_to(even, u.shape), -deep * wave * (0.6 + 0.4 * np.sin(v * 2.2 + 0.5)), z0 + (z1 - z0) * v], -1)
    rest = np.stack([u * span * full, v * (z1 - z0)], -1)
    pins = v > 1 - 1e-6
    if tied is not None:
        band = np.abs(z0 + (z1 - z0) * v - tied) < 0.55 * (z1 - z0) / nv
        way = np.clip(1 - np.abs(q[..., 2] - tied) / (z1 - z0) * 1.6, 0, 1)
        q[..., 0] = q[..., 0] * (1 - 0.8 * way) + (tie_to + (q[..., 0] - (x0 + x1) / 2) * 0.16) * 0.8 * way
        q[band, 0] = tie_to + (np.broadcast_to(even, u.shape)[band] - 0.5) * 0.085
        q[band, 1] = -0.026 + 0.022 * np.broadcast_to(wave, u.shape)[band]
        pins = pins | band
    x = fall(q, rest, pins, wall=0.03, seconds=1.5, stiff=0.12, rounds=10, seed=seed)
    x, rest = rounder(x, rest, mm=max(mm, 3.0) if mat == "curtain" else mm, most=4)  # thin white cotton forgives more: light comes through it from both sides
    ny, nx = x.shape[:2]
    f = [(j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i) for j in range(ny - 1) for i in range(nx - 1)]
    way_ = np.cross(np.gradient(x, axis=1), np.gradient(x, axis=0))
    way_ /= np.maximum(np.linalg.norm(way_, axis=-1, keepdims=True), 1e-9)
    p.add((x + way_ * 0.0008).reshape(-1, 3), f, mat, tint, rest.reshape(-1, 2), True)
    if both:
        p.add((x - way_ * 0.0008).reshape(-1, 3), [(g[0], g[3], g[2], g[1]) for g in f], mat, tint, rest.reshape(-1, 2), True)


def curtains(p: Mesh, side: str, x: float, y: float, half: float, z0: float, z1: float, mat: str, tint: Tint, *, tied: float | None = None, seed: int = 0, reach: float = 0.13, full: float = 1.7, share: float = 0.52, rod: bool = True, mm: float = 1.5, both: bool = True, cell: float = 0.042) -> None:
    """A pair before a window whose middle is at x, y of the plan, on a wooden rod with turned ends; tied back at the height given, or drawn aside to `share` of their half."""
    with on(p, side, x, y):
        w = half + reach
        with at(p, (0, -0.075, 0)):
            for s in (-1, 1):
                a, b = (-w, -w + (w + 0.02) * (1.0 if tied else share)) if s < 0 else (w - (w + 0.02) * (1.0 if tied else share), w)
                cloth_panel(p, a, b, z0, z1 - 0.035, mat, tint, tied=tied, tie_to=s * (half + 0.075), seed=seed * 2 + (s > 0), full=full, mm=mm, both=both, cell=cell)
                if tied:
                    c = np.linspace(0, 2 * math.pi, 15)
                    p.tube(np.c_[s * (half + 0.075) + 0.056 * np.cos(c), -0.026 + 0.036 * np.sin(c), tied - 0.006 + 0.010 * np.cos(c) * -s], 0.0055, "cloth_plain", 7, dim(tint, 0.8) if mat != "lace" else srgb("#d8ccb0", "cloth_plain"), caps=False)
        if rod:
            wood = (0.5, 0.42, 0.4, 0.1)
            p.tube([(-w - 0.03, -0.075, z1), (w + 0.03, -0.075, z1)], 0.0105, "walnut", 12, wood, caps=False)
            for s in (-1, 1):
                with aimed(p, (s * (w + 0.03), -0.075, z1), (s, 0, 0)):
                    p.lathe(lean(rounded([(0.0105, 0), (0.015, 0.003), (0.0105, 0.008), (0.0165, 0.017), (0.0175, 0.025), (0.011, 0.034), (0.0004, 0.037)], 2)), "walnut", 14, tint=wood)
                p.tube([(s * w, -0.002, z1 - 0.012), (s * w, -0.05, z1 - 0.012), (s * w, -0.073, z1 - 0.008)], 0.0055, "metal", 8, BRASS)


def shade_cloth(p: Mesh, z: float, r0: float, r1: float, tall: float, hue: str, much: float, sides: int = 36, bulb: float = 0.42) -> None:
    """Pleated linen over a bulb: hot where it stands behind the cloth, redder and dimmer toward the rims, tape along both."""
    from things import glow

    a = np.arange(sides + 1) / sides * 2 * math.pi
    rgb, fold = np.array(glow(hue, 1)[:3]), np.where(np.arange(sides + 1) % 2, 1.0, -1.0)
    v, t = [], []
    ss = (0.0, 0.18, 0.40, 0.68, 1.0)
    for s in ss:
        r = r0 + (r1 - r0) * s - 0.006 * math.sin(s * math.pi) + 0.0022 * fold
        m = (1 / (1 + ((s - bulb) * tall / ((r0 + r1) / 2)) ** 2 * 2.6)) ** 1.5
        e = much * 1.1 * m * (0.95 + 0.10 * fold) * (0.75 if s in (0.0, 1.0) else 1)
        v.append(np.c_[r * np.cos(a), r * np.sin(a), np.full(sides + 1, z + tall * s)])
        t.append(np.c_[np.tile(rgb, (sides + 1, 1)) * [1, 0.8 + 0.2 * m, 0.55 + 0.45 * m], np.clip(e / 8, 0, 1)])
    n = sides + 1
    f = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(len(ss) - 1) for i in range(sides)]
    p.add(np.vstack(v), f, "lit", np.vstack(t), smooth=True)
    p.add(np.vstack(v) * (0.985, 0.985, 1), [q[::-1] for q in f], "lit", np.vstack(t), smooth=True)
    for zz, r in ((z, r0), (z + tall, r1)):
        c = np.arange(sides + 1) / sides * 2 * math.pi
        p.tube(np.c_[r * np.cos(c), r * np.sin(c), np.full(sides + 1, zz)], 0.0028, "cloth_plain", 5, srgb("#b89a64", "cloth_plain"), caps=False)


def table_lamp(a: Asset, room: str, much: float, *, body: str = "brass", tall: float = 0.62, r: float = 0.19, hue: str = "#ffbd6a", bright: float = 1.5) -> None:
    """Standing on z 0. body: brass (a turned column) or china (a white vase with a wooden foot)."""
    p = a.near
    top = tall - 0.24
    if body == "brass":
        prof = [(0.0, 0.0), (0.072, 0.0), (0.075, 0.006), (0.070, 0.014), (0.050, 0.022), (0.026, 0.032), (0.018, 0.045), (0.024, 0.060), (0.031, 0.085), (0.026, 0.115), (0.013, 0.135), (0.0165, 0.146), (0.0115, 0.158), (0.0105, top - 0.09), (0.017, top - 0.075), (0.0105, top - 0.06), (0.0105, top)]
        p.lathe(lean(rounded(prof[1:], 3), 0.0004), "chrome", 26, tint=BRASS_C)
    else:
        p.lathe(lean(rounded([(0.066, 0.0), (0.068, 0.008), (0.060, 0.018), (0.048, 0.022)], 2)), "walnut", 24, tint=(0.6, 0.5, 0.45, 0.1))
        p.lathe(lean(rounded([(0.044, 0.020), (0.052, 0.045), (0.074, 0.095), (0.084, 0.150), (0.074, 0.205), (0.044, 0.250), (0.028, 0.275), (0.030, 0.292), (0.036, 0.300)], 3), 0.0004), "glaze", 28, tint=srgb("#d8d6cc", "glaze"))
        p.lathe([(0.030, 0.300), (0.030, 0.304), (0.010, 0.306), (0.0095, top)], "chrome", 16, tint=BRASS_C)
    light_bulb(p, (0, 0, top + 0.095), 6.0, 0.028, False, 18)
    p.lathe([(0.0135, top), (0.0165, top + 0.004), (0.0165, top + 0.045), (0.0135, top + 0.052)], "chrome", 14, tint=BRASS_C)
    for s in (-1, 1):  # the harp that carries the shade
        q = np.linspace(0, math.pi / 2, 7)
        p.tube([(s * 0.012, 0, top + 0.01), *((s * (0.012 + 0.040 * math.sin(k * 2) if k < 0.78 else s * 0 + 0.052 * math.cos((k - 0.78) * 1.98)), 0, top + 0.02 + 0.185 * k / 1.5708) for k in q)], 0.0016, "chrome", 6, BRASS_C, caps=False)
    shade_cloth(p, top + 0.015, r, r * 0.60, 0.215, hue, bright)
    p.lathe([(0.0035, top + 0.205), (0.0075, top + 0.236), (0.0045, top + 0.242), (0.0085, top + 0.252), (0.0004, top + 0.262)], "chrome", 12, tint=BRASS_C)
    a.lamp("table", (0, 0, top + 0.10), much, room=room, size=0.035)


def easy_chair(p: Mesh, mat: str, tint: Tint, pipe: Tint, worn: Tint, seed: int = 0, sat: float = 1.0) -> dict[str, range]:
    """A club chair of the thirties, front toward -y: rolled arms, a loose cushion pressed down where somebody sits, a back that swells and rolls over at its top; a cord in every seam. Gives which faces are its arms, back, all of it."""
    first = len(p.faces)
    foot = (0.42, 0.36, 0.34, 0.1)
    for sx in (-1, 1):
        p.lathe(lean(rounded([(0.0125, 0.0), (0.016, 0.006), (0.0145, 0.016), (0.021, 0.030), (0.028, 0.055), (0.024, 0.085), (0.031, 0.10), (0.031, 0.15)], 3)), "walnut", 16, (sx * 0.315, -0.335, 0), foot)
        p.tube([(sx * 0.30, 0.31, 0.16), (sx * 0.305, 0.36, 0.0)], [0.022, 0.015], "walnut", 10, foot)
    pad(p, (-0.335, -0.375, 0.135), (0.335, 0.330, 0.325), 0.035, mat, dim(tint, 0.94), 0.006, (3, 2, 2), skip="t", shade=0.25, seed=seed)
    # The cushion, with the hollow of thirty winters
    k = len(p.verts)
    pad(p, (-0.282, -0.405, 0.312), (0.282, 0.200, 0.470), 0.062, mat, dim(tint, 1.03), 0.022, (7, 7, 2), wob=0.003, seed=seed + 1, k=3, shade=0.1)
    m = np.linalg.inv(p.frames[-1])
    for i in range(k, len(p.verts)):
        v = p.verts[i] @ m[:3, :3].T + m[:3, 3]
        v[:, 2] -= sat * (0.044 * np.exp(-(((v[:, 0] - 0.015) / 0.17) ** 2 + ((v[:, 1] + 0.09) / 0.18) ** 2)) + 0.010 * np.exp(-(((v[:, 1] + 0.38) / 0.07) ** 2))) * (v[:, 2] > 0.36)
        g = p.frames[-1]
        p.verts[i] = v @ g[:3, :3].T + g[:3, 3]
    q = np.linspace(0, 2 * math.pi, 41)[:-1]
    for z in (0.338, 0.446):  # its two seams
        sx, sy = 0.284, 0.304
        o = np.c_[sx * np.sign(np.cos(q)) * np.abs(np.cos(q)) ** 0.32, -0.1025 + sy * np.sign(np.sin(q)) * np.abs(np.sin(q)) ** 0.32, np.full(40, z)]
        o[:, 2] -= (0.012 * np.exp(-((o[:, 0] / 0.17) ** 2)) * (o[:, 1] < -0.3)) if z > 0.4 else 0
        o = o[o[:, 1] < 0.12]
        o = np.roll(o, -int(np.argmax(np.linalg.norm(np.diff(np.vstack([o, o[:1]]), axis=0), axis=1))) - 1, 0)
        p.tube(o, 0.0045, mat, 6, pipe, caps=False)
    got: dict[str, range] = {}
    # The back: one sheet up its front, over the roll and down behind; it narrows a little below, and its upper corners are round
    b = len(p.faces)
    prof = np.array([(0.145, 0.40), (0.118, 0.47), (0.122, 0.56), (0.150, 0.66), (0.176, 0.76), (0.184, 0.86), (0.192, 0.925), (0.214, 0.972), (0.254, 0.992), (0.296, 0.978), (0.322, 0.940), (0.324, 0.885), (0.312, 0.80), (0.318, 0.60), (0.330, 0.40), (0.330, 0.16)])
    prof = _fine(prof, 2)
    u = np.r_[np.linspace(-1, -0.86, 5)[:-1], np.linspace(-0.86, 0.86, 11), np.linspace(0.86, 1, 5)[1:]]
    rows = []
    for y, z in prof:
        t = np.clip((np.abs(u) - 0.72) / 0.28, 0, 1)
        up = np.clip((z - 0.70) / 0.29, 0, 1)
        x = u * (0.300 + 0.022 * np.clip((z - 0.4) / 0.5, 0, 1))
        front = np.clip((0.26 - y) / 0.12, 0, 1)
        belly = -0.016 * np.cos(np.clip(u, -1, 1) * math.pi / 2) ** 0.7 * front * math.sin(np.clip((z - 0.4) / 0.6, 0, 1) * math.pi) + 0.012 * sat * np.exp(-((u / 0.42) ** 2) - ((z - 0.74) / 0.12) ** 2) * front
        rows.append(np.c_[x, y + belly + (0.255 - y) * 0.72 * t**2, z - 0.055 * up * t**2.4])
    n = len(u)
    v = np.vstack(rows)
    shade = np.clip(0.86 + 0.2 * (v[:, 2] - 0.4) / 0.5, 0.7, 1.05)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]
    p.add(v, [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(len(rows) - 1) for i in range(n - 1)], mat, np.c_[np.outer(shade, tint[:3]), np.zeros(len(v))], np.c_[np.tile(u * 0.31, len(rows)), np.repeat(run, n)], True)
    for i, turn in ((0, 1), (n - 1, -1)):  # its two sides
        edge = np.array([r[i] for r in rows])
        half = len(edge) // 2
        a_, b_ = edge[: half + 1], edge[half:][::-1][: half + 1]
        m_ = min(len(a_), len(b_))
        q_ = np.vstack([a_[:m_], b_[:m_]])
        p.add(q_, [(j, j + 1, m_ + j + 1, m_ + j)[::turn] for j in range(m_ - 1)], mat, dim(tint, 0.88), smooth=True)
        p.tube(edge[2:-6] + (0, 0, 0.0), 0.0042, mat, 6, pipe, caps=False)
    got["back"] = range(b, len(p.faces))
    for s in (-1, 1):
        k = len(p.faces)
        cx, cz, r = 0.352, 0.560, 0.066
        t = np.linspace(-0.62 * math.pi, 1.18 * math.pi, 19)
        ring = [(0.290, 0.20), (0.290, 0.34), (0.288, 0.44), (0.288, 0.505), *((cx - r * math.cos(w) * 1.0, cz + r * math.sin(w)) for w in np.linspace(-0.12 * math.pi, 1.22 * math.pi, 15)), (0.372, 0.485), (0.366, 0.40), (0.364, 0.26), (0.362, 0.145)]
        del t
        o = np.array(ring)
        mid = np.array([0.336, 0.44])
        ys = (-0.392, -0.390, -0.383, -0.370, -0.30, -0.12, 0.06, 0.20, 0.30)
        ks = (0.80, 0.90, 0.965, 1.0, 1.0, 0.985, 0.975, 0.96, 0.93)
        rr = []
        for y, g in zip(ys, ks, strict=True):
            w = mid + (o - mid) * [g, g]
            w[:, 1] = np.where(o[:, 1] < 0.42, o[:, 1], w[:, 1]) - (0.010 * sat * np.exp(-(((y + 0.18) / 0.16) ** 2)) * (o[:, 1] > 0.58))
            rr.append(np.c_[s * w[:, 0], np.full(len(o), y), w[:, 1]])
        m_ = len(o)
        v = np.vstack(rr)
        f = [(j * m_ + i, j * m_ + i + 1, (j + 1) * m_ + i + 1, (j + 1) * m_ + i) for j in range(len(rr) - 1) for i in range(m_ - 1)]
        along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(o, axis=0), axis=1))]
        sh = np.clip(0.80 + 0.45 * (v[:, 2] - 0.2), 0.7, 1.06)
        p.add(v, f if s > 0 else [q_[::-1] for q_ in f], mat, np.c_[np.outer(sh, tint[:3]), np.zeros(len(v))], np.c_[np.repeat(ys, m_), np.tile(along, len(rr))], True)
        p.poly([tuple(w) for w in (rr[0][::-1] if s > 0 else rr[0])], mat, dim(tint, 0.95))
        p.poly([tuple(w) for w in (rr[-1] if s > 0 else rr[-1][::-1])], mat, dim(tint, 0.8))
        c = mid + (o - mid) * 0.93
        p.tube(np.c_[s * c[:, 0], np.full(m_, -0.3905), np.where(o[:, 1] < 0.42, o[:, 1], c[:, 1])], 0.0045, mat, 6, pipe, caps=False)
        got["left" if s < 0 else "right"] = range(k, len(p.faces))
    # Hands have been on the arms, a head against the back
    inv = np.linalg.inv(p.frames[-1])
    every = np.vstack(p.verts)
    for i in range(first, len(p.faces)):
        if p.mats[i] != mat:
            continue
        v = every[list(p.faces[i])] @ inv[:3, :3].T + inv[:3, 3]
        w = 0.6 * np.exp(-(((np.abs(v[:, 0]) - 0.352) / 0.055) ** 2 + ((v[:, 1] + 0.27) / 0.13) ** 2 + ((v[:, 2] - 0.62) / 0.05) ** 2)) + 0.35 * np.exp(-((v[:, 0] / 0.19) ** 2 + ((v[:, 1] + 0.36) / 0.10) ** 2 + ((v[:, 2] - 0.45) / 0.05) ** 2)) + 0.3 * np.exp(-((v[:, 0] / 0.13) ** 2 + ((v[:, 2] - 0.93) / 0.09) ** 2))
        c = p.tints[i][:, :3]
        p.tints[i] = np.c_[c + (np.array(worn[:3]) - c) * np.clip(w, 0, 0.8)[:, None], p.tints[i][:, 3]]
    got["all"] = range(first, len(p.faces))
    return got


def flowered(p: Mesh, faces: range, mat: str, n: int, seed: int, dyes: Sequence[str] = ("#8a3630", "#a86a4a", "#5a6a8a"), size: float = 0.030) -> None:
    """Chintz: flowers of five petals with two leaves, printed on whatever cloth lies in `faces`, spread evenly and turned at random, each a hair over it."""
    every, inv = np.vstack(p.verts), np.linalg.inv(p.frames[-1])
    tri = [(f[0], f[k], f[k + 1]) for i in faces if p.mats[i] == mat for f in (p.faces[i],) for k in range(1, len(f) - 1)]
    v = every[np.array(tri)] @ inv[:3, :3].T + inv[:3, 3]
    way = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    area = np.linalg.norm(way, axis=1) / 2
    way /= np.maximum(2 * area, 1e-12)[:, None]
    rng, done = np.random.default_rng(seed), []
    pts, fs, ink = [], [], []
    leaf = srgb("#5a6a44", "cloth_plain")
    for _ in range(n * 14):
        if len(done) >= n:
            break
        k = int(rng.choice(len(area), p=area / area.sum()))
        a, b = sorted(rng.random(2))
        c = v[k, 0] * a + v[k, 1] * (b - a) + v[k, 2] * (1 - b)
        if any(np.linalg.norm(c - q) < size * 2.3 for q in done):
            continue
        done.append(c)
        w = way[k]
        u = np.cross(w, (0.3, 0.2, 0.9))
        u /= np.linalg.norm(u)
        t, s = np.cross(w, u), size * float(rng.uniform(0.75, 1.15))
        q0, dye = float(rng.uniform(0, 6.28)), srgb(dyes[int(rng.integers(len(dyes)))], "cloth_plain")
        at_ = lambda r, q, lift=0.0009, c=c, u=u, t=t, w=w: c + w * lift + (u * math.cos(q) + t * math.sin(q)) * r
        base = len(pts)
        ring = [at_(s * (0.50 if i % 2 == 0 else 0.34), q0 + i * math.pi / 5) for i in range(10)]
        pts += [at_(0, 0, 0.0012), *ring]
        fs += [(base, base + 1 + i, base + 1 + (i + 1) % 10) for i in range(10)]
        ink += [(*(np.array(dye[:3]) * 0.55), 0.0)] + [dye] * 10
        for side in (0.6, 2.9):
            base = len(pts)
            pts += [at_(s * 0.42, q0 + side, 0.0006), at_(s * 0.78, q0 + side - 0.28, 0.0006), at_(s * 1.02, q0 + side, 0.0006), at_(s * 0.78, q0 + side + 0.28, 0.0006)]
            fs.append((base, base + 1, base + 2, base + 3))
            ink += [leaf] * 4
    p.add(np.array(pts), fs, "cloth_plain", np.array(ink), smooth=True)


def _fine(q: np.ndarray, k: int) -> np.ndarray:
    """Points between those of a line, on Catmull's and Rom's curve."""
    e = np.vstack([2 * q[0] - q[1], q, 2 * q[-1] - q[-2]])
    out = []
    for i in range(1, len(e) - 2):
        a, b, c, d = e[i - 1 : i + 3]
        for t in np.arange(k) / k:
            out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3))
    return np.array([*out, q[-1]])


__all__ = ["BLUE_", "BRASS", "BRASS_C", "CORD", "CREAM_", "INK", "IVORY", "LACE", "MANILA", "PAGE", "PENCIL", "RED", "cloth_panel", "curtains", "easy_chair", "electric_candle", "envelope", "flowered", "hers", "his", "letter", "lines", "shade_cloth", "sheaf", "table_lamp"]
