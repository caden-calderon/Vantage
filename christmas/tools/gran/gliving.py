"""The grandmother's living room, where she waited: her chair at the window, the telephone beside it with its receiver off, one present for every grandchild. Axes of the plan, floor at 0. Also what the dining room
shares with it: photographs hung by the dozen, crochet, things turned and stuffed."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from drape import curtain, fall, shapes
from forms import bend
from gwalls import BRASS_C, tread
from kit import PLAIN, Asset, Mesh, Tint, srgb
from prints import SHEETS, SPINES, covered, framed, hang
from prints import moulding as border_of
from small import WEAVE, blob, cable, coil, draped, ink, pencil, true_folds, write
from things import (
    at,
    ball,
    cloth_of,
    dim,
    disc,
    glow,
    level,
    pillow,
    present,
    puff,
    quad,
    rounded,
    sofa,
)
from walls import on

Rng = np.random.Generator
GOLD = srgb("#a07a34", "chrome")
"""Gilt frames, brass that is rubbed every Saturday."""
CREAM, BONE = srgb("#e6dcc4", "glaze"), srgb("#e4dcc6", "plastic")
WOOD: Tint = (0.62, 0.44, 0.33, 0)
"""Walnut veneer, forty years of lemon oil."""
COTTON: Tint = (0.5, 0.485, 0.44, 0)
WOODS: tuple[tuple[str, Tint], ...] = (("walnut", WOOD), ("chrome", GOLD), ("oak", (0.42, 0.34, 0.27, 0)), ("chrome", GOLD), ("walnut", (0.4, 0.3, 0.24, 0)), ("trim", (0.44, 0.42, 0.36, 0)), ("chrome", srgb("#9a9a98", "chrome")), ("plastic", srgb("#1c1816", "plastic")))
"""What frames were to be had for a dollar, between 1948 and now."""


# --- Made of more than one thing, and used in both rooms
def local(p: Mesh, v: np.ndarray) -> np.ndarray:
    m = np.linalg.inv(p.frames[-1])
    return v @ m[:3, :3].T + m[:3, 3]


def warp(p: Mesh, since: int, fn: Callable[[np.ndarray], np.ndarray]) -> None:
    """Bends what was built since p.verts had `since` parts: fn takes and gives points in the frame that is current now."""
    m = p.frames[-1]
    for k in range(since, len(p.verts)):
        p.verts[k] = fn(local(p, p.verts[k])) @ m[:3, :3].T + m[:3, 3]


def tone(p: Mesh, first: int, fn: Callable[[np.ndarray], np.ndarray], toward: Tint | None = None) -> None:
    """Shades the faces since `first` by place: fn gives a factor for each corner, or, with `toward`, how far (0 to 1) it has gone over to that colour: worn, bleached, darkened by hands."""
    v = np.vstack(p.verts)
    for i in range(first, len(p.faces)):
        k = np.asarray(fn(local(p, v[list(p.faces[i])])), float)[:, None]
        t = np.array(p.tints[i], float)
        t[:, :3] = t[:, :3] * k if toward is None else t[:, :3] * (1 - k) + np.array(toward[:3]) * k
        p.tints[i] = t


def pad(p: Mesh, outline: Sequence[tuple[float, float]], thick: float, r: float, mat: str, tint: Tint = PLAIN, back: bool = True) -> None:
    """A flat thing with round edges, stuffed or sawn: outline (x, z) counterclockwise from the front, front at y 0, back at y thick. r: how round."""
    o = np.asarray(outline, float)
    e = np.roll(o, -1, 0) - o
    e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
    n = np.c_[e[:, 1], -e[:, 0]]
    n = n + np.roll(n, 1, 0)
    n /= np.maximum((n**2).sum(1, keepdims=True) / 2, 0.6)
    q = np.radians((0, 32, 62, 90))
    rings = [(r * (1 - math.sin(a)), r * (1 - math.cos(a))) for a in q]
    if back:
        rings += [(i, thick - y) for i, y in rings[::-1]]
    else:
        rings.append((0.0, thick))
    v = np.vstack([np.c_[o[:, 0] - n[:, 0] * i, np.full(len(o), y), o[:, 1] - n[:, 1] * i] for i, y in rings])
    m = len(o)
    f: list[Sequence[int]] = [(j * m + (i + 1) % m, j * m + i, (j + 1) * m + i, (j + 1) * m + (i + 1) % m) for j in range(len(rings) - 1) for i in range(m)]
    f.append(tuple(range(m)))
    if back:
        f.append(tuple(range((len(rings) - 1) * m, len(rings) * m))[::-1])
    p.add(v, f, mat, tint, np.c_[v[:, 0] + v[:, 1], v[:, 2]], smooth=True)


def loft(p: Mesh, rings: Sequence[np.ndarray], mat: str, tint: Tint | np.ndarray = PLAIN, cap: bool = True) -> None:
    """A skin over outlines of one count, each counterclockwise from above, from the bottom up."""
    m = len(rings[0])
    f: list[Sequence[int]] = [(j * m + i, j * m + (i + 1) % m, (j + 1) * m + (i + 1) % m, (j + 1) * m + i) for j in range(len(rings) - 1) for i in range(m)]
    if cap:
        f.append(tuple(range((len(rings) - 1) * m, len(rings) * m)))
    v = np.vstack(rings)
    p.add(v, f, mat, tint, np.c_[v[:, 0] + v[:, 1], v[:, 2]], smooth=True)


def soft_rect(w: float, d: float, r: float, z: float, y: float = 0, n: int = 4) -> np.ndarray:
    """A rectangle w by d with round corners, counterclockwise."""
    r = min(r, w / 2, d / 2)
    return np.array([(sx * (w / 2 - r) + r * math.cos(t), y + sy * (d / 2 - r) + r * math.sin(t), z) for sx, sy, a in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)) for t in np.radians(np.linspace(a, a + 90, n))])


def doily(p: Mesh, r: float, z: float = 0.0015, at_: tuple[float, float] = (0, 0), turn: float = 0.3) -> None:
    """Crochet that lies flat, cut out by its own picture: one round if it is small, else many joined, its edge in scallops."""
    one = r < 0.08
    n = 12 if one else 30
    a = np.arange(n) / n * 2 * math.pi
    ring = np.c_[np.cos(a), np.sin(a)] * (1.0 if one else (1 - 0.045 * (np.arange(n) % 2))[:, None])
    c, s = math.cos(turn), math.sin(turn)
    p.add(np.c_[at_[0] + ring[:, 0] * r, at_[1] + ring[:, 1] * r, np.full(n, z)], [range(n)], "lace", COTTON, 0.06 + ring @ np.array([[c, -s], [s, c]]) * (0.058 if one else r * 1.55))


def laid(p: Mesh, onto: range | None, start: Callable[[np.ndarray, np.ndarray], np.ndarray], nu: int, nv: int, mat: str, tint: Tint, *, finer: float = 1.0, thick: float = 0.005, slack: float = 1.0, held: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
         rounds: tuple[int, int] | None = None, **how: float) -> np.ndarray:
    """drape.throw, seen from one side and so at half its price: for crochet that lies on something. held(x, y): where plates keep it from sliding. rounds: so many of the lace's rounds across and along, whole ones, so
    that its edge runs from one to the next in scallops."""
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    q = np.asarray(start(u.ravel(), v.ravel()), float).reshape(nv + 1, nu + 1, 3)
    run = lambda line: np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))] * slack
    rest = np.stack(np.meshgrid(run(q[nv // 2]), run(q[:, nu // 2])), -1)
    x = fall(q, rest, held(q[..., 0], q[..., 1]) if held else np.zeros(u.shape, bool), onto=shapes(p, onto) if onto is not None else None, thick=thick, **how)  # type: ignore[arg-type]
    draped(p, x, np.stack([u * 0.12 * rounds[0], v * 0.12 * rounds[1]], -1) if rounds else rest * finer, mat, tint, mm=2.5 if mat == "lace" else 1.4)
    return x


def panel_of(p: Mesh, x0: float, x1: float, z0: float, z1: float, mat: str, tint: Tint, *, folds: int, full: float, rows: Sequence[float], back: bool, finer: float = 1.0, shade_: float = 0.2, net: int = 0, **how: float) -> None:
    """A curtain worked out by drape.curtain, with points only where it bends. rows: of these only the second counts, how far up (0 to 1) the border of `net` goes. Darker in its valleys. Its hem is let down until it is level. net: another lace, made of the one there is: small and on the slant,
    like filet, and under it a border of so many rows of whole rounds, up to the first of `rows` after the hem."""
    m = Mesh()
    x = curtain(m, x0, x1, z0, z1, mat, tint, folds=folds, full=full, cell=9.0, **how)  # type: ignore[arg-type]
    nv, nu = x.shape[0] - 1, x.shape[1] - 1
    x[..., 2] = z0 + (x[..., 2] - x[:1, :, 2]) * (z1 - z0) / np.maximum(x[-1:, :, 2] - x[:1, :, 2], 1e-6)
    net = net or 0
    j = np.unique(np.r_[np.arange(nv + 1.0), [rows[1] * nv] if net else []])
    low = np.minimum(j.astype(int), nv - 1)
    part = (j - low)[:, None]
    y = x[low] * (1 - part[..., None]) + x[low + 1] * part[..., None]
    rest = np.stack(np.meshgrid(np.linspace(0, abs(x1 - x0) * full, nu + 1), j / nv * (z1 - z0)), -1) * finer
    deep = x[..., 1] - x[..., 1].mean(1, keepdims=True)
    ridge = deep[low] * (1 - part) + deep[low + 1] * part
    k = 1 - shade_ * np.clip(ridge / 0.03, -1, 1)
    ink_ = np.clip(k[..., None] * np.array(tint[:3]), 0, 1)
    ink_ = np.concatenate([ink_, np.zeros((*k.shape, 1))], -1)
    below = np.broadcast_to((j[:-1] < rows[1] * nv - 1e-6)[:, None], (len(j) - 1, nu)) & bool(net)
    whole = y, np.concatenate([rest, ink_], -1)
    y, more, _, cj = true_folds(*whole, below, mm=(2.2, 3.5) if mat == "lace" else (1.3, 3.0))
    rest, ink_, a_ = more[..., :2], np.clip(more[..., 2:], 0, 1), y.shape[1]
    way = np.cross(np.gradient(y, axis=1), np.gradient(y, axis=0))
    way /= np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-9)
    bits = [(slice(None), rest)]
    if net:
        cut = int(np.argmax(~below[cj, 0])) if below[cj, 0].any() else 0
        across = 0.12 * max(1, round(abs(x1 - x0) * full * net / ((z1 - z0) * rows[1])))
        flat = rest / finer
        border_ = np.stack([flat[..., 0] / (abs(x1 - x0) * full) * across, flat[..., 1] / (z1 - z0) / rows[1] * 0.12 * net], -1)
        c = 1.9 * math.sqrt(0.5)
        slant = np.stack([(rest[..., 0] - rest[..., 1]) * c, (rest[..., 0] + rest[..., 1]) * c], -1)
        bits = [(slice(0, cut + 1), border_[: cut + 1]), (slice(cut, None), slant[cut:])]
    for part_, uv in bits:
        a, t = y[part_], ink_[part_]
        f = [(q * a_ + i, q * a_ + i + 1, (q + 1) * a_ + i + 1, (q + 1) * a_ + i) for q in range(len(a) - 1) for i in range(a_ - 1)]
        p.add(a.reshape(-1, 3), f, mat, t.reshape(-1, 4), uv.reshape(-1, 2), True)
        if back:
            p.add((a - way[part_] * 0.002).reshape(-1, 3), [(q[0], q[3], q[2], q[1]) for q in f], mat, t.reshape(-1, 4), uv.reshape(-1, 2), True)


RIM = ((0.0, 0.0), (0.0, 0.8), (0.45, 1.0), (1.0, 0.45))
PLAINER = ((0.0, 0.0), (0.0, 0.75), (0.3, 1.0), (1.0, 0.5))


def snap(p: Mesh, name: str, w: float, h: float, mat: str, tint: Tint, border: float = 0.013, mount: float = 0.0, flip: bool = False, stand: bool = False) -> None:
    """prints.framed for a photograph among a hundred: a plainer moulding, at half its price."""
    if not stand:
        t = max(0.011, border * 0.8)
        border_of(p, w, h, border, t, mat, tint, RIM if w * h > 0.03 else PLAINER)
        a, c = w - 2 * border, h - 2 * border
        if mount:
            quad(p, -a / 2, -c / 2, a / 2, c / 2, "trim", (0.52, 0.49, 0.41, 0), -t * 0.35)
        hang(p, "snaps", name, a - 2 * mount, c - 2 * mount, -t * 0.35 - (0.0012 if mount else 0), flip)
        return
    lean, b = math.sin(math.radians(10)), math.cos(math.radians(10))
    with at(p, (0, 0, 0), pitch=-10), at(p, (0, 0, h / 2)):
        snap(p, name, w, h, mat, tint, border, mount, flip)
        p.poly([(w / 2, 0, -h / 2), (-w / 2, 0, -h / 2), (-w / 2, 0, h / 2), (w / 2, 0, h / 2)], "paper", (0.16, 0.12, 0.09, 0))
    q = [(-0.01, 0.62 * h * lean, 0.62 * h * b), (0.01, 0.62 * h * lean, 0.62 * h * b), (0.01, 0.36 * h, 0), (-0.01, 0.36 * h, 0)]
    p.poly(q[::-1], "paper", (0.16, 0.12, 0.09, 0))


Hung = tuple[str, str, float, float, float, int, float]


def hung(p: Mesh, wall: Sequence[Hung]) -> None:
    """Pictures on a wall at y 0, each a little off the level: (kind, name, x, z, how wide over the frame, which frame of WOODS, width of its mount). No photograph hangs twice in this house: who has which is agreed with ghall.py."""
    for i, (kind, name, x, z, w, frame, mount) in enumerate(wall):
        c, big = SHEETS[kind][name], w > 0.3
        mat, tint = WOODS[frame]
        border = 0.03 if big and frame in (0, 1) else 0.014 + 0.012 * min(1, w)
        rim = 2 * (border + mount)
        h = (w - rim) / c.aspect + rim
        with at(p, (x, 0, z), roll=0.9 * math.sin(i * 2.1 + x * 5)):
            framed(p, kind, name, w, h, mat, tint, border, mount)


def plates(p: Mesh, wall: Sequence[tuple[float, float, float, str]]) -> None:
    """China on a wall, each in its wire: (x, z, radius, the colour of its band). A rim that lifts, a foot behind it, a sprig in the middle."""
    for x, z, r, dye in wall:
        t = srgb(dye, "glaze")
        with at(p, (x, -0.004, z), pitch=90):
            p.lathe([(r * 0.85, 0.009), (r, 0.0195), (r * 0.985, 0.0205)], "glaze", 20, tint=CREAM)
            p.lathe([(r * 0.985, 0.0205), (r * 0.94, 0.0192)], "chrome", 20, tint=GOLD)
            p.lathe([(r * 0.94, 0.0192), (r * 0.72, 0.0128)], "glaze", 20, tint=t)
            p.lathe([(r * 0.72, 0.0128), (r * 0.62, 0.0085)], "glaze", 20, tint=CREAM)
            disc(p, (0, 0, 0.0085), r * 0.62, "glaze", CREAM, 20)
            for k in range(5):  # a wreath of leaves, a flower
                q = k * 1.2566 + 0.3
                disc(p, (r * 0.3 * math.cos(q), r * 0.3 * math.sin(q), 0.0092), r * 0.105, "glaze", dim(srgb("#5f7a54", "glaze"), 0.85 + 0.1 * (k % 3)), 6)
            disc(p, (0, 0, 0.0094), r * 0.17, "glaze", t, 8)
        for q in (2.2, 0.94, -1.57):  # the hanger's claws over the rim
            c, d = math.cos(q), math.sin(q)
            p.tube([(x + c * r * 1.012, -0.012, z + d * r * 1.012), (x + c * r * 1.008, -0.0265, z + d * r * 1.008), (x + c * r * 0.955, -0.0262, z + d * r * 0.955)], 0.0014, "chrome", 3, BRASS_C, caps=False)


def standing(p: Mesh, x: float, y: float, z: float, yaw: float, w: float, h: float, name: str, frame: int = 1) -> None:
    """A photograph on its strut."""
    mat, tint = WOODS[frame % len(WOODS)]
    with at(p, (x, y, z), yaw):
        snap(p, name, w, h, mat, tint, 0.011, stand=True)


def tag(p: Mesh, name: str, x: float, y: float, z: float, yaw: float) -> None:
    """Written by her, tied to the ribbon."""
    with at(p, (x, y, z), yaw, pitch=-84):
        w = 0.0115 * len(name) + 0.022
        p.poly([(0, 0, -0.016), (w, 0, -0.016), (w, 0, 0.016), (0, 0, 0.016), (-0.01, 0, 0)], "trim", (0.6, 0.58, 0.5, 0))
        write(p, name, 0.008, -0.007, 0.0145, ink("#1c2a5a"), -0.0006, 0.14, 0.06)


def taper(p: Mesh, z: float, tall: float, hue: str, lean: float = 0) -> None:
    """A dinner candle that was never lit, its wick white."""
    t = srgb(hue, "plastic")
    p.tube([(0, 0, z), (lean * 0.5, 0, z + tall * 0.6), (lean, 0, z + tall)], [0.0108, 0.0095, 0.0062], "plastic", 8, t)
    p.tube([(lean, 0, z + tall), (lean, 0, z + tall + 0.012)], 0.0011, "trim", 3, PLAIN, caps=False)


def stick(p: Mesh, tall: float, mat: str = "chrome", tint: Tint = GOLD, sides: int = 9) -> None:
    """A candlestick, turned."""
    k = tall / 0.2
    p.lathe(rounded([(0.05, 0), (0.05, 0.008 * k), (0.02, 0.022 * k), (0.012, 0.05 * k), (0.02, 0.075 * k), (0.01, 0.1 * k), (0.012, 0.16 * k), (0.022, 0.185 * k), (0.021, 0.2 * k), (0.012, 0.2 * k)], 1), mat, sides, tint=tint)


# --- Her place
BROCADE: Tint = (0.40, 0.255, 0.205, 0)
"""Rose once, tea by now."""


def eased(q: np.ndarray, at_: np.ndarray) -> np.ndarray:
    """Values between those of a row, on a smooth line through them (Catmull and Rom)."""
    e = np.concatenate([2 * q[:1] - q[1:2], q, 2 * q[-1:] - q[-2:-1]])
    i = np.minimum(at_.astype(int), len(q) - 2)
    t = (at_ - i).reshape(-1, *[1] * (q.ndim - 1))
    a, b, c, d = e[i], e[i + 1], e[i + 2], e[i + 3]
    return 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3)


def wing_chair(p: Mesh) -> dict[str, range]:
    """Hers since the war: wings against the draught, arms rubbed pale, the cushion pressed down where she sits. Back and wings are one padded shell bent round her, a cord sewn along its edge. Front toward -y. Gives
    which faces are its back and its arms, for what lies on them."""
    mat, t = "wallpaper", BROCADE
    dark = dim(t, 0.55)
    first = len(p.faces)
    for s in (-1, 1):
        p.tube([(s * 0.29, -0.30, 0.185), (s * 0.305, -0.325, 0.13), (s * 0.295, -0.315, 0.06), (s * 0.31, -0.34, 0.012), (s * 0.312, -0.342, 0)], [0.034, 0.03, 0.016, 0.022, 0.018], "walnut", 10, WOOD)
        p.tube([(s * 0.27, 0.27, 0.19), (s * 0.28, 0.36, 0)], [0.024, 0.016], "walnut", 8, WOOD)
    puff(p, (-0.335, -0.325, 0.165), (0.335, 0.285, 0.325), 0.035, mat, t, 0.004, 1, skip="t", shade=0.3)
    # The cushion, and the dent; T-shaped by its front corners, which lie before the arms
    since = len(p.verts)
    puff(p, (-0.272, -0.37, 0.318), (0.272, 0.235, 0.462), 0.05, mat, dim(t, 1.05), 0.024, 5, wob=0.004, seed=3, shade=0.15, piped=("ft", "fb"), pipe=dark)
    warp(p, since, lambda v: v - np.c_[v[:, 0] * 0, v[:, 0] * 0, (0.055 * np.exp(-((v[:, 0] - 0.02) ** 2 / 0.026 + (v[:, 1] + 0.05) ** 2 / 0.034)) + 0.014 * np.exp(-((v[:, 1] + 0.36) ** 2) / 0.01)) * (v[:, 2] > 0.36)])
    got = {}
    # The shell. A line on the floor from the middle of the back round to the front of a wing, how high it stands along that line, and its section: up inside, over a rolled edge, down outside
    k = len(p.faces)
    way = np.array([(0.0, 0.232), (0.09, 0.231), (0.175, 0.222), (0.236, 0.19), (0.268, 0.13), (0.283, 0.05), (0.297, -0.03), (0.306, -0.075), (0.309, -0.093)])
    high = np.array([1.110, 1.105, 1.085, 1.055, 1.040, 1.020, 0.955, 0.875, 0.79])
    low = np.array([0.40, 0.40, 0.40, 0.42, 0.50, 0.555, 0.58, 0.60, 0.61])
    fat = np.array([0.078, 0.078, 0.076, 0.07, 0.064, 0.06, 0.054, 0.036, 0.006])
    under = np.array([0.205, 0.205, 0.205, 0.22, 0.30, 0.44, 0.56, 0.59, 0.60])  # outside it goes down to the seat's frame, but where the arms are
    fine = np.r_[np.arange(0, 6.01, 0.5), 6.5, 7, 7.5, 8]  # an easy line through all that
    way, high, low, fat, under = (eased(q, fine) for q in (way, high, low, fat, under))
    way, high, low, fat, under = np.vstack([way[:0:-1] * (-1, 1), way]), np.r_[high[:0:-1], high], np.r_[low[:0:-1], low], np.r_[fat[:0:-1], fat], np.r_[under[:0:-1], under]
    along = np.gradient(way, axis=0)
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    out = np.c_[-along[:, 1], along[:, 0]]  # away from who sits in it
    section = [(0.0, 0.0), (0.0, 0.2), (0.0, 0.42), (0.0, 0.64), (0.0, 0.84), (0.02, 0.955), (0.2, 0.993), (0.5, 1.0), (0.8, 0.99), (0.985, 0.94), (1.0, 0.6), (0.97, 0.0)]
    rows = []
    for q, up in section:
        z = low + (high - low) * up if q < 0.9 else under + (high - under) * up
        belly = 0.022 * math.sin(min(up, 1) * math.pi) ** 0.7 * (q == 0.0)  # stuffed: it swells toward her, but where her shoulders have been
        press = 0.026 * np.exp(-(way[:, 0] ** 2 / 0.022 + (z - 0.78) ** 2 / 0.02)) * (q == 0.0)
        xy = way + out * (fat * q - belly * np.clip(fat / 0.06, 0, 1) + press)[:, None]
        rows.append(np.c_[xy[:, 0] * (1 + 0.05 * np.clip(z - 0.6, 0, 1)), xy[:, 1] + 0.15 * (z - 0.4), z])
    m, n = len(way), len(rows)
    v = np.vstack(rows)
    shade = np.repeat([0.82, 0.95, 1.0, 1.02, 1.05, 1.08, 1.1, 1.1, 1.05, 1.0, 0.92, 0.75], m)
    rest = np.c_[np.tile(np.r_[0, np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))], n), v[:, 2] + np.repeat([0, 0, 0, 0, 0, 0, 0.03, 0.06, 0.09, 0.14, 0.4, 0.7], m)]
    p.add(v, [(j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i) for j in range(n - 1) for i in range(m - 1)], mat, np.c_[np.outer(shade, t[:3]), np.zeros(len(v))], rest, smooth=True)
    p.tube(rows[6] + (0, -0.002, 0.003), 0.0048, mat, 4, dark, caps=False)
    # Crochet, a hand down behind and longer before, on the shell as it is shaped: whole rounds, eight across
    grid, half = np.array(rows), 0.205
    behind = 0.5  # how far down its outside, 0 to 1 of the way to the frame
    along_ = np.r_[np.linspace(2.4, 10, 13), 10 - 0 + np.linspace(0, behind, 4)[1:]]
    cover = []
    for q in along_:
        i = min(int(q), len(rows) - 2)
        line = grid[i] * (1 - (q - i)) + grid[i + 1] * (q - i)
        cover.append(np.c_[np.interp(np.linspace(-half, half, 13), line[:, 0], line[:, 0]), np.interp(np.linspace(-half, half, 13), line[:, 0], line[:, 1]), np.interp(np.linspace(-half, half, 13), line[:, 0], line[:, 2])])
    cover_ = np.array(cover)[:, ::1]
    face = np.cross(np.gradient(cover_, axis=1), np.gradient(cover_, axis=0))
    face /= np.maximum(np.linalg.norm(face, axis=-1, keepdims=True), 1e-9)
    cover_ = cover_ + face * 0.0065 + np.random.default_rng(2).normal(0, 0.0008, cover_.shape)
    long = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cover_[:, 6], axis=0), axis=1))]
    many = round(long[-1] / (2 * half / 6))
    first_lace = len(p.faces)
    draped(p, cover_, np.stack(np.meshgrid(np.linspace(0, 0.72, 13), long / long[-1] * 0.12 * many), -1), "lace", COTTON)
    lace_ = range(first_lace, len(p.faces))
    got["back"] = got["wings"] = range(k, first_lace)
    for s in (-1, 1):
        k = len(p.faces)
        x = s * 0.335
        puff(p, (x - 0.045, -0.325, 0.17), (x + 0.045, 0.265, 0.575), 0.03, mat, t, 0.004, 1, skip="b", shade=0.35)
        # The roll on it: fat in front, thinner where it goes into the wing, sagging a little; its front a flat piece with a cord round it
        y = np.array([-0.338, -0.336, -0.325, -0.24, -0.1, 0.08, 0.275])
        r = np.array([0.050, 0.061, 0.067, 0.069, 0.066, 0.06, 0.05])
        c = np.c_[np.full(7, x + s * 0.006), y, 0.567 - 0.008 * np.sin((y + 0.35) * 5)]
        p.tube(c, r, mat, 14, t)
        q = np.linspace(0, 2 * math.pi, 15)
        p.tube(np.c_[c[0, 0] + 0.056 * np.cos(q), np.full(15, -0.3395), c[0, 2] + 0.056 * np.sin(q)], 0.004, mat, 4, dark, caps=False)
        got["left" if s < 0 else "right"] = range(k, len(p.faces))
    # Forty years of hands on the arms and a head on the back
    worn = lambda v: 0.55 * np.exp(-(((np.abs(v[:, 0]) - 0.345) / 0.05) ** 2 + ((v[:, 1] + 0.22) / 0.14) ** 2 + ((v[:, 2] - 0.63) / 0.05) ** 2)) + 0.35 * np.exp(-((v[:, 0] / 0.2) ** 2 + ((v[:, 1] + 0.3) / 0.12) ** 2 + ((v[:, 2] - 0.44) / 0.05) ** 2))
    keep = {i: p.tints[i] for i in lace_}
    tone(p, first, worn, (0.50, 0.44, 0.37, 0))
    for i, t_ in keep.items():
        p.tints[i] = t_
    got["all"] = range(first, len(p.faces))
    return got


def her_chair(a: Asset) -> None:
    p = a.near
    with at(p, (4.06, 1.36, 0), -11):
        a.solid_box(-0.4, -0.38, 0.4, 0.4, 1.0)
        part = wing_chair(p)
        # Crochet on both arms
        for s, shift in ((-1, 0.0), (1, 0.035)):
            laid(p, part["all"], lambda u, v, s=s, shift=shift: np.c_[s * 0.338 + (u - 0.5) * 0.27, -0.335 + 0.25 * v + shift + 0.02 * u * shift / 0.035, 0.68 - 0.5 * np.abs(u - 0.5) ** 2], 10, 6, "lace", COTTON, rounds=(4, 4), thick=0.006, seconds=1.2, rub=0.85, stiff=0.12)
        # The rug from her knees: it slid down when she stood up, and lies as it fell
        blue, cream = srgb("#5a6f86", "wool"), srgb("#c9bfa6", "wool")
        path = np.array([(-0.13, 0.53), (-0.27, 0.53), (-0.42, 0.52), (-0.47, 0.20), (-0.55, 0.05), (-0.90, 0.04)])
        run2 = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
        u, v = np.meshgrid(np.linspace(0, 1, 13), np.linspace(0, 1, 17))
        w = v * run2[-1]
        start = np.stack([0.26 - 0.62 * u + 0.16 * v * (0.8 - u) - 0.05 * np.sin(v * 4), np.interp(w, run2, path[:, 0]) + 0.05 * u, np.interp(w, run2, path[:, 1]) + 0.012 * np.sin(u * 14) * v], -1)
        rest = np.stack([u * 0.86, v * run2[-1] * 1.12], -1)
        x = fall(start, rest, np.zeros(u.shape, bool), onto=shapes(p, part["all"]), floor=0.004, thick=0.008, seconds=1.7, stiff=0.12, rub=0.7, seed=6)
        draped(p, x, rest, "wool", lambda i, j: cream if i in (1, 10) or j in (1, 14) or (i in (4, 7)) != (j in (4, 7, 11)) else blue)
        # Her handkerchief, on the arm toward the telephone
        laid(p, part["all"], lambda u, v: np.c_[-0.47 + 0.25 * u + 0.06 * v, -0.12 + 0.24 * v - 0.06 * u, 0.70 + 0 * u], 6, 6, "cloth_plain", (0.95, 0.93, 0.88, 0), thick=0.012, seconds=1.6, rub=0.55, stiff=0.02, slack=1.05, floor=0.004)
    # A stool worked in wool, pushed aside
    with at(p, (4.50, 0.63, 0), -31):
        for sx in (-1, 1):
            for sy in (-1, 1):
                p.lathe([(0.012, 0), (0.02, 0.03), (0.014, 0.06), (0.024, 0.13)], "walnut", 7, (sx * 0.15, sy * 0.1, 0), WOOD)
        p.bevel_box((-0.19, -0.14, 0.12), (0.19, 0.14, 0.165), 0.008, "walnut", WOOD)
        puff(p, (-0.18, -0.13, 0.15), (0.18, 0.13, 0.225), 0.03, "floral", (0.42, 0.22, 0.22, 0), 0.018, 1, skip="b")
        a.solid_box(-0.19, -0.14, 0.19, 0.14, 0.24)
    reading_lamp(a, 4.66, 1.04)


def silk(p: Mesh, z: float, r0: float, r1: float, tall: float, hue: str, much: float, pleats: int) -> None:
    """things.shade with fewer rows: pleats over a bulb, hot where it stands behind them, redder and dimmer to the rims; white within."""
    n = pleats * 2
    a = np.arange(n + 1) / n * 2 * math.pi
    rgb, fold = np.array(glow(hue, 1)[:3]), np.where(np.arange(n + 1) % 2, 1.0, -1.0)
    v, t = [], []
    for s in (0.0, 0.2, 0.44, 0.72, 1.0):
        r = r0 + (r1 - r0) * s + 0.0035 * fold
        m = (1 / (1 + ((s - 0.42) * tall / ((r0 + r1) / 2)) ** 2 * 2.6)) ** 1.5
        e = much * 1.1 * m * (0.95 + 0.14 * fold) * (1 + 0.05 * np.sin(a * 3 + 1)) * (0.78 if s in (0.0, 1.0) else 1)
        v.append(np.c_[r * np.cos(a), r * np.sin(a), np.full(n + 1, z + tall * s)])
        t.append(np.c_[np.tile(rgb, (n + 1, 1)) * [1, 0.8 + 0.2 * m, 0.55 + 0.45 * m], np.clip(e / 8, 0, 1)])
    p.add(np.vstack(v), [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(4) for i in range(n)], "lit", np.vstack(t), smooth=True)
    q = np.arange(25) / 24 * 2 * math.pi
    p.add(np.vstack([np.c_[r * np.cos(q), r * np.sin(q), np.full(25, zz)] for r, zz in ((r0 - 0.007, z), (r1 - 0.007, z + tall))]), [(i, 25 + i, 26 + i, i + 1) for i in range(24)], "lit", (*rgb * [1, 0.95, 0.85], min(1.0, much * 1.3 / 8)), smooth=True)
    c = z + tall * 0.42
    p.lathe([(0.013, c - 0.05), (0.03, c - 0.004), (0.026, c + 0.018), (0.0005, c + 0.03)], "lit", 7, tint=(1, 0.72, 0.4, 0.6))


def reading_lamp(a: Asset, x: float, y: float) -> None:
    """Brass, as tall as a boy, a pleated shade gone the colour of tea. It has burnt since it grew dark, and is the brightest thing in the house."""
    p = a.near
    a.solid_circle((x, y), 0.13)
    with at(p, (x, y, 0)):
        p.lathe(rounded([(0.135, 0), (0.135, 0.012), (0.1, 0.03), (0.035, 0.045), (0.02, 0.08), (0.028, 0.11), (0.0125, 0.14)], 1), "chrome", 14, tint=BRASS_C)
        p.lathe(rounded([(0.0115, 0.14), (0.0115, 0.55), (0.024, 0.58), (0.024, 0.6), (0.0115, 0.63), (0.0115, 1.02), (0.02, 1.06), (0.036, 1.1), (0.012, 1.13), (0.01, 1.22)], 1), "chrome", 8, tint=BRASS_C)
        with at(p, (0, 0, 0), roll=0.9):
            silk(p, 1.17, 0.205, 0.105, 0.25, "#ffb862", 1.5, 16)
        p.lathe([(0.005, 1.4), (0.006, 1.435), (0.012, 1.445), (0.0005, 1.468)], "chrome", 7, tint=BRASS_C)
        for q in (0.4, 3.5):  # two chains to pull
            p.tube([(0.03 * math.cos(q), 0.03 * math.sin(q), 1.24), (0.045 * math.cos(q), 0.045 * math.sin(q), 1.10)], 0.0014, "chrome", 3, BRASS_C, caps=False)
            ball(p, (0.045 * math.cos(q), 0.045 * math.sin(q), 1.095), 0.006, "chrome", BRASS_C, 5, 3)
        a.lamp("table", (0, 0, 1.275), 0.36, room="living", size=0.03)
        cable(p, [(0.06, 0.12, 0.012), (0.12, 0.2, 0.004), (0.2, 0.3, 0.004), (0.22, 0.42, 0.02), (0.235, 0.46, 0.09)], 0.0032, srgb("#4a3626", "plastic"), 3, 2)


def small_table(p: Mesh, r: float, h: float) -> None:
    """Round, on a turned foot with three toes, its edge scalloped."""
    n = 28
    q = np.arange(n) / n * 2 * math.pi
    k = r * (1 + 0.018 * np.cos(q * 7))
    ring = lambda s, z: np.c_[k * np.cos(q) * s, k * np.sin(q) * s, np.full(n, z)]
    loft(p, [ring(0.94, h - 0.022), ring(1.0, h - 0.012), ring(0.985, h - 0.001), ring(0.95, h - 0.004)], "walnut", WOOD)
    p.lathe(rounded([(0.022, 0.12), (0.032, 0.17), (0.045, 0.24), (0.024, 0.31), (0.018, 0.4), (0.026, 0.46), (0.02, 0.5), (0.06, h - 0.022)], 1), "walnut", 9, tint=WOOD)
    for i in range(3):
        with at(p, yaw=120 * i + 20):
            p.tube([(0.015, 0, 0.17), (0.09, 0, 0.14), (0.17, 0, 0.045), (0.225, 0, 0.015), (0.245, 0, 0.012)], [0.02, 0.019, 0.014, 0.013, 0.016], "walnut", 5, WOOD)


def telephone(p: Mesh) -> None:
    """Black, heavy, with a dial; its cradle empty. Front toward -y."""
    t = srgb("#15120f", "plastic")
    loft(p, [soft_rect(0.194, 0.213, 0.03, 0.0), soft_rect(0.2, 0.22, 0.032, 0.016), soft_rect(0.196, 0.212, 0.036, 0.036, 0.003), soft_rect(0.184, 0.162, 0.038, 0.074, 0.026), soft_rect(0.172, 0.118, 0.036, 0.1, 0.045), soft_rect(0.158, 0.096, 0.032, 0.111, 0.047), soft_rect(0.13, 0.07, 0.026, 0.115, 0.047)], "plastic", t)
    for sx in (-1, 1):  # horns, two and two, and the buttons between them that say it is not hung up
        for sy in (-1, 1):
            p.tube([(sx * 0.05, 0.05 + sy * 0.026, 0.108), (sx * 0.06, 0.05 + sy * 0.036, 0.13), (sx * 0.064, 0.05 + sy * 0.042, 0.146)], [0.011, 0.009, 0.006], "plastic", 6, t)
        p.lathe([(0.008, 0.112), (0.008, 0.124), (0.0005, 0.126)], "plastic", 6, (sx * 0.05, 0.05, 0), t)
    with at(p, (0, -0.0605, 0.0745), pitch=36):
        p.lathe([(0.058, -0.012), (0.057, 0.004), (0.05, 0.007)], "plastic", 20, tint=t)
        disc(p, (0, 0, 0.0062), 0.0515, "trim", (0.55, 0.53, 0.47, 0), 20)
        # The wheel, ten holes in it: a ring outside them, one within, and bars between
        n = 34
        q = np.arange(n) / n * 2 * math.pi
        hole = np.array([(i % 4 in (1, 2)) and i < 40 for i in range(n)])
        v = np.vstack([np.c_[r_ * np.cos(q), r_ * np.sin(q), np.full(n, z)] for r_, z in ((0.05, 0.009), (0.0445, 0.0105), (0.031, 0.0105), (0.027, 0.0105))])
        f = [(j * n + (i + 1) % n, j * n + i, (j + 1) * n + i, (j + 1) * n + (i + 1) % n)[::-1] for j in range(3) for i in range(n) if j != 1 or not hole[i]]
        p.add(v, f, "chrome", srgb("#8a8478", "chrome"), smooth=True)
        disc(p, (0, 0, 0.011), 0.027, "trim", (0.52, 0.49, 0.41, 0), 14)
        quad(p, -0.014, -0.004, 0.014, 0.004, "paper", ink("#2a2620"), 0)
        p.tube([(0.052 * math.cos(-0.9), 0.052 * math.sin(-0.9), 0.0075), (0.041 * math.cos(-0.8), 0.041 * math.sin(-0.8), 0.0135)], 0.0022, "chrome", 4, BRASS_C)


def receiver(p: Mesh) -> None:
    """On its side on the table, ear end toward -x."""
    t = srgb("#15120f", "plastic")
    s = np.linspace(-1, 1, 7)
    p.tube(np.c_[s * 0.078, 0.012 * (1 - s**2), np.full(7, 0.021)], np.interp(np.abs(s), [0, 0.6, 1], [0.0125, 0.0135, 0.016]), "plastic", 7, t)
    for sx, r in ((-1, 0.029), (1, 0.031)):
        with at(p, (sx * 0.084, 0.012, 0.031), pitch=78, yaw=sx * -12):
            p.lathe([(0.012, -0.014), (r * 0.86, -0.012), (r, 0.0), (r, 0.018), (r * 0.9, 0.024), (0.0005, 0.021)], "plastic", 11, tint=t)
            for i in range(6):
                q = i * 1.047
                disc(p, (0.011 * math.cos(q), 0.011 * math.sin(q), 0.0236), 0.0022, "plastic", (0.02, 0.02, 0.02, 0), 5)


def address_book(p: Mesh) -> None:
    """Open where it always falls open. The thumb index runs down its right edge; that page is grey at its corner, and three numbers there are crossed out over a fourth."""
    p.bevel_box((-0.098, -0.072, 0), (0.098, 0.072, 0.004), 0.002, "paper", ink("#6a2024"))
    page: Tint = (0.96, 0.9, 0.76, 0)
    for s in (-1, 1):
        bend = lambda u, v, s=s: np.c_[s * (0.002 + 0.09 * u), (v - 0.5) * 0.134, 0.006 + 0.011 * np.sin(np.clip(u * 1.25, 0, 1) * math.pi) ** 0.8 * (1 if s > 0 else 0.7) + 0.0015 * (1 - u)]
        p.grid(bend if s > 0 else (lambda u, v, b=bend: b(1 - u, v)), 6, 1, "paper", page)
    for i in range(9):  # the tabs, cut like steps
        level(p, 0.0915, 0.052 - 0.0135 * i, 0.099, 0.0645 - 0.0135 * i, 0.0068, "paper", ink("#8a2a28" if i % 2 else "#d8ccb0"))
    p.poly([(0.071, -0.066, 0.0084), (0.0915, -0.066, 0.0072), (0.0915, -0.03, 0.0072), (0.082, -0.036, 0.0078)], "paper", (0.62, 0.56, 0.46, 0))  # where the thumb goes
    with at(p, (0, 0, 0.0186), pitch=-90):
        blue, black = ink("#1c2a5a"), ink("#201c1a")
        write(p, "RUTH", 0.012, 0.05, 0.009, blue, pen=0.13, wob=0.05)
        for i, (text, dye) in enumerate((("555-0142", blue), ("555-0177", black), ("555-0119", blue), ("555-0163", black))):
            z = 0.034 - 0.0145 * i
            write(p, text, 0.014, z, 0.0072, dye, pen=0.13, wob=0.06)
            if i < 3:
                quad(p, 0.011, z + 0.003, 0.066, z + 0.0041, "paper", dye, -0.0022)
        write(p, "PETER", 0.012, -0.034, 0.008, black, pen=0.13, wob=0.05)
    for i in range(7):  # the other page: only lines of writing
        z = 0.052 - 0.0155 * i
        for x0, x1 in ((-0.084, -0.05 - 0.004 * (i % 3)), (-0.043, -0.014 - 0.005 * (i % 2))):
            level(p, x0, z, x1, z + 0.003, 0.0164 if x0 > -0.06 else 0.0128, "paper", ink("#3a4468"))


def spectacles(p: Mesh) -> None:
    """Folded, lenses down toward -y: thick, with wings at their corners."""
    t = srgb("#5a3428", "plastic")
    for s in (-1, 1):
        q = np.linspace(0, 2 * math.pi, 11)
        ring = np.c_[s * 0.034 + 0.025 * np.cos(q) + s * 0.005 * np.clip(np.sin(q), 0, 1), np.full(11, 0.0), 0.021 + 0.019 * np.sin(q) + 0.004 * np.clip(np.sin(q), 0, 1) * np.clip(np.cos(q) * s, 0, 1)]
        p.tube(ring, 0.0026, "plastic", 4, t, caps=False)
        p.tube([(s * 0.06, 0, 0.032), (s * 0.064, 0.006, 0.032), (s * 0.055, 0.014 + 0.004 * s, 0.03), (-s * 0.045, 0.014 + 0.005 * s, 0.026), (-s * 0.062, 0.014 + 0.005 * s, 0.014)], 0.0022, "plastic", 4, t, caps=False)
    p.tube([(-0.0095, 0, 0.028), (0, 0, 0.032), (0.0095, 0, 0.028)], 0.0024, "plastic", 4, t, caps=False)


def teacup(p: Mesh, drink: str = "", skin: bool = False, rim: Tint = GOLD, dye: str = "#a85a66", saucer: bool = True, sides: int = 12) -> None:
    """Thin china with a gold line and a ring of roses; its saucer."""
    if not drink and saucer:  # seen on a shelf: bowl, plate, a gold line
        p.lathe([(0.03, 0.001), (0.0735, 0.0155), (0.03, 0.006)], "glaze", sides, tint=CREAM)
        p.lathe([(0.02, 0.006), (0.031, 0.026), (0.0425, 0.064), (0.036, 0.05), (0.0005, 0.02)], "glaze", sides, tint=CREAM)
        p.lathe([(0.0362, 0.0385), (0.0414, 0.0545)], "glaze", sides, tint=srgb(dye, "glaze"))
        p.tube([(0.036, 0, 0.052), (0.058, 0, 0.05), (0.055, 0, 0.032), (0.031, 0, 0.026)], 0.0028, "glaze", 3, CREAM, caps=False)
        return
    if saucer:
        p.lathe([(0.03, 0.001), (0.05, 0.005), (0.0735, 0.0155)], "glaze", sides, tint=dim(CREAM, 0.8))
        p.lathe([(0.0735, 0.0155), (0.07, 0.0145), (0.044, 0.0068), (0.0005, 0.0055)], "glaze", sides, tint=CREAM)
        p.lathe([(0.0738, 0.0163), (0.0705, 0.0154)], "chrome", sides, tint=rim)
    z = 0.006 if saucer else 0.0
    p.lathe(rounded([(0.018, z), (0.02, z + 0.006), (0.031, z + 0.022), (0.038, z + 0.045), (0.0425, z + 0.058)], 1), "glaze", sides, tint=CREAM)
    p.lathe([(0.0425, z + 0.058), (0.036, z + 0.044)], "glaze", sides, tint=CREAM)
    p.lathe([(0.0432, z + 0.0565), (0.0428, z + 0.0595)], "chrome", sides, tint=rim)
    p.lathe([(0.0345, z + 0.031), (0.0392, z + 0.044)], "glaze", sides, tint=srgb(dye, "glaze"))
    q = np.linspace(-1.3, 1.3, 6)
    p.tube(np.c_[0.036 + 0.022 * np.cos(q), q * 0, z + 0.036 + 0.017 * np.sin(q)], 0.0028, "glaze", 5, CREAM, caps=False)
    if drink:
        disc(p, (0, 0, z + 0.044), 0.0365, "glaze", srgb(drink, "glaze"), sides)
        if skin:  # it has stood so long that it has drawn a skin, torn at one edge
            p.poly([(x, y, z + 0.0448) for x, y in blob(-0.002, 0.002, 0.029, 3, 14)], "trim", srgb("#8a6440", "trim"))
            p.poly([(x, y, z + 0.0456) for x, y in blob(-0.008, 0.007, 0.012, 7, 8)], "trim", srgb("#a07c54", "trim"))


def telephone_table(a: Asset) -> None:
    p, h = a.near, 0.60
    with at(p, (3.33, 1.30, 0)):
        a.solid_circle((0, 0), 0.29)
        small_table(p, 0.30, h)
        with at(p, (0, 0, h - 0.004)):
            doily(p, 0.262)
            doily(p, 0.075, 0.0028, (0.125, 0.205), 0.8)
            with at(p, (-0.075, 0.06, 0.002), 128):
                telephone(p)
            with at(p, (0.12, 0.06, 0.003), -58):
                receiver(p)
                end = p.world((0.084, 0.012, 0.03))
            to = local(p, end[None])[0]
            p.tube(coil(11, 0.0072, [to, to + (0.02, -0.03, -0.022), (0.06, -0.035, 0.008), (0.0, -0.01, 0.009), (-0.03, 0.0, 0.012)], 5), 0.0022, "plastic", 3, srgb("#15120f", "plastic"), caps=False)
            with at(p, (0.035, -0.165, 0.002), 102):
                address_book(p)
                pencil(p, -0.045, -0.018, 74, "#b8902c", 0.12, 0.02)
            with at(p, (0.185, -0.075, 0.002), 70):
                spectacles(p)
            standing(p, -0.04, 0.235, 0.002, 8, 0.088, 0.108, "david11", 6)  # its pale place is empty on the wall in the hall
            with at(p, (0.125, 0.205, 0.003), 150):
                teacup(p, "#4a2a12", True)
                p.tube([(-0.055, -0.03, 0.017), (0.0, -0.06, 0.017), (0.02, -0.065, 0.0175)], [0.0018, 0.0018, 0.0065], "chrome", 5, srgb("#a8a49a", "chrome"))
            # What the paperboy gets every year, propped against the telephone since the afternoon
            with at(p, (-0.212, 0.128, 0.002), -118, pitch=-15):
                p.box((-0.06, 0, 0), (0.06, 0.003, 0.082), "trim", (0.6, 0.57, 0.48, 0), skip="b")
                write(p, "PAPERBOY", 0, 0.034, 0.0135, ink("#1c2a5a"), -0.0008, 0.13, 0.05, middle=True)
                p.poly([(-0.06, -0.0009, 0.012), (0.06, -0.0009, 0.012), (0.06, -0.0009, 0.018), (-0.06, -0.0009, 0.018)], "plastic", srgb("#a01c20", "plastic"))
                for s in (-1, 1):
                    p.tube([(0.03, -0.001, 0.015), (0.03 + s * 0.014, -0.005, 0.024), (0.03 + s * 0.017, -0.004, 0.013), (0.03, -0.001, 0.015)], 0.0018, "plastic", 3, srgb("#a01c20", "plastic"), caps=False)
        cable(p, [(-0.12, 0.17, h + 0.008), (-0.16, 0.29, h - 0.01), (-0.15, 0.32, 0.3), (-0.14, 0.34, 0.006), (-0.08, 0.60, 0.004), (0.24, 0.70, 0.004), (0.7, 0.66, 0.004)], 0.0026, srgb("#2a2018", "plastic"), 3, 3)
    knitting(a, 3.52, 1.74)


def knitting(a: Asset, x: float, y: float) -> None:
    """A basket with wool, and in it the second mitten, half done: outside the last pair on the line has only one."""
    p, rng = a.near, np.random.default_rng(8)
    red, straw = srgb("#8c1f22", "wool"), srgb("#8a6236", "wood_raw")
    a.solid_circle((x, y), 0.15, 0.3)
    with at(p, (x, y, 0), 24):
        n = 20
        q = np.arange(n + 1) / n * 2 * math.pi
        rows = [(0.105, 0.004), (0.125, 0.05), (0.137, 0.1), (0.142, 0.15), (0.146, 0.162), (0.136, 0.158), (0.115, 0.06)]
        v = np.vstack([np.c_[r * np.cos(q) * 1.15, r * np.sin(q) * 0.92, np.full(n + 1, z)] for r, z in rows])
        weave = np.array([dim(straw, 0.75 + 0.5 * ((i + j) % 2) if j < 4 else 0.5) for j in range(len(rows)) for i in range(n + 1)])
        p.add(v, [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(len(rows) - 1) for i in range(n)], "wood_raw", weave, smooth=True)
        s = np.linspace(0, math.pi, 9)
        p.tube(np.c_[0.158 * np.cos(s), s * 0 + 0.01 * np.sin(s), 0.15 + 0.15 * np.sin(s)], 0.007, "wood_raw", 5, straw)
        for cx, cy, r, hue in ((-0.06, 0.035, 0.05, "#8c1f22"), (0.045, 0.04, 0.046, "#d8ccb0"), (0.0, -0.05, 0.044, "#8c1f22"), (-0.085, -0.04, 0.034, "#33564a"), (0.09, -0.02, 0.036, "#8c1f22")):
            t = srgb(hue, "wool")
            ball(p, (cx, cy, 0.12), r, "wool", t, 8, 4)
            for _ in range(1):  # the last turns of the thread
                yaw, tip = float(rng.uniform(0, 180)), float(rng.uniform(20, 70))
                with at(p, (cx, cy, 0.12), yaw, pitch=tip):
                    p.tube([(r * 1.01 * math.cos(b), r * 1.01 * math.sin(b), 0) for b in np.linspace(0, 6.283, 7)], 0.0018, "wool", 3, dim(t, 1.25), caps=False)
        with at(p, (0.02, -0.115, 0.172), -14, pitch=-64):  # it hangs out over the rim
            wide = lambda v: 0.036 + 0.007 * np.sin(np.clip(v, 0, 1) * 2.6)
            for side in (-1, 1):
                p.grid(lambda u, v, side=side: np.c_[(u * 2 - 1) * wide(v) * -side, side * 0.009 * np.sin(u * math.pi) ** 0.5, -0.125 * (1 - v)], 5, 5, "wool", red)
            p.grid(lambda u, v: np.c_[(u * 2 - 1) * 0.0365, -0.0105 * np.sin(u * math.pi) ** 0.5, -0.125 + 0.035 * v], 5, 1, "wool", srgb("#d8ccb0", "wool"))
            for q0, q1 in (((-0.1, -0.004, 0.012), (0.09, 0.006, -0.006)), ((0.085, -0.006, 0.02), (-0.06, 0.004, 0.0)), ((-0.03, 0.01, 0.05), (0.05, 0.0, -0.012))):
                p.tube([q0, q1], 0.0019, "chrome", 5, srgb("#8a98a2", "chrome"))
        cable(p, [(0.03, -0.12, 0.17), (0.09, -0.16, 0.1), (0.15, -0.17, 0.006), (0.23, -0.1, 0.004), (0.2, 0.0, 0.004)], 0.0016, red, 3, mat="wool")
        ball(p, (0.215, 0.03, 0.028), 0.028, "wool", red, 8, 5)


# --- The room
def living(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    window(a)
    her_chair(a)
    telephone_table(a)
    couch(a)
    low_table(a)
    mantel(a)
    console(a)
    shelves(a)
    presents(a)
    woven(p, first, len(p.faces))
    rug(p, 3.12, 2.62, 1.75, 2.35)
    walls(p)
    trimmed(p, first, (1.05, 0.18, 4.92, 4.45))


def woven(p: Mesh, first: int, last: int) -> None:
    """Cloth is knit finer than the palette's, as in every house."""
    for i in range(first, last):
        if k := WEAVE.get(p.mats[i]):
            p.uvs[i] = p.uvs[i] * k


def trimmed(p: Mesh, first: int, box: tuple[float, float, float, float]) -> None:
    """Takes out what nobody can come to see, of the faces since `first`: undersides below the eye, backs that stand against a wall of the room (x0, y0, x1, y1). What is left has more of the picture of light."""
    v = local(p, np.vstack(p.verts))
    x0, y0, x1, y1 = box
    keep = [*range(first)]
    for i in range(first, len(p.faces)):
        q = v[list(p.faces[i])]
        n = np.cross(q[1] - q[0], q[2] - q[0]) + (np.cross(q[2] - q[0], q[3] - q[0]) if len(q) > 3 else 0)
        size = float(np.linalg.norm(n))
        if size < 1e-12 or p.mats[i] == "lit":
            keep.append(i)
            continue
        n, c = n / size, q.mean(0)
        wall = (n[0] < -0.93 and c[0] < x0 + 0.2) or (n[0] > 0.93 and c[0] > x1 - 0.2) or (n[1] < -0.93 and c[1] < y0 + 0.16) or (n[1] > 0.93 and c[1] > y1 - 0.2)
        if not (n[2] < -0.95 and c[2] < 1.12 or wall):
            keep.append(i)
    for part in (p.faces, p.uvs, p.mats, p.tints, p.smooth):
        part[:] = [part[i] for i in keep]


def pole(p: Mesh, x: float, z: float) -> None:
    """A curtain rod with an acorn at each end, x to both sides."""
    p.tube([(-x, 0, z), (x, 0, z)], 0.0115, "chrome", 7, GOLD, caps=False)
    for s in (-1, 1):
        p.tube([(s * x, 0, z), (s * (x + 0.012), 0, z), (s * (x + 0.03), 0, z), (s * (x + 0.055), 0, z), (s * (x + 0.07), 0, z)], [0.013, 0.02, 0.026, 0.016, 0.001], "chrome", 7, GOLD, caps=False)


def embers(p: Mesh) -> None:
    """What is left of a fire lit for company: two logs burnt through on an iron grate, a bed that still breathes under them, ash. Its front at y 0, its floor at z 0.006."""
    rng = np.random.default_rng(12)
    iron: Tint = (0.05, 0.048, 0.046, 0)
    for i in range(5):
        x = -0.24 + 0.12 * i
        p.tube([(x, 0.27, 0.05), (x, 0.05, 0.045), (x, 0.03, 0.115)], 0.009, "metal", 5, iron, caps=False)
    p.tube([(-0.27, 0.06, 0.038), (0.27, 0.06, 0.038)], 0.009, "metal", 5, iron)

    def bed(x: float, y0: float, y1: float, nu: int, nv: int, z: float, tall: float) -> tuple[np.ndarray, list[tuple[int, ...]], np.ndarray]:
        u, v = (q.ravel() for q in np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1)))
        rise = (np.sin(u * math.pi).clip(0) * np.sin(v * math.pi).clip(0)) ** 0.5
        q = np.c_[-x + 2 * x * u + rng.normal(0, 0.006, len(u)), y0 + (y1 - y0) * v, z + rise * tall * rng.uniform(0.55, 1.3, len(u))]
        return q, [(j * (nu + 1) + i, j * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i) for j in range(nv) for i in range(nu)], rise

    v, f, rise = bed(0.33, 0.01, 0.3, 9, 3, 0.0052, 0.03)
    p.add(v, f, "concrete", np.c_[np.outer(rng.uniform(0.35, 0.65, len(v)) * (0.5 + 0.5 * rise), (0.62, 0.6, 0.58)), np.zeros(len(v))], smooth=True)
    v, f, rise = bed(0.25, 0.05, 0.27, 12, 4, 0.052, 0.014)
    hot = np.clip(rng.uniform(-0.3, 1.0, len(v)), 0, 1) ** 1.5 * rise * 0.8
    p.add(v, f, "lit", np.c_[np.full(len(v), 0.95), 0.06 + 0.22 * hot, 0.006 + 0.03 * hot, np.clip((0.03 + 1.5 * hot) / 8, 0, 1)], smooth=True)
    char, ash = np.array((0.045, 0.036, 0.032)), np.array((0.36, 0.35, 0.33))
    for a, b, r in (((-0.29, 0.10, 0.128), (-0.02, 0.12, 0.108), 0.045), ((0.05, 0.13, 0.112), (0.28, 0.11, 0.132), 0.043), ((-0.25, 0.21, 0.13), (0.26, 0.2, 0.135), 0.05), ((-0.13, 0.12, 0.207), (0.15, 0.185, 0.209), 0.03)):
        n, sides = 5, 8
        q = np.arange(sides + 1) / sides * 2 * math.pi - math.pi / 2
        rough = rng.uniform(0.82, 1.15, (n + 1, sides)) * np.array([0.86, 1, 1, 1, 1, 0.82])[:, None]
        rough = np.c_[rough, rough[:, :1]]
        t = np.linspace(0, 1, n + 1)
        c = np.array(a) + np.outer(t, np.subtract(b, a))
        w = np.stack([np.broadcast_to(c[:, None, 0], rough.shape), c[:, None, 1] + r * rough * np.cos(q), c[:, None, 2] + r * rough * np.sin(q)], -1).reshape(-1, 3)
        up = np.broadcast_to(np.sin(q), rough.shape)
        white = (np.clip((up - 0.2) * 1.3, 0, 1) * rng.uniform(0.15, 1.0, rough.shape)).ravel()[:, None]
        heat = (np.clip(rng.uniform(-0.5, 1.0, rough.shape), 0, 1) * np.clip(0.6 - up, 0, 1)).ravel()
        k = sides + 1
        cell = [(j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i) for j in range(n) for i in range(sides)]
        low = [i in (0, 1, 6, 7) for _ in range(n) for i in range(sides)]
        p.add(w, [g for g, o in zip(cell, low, strict=True) if not o], "bark_maple", np.c_[char + (ash - char) * white, np.zeros(len(w))], np.c_[np.tile(q * r * 2, n + 1), np.repeat(t * 0.5, k)], smooth=True)
        p.add(w, [g for g, o in zip(cell, low, strict=True) if o], "lit", np.c_[np.full(len(w), 0.95), 0.08 + 0.24 * heat, 0.008 + 0.03 * heat, np.clip((0.012 + 1.9 * heat) / 8, 0, 1)], smooth=True)
        for j, turn in ((0, 1), (n, -1)):
            p.poly(w.reshape(n + 1, k, 3)[j, :-1][::-turn], "bark_maple", (0.08, 0.06, 0.055, 0))


def couch(a: Asset) -> None:
    """The sofa for company, stiff still in its left corner; the afghan in waves that everybody's grandmother crocheted, crochet wherever a head or a hand might lie. Beside it the second lamp."""
    p, rng = a.near, np.random.default_rng(4)
    with at(p, (1.54, 2.57, 0), 90):
        a.solid_box(-0.93, -0.45, 0.93, 0.47, 0.9)
        k = len(p.faces)
        sofa(p, rng, "sage", 2, wide=1.85)
        whole = range(k, len(p.faces))
        # Between cushions and arms the padding goes on, or one looked down into the frame
        green = cloth_of("sage")[1]
        for s in (-1, 1):
            puff(p, (s * 0.755 - 0.048, -0.415, 0.24), (s * 0.755 + 0.048, 0.24, 0.485), 0.03, "wallpaper" if cloth_of("sage")[0] == "wallpaper" else cloth_of("sage")[0], dim(green, 0.8), 0.004, 1, skip="bk", shade=0.3)
        puff(p, (-0.05, 0.09, 0.33), (0.05, 0.25, 0.452), 0.03, cloth_of("sage")[0], dim(green, 0.62), 0.0, 1, skip="bk")
        whole = range(k, len(p.faces))
        # The afghan: down the back, tucked by somebody's weight into the crease, over the seat and its front edge
        path = np.array([(0.47, 0.60), (0.47, 0.90), (0.40, 0.985), (0.27, 0.99), (0.185, 0.92), (0.125, 0.66), (0.10, 0.505), (0.02, 0.51), (-0.30, 0.515), (-0.445, 0.50), (-0.485, 0.42), (-0.49, 0.33)])
        run = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
        nu, nv = 18, 30
        u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
        zig = (0.5 - 0.5 * np.cos(np.arange(nu + 1) * math.pi / 3)) * 0.045
        w = np.clip(v * (run[-1] - 0.045) + zig, 0, run[-1])
        side = (0.5 - u) * 2 * (0.302 + 0.006 * np.cos(v * nv * math.pi / 2)) + 0.012 * np.sin(v * 5)  # each turn of the hook at the edge a little wave
        start = np.stack([0.385 + side, np.interp(w, run, path[:, 0]), np.interp(w, run, path[:, 1])], -1)
        rest = np.stack([0.31 - side, v * (run[-1] - 0.045) * 1.015 + zig], -1)
        crease = np.abs(w - run[6]) < 0.024
        x = fall(start, rest, crease, onto=shapes(p, whole), thick=0.017, seconds=1.3, stiff=0.12, rub=0.8, seed=4)
        dye = [srgb(c, "wool") for c in ("#5e3a22", "#b06a2c", "#d8caa4", "#6c6a34", "#d8caa4", "#b06a2c")]
        draped(p, x, rest, "wool", lambda i, j: dye[(j // 2 + 1) % 6], mm=1.5)
        own = np.random.default_rng(8)
        for i in range(2 * nu):  # its fringe, knotted in bundles
            c = x[-1, i // 2] * (1 - i % 2 / 2) + x[-1, min(nu, i // 2 + 1)] * (i % 2 / 2) + (0, -0.003, 0.004)
            d = np.array([float(own.normal(0, 0.007)), -0.004 + float(own.normal(0, 0.003)), -float(own.uniform(0.055, 0.075))])
            q = np.array([c + (0.0035, 0, 0), c - (0.0035, 0, 0), c + d * 0.3 - (0.0025, 0.003, 0), c + d - (0.008, 0, 0), c + d + (0.008, 0, 0), c + d * 0.3 + (0.0025, -0.003, 0)])
            p.add(q, [(1, 2, 5, 0), (2, 3, 4, 5)], "wool", dim(dye[0], float(own.uniform(0.85, 1.3))), smooth=True)
        path2 = np.array([(0.5, 0.78), (0.5, 1.02), (0.36, 1.06), (0.2, 1.0), (0.09, 0.74)])
        run2 = np.r_[0, np.cumsum(np.hypot(*np.diff(path2, axis=0).T))]
        for mid in (-0.42,):
            laid(p, whole, lambda u, v, mid=mid: np.c_[mid + 0.19 - 0.36 * u + 0.015 * v, np.interp(v * run2[-1], run2, path2[:, 0]), np.interp(v * run2[-1], run2, path2[:, 1])], 10, 14, "lace", COTTON, rounds=(5, 9), slack=1.02, seconds=1.2, rub=0.8, stiff=0.3, thick=0.010)
        for s in (-1, 1):
            laid(p, whole, lambda u, v, s=s: np.c_[s * 0.835 + (u - 0.5) * 0.3, -0.42 + 0.26 * v + 0.02 * u, 0.72 - 0.4 * np.abs(u - 0.5) ** 2], 10, 6, "lace", COTTON, rounds=(4, 4), thick=0.007, seconds=1.2, rub=0.85, stiff=0.12)
        with at(p, (-0.52, 0.02, 0.455), 14, pitch=-16):
            pillow(p, 0.36, "wool", srgb("#6e2a34", "wool"), 1)
            with at(p, (0, -0.095, 0.18)):  # needlepoint: a wreath of roses
                for i in range(9):
                    q = i / 9 * 6.283
                    p.poly([(0.075 * math.cos(q) + 0.02 * math.cos(b), 0.008 * abs(math.cos(q)), 0.075 * math.sin(q) + 0.02 * math.sin(b)) for b in np.arange(6) * math.pi / 3], "wool", srgb(("#c08a88", "#7a8a58", "#d8b890")[i % 3], "wool"))
    with at(p, (1.38, 3.80, 0)):
        a.solid_circle((0, 0), 0.24)
        small_table(p, 0.245, 0.56)
        with at(p, (0, 0, 0.556)):
            doily(p, 0.2)
            milk_lamp(a, 0.12)
            standing(p, 0.07, -0.15, 0.002, 18, 0.11, 0.137, "armchair", 1)
            with at(p, (0.165, 0.06, 0.002)):  # peppermints for whoever comes
                p.lathe(rounded([(0.02, 0), (0.026, 0.006), (0.045, 0.026), (0.05, 0.04)], 1), "glaze", 12, tint=srgb("#9ab0a0", "glaze"))
                p.lathe([(0.05, 0.04), (0.044, 0.036), (0.03, 0.02), (0.0005, 0.016)], "glaze", 12, tint=srgb("#9ab0a0", "glaze"))
                for i in range(6):
                    with at(p, (0.024 * math.cos(i * 1.3), 0.024 * math.sin(i * 1.3), 0.034 + 0.003 * (i % 2)), 40 * i, pitch=14):
                        p.lathe([(0.011, -0.004), (0.012, 0), (0.0095, 0.004), (0.0005, 0.0045)], "plastic", 7, tint=srgb(("#d8d0c4", "#b8282a")[i % 2], "plastic"))


def milk_lamp(a: Asset, much: float, tall: float = 1.0) -> None:
    """White glass with a painted rose, a small shade: burns low."""
    p = a.near
    with at(p, scale=tall):
        p.lathe([(0.052, 0), (0.05, 0.01), (0.03, 0.016)], "chrome", 12, tint=BRASS_C)
        p.lathe(rounded([(0.03, 0.016), (0.055, 0.045), (0.064, 0.085), (0.05, 0.13), (0.022, 0.165), (0.026, 0.18)], 1), "glaze", 12, tint=CREAM)
        for q, z, r, hue in ((-1.9, 0.09, 0.017, "#a85a66"), (-1.55, 0.072, 0.012, "#5f7a54"), (-2.25, 0.11, 0.011, "#5f7a54"), (-1.7, 0.115, 0.011, "#c08088"), (1.0, 0.09, 0.017, "#a85a66"), (1.35, 0.075, 0.012, "#5f7a54")):
            c = np.array([0.0645 * math.cos(q), 0.0645 * math.sin(q), z])
            side = np.array([-math.sin(q), math.cos(q), 0])
            p.poly([c + side * r * math.cos(b) + np.array([math.cos(q) * -0.002 * abs(math.cos(b)), 0, r * math.sin(b)]) for b in np.arange(6) * math.pi / 3], "glaze", srgb(hue, "glaze"))
        p.lathe([(0.008, 0.18), (0.008, 0.25)], "chrome", 7, tint=BRASS_C)
        silk(p, 0.215, 0.125, 0.07, 0.155, "#ffb25a", 0.85, 12)
        a.lamp("table", (0, 0, 0.285), much, room="living", size=0.025)


def low_table(a: Asset) -> None:
    """The oval table before the sofa: the album lies open on it, and the dish of ribbon candy that has stuck together since last year."""
    p = a.near
    top = 0.42
    with at(p, (2.42, 2.66, 0), 91):
        a.solid_box(-0.42, -0.2, 0.42, 0.2, top)
        n = 32
        q = np.arange(n) / n * 2 * math.pi
        ring = lambda s, z: np.c_[0.47 * np.cos(q) * s, 0.235 * np.sin(q) * s, np.full(n, z)]
        loft(p, [ring(0.95, top - 0.026), ring(1.0, top - 0.016), ring(1.0, top - 0.005), ring(0.98, top)], "walnut", WOOD)
        for sx in (-1, 1):
            for sy in (-1, 1):
                p.tube([(sx * 0.3, sy * 0.11, top - 0.02), (sx * 0.32, sy * 0.13, 0.26), (sx * 0.31, sy * 0.125, 0.1), (sx * 0.35, sy * 0.16, 0.006)], [0.024, 0.02, 0.013, 0.015], "walnut", 6, WOOD, caps=False)
        with at(p, (0, 0, top)):
            doily(p, 0.16, 0.0015, (0.2, 0.0))
            with at(p, (0.24, 0.02, 0.002)):
                p.lathe(rounded([(0.035, 0), (0.03, 0.008), (0.014, 0.022), (0.03, 0.04), (0.07, 0.058), (0.082, 0.075)], 1), "glaze", 12, tint=CREAM)
                p.lathe([(0.082, 0.075), (0.05, 0.056), (0.0005, 0.048)], "glaze", 12, tint=CREAM)
                for i, (hue, yaw) in enumerate((("#a8242a", 10), ("#3a7a48", 75), ("#d8a030", 130), ("#d8ccb8", 40))):  # ribbon, folded to and fro
                    with at(p, (0.028 * math.cos(i * 2.2), 0.028 * math.sin(i * 2.2), 0.066 + 0.006 * (i % 3)), yaw):
                        t = np.linspace(0, 1, 9)
                        way = np.c_[-0.028 + 0.056 * t, 0.012 * np.sin(t * 19), np.zeros(9)]
                        for turn in (1, -1):
                            p.add(np.vstack([way, way + (0, 0, 0.02)]), [(j, j + 1, 10 + j, 9 + j)[::turn] for j in range(8)], "plastic", srgb(hue, "plastic"), smooth=True)
            with at(p, (-0.14, -0.015, 0.0), 184):  # the album, turned to whoever sits on the sofa
                p.bevel_box((-0.19, -0.135, 0), (0.19, 0.135, 0.012), 0.004, "plastic", srgb("#4a2420", "plastic"))
                for s in (-1, 1):
                    f = lambda u, v, s=s: np.c_[s * 0.183 * u, (v - 0.5) * 0.255, 0.013 + 0.014 * np.sin(np.clip(u * 1.1, 0, 1) * math.pi) ** 0.7]
                    p.grid(f if s > 0 else (lambda u, v, f=f: f(1 - u, v)), 5, 1, "paper", ink("#26211e"))
                for x, y, w, h, name, r in ((-0.135, 0.05, 0.062, 0.078, "baby_anna", 2), (-0.055, 0.052, 0.056, 0.07, "baby_mark", -3), (-0.095, -0.06, 0.085, 0.065, "presents", -2), (0.05, 0.05, 0.056, 0.07, "baby_susan", 1), (0.128, 0.048, 0.058, 0.073, "baby_david", 4), (0.06, -0.055, 0.082, 0.063, "dough", -1)):
                    with at(p, (x, y, 0.0285), r, pitch=-90):
                        framed(p, "snaps", name, w, h, "paper", (0.9, 0.88, 0.82, 0), 0.004)
                for i in range(4):  # the corners of one that is gone
                    x, y = 0.112 + 0.052 * (i % 2), -0.085 + 0.064 * (i // 2)
                    s, t = (1, -1)[i % 2], (1, -1)[i // 2]
                    p.poly([(x, y, 0.0282), (x + s * 0.01, y, 0.0282), (x, y + t * 0.01, 0.0282)][:: s * t], "paper", ink("#8a7a5c"))
            with at(p, (-0.36, 0.09, 0.001), 40):  # and the glass she needed for it
                q2 = np.linspace(0, 2 * math.pi, 13)
                p.tube(np.c_[0.034 * np.cos(q2), 0.034 * np.sin(q2), np.full(13, 0.006)], 0.0036, "chrome", 5, BRASS_C, caps=False)
                p.tube([(0.036, 0, 0.006), (0.055, 0, 0.007), (0.115, 0, 0.007)], [0.004, 0.0065, 0.0075], "plastic", 7, srgb("#1c1612", "plastic"))


def rug(p: Mesh, cx: float, cy: float, w: float, d: float) -> None:
    """Red and blue, from a mill in New England and not from the East; forty years of feet have brought its threads up along the way to the dining room."""
    warp_ = srgb("#a8967a", "carpet")
    red, navy, sand, rose, green, dark = (srgb(c, "carpet") for c in ("#6a2422", "#262f42", "#b09468", "#9a5a4c", "#4a5a46", "#2a1a1a"))

    def poly(pts: Sequence[tuple[float, float]], z: float, t: Tint) -> None:
        pts_ = np.asarray(pts, float)
        k = np.array([0.72 * tread(x + cx, y + cy) ** 1.4 for x, y in pts_])[:, None]
        jitter = 1 + 0.05 * np.sin(pts_[:, :1] * 31 + pts_[:, 1:] * 17)
        tint = np.c_[(np.array(t[:3]) * (1 - k) + np.array(warp_[:3]) * k) * jitter, np.zeros(len(pts_))]
        p.add(np.c_[pts_ + (cx, cy), np.full(len(pts_), z)], [range(len(pts_))], "carpet", tint)

    def band(a0: float, a1: float, t: Tint, z: float = 0.007) -> None:  # a frame, a0 to a1 from the edge
        x0, y0, x1, y1 = w / 2 - a0, d / 2 - a0, w / 2 - a1, d / 2 - a1
        for s in (-1, 1):
            for long, o, i, flip in ((d, x0, x1, False), (w, y0, y1, True)):
                e0, e1 = (y0, y1) if not flip else (x0, x1)
                m = max(2, round(long / 0.42))
                for j in range(m):
                    a_, b_ = -1 + 2 * j / m, -1 + 2 * (j + 1) / m
                    q = [(s * o, e0 * a_), (s * o, e0 * b_), (s * i, e1 * b_), (s * i, e1 * a_)]
                    q = [(y, x) for x, y in q] if flip else q
                    c = sum(q[k][0] * q[(k + 1) % 4][1] - q[(k + 1) % 4][0] * q[k][1] for k in range(4))
                    poly(q if c > 0 else q[::-1], z, t)

    def star(x: float, y: float, r: float, n: int, k: float, t: Tint, z: float, turn: float = 0, flat: float = 1) -> None:
        b = turn + np.arange(2 * n) * math.pi / n
        rr = np.where(np.arange(2 * n) % 2, r * k, r)
        poly([(x + q * math.cos(c), y + q * flat * math.sin(c)) for q, c in zip(rr, b, strict=True)], z, t)

    for a0, a1, t in ((0, 0.03, dark), (0.03, 0.042, sand), (0.042, 0.075, navy), (0.075, 0.085, sand), (0.085, 0.235, red), (0.235, 0.245, sand), (0.245, 0.275, navy), (0.275, 0.285, sand)):
        band(a0, a1, t)
    fx, fy = w / 2 - 0.285, d / 2 - 0.285
    nx, ny = 5, 7
    for i in range(nx):
        for j in range(ny):
            x0, x1, y0, y1 = (-fx + 2 * fx * i / nx, -fx + 2 * fx * (i + 1) / nx, -fy + 2 * fy * j / ny, -fy + 2 * fy * (j + 1) / ny)
            poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], 0.007, navy)
    up = 0.0084
    for s in (-1, 1):  # the border: a rosette, a leaf, a rosette
        for long, off, flip in ((d, w / 2 - 0.16, False), (w, d / 2 - 0.16, True)):
            m = round((long - 0.32) / 0.18)
            for j in range(m + 1):
                g = -(long - 0.32) / 2 + (long - 0.32) * j / m
                if flip and j in (0, m):
                    continue
                x, y = (g, s * off) if flip else (s * off, g)
                if j % 2:
                    star(x, y, 0.045, 4, 0.42, green, up, 0 if flip else math.pi / 2, 1.0)
                else:
                    star(x, y, 0.052, 4, 0.72, sand if j % 4 else rose, up, 0.4)
                    star(x, y, 0.022, 3, 0.8, navy, up + 0.0012)
    for t, r, z in ((sand, 1.0, up), (red, 0.95, up + 0.0012), (rose, 0.62, up + 0.0024), (navy, 0.55, up + 0.0036), (sand, 0.26, up + 0.0048), (red, 0.17, up + 0.006)):
        star(0, 0, 0.44 * r, 10, 0.86, t, z, math.pi / 2, 1.35)
    for sx in (-1, 1):
        for sy in (-1, 1):  # corners
            for t, k, z in ((sand, 1.0, up), (red, 0.93, up + 0.0012), (green, 0.5, up + 0.0024)):
                q = [(0, 0), (0.36, 0), (0.3, 0.09), (0.21, 0.12), (0.15, 0.22), (0.1, 0.34), (0, 0.42)]
                poly([(sx * (fx - x * k), sy * (fy - y * k)) for x, y in q][:: sx * sy], z, t)
            star(sx * 0.33, sy * 0.52, 0.05, 4, 0.4, rose, up, 0.785)
            star(sx * 0.15, sy * 0.69, 0.045, 5, 0.5, sand, up)
            star(sx * 0.46, sy * 0.2, 0.04, 5, 0.5, green, up)
    for s in (-1, 1):
        p.poly([(cx + s * w / 2, cy - d / 2, 0), (cx + s * w / 2, cy + d / 2, 0), (cx + s * w / 2, cy + d / 2, 0.007), (cx + s * w / 2, cy - d / 2, 0.007)][::s], "carpet", dark)
        rng = np.random.default_rng(5 + s)
        n = 34
        for i in range(n):  # fringe, combed by the sweeper, knotted together in places
            if rng.random() < 0.05:
                continue
            x, lean, long = cx - w / 2 + w * (i + 0.5) / n, float(rng.normal(0, 0.012)), float(rng.uniform(0.045, 0.065))
            y = cy + s * d / 2
            p.poly([(x - 0.009, y, 0.006), (x + 0.009, y, 0.006), (x + 0.006 + lean, y + s * long, 0.0025), (x - 0.006 + lean, y + s * long, 0.0025)][::-s], "wool", dim(srgb("#c8bc9c", "wool"), float(rng.uniform(0.75, 1.1))))


# --- The hearth
def mantel(a: Asset) -> None:
    p = a.near
    with on(p, "E", 4.72, 3.65):  # x to the right as one looks at it: toward the street
        embers(p)
        a.lamp("fire", (0, 0.13, 0.235), 0.03, (1, 0.3, 0.05), 0.12, "living")
        for s in (-1, 1):  # andirons with balls on them
            with at(p, (s * 0.2, -0.015, 0.006)):
                p.lathe(rounded([(0.03, 0), (0.014, 0.02), (0.011, 0.09), (0.018, 0.11), (0.01, 0.14), (0.026, 0.17), (0.022, 0.195), (0.0005, 0.21)], 1), "chrome", 7, tint=BRASS_C)
        tools(p, 0.56, -0.27)
        a.solid_circle((0.56, -0.27), 0.12, 0.7)
        with at(p, (0, 0, 1.162)):
            clock(a)
            ceramic_tree(a, -0.52, -0.095, 0.30)
            for x, lean, dy in ((-0.245, 0.004, -0.005), (0.235, -0.006, 0.006)):
                with at(p, (x, -0.09 + dy, 0)):
                    stick(p, 0.17)
                    taper(p, 0.165, 0.2, "#7a1a1e", lean)
            creche(a, 0.505, -0.095)
            cable(p, [(0.50, -0.022, 0.15), (0.46, -0.012, 0.05), (0.40, -0.010, 0.004), (0.2, -0.011, 0.003), (-0.2, -0.010, 0.003), (-0.46, -0.012, 0.003)], 0.0022, srgb("#2a4a34", "plastic"), 3, 3)  # to the plug the ceramic tree has
            standing(p, -0.365, -0.115, 0, 12, 0.105, 0.13, "old_wedding", 1)
            standing(p, 0.70, -0.10, 0, -16, 0.095, 0.12, "robert17", 0)
        # Cards over a string, tacked along the shelf's edge
        sag = lambda x: 1.126 - 0.045 * (1 - ((abs(x) - 0.33) / 0.33) ** 2)
        xs = np.linspace(-0.66, 0.66, 13)
        p.tube([(x, -0.150, sag(x)) for x in xs], 0.0016, "wool", 3, srgb("#8c1f22", "wool"), caps=False)
        for i, (x, kind, name) in enumerate(zip(np.linspace(-0.585, 0.585, 10), ("wares", "prints", "wares", "prints", "wares", "prints", "prints", "wares", "prints", "prints"), ("card_candle", "card", "card_church", "flowers_crayon", "card_robin", "bridge", "roses", "post_beach", "cardinal", "sleigh_crayon"), strict=True)):
            kind = kind if name in SHEETS[kind] else "prints"
            w, h = (0.082, 0.112) if SHEETS[kind][name].aspect < 1 else (0.115, 0.084)
            with at(p, (x, -0.1525, sag(x) + 0.001), roll=2.5 * math.sin(i * 2.3), pitch=-7 - 2 * (i % 3)):
                v = np.array([(-w / 2, 0, 0), (-w / 2, 0.028, -h), (w / 2, 0.028, -h), (w / 2, 0, 0)])
                p.add(v, [(0, 1, 2, 3), (3, 2, 1, 0)], "trim", (0.55, 0.53, 0.47, 0))
                p.add(np.array([(-w / 2, -0.0005, -h), (w / 2, -0.0005, -h), (w / 2, -0.0005, 0), (-w / 2, -0.0005, 0)]), [(0, 1, 2, 3), (3, 2, 1, 0)], "trim", (0.58, 0.56, 0.5, 0))
                with at(p, (0, 0, -h / 2)):
                    hang(p, kind, name, w - 0.008, h - 0.008, -0.0012)
        with at(p, (0.0, 0, 1.73), roll=-0.5):
            framed(p, "prints", "express", 0.86, None, "chrome", GOLD, 0.062)  # not the farm in the snow: that hangs over the fire of `candles`


def clock(a: Asset) -> None:
    """Brass, under a handle, wound on Sundays: ten to twelve."""
    p = a.near
    with at(p, (-0.005, -0.045, 0), 1.5):
        for sx in (-1, 1):
            for y in (-0.075, -0.005):
                ball(p, (sx * 0.062, y, 0.008), 0.0095, "chrome", BRASS_C, 6, 4)
        p.bevel_box((-0.082, -0.095, 0.014), (0.082, 0.012, 0.03), 0.006, "chrome", BRASS_C)
        q = np.linspace(0, math.pi, 11)
        with at(p, (0, -0.082, 0)):
            pad(p, [(-0.066, 0.03), (0.066, 0.03), *((0.066 * math.cos(b), 0.125 + 0.066 * math.sin(b)) for b in q)], 0.078, 0.007, "chrome", GOLD, back=False)
            with at(p, (0, -0.001, 0.122), pitch=90):
                p.lathe([(0.055, 0.0), (0.0555, 0.006), (0.05, 0.009), (0.047, 0.004)], "chrome", 20, tint=BRASS_C)
                disc(p, (0, 0, 0.0035), 0.048, "trim", (0.58, 0.55, 0.45, 0), 20)
            for i in range(12):
                b = math.radians(30 * i)
                r0, r1, w = (0.033, 0.043, 0.0016 if i % 3 else 0.0026)[0:3]
                d, e = np.array([math.sin(b), 0, math.cos(b)]), np.array([math.cos(b), 0, -math.sin(b)])
                c = np.array([0, -0.0052, 0.122])
                p.poly([c + d * r0 - e * w, c + d * r0 + e * w, c + d * r1 + e * w, c + d * r1 - e * w][::-1], "paper", ink("#16120e"))
            for b, long, w in ((math.radians(355), 0.024, 0.0018), (math.radians(300), 0.036, 0.0012)):
                d, e = np.array([math.sin(b), 0, math.cos(b)]), np.array([math.cos(b), 0, -math.sin(b)])
                c = np.array([0, -0.0062, 0.122])
                p.poly([c - d * 0.006 - e * w, c - d * 0.006 + e * w, c + d * long + e * w * 0.4, c + d * long - e * w * 0.4][::-1], "paper", ink("#16120e"))
        p.tube([(0.032 * math.cos(b), -0.043, 0.19 + 0.026 * math.sin(b)) for b in np.linspace(0, math.pi, 7)], 0.0036, "chrome", 6, BRASS_C, caps=False)
        a.sound("clock", (0, -0.05, 0.12))


def ceramic_tree(a: Asset, x: float, y: float, h: float) -> None:
    """Glazed green in five tiers, snow on the tips, coloured pegs lit by one bulb inside: she made it at the church in 1971."""
    p, k = a.near, h / 0.32
    with at(p, (x, y, 0), 20, scale=k):
        p.lathe(rounded([(0.078, 0), (0.08, 0.012), (0.062, 0.026), (0.05, 0.036)], 1), "glaze", 14, tint=CREAM)
        green = srgb("#1c4a30", "glaze")
        n = 15
        q = np.arange(n + 1) / n * 2 * math.pi
        for i in range(5):
            r, z = 0.094 - 0.0165 * i, 0.036 + 0.05 * i
            tip = 0.5 + 0.5 * np.cos(q * 5 + i * 1.2)
            rows = [np.c_[(rr * (1 - 0.13 * tip * c)) * np.cos(q), (rr * (1 - 0.13 * tip * c)) * np.sin(q), zz + 0.007 * tip * c] for rr, zz, c in ((r * 0.55, z + 0.004, 0), (r, z, 1), (r * 0.97, z + 0.009, 1), (r * 0.5, z + 0.058, 0.2))]
            m = n + 1
            tint = np.vstack([np.tile(np.array(green), (m, 1)) * np.array([1, 1, 1, 0]) for _ in rows])
            snow = np.r_[np.zeros(m), 0.75 * (1 - tip), 0.55 * (1 - tip), np.zeros(m)][:, None]
            tint = tint * (1 - snow) + np.array((0.75, 0.76, 0.72, 0)) * snow
            p.add(np.vstack(rows), [(j * m + c, j * m + c + 1, (j + 1) * m + c + 1, (j + 1) * m + c) for j in range(3) for c in range(n)], "glaze", tint, smooth=True)
            for j in range(5):
                b = (2 * math.pi * (j + 0.5) - i * 1.2) / 5
                hue = ("#ff3a20", "#ffb028", "#38c858", "#4080ff", "#ff70a0")[(i * 2 + j) % 5]
                with at(p, (r * 0.86 * math.cos(b), r * 0.86 * math.sin(b), z + 0.017), math.degrees(b), roll=38):
                    p.lathe([(0.0066, -0.002), (0.0004, 0.0155)], "lit", 5, tint=glow(hue, 1.7))
        with at(p, (0, 0, 0.31)):
            for b in np.arange(5) * math.tau / 5:
                p.tube([(0, 0, 0), (0.016 * math.cos(b), 0, 0.016 * math.sin(b))], [0.005, 0.0008], "lit", 4, glow("#ffc050", 2.0), caps=False)
        a.lamp("figure", (0.03, -0.15, 0.16), 0.022, (1, 0.45, 0.16), 0.07, "living")


def creche(a: Asset, x: float, y: float) -> None:
    """A stable of bark and moss, lit by one small bulb through a hole in its back, as they were sold; plaster figures, a chip out of the shepherd."""
    p = a.near
    bark, straw = (0.62, 0.46, 0.32, 0), srgb("#c4a460", "wood_raw")
    with at(p, (x, y, 0), -6):
        p.box((-0.135, -0.06, 0), (0.135, 0.07, 0.008), "wood_raw", bark, skip="b")
        level(p, -0.125, -0.052, 0.125, 0.06, 0.0086, "wood_raw", straw)
        p.poly([(-0.12, 0.066, 0.008), (0.12, 0.066, 0.008), (0.12, 0.066, 0.1), (0, 0.066, 0.165), (-0.12, 0.066, 0.1)], "wood_raw", dim(bark, 0.95))
        p.lathe([(0.0105, 0.146), (0.0105, 0.158), (0.004, 0.160)], "plastic", 8, (0, 0.044, -0.004), srgb("#2a4a34", "plastic"))
        a.bulb("c7", "white", (0, 0.044, 0.144), (0, -0.25, -1), string=67)
        for sx in (-1, 1):
            for yy in (-0.045, 0.06):
                p.tube([(sx * 0.115, yy, 0.005), (sx * 0.112, yy, 0.108)], 0.0065, "wood_raw", 5, bark, caps=False)
            u, v = np.array([sx * 0.148, 0, 0.086]), np.array([0, 0, 0.172])
            q = np.array([u + (0, -0.066, 0), v + (0, -0.066, 0), v + (0, 0.07, 0), u + (0, 0.07, 0)])
            p.add(np.vstack([q, q - (0, 0, 0.008)]), [f[::-sx] for f in ((1, 2, 3, 0), (4, 7, 6, 5), (0, 1, 5, 4), (3, 7, 6, 2)[::-1])], "wood_raw", (0.46, 0.44, 0.34, 0))
        def figure(x: float, y: float, h: float, robe: str, veil: str, lean: float = 0, yaw: float = 0) -> None:
            with at(p, (x, y, 0.009), yaw, pitch=lean):
                p.lathe(rounded([(0.30 * h, 0), (0.25 * h, 0.12 * h), (0.17 * h, 0.5 * h), (0.15 * h, 0.72 * h), (0.05 * h, 0.8 * h)], 1), "glaze", 8, tint=srgb(robe, "glaze"))
                ball(p, (0, -0.02 * h, 0.89 * h), 0.105 * h, "trim", srgb("#c49c7c", "trim"), 6, 3)
                p.grid(lambda u, v: np.c_[0.135 * h * np.cos(u * math.pi) * (0.8 + 0.5 * (1 - v)), 0.02 * h + 0.125 * h * np.sin(u * math.pi) * (0.9 + 0.7 * (1 - v)), h * (0.36 + 0.66 * np.sin(v * math.pi / 2))][:, :], 5, 2, "glaze", srgb(veil, "glaze"))
        figure(-0.042, 0.02, 0.072, "#c07a72", "#7c9cc8", -12, 28)
        figure(0.045, 0.026, 0.088, "#b8a272", "#9a7450", -4, -24)
        figure(-0.1, -0.025, 0.08, "#c8b890", "#a88862", 0, 50)
        figure(0.108, -0.035, 0.084, "#a070a0", "#d8b468", 0, -58)
        for s in (-1, 1):  # the crib
            p.tube([(s * 0.018, -0.022, 0.01), (-s * 0.018, -0.022, 0.034)], 0.0028, "wood_raw", 4, bark)
        p.bevel_box((-0.02, -0.036, 0.022), (0.02, -0.008, 0.034), 0.005, "wood_raw", straw)
        p.tube([(-0.014, -0.022, 0.037), (0.0, -0.022, 0.039), (0.016, -0.022, 0.036)], [0.0045, 0.0065, 0.003], "glaze", 6, CREAM)
        ball(p, (-0.016, -0.022, 0.039), 0.0062, "trim", srgb("#c49c7c", "trim"), 6, 4)
        for x_, y_, yaw, k in ((0.0, 0.045, 80, 1.0), (-0.07, -0.043, -20, 0.6), (0.06, -0.047, 200, 0.55)):  # the ox, two sheep
            hue = srgb("#9a7252" if k > 0.9 else "#d8d0bc", "glaze")
            with at(p, (x_, y_, 0.0088), yaw, scale=k):
                p.tube([(-0.031, 0, 0.027), (-0.02, 0, 0.027), (0.018, 0, 0.028), (0.03, 0, 0.04), (0.044, 0, 0.041), (0.052, 0, 0.037)], [0.004, 0.0145, 0.0145, 0.009, 0.0085, 0.005], "glaze", 7, hue)
                for sx in (-1, 1):
                    p.box((sx * 0.018 - 0.004, -0.009, 0), (sx * 0.018 + 0.004, 0.009, 0.02), "glaze", dim(hue, 0.8), skip="bt")
        ball(p, (0, -0.067, 0.158), 0.008, "chrome", BRASS_C, 5, 3)


def tools(p: Mesh, x: float, y: float) -> None:
    """Poker, shovel, brush on their stand, brass handles."""
    iron = srgb("#26221f", "metal")
    with at(p, (x, y, 0.014)):
        p.lathe([(0.085, 0), (0.085, 0.01), (0.05, 0.02), (0.009, 0.026), (0.008, 0.62)], "metal", 9, tint=iron)
        p.lathe(rounded([(0.012, 0.61), (0.02, 0.63), (0.012, 0.66), (0.0005, 0.675)], 1), "chrome", 6, tint=BRASS_C)
        p.tube([(-0.075, 0, 0.55), (0.075, 0, 0.55)], 0.005, "metal", 5, iron)
        p.tube([(0, -0.07, 0.55), (0, 0, 0.55)], 0.005, "metal", 5, iron)
        for k, (cx, cy) in enumerate(((-0.07, 0.0), (0.07, 0.0), (0.0, -0.066))):
            p.tube([(cx, cy, 0.62), (cx * 0.98, cy, 0.52)], [0.0095, 0.007], "chrome", 7, BRASS_C)
            p.tube([(cx * 0.98, cy, 0.52), (cx * 0.92, cy, 0.12)], 0.0048, "metal", 5, iron, caps=False)
            if k == 0:
                p.tube([(cx * 0.92, cy, 0.13), (cx * 0.9, cy, 0.05), (cx * 0.9 - 0.03, cy, 0.09)], [0.005, 0.0045, 0.002], "metal", 5, iron)
            elif k == 1:
                p.grid(lambda u, v, cx=cx, cy=cy: np.c_[cx * 0.92 + 0.05 * (u - 0.5) * (1.1 - 0.35 * v), cy - 0.014 * np.sin(u * math.pi) - 0.004, 0.045 + 0.09 * v], 4, 1, "metal", iron)
                p.grid(lambda u, v, cx=cx, cy=cy: np.c_[cx * 0.92 - 0.05 * (u - 0.5) * (1.1 - 0.35 * v), cy - 0.014 * np.sin(u * math.pi) - 0.002, 0.045 + 0.09 * v], 4, 1, "metal", iron)
            else:
                p.lathe([(0.02, 0.05), (0.024, 0.09), (0.011, 0.14)], "wood_raw", 8, (cx, cy * 0.92, 0), srgb("#6a4a28", "wood_raw"))


# --- Along the walls
def console(a: Asset) -> None:
    """A television in a walnut chest, off since the late news, and photographs on it as on every flat thing here."""
    p = a.near
    with on(p, "E", 4.92, 2.38), at(p, (0, -0.55, 0), 1.2):
        a.solid_box(-0.45, 0.0, 0.45, 0.55, 0.9)
        for sx in (-1, 1):
            for y in (0.05, 0.42):
                p.tube([(sx * 0.36, y, 0.17), (sx * 0.39, y - 0.015 if y < 0.2 else y + 0.015, 0)], [0.021, 0.012], "walnut", 7, WOOD, caps=False)
        chest(p, 0.84, 0.52, 0.165, 0.165 + 0.84 * 0.8)
        top = 0.165 + 0.84 * 0.8
        p.bevel_box((-0.435, -0.012, top - 0.004), (0.435, 0.53, top + 0.012), 0.006, "walnut", WOOD)
        with at(p, (0, 0.24, top + 0.012)):
            u = np.array([(-0.446, -0.13), (-0.442, -0.012), (-0.43, 0.0015), (0.43, 0.0015), (0.442, -0.012), (0.446, -0.15)])  # a runner, its ends hanging over
            v = np.vstack([np.c_[u[:, 0], np.full(6, y), u[:, 1]] for y in (-0.13, 0.13)])
            p.add(v, [(i, i + 1, 7 + i, 6 + i) for i in range(5)], "lace", COTTON, np.c_[np.tile(np.r_[0, 0.12, 0.137, 0.997, 1.014, 1.15], 2) * 1.3, np.repeat((0, 0.26), 6) * 1.385])
            for x, y, yaw, w, h, name, f in ((-0.33, 0.0, 34, 0.13, 0.165, "anna17", 1), (-0.17, -0.02, 30, 0.115, 0.145, "mark17", 1), (0.18, -0.03, 26, 0.115, 0.145, "susan17", 6), (0.33, 0.02, 20, 0.13, 0.165, "david17", 1)):  # turned to where she sits, and to her lamp
                standing(p, x, y, 0.002, yaw, w, h, name, f)
            with at(p, (0.02, 0.02, 0.002), 30):
                poinsettia(p, 0.8)


def chest(p: Mesh, w: float, d: float, z0: float, z1: float) -> None:
    """The set itself: veneer with a rounded edge, a green-grey tube that bulges, gilt cloth over the loudspeaker, two knobs. Front at y 0."""
    x, h, b = w / 2, z1 - z0, 0.016
    rim = lambda k, y: [(-x + k, y, z0 + k), (x - k, y, z0 + k), (x - k, y, z1 - k), (-x + k, y, z1 - k)]
    v = np.array(rim(0, d) + rim(0, b) + rim(b * 0.3, b * 0.3) + rim(b, 0.0) + rim(0.034, 0.0) + rim(0.034, 0.014))
    p.add(v, [(j * 4 + i, j * 4 + (i + 1) % 4, j * 4 + 4 + (i + 1) % 4, j * 4 + 4 + i) for j in range(5) for i in range(4)], "walnut", WOOD, smooth=True)
    y = 0.014
    split = x - 0.2
    quad(p, split, z0 + 0.034, x - 0.034, z1 - 0.034, "walnut", dim(WOOD, 0.8), y)
    # The mask, then the glass: sides bowed, corners round
    quad(p, -x + 0.034, z0 + 0.034, split, z1 - 0.034, "plastic", srgb("#1c1a18", "plastic"), y)
    cx, cz, sw, sh = (-x + 0.034 + split) / 2, (z0 + z1) / 2, split + x - 0.1, h - 0.13
    m = 40
    t = (np.arange(m) + 0.5) / m * 2 * math.pi
    ru, rv = (np.outer((1, 0.72, 0.36), np.sign(k) * np.abs(k) ** 0.36) for k in (np.cos(t), np.sin(t)))
    q = np.c_[cx + (ru * sw / 2).ravel(), (y - 0.026 + 0.012 * (ru**2 + rv**2)).ravel(), cz + (rv * sh / 2).ravel()]
    p.add(q, [*((j * m + i, j * m + (i + 1) % m, (j + 1) * m + (i + 1) % m, (j + 1) * m + i) for j in range(2) for i in range(m)), tuple(range(2 * m, 3 * m))], "glass_dark", (0.95, 1.0, 0.92, 0), smooth=True)
    o = q[:m]
    out = np.c_[cx + (o[:, 0] - cx) * 1.045, np.full(len(o), y - 0.0005), cz + (o[:, 2] - cz) * 1.06]
    p.add(np.vstack([out, o]), [(i, (i + 1) % m, m + (i + 1) % m, m + i) for i in range(m)], "chrome", GOLD, smooth=True)
    quad(p, split + 0.018, z0 + 0.06, x - 0.05, z0 + 0.36, "cloth_plain", srgb("#8a7448", "cloth_plain"), y - 0.002)
    for i in range(4):
        px = split + 0.034 + 0.03 * i
        p.box((px, y - 0.012, z0 + 0.05), (px + 0.007, y, z0 + 0.37), "walnut", WOOD, skip="k")
    for i in range(2):
        with at(p, ((split + x - 0.034) / 2, y, z1 - 0.1 - 0.095 * i), pitch=90):
            p.lathe([(0.034, 0), (0.033, 0.004), (0.023, 0.006), (0.021, 0.024), (0.0005, 0.026)], "chrome", 12, tint=GOLD if not i else BRASS_C)


def poinsettia(p: Mesh, k: float = 1.0) -> None:
    """In its foil, three stars of red leaves over green."""
    rng = np.random.default_rng(3)
    foil = srgb("#a88438", "chrome")
    with at(p, scale=k):
        n = 14
        q = np.arange(n + 1) / n * 2 * math.pi
        rows = [np.c_[r * np.cos(q), r * np.sin(q), z + wave * np.sin(q * 7)] for r, z, wave in ((0.045, 0.0, 0), (0.062, 0.09, 0.002), (0.082, 0.118, 0.009))]
        for turn in (1, -1):
            p.add(np.vstack(rows) * (1, 1, 1), [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i)[::turn] for j in ((0, 1) if turn > 0 else (1,)) for i in range(n)], "chrome", foil, smooth=False)
        disc(p, (0, 0, 0.088), 0.06, "paint", srgb("#1e140e"), 8)
        for c, r, m, hue, up in (((0, 0, 0.17), 0.115, 9, "#27452c", -0.15), ((0.045, -0.03, 0.21), 0.085, 8, "#a01a1c", 0.12), ((-0.05, -0.015, 0.225), 0.08, 8, "#b02420", 0.15), ((0.0, 0.05, 0.235), 0.085, 8, "#981618", 0.1)):
            for i in range(m):
                b = i / m * 2 * math.pi + float(rng.uniform(-0.15, 0.15))
                long, d, e = r * float(rng.uniform(0.75, 1.1)), np.array([math.cos(b), math.sin(b), 0]), np.array([-math.sin(b), math.cos(b), 0])
                o = np.array(c) + (0, 0, 0.006 * (i % 2))
                q5 = np.array([o, o + d * long * 0.45 - e * long * 0.24 + (0, 0, up * long), o + d * long + (0, 0, (up - 0.35) * long), o + d * long * 0.45 + e * long * 0.24 + (0, 0, up * long), o + d * long * 0.5 + (0, 0, (up - 0.1) * long)])
                p.add(q5, [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], "cloth_plain", dim(srgb(hue, "cloth_plain"), float(rng.uniform(0.8, 1.2))), smooth=True)
            for i in range(3):
                p.lathe([(0.0045, 0), (0.0005, 0.007)], "plastic", 4, (c[0] + 0.007 * math.cos(i * 2.1), c[1] + 0.007 * math.sin(i * 2.1), c[2] + 0.008), srgb("#b89a30", "plastic"))


def shelves(a: Asset) -> None:
    """The bookcase in the corner: an encyclopedia bought by the volume, cups from places other people went to, the wireless from before the television."""
    p = a.near
    w, d, h = 0.92, 0.27, 1.26
    with on(p, "N", 1.545, 4.445):
        a.solid_box(-w / 2 - 0.02, -d - 0.02, w / 2 + 0.02, 0)
        for s in (-1, 1):
            p.bevel_box((s * w / 2 - 0.013, -d, 0), (s * w / 2 + 0.013, 0, h), 0.004, "walnut", WOOD)
        p.bevel_box((-w / 2 - 0.03, -d - 0.02, h - 0.004), (w / 2 + 0.03, 0, h + 0.022), 0.008, "walnut", WOOD)
        quad(p, -w / 2, 0.05, w / 2, h, "walnut", dim(WOOD, 0.5), -0.004)
        p.box((-w / 2, -d + 0.012, 0), (w / 2, -d + 0.03, 0.055), "walnut", dim(WOOD, 0.8), skip="kblrt")
        for z in (0.07, 0.42, 0.72, 1.0):
            p.box((-w / 2 + 0.01, -d + 0.004, z - 0.018), (w / 2 - 0.01, -0.004, z), "walnut", WOOD, skip="klr")
        with at(p, (0, -d + 0.03, 0.07)):  # twenty volumes, one of them out
            for i in range(21):
                if i == 13:
                    continue
                with at(p, (-0.44 + 0.0405 * i, 0.006 * (i % 3 == 0), 0)):
                    book(p, 0.0385, 0.27, 0.19, srgb("#3a1c1a", "plastic"), mat="plastic", sides=i in (12, 14, 0, 20))
                    for z in (0.04, 0.2, 0.225):
                        p.add(np.array([(q, -0.0008 - 0.005 * (1 - ((q - 0.01925) / 0.01925) ** 2), z + e) for e in (0, 0.0055) for q in (0.004, 0.012, 0.0265, 0.0345)]), [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6)], "chrome", GOLD, smooth=True)
        with at(p, (0, -d + 0.035, 0.42)):  # novels, as they came by post; two lie on the rest
            x, own = -0.435, np.random.default_rng(3)
            for i, name in enumerate(SPINES[:13]):
                w, tall = float(own.uniform(0.026, 0.042)), float(own.uniform(0.2, 0.25))
                with at(p, (x, float(own.uniform(0, 0.014)), 0), roll=7.0 if i == 12 else 0):
                    book(p, w, tall, 0.155, srgb(("#5a2420", "#23384f", "#3a2a22", "#2e4632")[i % 4], "paper"), name, sides=i in (0, 12))
                x += w + 0.0014 + (0.022 if i == 11 else 0)
            with at(p, (0.115, 0.155, 0)):
                for j, (name, w) in enumerate((("book20", 0.026), ("book25", 0.022), ("book30", 0.024))):  # lying, their backs to the front
                    with at(p, (0.0, -0.14, 0.0245 * j + (0.0015 if j else 0)), 4 - 5 * j):
                        lying(p, 0.178, w, 0.11, name, srgb(("#7a6a48", "#23384f", "#7a2a24")[j], "paper"))
            standing(p, 0.375, 0.035, 0, -8, 0.13, 0.165, "firstcar", 0)
        with at(p, (0, -d + 0.06, 0.72)):
            for i, (x, dye) in enumerate(((-0.36, "#4a6a8c"), (-0.2, "#a85a66"), (-0.03, "#5f7a54"))):
                with at(p, (x, 0.03, 0), 140 + 40 * i):
                    teacup(p, dye=dye, sides=14)
            with at(p, (0.14, 0.02, 0)):
                bird(p, "#7a2a24", 1.5)
            standing(p, 0.32, 0.02, 0, -10, 0.14, 0.175, "young", 2)
        with at(p, (0, -d + 0.05, 1.0)):
            for x, name in ((-0.36, "book17"), (-0.334, "book18"), (-0.309, "book19"), (-0.285, "book21"), (-0.26, "book22")):
                with at(p, (x, 0.02, 0)):
                    book(p, 0.0235, 0.175, 0.11, srgb("#7a6a48", "paper"), name, sides=True)
            with at(p, (-0.1, 0.06, 0)):  # a dish somebody brought from the sea
                p.lathe(rounded([(0.03, 0), (0.035, 0.006), (0.07, 0.024), (0.085, 0.045)], 1), "glaze", 18, tint=srgb("#7f9c9a", "glaze"))
                p.lathe([(0.085, 0.045), (0.066, 0.026), (0.0005, 0.012)], "glaze", 18, tint=CREAM)
            standing(p, 0.22, 0.04, 0, -9, 0.19, 0.148, "dock", 1)
        with at(p, (-0.24, -0.235, h + 0.022), 6):  # the wireless
            n = 9
            q = np.linspace(0, math.pi, n)
            pad(p, [(-0.14, 0), (0.14, 0), *((0.14 * math.cos(b), 0.2 + 0.13 * math.sin(b)) for b in q)], 0.19, 0.014, "walnut", dim(WOOD, 0.8), back=False)
            with at(p, (0, -0.0012, 0)):
                p.poly([(-0.085, 0, 0.15), (0.085, 0, 0.15), *((0.085 * math.cos(b), 0, 0.21 + 0.075 * math.sin(b)) for b in np.linspace(0, math.pi, 8))], "cloth_plain", srgb("#6a5230", "cloth_plain"))
                for x in (-0.05, 0.0, 0.05):
                    p.box((x - 0.006, -0.006, 0.15), (x + 0.006, 0, 0.275 - 0.35 * abs(x)), "walnut", WOOD, skip="kb")
                quad(p, -0.05, 0.075, 0.05, 0.12, "plastic", srgb("#a88a50", "plastic"))
                quad(p, 0.012, 0.079, 0.0135, 0.116, "plastic", srgb("#7a1a18", "plastic"), -0.0008)
                for x in (-0.085, 0.0, 0.085):
                    with at(p, (x, 0, 0.042), pitch=90):
                        p.lathe([(0.015, 0), (0.013, 0.016), (0.0005, 0.018)], "plastic", 9, tint=srgb("#2a1a12", "plastic"))
        standing(p, 0.17, -0.15, h + 0.022, -5, 0.17, 0.21, "seventy", 4)


def book(p: Mesh, w: float, tall: float, deep: float, dye: Tint, name: str = "", mat: str = "paper", sides: bool = False) -> None:
    """Upright on z 0 from x 0 on, its back toward -y: that is round, with a hollow beside each joint; the boards stand a little over the pages. name: which of prints.SPINES is on it. sides: whether its boards are seen."""
    at_ = lambda u: np.c_[w * u, -0.005 * (1 - (2 * u - 1) ** 2) + 0.001]
    if name:
        covered(p, "wares", name, w, tall, lambda u, v: np.c_[at_(u), v * tall], 4, 1)
    else:
        q = at_(np.linspace(0, 1, 5))
        p.add(np.vstack([np.c_[q, np.full(5, z)] for z in (0.0, tall)]), [(i, i + 1, 6 + i, 5 + i) for i in range(4)], mat, dye, smooth=True)
    t = 0.0022
    for x0, x1 in ((0, t), (w - t, w)):
        p.box((x0, 0.001, 0), (x1, deep, tall), mat, dye, skip="bfk" + ("" if sides else "lr"))
    p.poly([(t, 0.004, tall - 0.003), (w - t, 0.004, tall - 0.003), (w - t, deep, tall - 0.003), (t, deep, tall - 0.003)], "trim", (0.44, 0.40, 0.31, 0))


def lying(p: Mesh, long: float, thick: float, deep: float, name: str, dye: Tint) -> None:
    """A book on its side, its back toward -y with the title running along it."""
    p.box((-long / 2, 0.0, 0), (long / 2, deep, thick), "paper", dye, skip="bfk")
    p.push((-long / 2, 0, 0), roll=90)
    covered(p, "wares", name, thick, long, lambda u, v: np.c_[-thick * (1 - u), -0.004 * (1 - (2 * u - 1) ** 2), v * long], 3, 1)
    p.pop()


def bird(p: Mesh, dye: str, k: float) -> None:
    """Porcelain, on a stump."""
    t = srgb(dye, "glaze")
    p.push(scale=k)
    p.lathe([(0.028, 0), (0.024, 0.02), (0.018, 0.034), (0.0005, 0.036)], "glaze", 8, tint=CREAM)
    with at(p, (0, 0, 0.055), pitch=22):
        p.tube([(0, 0.07, -0.004), (0, 0.035, 0.0), (0, 0.0, 0.002), (0, -0.022, 0.016), (0, -0.036, 0.03), (0, -0.047, 0.032)], [0.004, 0.012, 0.022, 0.018, 0.0135, 0.006], "glaze", 8, t)
        p.tube([(0, -0.046, 0.031), (0, -0.058, 0.029)], [0.004, 0.0006], "glaze", 4, srgb("#b89030", "glaze"))
    p.pop()


GIFTS = (  # x, y, on what height, turned, wide, deep, high, paper, pattern, for whom, whether something lies on it; those by the drape are older, and their paper has faded
    (2.02, 0.70, 0, 12, 0.34, 0.26, 0.17, 0, "stripes", "ANNA", True), (2.01, 0.71, 0.1715, -8, 0.26, 0.2, 0.09, 6, "plain", "MARK", False), (2.62, 1.055, 0, -3, 0.36, 0.24, 0.12, 1, "plain", "SUSAN", True), (2.63, 1.07, 0.1215, 11, 0.22, 0.17, 0.08, 4, "dots", "DAVID", False),
    (2.985, 1.19, 0, 7, 0.26, 0.28, 0.2, 2, "trees", "ANNA", True), (2.985, 1.20, 0.2015, 24, 0.17, 0.17, 0.1, 3, "plain", "SUSAN", False), (2.335, 0.66, 0, 6, 0.22, 0.26, 0.14, 7, "stripes", "DAVID", False),
    (3.12, 0.74, 0, -31, 0.2, 0.28, 0.14, 4, "plain", "SUSAN", False), (1.66, 0.56, 0, -6, 0.28, 0.2, 0.24, 1, "plain", "MARK", False),
)


def presents(a: Asset) -> None:
    """One for each of them, wrapped by the first of December, their names in her hand; and those of last year, and of the year before."""
    p, rng = a.near, np.random.default_rng(21)
    for x, y, z, yaw, w, d, h, paper, pattern, name, under in GIFTS:
        with at(p, (x, y, z), yaw):
            present(p, w, d, h, rng, paper, bow=not under, pattern=pattern)
            tag(p, name, -0.42 * w, 0.24 * d, h + 0.004, 158)
        if not z:
            with at(p, (x, y, 0), yaw):
                a.solid_box(-w / 2, -d / 2, w / 2, d / 2, 0.35)


def walls(p: Mesh) -> None:
    """What hangs where everybody sits: the whole family at long tables, at Christmas, on the porch, and between them what she likes to look at. The hundred grandchildren one by one hang in the hall."""
    with on(p, "W", 1.05, 0):  # x is the plan's y; over the sofa
        hung(p, (("prints", "flowers", 2.57, 1.66, 0.48, 1, 0.0), ("snaps", "reunion", 3.10, 1.80, 0.42, 0, 0.03), ("snaps", "silver", 3.03, 1.43, 0.30, 1, 0.0), ("snaps", "porch", 2.02, 1.46, 0.40, 3, 0.03),
                 ("snaps", "sixties", 2.09, 1.83, 0.27, 4, 0.02), ("snaps", "jigsaw", 3.38, 1.45, 0.24, 2, 0.0)))
        plates(p, ((1.72, 1.90, 0.10, "#4a6a8c"), (3.56, 1.78, 0.095, "#a85a66")))
    with on(p, "E", 4.92, 0):  # x runs toward the street; over her chair and the television
        hung(p, (("prints", "sampler", -1.62, 1.68, 0.36, 0, 0.0), ("prints", "roses", -1.20, 1.74, 0.25, 1, 0.0), ("snaps", "newhouse", -2.10, 1.78, 0.38, 7, 0.035), ("prints", "stitch_bird", -2.08, 1.43, 0.21, 2, 0.02), ("prints", "stitch_wreath", -2.56, 1.68, 0.26, 2, 0.02)))
    with on(p, "N", 0, 4.45):
        hung(p, (("prints", "angel", 4.28, 1.66, 0.36, 1, 0.0), ("prints", "lighthouse", 1.60, 1.90, 0.44, 0, 0.0)))
        plates(p, ((4.28, 1.24, 0.085, "#5f7a54"),))
    with on(p, "S", 0, 0.18):  # x runs to the left as one stands in the room
        hung(p, (("prints", "botanical", -1.29, 1.62, 0.25, 0, 0.0), ("prints", "stitch_house", -4.66, 1.70, 0.28, 2, 0.02)))


def window(a: Asset) -> None:
    """Lace that lets the street through, drawn aside where she looked out; before it, at both ends, the heavy drapes, and a flounce over all."""
    p = a.near
    with at(p, (2.9, 0.265, 0), 180):  # their room side toward the room: seen from it, left is the plan's right
        panel_of(p, 0.02, 0.99, 0.60, 2.17, "lace", COTTON, folds=10, full=1.9, rows=(0, 0.35, 0.8, 1), back=True, finer=1.3, shade_=0.42, deep=0.026, seed=2, stiff=0.1)
        panel_of(p, -0.98, -0.42, 0.60, 2.17, "lace", COTTON, folds=5, full=1.9, rows=(0, 0.2, 0.36, 0.48, 0.7, 1), back=True, finer=1.3, shade_=0.42, deep=0.026, seed=5, stiff=0.1, tied=1.16, tie_to=-0.86)
        p.tube([(-0.98, 0.0, 1.19), (-0.9, -0.05, 1.165), (-0.83, -0.05, 1.155), (-0.8, 0.0, 1.15), (-0.9, 0.03, 1.16)], 0.008, "cloth_plain", 5, (0.6, 0.55, 0.42, 0), caps=False)
    gold = srgb("#b3945c", "curtain")
    with at(p, (2.9, 0.335, 0), 180):
        for s, seed in ((-1, 11), (1, 14)):  # each held back by a cord with a tassel, its cloth swelling over it
            x0, x1 = sorted((s * 0.86, s * 1.44))
            panel_of(p, x0, x1, 0.04, 2.19, "curtain", gold, folds=6, full=1.8, rows=(0, 0.14, 0.28, 0.37, 0.42, 0.47, 0.54, 0.66, 0.83, 1), back=False, deep=0.034, seed=seed, tied=0.95, tie_to=s * 1.33)
            cord_ = srgb("#8a4a44", "wool")
            p.tube(bend([(s * 1.46, 0.02, 1.02), (s * 1.42, -0.045, 0.985), (s * 1.33, -0.075, 0.955), (s * 1.25, -0.045, 0.965), (s * 1.235, 0.0, 0.985)], 4), 0.0075, "wool", 7, cord_, caps=False)
            p.tube([(s * 1.29, -0.075, 0.955), (s * 1.285, -0.085, 0.91), (s * 1.284, -0.083, 0.88)], [0.004, 0.004, 0.005], "wool", 5, cord_, caps=False)
            p.lathe([(0.0005, 0.0), (0.017, 0.0), (0.0145, 0.05), (0.008, 0.075), (0.0125, 0.083), (0.010, 0.095), (0.0005, 0.10)], "wool", 9, (s * 1.284, -0.083, 0.79), cord_)
        pole(p, 1.52, 2.205)
    with at(p, (2.9, 0.375, 0), 180):  # the flounce: pleats from a formula, too short to fall
        n = 118  # seven or eight to a pleat
        u = np.arange(n + 1) / n
        x, w = -1.44 + 2.88 * u, 2 * math.pi * 15.7 * u + 0.6 * np.sin(u * 17)
        v = np.vstack([np.c_[x + 0.012 * np.cos(w) * s, -k * np.sin(w) - 0.004, z + 0.012 * np.cos(u * 2 * math.pi * 7) * s] for z, k, s in ((1.93, 0.021, 1), (1.955, 0.021, 1), (2.20, 0.009, 0), (2.235, 0.013, 0))])
        m = n + 1
        k = np.clip(0.9 + 0.2 * np.sin(np.tile(w, 4)), 0, 2) * np.repeat((0.7, 0.9, 0.8, 0.95), m)
        f = [(j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i) for j in range(3) for i in range(n)]
        rest = np.c_[np.tile(x * 1.6, 4), np.repeat((0, 0.03, 0.26, 0.3), m)]
        p.add(v, f[n:], "curtain", np.c_[np.outer(k, gold[:3]), np.zeros(4 * m)], rest, smooth=True)
        p.add(v, f[:n], "wool", np.c_[np.outer(k, srgb("#8a4a44", "wool")[:3]), np.zeros(4 * m)], rest, smooth=True)  # a braid along its hem
