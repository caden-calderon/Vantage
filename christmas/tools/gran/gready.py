"""The two rooms kept ready. On the left the girls', on the right the boys'; they are thirty now. Every December the beds are made up, the pajamas ironed that somebody wore last at twelve, water set out. She was at the fourth
bed, a pillow half in its case, when the telephone rang. Kit axes of the plan, z 0 the upper floor (gup.py)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from gbedroom import (
    LINEN,
    WOOD,
    clear,
    creases,
    cushion,
    drawer,
    ground,
    lace_on,
    lying,
    rug,
)
from gcloth import (
    BRASS,
    body,
    bulk,
    layer,
    mattress,
    outward,
    panel,
    plump,
    pole,
    spot,
)
from gplan import SIDE, UP, X0
from gsewing import CLOTHES
from gup import CHIMNEY, DEEP, HATCH, IN, KNEE, ROOMS, under
from kit import PLAIN, Asset, Mesh, Tint, srgb
from living import woven
from prints import covered, hang
from small import carton, flatly, ink, write
from things import (
    at,
    ball,
    bear,
    books,
    chair,
    dim,
    disc,
    level,
    puff,
    quad,
    rounded,
    shade,
    slippers,
    stocking,
)
from walls import on

IVORY: Tint = (0.50, 0.485, 0.44, 0.05)
MAPLE: Tint = (0.62, 0.66, 0.78, 0)
WIDE, LONG, TOP = 0.92, 1.92, 0.52
"""A bed for one: its mattress, and how high one lies."""
Cover = tuple[str, Tint, float]
"""What a bed is covered with: material, tint, how much finer than the palette has it; `patches`: sewn of everybody's clothes"""


# --- Beds
def iron(p: Mesh) -> None:
    """White enamel on iron, brass balls: head at y 0, foot toward -y."""
    x = WIDE / 2 + 0.02
    white = srgb("#d9d3c2", "enamel")
    for y, tall in ((-0.03, 1.02), (-LONG - 0.05, 0.74)):
        for s in (-1, 1):
            p.tube([(s * x, y, 0.03), (s * x, y, tall)], 0.0165, "enamel", 8, white, caps=False)
            p.lathe([(0.02, 0), (0.022, 0.012), (0.016, 0.03)], "rubber", 10, (s * x, y, 0), PLAIN)
            p.lathe([(0.021, tall - 0.002), (0.011, tall + 0.01), (0.026, tall + 0.032), (0.019, tall + 0.05), (0.0004, tall + 0.058)], "chrome", 10, (s * x, y, 0), BRASS)
        t = np.linspace(0, math.pi, 12)
        bow = [(-x * math.cos(q), y, tall - 0.16 + 0.12 * math.sin(q) ** 0.8) for q in t]
        p.tube(bow, 0.0115, "enamel", 7, white, caps=False)
        low = 0.4 if tall > 0.9 else 0.3
        p.tube([(-x, y, low), (x, y, low)], 0.0095, "enamel", 6, white, caps=False)
        for k in range(1, 6):
            u = -x + 2 * x * k / 6
            high = tall - 0.16 + 0.12 * math.sin(math.acos(max(-1, min(1, -u / x)))) ** 0.8
            p.tube([(u, y, low), (u, y, high)], 0.0062, "enamel", 5, white, caps=False)
            p.lathe([(0.006, -0.018), (0.0135, 0.0), (0.006, 0.018)], "enamel", 6, (u, y, (low + high) / 2), white)
    for s in (-1, 1):
        p.box((s * x - 0.006, -LONG - 0.05, 0.26), (s * x + 0.006, -0.03, 0.31), "enamel", dim(white, 0.9))


def spool(p: Mesh) -> None:
    """Maple, turned on his own lathe in the winter of 1971: posts like a row of beads."""
    x = WIDE / 2 + 0.025
    for y, tall in ((-0.035, 0.98), (-LONG - 0.055, 0.72)):
        for s in (-1, 1):
            beads = [(0.02, 0.0), (0.027, 0.05), (0.03, 0.2), (0.03, 0.4)]
            z = 0.42
            while z < tall - 0.09:
                beads += [(0.019, z), (0.031, z + 0.038)]
                z += 0.076
            beads += [(0.018, tall - 0.075), (0.036, tall - 0.045), (0.037, tall - 0.018), (0.025, tall + 0.008), (0.0004, tall + 0.018)]
            p.lathe(beads, "oak", 10, (s * x, y, 0), MAPLE)
        for z0, z1 in ((0.3, 0.43), (tall - 0.27, tall - 0.12)):
            p.bevel_box((-x + 0.01, y - 0.011, z0), (x - 0.01, y + 0.011, z1), 0.007, "oak", dim(MAPLE, 0.96))
        for k in range(1, 6):
            u = -x + 2 * x * k / 6
            a, b = 0.43, tall - 0.27
            if b - a > 0.05:
                p.lathe([(0.008, a), (0.014, a + (b - a) * 0.35), (0.009, a + (b - a) * 0.62), (0.008, b)], "oak", 6, (u, y, 0), MAPLE)
    for s in (-1, 1):
        p.bevel_box((s * x - 0.012, -LONG - 0.05, 0.22), (s * x + 0.012, -0.04, 0.34), 0.006, "oak", MAPLE)


def made(p: Mesh, cover: Cover, blanket: Tint, seed: int, half: bool = False, case: Tint = LINEN, slant: float = 0.3, stripes: Sequence[tuple[float, float, str]] = ()) -> Callable[[float, float], float]:
    """Mattress, sheet, pillow, and the covers folded back at the corner on the side of +x. half: her last one, the pillow not yet in its case. slant: how much farther down
    they are folded on that side; stripes: from where to where along it (0 its foot), and the colour. Gives how high the covers lie."""
    x = WIDE / 2
    soft, hard = mattress(WIDE, LONG, 0.3, TOP), Mesh()
    v = soft.verts[0]
    v[:, 2] -= (v[:, 2] > 0.45) * 0.01 * np.exp(-((v[:, 0] / 0.26) ** 4) - (((v[:, 1] + 0.24) / 0.18) ** 4))
    for s in (-1, 1):
        hard.box((s * (x + 0.02) - 0.014, -LONG - 0.05, 0.2), (s * (x + 0.02) + 0.014, -0.03, 0.34), "oak")
    hard.box((-x - 0.03, -LONG - 0.08, 0.2), (x + 0.03, -LONG - 0.03, 0.6), "oak")
    under_, rest = lying(lambda u, w: np.c_[-x - 0.12 + (2 * x + 0.24) * u, -1.12 + 1.07 * w, TOP + 0.022 + 0.01 * np.sin(u * 9 + w * 6 + seed)], 16, 16, bulk(soft, hard), slack=1.02, seconds=1.3, stiff=0.25, rub=0.75, thick=0.004, seed=seed)
    fold = lambda s: -0.52 - (0.3 - slant) / 2 - slant * np.clip((s + x) / (2 * x), 0, 1.4)
    under_ = under_ + (0, 0, 1) * creases(under_, 0.0028, seed)[..., None]
    layer(p, under_, rest, "cloth_plain", case, 0.0, lambda i, j: under_[j + 1, i, 1] > fold(under_[j, i, 0]) - 0.07, rims="lrt")
    high = ground(under_)
    if half:
        naked(p, high, seed)
    else:
        cushion(p, high, 0.0, -0.265, 1.5 * (-1) ** seed, 0.66, 0.42, 0.086, case, None, seed, fine=(14, 9))
    x0, x1, y0, head = -x - 0.24, x + 0.24, -LONG - 0.03, -0.36
    nu, nv = 20, 24
    place = lambda u, w: (x0 + (x1 - x0) * u, y0 + (fold(x0 + (x1 - x0) * u) - y0) * w)

    def start(u: np.ndarray, w: np.ndarray) -> np.ndarray:
        s, y = place(u, w)
        return np.c_[s, y, TOP + 0.04 + 0.012 * np.sin(s * 9 + y * 6 + seed) * np.sin(y * 8 - s * 5)]
    lies, rest = lying(start, nu, nv, bulk(soft, hard, body(under_)), flat=lambda u, w: np.c_[place(u, w)], slack=1.025, seconds=1.5, stiff=0.3, rub=0.72, thick=0.012, seed=seed)
    mat, tint, fine = cover
    first = len(p.faces)
    sewn = mat in ("patches", "chain")
    layer(p, lies, rest * (1 if sewn else fine), "cloth_plain" if sewn else mat, tint, 0.004, edge=0.012, rims="lr")
    if mat == "patches":
        rng = np.random.default_rng(seed)
        pick = rng.integers(0, len(CLOTHES), (nv // 2 + 1, nu // 2 + 1))
        for j in range(nv):
            for i in range(nu):
                k = first + j * nu + i
                stuff = CLOTHES[int(pick[j // 2, i // 2])]
                p.mats[k], p.uvs[k] = stuff[0], p.uvs[k] * stuff[2]
                p.tints[k] = np.tile(np.asarray(dim(stuff[1], 1.0), float), (len(p.tints[k]), 1))
    if mat == "chain":  # small squares that run aslant over a white ground, crossing
        for j in range(nv):
            for i in range(nu):
                if (i + j) % 6 == 0 or (i - j) % 6 == 0:
                    k = first + j * nu + i
                    p.mats[k], p.uvs[k] = "wallpaper_small", p.uvs[k] * 2.0
                    p.tints[k] = np.tile((0.15, 0.24, 0.42, 0.0) if (i + j) % 6 == 0 else (0.44, 0.17, 0.17, 0.0), (len(p.tints[k]), 1))
    for v0, v1, hue in stripes:
        for j in range(nv):
            if v0 <= (j + 0.5) / nv < v1:
                for i in range(nu):
                    p.tints[first + j * nu + i] = np.tile(np.asarray(srgb(hue, mat), float), (4, 1))
    # What is turned back, as on her own bed: blanket, over it the sheet
    s = np.r_[x0, x0 + 0.045, np.linspace(x0 + 0.045, x1 - 0.045, 19)[1:-1], x1 - 0.045, x1]
    far = np.minimum(head - fold(s), 0.42)
    w = np.array([far, far - 0.03, *((far - 0.03) * k for k in np.linspace(1, 0, 6)[1:])])
    rest = np.stack([np.broadcast_to(s, w.shape), fold(s) + w], -1)
    lean = slant / (2 * x)
    along = np.array([1, -lean]) / math.hypot(1, lean)
    root = np.array([0, fold(0.0)])
    d = rest - root
    back = root + 2 * (d @ along)[..., None] * along - d
    # It is limp and has lain so since the afternoon: it follows what is under it, over the edge of the bed as well
    out = outward(lies)
    i, j = (back[..., 0] - x0) / (x1 - x0) * nu, (back[..., 1] - y0) / (fold(back[..., 0]) - y0) * nv
    over = np.maximum(0, -i) + np.maximum(0, i - nu)  # past the hem below it hangs on by itself
    flap = spot(lies, i, j) + spot(out, i, j) * (0.0115 + 0.004 * np.clip(w / 0.05, 0, 1) * (1 + np.sin(s * 11 + w * 17 + seed)))[..., None]
    flap[..., 2] -= over * (x1 - x0) / nu
    n = w.shape[1]
    high = ground(lies)
    flap = clear(flap, lambda a, b: high(a, b) if abs(a) < x - 0.03 else -9.0, 0.010)
    layer(p, flap, rest, "wool", blanket, 0.0, lambda i, j: j < 2 or i < 2 or i > n - 4, 0.007, "blr")
    core, flat = flap[1:, 1:-1], rest[1:, 1:-1]
    core = core + outward(core) * creases(core, 0.0026, seed + 4)[..., None]
    ahead = lies[-1] - lies[-3]
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    c = (s[1:-1] - x0) / (x1 - x0) * nu
    e, o, h = (spot(np.stack([k, k]), c, c * 0) for k in (lies[-1], out[-1], ahead))
    turn = np.array([e + o * a + h * b for a, b in ((0.0125, 0.009), (0.003, 0.0135), (-0.009, 0.005))])
    core = np.concatenate([core + outward(core) * 0.0062, turn])
    flat = np.concatenate([flat, [flat[-1] + (0, 0.012 * k) for k in (1, 2, 3)]])
    layer(p, core, flat, "cloth_plain", case, 0.0, edge=0.004, rims="blr")
    return ground(lies)


def naked(p: Mesh, high: Callable[[float, float], float], seed: int) -> None:
    """A pillow in striped ticking, the case drawn over the half of it: there she let go."""
    m = Mesh()
    top = plump(m, 0.6, 0.38, PLAIN, 0.092, 18, 12, None, seed)
    mid = top.reshape(-1, 3).mean(0)
    z = np.median([high(a, b) for a, b in ((-0.2, -0.26), (0, -0.26), (0.2, -0.26))]) - 0.004
    with at(p, (0.02 - mid[0], -0.29 - mid[1], z), 0):
        first = len(p.faces)
        plump(p, 0.6, 0.38, (0.86, 0.84, 0.76, 0), 0.092, 18, 12, None, seed)
        blue = srgb("#6d7f98", "cloth_plain")
        for k in range(first, first + 18 * 12):  # the ticking
            j = (k - first) // 18
            if j % 2:
                p.tints[k] = np.tile(np.asarray(blue, float), (len(p.tints[k]), 1))
        n = 10
        out = outward(top)
        grow = np.linspace(0.004, 0.010, n) * (1 + 0.5 * np.sin(np.arange(n) * 2.1))
        case = top[:, 18 - n + 1 :] + out[:, 18 - n + 1 :] * grow[::-1][None, :, None]
        case[:, 0] += (-0.016, 0, 0.006)
        rest = np.stack(np.meshgrid(np.linspace(0, 0.3, n), np.linspace(0, 0.38, 13)), -1)
        layer(p, case, rest, "cloth_plain", LINEN, 0.0, edge=0.012, rims="lrtb")
        mouth = case[:, 0]
        p.tube(mouth + (0, 0, 0.002), 0.0042, "cloth_plain", 5, dim(LINEN, 0.92))
        # The rest of the case, empty, beyond the end it is drawn over
        k = 5
        tail = np.array([[case[j, -1] + (0.028 * i, 0.004 * math.sin(i * 2 + j), -0.012 * i + 0.006 * math.sin(j * 1.3 + i * 1.7)) for i in range(k)] for j in range(13)])
        tail[..., 2] = np.maximum(tail[..., 2], 0.012)
        layer(p, tail, np.stack(np.meshgrid(np.linspace(0, 0.13, k), np.linspace(0, 0.38, 13)), -1), "cloth_plain", LINEN, 0.0, edge=0.008, rims="rtb")


def pajamas(p: Mesh, w: float, d: float, cloth: Cover, piping: Tint, new: bool = False) -> None:
    """Ironed and folded, the trousers under the jacket: middle at the origin, collar toward +y. new: still as the shop folded them, pinned to their card, the tag on a thread."""
    mat, tint, fine = cloth
    first = len(p.faces)
    puff(p, (-w / 2, -d / 2, 0), (w / 2, d / 2 - 0.02, 0.021), 0.010, mat, dim(tint, 0.94), 0.002, 1, skip="b", wob=0.0015, seed=3)
    with at(p, (0.004, 0.004, 0.0205), 1.6 if not new else 0):
        puff(p, (-w / 2 + 0.004, -d / 2 + 0.006, 0), (w / 2 - 0.004, d / 2 - 0.004, 0.024), 0.011, mat, tint, 0.003, 2, skip="b", wob=0.0018 if not new else 0.0, seed=5)
        z = 0.0272
        for i in range(first, len(p.faces)):
            p.uvs[i] = p.uvs[i] * fine
        k = len(p.faces)
        for s in (-1, 1):  # collar and front edge, piped
            c = [(0.0, d / 2 - 0.075, z), (s * 0.052, d / 2 - 0.052, z + 0.002), (s * 0.048, d / 2 - 0.012, z + 0.005), (s * 0.018, d / 2 - 0.006, z + 0.007), (s * 0.004, d / 2 - 0.028, z + 0.004)]
            p.poly(c[:: s], mat, dim(tint, 1.08))
            p.tube([c[0], c[1], c[2]], 0.0018, "cloth_plain", 4, piping, caps=False)
        for i in range(k, len(p.faces)):
            p.uvs[i] = p.uvs[i] * fine if p.mats[i] == mat else p.uvs[i]
        p.tube([(0.006, d / 2 - 0.078, z), (0.006, 0, z + 0.0008), (0.006, -d / 2 + 0.018, z - 0.002)], 0.0016, "cloth_plain", 4, piping, caps=False)
        for i in range(3):
            disc(p, (-0.006, d / 2 - 0.1 - 0.055 * i, z + 0.0012), 0.0058, "plastic", (0.8, 0.77, 0.7, 0), 9)
        x0, x1, y0, y1 = -w / 2 + 0.03, -0.022, -0.03, 0.03
        p.tube([(x0, y1, z), (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], 0.0013, "cloth_plain", 4, piping, caps=False)
        if new:
            for u in (-w / 6, w / 6):  # the creases of the shop
                quad_flat = [(u - 0.0012, -d / 2 + 0.014, z + 0.0004), (u + 0.0012, -d / 2 + 0.014, z + 0.0004), (u + 0.0012, d / 2 - 0.08, z + 0.0004), (u - 0.0012, d / 2 - 0.08, z + 0.0004)]
                p.poly(quad_flat, "cloth_plain", dim(tint, 0.55))
            p.box((-w / 2 - 0.002, -0.085, -0.022), (w / 2 + 0.002, -0.052, z + 0.0022), "paper", ink("#c9b896"), skip="b")
            with flatly(p, 0, -0.074, z + 0.0026):
                write(p, "BOYS 12", -0.034, 0, 0.0095, ink("#5a2a24"), pen=0.12)
            for x, y in ((-0.05, d / 2 - 0.045), (0.05, d / 2 - 0.045)):
                p.tube([(x, y, z + 0.004), (x + 0.018, y + 0.004, z + 0.004)], 0.0007, "chrome", 3, caps=False)
                ball(p, (x, y, z + 0.0045), 0.0018, "chrome", PLAIN, 5, 3)
            p.tube([(w / 2 - 0.03, -0.02, z), (w / 2 + 0.01, -0.03, z - 0.004), (w / 2 + 0.03, -0.05, -0.012)], 0.0006, "cloth_plain", 3, (0.8, 0.78, 0.7, 0), caps=False)
            p.poly([(w / 2 + 0.012, -0.095, -0.0185), (w / 2 + 0.045, -0.088, -0.0185), (w / 2 + 0.036, -0.046, -0.0185), (w / 2 + 0.003, -0.053, -0.0185)], "paper", (0.95, 0.9, 0.78, 0))


def sock(p: Mesh, name: str, tint: Tint, stripes: Tint | None = None) -> None:
    """On the foot of a bed, its loop over the post; the name in red wool on the cuff, as she has done them all."""
    with at(p, scale=(1, 0.55, 1)):  # nothing is in it yet
        stocking(p, tint, (0.9, 0.86, 0.79, 0), 0.4, 0.0, stripes=stripes)
    write(p, name, 0.004, -0.058, 0.026, srgb("#8c181c", "wool"), y=-0.0245, pen=0.17, wob=0.02, rng=np.random.default_rng(len(name)), mat="wool", middle=True)
    p.tube([(-0.05, -0.01, -0.004), (-0.064, -0.006, 0.03), (-0.056, 0.004, 0.05), (-0.046, -0.004, 0.026), (-0.04, -0.012, 0.0)], 0.0024, "wool", 5, srgb("#8c181c", "wool"), caps=False)


def water(p: Mesh, h: float = 0.105) -> None:
    """A glass of water under a paper doily, against the dust: set out this evening."""
    r = 0.031
    if not p.clear([(r * 0.86, 0.0), (r, h)], 16):
        p.lathe([(r * 0.86, 0), (r, h)], "ice", 16, tint=(0.7, 0.72, 0.7, 0))
    p.lathe([(0.0004, 0.004), (r * 0.84, 0.0045), (r * 0.955, h * 0.76), (0.0004, h * 0.76)], "ice", 16, tint=(0.62, 0.66, 0.66, 0))
    p.lathe([(r * 0.985, h - 0.0015), (r * 1.02, h), (r * 0.985, h + 0.0015)], "ice", 16, tint=(0.95, 0.95, 0.95, 0))


def stand(p: Mesh, w: float, d: float, h: float, mat: str, tint: Tint) -> None:
    """A small table with a drawer: back at y 0."""
    p.bevel_box((-w / 2, -d, h - 0.02), (w / 2, 0, h), 0.007, mat, tint)
    p.box((-w / 2 + 0.02, -d + 0.02, h - 0.13), (w / 2 - 0.02, -0.01, h - 0.02), mat, dim(tint, 0.94), skip="tk")
    p.bevel_box((-w / 2 + 0.05, -d + 0.009, h - 0.118), (w / 2 - 0.05, -d + 0.024, h - 0.032), 0.004, mat, tint)
    with at(p, (0, -d + 0.009, h - 0.075), pitch=90):
        p.lathe([(0.007, 0), (0.006, 0.01), (0.0145, 0.018), (0.013, 0.025), (0.0004, 0.029)], "chrome", 12, tint=BRASS)
    for sx in (-1, 1):
        for y in (-d + 0.036, -0.03):
            v = np.array([(sx * (w / 2 - 0.036) + a * k, y + b * k, z) for z, k in ((0, 0.011), (h - 0.02, 0.017)) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            p.add(v, [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)], mat, tint)
    p.box((-w / 2 + 0.03, -d + 0.03, 0.13), (w / 2 - 0.03, -0.02, 0.145), mat, dim(tint, 0.95))


# --- The dormers
def seat(p: Mesh, name: str) -> None:
    """Boards across the dormer, a cushion on them, a blanket for whoever stays: the lit street from end to end."""
    r = ROOMS[name]
    half, front, h = 0.55, KNEE + 0.03, 0.43
    mat, tint = ("trim", IVORY) if name == "girls" else ("oak", MAPLE)
    with on(p, "S", r.dormer, IN):
        d = front - IN
        p.box((-half, -d + 0.02, 0), (half, -d + 0.03, h - 0.03), mat, dim(tint, 0.95), skip="btklr")
        for x in (-0.27, 0.27):  # two doors under it, for games and spare blankets
            quad(p, x - 0.25, 0.05, x + 0.25, h - 0.05, mat, dim(tint, 0.3), -d + 0.0198)
            p.bevel_box((x - 0.246, -d + 0.004, 0.054), (x + 0.246, -d + 0.022, h - 0.054), 0.004, mat, tint)
            with at(p, (x * 0.18, -d + 0.004, h - 0.13), pitch=90):
                p.lathe([(0.007, 0), (0.006, 0.01), (0.0145, 0.018), (0.0125, 0.025), (0.0004, 0.028)], "chrome", 12, tint=BRASS)
        p.bevel_box((-half - 0.03, -d - 0.018, h - 0.03), (half + 0.03, 0, h), 0.009, mat, tint)
        cloth: Cover = ("wallpaper_small", (0.36, 0.42, 0.52, 0), 1.7) if name == "girls" else ("cloth_plain", srgb("#5f6f58", "cloth_plain"), 1)
        first = len(p.faces)
        puff(p, (-half + 0.012, -d + 0.012, h), (half - 0.012, -0.012, h + 0.07), 0.024, cloth[0], cloth[1], 0.012, 2, skip="b", piped=("ft",), pipe=dim(cloth[1], 0.6))
        for i in range(first, len(p.faces)):
            p.uvs[i] = p.uvs[i] * cloth[2]
        # The blanket: thrown over one end, down over the edge
        hard = Mesh()
        puff(hard, (-half + 0.012, -d + 0.012, h), (half - 0.012, -0.012, h + 0.07), 0.024, "cloth_plain", PLAIN, 0.012, 4)
        hard.box((-half - 0.03, -d - 0.022, 0.0), (half + 0.03, 0.0, h + 0.002), "oak")
        g = 1 if name == "girls" else -1
        x, rest = lying(lambda u, v: np.c_[g * 0.3 + (u - 0.5) * 0.42 + 0.05 * v, -d - 0.2 + 0.56 * v + 0.05 * u, h + 0.115 + 0.012 * np.sin(u * 11 + v * 4)], 12, 15, bulk(hard), slack=1.05, floor=0.0, wall=-0.02, seconds=1.4, stiff=0.18, rub=0.72, thick=0.01, seed=5)
        dyes = ("#8a4a48", "#c8b48a", "#5f7080", "#c8b48a", "#7a8a62", "#c8b48a") if name == "girls" else ("#3a4a62", "#3a4a62", "#a83830", "#3a4a62", "#c0b08a", "#3a4a62")
        first = len(p.faces)
        layer(p, x, rest, "wool", srgb(dyes[1], "wool"), 0.0, edge=0.009)
        for k in range(15 * 12):
            p.tints[first + k] = np.tile(np.asarray(srgb(dyes[(k // 12) // 2 % 6 if name == "girls" else (k // 12) % 6], "wool"), float), (4, 1))
        top = h + 0.083
        if name == "girls":
            with at(p, (-0.17, -0.2, top), 24):
                glasses(p)
        else:
            with at(p, (0.12, -0.21, top), 172):
                telescope(p)
        # Short curtains, drawn right back: nobody wants them shut tonight
        dye = srgb("#c9b48c", "curtain") if name == "girls" else srgb("#8f6a4a", "curtain")
        pole(p, -0.49, 0.49, 1.955, -0.055, 0.006)
        for s, k in ((-1, 3), (1, 8)):
            a, b = sorted((s * 0.36, s * 0.475))
            panel(p, a, b, 0.80, 1.925, dye, y=-0.055, full=2.3, folds=4, deep=0.02, seed=k, rings=0.006, cells=(9, 4))


def glasses(p: Mesh) -> None:
    """Field glasses, lying; the strap round them. His, from the navy."""
    black, hide = srgb("#1c1b1a", "metal"), srgb("#2a2420", "plastic")
    for s in (-1, 1):
        with at(p, (s * 0.036, 0, 0.026), pitch=-90 + 0.0, yaw=s * 2):
            p.lathe([(0.0004, -0.052), (0.011, -0.052), (0.0165, -0.053), (0.017, -0.04), (0.0125, -0.036), (0.0125, -0.02), (0.022, -0.012), (0.0235, 0.03), (0.0265, 0.066), (0.022, 0.066), (0.0004, 0.06)], "plastic", 11, tint=hide)
            disc(p, (0, 0, 0.0605), 0.022, "glass_dark", PLAIN, 14)
    for y in (-0.012, 0.02):
        p.bevel_box((-0.03, y - 0.006, 0.022), (0.03, y + 0.006, 0.033), 0.003, "metal", black)
    p.tube([(0, -0.03, 0.028), (0, 0.03, 0.028)], 0.0055, "metal", 8, black)
    q = np.linspace(0, 1, 15)
    p.tube(np.c_[-0.055 + 0.11 * q + 0.06 * np.sin(q * 6.3), -0.01 - 0.09 * np.sin(q * math.pi), 0.004 + 0.018 * np.clip(1 - 6 * np.minimum(q, 1 - q), 0, 1)], 0.0032, "plastic", 4, srgb("#4a2e1c", "plastic"), caps=False)


def telescope(p: Mesh) -> None:
    """A boy's first: a red tube on three brass legs, looking over the roofs toward +y."""
    red = srgb("#8a2420", "paint")
    for k in range(3):
        q = 0.6 + k * 2.094
        p.tube([(0, 0, 0.2), (0.05 * math.cos(q), 0.05 * math.sin(q), 0.1), (0.1 * math.cos(q), 0.1 * math.sin(q), 0.0)], [0.006, 0.0055, 0.0045], "chrome", 6, BRASS)
        ball(p, (0.1 * math.cos(q), 0.1 * math.sin(q), 0.004), 0.006, "rubber", PLAIN, 7, 4)
    p.lathe([(0.012, 0.185), (0.015, 0.2), (0.012, 0.222), (0.0004, 0.226)], "chrome", 12, tint=BRASS)
    with at(p, (0, 0, 0.245), 9), at(p, pitch=-84):  # its axis along z of this frame, the eye end below
        p.lathe([(0.0004, -0.2), (0.0125, -0.2), (0.0135, -0.196), (0.0135, -0.175), (0.0095, -0.17), (0.0095, -0.125), (0.0165, -0.12), (0.0165, -0.105)], "chrome", 12, tint=BRASS)
        p.lathe([(0.0165, -0.105), (0.0205, -0.1), (0.0205, 0.16)], "paint", 14, tint=red)
        p.lathe([(0.0205, 0.16), (0.0245, 0.163), (0.0245, 0.21), (0.0225, 0.211), (0.021, 0.195), (0.0004, 0.193)], "chrome", 14, tint=BRASS)
        p.lathe([(0.0206, 0.0), (0.0226, 0.004), (0.0206, 0.008)], "chrome", 14, tint=BRASS)


# --- The girls' room
def dollhouse(a: Asset) -> None:
    """This house, an inch to the foot and a half: he built it for Anna in 1973, and hung the shutters anew in 1980. One has come off since. A bulb like a grain of wheat burns behind the front window on the right."""
    p = a.near
    w, d, h, ridge = 0.6, 0.36, 0.2, 0.41
    white, roof = srgb("#ddd8ca", "trim"), srgb("#746c66", "paper")
    green, red = srgb("#23452f"), srgb("#7c1a18")
    p.bevel_box((-w / 2 - 0.05, -d - 0.05, 0), (w / 2 + 0.05, 0.03, 0.018), 0.005, "oak", dim(MAPLE, 0.7))
    with at(p, (0, 0, 0.018)):
        level(p, -w / 2 - 0.045, -d - 0.045, w / 2 + 0.045, 0.025, 0.0006, "wool", srgb("#5b6d44", "wool"))
        p.box((-w / 2, -d, 0), (w / 2, 0, h), "trim", white, skip="bt")
        for z in np.arange(0.018, h, 0.018):  # clapboards, scratched with a nail
            quad(p, -w / 2, z, w / 2, z + 0.0011, "trim", dim(white, 0.72), -d - 0.0004)
        for s in (-1, 1):
            q = [(s * w / 2, -d, h), (s * w / 2, 0, h), (s * w / 2, -d / 2, ridge)]
            p.poly(q[::s], "trim", white)
            e = 0.02
            side = [(-w / 2 - e, s), (w / 2 + e, s)]
            y0, y1 = (-d - 0.022, -d / 2) if s < 0 else (0.022, -d / 2)
            z0 = h - 0.0257
            del side
            r = [(-w / 2 - e, y0, z0), (w / 2 + e, y0, z0), (w / 2 + e, y1, ridge + 0.004), (-w / 2 - e, y1, ridge + 0.004)]
            p.poly(r if s < 0 else r[::-1], "paper", roof)
            p.poly([(x, y, z - 0.007) for x, y, z in r][:: 1 if s > 0 else -1], "trim", dim(white, 0.7))
            f = [(-w / 2 - e, y0, z0 - 0.007), (w / 2 + e, y0, z0 - 0.007), (w / 2 + e, y0, z0), (-w / 2 - e, y0, z0)]
            p.poly(f if s < 0 else f[::-1], "trim", white)
        p.box((w / 2 - 0.09, -d / 2 - 0.025, ridge - 0.05), (w / 2 - 0.03, -d / 2 + 0.02, ridge + 0.055), "brick", PLAIN, skip="b")

        def pane(x: float, z: float, wide: float, tall: float, y: float, on_: bool, blinds: Sequence[int] = (-1, 1)) -> None:
            quad(p, x - wide / 2 - 0.006, z - 0.006, x + wide / 2 + 0.006, z + tall + 0.006, "trim", (0.52, 0.51, 0.47, 0), y - 0.0009)
            quad(p, x - wide / 2, z, x + wide / 2, z + tall, "lit" if on_ else "glass_dark", (1.0, 0.5, 0.17, 0.22) if on_ else PLAIN, y - 0.0014)
            for g in (-1, 1):
                quad(p, x + g * wide / 6 - 0.0011, z, x + g * wide / 6 + 0.0011, z + tall, "trim", white, y - 0.002)
            quad(p, x - wide / 2, z + tall / 2 - 0.0016, x + wide / 2, z + tall / 2 + 0.0016, "trim", white, y - 0.0021)
            for g in blinds:
                p.box((x + g * (wide / 2 + 0.0165) - 0.0095, y - 0.003, z - 0.004), (x + g * (wide / 2 + 0.0165) + 0.0095, y, z + tall + 0.004), "paint", green, skip="k")
        pane(-0.19, 0.055, 0.056, 0.09, -d, True)
        pane(-0.075, 0.055, 0.05, 0.09, -d, False, (-1,))
        pane(0.17, 0.05, 0.105, 0.096, -d, True)
        p.box((0.0, -d - 0.004, 0.012), (0.056, -d, 0.138), "paint", red, skip="k")
        quad(p, -0.007, 0.004, 0.063, 0.146, "trim", (0.52, 0.51, 0.47, 0), -d - 0.0009)
        ball(p, (0.048, -d - 0.006, 0.07), 0.0025, "chrome", BRASS, 6, 3)
        p.box((-0.012, -d - 0.03, 0), (0.068, -d, 0.012), "brick", PLAIN, skip="kb")
        for x in (-0.14, 0.17):  # the two dormers
            y0, half, tall = -d + 0.04, 0.042, 0.29
            p.poly([(x - half, y0, 0.2), (x + half, y0, 0.2), (x + half, y0, tall), (x, y0, tall + 0.032), (x - half, y0, tall)], "trim", white)
            for s in (-1, 1):
                c = [(x + s * half, y0, 0.2), (x + s * half, y0 + 0.12, 0.2), (x + s * half, y0 + 0.12, tall), (x + s * half, y0, tall)]
                p.poly(c[::s], "trim", dim(white, 0.92))
                t = [(x, y0 - 0.01, tall + 0.036), (x + s * (half + 0.01), y0 - 0.01, tall - 0.004), (x + s * (half + 0.01), y0 + 0.14, tall - 0.004), (x, y0 + 0.14, tall + 0.036)]
                p.poly(t[::s], "paper", roof)
            pane(x, 0.222, 0.044, 0.062, y0, False, ())
        with at(p, (0.24, -d - 0.022, 0.0008), 62):  # the shutter that came off, kept beside the door
            p.box((-0.0095, -0.049, 0), (0.0095, 0.049, 0.003), "paint", green, skip="b")
        a.lamp("figure", (0.17, -d - 0.05, 0.1), 0.055, (1, 0.45, 0.14), 0.03, "girls")
        # Its flex, down behind to the socket
        p.tube([(w / 2 - 0.02, 0.004, 0.03), (w / 2 + 0.03, 0.02, 0.004), (w / 2 + 0.12, 0.035, 0.0), (w / 2 + 0.15, 0.04, -0.1), (w / 2 + 0.15, 0.045, -0.5)], 0.0022, "plastic", 5, srgb("#5a3a20", "plastic"), caps=False)


def commode(a: Asset) -> None:
    """Three long drawers under coats of white; the dolls' house stands on it."""
    p, w, d, h = a.near, 1.0, 0.44, 0.7
    a.solid_box(-w / 2, -d, w / 2, 0)
    p.box((-w / 2 + 0.01, -d + 0.02, 0.07), (w / 2 - 0.01, 0, h - 0.025), "trim", IVORY, skip="btk")
    p.bevel_box((-w / 2 - 0.012, -d - 0.012, h - 0.027), (w / 2 + 0.012, 0, h), 0.009, "trim", IVORY)
    for s in (-1, 1):
        p.bevel_box((s * (w / 2 - 0.035) - 0.025, -d + 0.016, 0), (s * (w / 2 - 0.035) + 0.025, -d + 0.066, 0.08), 0.006, "trim", IVORY)
    p.box((-w / 2 + 0.03, -d + 0.03, 0.05), (w / 2 - 0.03, -d + 0.04, 0.1), "trim", dim(IVORY, 0.8), skip="bk")
    for k in range(3):
        z = 0.09 + 0.194 * k
        quad(p, -w / 2 + 0.03, z, w / 2 - 0.03, z + 0.186, "trim", dim(IVORY, 0.25), -d + 0.0196)
        p.bevel_box((-w / 2 + 0.034, -d + 0.006, z + 0.004), (w / 2 - 0.034, -d + 0.026, z + 0.182), 0.005, "trim", IVORY)
        for x in (-0.28, 0.28):
            with at(p, (x, -d + 0.006, z + 0.1), pitch=90):
                p.lathe([(0.009, 0), (0.0075, 0.011), (0.019, 0.021), (0.0175, 0.03), (0.0004, 0.036)], "glaze", 14, tint=(0.88, 0.86, 0.8, 0))
    with at(p, (0, 0, h)):
        lace_on(p, -0.42, -0.42, 0.42, -0.03, 0, drop=0.0, front=0.0)
        with at(p, (0.0, -0.045, 0.003)):
            dollhouse(a)


def shelf(p: Mesh, x0: float, x1: float, deep: float, tall: float, mat: str, tint: Tint, rows: Sequence[float]) -> None:
    """Open, its back at y 0."""
    for x in (x0, x1):
        p.bevel_box((x - 0.011, -deep, 0), (x + 0.011, 0, tall), 0.004, mat, tint)
    for z in (*rows, tall):
        p.bevel_box((x0 - (0.02 if z == tall else 0), -deep - (0.012 if z == tall else 0), z - 0.018), (x1 + (0.02 if z == tall else 0), -0.002, z), 0.005, mat, tint)
    p.poly([(x0, -0.004, 0.02), (x1, -0.004, 0.02), (x1, -0.004, tall), (x0, -0.004, tall)], mat, dim(tint, 0.6))


def girls(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    rng = np.random.default_rng(41)
    with at(p, (0, 0, UP)):
        # Two beds against the gable, the window between them
        flannel: tuple[Cover, ...] = (("wallpaper_small", (0.56, 0.40, 0.42, 0), 2.2), ("wallpaper_small", (0.38, 0.45, 0.56, 0), 2.4))
        for k, (y, name, dye, stripe, g) in enumerate(((2.66, "SUSAN", "#8c1a1e", None, 1), (4.64, "ANNA", "#2f5a3c", "#c9b48c", -1))):
            with on(p, "W", X0 + 0.01, y):
                iron(p)
                with at(p, scale=(g, 1, 1)):
                    if k == 0:
                        high = made(p, ("patches", PLAIN, 1), srgb("#b08a86", "wool"), 11)
                    else:
                        high = made(p, ("chain", (0.88, 0.85, 0.78, 0), 1), srgb("#8296a0", "wool"), 17, slant=0.06)
                a.solid_box(-WIDE / 2 - 0.04, -LONG - 0.08, WIDE / 2 + 0.04, 0, 0.6)
                lay_out = lambda x, y, yaw, w, d, k=k, high=high: (at(p, (x, y, high(x, y) + 0.003), yaw), w, d, flannel[k])
                if k == 0:
                    place, w, d, stuff = lay_out(-0.05, -1.42, 4, 0.215, 0.25)
                    with place:
                        pajamas(p, w, d, stuff, srgb("#a83848", "cloth_plain"))
                    with at(p, (0.70, -0.62, 0.012), 97):
                        slippers(p, srgb("#b07a80", "wool"))
                    with at(p, (0.26, -LONG - 0.069, 0.62)):
                        sock(p, name, srgb(dye, "wool"))
                else:
                    # Anna is always cold: a second blanket across the foot, folded in three, her things on the pillow's side
                    y0, first_ = -1.62, len(p.faces)
                    u = np.linspace(-0.425, 0.425, 15)
                    top = np.array([[high(q, y0 + e) for q in u] for e in (-0.15, -0.05, 0.05, 0.15)])
                    v = np.stack([np.broadcast_to(u, top.shape), np.repeat(np.array([[-0.15], [-0.05], [0.05], [0.15]]), 15, 1) + y0 + 0.012 * u, top + 0.030], -1)
                    layer(p, v, np.stack(np.meshgrid(u, np.linspace(0, 0.3, 4)), -1), "wool", srgb("#7a8a62", "wool"), 0.0, edge=0.028)
                    for e in range(first_, first_ + 14):
                        p.tints[e] = np.tile(np.asarray(srgb("#c8b48a", "wool"), float), (4, 1))
                    place, w, d, stuff = lay_out(0.10, -1.16, -22, 0.25, 0.29)
                    with place:
                        pajamas(p, w, d, stuff, srgb("#f0e8d8", "cloth_plain"))
                    with at(p, (-0.24, -1.2, high(-0.24, -1.2) + 0.002), 31):  # what she was reading in 1983, where she left it
                        p.box((-0.06, -0.09, 0.002), (0.056, 0.09, 0.022), "paper", (0.9, 0.83, 0.66, 0), skip="tb")
                        for z in (0, 0.022):
                            p.box((-0.063, -0.093, z), (0.06, 0.093, z + 0.0025), "paper", ink("#3a5a48"))
                        with flatly(p, 0, 0, 0.0252):
                            hang(p, "wares", "cover_love", 0.118, 0.178, 0)
                    with at(p, (-0.68, -0.98, 0.012), 164):
                        slippers(p, srgb("#7d8a9c", "wool"))
                    with at(p, (0.27, -LONG - 0.069, 0.62)):
                        sock(p, name, srgb(dye, "wool"), srgb(stripe, "wool"))
        with on(p, "W", X0 + 0.022, 3.65):
            stand(p, 0.46, 0.34, 0.5, "trim", IVORY)
            a.solid_box(-0.23, -0.34, 0.23, 0, 0.5)
            with at(p, (0, 0, 0.5)):
                lace_on(p, -0.2, -0.29, 0.2, -0.05, 0)
                for x, y in ((-0.13, -0.2), (0.14, -0.21)):
                    with at(p, (x, y, 0.003)):
                        water(p)
                with at(p, (0.0, -0.12, 0.003), 10):  # a lamp like a mushroom, off: she trusts them to find it
                    p.lathe(rounded([(0.045, 0), (0.045, 0.012), (0.014, 0.03), (0.011, 0.09), (0.016, 0.13)], 2), "glaze", 14, tint=srgb("#a8b8a4", "glaze"))
                    p.lathe([(0.078, 0.105), (0.074, 0.13), (0.055, 0.165), (0.028, 0.185), (0.0004, 0.19)], "curtain", 18, tint=(0.52, 0.44, 0.38, 0))
                    p.lathe([(0.0004, 0.186), (0.027, 0.182), (0.054, 0.163), (0.073, 0.129), (0.077, 0.105)], "curtain", 18, tint=(0.42, 0.36, 0.3, 0))
        with at(p, (-3.4, 3.65, 0), 90):
            rug(p, 0.34, 0.62, ("#8a5a5e", "#b8a888", "#6a7a86", "#9a8a78", "#7a5058"), 30)
        with at(p, (-1.15, 3.55, 0), 4):
            rug(p, 0.72, 0.5, ("#5f6f7c", "#a8987c", "#8a4f52", "#b8ae98", "#66745c", "#8a4f52"), 34)
        seat(p, "girls")
        with on(p, "E", 0.0 - 0.02, 2.82):
            commode(a)
        # Under the slope, by the dormer: what they read, and who had to be sewn up again
        with on(p, "S", -0.86, KNEE + 0.004):
            shelf(p, -0.72, 0.72, 0.23, 0.68, "trim", IVORY, (0.06, 0.37))
            with at(p, (0, -0.2, 0.06)):
                books(p, -0.70, 0.02, rng, 0.25, 0.16)
            with at(p, (0.42, -0.115, 0.06), 6):  # a jigsaw, all its pieces counted; draughts
                p.box((-0.17, -0.1, 0), (0.17, 0.1, 0.045), "paper", ink("#3f5a78"), skip="b")
                p.box((-0.15, -0.09, 0.045), (0.16, 0.1, 0.08), "paper", ink("#8a3a30"), skip="b")
                with flatly(p, 0.005, 0.005, 0.0806):
                    hang(p, "wares", "puzzle_box", 0.3, 0.18, 0)
            with at(p, (-0.42, -0.1, 0.37), 14, scale=0.72):
                bear(p, srgb("#a07a4e", "wool"), 1.0)
                with at(p, (0.03, -0.118, 0.115), 8):  # a new piece of cloth on his belly, in large stitches
                    p.poly([(-0.028, 0, -0.03), (0.03, 0.001, -0.027), (0.027, 0.003, 0.03), (-0.03, 0.002, 0.026)], "plaid", (0.7, 0.5, 0.45, 0))
                    for q in range(7):
                        x, z = (-0.028 + 0.0093 * q, 0.028) if q < 7 else (0, 0)
                        p.tube([(x, -0.001, z - 0.006), (x + 0.002, -0.002, z + 0.006)], 0.0014, "wool", 3, srgb("#2a2420", "wool"), caps=False)
            with at(p, (0.0, -0.115, 0.37), -10):
                rabbit(p)
            with at(p, (0.42, -0.12, 0.37), 5):
                horse(p)
            with at(p, (-0.2, -0.12, 0.68)):
                music(p)
        # On the slope over the beds what they drew, tacked up in 1977
        for y, x, name, w, h, lean in ((1.72, -3.55, "sleigh_crayon", 0.31, 0.24, 2.5), (1.66, -3.95, "flowers_crayon", 0.2, 0.26, -3), (DEEP - 1.72, -3.6, "rainbow_crayon", 0.31, 0.24, -1.5)):
            tacked(p, x, y, name, w, h, lean)
        nightlight(a)
        marks(p)
        cartons(p)
    woven(p, first)


def tacked(p: Mesh, x: float, y: float, name: str, w: float, h: float, lean: float) -> None:
    """Paper on the slope of the roof, a pin in each upper corner; its lower edge has curled away."""
    front = y < DEEP / 2
    tilt = math.degrees(math.atan(0.92))
    with at(p, (x, y, under(y)), 180 if front else 0), at(p, pitch=90 - tilt - 0.0), at(p, (0, -0.002, 0), roll=lean):
        covered(p, "prints", name, w, h, lambda u, v: np.c_[(u - 0.5) * w, -0.0015 - 0.022 * np.clip(0.35 - v, 0, 1) ** 2 * 8 * (0.5 + u), (v - 0.5) * h], 3, 5)
        for s in (-1, 1):
            with at(p, (s * (w / 2 - 0.014), -0.002, h / 2 - 0.014), pitch=90):
                p.lathe([(0.0045, 0), (0.0045, 0.002), (0.0004, 0.0032)], "chrome", 8, tint=BRASS)


def rabbit(p: Mesh) -> None:
    """Knitted, sitting; one ear is of a later wool than the other."""
    grey, late = srgb("#9a938a", "wool"), srgb("#b89a8a", "wool")
    p.lathe(rounded([(0.02, 0), (0.052, 0.01), (0.062, 0.05), (0.045, 0.1), (0.028, 0.12), (0.0004, 0.124)], 1), "wool", 10, tint=grey)
    ball(p, (0.002, -0.008, 0.155), 0.044, "wool", grey, 10, 6, 0.95)
    for s, dye, bend in ((-1, grey, 0.012), (1, late, 0.05)):
        p.tube([(s * 0.018, 0, 0.19), (s * 0.026, 0.002, 0.23), (s * (0.03 + bend * 0.5), 0.0, 0.262), (s * (0.032 + bend), -0.012, 0.268 - bend * 0.5)], [0.011, 0.0155, 0.013, 0.006], "wool", 8, dye)
        p.tube([(s * 0.04, -0.03, 0.09), (s * 0.052, -0.06, 0.06), (s * 0.04, -0.075, 0.045)], [0.015, 0.0155, 0.012], "wool", 8, grey)
        p.tube([(s * 0.03, -0.03, 0.022), (s * 0.038, -0.075, 0.02), (s * 0.038, -0.1, 0.02)], [0.02, 0.0205, 0.016], "wool", 8, grey)
        disc_ = srgb("#1a1614" if s < 0 else "#6a4a30", "plastic")
        ball(p, (s * 0.016, -0.0475, 0.163), 0.0052, "plastic", disc_, 7, 4)
    p.tube([(-0.006, -0.0525, 0.146), (0, -0.055, 0.142), (0.006, -0.0525, 0.146)], 0.0014, "wool", 4, srgb("#5a3a38", "wool"), caps=False)


def horse(p: Mesh) -> None:
    """Of wood, on wheels, a string to pull it by; three wheels are red, the fourth is new."""
    pine, red = (0.58, 0.6, 0.72, 0), srgb("#8c2420")
    p.bevel_box((-0.095, -0.034, 0.026), (0.095, 0.034, 0.038), 0.004, "oak", pine)
    for k, (x, s) in enumerate(((-0.065, -1), (-0.065, 1), (0.065, -1), (0.065, 1))):
        with at(p, (x, s * 0.036, 0.021), pitch=90 * s * -1):
            p.lathe([(0.021, -0.003), (0.021, 0.006), (0.006, 0.008), (0.0004, 0.0085)], "oak" if k == 2 else "paint", 11, tint=dim(pine, 1.3) if k == 2 else red)
    puff(p, (-0.06, -0.021, 0.088), (0.055, 0.021, 0.135), 0.018, "oak", pine, 0.003, 1)
    for x in (-0.045, 0.04):
        for s in (-1, 1):
            p.tube([(x, s * 0.012, 0.1), (x + 0.004, s * 0.014, 0.036)], [0.0095, 0.0068], "oak", 8, pine)
    p.tube([(0.042, 0, 0.12), (0.066, 0, 0.158), (0.078, 0, 0.178), (0.104, 0, 0.164)], [0.019, 0.0155, 0.0145, 0.009], "oak", 9, pine)
    for s in (-1, 1):
        p.tube([(0.072, s * 0.008, 0.188), (0.071, s * 0.0095, 0.202)], [0.005, 0.0015], "oak", 5, pine)
    p.tube([(0.05, 0, 0.142), (0.062, 0, 0.17), (0.07, 0, 0.192)], 0.0055, "wool", 6, srgb("#4a3020", "wool"))
    p.tube([(-0.058, 0, 0.128), (-0.078, 0, 0.11), (-0.08, 0, 0.075)], [0.006, 0.0075, 0.003], "wool", 6, srgb("#4a3020", "wool"))
    p.tube([(0.095, 0, 0.032), (0.125, -0.01, 0.006), (0.13, -0.05, 0.004), (0.09, -0.075, 0.004), (0.03, -0.07, 0.004)], 0.0014, "cloth_plain", 4, srgb("#c8bfa8", "cloth_plain"), caps=False)


def music(p: Mesh) -> None:
    """A musical box, its lid up, nobody dances in it any more but the pin she stood on."""
    rose = srgb("#a8706c", "paint")
    for q in (((-0.07, -0.05, 0), (0.07, -0.044, 0.05)), ((-0.07, 0.044, 0), (0.07, 0.05, 0.05)), ((-0.07, -0.044, 0), (-0.064, 0.044, 0.05)), ((0.064, -0.044, 0), (0.07, 0.044, 0.05))):
        p.box(*q, "paint", rose, skip="b")
    level(p, -0.064, -0.044, 0.064, 0.044, 0.032, "cloth_plain", srgb("#c9b8a8", "cloth_plain"))
    with at(p, (0, 0.05, 0.05), pitch=-14):
        p.box((-0.07, -0.002, 0), (0.07, 0.004, 0.1), "paint", rose)
        quad(p, -0.06, 0.01, 0.06, 0.09, "chrome", (0.5, 0.5, 0.49, 0), -0.0026)
    p.tube([(0.0, 0, 0.032), (0.0, 0, 0.056)], 0.0012, "chrome", 5, BRASS)
    disc(p, (0, 0, 0.0325), 0.02, "chrome", BRASS, 14)


def nightlight(a: Asset) -> None:
    """In the socket by the girls' door: a moon of milk glass, on since it got dark."""
    p = a.near
    with on(p, "E", 0.0, 4.05, 0.3):
        p.bevel_box((-0.035, -0.006, -0.057), (0.035, 0, 0.057), 0.004, "plastic", srgb("#d6cba8", "plastic"))
        p.bevel_box((-0.014, -0.034, -0.03), (0.014, -0.004, 0.012), 0.004, "plastic", srgb("#d8cdb0", "plastic"))
        n = 20
        t = np.arange(n) / n * 2 * math.pi
        rings = [(0.05, -0.03, 0.75), (0.046, -0.04, 1.2), (0.03, -0.049, 1.9), (0.0125, -0.053, 2.4)]
        v = np.vstack([*[np.c_[r * np.cos(t), np.full(n, y), 0.03 + r * np.sin(t)] for r, y, _ in rings], [(0, -0.054, 0.03)]])
        e = np.r_[np.repeat([k for *_, k in rings], n), 2.5]
        face = 1 - 0.28 * np.exp(-(((v[:, 0] - 0.014) / 0.012) ** 2) - (((v[:, 2] - 0.038) / 0.01) ** 2)) - 0.22 * np.exp(-(((v[:, 0] + 0.015) / 0.016) ** 2) - (((v[:, 2] - 0.02) / 0.012) ** 2))
        f = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(3) for i in range(n)] + [(3 * n + i, 3 * n + (i + 1) % n, 4 * n) for i in range(n)]
        p.add(v, f, "lit", np.c_[np.ones(len(v)), np.full(len(v), 0.52), np.full(len(v), 0.2), e * face / 8], smooth=True)
        p.add(np.vstack([v[:n], v[:n] * (0.9, 0, 0.9) + (0, -0.026, 0.003)]), [(i, n + i, n + (i + 1) % n, (i + 1) % n) for i in range(n)], "plastic", srgb("#d6cba8", "plastic"), smooth=True)
        a.lamp("table", (0, -0.12, 0.03), 0.15, (1, 0.46, 0.14), 0.05, "girls")


HEIGHTS = {4: 1.02, 6: 1.15, 8: 1.27, 10: 1.385, 12: 1.49, 14: 1.60, 16: 1.68}
BORN = {"A": (1966, -0.03, 16), "M": (1968, 0.035, 16), "S": (1971, -0.055, 16), "D": (1974, 0.0, 12)}
"""What year, how much taller or smaller than most, and at what age it was done last. The door's frame would have had room for more."""


def marks(p: Mesh) -> None:
    """On the frame of the girls' door, seen from the landing: who stood there with a book on his head, and when. A pencil hangs beside it on a string: somebody new must be measured this year."""
    lead = ink("#4a4640")
    rng = np.random.default_rng(12)
    h = ROOMS["girls"].door
    with on(p, "W", SIDE, h.b + 0.005), at(p, (0, -0.0152, 0)):
        taken: list[float] = []
        for who, (born, off, last) in BORN.items():
            for age, z in HEIGHTS.items():
                if age > last:
                    continue
                z = z * (1 + off * 0.6) + float(rng.normal(0, 0.006))
                while any(abs(z - q) < 0.0135 for q in taken):
                    z += 0.0145
                taken.append(z)
                quad(p, 0.002, z, 0.022 + 0.006 * float(rng.random()), z + 0.0011, "paper", lead, -0.0002)
                write(p, f"{who}{(born + age) % 100}", 0.0245, z - 0.001, 0.0095, lead, y=-0.0002, pen=0.1, wob=0.05, rng=rng)
        p.tube([(0.058, -0.011, 1.735), (0.0585, -0.013, 1.6), (0.057, -0.012, 1.44)], 0.0008, "cloth_plain", 3, (0.8, 0.78, 0.7, 0), caps=False)
        p.tube([(0.057, -0.012, 1.44), (0.0565, -0.0125, 1.43), (0.056, -0.0135, 1.33), (0.056, -0.0135, 1.318)], [0.0034, 0.0036, 0.0036, 0.0006], "paint", 6, srgb("#b08a28"))
        ball(p, (0.058, -0.011, 1.737), 0.0028, "chrome", PLAIN, 6, 3)


def cartons(p: Mesh) -> None:
    """In the eaves, as far as one can see by the light of the room: what does not fit in and is not given away."""
    a, _, _, _ = HATCH
    y0 = DEEP - KNEE
    card: Tint = (0.62, 0.5, 0.36, 0)
    for x, y, w, d, h, z, yaw, open_, text in ((a + 0.42, y0 + 0.30, 0.46, 0.34, 0.30, 0, 4, 0, "ANNA SCHOOL"), (a + 0.40, y0 + 0.29, 0.38, 0.3, 0.2, 0.30, -5, 0, "TRAINS"), (a - 0.06, y0 + 0.42, 0.40, 0.36, 0.34, 0, -8, 0, "MARK"), (a + 0.86, y0 + 0.33, 0.36, 0.34, 0.28, 0, 9, 0.09, "DAVID")):
        with at(p, (x, y, z), yaw):
            carton(p, w, d, h, dim(card, 0.8), open_)
            with at(p, (0, -d / 2, 0)):
                write(p, text, 0, h * 0.42, min(0.05, w * 0.9 / len(text)), ink("#1c1a24"), y=-0.0008, pen=0.13, wob=0.05, middle=True)
    with at(p, (a + 0.86, y0 + 0.33, 0.21), 9):  # a scarf out of his
        p.tube([(-0.06, 0.02, 0.0), (0.0, -0.06, 0.05), (0.02, -0.16, 0.085), (0.03, -0.2, 0.03), (0.035, -0.205, -0.09)], [0.03, 0.034, 0.03, 0.028, 0.026], "wool", 9, srgb("#8a2c28", "wool"))


# --- The boys' room
def reading(a: Asset) -> None:
    """Between the beds, before the warm chimney: the lamp is on, it has been since six."""
    p = a.near
    with on(p, "E", CHIMNEY[0] - 0.02, 3.65):
        stand(p, 0.5, 0.36, 0.58, "oak", MAPLE)
        a.solid_box(-0.25, -0.36, 0.25, 0, 0.58)
        with at(p, (0, 0, 0.58)):
            with at(p, (0.01, -0.15, 0)):  # a ship's lantern made into a lamp
                p.lathe(rounded([(0.062, 0), (0.063, 0.014), (0.045, 0.024), (0.04, 0.05), (0.046, 0.07), (0.043, 0.12), (0.03, 0.14), (0.012, 0.15), (0.011, 0.215)], 1), "chrome", 14, tint=dim(BRASS, 0.85))
                shade(p, 0.215, 0.13, 0.082, 0.165, "#ffbe6a", 1.4, pleats=13)
                a.lamp("table", (0, 0, 0.27), 0.3, size=0.035, room="boys")
            for x, y in ((-0.17, -0.25), (0.175, -0.24)):
                with at(p, (x, y, 0.0005)):
                    water(p)
            with at(p, (-0.16, -0.1, 0.0), -14):  # two bells, wound: they always had to catch the early bus

                with at(p, (0, 0, 0.052), pitch=90):
                    p.lathe([(0.0004, -0.02), (0.038, -0.02), (0.042, -0.014), (0.042, 0.014), (0.038, 0.018), (0.035, 0.014)], "paint", 18, tint=srgb("#7a8a80"))
                    disc(p, (0, 0, 0.0142), 0.0355, "paper", (0.95, 0.91, 0.8, 0), 18)
                for q, long, wide in ((-5, 0.018, 0.0022), (-60, 0.028, 0.0016)):
                    with at(p, (0, -0.0148, 0.052), roll=q):
                        p.poly([(-wide, 0, -0.004), (wide, 0, -0.004), (0.0004, 0, long), (-0.0004, 0, long)], "paper", ink("#141010"))
                for s in (-1, 1):
                    p.lathe([(0.016, 0.0), (0.0135, 0.009), (0.0004, 0.014)], "chrome", 12, (s * 0.021, 0, 0.094), PLAIN)
                    p.tube([(s * 0.022, 0, 0.02), (s * 0.032, 0, 0.0)], 0.0035, "chrome", 6, PLAIN)
            with at(p, (0.165, -0.095, 0), 12):  # the last book, a leaf turned down where he stopped
                p.box((-0.055, -0.08, 0.002), (0.052, 0.08, 0.02), "paper", (0.9, 0.83, 0.66, 0), skip="tb")
                for z in (0, 0.02):
                    p.box((-0.058, -0.083, z), (0.056, 0.083, z + 0.0025), "paper", ink("#5a3024"))
                with flatly(p, 0, 0, 0.0232):
                    hang(p, "wares", "cover_space", 0.108, 0.16, 0)


def desk(a: Asset) -> None:
    """Under the wall by the stairs: a ship he never finished rigging with Mark, a globe with countries that are no more, the wireless they listened to under the blanket."""
    p, w, d, h = a.near, 1.16, 0.5, 0.74
    a.solid_box(-w / 2, -d, w / 2, 0)
    p.bevel_box((-w / 2, -d, h - 0.026), (w / 2, 0, h), 0.008, "oak", MAPLE)
    p.box((-w / 2 + 0.03, -d + 0.03, h - 0.13), (w / 2 - 0.03, -0.01, h - 0.026), "oak", dim(MAPLE, 0.94), skip="tk")
    for x0, x1 in ((-0.5, 0.0), (0.02, 0.52)):
        drawer(p, x0, h - 0.125, x1, h - 0.032, -d + 0.03, tint=dim(WOOD, 1.2))
    for sx in (-1, 1):
        for y in (-d + 0.05, -0.04):
            p.lathe([(0.012, 0), (0.019, 0.03), (0.014, 0.06), (0.025, 0.3), (0.017, 0.4), (0.027, 0.46), (0.024, h - 0.13)], "oak", 8, (sx * (w / 2 - 0.055), y, 0), MAPLE)
    with at(p, (0, 0, h)):
        with at(p, (0.36, -0.2, 0), -14):
            globe(p)
        with at(p, (-0.18, -0.21, 0), 6):
            ship(p)
        with at(p, (-0.47, -0.17, 0), 14):  # marbles in a jar
            if not p.clear([(0.036, 0), (0.04, 0.01), (0.04, 0.075), (0.03, 0.09), (0.032, 0.1)], 14):
                p.lathe([(0.036, 0), (0.04, 0.01), (0.04, 0.075), (0.03, 0.09)], "ice", 14, tint=(0.6, 0.62, 0.6, 0))
            rng = np.random.default_rng(2)
            for k in range(12):
                q, r = k * 2.4, 0.026 * math.sqrt((k % 6 + 0.5) / 6)
                ball(p, (r * math.cos(q), r * math.sin(q), 0.011 + 0.0165 * (k // 6) + 0.004 * float(rng.random())), 0.0088, "glaze", srgb(("#2c5a8c", "#8c2a24", "#3f7a4a", "#c8a03a", "#c8c4b8", "#5a3a6c")[k % 6], "glaze"), 6, 3)
        with at(p, (0.1, -0.39, 0), 8):  # tweezers, thread, glue: a hand's breadth from the ship
            p.tube([(-0.05, 0, 0.003), (0.04, 0.004, 0.003)], [0.0022, 0.0011], "chrome", 5)
            p.lathe([(0.0125, -0.04), (0.0135, -0.036), (0.0135, -0.012), (0.0125, -0.008)], "cloth_plain", 10, (0.075, 0.03, 0.045), (0.3, 0.26, 0.2, 0))
    with at(p, (0.08, -d - 0.1, 0), 176):
        chair(p, "ladder", "oak", dim(MAPLE, 0.95))
        a.solid_box(-0.21, -0.2, 0.21, 0.26, 0.9)


def globe(p: Mesh) -> None:
    """A world in seven colours, on a leaning axis."""
    r, c = 0.115, np.array([0, 0, 0.19])

    def round_(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        q, s = u * 2 * math.pi, (v - 0.5) * math.pi
        x = np.c_[np.cos(q) * np.cos(s), np.sin(q) * np.cos(s), np.sin(s)] * r
        t = math.radians(23)
        return np.c_[x[:, 0] * math.cos(t) + x[:, 2] * math.sin(t), x[:, 1], -x[:, 0] * math.sin(t) + x[:, 2] * math.cos(t)] + c
    covered(p, "prints", "map", 0.72, 0.36, round_, 16, 9, (0.46, 0.5, 0.47, 0))
    t = np.linspace(math.radians(-67), math.radians(113), 13)
    p.tube(np.c_[(r + 0.009) * np.cos(t), 0 * t, (r + 0.009) * np.sin(t)] + c, 0.004, "chrome", 7, BRASS)
    p.lathe([(0.068, 0), (0.069, 0.008), (0.05, 0.016), (0.014, 0.026), (0.01, 0.045), (0.013, 0.066)], "walnut", 18, tint=WOOD)


def ship(p: Mesh) -> None:
    """A schooner two spans long on its cradle: hull painted, two masts, one of three sails set; the threads of the other hang."""
    n = 11
    u = np.linspace(-1, 1, n)
    wide = 0.034 * np.clip(1 - np.abs(u) ** 2.6, 0.02, 1)
    deck = 0.098 + 0.018 * u**2
    hull = lambda k, z, dive: np.c_[u * 0.2 * (1 - 0.06 * dive), wide * k, deck * (1 - z) + 0.052 * z + 0.012 * dive * u**2]
    black, white, red = srgb("#24282c"), srgb("#d8d2c0"), srgb("#7c2a22")
    for s in (-1, 1):
        rows = [hull(s, 0, 0), hull(s * 1.02, 0.3, 0.3), hull(s * 0.8, 0.75, 0.8), hull(s * 0.12, 1.1, 1.0)]
        for a, b, dye in ((rows[0], rows[1], black), (rows[1], rows[2], black), (rows[2], rows[3], red)):
            p.add(np.vstack([a, b]), [(i, n + i, n + i + 1, i + 1)[::s] for i in range(n - 1)], "paint", dye, smooth=True)
        p.tube(rows[0] + (0, 0, 0.003), 0.0019, "oak", 5, (0.6, 0.6, 0.6, 0), caps=False)
    p.add(np.vstack([hull(-1, 0, 0), hull(1, 0, 0)]) - (0, 0, 0.004), [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], "oak", (0.7, 0.68, 0.7, 0))
    for x in (-0.09, 0.09):
        p.box((x - 0.006, -0.04, 0), (x + 0.006, 0.04, 0.056), "oak", dim(MAPLE, 0.8))
    p.tube([(0.18, 0, 0.115), (0.27, 0, 0.14)], [0.003, 0.0018], "oak", 6, MAPLE)
    for x, tall in ((0.06, 0.36), (-0.075, 0.39)):
        p.tube([(x, 0, 0.095), (x - 0.008, 0, tall)], [0.0038, 0.0018], "oak", 7, MAPLE)
        p.tube([(x, 0, 0.13), (x - 0.115, 0.0, 0.135)], 0.0019, "oak", 5, MAPLE)
    for x, tall in ((0.06, 0.36),):  # the sail that is set
        v = np.array([(x - 0.004, 0, 0.135), (x - 0.11, 0.004, 0.14), (x - 0.075, 0.012, 0.3), (x - 0.008, 0, 0.325), (x - 0.055, 0.014, 0.21)])
        f = [(1, 0, 4), (2, 1, 4), (3, 2, 4), (0, 3, 4)]
        p.add(v, f, "cloth_plain", white, smooth=True)
        p.add(v + (0, 0.0008, 0), [q[::-1] for q in f], "cloth_plain", white, smooth=True)
        del tall
    thread = (0.36, 0.32, 0.26, 0)
    for q in ([(0.052, 0, 0.355), (0.268, 0, 0.14)], [(0.052, 0, 0.355), (-0.083, 0, 0.385)], [(0.06, 0.034, 0.1), (0.054, 0, 0.33)], [(0.06, -0.034, 0.1), (0.054, 0, 0.33)], [(-0.083, 0, 0.385), (-0.09, -0.03, 0.25), (-0.1, -0.05, 0.12), (-0.09, -0.09, 0.003), (-0.03, -0.12, 0.002)]):
        p.tube(q, 0.0006, "cloth_plain", 3, thread, caps=False)


def glider(p: Mesh) -> None:
    """Balsa and tissue, on two threads from the ceiling: it turns a little whenever the door is opened."""
    tissue, wood = srgb("#c8a83a", "paper"), (0.72, 0.72, 0.8, 0)
    p.tube([(0.24, 0, 0), (0.18, 0, 0.003), (0.0, 0, 0.004), (-0.3, 0, 0.012)], [0.004, 0.0125, 0.011, 0.0035], "oak", 8, wood)
    n = 9
    s = np.linspace(-1, 1, n)
    lead, trail = np.c_[0.085 - 0.02 * s**2, s * 0.42, 0.016 + 0.05 * np.abs(s) ** 1.3], np.c_[-0.045 + 0.03 * s**4, s * 0.42, 0.014 + 0.05 * np.abs(s) ** 1.3]
    mid = (lead * 0.65 + trail * 0.35) + (0, 0, 0.011)
    f = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)] + [(n + i, n + i + 1, 2 * n + i + 1, 2 * n + i) for i in range(n - 1)]
    p.add(np.vstack([lead, mid, trail]), f, "paper", tissue, smooth=True)
    p.add(np.vstack([lead, trail]) - (0, 0, 0.001), [(i + 1, i, n + i, n + i + 1) for i in range(n - 1)], "paper", dim(tissue, 0.85), smooth=True)
    for q in ([(-0.24, -0.13, 0.014), (-0.24, 0.13, 0.014), (-0.3, 0.12, 0.014), (-0.3, -0.12, 0.014)],):
        p.poly(q, "paper", srgb("#a83028", "paper"))
        p.poly([(x, y, z - 0.001) for x, y, z in q[::-1]], "paper", srgb("#a83028", "paper"))
    q = [(-0.23, 0, 0.012), (-0.31, 0, 0.012), (-0.31, 0, 0.1), (-0.27, 0, 0.095)]
    for t, y in ((1, 0.0006), (-1, -0.0006)):
        p.poly([(a, y, c) for a, _, c in q][::t], "paper", srgb("#a83028", "paper"))


def glove(p: Mesh) -> None:
    """A fielder's, its pocket made with a ball and a belt the winter it was new; the ball is still in it."""
    hide = srgb("#7a4a26", "plastic")
    puff(p, (-0.075, -0.09, 0), (0.08, 0.05, 0.042), 0.02, "plastic", hide, 0.004, 1, skip="b", wob=0.004, seed=4)
    for k, (x, q, long) in enumerate(((-0.058, 14, 0.12), (-0.022, 5, 0.135), (0.016, -4, 0.13), (0.052, -13, 0.112))):
        t = math.radians(q)
        p.tube([(x, 0.03, 0.022), (x - math.sin(t) * long * 0.55, 0.03 + long * 0.55, 0.036), (x - math.sin(t) * long, 0.03 + long, 0.052 + 0.004 * k)], [0.02, 0.0205, 0.013], "plastic", 7, dim(hide, 1.05 - 0.04 * k))
    p.tube([(0.07, -0.05, 0.022), (0.118, -0.005, 0.034), (0.128, 0.06, 0.055)], [0.024, 0.0225, 0.014], "plastic", 9, hide)
    for k in range(5):
        p.tube([(0.082 + 0.008 * k, 0.03 + 0.016 * k, 0.04), (0.1 + 0.005 * k, 0.045 + 0.016 * k, 0.045)], 0.0022, "plastic", 4, dim(hide, 0.6), caps=False)
    c = (0.02, 0.02, 0.072)
    ball(p, c, 0.0365, "trim", (0.46, 0.43, 0.36, 0), 12, 7)
    t = np.linspace(0, 2 * math.pi, 17)
    p.tube(np.c_[c[0] + 0.0366 * np.cos(t) * 0.9, c[1] + 0.0366 * np.sin(t) * 0.8, c[2] + 0.016 * np.cos(2 * t) + 0.012] , 0.0011, "wool", 3, srgb("#9a2a24", "wool"), caps=False)


def lorry(p: Mesh) -> None:
    """Pressed steel, dented, painted again by hand; a rear axle whittled from a clothes peg."""
    blue, red = srgb("#33567a"), srgb("#8c2a22")
    p.box((-0.15, -0.045, 0.034), (0.15, 0.045, 0.044), "metal", srgb("#3a3a3a", "metal"))
    p.bevel_box((0.05, -0.043, 0.044), (0.105, 0.043, 0.115), 0.009, "paint", blue)
    p.bevel_box((0.1, -0.036, 0.044), (0.155, 0.036, 0.083), 0.012, "paint", blue)
    for s in (-1, 1):
        with at(p, (0.078, s * 0.0436, 0.09), 0 if s < 0 else 180):
            quad(p, -0.018, -0.014, 0.018, 0.016, "glass_dark", PLAIN)
        ball(p, (0.156, s * 0.025, 0.06), 0.0075, "chrome", PLAIN, 8, 5)
    quad_ = [(0.1056, 0.032, 0.085), (0.1056, -0.032, 0.085), (0.1056, -0.032, 0.107), (0.1056, 0.032, 0.107)]
    p.poly(quad_[::-1], "glass_dark")
    for q in (((-0.15, -0.045, 0.044), (0.04, -0.041, 0.085)), ((-0.15, 0.041, 0.044), (0.04, 0.045, 0.085)), ((-0.15, -0.041, 0.044), (-0.146, 0.041, 0.085)), ((0.036, -0.041, 0.044), (0.04, 0.041, 0.095))):
        p.box(*q, "paint", red)
    for x, s in ((0.105, -1), (0.105, 1), (-0.085, -1), (-0.085, 1)):
        with at(p, (x, s * 0.045, 0.026), pitch=-90 * s):
            p.lathe([(0.026, -0.008), (0.026, 0.007), (0.02, 0.01), (0.0135, 0.0075), (0.0004, 0.009)], "rubber", 13, tint=PLAIN)
            disc(p, (0, 0, 0.0092), 0.011, "paint", red, 12)
    p.tube([(-0.085, -0.06, 0.026), (-0.085, 0.06, 0.026)], 0.0048, "oak", 7, (0.75, 0.72, 0.75, 0))


def boys(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    rng = np.random.default_rng(77)
    with at(p, (0, 0, UP)):
        wear: tuple[Cover, ...] = (("plaid", (0.62, 0.5, 0.5, 0), 2.6), ("cloth_plain", srgb("#6f86a4", "cloth_plain"), 1))
        for k, (y, name, dye, stripe, g) in enumerate(((2.58, "MARK", "#2c3f66", "#c9b48c", -1), (4.74, "DAVID", "#7c1c1e", None, 1))):
            with on(p, "E", 4.92 - 0.012, y):
                spool(p)
                with at(p, scale=(g, 1, 1)):
                    if k == 0:  # a camp blanket, striped at its foot
                        high = made(p, ("wool", srgb("#c4b48e", "wool"), 1), srgb("#6a3230", "wool"), 23, slant=0.03, stripes=((0.12, 0.17, "#2c3a4c"), (0.21, 0.26, "#a88a34"), (0.30, 0.35, "#8a2c28"), (0.39, 0.44, "#3c5a40")))
                    else:
                        high = made(p, ("wool", srgb("#4a627c", "wool"), 1), srgb("#a89878", "wool"), 27, half=True)
                if k == 0:  # and a torch: to read by, when the lamp is out
                    with at(p, (0.2, -0.98, high(0.2, -0.98) + 0.021), 38), at(p, pitch=90):
                        p.lathe([(0.0004, -0.085), (0.015, -0.085), (0.0165, -0.08), (0.0165, 0.045), (0.0245, 0.066), (0.0255, 0.082), (0.023, 0.083), (0.0215, 0.078), (0.0004, 0.076)], "chrome", 14, tint=(0.44, 0.44, 0.43, 0))
                        p.lathe([(0.0169, -0.05), (0.0169, 0.0)], "rubber", 14)
                with at(p, ((-0.12, 0.03)[k], (-1.30, -1.42)[k], high(0, -1.42) + 0.003), (17, 3)[k]):
                    pajamas(p, 0.25, 0.29, wear[k], srgb(("#2a3a5a", "#d8d2c4")[k], "cloth_plain"), new=k == 1)
                with at(p, (-0.3 * g, -LONG - 0.069, 0.585)):
                    sock(p, name, srgb(dye, "wool"), srgb(stripe, "wool") if stripe else None)
                a.solid_box(-WIDE / 2 - 0.05, -LONG - 0.09, WIDE / 2 + 0.05, 0, 0.6)
                with at(p, ((0.70 * g, -0.72, 0.012), (0.72 * g, -0.95, 0.012))[k], (85, 62)[k]):
                    slippers(p, srgb(("#5a4030", "#3a4a5c")[k], "wool"))
        reading(a)
        with on(p, "W", 1.05 + 0.02, 2.72):
            desk(a)
        with on(p, "W", 1.05, 2.72, 1.52, 0.6):
            hang(p, "prints", "topo", 0.42, 0.42, -0.002)
            for s in (-1, 1):
                with at(p, (s * 0.195, -0.002, 0.195), pitch=90):
                    p.lathe([(0.0045, 0), (0.0045, 0.002), (0.0004, 0.0032)], "chrome", 8, tint=BRASS)
        with at(p, (2.35, 3.95, 0), 88):
            rug(p, 0.86, 0.56, ("#3f4c5c", "#8a7a5c", "#6a3430", "#a89a7c", "#46563f", "#6a3430"), 36)
        seat(p, "boys")
        # In the low wall at the back what boys leave behind
        with on(p, "N", 2.75, DEEP - KNEE - 0.004):
            shelf(p, -0.8, 0.8, 0.25, 0.7, "oak", MAPLE, (0.06, 0.38))
            with at(p, (0, -0.2, 0.06)):
                books(p, -0.78, -0.08, rng, 0.26, 0.17)
            with at(p, (0.42, -0.13, 0.06), -8):
                lorry(p)
            with at(p, (-0.5, -0.14, 0.38), 12):
                glove(p)
            with at(p, (0.05, -0.12, 0.38), 5):  # a cigar box of stamps, shut with a rubber band
                p.bevel_box((-0.11, -0.075, 0), (0.11, 0.075, 0.055), 0.003, "oak", (0.6, 0.45, 0.42, 0))
                p.box((-0.012, -0.0765, 0), (-0.004, 0.0765, 0.0562), "plastic", srgb("#8a5a3a", "plastic"), skip="b")
                with flatly(p, 0.03, 0, 0.0556):
                    hang(p, "wares", "stamps", 0.13, 0.1, 0)
            with at(p, (0.5, -0.13, 0.38), -6):  # skates, their blades greased, laces tied together
                for s in (-1, 1):
                    skate(p, s)
        for y, x, name, w, h, lean in ((1.72, 3.75, "train_crayon", 0.31, 0.24, 2), (1.7, 4.15, "dinosaur_crayon", 0.3, 0.23, -2.5)):
            tacked(p, x, y, name, w, h, lean)
        with at(p, (2.05, 3.55, 1.93), 118, roll=-4):
            glider(p)
            for x in (0.1, -0.2):
                p.tube([(x, 0, 0.012), (x * 0.9, 0, 0.262)], 0.0005, "cloth_plain", 3, (0.8, 0.78, 0.7, 0), caps=False)
        # Sticks in the corner behind the door
        for x, lean, dye in ((0.0, 4.0, "#8a5a34"), (0.07, 6.5, "#6f4a2c")):
            with on(p, "W", 1.05, 5.42 + x), at(p, (0, -0.115, 0), pitch=-lean * 0.9, roll=2):
                p.box((-0.013, -0.009, 0.05), (0.013, 0.009, 1.08), "oak", srgb(dye, "oak"))
                p.tube([(0, 0, 0.09), (0.03, -0.004, 0.035), (0.09, -0.01, 0.026), (0.21, -0.02, 0.03)], [0.012, 0.0125, 0.011, 0.009], "oak", 7, srgb(dye, "oak"))
                for z in (0.95, 0.985, 1.02, 1.055):
                    p.box((-0.0142, -0.0102, z), (0.0142, 0.0102, z + 0.026), "cloth_plain", (0.12, 0.12, 0.12, 0), skip="bt")
    woven(p, first)


def skate(p: Mesh, s: int) -> None:
    """One of a pair, on its side against the other."""
    black, steel = srgb("#1f1c1a", "plastic"), (0.52, 0.52, 0.52, 0)
    with at(p, (0.0, 0.032 * s, 0.0)):
        p.box((-0.125, -0.002, 0.0), (0.115, 0.002, 0.03), "chrome", steel)
        for x in (-0.07, 0.06):
            p.box((x - 0.012, -0.012, 0.028), (x + 0.012, 0.012, 0.048), "chrome", steel)
        st = ((0.125, 0.012, 0.05, 0.062), (0.1, 0.026, 0.048, 0.086), (0.04, 0.03, 0.048, 0.1), (-0.01, 0.026, 0.048, 0.15), (-0.05, 0.027, 0.048, 0.2), (-0.095, 0.026, 0.05, 0.205), (-0.115, 0.012, 0.055, 0.2))
        rows = [[(x, w * k, z0 + (z1 - z0) * h) for k, h in ((-0.9, 0), (-1, 0.5), (-0.55, 1), (0.55, 1), (1, 0.5), (0.9, 0))] for x, w, z0, z1 in st]
        f = [(6 * j + i, 6 * j + 6 + i, 6 * j + 7 + i, 6 * j + 1 + i)[::-1] for j in range(len(st) - 1) for i in range(5)]
        p.add(np.array(rows).reshape(-1, 3), f, "plastic", black, smooth=True)
        for k in range(4):
            x, z = 0.055 - 0.022 * k, 0.1 + 0.02 * k
            p.tube([(x, -0.016, z), (x - 0.006, 0, z + 0.008), (x, 0.016, z)], 0.002, "cloth_plain", 4, (0.8, 0.78, 0.7, 0), caps=False)


__all__ = ["boys", "girls"]
