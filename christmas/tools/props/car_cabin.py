"""What one sees through a car's windows: seats, dashboard, wheel, shelf, and the things its people left lying. Page axes, driver on the +x side. `far` leaves only what reads from 17 m."""

from __future__ import annotations

from typing import TYPE_CHECKING

from car_parts import Line, block, put, ribbon, rod, sheet
from car_parts import pillow as stuffed
from shape import Array, Fine, np, plain

if TYPE_CHECKING:
    from car_room import Room
    from cars import Car


def pillow(m: Fine, *args: object, nu: int = 12, nv: int = 6, **more: object) -> None:
    """As car_parts has it, with fewer faces: all of this is seen through glass, by night."""
    stuffed(m, *args, nu=max(8, round(nu * 0.75)), nv=max(4, round(nv * 0.75)), **more)  # type: ignore[arg-type]


def shade(t: tuple[float, ...], k: float) -> tuple[float, ...]:
    return (*(min(1.0, v * k) for v in t[:3]), 0.0)


def loft(m: Fine, path: Array, n: Array, across: Line, half: Array, x: float, tint: tuple[float, ...], tones: Array, mat: str = "cloth_plain") -> None:
    """Upholstery: a line (rows of (z, y), with the ways `n` they look) drawn across from side to side. across: (share of the half width, how far it dips there, how light); half: half its width, row by row."""
    u, dip, light = np.array(across, float).T
    zy = path[:, None] - n[:, None] * dip[None, :, None]
    p = np.stack([x + u[None] * half[:, None], zy[..., 1], zy[..., 0]], -1)
    t = np.clip(np.array(tint[:3]) * (tones[:, None] * light[None])[..., None], 0, 1)
    sheet(m, p, mat, np.concatenate([t, np.zeros((*t.shape[:2], 1))], -1))


def lines_of(wide: float, far: bool, flutes: float, thick: float, places: int = 1) -> Line:
    """Across a seat: rounded at its ends, a bolster at each, sewn off by a seam, channels or a plain middle between. places: how many sit on it, with a deeper fold between them."""
    if far:
        return [(-1, thick, 0.8), (-0.93, 0.0, 1.0), (0.93, 0.0, 1.0), (1, thick, 0.8)]
    e = lambda d: 1 - d / wide
    out = [(e(0.0), thick, 0.7), (e(0.012), thick * 0.3, 0.9), (e(0.034), 0.002, 1.0), (e(0.070), -0.010, 1.03), (e(0.100), 0.011, 0.55)]
    inner = wide - 0.112
    folds = np.linspace(-wide, wide, places + 1)[1:-1]
    mid = []
    if flutes:
        many = max(1, round(2 * inner / flutes))
        for i, x in enumerate(np.linspace(-inner, inner, 2 * many + 1)):
            seam = i % 2 == 0 and 0 < i < 2 * many
            fold = seam and any(abs(x - f) < 0.6 * inner / many for f in folds)
            mid.append((x / wide, 0.014 if fold else 0.008 if seam else -0.002, 0.45 if fold else 0.72 if seam else 1.06))
    else:
        # Smooth, in a lighter cloth than the bolsters; a narrow deep line where one place ends and the next begins.
        mid.append((-inner / wide, 0.001, 1.12))
        for f in folds:
            mid += [((f - 0.10) / wide, -0.008, 1.12), ((f - 0.014) / wide, 0.002, 1.0), (f / wide, 0.016, 0.42), ((f + 0.014) / wide, 0.002, 1.0), ((f + 0.10) / wide, -0.008, 1.12)]
        if not len(folds):
            mid.append((0.0, 0.004, 1.12))
        mid.append((inner / wide, 0.001, 1.12))
    return [(-u, d, k) for u, d, k in out] + mid + [(u, d, k) for u, d, k in out[::-1]]


def outward(path: Array) -> Array:
    """Which way a line in (z, y) looks that goes up the front of a seat and down its back."""
    t = np.gradient(path, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    return np.stack([t[:, 1], -t[:, 0]], -1)


def seat(m: Fine, c: Car, x: float, y: float, z: float, wide: float, far: bool, rest: float = 0.13, bench: int = 0, high: float = 0.33, flutes: float = 0.12, floor: float | None = None) -> None:
    """y: top of its cushion, z: middle of it. rest: half width of the headrest, 0 for none. bench: how many sit on it. high: half the height of its back. floor: what it stands on."""
    t, floor = plain(c.cloth, "cloth_plain"), c.floor if floor is None else floor
    dark = plain("#1d1d20")
    # The cushion: from under the back over the thighs and down its front.
    q = np.array([(0.27, -0.155), (0.285, -0.06), (0.262, -0.012), (0.19, 0.006), (0.0, -0.002), (-0.30, -0.02)])
    if far:
        q = q[[0, 1, 3, 5]]
    path = q + (z, y)
    tones = np.interp(q[:, 1], (-0.155, -0.05, 0.0), (0.62, 0.92, 1.0))
    loft(m, path, outward(path), lines_of(wide, far, flutes, 0.13, bench), np.full(len(q), wide), x, t, tones)
    # What it stands on: rails for one, a boxed step for a bench.
    if bench:
        block(m, (x - wide * 0.97, floor - 0.01, z - 0.28), (x + wide * 0.97, y - 0.11, z + 0.235), "cloth_plain", shade(t, 0.45), skip="b")
    else:
        block(m, (x - wide * 0.94, y - 0.17, z - 0.30), (x + wide * 0.94, y - 0.10, z + 0.25), "plastic", dark)
        if not far:
            for s in (-0.7, 0.7):
                block(m, (x + s * wide - 0.018, floor, z - 0.26), (x + s * wide + 0.018, y - 0.16, z + 0.24), "metal", (0.12, 0.12, 0.12, 0))
    # The back: up its front, over the top, down behind. It leans, is fullest in the small of the back, and draws in at the shoulders.
    tall, lean = 2 * high, np.radians(17 if bench else 20)
    up, fwd = np.array([-np.sin(lean), np.cos(lean)]), np.array([np.cos(lean), np.sin(lean)])
    rows = [(0.0, 0.040, 0.8), (0.20, 0.072, 1.0), (0.55, 0.062, 1.0), (0.86, 0.048, 1.0), (0.96, 0.033, 1.02), (1.0, 0.002, 1.0), (0.965, -0.034, 0.85), (0.86, -0.048, 0.65), (-0.06, -0.055, 0.45)]
    if far:
        rows = [rows[i] for i in (0, 2, 4, 5, 7, 8)]
    h, d, tones = np.array(rows).T
    foot = np.array([z - 0.235, y - 0.04])
    path = foot + up * (h * tall)[:, None] + fwd * d[:, None]
    half = wide * (1 - (0.03 if bench else 0.13) * np.clip((h - 0.6) / 0.4, 0, 1) ** 1.5)
    loft(m, path, outward(path), lines_of(wide, far, flutes, 0.045, bench), half, x, t, tones)
    if not rest:
        return
    top = foot + up * tall
    at = top + up * 0.135 + fwd * 0.012
    for k in np.linspace(-0.56, 0.56, 2) * wide if bench else (0.0,):
        stuffed(m, (x + k, at[1], at[0]), (rest, 0.088, 0.048), "cloth_plain", t, 0.55, tip=np.degrees(lean) * 0.7, nu=8 if far else 14, nv=4 if far else 5)
        for s in () if far else (-0.06, 0.06):
            rod(m, [(x + k + s, *(top - up * 0.02)[::-1]), (x + k + s, *(at - up * 0.05)[::-1])], 0.0055, "chrome", 5, caps=False)


def dash(m: Fine, c: Car, far: bool, room: Room) -> float:
    """Its top runs on under the foot of the windscreen's frame. Returns where its near edge is, z."""
    foot = room.edge(1, room.foot)
    y, z1, w = c.belt - 0.015, c.fire, c.wide - 0.072
    z0 = z1 - c.dash
    hard, dark = plain(c.hard), plain("#17171a")
    line = [(z1 + 0.02, y - 0.03), (z0 + 0.22, y), (z0 + 0.05, y - 0.008), (z0 + 0.008, y - 0.03), (z0, y - 0.075), (z0 + 0.035, y - 0.2), (z0 + 0.05, y - 0.26), (z0 + 0.17, y - 0.42)]
    if far:
        line = [line[0], line[1], line[4], line[7]]
    xs = np.linspace(w, -w, 3 if far else 7)
    # Its top bows toward the glass in the middle.
    p = np.array([[(x, v, z + 0.03 * (x / w) ** 2) for x in xs] for z, v in line])
    tint = np.array([[hard if i > 3 else shade(hard, 0.62)] * len(xs) for i in range(len(line))]) if not far else hard
    p[0, :, 2] = np.maximum(np.interp(xs, foot[:, 0], foot[:, 2]) + 0.012, p[1, :, 2] + 0.02)
    p[0, :, 1] = np.minimum(foot[0, 1] + 0.012, y)
    if not far:  # Level as far as it can be, for all that lies on it.
        flat = p[1] * (1, 1, 0) + (p[0] - (0, 0, 0.09)) * (0, 0, 1)
        p = np.insert(p, 1, flat, 0)
        tint = np.insert(tint, 1, tint[0], 0)
    p = room.under(p)
    sheet(m, p, "plastic", tint, flip=True)
    if far:
        return z0
    # The driver's hood over the instruments, and what is under it.
    d = c.driver
    a = np.linspace(-1, 1, 7)
    hood = np.array([[(d - 0.19 * s * k, y + (0.066 * (1 - abs(s) ** 3.2) - 0.004) * h, z0 + dz) for s in a] for k, h, dz in ((0.9, 0.02, 0.27), (1.0, 0.8, 0.17), (1.04, 1.0, 0.0), (0.98, 0.86, -0.004))])
    sheet(m, hood, "plastic", shade(hard, 0.55), flip=True)
    block(m, (d - 0.18, y - 0.075, z0 + 0.03), (d + 0.18, y + 0.045, z0 + 0.034), "plastic", dark)
    for x, r in ((0.085, 0.042), (-0.02, 0.042)):
        t = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        put(m, np.stack([d + x + r * np.cos(t), y - 0.012 + r * np.sin(t), np.full(8, z0 + 0.027)], -1), [range(8)[::-1]], "plastic", plain("#8f948c") if r > 0.03 else plain("#6d5a48"), smooth=False)
        block(m, (d + x - 0.0015, y - 0.012, z0 + 0.0235), (d + x + 0.0015, y - 0.012 + r * 0.8, z0 + 0.026), "plastic", plain("#c05a1a"))
    # The radio.
    mid = 0.02
    block(m, (mid - 0.105, y - 0.215, z0 + 0.004), (mid + 0.105, y - 0.055, z0 + 0.04), "plastic", dark)
    block(m, (mid - 0.088, y - 0.118, z0 - 0.002), (mid + 0.088, y - 0.07, z0 + 0.01), "chrome", (0.16, 0.16, 0.17, 0))
    block(m, (mid - 0.05, y - 0.105, z0 - 0.004), (mid + 0.03, y - 0.085, z0), "plastic", plain("#0c0c0e"))
    for s in (-0.075, 0.075):
        rod(m, [(mid + s, y - 0.095, z0 - 0.016), (mid + s, y - 0.095, z0 + 0.0)], 0.011, "chrome", 5)
    return z0


def wheel(m: Fine, c: Car, z0: float, far: bool) -> None:
    """The steering wheel, its column and the stalks on it."""
    x, y, z = c.driver, c.belt + 0.015, z0 - 0.17
    t = np.radians(24)
    u, v = np.array([1.0, 0, 0]), np.array([0, np.cos(t), np.sin(t)])
    n = np.cross(v, u)  # Toward the driver.
    n = n if n[2] < 0 else -n
    at, dark = np.array([x, y, z]), plain(c.rim)
    a = np.linspace(0, 2 * np.pi, 12 if far else 21)
    ring = at + 0.188 * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v)
    rod(m, ring, 0.0135, "plastic", 4 if far else 5, dark, caps=False)
    hub = at - n * 0.035
    for b in c.spokes:
        b = np.radians(b)
        e = at + 0.183 * (np.cos(b) * u + np.sin(b) * v)
        rod(m, [hub, (hub + e) / 2 - n * 0.006, e], [0.024, 0.016, 0.013], "plastic", 3 if far else 5, dark)
    if far:
        return
    pillow(m, hub + n * 0.008, (0.075, 0.055, 0.03), "plastic", shade(dark, 1.3), 0.5, tip=24, nu=12, nv=4)
    rod(m, [hub, hub - n * 0.24], [0.038, 0.045], "plastic", 6, plain(c.hard))
    for s in (-1, 1):
        rod(m, [hub - n * 0.06, hub - n * 0.055 + s * 0.17 * u + 0.03 * v], 0.006, "plastic", 5, plain("#101012"))


def air_tree(m: Fine, at: tuple[float, float, float], color: str, turn: float = 0.0) -> None:
    """A cardboard fir on a string."""
    x, y, z = at
    half = [(0.0, 0.0), (0.014, -0.022), (0.007, -0.022), (0.022, -0.045), (0.012, -0.045), (0.029, -0.072), (0.007, -0.072), (0.007, -0.086)]
    q = [(-a, b) for a, b in half[1:]] + [(a, b) for a, b in half[::-1]]
    ct, st = np.cos(turn), np.sin(turn)
    p = np.array([(x + a * ct, y + b, z + a * st) for a, b in q])
    # The outline is no simple fan: slices from top to foot.
    n = len(half) - 1
    left, right = [p[i] for i in range(n)], [p[2 * n - i - 1] for i in range(n)]
    top = p[-1]
    v = np.array([top, *left, *right])
    faces = [(0, 1, 1 + n)] + [(1 + i, 2 + i, 2 + n + i, 1 + n + i) for i in range(n - 1)]
    for f in (faces, [g[::-1] for g in faces]):
        put(m, v, f, "paper", plain(color, "paper"), smooth=False)
    rod(m, [(x, y, z), (x, y + 0.09, z + 0.004)], 0.0012, "plastic", 3, plain("#d8d4c8"), caps=False)


def lanyard(m: Fine, at: tuple[float, float, float]) -> None:
    """A nurse's: a band in two loops and a badge with a picture and lines on it, blank otherwise."""
    x, y, z = at
    blue = plain("#1f5f8a", "cloth_plain")
    for s in (-1, 1):
        a = np.linspace(0, 1, 5)
        p = np.stack([x + s * 0.032 * np.sin(np.pi * a) ** 0.8, y - 0.19 * a, z + 0.006 * s + 0.01 * np.sin(3 * a)], -1)
        q = p + (0, 0, 0.012)
        for flip in (False, True):
            sheet(m, np.array([p, q]), "cloth_plain", blue, flip=flip)
    rod(m, [(x, y - 0.185, z), (x + 0.004, y - 0.22, z)], 0.004, "chrome", 5)
    m.push((0, 0, 0))
    lo, hi = (x - 0.026, y - 0.305, z - 0.001), (x + 0.034, y - 0.222, z + 0.001)
    block(m, lo, hi, "paper", plain("#e8e6df", "paper"))
    for k in (-1, 1):
        zf = z + k * 0.0016
        block(m, (x - 0.018, y - 0.262, zf - 0.0003), (x + 0.004, y - 0.236, zf + 0.0003), "paper", plain("#8a6a58", "paper"))
        block(m, (x - 0.026, y - 0.231, zf - 0.0003), (x + 0.034, y - 0.222, zf + 0.0003), "paper", plain("#b03038", "paper"))
        for i in range(2):
            block(m, (x - 0.018, y - 0.275 - i * 0.008, zf - 0.0003), (x + 0.026 - i * 0.008, y - 0.272 - i * 0.008, zf + 0.0003), "paper", plain("#4c5560", "paper"))
    m.pop()


def present(m: Fine, at: tuple[float, float, float], size: tuple[float, float, float], paper: str, band: str, turn: float = 0.0, far: bool = False) -> None:
    """at: middle of its foot. A box in paper with a band both ways and a bow."""
    a, h, b = size[0] / 2, size[1], size[2] / 2
    m.push((at[0], -at[2], at[1]), yaw=turn)
    block(m, (-a, 0, -b), (a, h, b), "paper", plain(paper, "paper"), r=0)
    t = plain(band, "cloth_plain")
    if not far:
        for w, half in (((0.014, b + 0.0025), "z"), ((a + 0.0025, 0.014), "x")):
            block(m, (-w[0], -0.001, -w[1]), (w[0], h + 0.003, w[1]), "cloth_plain", t)
            del half
        for k in range(4):
            f = k * np.pi / 2 + 0.3
            pillow(m, (0.032 * np.cos(f), h + 0.02, 0.032 * np.sin(f)), (0.03, 0.012, 0.014), "cloth_plain", t, 0.8, turn=-np.degrees(f), nu=6, nv=3)
    m.pop()


def book(m: Fine, at: tuple[float, float, float], size: tuple[float, float, float], color: str, turn: float = 0.0) -> None:
    m.push((at[0], -at[2], at[1]), yaw=turn)
    a, h, b = size[0] / 2, size[1], size[2] / 2
    block(m, (-a + 0.004, 0.003, -b + 0.004), (a - 0.004, h - 0.003, b - 0.001), "paper", plain("#d9d0b8", "paper"))
    for y in (0, h - 0.003):
        block(m, (-a, y, -b), (a, y + 0.003, b), "paper", plain(color, "paper"))
    block(m, (-a, 0, -b), (a, h, -b + 0.003), "paper", plain(color, "paper"))
    m.pop()


def cassette(m: Fine, at: tuple[float, float, float], turn: float) -> None:
    """A tape out of its box, with somebody's label on it, no word to be read."""
    m.push((at[0], -at[2], at[1]), yaw=turn)
    block(m, (-0.05, 0, -0.032), (0.05, 0.011, 0.032), "plastic", plain("#26262a"))
    block(m, (-0.044, 0.0108, -0.008), (0.044, 0.0122, 0.027), "paper", plain("#e6dfc8", "paper"))
    block(m, (-0.044, 0.0118, 0.012), (0.044, 0.0128, 0.017), "paper", plain("#b5472f", "paper"))
    for x in (-0.02, 0.02):
        rod(m, [(x, 0.0122, 0.0), (x, 0.0135, 0.0)], 0.0055, "plastic", 4, plain("#f0f0ea"))
    m.pop()


def scraper(m: Fine, a: tuple[float, float, float], b: tuple[float, float, float]) -> None:
    """An ice scraper: a brush at one end, a blade at the other."""
    p, q = np.array(a, float), np.array(b, float)
    d = (q - p) / np.linalg.norm(q - p)
    side = np.cross(d, (0, 1, 0))
    side /= np.linalg.norm(side)
    rod(m, [p, q], 0.011, "plastic", 7, plain("#c2331f"))
    for k in np.linspace(0.02, 0.17, 7):
        o = p + d * k
        rod(m, [o, o + (0, -0.0, 0) + side * 0.045], [0.009, 0.013], "plastic", 5, plain("#d9c14a"))
    rod(m, [q - side * 0.0, q + d * 0.03], [0.011, 0.02], "plastic", 6, plain("#c2331f"))
    r = [q + d * 0.03 - side * 0.045, q + d * 0.03 + side * 0.045, q + d * 0.075 + side * 0.05, q + d * 0.075 - side * 0.05]
    for f in ((0, 1, 2, 3), (3, 2, 1, 0)):
        put(m, np.array(r), [f], "plastic", plain("#d8d8d0"), smooth=False)


def child_seat(m: Fine, x: float, y: float, z: float, far: bool) -> None:
    """A shell drawn up at its sides round a padded inside, straps with a red clasp."""
    shell, pad = plain("#b9b3a4"), plain("#5a6f94", "cloth_plain")
    # One line from the knees over the seat and up the back; across it the sides stand up as wings.
    line = np.array([(0.20, 0.10), (0.21, 0.15), (0.17, 0.175), (0.02, 0.150), (-0.09, 0.165), (-0.135, 0.25), (-0.165, 0.42), (-0.19, 0.58), (-0.20, 0.665), (-0.225, 0.675)])
    wing = np.array([0.02, 0.05, 0.085, 0.10, 0.12, 0.10, 0.12, 0.15, 0.09, 0.02])
    if far:
        line, wing = line[[0, 2, 4, 6, 9]], wing[[0, 2, 4, 6, 9]]
    path = line + (z, y)
    n = outward(path)
    for mat, tint, some in (("plastic", shell, ((-1.0, -0.6), (-1.06, 1.0), (-0.98, 1.06), (-0.88, 0.9), (-0.80, 0.10), (0.80, 0.10), (0.88, 0.9), (0.98, 1.06), (1.06, 1.0), (1.0, -0.6))), ("cloth_plain", pad, ((-0.80, -0.02), (-0.72, 0.22), (-0.5, 0.12), (0, 0.06), (0.5, 0.12), (0.72, 0.22), (0.80, -0.02)))):
        u, k = np.array(some).T
        lift = wing[:, None] * k[None] if mat == "plastic" else 0.10 * k[None] + np.zeros((len(path), 1))
        zy = path[:, None] + n[:, None] * lift[..., None]
        p = np.stack([np.broadcast_to(x + 0.205 * u, zy.shape[:2]), zy[..., 1], zy[..., 0]], -1)
        sheet(m, p if mat == "plastic" else p[1:-1], mat, tint)
    # Its foot, and its back as it is seen through the rear window.
    block(m, (x - 0.17, y - 0.005, z - 0.14), (x + 0.17, y + 0.12, z + 0.17), "plastic", shade(shell, 0.7), r=0.0 if far else 0.02)
    back = np.array([[(x + 0.205 * u, y + h, z + d - 0.012 - 0.03 * (1 - u**4)) for u in ((-1, 0, 1) if far else (-1, -0.8, -0.3, 0.3, 0.8, 1))] for d, h in ((-0.12, 0.05), (-0.155, 0.25), (-0.185, 0.42), (-0.21, 0.58), (-0.225, 0.675))])
    sheet(m, back, "plastic", shade(shell, 0.75), flip=True)
    if far:
        return
    for s in (-1, 1):
        rod(m, [(x + s * 0.065, y + 0.60, z - 0.155), (x + s * 0.055, y + 0.42, z - 0.115), (x + s * 0.035, y + 0.28, z - 0.06), (x + 0.012 * s, y + 0.225, z + 0.035)], 0.009, "cloth_plain", 4, plain("#2a2a2e", "cloth_plain"))
    block(m, (x - 0.022, y + 0.185, z + 0.03), (x + 0.022, y + 0.235, z + 0.046), "plastic", plain("#b01c1c"), r=0.004)
    # Whoever rides here never goes without it: it sits in the corner of the seat, head to one side.
    fur, o = plain("#9a7650", "wool"), np.array([x + 0.085, y + 0.185, z + 0.075])
    stuffed(m, o + (0, 0.055, 0), (0.046, 0.058, 0.042), "wool", fur, 0.95, tip=16, nu=9, nv=5)
    stuffed(m, o + (0.006, 0.140, -0.012), (0.040, 0.037, 0.036), "wool", fur, 1.0, nu=9, nv=5)
    stuffed(m, o + (0.005, 0.132, 0.022), (0.017, 0.014, 0.014), "wool", shade(fur, 1.3), 1.0, nu=6, nv=3)
    for s in (-1, 1):
        stuffed(m, o + (0.006 + s * 0.032, 0.174 - s * 0.004, -0.012), (0.015, 0.015, 0.008), "wool", fur, 1.0, nu=6, nv=3)
        stuffed(m, o + (s * 0.034, 0.018, 0.045), (0.017, 0.017, 0.040), "wool", fur, 0.9, turn=s * 14, nu=6, nv=3)
        stuffed(m, o + (s * 0.050, 0.070, 0.018), (0.014, 0.034, 0.015), "wool", fur, 0.9, tip=-25, nu=6, nv=3)


def mirror(m: Fine, c: Car, top: np.ndarray, far: bool) -> tuple[float, float, float]:
    """The one inside, on its arm from the glass. Returns the place under its arm to hang things from."""
    x, y, z = 0.0, float(top[1]) - 0.075, float(top[2]) - 0.10
    pillow(m, (x, y, z), (0.125, 0.032, 0.016), "plastic", plain("#141416"), 0.45, tip=-10, turn=6, nu=8 if far else 14, nv=3 if far else 4)
    if not far:
        rod(m, [(x, y + 0.01, z + 0.01), (x, y + 0.06, z + 0.05), (float(top[0]), float(top[1]) - 0.012, float(top[2]) - 0.02)], 0.008, "plastic", 6, plain("#141416"))
        q = [(x - 0.115, y - 0.024, z - 0.017), (x + 0.115, y - 0.024, z - 0.017), (x + 0.115, y + 0.024, z - 0.022), (x - 0.115, y + 0.024, z - 0.022)]
        put(m, np.array(q), [(3, 2, 1, 0)], "chrome", (0.3, 0.32, 0.36, 0), smooth=False)
        for s in (-1, 1):  # Sun shields, folded up.
            pillow(m, (s * 0.36, y + 0.045, z - 0.03), (0.19, 0.012, 0.075), "cloth_plain", shade(plain(c.roofing, "cloth_plain"), 0.85), 0.35, nu=10, nv=3)
    return x, y - 0.02, z + 0.012


def lever(m: Fine, c: Car, z0: float) -> None:
    """What one changes gear with: out of the tunnel, or a stalk behind the wheel."""
    dark = plain("#1a1a1c")
    if not c.stick:
        hub = np.array([c.driver, c.belt + 0.015, z0 - 0.12])
        rod(m, [hub + (-0.03, -0.01, 0.02), hub + (-0.16, 0.035, -0.02), hub + (-0.215, 0.05, -0.035)], [0.006, 0.005, 0.005], "chrome", 5, (0.42, 0.42, 0.42, 0))
        pillow(m, hub + (-0.225, 0.053, -0.037), (0.018, 0.010, 0.010), "plastic", dark, 0.9, nu=12, nv=6)
        return
    z, y = c.stick, c.floor + c.tunnel - 0.01
    stuffed(m, (0, y + 0.02, z), (0.055, 0.045, 0.075), "rubber", (0.3, 0.3, 0.3, 0), 0.7, nu=10, nv=4)
    long = 0.30 if c.bed else 0.20
    rod(m, [(0, y + 0.03, z), (0.01, y + 0.03 + long * 0.6, z - 0.03), (0.015, y + 0.03 + long, z - 0.07)], [0.009, 0.007, 0.007], "metal", 6, (0.3, 0.3, 0.3, 0))
    stuffed(m, (0.016, y + 0.05 + long, z - 0.075), (0.024, 0.028, 0.024), "plastic", dark, 0.9, nu=10, nv=6)


__all__ = ["air_tree", "block", "book", "cassette", "child_seat", "dash", "lanyard", "lever", "mirror", "pillow", "present", "ribbon", "scraper", "seat", "shade", "wheel"]
