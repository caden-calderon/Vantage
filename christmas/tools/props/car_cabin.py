"""What one sees through a car's windows: seats, dashboard, wheel, shelf, and the things its people left lying. Page axes, driver on the +x side. `far` leaves only what reads from 17 m."""

from __future__ import annotations

from typing import TYPE_CHECKING

from car_parts import block, pillow, put, ribbon, rod, sheet
from shape import Fine, np, plain

if TYPE_CHECKING:
    from cars import Car


def shade(t: tuple[float, ...], k: float) -> tuple[float, ...]:
    return (*(min(1.0, v * k) for v in t[:3]), 0.0)


def seat(m: Fine, x: float, y: float, z: float, wide: float, cloth: str, far: bool, rest: float = 0.13, bench: bool = False, high: float = 0.33, flutes: float = 0.09) -> None:
    """y: top of its cushion, z: middle of it. rest: half width of the headrest, 0 for none."""
    t = plain(cloth, "cloth_plain")
    nu, nv = (8, 3) if far else (20 if flutes else 14, 8 if bench else 6)
    if not far:
        pillow(m, (x, y - 0.08, z), (wide, 0.10, 0.27), "cloth_plain", t, 0.5, tip=-6, nu=12, nv=5)
    pillow(m, (x, y + high - 0.05, z - 0.29), (wide * (0.98 if bench or far else 0.8), high, 0.075), "cloth_plain", t, 0.4, tip=13, nu=nu, nv=nv, flutes=0 if far else flutes)
    top, back = y + 2 * high - 0.06, z - 0.29 - 0.23 * (high - 0.02)
    if not far and not bench:
        for s in (-1, 1):
            pillow(m, (x + s * wide * 0.80, y + high - 0.12, z - 0.268), (0.055, high * 0.68, 0.078), "cloth_plain", shade(t, 0.9), 0.75, tip=13, nu=8, nv=5)
    for at in ((x - wide * 0.55, x + wide * 0.55) if bench else (x,)) if rest else ():
        pillow(m, (at, top + 0.105, back - 0.035), (rest, 0.075, 0.045), "cloth_plain", t, 0.5, tip=10, nu=8 if far else 12, nv=3 if far else 5)
        if not far:
            for s in (-0.05, 0.05):
                rod(m, [(at + s, top - 0.03, back), (at + s, top + 0.06, back - 0.02)], 0.006, "chrome", 5, caps=False)


def dash(m: Fine, c: Car, far: bool) -> float:
    """Returns where its near edge is, z."""
    y, z1, w = c.belt - 0.015, c.fire, c.wide - 0.085
    z0 = z1 - c.dash
    hard, dark = plain(c.hard), plain("#17171a")
    line = [(z1 + 0.02, y - 0.03), (z0 + 0.22, y), (z0 + 0.05, y - 0.008), (z0 + 0.008, y - 0.03), (z0, y - 0.075), (z0 + 0.035, y - 0.2), (z0 + 0.05, y - 0.26), (z0 + 0.17, y - 0.42)]
    if far:
        line = [line[0], line[1], line[4], line[7]]
    xs = np.linspace(w, -w, 3 if far else 13)
    # Its top bows toward the glass in the middle.
    p = np.array([[(x, v, z + 0.03 * (x / w) ** 2 * (i > 0)) for x in xs] for i, (z, v) in enumerate(line)])
    tint = np.array([[hard if i > 3 else shade(hard, 0.62)] * len(xs) for i in range(len(line))]) if not far else hard
    sheet(m, p, "plastic", tint, flip=True)
    if far:
        return z0
    # The driver's hood over the instruments, and what is under it.
    d = c.driver
    a = np.linspace(-1, 1, 11)
    hood = np.array([[(d - 0.19 * s * k, y + (0.066 * (1 - abs(s) ** 3.2) - 0.004) * h, z0 + dz) for s in a] for k, h, dz in ((0.9, 0.02, 0.27), (1.0, 0.8, 0.17), (1.04, 1.0, 0.0), (0.98, 0.86, -0.004))])
    sheet(m, hood, "plastic", shade(hard, 0.55), flip=True)
    block(m, (d - 0.18, y - 0.075, z0 + 0.03), (d + 0.18, y + 0.045, z0 + 0.034), "plastic", dark)
    for x, r in ((0.085, 0.042), (-0.02, 0.042), (-0.10, 0.026), (0.15, 0.02)):
        t = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        put(m, np.stack([d + x + r * np.cos(t), y - 0.012 + r * np.sin(t), np.full(12, z0 + 0.027)], -1), [range(12)[::-1]], "plastic", plain("#8f948c") if r > 0.03 else plain("#6d5a48"), smooth=False)
        block(m, (d + x - 0.0015, y - 0.012, z0 + 0.0235), (d + x + 0.0015, y - 0.012 + r * 0.8, z0 + 0.026), "plastic", plain("#c05a1a"))
    # Radio, vents, heater slides, the glove box's line.
    mid = 0.02
    block(m, (mid - 0.105, y - 0.215, z0 + 0.004), (mid + 0.105, y - 0.055, z0 + 0.04), "plastic", dark)
    block(m, (mid - 0.088, y - 0.118, z0 - 0.002), (mid + 0.088, y - 0.07, z0 + 0.01), "chrome", (0.16, 0.16, 0.17, 0))
    block(m, (mid - 0.05, y - 0.105, z0 - 0.004), (mid + 0.03, y - 0.085, z0), "plastic", plain("#0c0c0e"))
    for s in (-0.075, 0.075):
        rod(m, [(mid + s, y - 0.095, z0 - 0.016), (mid + s, y - 0.095, z0 + 0.0)], 0.011, "chrome", 8)
    for i in range(3):
        block(m, (mid - 0.08, y - 0.144 - i * 0.02, z0 + 0.0), (mid + 0.08, y - 0.138 - i * 0.02, z0 + 0.006), "chrome", (0.2, 0.2, 0.2, 0))
    for x in (w - 0.09, -w + 0.09, -0.17):
        block(m, (x - 0.06, y - 0.115, z0 - 0.003), (x + 0.06, y - 0.05, z0 + 0.02), "plastic", dark)
        for i in range(4):
            block(m, (x - 0.054, y - 0.108 + i * 0.015, z0 - 0.006), (x + 0.054, y - 0.103 + i * 0.015, z0 + 0.0), "plastic", shade(hard, 0.8))
    x0, x1 = -w + 0.05, -0.2
    for a_, b_ in (((x0, y - 0.13), (x1, y - 0.126)), ((x0, y - 0.255), (x1, y - 0.251)), ((x0, y - 0.255), (x0 + 0.004, y - 0.126)), ((x1 - 0.004, y - 0.255), (x1, y - 0.126))):
        block(m, (*a_, z0 + 0.012), (*b_, z0 + 0.06), "plastic", dark)
    return z0


def wheel(m: Fine, c: Car, z0: float, far: bool) -> None:
    """The steering wheel, its column and the stalks on it."""
    x, y, z = c.driver, c.belt + 0.015, z0 - 0.17
    t = np.radians(24)
    u, v = np.array([1.0, 0, 0]), np.array([0, np.cos(t), np.sin(t)])
    n = np.cross(v, u)  # Toward the driver.
    n = n if n[2] < 0 else -n
    at, dark = np.array([x, y, z]), plain(c.rim)
    a = np.linspace(0, 2 * np.pi, 10 if far else 25)
    ring = at + 0.188 * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v)
    rod(m, ring, 0.013, "plastic", 4 if far else 7, dark, caps=False)
    if far:
        return
    hub = at - n * 0.035
    for b in c.spokes:
        b = np.radians(b)
        e = at + 0.183 * (np.cos(b) * u + np.sin(b) * v)
        rod(m, [hub, (hub + e) / 2 - n * 0.006, e], [0.018, 0.013, 0.011], "plastic", 6, dark)
    pillow(m, hub + n * 0.008, (0.075, 0.055, 0.03), "plastic", shade(dark, 1.3), 0.5, tip=24, nu=12, nv=4)
    rod(m, [hub, hub - n * 0.24], [0.038, 0.045], "plastic", 8, plain(c.hard))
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
        a = np.linspace(0, 1, 9)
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
        for i in range(3):
            block(m, (x - 0.018, y - 0.275 - i * 0.008, zf - 0.0003), (x + 0.026 - i * 0.008, y - 0.272 - i * 0.008, zf + 0.0003), "paper", plain("#4c5560", "paper"))
    m.pop()


def present(m: Fine, at: tuple[float, float, float], size: tuple[float, float, float], paper: str, band: str, turn: float = 0.0, far: bool = False) -> None:
    """at: middle of its foot. A box in paper with a band both ways and a bow."""
    a, h, b = size[0] / 2, size[1], size[2] / 2
    m.push((at[0], -at[2], at[1]), yaw=turn)
    block(m, (-a, 0, -b), (a, h, b), "paper", plain(paper, "paper"), r=0 if far else 0.004)
    t = plain(band, "cloth_plain")
    if not far:
        for w, half in (((0.014, b + 0.0025), "z"), ((a + 0.0025, 0.014), "x")):
            block(m, (-w[0], -0.001, -w[1]), (w[0], h + 0.003, w[1]), "cloth_plain", t)
            del half
        for k in range(6):
            f = k * np.pi / 3 + 0.3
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
    block(m, (-0.05, 0, -0.032), (0.05, 0.011, 0.032), "plastic", plain("#26262a"), r=0.002)
    block(m, (-0.044, 0.0108, -0.008), (0.044, 0.0122, 0.027), "paper", plain("#e6dfc8", "paper"))
    block(m, (-0.044, 0.0118, 0.012), (0.044, 0.0128, 0.017), "paper", plain("#b5472f", "paper"))
    for x in (-0.02, 0.02):
        rod(m, [(x, 0.0122, 0.0), (x, 0.0135, 0.0)], 0.0055, "plastic", 8, plain("#f0f0ea"))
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
    """A shell with a padded inside, side wings and straps with a red clasp."""
    shell, pad = plain("#b9b3a4"), plain("#5a6f94", "cloth_plain")
    pillow(m, (x, y + 0.08, z + 0.02), (0.20, 0.11, 0.21), "plastic", shell, 0.5, nu=8 if far else 14, nv=4)
    pillow(m, (x, y + 0.36, z - 0.15), (0.20, 0.31, 0.06), "plastic", shell, 0.45, tip=14, nu=8 if far else 14, nv=4)
    pillow(m, (x, y + 0.37, z - 0.115), (0.145, 0.27, 0.05), "cloth_plain", pad, 0.5, tip=14, nu=8 if far else 14, nv=5)
    if far:
        return
    for s in (-1, 1):
        pillow(m, (x + s * 0.185, y + 0.44, z - 0.10), (0.028, 0.17, 0.10), "plastic", shell, 0.55, tip=14, nu=10, nv=5)
        pillow(m, (x + s * 0.19, y + 0.17, z + 0.03), (0.028, 0.05, 0.15), "plastic", shell, 0.55, nu=10, nv=4)
        rod(m, [(x + s * 0.06, y + 0.53, z - 0.10), (x + s * 0.05, y + 0.36, z - 0.03), (x + 0.012 * s, y + 0.22, z + 0.05)], 0.010, "cloth_plain", 4, plain("#2a2a2e", "cloth_plain"))
    pillow(m, (x, y + 0.19, z + 0.03), (0.115, 0.03, 0.14), "cloth_plain", pad, 0.5, nu=12, nv=3)
    block(m, (x - 0.022, y + 0.205, z + 0.05), (x + 0.022, y + 0.25, z + 0.066), "plastic", plain("#b01c1c"), r=0.004)
    # Whoever rides here never goes without it.
    fur = plain("#9a7650", "wool")
    pillow(m, (x + 0.03, y + 0.30, z + 0.02), (0.05, 0.06, 0.045), "wool", fur, 0.9, tip=12, nu=9, nv=5)
    pillow(m, (x + 0.032, y + 0.39, z + 0.012), (0.042, 0.04, 0.038), "wool", fur, 1.0, nu=9, nv=5)
    for s in (-1, 1):
        pillow(m, (x + 0.032 + s * 0.033, y + 0.425, z + 0.01), (0.016, 0.016, 0.008), "wool", fur, 1.0, nu=6, nv=3)
        pillow(m, (x + 0.03 + s * 0.045, y + 0.25, z + 0.06), (0.018, 0.018, 0.036), "wool", fur, 0.9, nu=6, nv=3)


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


def doors(m: Fine, c: Car, body: object) -> None:
    """Armrest, winder or switches, and the lock's pin, on the inside of each door that is seen."""
    for x_side in (-1, 1):
        for z0, z1, kind in c.cards:
            p = body.flank(np.array([[(z0 + z1) / 2, c.belt - 0.17], [z0 + 0.12, c.belt + 0.01], [z1 - 0.16, c.belt - 0.12]]), 0.075) * (x_side, 1, 1)
            x, y, z = p[0]
            pillow(m, (x - x_side * 0.02, y, z), (0.045, 0.028, (z1 - z0) * 0.34), "plastic", plain(c.hard), 0.5, nu=8, nv=3)
            rod(m, [(p[1][0], p[1][1] - 0.02, p[1][2]), (p[1][0], p[1][1] + 0.045, p[1][2])], [0.004, 0.006], "plastic", 5, plain("#1a1a1c"))
            h = p[2]
            block(m, (h[0], h[1], h[2] - 0.045), (h[0] - x_side * 0.012, h[1] + 0.028, h[2] + 0.045), "chrome", (0.35, 0.35, 0.35, 0), r=0.004)
            if kind == "crank":
                k = np.array([h[0], h[1] - 0.16, h[2] - 0.12])
                i = np.array([-x_side, 0, 0])
                rod(m, [k, k + i * 0.03], 0.018, "chrome", 6)
                rod(m, [k + i * 0.03, k + i * 0.035 + (0, 0.05, 0.09)], 0.007, "chrome", 5)
                rod(m, [k + i * 0.035 + (0, 0.05, 0.09), k + i * 0.065 + (0, 0.05, 0.09)], 0.011, "plastic", 5, plain("#1a1a1c"))


def belts(m: Fine, c: Car, body: object, z: float) -> None:
    """A seat belt down each middle pillar, with its buckle hung up."""
    for s in (-1, 1):
        q = body.flank(np.array([[z, c.belt + (c.roof_y - c.belt) * 0.72], [z - 0.02, c.belt - 0.05], [z - 0.05, c.belt - 0.4]]), 0.07) * (s, 1, 1)
        d = np.array([0, 0, 0.023])
        t = plain("#3a3a3e", "cloth_plain")
        sheet(m, np.array([q - d, q + d]), "cloth_plain", t, flip=s > 0)
        sheet(m, np.array([q - d, q + d]), "cloth_plain", t, flip=s < 0)
        block(m, q[0] - (0.012, 0.02, 0.035), q[0] + (0.012, 0.03, 0.035), "plastic", plain("#26262a"), r=0.006)
        y = q[1] * 0.35 + q[0] * 0.65
        block(m, y - (0.006, 0.03, 0.022), y + (0.006, 0.03, 0.022), "chrome", (0.4, 0.4, 0.4, 0), r=0.003)


__all__ = ["air_tree", "belts", "block", "book", "cassette", "child_seat", "dash", "doors", "lanyard", "mirror", "pillow", "present", "ribbon", "scraper", "seat", "shade", "wheel"]
