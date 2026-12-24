"""Cars of about 1985 to 2001, nobody's make, after a night of snow. The middle of the car stands on the origin, nose toward -y.

A body is two outlines seen from the side (what is under the windows, what is above) given width, bent round at the ends and rounded together; windows, lamps, seams and trim are painted on
through it from the side they face.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from shape import (
    Array,
    Asset,
    Coat,
    Field,
    Fine,
    Fn,
    Sculpt,
    both,
    clay,
    every,
    grown,
    inside,
    lay,
    np,
    plain,
    rgb,
    seam,
    settled,
    snowed,
    soft,
)

Line = list[tuple[float, float]]
"""Points (z, y): z toward the nose, y up; or (x, y) for what is on the front or the back, one half of it."""


@dataclass
class Car:
    length: float
    wide: float
    """Half the width at the widest."""
    low: Line
    cabin: Line
    color: str
    axles: tuple[float, float]
    wheel: float = 0.315
    belt: float = 0.9
    roof: float = 0.0
    """Half the width at the roof; the belt's height is where the cabin starts to lean in."""
    bow: tuple[float, float] = (0.16, 0.10)
    """How far nose and tail are rounded in plan."""
    corner: float = 0.05
    soft: float = 0.07
    windows: list[Line] = field(default_factory=list)
    screen: Line = field(default_factory=list)
    """Half of the windscreen, (x, y)."""
    back: Line = field(default_factory=list)
    lamps: list[tuple[Line, str]] = field(default_factory=list)
    """On the front, half: outline and what: head, amber, grille, dark, chrome."""
    tails: list[tuple[Line, str]] = field(default_factory=list)
    seams: list[Line] = field(default_factory=list)
    bumper: tuple[float, float, str] = (0.36, 0.54, "body")
    """From, to, and chrome, grey or body."""
    trim: tuple[float, float, str] | None = None
    skirt: tuple[float, str] | None = None
    """Everything lower than this in another colour."""
    wood: Line | None = None
    vinyl: str | None = None
    chrome_edge: bool = False
    hub: str = "disc"
    bed: tuple[float, float, float] | None = None
    """A pickup's: from z, to z, floor."""
    slid: float = 0.5
    """How much of the windscreen the snow has left."""
    wiped: bool = False
    """Driven this evening: the wipers' two fans are clear, frozen slush lies round them."""
    crown: float = 0.045
    """How much bonnet and roof fall away from the middle to their sides."""
    crease: tuple[float, float] = (0.72, 0.014)
    """A pressed line along the flank: its height, and how far it stands out."""
    frost: float = 0.6
    plate: float = 0.72
    snow: float = 0.11
    seed: int = 0


def outline(points: Line, round_: float) -> Fn:
    return inside(points, (2, 1), round_)


def most(a: Array, b: Array, k: float) -> Array:
    e = np.maximum(k - np.abs(a - b), 0) / k
    return np.maximum(a, b) + e * e * k * 0.25


def bent(c: Car, x: Array, z: Array) -> Array:
    """z as if the car's ends were cut off straight."""
    half = c.length / 2
    t = np.clip(np.abs(z) / half, 0, 1.2)
    return z + np.sign(z) * np.where(z > 0, c.bow[0], c.bow[1]) * (np.abs(x) / c.wide) ** 2.4 * t**2


def width(c: Car, y: Array, z: Array) -> Array:
    """Half the width at a height."""
    tuck = 0.045 * np.clip((0.45 - y) / 0.25, 0, 1) ** 1.5 + 0.022 * np.clip((y - 0.62) / 0.3, 0, 1) ** 2
    top = max(p[1] for p in c.cabin)
    lean = np.clip((y - c.belt) / (top - c.belt), 0, 1.1)
    ends = 0.035 * np.clip(np.abs(z) / (c.length / 2), 0, 1) ** 4
    at, out = c.crease
    tuck = tuck + out - out * np.clip(1 - np.where(y > at, (y - at) / 0.14, (at - y) / 0.34), 0, 1) ** 1.3
    return c.wide - tuck - ends - (c.wide - 0.022 - c.roof) * (0.75 * lean + 0.25 * lean**2)


def sculpt(c: Car, h: float = 0.0175) -> Field:
    half, top = c.length / 2, max(p[1] for p in c.cabin)
    s = Sculpt((-c.wide - 0.09, 0.1, -half - 0.1), (c.wide + 0.09, top + 0.08, half + 0.1), h)
    ax = s.axes()
    x, y, z = (np.broadcast_to(v, s.shape) for v in ax)
    zz = bent(c, x, z)

    def side(line: Line, round_: float) -> Array:
        # On a table of (y, z), read off at the bent z: an outline is dear to work out for every cell.
        fn = outline(line, round_)
        tz, ty = np.arange(-half - 0.4, half + 0.4, h), s.axes()[1].ravel()
        t = np.stack([fn(np.stack([np.zeros_like(tz), np.full_like(tz, v), tz], -1)) for v in ty])
        g, e = np.clip((zz - tz[0]) / h, 0, len(tz) - 1.001), np.clip((yy - ty[0]) / h, 0, len(ty) - 1.001)
        i, j = g.astype(int), e.astype(int)
        u, w = g - i, e - j
        return (t[j, i] * (1 - u) + t[j, i + 1] * u) * (1 - w) + (t[j + 1, i] * (1 - u) + t[j + 1, i + 1] * u) * w
    # Sheet metal is never flat: bonnet, roof and boot are highest along the middle.
    yy = y + c.crown * (np.abs(x) / c.wide) ** 2.2 * np.clip((y - 0.62) / 0.2, 0, 1)
    w = width(c, y, z)
    low, cab = most(side(c.low, c.corner), np.abs(x) - w, c.soft), most(side(c.cabin, c.corner * 1.3), np.abs(x) - w, c.soft * 1.3)
    k = 0.03
    e = np.maximum(k - np.abs(low - cab), 0) / k
    f = np.minimum(low, cab) - e * e * k * 0.25
    # Bumpers stand proud.
    a, b, kind = c.bumper
    out = 0.055 if kind != "body" else 0.02
    ends = np.abs(zz) - (half - 0.02) - out
    bar = most(most(np.abs(y - (a + b) / 2) - (b - a) / 2, np.abs(x) - w - 0.018, 0.04), ends, 0.05)
    f = np.minimum(f, np.maximum(bar, half - 0.24 - np.abs(zz)))
    if c.trim:
        f = np.where((np.abs(y - (c.trim[0] + c.trim[1]) / 2) < (c.trim[1] - c.trim[0]) / 2) & (np.abs(x) > c.wide * 0.8), f - 0.012, f)
    # Windows lie a finger's breadth deep.
    for line in c.windows:
        f = f + 0.012 * np.clip(-side(line, 0.03) / 0.02, 0, 1) * (np.abs(x) > 0.45) * (y > c.belt - 0.06)
    # Lamps and grille sit back from the metal round them.
    front, rear = np.full(x.shape[:2], 1.0, np.float32), np.full(x.shape[:2], 1.0, np.float32)
    flat = np.stack([np.abs(x[:, :, 0]).ravel(), y[:, :, 0].ravel()], -1)
    for into, many in ((front, c.lamps), (rear, c.tails)):
        for line, what in many:
            if what not in ("chrome", "white"):
                into[:] = np.minimum(into, (inside(line, (0, 1))(flat) + (0.004 if what == "dark" else 0.012)).reshape(into.shape))
    for sign, own in ((1, front), (-1, rear)):
        f = f + 0.02 * np.clip(-own / 0.014, 0, 1)[:, :, None] * (sign * z > half - 0.35)
    if c.bed:
        z0, z1, floor = c.bed
        f = np.maximum(f, -np.maximum(np.maximum(np.abs(x) - c.wide + 0.09, np.maximum(z0 - z, z - z1)), floor - y))
    s.f = f.astype(np.float32)
    for az in c.axles:
        r = c.wheel * 1.17
        for sx in (-1, 1):
            # A little lip round the arch, then the hollow.
            s.shape_at(lambda x, y, z, r=r: np.maximum(np.maximum(np.abs(np.sqrt(y * y + z * z) - r) - 0.022, np.abs(x) - 0.03), c.low[0][1] - c.wheel + 0.03 - y), (sx * (c.wide - 0.034), c.wheel, az), (0.05, r + 0.05, r + 0.05), k=0.025)
            s.shape_at(lambda x, y, z, r=r: np.maximum(np.sqrt(y * y + z * z) - r, np.abs(x) - 0.2), (sx * (c.wide - 0.1), c.wheel, az), (0.24, r + 0.03, r + 0.03), k=0.012, mode="carve")
    return s.field()


def coats(c: Car) -> list[Coat]:
    out: list[Coat] = []
    body = rgb(c.color, "car")
    half = c.length / 2
    top = max(p[1] for p in c.cabin)

    def flank(line: Line, round_: float = 0.03, off: float = 0.42) -> Fn:
        own = outline(line, round_)
        return lambda p: np.maximum(own(np.stack([p[:, 0], p[:, 1], bent(c, p[:, 0], p[:, 2])], -1)), off - np.abs(p[:, 0]))

    def end(line: Line, sign: int, reach: float, round_: float = 0.0) -> Fn:
        own = inside(line, (0, 1), round_)
        return lambda p: np.maximum(own(np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], -1)), half - reach - sign * bent(c, p[:, 0], p[:, 2]))

    def glass(line: Line, sign: int) -> Fn:
        """Windscreen or rear window: what of the cabin looks forward or back."""
        own, mid = inside(line, (0, 1), 0.05), sum(p[0] for p in c.cabin) / len(c.cabin)
        # Behind the line of the pillar it is the side already.
        slope = sorted((p for p in c.cabin if (p[0] - mid) * sign > 0), key=lambda p: p[1])
        a, b = slope[0], max(slope, key=lambda p: (p[1] > top - 0.13, p[0] * sign))
        at = lambda y: a[0] + (y - a[1]) / (b[1] - a[1]) * (b[0] - a[0])
        return lambda p: np.maximum(own(np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], -1)), sign * (at(p[:, 1]) - bent(c, p[:, 0], p[:, 2])) - 0.16)

    if c.skirt:
        out.append(Coat(lambda p, y=c.skirt[0]: p[:, 1] - y, "car", rgb(c.skirt[1], "car"), 0.05, tag="body"))
    if c.vinyl:
        out.append(Coat(lambda p: np.maximum(c.belt + 0.03 - p[:, 1], p[:, 2] - 0.75), "cloth_plain", rgb(c.vinyl, "cloth_plain"), 0.05))
    if c.wood:
        out.append(Coat(flank(c.wood, 0.04, c.wide * 0.8), "trim", rgb("#cdb583", "trim"), 0.05))
        out.append(Coat(grown(flank(c.wood, 0.04, c.wide * 0.8), 0.026), "walnut", (0.95, 0.74, 0.56), 0.05, tag="wood"))
    # What is underneath.
    out.append(Coat(lambda p: p[:, 1] - 0.235, "rubber", (0.4, 0.4, 0.4), 0.08))
    for az in c.axles:
        out.append(Coat(lambda p, az=az: np.maximum(np.hypot(p[:, 1] - c.wheel, p[:, 2] - az) - c.wheel * 1.155, 0.3 - np.abs(p[:, 0])), "rubber", (0.35, 0.35, 0.35), 0.05))
    if c.trim:
        t0, t1, color = c.trim
        strip = every(lambda p: np.abs(p[:, 1] - (t0 + t1) / 2) - (t1 - t0) / 2, lambda p: c.wide * 0.8 - np.abs(p[:, 0]))
        for az in c.axles:
            strip = every(strip, lambda p, az=az: c.wheel * 1.2 - np.hypot(p[:, 1] - c.wheel, p[:, 2] - az))
        out.append(Coat(strip, "chrome" if color == "chrome" else "plastic", (0.5, 0.5, 0.5) if color == "chrome" else rgb(color), 0.05, tag="chrome" if color == "chrome" else "low"))
    a, b, kind = c.bumper
    if kind != "body":
        bar = every(lambda p: np.abs(p[:, 1] - (a + b) / 2) - (b - a) / 2 - 0.012, lambda p: half - 0.2 - np.abs(bent(c, p[:, 0], p[:, 2])))
        out.append(Coat(bar, "chrome" if kind == "chrome" else "plastic", (0.45, 0.45, 0.45) if kind == "chrome" else rgb("#4a4b4e"), 0.05, tag="chrome" if kind == "chrome" else "low"))
        if kind == "chrome":
            out.append(Coat(every(bar, lambda p: np.abs(p[:, 1] - (a + b) / 2) - 0.022), "rubber", (0.5, 0.5, 0.5), 0.05, False))
    edge = ("chrome", (0.45, 0.45, 0.45)) if c.chrome_edge else ("rubber", (0.5, 0.5, 0.5))
    side, fore, aft = [flank(w) for w in c.windows], glass(c.screen, 1), glass(c.back, -1)
    glasses = [*side, fore, aft]
    pane = lambda p: np.min([g(p) for g in glasses], 0)
    out.append(Coat(grown(pane, 0.016), *edge, 0.06, False, tag="chrome" if c.chrome_edge else "rim"))
    # No glass here lets light through, so what is behind it is painted on it: the far windows with the snow behind them, seats and headrests dark against that, and frost, thick at the
    # edges and thin toward the middle. It wears car paint, as glossy as `glass_dark`, but that one is too black for any tint to show.
    out.append(Coat(pane, "car", DIM, 0.06, tag="pane"))
    inner = lambda p: pane(p) + 0.045 + 0.02 * creep(p)
    ways = [lambda p, w=w: np.maximum(flank([(z, min(max(y, low(w) + 0.13), high(w) - 0.045)) for z, y in w], 0.02)(p) + 0.03, inner(p)) for w in c.windows]
    out += [Coat(fn, "car", FAR_SIDE, 0.05, False, tag="pane") for fn in ways]
    for own, line in ((fore, c.screen), (aft, c.back)):
        floor, tall = low(line), high(line) - low(line)
        out.append(Coat(lambda p, own=own, floor=floor, tall=tall: np.max([own(p) + 0.06, floor + 0.3 * tall - p[:, 1], inner(p)], 0), "car", FAR_SIDE, 0.05, False, tag="pane"))
    out += [Coat(every(inner, fn), "car", SEAT, 0.035, False, tag="pane") for fn in within(c)]
    if c.wiped:
        out.append(Coat(every(fore, fans(c)), "car", CLEAR, 0.04, tag="wiped"))
    look = {"head": ("chrome", (0.62, 0.62, 0.6)), "amber": ("plastic", rgb("#c8641a")), "red": ("plastic", rgb("#a01616")), "white": ("plastic", rgb("#c9c6bf")), "grille": ("chrome", (0.3, 0.3, 0.3)),
            "dark": ("rubber", (0.35, 0.35, 0.35)), "chrome": ("chrome", (0.48, 0.48, 0.48)), "body": ("car", body)}
    for sign, many in ((1, c.lamps), (-1, c.tails)):
        for line, what in many:
            flat = what in ("grille", "dark", "chrome")
            own = end(line, sign, 0.24 + 0.4 * c.bow[0 if sign > 0 else 1] * (max(q[0] for q in line) < 0.99))
            if what in ("head", "amber", "red"):
                # A dark gap round every lens.
                out.append(Coat(grown(own, 0.0045), "rubber", (0.55, 0.55, 0.55), 0.06, False))
            if what == "head":
                out.append(Coat(own, *look[what], 0.05, tag="lens"))
                own = grown(own, -0.022)  # The dish behind the glass.
            out.append(Coat(own, *look[what], 0.05, not flat or what == "dark", tag="dish" if what == "head" else "lens" if what in ("head", "amber", "red", "white") else "chrome" if what == "chrome" else ""))
    for line in c.seams:
        out.append(seam(line, 0.0042, (2, 1), lambda p: 0.5 - np.abs(p[:, 0]), "rubber", (0.35, 0.35, 0.35)))
    return out


def within(c: Car) -> list[Fn]:
    """What stands behind the glass, as shapes on it, darker than the rest: front seats with their headrests, the bench behind, the steering wheel."""
    out: list[Fn] = []

    def aside(line: Line, round_: float) -> Fn:
        own = outline(line, round_)
        return lambda p: np.maximum(own(np.stack([p[:, 0], p[:, 1], bent(c, p[:, 0], p[:, 2])], -1)), 0.42 - np.abs(p[:, 0]))
    for i, w in enumerate(c.windows):
        back, front, low, tall = min(q[0] for q in w), max(q[0] for q in w), min(q[1] for q in w), max(q[1] for q in w) - min(q[1] for q in w)
        s = back + (0.05 if i == 0 else 0.10)
        t = low + tall * (0.46 if i == 0 else 0.34)
        out.append(aside([(s + 0.27, low - 0.08), (s + 0.17, t), (s + 0.02, t), (s + 0.03, low - 0.08)], 0.025))
        out.append(aside([(s + 0.15, t + 0.02), (s + 0.13, t + 0.03 + tall * 0.27), (s + 0.04, t + 0.03 + tall * 0.27), (s + 0.04, t + 0.02)], 0.02))
        if i == 0:
            z = front - (front - back) * 0.38
            out.append(aside([(z + 0.10, low - 0.05), (z + 0.045, low + tall * 0.40), (z + 0.02, low + tall * 0.40), (z + 0.055, low - 0.05)], 0.01))
    # Through the windscreen and the rear window, on both sides of the middle.
    for sign, line in ((1, c.screen), (-1, c.back)):
        low, tall = min(q[1] for q in line), max(q[1] for q in line) - min(q[1] for q in line)
        for x0, x1, h0, h1 in ((0.18, 0.56, -0.1, 0.36), (0.27, 0.47, 0.42, 0.70)):
            own = inside([(x0, low + tall * h0), (x1, low + tall * h0), (x1 - 0.03, low + tall * h1), (x0 + 0.03, low + tall * h1)], (0, 1), 0.02)
            # Not on the side windows, which look the other way.
            out.append(lambda p, own=own, sign=sign, line=line: np.maximum(own(np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], -1)), (0.02 - sign * (p[:, 2] - (c.windows[0][0][0] if sign > 0 else c.windows[-1][-1][0] - 0.05)))))
    return out


DIM, FAR_SIDE, SEAT, CLEAR = (0.045, 0.05, 0.06), (0.17, 0.2, 0.25), (0.02, 0.022, 0.026), (0.085, 0.095, 0.115)
"""Behind glass: the dark inside, the windows across with the night behind them, seats; and glass a wiper has been over."""
FROST = np.array((0.66, 0.71, 0.78))


def low(line: Line) -> float:
    return min(q[1] for q in line)


def high(line: Line) -> float:
    return max(q[1] for q in line)


def creep(p: Array) -> Array:
    """The way frost grows: uneven at two sizes, -1 to 1."""
    a, b = p[:, 2] + 0.6 * p[:, 0], p[:, 1]
    return 0.6 * np.sin(a * 9.1 + 2.1 * np.sin(b * 7.3)) * np.cos(b * 8.7 + a * 2.2) + 0.4 * np.sin(a * 23.7 + b * 17.0)


def fans(c: Car) -> Fn:
    """Where the two wipers have been: at rest they point to the passenger's side, and sweep up from there to a little past upright."""
    foot, top = low(c.screen) - 0.02, max(p[1] for p in c.cabin)
    # The glass leans: a length on it is this much of its height.
    f, h = (max((p for p in c.cabin if test(p)), key=lambda p: p[0]) for test in (lambda p: p[1] < c.belt + 0.1, lambda p: p[1] > top - 0.13))
    slope = float(np.hypot(1, (f[0] - h[0]) / (h[1] - f[1])))
    long = min(0.68, 0.88 * slope * (high(c.screen) - foot))
    a, b = np.radians((5, 116))

    def fn(p: Array) -> Array:
        out = []
        for x in (0.53, -0.1):
            u, v = x - p[:, 0], (p[:, 1] - foot) * slope
            r = np.hypot(u, v)
            out.append(np.max([r - long, 0.1 - r, u * np.sin(a) - v * np.cos(a), v * np.cos(b) - u * np.sin(b)], 0))
        return np.min(out, 0)
    return fn


def wash(c: Car) -> Callable[[Array, Array, Array, list[str]], Array]:
    """What runs from one tone into another. The page gives paint and chrome only a faint mirror, so the big shapes a car shows at night are painted on by which way each spot looks:
    down and out it shows the snow, level the black line of the far side, up the sky. Then salt from the road, thick low down, and frost on the glass."""
    side, fore, aft = [outline(w, 0.03) for w in c.windows], inside(c.screen, (0, 1), 0.05), inside(c.back, (0, 1), 0.05)
    mid = sum(p[0] for p in c.cabin) / len(c.cabin)
    salt = np.array(rgb("#62605b", "car"))

    def fn(p: Array, n: Array, tint: Array, tags: list[str]) -> Array:
        tag, up = np.array(tags), n[:, 1]
        out = tint.copy()

        def step(a: float, b: float, x: Array) -> Array:
            t = np.clip((x - a) / (b - a), 0, 1)
            return t * t * (3 - 2 * t)
        world = 0.42 + 1.0 * step(0.02, -0.16, up) + 0.62 * step(0.05, 0.42, up)
        body = np.isin(tag, ("", "body"))
        out[body] *= (0.25 + 0.75 * world)[body, None] * 1.05
        out[tag == "wood"] *= (0.62 + 0.38 * world)[tag == "wood", None]
        bright = 0.16 + 0.95 * step(0.0, -0.3, up) + 0.75 * step(0.18, 0.75, up)
        out[tag == "chrome"] *= bright[tag == "chrome", None]
        # Spray: up to the sills, and higher behind each wheel.
        high_ = 0.36 + sum(0.3 * np.exp(-(((p[:, 2] - az + c.wheel * 1.35) / 0.3) ** 2)) for az in c.axles) + 0.05 * creep(p)
        much = 0.62 * np.clip((high_ - p[:, 1]) / 0.26, 0, 1)
        dusty = body | np.isin(tag, ("wood", "low"))
        out[dusty] = out[dusty] * (1 - much[dusty, None]) + salt * much[dusty, None]
        # A lens is brightest where its dish turns the snow up to the eye, along the top, and dark at the sides.
        lens = np.flatnonzero(tag == "lens")
        for many in (c.lamps, c.tails):
            for line, _ in many:
                x0, x1, y0, y1 = min(q[0] for q in line), max(q[0] for q in line), low(line), high(line)
                own = lens[(np.abs(p[lens, 0]) > x0 - 0.01) & (np.abs(p[lens, 0]) < x1 + 0.01) & (p[lens, 1] > y0 - 0.01) & (p[lens, 1] < y1 + 0.01) & ((p[lens, 2] > 0) == (many is c.lamps))]
                if len(own):
                    out[own] = tint[own] * (0.42 + 0.68 * np.clip((p[own, 1] - y0) / (y1 - y0), 0, 1) ** 1.6)[:, None]
        dish = tag == "dish"
        out[dish] = tint[dish] * (0.2 + 0.75 * np.clip((p[dish, 1:2] - min((low(q) for q, w in c.lamps if w == "head"), default=0)) / 0.16, 0, 1) ** 1.3)
        glass = np.flatnonzero(tag == "pane")
        q = p[glass]
        flat = np.stack([q[:, 0], q[:, 1], bent(c, q[:, 0], q[:, 2])], -1)
        a = np.stack([np.abs(q[:, 0]), q[:, 1], q[:, 2]], -1)
        aside = np.abs(n[glass, 0]) > 0.62
        d = np.where(aside, np.min([g(flat) for g in side], 0), np.where(q[:, 2] > mid, fore(a), aft(a)))
        ground = min(low(w) for w in c.windows)
        thick = (0.55 + 0.45 * np.clip(1 - (q[:, 1] - ground) / 0.35, 0, 1)) * (0.8 + 0.35 * creep(q))
        white = c.frost * (step(-0.085, 0.0, d) * 0.9 * thick + 0.10 * thick)
        if c.wiped:
            white = np.where(~aside & (q[:, 2] > mid), 0.6 + 0.18 * creep(q), white)
        white = np.clip(white, 0, 0.92)[:, None]
        # Higher up the glass leans back and takes the sky.
        out[glass] = (tint[glass] + 0.045 * np.clip((q[:, 1:2] - ground) / 0.4, 0, 1)) * (1 - white) + FROST * white
        return out
    return fn


def slumped(m: Fine, c: Car, f: Field, far: bool, rng: np.random.Generator) -> None:
    """Snow that slid down each side window and stayed in its lower corners."""
    xs = np.arange(c.wide + 0.08, 0.4, -0.005)
    for w in c.windows:
        back, front, low = min(q[0] for q in w), max(q[0] for q in w), min(q[1] for q in w)
        tall = max(q[1] for q in w) - low
        for side in (-1, 1):
            for z0, way in ((back, 1), (front, -1)):
                long, high = min(rng.uniform(0.18, 0.42), 0.5 * (front - back)), tall * rng.uniform(0.18, 0.42)
                if way < 0:  # The front pillar leans: less room there.
                    high *= 0.6

                def lump(u: Array, v: Array, z0: float = z0, way: int = way, long: float = long, high: float = high, side: int = side, low: float = low) -> Array:
                    zw = z0 + way * (0.012 + u * long)
                    top = high * (1 - u) ** 1.7 + 0.012
                    y = low + 0.004 + v * top
                    if way < 0:
                        zw = zw - v * top * 0.95 * (1 - u)
                    out = []
                    for z_, y_ in zip(zw, y):
                        hit = f.at(np.stack([side * xs, np.full_like(xs, y_), np.full_like(xs, z_)], -1)) < 0
                        out.append(xs[np.argmax(hit)])
                    thick = 0.03 * (1 - v) ** 0.6 * (1 - u) ** 0.4 + 0.004 - 0.012 * (v > 0.99) - 0.012 * (u > 0.99)
                    return np.stack([side * (np.array(out) + thick), -zw, y], -1)
                # Outward: along the car, then up, seen from the side it is on.
                turn = side * way > 0
                m.grid((lambda u, v, g=lump: g(1 - u, v)) if turn else lump, 3 if far else 7, 1 if far else 4, "snow")


def wheel(m: Fine, c: Car, x: float, z: float, far: bool) -> None:
    """Tyre, rim and cover, turned round x. It stands on the bare origin: the page heaps its own snow against it."""
    r, w = c.wheel, 0.19
    side = 1 if x > 0 else -1
    # Turned so that its own z points outward along the axle.
    m.push((x, -z, r - 0.012), roll=90 * side)
    n = 12 if far else 20
    black, rim = plain("#1c1c1e", "rubber"), (0.27, 0.27, 0.28, 0.0)
    wall = (0.75, 0.75, 0.76, 0.0)  # Sidewalls are grey with salt.
    if far:
        m.lathe([(r * 0.6, w / 2 - 0.012), (r * 0.93, w / 2), (r, w * 0.25), (r, -w * 0.4)][::-1], "rubber", n, tint=black)
        m.lathe([(r * 0.62, w / 2 - 0.012), (0.0, w / 2 - 0.005)], "metal", n, tint=rim)
    else:
        m.lathe([(r * 0.985, -w / 2), (r, -w * 0.38), (r, w * 0.36), (r * 0.975, w * 0.47), (r * 0.85, w * 0.52), (r * 0.68, w * 0.49), (r * 0.63, w * 0.42)], "rubber", n, tint=wall)
        if c.hub == "wire":
            m.lathe([(r * 0.795, w * 0.52), (r * 0.775, w * 0.524)], "plastic", n, tint=plain("#8d8a80"))
        if c.hub == "disc":
            m.lathe([(r * 0.64, w * 0.40), (r * 0.62, w * 0.47), (r * 0.54, w * 0.45), (r * 0.5, w * 0.36), (r * 0.3, w * 0.42), (r * 0.24, w * 0.5), (0, w * 0.53)], "metal", n, tint=rim)
            for i in range(12):
                m.push(yaw=i * 30)
                m.box((r * 0.33, -0.011, w * 0.33), (r * 0.49, 0.011, w * 0.425), "rubber", plain("#161617", "rubber"), skip="b")
                m.pop()
        elif c.hub == "wire":
            m.lathe([(r * 0.64, w * 0.40), (r * 0.62, w * 0.48), (r * 0.55, w * 0.47), (r * 0.52, w * 0.3), (r * 0.22, w * 0.38), (r * 0.2, w * 0.52), (0, w * 0.55)], "chrome", n, tint=(0.2, 0.2, 0.21, 0))
            for i in range(14):
                t = i * np.pi / 7
                for d in (-0.12, 0.12):
                    m.tube([(r * 0.2 * np.cos(t), r * 0.2 * np.sin(t), w * 0.46), (r * 0.55 * np.cos(t + d), r * 0.55 * np.sin(t + d), w * 0.45)], 0.0035, "chrome", 3, caps=False)
        else:  # cast spokes
            m.lathe([(r * 0.64, w * 0.40), (r * 0.62, w * 0.48), (r * 0.56, w * 0.47), (r * 0.53, w * 0.18), (0, w * 0.18)], "metal", n, tint=(0.09, 0.09, 0.09, 0))
            for i in range(5):
                m.push(yaw=i * 72 + 18)
                m.bevel_box((0.0, -0.032, w * 0.24), (r * 0.57, 0.032, w * 0.46), 0.014, "metal", (0.36, 0.36, 0.37, 0))
                m.pop()
            m.lathe([(r * 0.2, w * 0.4), (r * 0.18, w * 0.49), (0, w * 0.5)], "metal", 10, tint=(0.36, 0.36, 0.37, 0))
    if not far:
        # A crescent of snow lies in the lower rim.
        t0 = -side * np.pi / 2

        def crescent(u: Array, v: Array) -> Array:
            t = t0 + (u - 0.5) * 2.1
            deep = 0.24 * r * np.sqrt(np.clip(1 - (2 * u - 1) ** 2, 0, 1)) + 0.002
            q = r * 0.655 - v * deep
            return np.stack([q * np.cos(t), q * np.sin(t), w * (0.545 - 0.19 * v**1.6)], -1)
        # The wheel's own x points down or up, whichever side it is on.
        m.grid(lambda u, v: crescent(u, v)[:, [1, 0, 2]] * (-1, 1, 1) if side else crescent(u, v), 8, 2, "snow")
    m.pop()


def wells(m: Fine, c: Car, x: float, z: float, far: bool, rng: np.random.Generator) -> None:
    """Slush frozen up into the arch, and the snow the tyre stands in: pushed up round it, highest in front and behind."""
    side = 1 if x > 0 else -1
    if not far:
        t = np.linspace(np.radians(12), np.radians(168), 13)
        r = c.wheel * 1.155
        thick = 0.022 + 0.02 * rng.uniform(0, 1, len(t)) + 0.03 * np.exp(-(((t - np.radians(158)) / 0.5) ** 2))
        thick = thick * np.clip(1.15 + 1.3 * np.sin(t * 3.1 + rng.uniform(0, 6)), 0.12, 1.25)
        x0, x1 = side * (c.wide - 0.27), side * (c.wide - 0.1)
        rows = []
        for u, deep in ((0.0, 0.0), (0.45, 1.0), (0.85, 0.9), (1.0, 0.1)):
            q = r - thick * deep
            rows.append(np.stack([np.full(len(t), x0 + (x1 - x0) * u) - side * 0.012 * rng.uniform(0, 1, len(t)) * (u > 0.8), -(z + q * np.cos(t)), c.wheel - 0.0 + q * np.sin(t)], -1))
        k = len(t)
        faces = [(i * k + j, i * k + j + 1, (i + 1) * k + j + 1, (i + 1) * k + j)[:: -side] for i in range(3) for j in range(k - 1)]
        m.add(np.vstack(rows), faces, "snow", (0.25, 0.25, 0.5, 0.0), smooth=True)
    n, rings = (8, (0.0, 1.0)) if far else (18, (0.0, 0.3, 0.62, 1.0))
    a = np.arange(n + 1) / n * 2 * np.pi
    wob = 1 + 0.16 * np.sin(2 * a + rng.uniform(0, 6)) + 0.1 * np.sin(5 * a + rng.uniform(0, 6))
    rows = []
    for u in rings:
        # From against the rubber out to under the snow.
        ry, rx = 0.16 + 0.40 * u * wob, 0.075 + 0.32 * u * wob
        up = 0.062 + 0.05 * np.sin(a) ** 2
        rows.append(np.stack([x + rx * np.cos(a), -z + ry * np.sin(a), 0.018 + up * (1 - u) ** 1.7 + 0.012 * np.sin(4 * a + u * 5) * (u * (1 - u) * 4)], -1))
    k = n + 1
    m.add(np.vstack(rows), [(i * k + j, (i + 1) * k + j, (i + 1) * k + j + 1, i * k + j + 1) for i in range(len(rings) - 1) for j in range(n)], "snow", (0.41, 0.41, 0.5, 0.0), smooth=True)


def snowcap(m: Fine, lo: tuple[float, float, float], hi: tuple[float, float, float], thick: float) -> None:
    (a, b, _), (d, e, z) = lo, hi
    m.snow([(a, b, z), (d, b, z), (d, e, z), (a, e, z)], thick, 0.008, 0.08, 0.003)


def finish(a: Asset, c: Car, f: Field, extra: Callable[[Fine, bool], None] | None = None) -> Asset:
    rng = np.random.default_rng(c.seed)
    top = max(p[1] for p in c.cabin)
    mid = sum(p[0] for p in c.cabin) / len(c.cabin)
    front = sorted((p for p in c.cabin if p[0] > mid), key=lambda p: p[1])
    foot, head = front[0], max(front, key=lambda p: (p[1] > top - 0.13, p[0]))
    ph = rng.uniform(0, 6.28, 6)

    clear = fans(c)

    def keep(x: Array, z: Array, y: Array) -> Array:
        """One load from the roof's edge to the bumper's, thin where it slid off the upper windscreen, a little more on the driver's side, and thick again where it came to rest on the cowl."""
        t = (bent(c, x, z) - head[0]) / max(foot[0] - head[0], 0.1)
        on_glass = (t > 0.03) & (t < 0.97) & (np.abs(x) < c.wide * 0.9) & (z > mid)
        line = c.slid * (1 + 0.16 * np.sin(x * 2.6 + ph[0]) + 0.07 * np.sin(x * 7.1 + ph[1])) + 0.1 * x * np.sin(ph[2])
        q = np.stack([x.ravel(), y.ravel(), z.ravel()], -1)
        rear = min((p for p in c.cabin if p[1] < c.belt + 0.08), key=lambda p: p[0])[0]
        back = ~on_glass & (z < mid) & (y < top - 0.09) & (y > c.belt + 0.07) & (bent(c, x, z) > rear) & (np.sin(x * 3 + ph[3]) + 0.4 * np.sin(x * 9 + ph[4]) + (y - c.belt) * 4 > 0.7)
        if c.wiped:
            # Slush pushed aside and heaped along the foot of the glass; higher up only frost is left, and that is paint.
            fan = clear(q).reshape(x.shape)
            glassy = np.where((fan < 0.012) | (t < 0.80 + 0.05 * np.sin(x * 9 + ph[5])), 0.0, 0.62 + 0.2 * np.clip((t - 0.84) * 6, 0, 1))
        else:
            glassy = np.where(t < line, 0.0, 0.45 + 0.65 * np.clip((t - line) / 0.45, 0, 1))
        lee = 0.35 * np.exp(-(((t - 1.05) / 0.22) ** 2)) * (z > mid)
        return np.where(back, 0.0, np.where(on_glass, glassy, np.clip((0.78 if c.wiped and z.max() > 0 else 0.86) + lee, 0, 1)))
    # Only on top: bumpers and trim get their own.
    white = settled(f, c.snow, h=0.022, round_=0.12, lip=0.014, steep=1.2, keep=keep, bumps=0.1, size=0.62, seed=c.seed, least=0.06, ragged=0.03)
    paint = coats(c)

    def draw(m: Fine, far: bool) -> None:
        lay(m, f, 1250 if far else 7750, "car", rgb(c.color, "car"), paint, far=far, longest=0.42, wash=wash(c))
        slumped(m, c, f, far, np.random.default_rng(c.seed + 2))
        snowed(m, f, 560 if far else 2500, white, far)
        rng = np.random.default_rng(c.seed + 5)
        for z in c.axles:
            for x in (-1, 1):
                wheel(m, c, x * (c.wide - 0.125), z, far)
                wells(m, c, x * (c.wide - 0.125), z, far, rng)
        # Mirrors
        mz = foot[0] - 0.42
        my = c.belt + 0.075
        for s in (-1, 1):
            x0, x1 = sorted((s * (c.wide - 0.05), s * (c.wide + 0.13)))
            lo, hi = (x0, -mz - 0.04, my), (x1, -mz + 0.05, my + 0.115)
            m.bevel_box(lo, hi, 0.03, "car", plain(c.color, "car")) if not far else m.box(lo, hi, "car", plain(c.color, "car"))
            if not far:
                m.box((x0 + 0.03, hi[1], my + 0.02), (x1 - 0.015, hi[1] + 0.002, my + 0.1), "chrome", (0.3, 0.3, 0.3, 0))
                snowcap(m, lo, (x1, hi[1], hi[2] - 0.004), 0.06)
        if not far:
            wipers(m, c, f)
            plate(m, c, f)
        if extra:
            extra(m, far)
    both(a, draw)
    half = c.length / 2
    a.solid_poly([(-c.wide, -half + 0.12), (-c.wide + 0.2, -half), (c.wide - 0.2, -half), (c.wide, -half + 0.12), (c.wide, half), (-c.wide, half)], top)
    return a


def outside(f: Field, x: float, y: float, sign: int, reach: float) -> float:
    """Where the car begins, seen from in front (1) or behind (-1) at this place."""
    zs = np.arange(reach, 0, -0.004)
    hit = f.at(np.stack([np.full_like(zs, x), np.full_like(zs, y), sign * zs], -1)) < 0
    return float(sign * zs[np.argmax(hit)])


def wipers(m: Fine, c: Car, f: Field) -> None:
    """Two arms and blades at rest across the foot of the glass; under a full load only what sticks out of it shows."""
    foot = low(c.screen)
    for x, long in ((0.42, 0.5), (-0.16, 0.5)):
        p = []
        for u in np.linspace(0, 1, 5):
            at, y = x - u * long, foot + 0.015 + 0.05 * u
            p.append((at, -outside(f, at, y, 1, c.length / 2) - 0.014, y + 0.006))
        m.tube(p, [0.009, 0.007, 0.006, 0.006, 0.005], "rubber", 4, (0.4, 0.4, 0.4, 0))


def plate(m: Fine, c: Car, f: Field) -> None:
    """A licence plate behind, blank under its film of salt, in a dark frame."""
    y = c.plate
    z = min(outside(f, x, v, -1, c.length / 2 + 0.1) for x in (0, 0.14) for v in (y - 0.07, y + 0.07))
    m.bevel_box((-0.165, -z - 0.004, y - 0.085), (0.165, -z + 0.012, y + 0.085), 0.006, "rubber", (0.5, 0.5, 0.5, 0))
    m.box((-0.15, -z + 0.010, y - 0.072), (0.15, -z + 0.0135, y + 0.072), "paint", plain("#a9aba6", "paint"), skip="f")
    m.box((-0.15, -z + 0.0130, y + 0.035), (0.15, -z + 0.0141, y + 0.072), "paint", plain("#4a5f80", "paint"), skip="f")
    m.box((-0.115, -z + 0.0130, y - 0.04), (0.115, -z + 0.0141, y + 0.012), "paint", plain("#59606c", "paint"), skip="f")


def slats(m: Fine, c: Car, f: Field, xs: Array, y0: float, y1: float, wide: float, mat: str, tint: tuple[float, ...]) -> None:
    """Upright bars on the grille, laid on whatever the nose looks like there."""
    zs = np.arange(c.length / 2 + 0.08, c.length / 2 - 0.3, -0.004)
    for x in [*xs, *(-np.asarray(xs))]:
        q = []
        for y in (y0, y1):
            hit = f.at(np.stack([np.full_like(zs, x), np.full_like(zs, y), zs], -1)) < 0
            q.append(zs[np.argmax(hit)] + 0.006)
        m.poly([(x - wide / 2, -q[0], y0), (x + wide / 2, -q[0], y0), (x + wide / 2, -q[1], y1), (x - wide / 2, -q[1], y1)], mat, tint)


CHROME, GAP = (0.48, 0.48, 0.48, 0.0), (0.2, 0.2, 0.2, 0.0)


def handles(m: Fine, c: Car, at: list[tuple[float, float]], mat: str = "chrome") -> None:
    for z, y in at:
        for s in (-1, 1):
            w = float(width(c, np.array([y]), np.array([z]))[0])
            x0, x1 = sorted((s * (w - 0.01), s * (w + 0.018)))
            m.bevel_box((x0, -z - 0.075, y - 0.014), (x1, -z + 0.075, y + 0.014), 0.007, mat, (0.45, 0.45, 0.45, 0) if mat == "chrome" else plain(c.color, "car"))


def aerial(m: Fine, x: float, z: float, y: float, long: float = 0.75) -> None:
    m.tube([(x, -z, y - 0.03), (x * 1.01, -z + 0.03, y + long * 0.5), (x * 1.03, -z + 0.09, y + long)], [0.0035, 0.0025, 0.0015], "chrome", 4)


def van() -> Asset:
    c = Car(length=4.72, wide=0.915, color="#6b1a20", wheel=0.325, axles=(1.45, -1.42), belt=1.0, roof=0.745, corner=0.07, soft=0.1, bow=(0.20, 0.07), hub="cast", slid=0.55, seed=3, wiped=True, crease=(0.80, 0.016), plate=0.78,
            low=[(-2.28, 0.21), (2.16, 0.21), (2.34, 0.34), (2.36, 0.58), (2.27, 0.78), (1.98, 0.90), (1.42, 1.02), (1.2, 1.06), (-2.33, 1.06), (-2.36, 0.55), (-2.34, 0.3)],
            cabin=[(1.62, 0.96), (0.60, 1.60), (0.28, 1.70), (-1.88, 1.705), (-2.17, 1.63), (-2.34, 1.0), (-2.3, 0.9), (1.4, 0.9)],
            windows=[[(1.17, 1.05), (0.53, 1.50), (0.22, 1.56), (0.20, 1.05)], [(0.10, 1.05), (0.12, 1.57), (-0.92, 1.58), (-0.92, 1.05)], [(-1.02, 1.05), (-1.02, 1.58), (-1.93, 1.55), (-2.06, 1.07)]],
            screen=[(0, 1.02), (0.80, 1.02), (0.66, 1.545), (0, 1.565)], back=[(0, 1.09), (0.72, 1.09), (0.62, 1.53), (0, 1.54)],
            lamps=[([(0.0, 0.61), (0.42, 0.61), (0.42, 0.73), (0, 0.745)], "dark"), ([(0.47, 0.605), (0.80, 0.615), (0.80, 0.75), (0.47, 0.735)], "head"),
                   ([(0.82, 0.605), (1.0, 0.605), (1.0, 0.75), (0.82, 0.75)], "amber"), ([(0, 0.29), (0.6, 0.29), (0.6, 0.35), (0, 0.35)], "dark")],
            tails=[([(0.76, 0.66), (1.0, 0.66), (1.0, 1.0), (0.80, 1.0)], "red"), ([(0.76, 0.77), (1.0, 0.77), (1.0, 0.83), (0.78, 0.83)], "white")],
            seams=[[(1.20, 1.03), (1.17, 0.7), (1.1, 0.42), (1.05, 0.27)], [(0.155, 1.6), (0.15, 1.0), (0.15, 0.27), (1.05, 0.27)], [(0.15, 0.27), (-0.95, 0.27), (-0.97, 1.0), (-0.97, 1.62)], [(-0.97, 0.93), (-2.1, 0.93)]],
            bumper=(0.36, 0.56, "body"), trim=(0.52, 0.585, "#5a5a5e"), skirt=(0.515, "#54565b"))
    f = sculpt(c)

    def extra(m: Fine, far: bool) -> None:
        if far:
            return
        handles(m, c, [(0.33, 0.95), (0.0, 0.95)], "car")
        slats(m, c, f, np.array([0.21]), 0.668, 0.682, 0.41, "chrome", CHROME)
        aerial(m, 0.72, 1.3, 1.03)
        # Roof rails, the ends showing out of the snow.
        for s in (-1, 1):
            m.tube([(s * 0.6, -0.1, 1.70), (s * 0.6, -0.05, 1.735), (s * 0.6, 0.6, 1.735), (s * 0.6, 1.72, 1.735), (s * 0.6, 1.78, 1.70)], 0.012, "rubber", 6)
    return finish(Asset("van"), c, f, extra)


def wagon() -> Asset:
    c = Car(length=4.92, wide=0.895, color="#2b3d55", wheel=0.32, axles=(1.52, -1.27), belt=0.925, roof=0.70, corner=0.028, soft=0.045, bow=(0.07, 0.05), hub="disc", slid=0.3, seed=9, frost=0.75, plate=0.70, crease=(0.875, 0.012),
            low=[(-2.3, 0.23), (2.2, 0.23), (2.40, 0.36), (2.43, 0.62), (2.41, 0.80), (2.33, 0.845), (1.17, 0.945), (-2.38, 0.95), (-2.44, 0.60), (-2.40, 0.34)],
            cabin=[(1.17, 0.90), (0.50, 1.375), (0.3, 1.43), (-2.05, 1.445), (-2.22, 1.40), (-2.42, 0.93), (-2.36, 0.8), (1.0, 0.8)],
            windows=[[(0.80, 0.965), (0.42, 1.31), (0.13, 1.345), (0.11, 0.965)], [(0.03, 0.965), (0.03, 1.35), (-0.78, 1.355), (-0.86, 0.965)], [(-0.95, 0.965), (-0.88, 1.355), (-1.98, 1.35), (-2.16, 0.975)]],
            screen=[(0, 0.955), (0.765, 0.955), (0.635, 1.305), (0, 1.325)], back=[(0, 0.985), (0.73, 0.985), (0.63, 1.31), (0, 1.32)],
            lamps=[([(0.0, 0.57), (0.44, 0.57), (0.44, 0.785), (0, 0.79)], "dark"),
                   ([(0.455, 0.56), (0.845, 0.56), (0.845, 0.795), (0.455, 0.795)], "chrome"), ([(0.475, 0.655), (0.645, 0.655), (0.645, 0.775), (0.475, 0.775)], "head"), ([(0.665, 0.655), (0.83, 0.655), (0.83, 0.775), (0.665, 0.775)], "head"),
                   ([(0.475, 0.58), (0.83, 0.58), (0.83, 0.635), (0.475, 0.635)], "amber")],
            tails=[([(0.745, 0.60), (0.89, 0.60), (0.89, 0.91), (0.745, 0.91)], "chrome"), ([(0.76, 0.70), (0.89, 0.70), (0.89, 0.895), (0.76, 0.895)], "red"), ([(0.76, 0.615), (0.89, 0.615), (0.89, 0.685), (0.76, 0.685)], "white")],
            seams=[[(0.98, 0.93), (0.98, 0.42), (0.92, 0.27)], [(0.07, 1.38), (0.07, 0.27), (0.92, 0.27)], [(-0.82, 1.38), (-0.92, 0.95), (-0.9, 0.62), (-0.76, 0.27), (0.07, 0.27)]],
            bumper=(0.375, 0.525, "chrome"), chrome_edge=True, wood=[(2.18, 0.505), (2.18, 0.745), (1.1, 0.855), (-2.28, 0.86), (-2.28, 0.505)])
    f = sculpt(c)

    def extra(m: Fine, far: bool) -> None:
        if far:
            return
        handles(m, c, [(0.2, 0.893), (-0.7, 0.893)])
        slats(m, c, f, np.arange(0.03, 0.44, 0.045), 0.58, 0.775, 0.012, "chrome", CHROME)
        aerial(m, -0.66, 1.4, 0.95)
        for s in (-1, 1):
            for y in (0.35, 1.05, 1.8):
                m.box((s * 0.55 - 0.02, y - 0.03, 1.43), (s * 0.55 + 0.02, y + 0.03, 1.49), "chrome")
            m.tube([(s * 0.55, 0.2, 1.495), (s * 0.55, 1.95, 1.505)], 0.013, "chrome", 6)
    return finish(Asset("wagon"), c, f, extra)


OLD = Car(length=4.95, wide=0.90, color="#5f7690", wheel=0.315, axles=(1.52, -1.30), belt=0.92, roof=0.685, corner=0.03, soft=0.05, bow=(0.07, 0.06), hub="wire", slid=0.36, seed=14, plate=0.70, crease=(0.80, 0.012),
          low=[(-2.32, 0.23), (2.2, 0.23), (2.41, 0.36), (2.45, 0.60), (2.42, 0.79), (2.33, 0.835), (1.08, 0.935), (-1.35, 0.95), (-2.36, 0.90), (-2.45, 0.84), (-2.46, 0.60), (-2.42, 0.34)],
          cabin=[(1.12, 0.88), (0.42, 1.355), (0.2, 1.405), (-0.92, 1.41), (-1.13, 1.365), (-1.62, 0.90), (-1.5, 0.8), (1.0, 0.8)],
          windows=[[(0.74, 0.96), (0.35, 1.29), (0.06, 1.325), (0.04, 0.96)], [(-0.04, 0.96), (-0.02, 1.33), (-0.72, 1.325), (-0.86, 1.2), (-0.88, 0.96)]],
          screen=[(0, 0.955), (0.76, 0.955), (0.625, 1.28), (0, 1.295)], back=[(0, 0.985), (0.70, 0.985), (0.575, 1.275), (0, 1.29)],
          lamps=[([(0.0, 0.565), (0.36, 0.565), (0.36, 0.785), (0, 0.80)], "grille"),
                 ([(0.40, 0.56), (0.86, 0.56), (0.86, 0.785), (0.40, 0.785)], "chrome"), ([(0.42, 0.61), (0.62, 0.61), (0.62, 0.765), (0.42, 0.765)], "head"), ([(0.64, 0.61), (0.80, 0.61), (0.80, 0.765), (0.64, 0.765)], "head"),
                 ([(0.815, 0.57), (1.0, 0.57), (1.0, 0.775), (0.815, 0.775)], "amber")],
          tails=[([(0.36, 0.60), (1.0, 0.60), (1.0, 0.83), (0.36, 0.83)], "chrome"), ([(0.38, 0.62), (0.57, 0.62), (0.57, 0.81), (0.38, 0.81)], "white"), ([(0.585, 0.62), (1.0, 0.62), (1.0, 0.81), (0.585, 0.81)], "red")],
          seams=[[(0.94, 0.92), (0.95, 0.42), (0.9, 0.27)], [(0.0, 1.36), (0.0, 0.27), (0.9, 0.27)], [(-0.9, 1.3), (-0.95, 0.94), (-0.9, 0.62), (-0.76, 0.27), (0.0, 0.27)]],
          bumper=(0.375, 0.525, "chrome"), trim=(0.555, 0.585, "chrome"), chrome_edge=True, vinyl="#27303c")


def sedan_old() -> Asset:
    f = sculpt(OLD)

    def extra(m: Fine, far: bool) -> None:
        if far:
            return
        handles(m, OLD, [(0.13, 0.875), (-0.78, 0.875)])
        slats(m, OLD, f, np.arange(0.02, 0.35, 0.036), 0.578, 0.775, 0.017, "rubber", GAP)
        aerial(m, 0.64, 1.35, 0.93)
    return finish(Asset("sedan_old"), OLD, f, extra)


def sedan_new() -> Asset:
    c = Car(length=4.84, wide=0.915, color="#1f4a3a", wheel=0.315, axles=(1.45, -1.29), belt=0.93, roof=0.63, corner=0.10, soft=0.17, bow=(0.27, 0.20), hub="cast", slid=0.5, seed=21, wiped=True, crease=(0.74, 0.012), plate=0.62,
            low=[(-2.25, 0.22), (2.15, 0.22), (2.38, 0.34), (2.42, 0.52), (2.32, 0.70), (1.95, 0.83), (1.15, 0.96), (-1.4, 1.0), (-2.15, 0.99), (-2.38, 0.88), (-2.42, 0.56), (-2.36, 0.32)],
            cabin=[(1.34, 0.86), (0.42, 1.33), (0.02, 1.425), (-0.45, 1.43), (-1.0, 1.345), (-1.85, 0.93), (-1.7, 0.8), (1.2, 0.8)],
            windows=[[(0.90, 0.985), (0.42, 1.255), (0.06, 1.33), (0.05, 0.985)], [(-0.04, 0.985), (-0.03, 1.335), (-0.42, 1.335), (-0.86, 1.24), (-1.12, 1.06), (-1.10, 0.99)]],
            screen=[(0, 0.965), (0.775, 0.96), (0.59, 1.28), (0, 1.315)], back=[(0, 1.03), (0.70, 1.03), (0.54, 1.275), (0, 1.31)],
            lamps=[([(0.0, 0.585), (0.27, 0.59), (0.24, 0.665), (0, 0.675)], "dark"), ([(0.43, 0.60), (0.70, 0.59), (0.98, 0.64), (0.98, 0.745), (0.72, 0.735), (0.46, 0.675)], "head"),
                   ([(0.82, 0.60), (0.99, 0.61), (0.99, 0.75), (0.86, 0.75)], "amber"), ([(0, 0.30), (0.42, 0.30), (0.40, 0.385), (0, 0.39)], "dark"), ([(0.56, 0.31), (0.72, 0.31), (0.72, 0.38), (0.56, 0.38)], "white")],
            tails=[([(0.50, 0.70), (1.0, 0.68), (1.0, 0.86), (0.72, 0.88), (0.48, 0.80)], "red"), ([(0.50, 0.71), (0.64, 0.70), (0.64, 0.83), (0.49, 0.79)], "white")],
            seams=[[(1.02, 0.95), (1.05, 0.7), (1.02, 0.42), (0.95, 0.27)], [(0.005, 1.38), (0.0, 0.95), (-0.02, 0.27), (0.95, 0.27)], [(-1.17, 1.02), (-1.0, 0.72), (-0.86, 0.5), (-0.78, 0.27), (-0.02, 0.27)], [(-2.6, 0.545), (-2.28, 0.545)], [(2.28, 0.545), (2.6, 0.545)]],
            bumper=(0.33, 0.53, "body"), trim=(0.50, 0.55, "#1a3f31"))
    f = sculpt(c)

    def extra(m: Fine, far: bool) -> None:
        if not far:
            handles(m, c, [(0.15, 0.865), (-0.82, 0.865)], "car")
    return finish(Asset("sedan_new"), c, f, extra)


def pickup() -> Asset:
    c = Car(length=5.25, wide=0.96, color="#8a2a22", wheel=0.365, axles=(1.62, -1.55), belt=1.14, roof=0.735, corner=0.04, soft=0.06, bow=(0.08, 0.03), hub="disc", slid=0.34, seed=28, plate=0.85, crease=(1.03, 0.012), snow=0.12,
            low=[(-2.48, 0.40), (2.38, 0.36), (2.56, 0.46), (2.58, 0.80), (2.55, 1.0), (2.44, 1.05), (1.28, 1.155), (-2.55, 1.16), (-2.60, 0.80), (-2.58, 0.48)],
            cabin=[(1.24, 1.08), (0.62, 1.70), (0.38, 1.775), (-0.45, 1.78), (-0.58, 1.72), (-0.66, 1.1), (-0.6, 0.95), (1.1, 0.95)],
            windows=[[(0.88, 1.19), (0.55, 1.62), (0.28, 1.69), (-0.32, 1.69), (-0.36, 1.19)]],
            screen=[(0, 1.17), (0.80, 1.17), (0.67, 1.62), (0, 1.645)], back=[(0, 1.25), (0.66, 1.25), (0.60, 1.63), (0, 1.65)],
            lamps=[([(0.0, 0.70), (0.86, 0.70), (0.86, 0.985), (0, 0.985)], "chrome"), ([(0.0, 0.72), (0.50, 0.72), (0.50, 0.965), (0, 0.965)], "dark"),
                   ([(0.53, 0.82), (0.82, 0.82), (0.82, 0.965), (0.53, 0.965)], "head"), ([(0.53, 0.72), (0.84, 0.72), (0.84, 0.80), (0.53, 0.80)], "amber")],
            tails=[([(0.80, 0.70), (1.0, 0.70), (1.0, 1.07), (0.80, 1.07)], "red"), ([(0.80, 0.70), (1.0, 0.70), (1.0, 0.77), (0.80, 0.77)], "white")],
            seams=[[(1.04, 1.14), (1.05, 0.6), (0.98, 0.45)], [(-0.43, 1.72), (-0.44, 0.45), (0.98, 0.45)], [(-0.70, 1.2), (-0.70, 0.40)], [(-0.70, 0.45), (-0.70, 0.40)]],
            bumper=(0.45, 0.62, "chrome"), trim=(0.70, 0.735, "chrome"), skirt=(0.70, "#c8bea6"), chrome_edge=False, bed=(-2.50, -0.78, 0.72))
    f = sculpt(c)

    def extra(m: Fine, far: bool) -> None:
        if far:
            return
        handles(m, c, [(-0.3, 1.07)])
        slats(m, c, f, np.array([0.25]), 0.832, 0.855, 0.5, "chrome", CHROME)
        slats(m, c, f, np.arange(0.06, 0.5, 0.075), 0.725, 0.96, 0.008, "chrome", CHROME)
        aerial(m, 0.72, 1.4, 1.14)
        # Two sandbags' worth of lumps and a shovel standing in the bed, left there since the drive.
        m.push((0.5, 1.3, 0.74), pitch=-38, roll=8, scale=0.92)
        m.tube([(0, 0, 0), (0, 0, 1.02)], 0.016, "wood_raw", 7)
        m.tube([(-0.06, 0, 1.1), (-0.05, 0, 1.03), (0, 0, 1.0), (0.05, 0, 1.03), (0.06, 0, 1.1)], 0.011, "rubber", 6)
        m.tube([(-0.065, 0, 1.1), (0.065, 0, 1.1)], 0.014, "rubber", 7)
        m.pop()
    return finish(Asset("pickup"), c, f, extra)


def sedan_buried() -> Asset:
    """Only the shape of a car, a bit of one wing and its lamp, and an aerial. Nobody has been out for days."""
    a = Asset("sedan_buried")
    f = sculpt(OLD)
    h = 0.05
    x, z = np.arange(-1.9, 1.901, h), np.arange(-3.4, 3.401, h)
    gx, gz = np.meshgrid(x, z, indexing="ij")
    y = np.arange(0, 1.5, 0.02)
    top = np.zeros_like(gx)
    for v in y:
        top[f.at(np.stack([gx.ravel(), np.full(gx.size, v), gz.ravel()], -1)).reshape(gx.shape) < 0] = v
    # Snow leans against it as steeply as it will lie, more on the side the wind came from.
    hill = top.copy()
    for _ in range(40):
        for ax, way, drop in ((0, 1, 0.105), (0, -1, 0.062), (1, 1, 0.09), (1, -1, 0.09)):
            hill = np.maximum(hill, np.roll(hill, way, ax) - drop)
    rng = np.random.default_rng(2)
    n = clay.noise((*gx.shape, 1), 0.7, h, rng)[..., 0] + 0.4 * clay.noise((*gx.shape, 1), 0.25, h, rng)[..., 0]
    hill = soft(hill, 2)
    hill = hill + (0.17 + 0.045 * n) * np.clip(hill / 0.35, 0, 1) - 0.03
    # The street side of the nose was brushed bare when something passed.
    gap = np.exp(-(((gx - 0.98) / 0.33) ** 2 + ((gz - 2.35) / 0.42) ** 2))
    hill = hill * (1 - 0.72 * np.clip(gap * 1.5 - 0.15, 0, 1))
    hill[[0, -1]] = hill[:, [0, -1]] = -0.05

    def draw(m: Fine, far: bool) -> None:
        g = Field(np.where(True, np.arange(-0.2, 2.0, h)[None, :, None] - hill[:, None], 0).astype(np.float32) * 0.75, np.array([x[0], -0.2, z[0]]), h)
        lay(m, g, 700 if far else 3600, "snow", drop=lambda p: p[:, 1] + 0.03)
        lay(m, f, 300 if far else 2600, "car", rgb(OLD.color, "car"), coats(OLD), far=far, drop=lambda p: g.at(p) + 0.09)
        if not far:
            wheel(m, OLD, OLD.wide - 0.115, OLD.axles[0], False)
            aerial(m, 0.64, 1.35, 1.0, 0.8)
            m.box((0.655, -1.27, 1.7), (0.66, -1.17, 1.76), "wool", plain("#b03030", "wool"))
    both(a, draw)
    a.solid_box(-1.1, -2.6, 1.05, 2.6, 1.4)
    return a


ASSETS = [van, wagon, sedan_old, sedan_new, pickup, sedan_buried]
