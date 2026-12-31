"""The room inside a car: sides with their doors, ceiling, floor with its tunnel and mats, the frames round windscreen and rear window, shelf or load floor. Every sheet is laid between lines it
shares with its neighbours, corner by corner, and round every window it ends exactly where the glass's own reveal does (cars.seals): so nothing gapes, and nothing stands across the cabin.
(It used to be cut from the body's distances, 6 cm in; but those are a union of two boxes, no distance at all just within their seam, and that left a shelf across every car at the height of its belt.)
Page axes; the driver's side is made and mirrored."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from car_body import holds
from car_parts import block, curved, ease, put, rod, round_the, sheet, tangents
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt
from shape import Array, Fine, np, plain

if TYPE_CHECKING:
    from cars import Car, Plan

DEEP = {0: 0.062, 1: 0.055, -1: 0.055}
"""How far in from the metal the glass's reveal ends: at the sides, ahead, behind."""
MIRROR = np.array([-1.0, 1, 1])
Paint = Callable[[Array], tuple[str, tuple[float, ...]]]


def tone(t: Sequence[float], k: float) -> tuple[float, ...]:
    return (*(min(1.0, v * k) for v in t[:3]), 0.0)


def panel(m: Fine, ring: Array, holes: Sequence[Array], lines: Sequence[Array], dots: Array, flat: tuple[int, int], look: Sequence[float], paint: Paint, lift: Callable[[Array], Array], smooth: bool = True) -> None:
    """A sheet inside `ring` but for `holes`, its faces keeping to `lines`; all of them places in the room, told apart on the plane of the axes `flat`. lift: where on the sheet a place on that plane is,
    for corners that arise where lines cross. look: which way it faces. paint: material and tint of each face, by its middle on that plane."""
    given, edges = [], []
    for q, closed in [(ring, True), *((h, True) for h in holes), *((k, False) for k in lines)]:
        n = sum(len(g) for g in given)
        given.append(q)
        edges += [(n + i, n + i + 1) for i in range(len(q) - 1)] + ([(n + len(q) - 1, n)] if closed else [])
    every = np.vstack([*given, *([dots] if len(dots) else [])])
    v, _, f, own, *_ = delaunay_2d_cdt([Vector(p) for p in every[:, flat].tolist()], edges, [], 0, 1e-4)
    v, f = np.array([tuple(p) for p in v], float), np.array([t for t in f if len(t) == 3], int)
    new = [i for i, o in enumerate(own) if not o]
    p = np.array([every[o[0]] if o else (0, 0, 0) for o in own], float)
    if new:
        p[new] = lift(v[new])
    mid = v[f].mean(1)
    keep = holds(ring[:, flat], mid)
    for h in holes:
        keep &= ~holds(h[:, flat], mid)
    f = f[keep]
    n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    f = np.where((n @ np.asarray(look, float))[:, None] < 0, f[:, ::-1], f)
    f = f[np.linalg.norm(n, axis=1) > 1e-8]
    kinds: dict[tuple[str, tuple[float, ...]], list[int]] = {}
    for i, q in enumerate(v[f].mean(1)):
        kinds.setdefault(paint(q), []).append(i)
    for (mat, tint), some in kinds.items():
        put(m, p, f[some].tolist(), mat, tint, smooth)


class Room:
    """Where the inside of one car is: half its width at a place, its ceiling, how far it reaches forward and back at a height."""

    def __init__(self, c: Car, plan: Plan, far: bool) -> None:
        self.c, self.plan, self.far = c, plan, far
        b = self.body = plan.body
        self.windows = [self.reveal(w, 0) for w in plan.lights(far)]
        self.fore, self.aft = self.reveal(plan.fore, 1), self.reveal(plan.aft, -1)
        self.foot = float(self.fore[:, 1].min()) - 0.03
        self.floor = c.floor
        self.shelved = c.shelf is not None and c.shelf[1] > c.belt - 0.1
        """A parcel shelf, and behind the seat a wall; otherwise the floor runs to the tail, higher there if `shelf` says so."""
        low = float(self.aft[:, 1].min()) - 0.012
        self.shelf = (c.shelf[0], min(c.shelf[1], low)) if c.shelf else None
        back = float(self.end(np.array([[0.0, low]]), -1)[0])
        self.tail = self.shelf[1] if self.shelf else c.floor
        # Along the eaves, from ahead to behind.
        top_f, top_r = plan.fore[:, 1].max(), plan.aft[:, 1].max()
        z0 = b.end(np.array([[0.0, top_f]]), 1, fn=b.cab)[0, 2] - 0.075
        z1 = max(b.end(np.array([[0.0, top_r]]), -1, fn=b.cab)[0, 2] + 0.075, back + 0.01)
        self.z = np.linspace(z0, z1, max(3, round((z0 - z1) / (0.8 if far else 0.36))) + 1)
        self.eave = self.side(np.stack([self.z, self.gutter(self.z)], -1))
        k = 3 if far else 5
        self.ahead = self.pillar(np.linspace(self.foot, self.eave[0, 1], k + 1)[:-1], 1)
        self.behind = self.pillar(np.linspace(self.tail if not self.shelved else self.shelf[1], self.eave[-1, 1], k + (0 if self.shelved else 2))[:-1], -1)

    def reveal(self, line: Array, sign: int) -> Array:
        """The inner end of what cars.seals lays round a window."""
        b = self.body
        if self.far:
            line = line[::2]
        p, n = round_the(b, b.flank(line, fn=b.cab) if sign == 0 else b.end(line, sign, fn=b.cab))
        out = np.cross(tangents(p, True), n)
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        return p + out * (-0.006 if self.far else 0.002) - n * DEEP[sign]

    def side(self, q: Array) -> Array:
        """The driver's side at (z, y)."""
        z, y = np.asarray(q, float).T
        b, belt = self.body, self.c.belt
        low, high = b.width(np.minimum(y, belt), z), b.lean(np.maximum(y, belt)) - np.maximum(b.waist(z), 0)
        t = ease(belt - 0.03, belt + 0.05, y)
        return np.stack([low + (high - low) * t - DEEP[0], y, z], -1)

    def end(self, q: Array, sign: int) -> Array:
        """How far forward or back the room goes at (x, y)."""
        b, split = self.body, self.c.belt - 0.02
        high = b.end(np.stack([q[:, 0], np.maximum(q[:, 1], split + 0.03)], -1), sign, fn=b.cab)[:, 2]
        if sign < 0 and not self.shelved:
            low = b.end(np.stack([q[:, 0], np.minimum(q[:, 1], split - 0.03)], -1), sign, fn=b.low)[:, 2]
            low = np.maximum(low, self.c.rear - 0.07) if self.c.rear is not None else low
            high = np.where(q[:, 1] < split, low, high)
        return high - sign * 0.07

    def pillar(self, y: Array, sign: int) -> Array:
        """The line where sides and frame of windscreen (or rear window) meet, going up."""
        x = 0.86 * self.body.lean(np.maximum(y, self.c.belt))
        z = self.end(np.stack([x, y], -1), sign)
        # Never into a side window.
        for w in self.windows:
            on = (y > w[:, 1].min() - 0.02) & (y < w[:, 1].max() + 0.02)
            for i in np.flatnonzero(on):
                near = w[np.abs(w[:, 1] - y[i]) < 0.09]
                if len(near):
                    z[i] = sign * max(sign * z[i], (sign * near[:, 2]).max() + 0.012)
        return self.side(np.stack([z, y], -1))

    def ceiling(self, z: Array) -> Array:
        o = np.stack([np.zeros(len(z)), np.full(len(z), self.body.roof + 0.1), z], -1)
        return self.body.trace(o, np.array([0.0, -1, 0]), 1.0, self.body.cab)[:, 1] - 0.028

    def gutter(self, z: Array) -> Array:
        """Where the sides end and the ceiling begins: a hand's breadth under it, but always over the windows."""
        top = self.ceiling(z)
        over = np.zeros(len(z))
        for w in self.windows:
            up = w[w[:, 1] > w[:, 1].mean()]
            i = np.argsort(up[:, 2])
            over = np.maximum(over, np.where((z > up[:, 2].min() - 0.06) & (z < up[:, 2].max() + 0.06), np.interp(z, up[i, 2], up[i, 1]), 0) + 0.014)
        return np.clip(np.maximum(top - 0.045, over), 0, top - 0.010)

    def under(self, p: Array) -> Array:
        """Places near the foot of the windscreen, kept a finger's breadth below the metal: at their sides bonnet and shoulder fall away."""
        x = np.minimum(np.abs(p[..., 0]), self.body.width(p[..., 1], p[..., 2]) - 0.075)
        o = np.stack([x, np.full(x.shape, self.c.belt + 0.4), p[..., 2]], -1)
        top = self.body.trace(o, np.array([0.0, -1, 0]), 1.0, self.body.low)[..., 1] - 0.035
        return np.stack([np.sign(p[..., 0]) * x, np.minimum(p[..., 1], np.maximum(top, self.c.belt - 0.25)), p[..., 2]], -1)

    # --- The sheets
    def draw(self, m: Fine) -> None:
        self.sides(m)
        self.roof(m)
        self.frames(m)
        self.ground(m)
        self.humps(m)

    def sides(self, m: Fine) -> None:
        c, far = self.c, self.far
        k = 0.8 if far else 0.40
        run = lambda a, b: np.linspace(a, b, max(1, int(np.ceil(np.hypot(*np.subtract(b, a)) / k))) + 1)[:-1]
        fire, up = max(c.fire, float(self.ahead[0, 2]) + 0.01), self.ahead[0, 1]
        front = [(fire, self.floor), (fire, up - 0.05)]
        zs = self.shelf[0] if self.shelf else None
        last = float(self.behind[0, 2])
        if self.shelved:
            under = [(last, self.shelf[1]), (zs, self.shelf[1]), (zs, self.floor), front[0]]
        elif self.shelf:
            under = [(last, self.tail), (zs, self.tail), (zs, self.floor), front[0]]
        else:
            under = [(last, self.floor), front[0]]
        low = np.vstack([*(run(a, b) for a, b in itertools.pairwise(under)), front[0], front[1]])[1:]
        ring = np.vstack([self.ahead, self.eave, self.behind[::-1], self.side(low)])
        carpet, sill = self.floor + 0.12, min(w[:, 1].min() for w in self.windows) - 0.022
        z_lo, z_hi = ring[:, 2].min(), ring[:, 2].max()
        lines = [np.array([(z_hi, sill), (z_lo, sill)])]
        gaps, inserts = [], []
        if not far:
            lines.append(np.array([(z_hi, carpet), (z_lo, carpet)]))
            for z0, z1, _ in c.cards:
                gaps += [z0 - 0.05]
                a, d, e, g = z0 + 0.03, z1 - 0.10, c.belt - 0.30, c.belt - 0.09
                inserts.append((a, d, e, g))
                lines.append(np.array([(a, e), (d, e), (d, g), (a, g), (a, e)]))
            lines += [np.array([(z + s, carpet), (z + s, sill)]) for z in gaps for s in (-0.005, 0.005)]
        lines = [self.side(self.fine(q, k)) for q in lines]
        gz, gy = np.meshgrid(np.arange(z_lo + 0.15, z_hi, k), np.arange(self.floor + 0.24, self.body.roof, k * 0.8), indexing="ij")
        dots = np.stack([gz.ravel(), gy.ravel()], -1)
        clear = holds(ring[:, [2, 1]], dots)
        for w in self.windows:
            clear &= ~holds(w[:, [2, 1]], dots) & (np.linalg.norm(dots[:, None] - w[None, :, [2, 1]], axis=2).min(1) > 0.07)
        dots = self.side(dots[clear])
        hard, cloth, rug, light = plain(c.hard), plain(c.cloth, "cloth_plain"), plain("#4a4a50", "carpet"), tone(plain(c.roofing), 0.9)

        def paint(q: Array) -> tuple[str, tuple[float, ...]]:
            z, y = q
            if y > sill:
                return "plastic", light
            if any(abs(z - g) < 0.005 for g in gaps) and y > carpet:
                return "rubber", (0.2, 0.2, 0.2, 0.0)
            if not far and y < carpet:
                return "carpet", rug
            if any(a < z < d and e < y < g for a, d, e, g in inserts):
                return "cloth_plain", cloth
            return "plastic", hard
        lift = lambda q: self.side(q)
        for s in (1, -1):
            t = (s, 1, 1)
            panel(m, ring * t, [w * t for w in self.windows], [q * t for q in lines], dots * t, (2, 1), (-s, 0, 0), paint, lambda q, t=t: lift(q) * t)

    @staticmethod
    def fine(q: Array, k: float) -> Array:
        """A line with no piece longer than k."""
        out = [np.linspace(a, b, max(1, int(np.ceil(np.linalg.norm(b - a) / k))) + 1)[:-1] for a, b in itertools.pairwise(q)]
        return np.vstack([*out, q[-1:]])

    def bows(self, i: int | slice) -> Array:
        """The ceiling across the car, from the driver's side over: (stations, places, 3)."""
        u = np.array([1, 0.55, 0, -0.55, -1]) if self.far else np.array([1, 0.92, 0.62, 0.22, -0.22, -0.62, -0.92, -1])
        e = self.eave[i][:, None]
        top = self.ceiling(self.z[i])[:, None]
        y = e[..., 1] + (top - e[..., 1]) * (1 - np.abs(u) ** 7)
        return np.stack([e[..., 0] * u, y, np.broadcast_to(e[..., 2], y.shape)], -1)

    def roof(self, m: Fine) -> None:
        p = self.bows(slice(None))
        t = plain(self.c.roofing, "cloth_plain")
        if self.far:
            sheet(m, p, "cloth_plain", t)
            return
        # Sewn across from bow to bow: it hangs a little between them, and is darker in its seams.
        k = np.arange(len(p)) % 2
        p[1:-1, 1:-1, 1] += (0.004 * k[1:-1] - 0.002)[:, None]
        sheet(m, p, "cloth_plain", np.array([[tone(t, 0.88 if i and i < len(p) - 1 else 0.78)] * p.shape[1] if j == 0 else [t] * p.shape[1] for i, j in enumerate(k)]))
        # A lamp in its middle, off.
        i = len(p) // 2
        y = float(self.ceiling(self.z[i : i + 1])[0])
        z = float(self.z[i])
        block(m, (-0.055, y - 0.018, z - 0.04), (0.055, y + 0.01, z + 0.04), "plastic", plain("#cfcabd"), r=0.006)

    def edge(self, sign: int, y: float) -> Array:
        """Lower end of the frame round windscreen or rear window, from the passenger's side over; its ends are those of the sides."""
        end = self.ahead[0] if sign > 0 else self.behind[0]
        x = np.linspace(-1, 1, 3 if self.far else 7) * end[0]
        z = self.end(np.stack([np.clip(np.abs(x), 0, 0.86 * end[0]), np.full(len(x), y)], -1), sign)
        z = z + (end[2] - z[-1]) * np.abs(x / end[0]) ** 4
        return np.stack([x, np.full(len(x), y), z], -1)

    def frames(self, m: Fine) -> None:
        c = self.c
        light, hard = tone(plain(c.roofing), 0.82), plain(c.hard)
        for sign, hole, post, i in ((1, self.fore, self.ahead, 0), (-1, self.aft, self.behind, -1)):
            foot = self.edge(sign, post[0, 1])
            over = self.bows(slice(i, i + 1) if i == 0 else slice(-1, None))[0]
            ring = np.vstack([foot[:-1], post, over, (post * MIRROR)[::-1][:-1]])
            sill = hole[:, 1].min() - 0.012
            lift = lambda q, sign=sign: np.stack([q[:, 0], q[:, 1], self.end(np.stack([np.abs(q[:, 0]), q[:, 1]], -1), sign)], -1)
            lines = []
            if sign < 0 and not self.shelved and sill - post[0, 1] > 0.1:
                x = self.side(np.array([[post[0, 2], sill]]))[0, 0] - 0.02
                q = np.stack([np.linspace(-x, x, 5), np.full(5, sill)], -1)
                lines = [lift(q)]
            panel(m, ring, [hole], lines, np.empty((0, 3)), (0, 1), (0, 0, -sign), lambda q, sill=sill: ("plastic", light if q[1] > sill else hard), lift)

    def ground(self, m: Fine) -> None:
        """Floor with the tunnel down its middle, up the bulkhead ahead; behind, the shelf over the boot or the load floor."""
        c, far = self.c, self.far
        fire = max(c.fire, float(self.ahead[0, 2]) + 0.01)
        end = self.shelf[0] if self.shelf else float(self.behind[0, 2])
        z = np.array([fire, fire - 0.20, 0.0, end]) if far else np.r_[fire, fire - 0.12, fire - 0.24, np.linspace(fire - 0.5, end, max(3, round((fire - 0.5 - end) / 0.42)) + 1)]
        x = self.side(np.stack([z, np.full(len(z), self.floor)], -1))[:, 0] + 0.004
        inner = np.array([0.0]) if far else np.array([0.62, 0.20, 0.135, 0.09, -0.09, -0.135, -0.20, -0.62])
        high = np.zeros(len(inner)) if far else np.array([0, 0, 0.75, 1, 1, 0.75, 0, 0]) * c.tunnel
        toe = 0.24 * ease(fire - 0.26, fire, z) ** 1.3
        p = np.array([[(w, self.floor + t, k), *((min(u, w - 0.02) if u > 0 else max(u, 0.02 - w), self.floor + max(t, h * (1 if k > 0.1 else 0.6)), k) for u, h in zip(inner, high, strict=True)), (-w, self.floor + t, k)] for w, t, k in zip(x, toe, z, strict=True)])
        rug = plain("#55555b", "carpet")
        sheet(m, p, "carpet", rug, flip=True)
        # Up to where the dashboard hides everything.
        q = np.array([p[0], self.under(p[0] * (0.94, 0, 1) + (0, self.ahead[0, 1] - 0.03, 0))])
        sheet(m, q, "carpet", tone(rug, 0.6), flip=False)
        if not far:
            self.mats(m, fire)
        if not self.shelf:
            return
        # The step or wall behind the last seat, and what lies level from there to the glass or the tailgate.
        zs, y = self.shelf
        foot = self.edge(-1, y)
        x = np.linspace(-1, 1, len(foot)) * self.side(np.array([[zs, y]]))[0, 0]
        lip = np.stack([x, np.full(len(x), y), np.full(len(x), zs)], -1)
        mat, t = ("cloth_plain", plain(c.hard, "cloth_plain")) if self.shelved else ("carpet", rug)
        sheet(m, np.array([lip * (1, 0, 1) + (0, self.floor, 0), lip]), mat, tone(t, 0.8), flip=False)
        rows = np.array([lip + (foot - lip) * k for k in (np.linspace(0, 1, 2 if far or self.shelved else 4))])
        sheet(m, rows, mat, t, flip=False)
        if far:
            return
        if self.shelved:
            # Two loudspeakers under their grilles.
            z = (zs + foot[len(foot) // 2, 2]) / 2
            a = np.arange(14) / 14 * 2 * np.pi
            for s in (-0.5, 0.5):
                e = np.stack([s + 0.105 * np.cos(a), np.full(14, y + 0.008), z - 0.07 * np.sin(a)], -1)
                put(m, np.vstack([e, e * (1, 0, 1) + (0, y - 0.002, 0)]), [range(14), *((i, i + 14, (i + 1) % 14 + 14, (i + 1) % 14) for i in range(14))], "rubber", (0.4, 0.4, 0.4, 0), smooth=False)
        else:
            # Bright strips along the load floor for things to slide on.
            z0, z1 = zs - 0.05, float(foot[:, 2].max()) + 0.05
            for s in np.linspace(-0.44, 0.44, 5):
                block(m, (s - 0.008, y - 0.004, z1), (s + 0.008, y + 0.005, z0), "metal", (0.36, 0.36, 0.37, 0))

    def mats(self, m: Fine, fire: float) -> None:
        """Rubber, with a rim, black where boots have thawed on them."""
        y = self.floor + 0.004
        for z1, z0 in ((fire - 0.27, max(0.36, fire - 0.72)), *(((-0.22, -0.52),) if self.shelf else ())):
            for s in (1, -1):
                a, b = 0.25, 0.60
                rim = curved([(a, z0, 0.03), (b, z0, 0.03), (b, z1, 0.03), (a, z1, 0.03)], 0.5, 1)
                mid = rim.mean(0)
                rows = []
                for k, h in ((1.0, 0.0), (0.99, 0.012), (0.90, 0.012), (0.87, 0.004)):
                    q = mid + (rim - mid) * k
                    rows.append(np.stack([s * q[:, 0], np.full(len(rim), y + h), q[:, 1]], -1))
                rows = np.array(rows)
                sheet(m, rows, "rubber", (0.42, 0.42, 0.42, 0), flip=s > 0, loop=True)
                put(m, rows[-1], [range(len(rim)) if s < 0 else range(len(rim))[::-1]], "rubber", (0.26, 0.26, 0.26, 0), smooth=False)

    def humps(self, m: Fine) -> None:
        """The housings of the wheels, where they reach up into the room."""
        c, r = self.c, self.c.form.arch + (0.030 if self.far else 0.018)
        for az in c.axles:
            for floor, z_lo, z_hi in ((self.floor, self.shelf[0] if self.shelf else float(self.behind[0, 2]), c.fire + 0.05), *(((self.tail, float(self.behind[0, 2]), self.shelf[0]),) if self.shelf and not self.shelved else ())):
                h = floor - 0.02 - c.wheel
                if h >= r or az - r > z_hi or az + r < z_lo:
                    continue
                t0 = np.arcsin(h / r)
                t = np.linspace(t0, np.pi - t0, 6 if self.far else 11)
                z, y = az + r * np.cos(t), c.wheel + r * np.sin(t)
                on = (z > z_lo - 0.01) & (z < z_hi)
                if on.sum() < 2:
                    continue
                z, y = z[on], y[on]
                x = self.side(np.stack([z, y], -1))[:, 0] + 0.01
                rug = plain("#4d4d53", "carpet")
                for s in (1, -1):
                    rows = np.array([np.stack([np.full(len(z), 0.500) * s, y - 0.012, z], -1), np.stack([np.full(len(z), 0.512) * s, y, z], -1), np.stack([x * s, y, z], -1)])
                    sheet(m, rows, "carpet", rug, flip=s > 0)
                    e = np.vstack([rows[0], [(0.5 * s, floor - 0.02, z[-1]), (0.5 * s, floor - 0.02, z[0])]])
                    put(m, e, [range(len(e)) if s > 0 else range(len(e))[::-1]], "carpet", tone(rug, 0.85), smooth=False)

    # --- On the doors
    def doors(self, m: Fine) -> None:
        """Armrest with its pull, latch, crank or switches, the lock's pin."""
        c = self.c
        hard, dark, bright = plain(c.hard), plain("#1a1a1c"), (0.42, 0.42, 0.42, 0)
        for s in (1, -1):
            for z0, z1, kind in c.cards:
                at = lambda z, y, d=0.0, s=s: (self.side(np.array([[z, y]]))[0] - (d, 0, 0)) * (s, 1, 1)
                a, e, y = z0 + 0.10, z0 + 0.10 + 0.52 * (z1 - z0), c.belt - 0.215
                p = at((a + e) / 2, y)
                block(m, (p[0] + s * 0.02, y - 0.03, a), (p[0] - s * 0.058, y + 0.022, e), "plastic", tone(hard, 0.8), r=0.012)
                block(m, (p[0] - s * 0.012, y + 0.018, a + 0.12), (p[0] - s * 0.046, y + 0.0235, e - 0.10), "cloth_plain", tone(plain(c.cloth, "cloth_plain"), 0.9))
                h = at(z1 - 0.19, c.belt - 0.13)
                block(m, h + (s * 0.004, -0.024, -0.052), h + (-s * 0.006, 0.024, 0.052), "plastic", dark)
                rod(m, [h + (-s * 0.004, 0.0, 0.040), h + (-s * 0.020, 0.0, 0.02), h + (-s * 0.020, 0.0, -0.042)], [0.007, 0.007, 0.006], "chrome", 5, bright)
                if kind == "crank":
                    k = at(z1 - 0.27, c.belt - 0.26)
                    o = np.array((-s * 1.0, 0, 0))
                    rod(m, [k, k + o * 0.024], [0.024, 0.018], "chrome", 7, bright)
                    j = k + o * 0.026 + (0, -0.055, 0.085)
                    rod(m, [k + o * 0.022, j], [0.009, 0.007], "chrome", 5, bright)
                    rod(m, [j, j + o * 0.034], [0.011, 0.014], "plastic", 6, dark)
                else:
                    for i in range(2):
                        block(m, (p[0] - s * 0.022, y + 0.02, e - 0.075 + 0.036 * i), (p[0] - s * 0.040, y + 0.028, e - 0.048 + 0.036 * i), "plastic", dark)
                n = at(z0 + 0.10, c.belt - 0.01, 0.006)
                n[1] = min(w[:, 1].min() for w in self.windows) - 0.024
                rod(m, [n - (0, 0.03, 0), n + (0, 0.036, 0), n + (0, 0.044, 0)], [0.004, 0.005, 0.003], "plastic", 5, dark)

    def belts(self, m: Fine, z: float) -> None:
        """A seat belt down each middle pillar from its ring, the tongue hung up on it."""
        web = plain("#3a3a3e", "cloth_plain")
        hi, lo = float(np.interp(z, self.z[::-1], self.eave[::-1, 1])) - 0.07, self.floor + 0.10
        y = np.array([hi, self.c.belt + 0.05, self.c.belt - 0.12, lo])
        for s in (1, -1):
            p = self.side(np.stack([np.full(4, z), y], -1)) - (0.010, 0, 0)
            for d, flip in ((0.0, s > 0), (0.002, s < 0)):
                sheet(m, np.array([p - (d, 0, 0.022), p + (-d, 0, 0.022)]) * (s, 1, 1), "cloth_plain", web, flip=not flip)
            q = p[0] * (s, 1, 1)
            block(m, q - (0.014, 0.022, 0.032), q + (0.014, 0.030, 0.032), "plastic", plain("#26262a"))
            q = (p[1] * 0.7 + p[2] * 0.3) * (s, 1, 1) - (s * 0.006, 0, 0)
            block(m, q - (0.004, 0.034, 0.020), q + (0.004, 0.024, 0.020), "chrome", (0.42, 0.42, 0.42, 0))
            block(m, q - (0.006, 0.026, 0.024), q + (0.006, 0.046, 0.024), "plastic", plain("#26262a"))
