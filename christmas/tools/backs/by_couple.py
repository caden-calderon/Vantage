"""Behind the young couple's house. The swing of K and D stayed; he has taken one board down and hung a baby's seat in its place, new and yellow, by the light of a clamp lamp, months too early. By the steps a slab with two small hands in the concrete, swept clear, and two large
ones fresh in the snow beside it. A garden, or a room, of string on sticks, three sides of it. And boards nailed up a tree, thirty years old, for K and D went further than the lawn. Axes and helpers: by_ladder.py.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence

from by_grandmother import beam, grain
from by_ladder import cane, crumbs, land, lead, over, rim
from handtools import hammer, loft, pliers
from kit import ROOT, Tint
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt
from pieces import soft_box
from shape import Array, Asset, Fine, Vec, both, clay, np, plain
from things import line, ridge

SWING = (-3.4, -14.2)
TURN = 0.20
YELLOW = plain("#e2b01e")
PIPE, BARE, STEEL = plain("#8e2a22", "metal"), plain("#7a5038", "metal"), plain("#a4a8aa", "metal")
BAR, REACH, WIDE = 2.12, 1.62, 0.86
"""Height of the top bar, half its length, and how far the feet stand out."""


def worn(m: Fine, a: Vec, b: Vec, r: float, far: bool, seed: int = 0, sides: int = 12) -> None:
    """Pipe that was painted red in 1961 and once more since: rust at its ends and in patches."""
    p = line(a, b, 2 if far else 6)
    ph = np.random.default_rng(seed).uniform(0, 6.28, 2)
    s = np.linspace(0, 1, len(p))
    k = np.clip(0.55 * np.sin(s * 9 + ph[0]) + 0.35 * np.sin(s * 23 + ph[1]) + 1.2 * np.abs(2 * s - 1) ** 6 - 0.2, 0, 1)
    first = len(m.faces)
    m.tube(p, r, "metal", 5 if far else sides, PIPE, caps=False)
    if far:
        return
    n = sides
    for i in range(first, len(m.faces)):  # its colour goes over from ring to ring
        j = (i - first) // n
        c = np.array([np.array(PIPE) * (1 - k[q]) + np.array(BARE) * k[q] for q in (j, j, j + 1, j + 1)])
        m.tints[i] = c


def chain(m: Fine, points: Sequence[Vec], far: bool, tint: Tint, r: float = 0.0095) -> None:
    """Links, two strips waisted in turn."""
    p = clay.smooth(points, 40) if len(points) > 2 else np.asarray(points, float)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = 3 if far else max(4, round(run[-1] / 0.027))
    s = np.linspace(0, run[-1], n)
    q = np.stack([np.interp(s, run, p[:, k]) for k in range(3)], -1)
    m.tube(q, 0.006 if far else np.where(np.arange(n) % 2, r, 0.0034), "metal", 3 if far else 4, tint, caps=False)


def hook(m: Fine, at: Vec) -> None:
    """An eye bolt through the bar and an S under it."""
    x, y, z = at
    m.tube([(x, y, z + 0.03), (x, y, z - 0.045)], 0.006, "metal", 8, STEEL)
    t = np.linspace(0, 2 * np.pi, 13)
    m.tube([(x, y + 0.016 * math.sin(q), z - 0.058 + 0.016 * math.cos(q)) for q in t], 0.0045, "metal", 7, STEEL, caps=False)
    m.tube(clay.smooth([(x - 0.012, y, z - 0.070), (x, y, z - 0.062), (x + 0.012, y, z - 0.076), (x, y, z - 0.092), (x - 0.010, y, z - 0.106), (x, y, z - 0.120), (x + 0.012, y, z - 0.110)], 15), 0.0038, "metal", 7, STEEL)


def back_couple_swing() -> Asset:
    """Two pairs of legs, a bar, room for two. Left the baby's seat on new chains, its paper label still on; right one old chain that hangs, its fellow in the snow with the board. The clamp lamp on the bar shines down on the yellow one."""
    a = Asset("back_couple_swing")
    low = over("couple", *SWING, TURN)
    xs, drop = (-0.92, -0.62), 0.66  # the hooks of the seat, and how high it hangs

    def draw(m: Fine, far: bool) -> None:
        sides = 12
        worn(m, (-REACH - 0.06, 0, BAR), (REACH + 0.06, 0, BAR), 0.030, far, 1, sides)
        for s in (-1, 1):
            x = s * REACH
            for d in (-1, 1):
                y = d * WIDE
                worn(m, (x + s * 0.10, y, float(low(x, y)) - 0.12), (x, d * 0.02, BAR - 0.01), 0.024, far, 3 + s + d, sides)
                if not far:
                    rim(m, (x + s * 0.10, y), 0.05, 0.065, 0.12, far, 5 + s + d, 14)
            worn(m, (x + s * 0.057, -WIDE * 0.52, BAR * 0.48), (x + s * 0.057, WIDE * 0.52, BAR * 0.48), 0.015, far, 8 + s, 10)
            if not far:
                m.lathe([(0.0004, 0.0), (0.024, 0.002), (0.033, 0.012), (0.033, 0.06), (0.030, 0.062)], "metal", 14, (x + s * 0.0, 0, BAR - 0.075), BARE)  # the casting the pipes go into
                m.push((x + s * 0.062, 0, BAR), roll=s * 90)
                m.lathe([(0.031, 0.0), (0.030, 0.012), (0.018, 0.022), (0.0004, 0.025)], "metal", 14, tint=BARE)
                m.pop()
        # Snow on the bar, off again where he has had his hands and his lamp
        for x0, x1 in ((-REACH, -1.22), (0.02, REACH)):
            ridge(m, [(x, 0, BAR + 0.027) for x in np.linspace(x0, x1, 4 if far else 18)], 0.052, 0.055, far, 4)
        # The seat
        top = BAR - 0.12
        for x, sx in zip(xs, (-1, 1)):
            mid = (xs[0] + xs[1]) / 2
            if not far:
                hook(m, (x, 0, BAR))
            for sy in (-1, 1):
                chain(m, [(x, 0, top), (x, sy * 0.03, top - 0.16), (mid + sx * 0.147, sy * 0.105, drop + 0.235)], far, (0.62, 0.62, 0.65, 0))
        m.push(((xs[0] + xs[1]) / 2, 0, drop))
        bucket(m, far)
        m.pop()
        # The other place: old hooks, one chain on, the other end of nothing
        rust = plain("#6a4a38", "metal")
        for x in (0.52, 0.98):
            if not far:
                hook(m, (x, 0, BAR))
        chain(m, [(0.98, 0, top), (0.985, 0.0, 0.62)], far, rust)
        if not far:
            m.tube([(0.985, 0.0, 0.632), (0.985, -0.05, 0.595), (0.985, 0.05, 0.595), (0.985, 0.0, 0.632)], 0.0042, "metal", 6, rust, caps=False)
        # Its board, where he laid it, grey, two dips worn into it; the chain poured beside it
        bx, by = 0.62, -0.56
        z = float(low(bx, by))
        m.push((bx, by, z + 0.012), yaw=24, pitch=3, roll=-2)
        old = (0.62, 0.60, 0.56, 0.3)
        if far:
            m.box((-0.24, -0.09, 0), (0.24, 0.09, 0.03), "wood_raw", old, skip="b")
        else:
            first = len(m.faces)
            u = np.linspace(-0.24, 0.24, 13)
            dip = 0.009 * (np.exp(-(((u + 0.085) / 0.05) ** 2)) + np.exp(-(((u - 0.085) / 0.05) ** 2)))
            rows = [(-0.092, 0.004, 0), (-0.092, 0.024, 0), (-0.086, 0.030, 1), (0.0, 0.0315, 1), (0.086, 0.030, 1), (0.092, 0.024, 0), (0.092, 0.004, 0)]
            v = np.vstack([np.c_[u, np.full(13, y), h - dip * k] for y, h, k in rows])
            m.add(v, [(i * 13 + j, i * 13 + j + 1, (i + 1) * 13 + j + 1, (i + 1) * 13 + j) for i in range(6) for j in range(12)], "wood_raw", old, smooth=True)
            for e, turn in ((0, 1), (12, -1)):
                m.add(v[[i * 13 + e for i in range(7)]], [range(7)[::-turn]], "wood_raw", old)
            grain(m, first, m.world((0, 0, 0)), m.turned((1, 0, 0)))
            for x in (-0.205, 0.205):
                for y in (-0.05, 0.05):
                    m.lathe([(0.0095, 0.0), (0.0085, 0.003), (0.0004, 0.0035)], "metal", 9, (x, y, 0.030), rust)
        m.pop()
        if not far:
            t = np.linspace(0, 1, 60)
            path = np.c_[bx + 0.40 + (0.10 - 0.05 * t) * np.cos(t * 13) + 0.05 * t, by + 0.13 + (0.09 - 0.04 * t) * np.sin(t * 13), np.zeros(60)]
            path[:, 2] = low(path[:, 0], path[:, 1]) + 0.010 + 0.014 * t + 0.006 * np.sin(t * 31)
            chain(m, [tuple(q) for q in path[::4]], far, rust)
            crumbs(m, np.array([(bx - 0.30, by - 0.2, z), (bx + 0.05, by - 0.26, z), (bx + 0.36, by - 0.12, z), (-0.5, -0.5, float(low(-0.5, -0.5))), (-1.1, 0.35, float(low(-1.1, 0.35)))]), np.array((0.022, 0.016, 0.02, 0.025, 0.018)), 4)
            toolbox(m, -1.38, -1.32, max(float(low(-1.38 + u, -1.32 + v)) for u in np.linspace(-0.2, 0.2, 5) for v in np.linspace(-0.17, 0.17, 5)))
        # The lamp: a spun reflector in a spring clamp on the bar, its lead along the bar, down a leg, home under the back door
        m.push((-0.30, -0.005, BAR), yaw=-14)
        tin, hot = plain("#c8cacc", "chrome"), (1.0, 0.74, 0.40, 0.95)
        m.push((0, -0.115, 0.035), pitch=22, roll=38)
        n = 9 if far else 30
        prof = [(0.020, 0.075), (0.028, 0.062), (0.052, 0.052), (0.082, 0.024), (0.102, -0.022), (0.108, -0.024)]
        m.lathe(prof[::-1] if not far else prof[::-2], "chrome", n, tint=tin)
        m.lathe([(q * 0.985, z_ - 0.001) for q, z_ in (prof if not far else prof[::2])], "lit", n, tint=(1.0, 0.66, 0.32, 0.075))
        m.lathe([(0.0004, -0.012), (0.016, -0.008), (0.029, 0.012), (0.026, 0.032), (0.014, 0.052)], "lit", 6 if far else 18, tint=hot)
        m.lathe([(0.0205, 0.072), (0.021, 0.125), (0.015, 0.135), (0.0004, 0.136)], "plastic", 6 if far else 16, tint=plain("#1c1c1e"))
        m.pop()
        if not far:
            for s in (-1, 1):  # two jaws over the pipe, a spring between their handles
                q = [(0, -0.018 + s * 0.006, 0.10), (0, -0.012 + s * 0.026, 0.058), (0, s * 0.034, 0.018), (0, s * 0.032, -0.014), (0, s * 0.018, -0.030)]
                p = clay.smooth(q, 13)
                for d in (0, 1):
                    v = np.vstack([p + (-0.013, 0, 0), p + (0.013, 0, 0)])
                    m.add(v, [(i, i + 1, 14 + i, 13 + i)[:: 1 if d else -1] for i in range(12)], "metal", STEEL, smooth=True)
            m.tube([(0, -0.018 + 0.012 * math.cos(q) * 0.4, 0.074 + 0.010 * math.sin(q)) for q in np.linspace(0, 12, 26)], 0.0018, "metal", 5, STEEL, caps=False)
            m.tube(clay.smooth([(0, -0.02, 0.095), (0.0, -0.06, 0.125), (-0.03, -0.115, 0.13)], 8), 0.0055, "metal", 7, STEEL)
        m.pop()
        cord = "#d0cabc"
        end = (REACH + 0.05, -0.36, 1.28)
        way = [(-0.33, -0.15, BAR + 0.16), (-0.24, -0.09, BAR + 0.10), (-0.16, -0.032, BAR + 0.01), (0.05, -0.036, BAR - 0.012), (0.5, -0.034, BAR + 0.006), (1.0, -0.036, BAR - 0.008), (1.5, -0.036, BAR - 0.012), (REACH + 0.034, -0.10, 1.86), end, (REACH + 0.12, -0.62, 0.70), (REACH + 0.155, -0.80, 0.22), (REACH + 0.22, -0.98, float(low(REACH + 0.22, -0.98)) + 0.012)]
        m.tube(clay.smooth(way, 10 if far else 64), 0.0042 if not far else 0.007, "rubber", 3 if far else 5, plain(cord, "rubber"), caps=False)
        # Over the lawn, up the kitchen's steps at their edge, over the sill of the open door and to the socket behind it
        lead(m, [(REACH + 0.22, -0.98), (2.6, -2.2), *(own(x, z) for x, z in ((0.1, -11.4), (0.60, -9.95), (0.70, -9.36)))], low, far, cord, 0.0042, 0.04, 5)
        base = float(land("couple", *SWING))
        up = [(0.70, -9.36, float(land("couple", 0.70, -9.36)) + 0.008), (0.745, -9.13, 0.12), (0.775, -9.07, 0.287), (0.79, -8.86, 0.298), (0.80, -8.80, 0.43), (0.812, -8.75, 0.560), (0.83, -8.25, 0.558), (0.872, -7.83, 0.553), (0.882, -7.64, 0.532), (0.80, -7.565, 0.527),
              (0.68, -7.50, 0.527), (0.635, -7.20, 0.527), (0.630, -6.95, 0.540), (0.628, -6.90, 0.66), (0.632, -6.90, 0.815)]
        m.tube(clay.smooth([(*own(x, z), h - base) for x, z, h in up], 12 if far else 56), 0.0042 if not far else 0.007, "rubber", 3 if far else 5, plain(cord, "rubber"), caps=False)
        if not far:
            m.push((*own(0.622, -6.90), 0.82 - base), yaw=-math.degrees(TURN))
            m.bevel_box((-0.012, -0.012, -0.014), (0.014, 0.012, 0.014), 0.004, "rubber", plain(cord, "rubber"))
            m.pop()
    both(a, draw, 0)
    a.lamp("figure", (-0.45, -0.18, BAR - 0.02), 0.34, (1, 0.50, 0.17), 0.05)
    for s in (-1, 1):
        for d in (-1, 1):
            a.solid_circle((s * (REACH + 0.09), d * (WIDE - 0.05)), 0.05, 2.0)
    a.solid_circle(((xs[0] + xs[1]) / 2, 0), 0.20, 1.0)
    a.sound("back_chain", (0.98, 0, 1.4))
    return a


def own(x: float, z: float) -> tuple[float, float]:
    """A place of the lot in the swing's axes."""
    dx, dy = x - SWING[0], -(z - SWING[1])
    c, s = math.cos(TURN), math.sin(TURN)
    return dx * c + dy * s, -dx * s + dy * c


def bucket(m: Fine, far: bool) -> None:
    """A baby's seat, blown out of yellow plastic: a deep tub with two holes for its legs and a bar across. z 0 is the seat's lowest point; its front to -y."""
    n = 14 if far else 44
    t = np.arange(n + 1) / n * 2 * np.pi
    # Lines round it, half widths across and along, and how high: the back stands higher than the front
    shell = [(0.050, 0.045, 0.004), (0.105, 0.090, 0.012), (0.132, 0.116, 0.050), (0.140, 0.124, 0.115), (0.150, 0.132, 0.185), (0.158, 0.140, 0.215), (0.163, 0.146, 0.219), (0.158, 0.141, 0.214), (0.136, 0.119, 0.18), (0.127, 0.110, 0.11), (0.119, 0.103, 0.055), (0.085, 0.072, 0.026)]
    p = 2.6
    sq = lambda c: np.sign(c) * np.abs(c) ** (2 / p)
    back = lambda y, z: 0.105 * np.clip(z / 0.2, 0, 1) ** 2 * (0.5 + 0.5 * np.tanh(5 * y - 0.25))
    rows = []
    for a, b, z in (shell if not far else shell[1::2]):
        x, y = a * sq(np.cos(t)), b * sq(np.sin(t))
        rows.append(np.c_[x, y, z + back(y / 0.14, z)])
    v, k = np.vstack(rows), n + 1
    # Holes for the legs, in front, left and right of a strut
    out = 1 if far else 7

    def hole(i: int, j: int) -> bool:
        if far or not (1 <= i <= 2 or 8 <= i <= 9):
            return False
        q = (t[j] + t[j + 1]) / 2
        return any(abs(q - c) < 0.42 for c in (1.5 * np.pi - 0.62, 1.5 * np.pi + 0.62))
    f = [(i * k + j, i * k + j + 1, (i + 1) * k + j + 1, (i + 1) * k + j) for i in range(len(rows) - 1) for j in range(n) if not hole(i, j)]
    shade = np.repeat([1.0 if i < out else 0.8 for i in range(len(rows))], k)[:, None]
    m.add(v, f, "plastic", np.c_[np.clip(np.array(YELLOW[:3]) * shade, 0, 1), np.zeros(len(v))], smooth=True)
    m.add(rows[0][:-1], [range(n)[::-1]], "plastic", YELLOW)
    m.add(rows[-1][:-1], [range(n)], "plastic", tuple(q * 0.75 for q in YELLOW[:3]) + (0.0,))
    if far:
        return
    # What closes the wall round each hole: a rounded lip from the outer skin to the inner one
    for c in (1.5 * np.pi - 0.62, 1.5 * np.pi + 0.62):
        js = [j for j in range(n) if abs((t[j] + t[j + 1]) / 2 - c) < 0.42]
        j0, j1 = js[0], js[-1] + 1
        a_, b_ = (v[[i0 * k + j for j in range(j0, j1 + 1)] + [i1 * k + j for j in range(j1, j0 - 1, -1)]] for i0, i1 in ((1, 3), (10, 8)))
        q = len(a_)
        e = (a_ + b_) / 2
        e = e + (e - e.mean(0)) * -0.05
        w = np.vstack([a_, e, b_])
        faces = [(r * q + i, r * q + (i + 1) % q, (r + 1) * q + (i + 1) % q, (r + 1) * q + i) for r in range(2) for i in range(q)]
        mid = (a_.mean(0) + b_.mean(0)) / 2
        s = w[list(faces[0])]
        if np.cross(s[1] - s[0], s[2] - s[0]) @ (mid - s.mean(0)) < 0:
            faces = [g[::-1] for g in faces]
        m.add(w, faces, "plastic", tuple(x * 0.92 for x in YELLOW[:3]) + (0.0,), smooth=True)
    # The bar that keeps it in, on its two ropes; ears for the chains
    m.tube([(-0.150, -0.098, 0.272), (-0.05, -0.128, 0.275), (0.05, -0.128, 0.275), (0.150, -0.098, 0.272)], 0.0145, "plastic", 14, tuple(min(1, x * 1.05) for x in YELLOW[:3]) + (0.0,))
    for sx in (-1, 1):
        for sy in (-1, 1):
            z = 0.215 + float(back(np.array(sy * 0.75), 0.215))
            m.push((sx * 0.147, sy * 0.105, z), yaw=0)
            soft_box(m, (-0.017, -0.017, -0.02), (0.017, 0.017, 0.022), 0.008, "plastic", YELLOW, steps=1)
            m.pop()
    # The shop's label, on a thread, turned over by the wind
    m.tube([(0.158, 0.02, 0.23), (0.176, 0.015, 0.16)], 0.0008, "cloth_plain", 3, plain("#e0dccc", "cloth_plain"), caps=False)
    m.push((0.178, 0.014, 0.125), yaw=66, roll=7)
    for s in (1, -1):
        m.poly([(-0.019, -0.0004 * s, -0.036), (0.019, -0.0004 * s, -0.036), (0.019, -0.0004 * s, 0.036), (-0.019, -0.0004 * s, 0.036)][::s], "paper", plain("#e0dccc", "paper"))
    m.poly([(-0.013, -0.0009, 0.004), (0.013, -0.0009, 0.004), (0.013, -0.0009, 0.020), (-0.013, -0.0009, 0.020)], "paper", plain("#c89a20", "paper"))
    m.pop()


def toolbox(m: Fine, x: float, y: float, z: float) -> None:
    """His father's, of steel, open: pliers, a hammer, spanners, and a paper bag of new hooks beside it."""
    m.push((x, y, z + 0.004), yaw=-34)
    grey, inner = plain("#4a5f6e", "metal"), plain("#2c3a44", "metal")
    w, d, h = 0.215, 0.095, 0.13
    for q, s in ((0.0, 1), (0.003, -1)):
        pts = [(-w + q, -d + q), (w - q, -d + q), (w - q, d - q), (-w + q, d - q)]
        for i in range(4):
            (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % 4]
            m.poly([(x0, y0, 0), (x1, y1, 0), (x1, y1, h), (x0, y0, h)][::s], "metal", grey if s > 0 else inner)
    m.poly([(-w, -d, 0.02), (w, -d, 0.02), (w, d, 0.02), (-w, d, 0.02)], "metal", inner)
    m.tube([(-w, -d, h), (w, -d, h), (w, d, h), (-w, d, h), (-w, -d, h)], 0.0028, "metal", 5, grey, caps=False)
    m.push((0, d, h), pitch=-104)  # its lid thrown back
    m.box((-w, 0, -0.002), (w, 2 * d, 0.0), "metal", grey)
    for s in (-1, 1):
        m.box((min(s * w, s * (w - 0.003)), 0, 0), (max(s * w, s * (w - 0.003)), 2 * d, 0.028), "metal", grey)
    m.pop()
    for i, (tx, tz, roll) in enumerate(((0.115, 0.018, 90), (-0.02, 0.018, 97))):
        m.push((tx, 0.055 * i, tz), yaw=(4, -5)[i], pitch=-90, roll=0)
        m.push(roll=roll)
        (lambda: hammer(m, 0.30), lambda: pliers(m, 0.18, "#a82820"))[i]()
        m.pop()
        m.pop()
    m.push((0.30, -0.08, 0.012), yaw=30)
    bag = plain("#a98a60", "paper")
    loft(m, [((0, 0, q), (a, 0, 0), (0, b, 0), 4) for q, a, b in ((0.0, 0.042, 0.028), (0.03, 0.046, 0.030), (0.075, 0.044, 0.020), (0.105, 0.045, 0.006))], "paper", bag, 14)
    m.pop()
    for i, (hx, hy) in enumerate(((0.26, -0.19), (0.31, -0.21))):
        m.push((hx, hy, 0.017), yaw=50 * i, pitch=88)
        m.tube(clay.smooth([(-0.012, 0, 0.022), (0, 0, 0.030), (0.012, 0, 0.016), (0, 0, 0.0), (-0.010, 0, -0.014), (0, 0, -0.028), (0.012, 0, -0.018)], 13), 0.0038, "metal", 6, STEEL)
        m.pop()
    m.pop()


FINGERS = (((-0.030, 0.048), (-0.047, 0.103), 0.0100), ((-0.007, 0.056), (-0.012, 0.122), 0.0105), ((0.016, 0.054), (0.023, 0.113), 0.0100), ((0.037, 0.044), (0.053, 0.085), 0.0088), ((-0.060, 0.002), (-0.086, 0.040), 0.0120))
"""Of a man's right hand pressed flat, its palm at the origin: from, to, half as thick as the finger is."""


def hand(at: Sequence[float], turn: float, k: float, mirror: int = 1) -> list[tuple[Array, Array]]:
    """The hollows it leaves, a palm and five fingers that do not touch: for each its rim and, a little inside, the edge of its floor, seen from above. `k` 1 is a man's (0.19 m long)."""
    c, s = math.cos(turn), math.sin(turn)
    wall = 0.0034 * k**0.5
    out = []
    t = np.arange(26) / 26 * 2 * np.pi
    palm = oval(0, -0.004, 0.0435, 0.045, 26, 0.74) * (1 - 0.10 * np.clip(-np.sin(t), 0, 1)[:, None] * (1, 0))  # narrower at its heel
    out.append((palm * k, (palm * (1 - wall / k / 0.044)) * k))
    for p, q, r in FINGERS:
        p, q = np.array(p), np.array(q)
        w = math.atan2(q[1] - p[1], q[0] - p[0])
        t = np.r_[np.linspace(-np.pi / 2, np.pi / 2, 8), np.linspace(np.pi / 2, np.pi * 1.5, 8)] + w
        ends, out_ = np.where((np.arange(16) < 8)[:, None], q, p) * k, np.c_[np.cos(t), np.sin(t)]
        out.append((ends + r * k * out_, ends + (r * k - wall) * out_))
    lay_ = lambda v: np.stack([(v[:, 0] * c * mirror - v[:, 1] * s) + at[0], (v[:, 0] * s * mirror + v[:, 1] * c) + at[1]], -1)[::mirror]
    return [(lay_(u), lay_(v)) for u, v in out]


def pressed(m: Fine, rings: Sequence[Array], hands: Sequence[list[tuple[Array, Array]]], high: Callable[[Array, Array], Array], deep: float, mat: str, tint: Sequence[float], dark: Sequence[float], cell: float) -> None:
    """A surface with hands pressed into it: `rings` from its outline inward, all of them round, `high` how high it lies, `deep` how far the hollows go down, `dark` the tint of their floors, so that they read without light from the side."""
    pts, edges, low_, floor = [], [], [], []

    def loop(v: Array, down: float, dim: float) -> None:
        n, k = len(v), len(pts)
        pts.extend(map(tuple, v))
        edges.extend((k + i, k + (i + 1) % n) for i in range(n))
        low_.extend([down] * n)
        floor.extend([dim] * n)
    for r in rings:
        loop(r, 0.0, 0.0)
    for one in hands:
        for u, v in one:
            loop(u, 0.0, 0.25)
            loop(v, deep, 1.0)
    # Between them corners in even steps: on the page light lies on corners, and is stretched over whatever has none
    have, last = np.array(pts), rings[-1]
    x0, y0, x1, y1 = *rings[0].min(0), *rings[0].max(0)
    gx, gy = np.meshgrid(np.linspace(x0, x1, max(2, round((x1 - x0) / cell)) + 1), np.linspace(y0, y1, max(2, round((y1 - y0) / cell)) + 1))
    d = np.roll(last, -1, 0) - last
    for q in np.c_[gx.ravel(), gy.ravel()]:
        e = q - last
        if (d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0] > 0).all() and np.hypot(*(have - q).T).min() > cell * 0.42:
            pts.append(tuple(q))
            low_.append(0.0)
            floor.append(0.0)
    v, _, faces, own, *_ = delaunay_2d_cdt([Vector(p) for p in pts], edges, [], 0, 1e-6, True)
    v = np.array([tuple(p) for p in v])
    # A corner that fell among a hand's own is on its floor or its wall as the loops say
    down, k = np.array([low_[o[0]] if o else 0.0 for o in own]), np.array([floor[o[0]] if o else 0.0 for o in own])[:, None]
    z = high(v[:, 0], v[:, 1]) - down
    turn = lambda g: g if np.cross(v[g[1]] - v[g[0]], v[g[2]] - v[g[0]]) > 0 else g[::-1]
    c = np.asarray(tint) * (1 - k) + np.asarray(dark) * k
    parts: dict[int, list] = {0: [], 1: [], 2: []}  # face, walls, floors: each shaded by itself, or a palm looks like a ball
    for g in faces:
        parts[2 if (down[list(g)] > 0).all() else int((down[list(g)] > 0).any())].append(turn(tuple(g)))
    for some in parts.values():
        used, to = np.unique(np.array(some), return_inverse=True)
        m.add(np.c_[v, z][used], [tuple(g) for g in to.reshape(-1, 3)], mat, c[used], v[used], smooth=True)


def letter(m: Fine, which: str, at: Sequence[float], tall: float, z: float) -> None:
    """Scratched into the concrete with a nail while it was wet."""
    w, r = 0.62 * tall, 0.0042
    arc = [(0.0, tall), *((w * math.sin(q) ** 0.8, tall / 2 + tall / 2 * math.cos(q)) for q in np.linspace(0.35, math.pi - 0.35, 9)), (0.0, 0.0)]
    for line_ in {"K": ([(0, 0), (0, tall)], [(w, tall), (0.012, 0.44 * tall)], [(0.30 * w, 0.58 * tall), (w * 1.05, -0.002)]), "D": ([(0, -0.003), (0, tall + 0.004)], arc)}[which]:
        p = np.array(line_, float) + (at[0] - w / 2, at[1])
        d = np.gradient(p, axis=0)
        n = np.c_[-d[:, 1], d[:, 0]] / np.linalg.norm(d, axis=1)[:, None]
        k = len(p)
        v = np.vstack([np.c_[p + n * r, np.full(k, z)], np.c_[p - n * r, np.full(k, z)]])
        m.add(v, [(k + i, k + i + 1, i + 1, i) for i in range(k - 1)], "concrete", (0.17, 0.155, 0.135, 0), v[:, :2])


def oval(cx: float, cy: float, w: float, d: float, n: int, square: float) -> Array:
    t = np.arange(n) / n * 2 * np.pi
    c, s = np.cos(t), np.sin(t)
    return np.c_[cx + w * np.sign(c) * np.abs(c) ** square, cy + d * np.sign(s) * np.abs(s) ** square]


def back_couple_slab() -> Asset:
    """Laid by the steps when the house was new: K and D, one hand each, their letters under them. Somebody has swept it clear tonight and patted the snow flat beside it; and two have knelt down there and pressed theirs into it. His flashlight is tied to one of the garden's sticks, for both needed their hands."""
    a = Asset("back_couple_slab")
    w, d = 0.40, 0.30
    low = over("couple", 3.0, -10.1, 0.05)
    e = np.linspace(-1, 1, 9)
    top = float(max(low(x * (w + 0.09), y * (d + 0.09)) for x in e for y in e)) + 0.014
    """The stone's face: over the snow's own height everywhere, or the lawn would show through."""
    patted = lambda x, y: low(x, y) + 0.088 + 0.0025 * np.sin(17 * x + 1) * np.sin(13 * y)
    middle = (0.0, 0.590)
    lens, aim = np.array((-0.540, 0.400, 0.640)), np.array((0.02, 0.20, 0.06))

    def draw(m: Fine, far: bool) -> None:
        stone = (0.56, 0.53, 0.48, 0.0)
        if far:
            m.box((-w, -d, -0.05), (w, d, top), "concrete", stone, skip="b")
            return
        # The stone reaches under the snow round it, which ends on it in crumbs
        kids = [hand((-0.150, 0.015), 0.10, 0.76), hand((0.150, 0.005), -0.08, 0.66, -1)]
        pressed(m, [oval(0, 0, w + 0.085, d + 0.085, 44, 0.3), oval(0, 0, w - 0.01, d - 0.01, 44, 0.3)], kids, lambda x, y: np.full(np.shape(x), top), 0.010, "concrete", stone, (0.20, 0.185, 0.165, 0), 0.048)
        letter(m, "K", (-0.150, -0.160), 0.072, top + 0.0012)
        letter(m, "D", (0.150, -0.160), 0.072, top + 0.0012)
        # Swept off it all round: over 5 cm of the lawn, or the page takes it for crumbs (solids.ts, `bank`)
        n = 64
        t = np.arange(n + 1) / n * 2 * np.pi
        wave = 1 + 0.12 * np.sin(5 * t + 1) + 0.08 * np.sin(11 * t + 2) + 0.05 * np.sin(23 * t)
        c, s = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.3, np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 0.3
        rows = []
        for out, h in ((-0.004, None), (0.012, 0.050), (0.036, 0.082), (0.070, 0.096), (0.115, 0.082), (0.175, 0.046), (0.25, 0.012), (0.33, -0.03)):
            q = out * (1 + 0.22 * np.sin(3 * t + 0.7) * (out > 0.1)) + 0.007 * np.sin(9 * t) * (0 < out < 0.05)
            x, y = (w + q) * c, (d + q) * s
            rows.append(np.stack([x, y, np.full(n + 1, top - 0.003) if h is None else np.maximum(low(x, y) + h * (wave if h > 0 else 1), top - 0.003 if out < 0.05 else -9)], -1))
        v = np.vstack(rows)
        m.add(v, [(i * (n + 1) + j, (i + 1) * (n + 1) + j, (i + 1) * (n + 1) + j + 1, i * (n + 1) + j + 1) for i in range(len(rows) - 1) for j in range(n)], "snow", uv=v[:, :2], smooth=True)
        # Patted flat, and theirs
        big = [hand((middle[0] - 0.105, middle[1] - 0.030), 0.07, 1.0, -1), hand((middle[0] + 0.105, middle[1] - 0.040), -0.05, 0.88)]
        rings = [oval(*middle, 0.245 + g, 0.150 + g, 40, 0.55) for g in (0.115, 0.055, 0.022, 0.0)]
        way = lambda x, y: np.interp(((np.abs(x - middle[0]) / 0.245) ** 3.6 + (np.abs(y - middle[1]) / 0.150) ** 3.6) ** (1 / 3.6), (1.0, 1.10, 1.28, 1.62), (0.0, 0.010, 0.045, 0.125))
        pressed(m, rings, big, lambda x, y: patted(x, y) - way(x, y), 0.012, "snow", (0.5, 0.5, 0.5, 0), (0.20, 0.225, 0.5, 0), 0.045)
        # The light
        cane(m, (lens[0] - 0.035, lens[1] + 0.030, -0.12), (lens[0] - 0.055, lens[1] + 0.018, lens[2] + 0.11), 0.0085, far)
        way_ = (aim - lens) / np.linalg.norm(aim - lens)
        m.push(tuple(lens - way_ * 0.057), yaw=math.degrees(math.atan2(way_[1], way_[0])), roll=math.degrees(math.acos(way_[2])))
        red, steel = plain("#a8241e"), plain("#b8babc", "chrome")
        m.lathe([(0.0004, -0.118), (0.0150, -0.116), (0.0165, -0.110), (0.0165, 0.012), (0.0185, 0.016)], "plastic", 18, tint=red)
        m.lathe([(0.0185, 0.016), (0.0290, 0.040), (0.0295, 0.056), (0.0268, 0.057)], "chrome", 24, tint=steel)
        m.lathe([(0.0268, 0.057), (0.0262, 0.053), (0.0004, 0.052)], "lit", 20, tint=(1.0, 0.72, 0.38, 0.55))
        for z in (-0.052, -0.044, -0.036):  # string, thrice round it and the stick
            q = np.linspace(0, 2 * np.pi, 13)
            m.tube(np.c_[-0.006 + 0.0265 * np.cos(q), 0.004 + 0.0200 * np.sin(q), np.full(13, z)], 0.0022, "cloth_plain", 4, plain("#e2dcc8", "cloth_plain"), caps=False)
        m.pop()
    both(a, draw, 0)
    a.lamp("figure", tuple(lens + (aim - lens) / np.linalg.norm(aim - lens) * 0.03), 0.05, (1, 0.52, 0.20), 0.03)
    return a


PLOT = (3.8, 7.4, -12.6, -15.0)
"""Their garden, or their room: from and to, x and z."""


def back_couple_plot() -> Asset:
    """Three sticks with a string round them, a packet of seeds over each: sunflowers, beans, something blue. The fourth lies there with the mallet, the ball of string has rolled off."""
    a = Asset("back_couple_plot")
    mx, mz = (PLOT[0] + PLOT[1]) / 2, (PLOT[2] + PLOT[3]) / 2
    low = over("couple", mx, mz)
    hx, hy = (PLOT[1] - PLOT[0]) / 2, (PLOT[2] - PLOT[3]) / 2
    posts = [(hx, -hy), (hx, hy), (-hx, hy)]
    last = (-hx, -hy)

    def packet(m: Fine, hue: str, kind: int, far: bool) -> None:
        """Paper, pulled over the stick's end, its picture to the front."""
        if far:
            m.box((-0.035, -0.006, 0), (0.035, 0.006, 0.105), "paper", plain(hue, "paper"), skip="b")
            return
        first = [(-0.037, 0), (0.037, 0), (0.037, 0.108), (-0.037, 0.108)]
        for s in (1, -1):
            fn = lambda u, v, s=s: np.stack([s * (0.037 - 0.074 * (1 - u)) if s > 0 else 0.037 - 0.074 * u, -s * 0.0085 * np.sin(np.pi * u) * (1 - 0.6 * v), 0.108 * v], -1)
            m.grid(fn, 6, 2, "paper", plain("#e4dcc4", "paper"))
        y = -0.0098
        m.poly([(-0.028, y, 0.030), (0.028, y, 0.030), (0.028, y, 0.098), (-0.028, y, 0.098)], "paper", plain(hue, "paper"))
        ink = lambda pts, c, d: m.poly([(x, y - 0.0006 * d, z) for x, z in pts], "paper", plain(c, "paper"))
        ring = lambda x, z, r, n=12: [(x + r * math.cos(q), z + r * math.sin(q)) for q in np.arange(n) / n * 2 * np.pi]
        if kind == 0:
            for k in range(11):
                q = k / 11 * 2 * np.pi
                ink([(0.006 * math.cos(q - 0.4), 0.068 + 0.006 * math.sin(q - 0.4)), (0.022 * math.cos(q), 0.068 + 0.022 * math.sin(q)), (0.006 * math.cos(q + 0.4), 0.068 + 0.006 * math.sin(q + 0.4))], "#e8b428", 1)
            ink(ring(0, 0.068, 0.0095), "#5a3418", 2)
        elif kind == 1:
            for x, z in ((-0.012, 0.045), (0.002, 0.052), (0.014, 0.043)):
                ink([(x - 0.004, z), (x + 0.003, z - 0.006), (x + 0.008, z + 0.034), (x + 0.002, z + 0.038)], "#4a8a34", 1)
        else:
            for x, z in ((-0.012, 0.055), (0.010, 0.050), (0.000, 0.078), (0.014, 0.082), (-0.015, 0.084)):
                ink(ring(x, z, 0.0085, 8), "#d8dcf0", 1)
                ink(ring(x, z, 0.003, 6), "#e8c840", 2)
        del first

    def draw(m: Fine, far: bool) -> None:
        wood = (1.0, 0.84, 0.60, 0.0)
        for i, (x, y) in enumerate(posts):
            z = float(low(x, y))
            m.push((x, y, z), yaw=(12, -8, 20)[i], pitch=(2, -3, 1)[i], roll=(-2, 2, 3)[i])
            beam(m, (0, 0, -0.15), (0, 0, 0.52), 0.024, 0.024, far, wood, (0, 1, 0))
            m.push((0, -0.003, 0.445))
            packet(m, ("#3a6aa8", "#d8c088", "#3a4a8e")[i], i, far)
            m.pop()
            if not far:
                rim(m, (0, 0), 0.03, 0.035, 0.075, far, i, 12)
            m.pop()
        twine = plain("#d8c8a0", "cloth_plain")
        high = 0.27
        pt = [np.array((x, y, float(low(x, y)) + high)) for x, y in posts]
        for p, q in ((pt[0], pt[1]), (pt[1], pt[2])):
            n = 5 if far else 15
            r = line(p, q, n)
            r[:, 2] -= 0.035 * 4 * np.linspace(0, 1, n) * (1 - np.linspace(0, 1, n))
            m.tube(r, 0.0022 if not far else 0.0045, "cloth_plain", 3 if far else 4, twine, caps=False)
        for p in pt if not far else ():
            m.tube([p + (0.018 * math.cos(q), 0.018 * math.sin(q), 0.0012 * q - 0.008) for q in np.linspace(0, 4 * np.pi, 17)], 0.0022, "cloth_plain", 4, twine, caps=False)
        # The third side goes as far as his hand held it, then along the snow to the ball
        x, y = last
        z = float(low(x, y))
        way = [tuple(pt[2]), (-hx + 0.03, hy - 0.8, pt[2][2] - 0.13), (-hx + 0.10, hy - 1.45, float(low(-hx + 0.1, hy - 1.45)) + 0.008), (-hx + 0.02, -hy + 0.35, float(low(-hx, -hy + 0.35)) + 0.006), (-hx + 0.26, -hy + 0.10, float(low(-hx + 0.26, -hy + 0.1)) + 0.008), (-hx + 0.44, -hy - 0.13, float(low(-hx + 0.44, -hy - 0.13)) + 0.03)]
        m.tube(clay.smooth(way, 8 if far else 34), 0.0022 if not far else 0.0045, "cloth_plain", 3 if far else 4, twine, caps=False)
        bx, by = -hx + 0.48, -hy - 0.17
        m.push((bx, by, float(low(bx, by)) + 0.032))
        if far:
            m.lathe([(0.002, -0.04), (0.042, 0), (0.002, 0.04)], "cloth_plain", 8, tint=twine)
        else:  # wound now this way, now that
            m.lathe([(0.0005, -0.040), (0.018, -0.036), (0.033, -0.023), (0.040, -0.004), (0.037, 0.016), (0.024, 0.033), (0.010, 0.039), (0.0005, 0.040)], "cloth_plain", 18, tint=tuple(q * 0.8 for q in twine[:3]) + (0.0,))
            for k in range(7):
                m.push(yaw=51 * k, pitch=(20, 64, -38, 80, -12, 47, -70)[k])
                m.tube([(0.0405 * math.cos(q), 0.0405 * math.sin(q), 0.006 * math.sin(2 * q + k)) for q in np.linspace(0, 2 * np.pi, 21)], 0.0026, "cloth_plain", 3, twine, caps=False)
                m.pop()
        m.pop()
        m.push((x + 0.05, y - 0.02, z + 0.006), yaw=38)
        beam(m, (0, -0.33, 0.012), (0, 0.33, 0.014), 0.024, 0.024, far, wood)
        if not far:
            m.push((0.10, 0.0, 0.034), yaw=-52)  # the mallet
            first = len(m.faces)
            m.push((0, 0.13, 0), roll=90)
            m.lathe([(0.0004, -0.062), (0.030, -0.062), (0.034, -0.057), (0.0365, 0.0), (0.034, 0.057), (0.030, 0.062), (0.0004, 0.062)], "wood_raw", 20, tint=(0.95, 0.74, 0.50, 0.1))
            m.pop()
            del first
            m.tube([(0, 0.13, 0), (0, 0.0, -0.006), (0, -0.16, -0.020)], [0.0115, 0.0125, 0.0145], "wood_raw", 12, (1.0, 0.80, 0.55, 0.1))
            m.pop()
        m.pop()
    both(a, draw, 0)
    return a


TREE = (-10.625, -19.770)
"""A maple of the plan; back_couple_rungs stands where it stands, turned as it is."""


def trunk() -> tuple[Callable[[float], tuple[Array, float]], float, float]:
    """The middle and the radius of its trunk at a height over the snow, in the tree's own axes; its turn in the lot; and how high the snow lies there."""
    plan = json.loads((ROOT / "plan/plan.json").read_text())
    lot = next(o for o in plan["lots"] if o["name"] == "couple")
    c, s = math.cos(lot["yaw"]), math.sin(lot["yaw"])
    spot = (lot["x"] + TREE[0] * c + TREE[1] * s, lot["z"] - TREE[0] * s + TREE[1] * c)
    t = min((t for t in plan["trees"] if t["kind"] == "maple_tall"), key=lambda t: math.hypot(t["x"] - spot[0], t["z"] - spot[1]))
    snow = float(land("couple", *TREE)) - (t["y"] - lot["y"])
    d = np.load(ROOT / "out/kit/maple_tall.npz")
    v = d["near_pos"].astype(float) * t["scale"]

    def fn(h: float) -> tuple[Array, float]:
        z = h + snow
        q = v[(np.abs(v[:, 2] - z) < 0.16) & (np.hypot(v[:, 0], v[:, 1]) < 0.9)][:, :2]
        mid = np.median(q, 0)
        q = q[np.hypot(*(q - mid).T) < 0.34]
        mid = (q.min(0) + q.max(0)) / 2
        return mid, float(np.median(np.hypot(*(q - mid).T)))
    return fn, t["yaw"] - lot["yaw"], snow


def painted(m: Fine, which: str, tall: float) -> None:
    """A letter on the front of a board, in what was left in the tin from the children's hooks (cofit.owners): a brush too wide, one coat."""
    w, r = 0.66 * tall, 0.0080
    arc = [(0.0, tall), *((w * math.sin(q) ** 0.8, tall / 2 + tall / 2 * math.cos(q)) for q in np.linspace(0.35, math.pi - 0.35, 11)), (0.0, 0.0)]
    lines = {"K": ([(0, 0), (0.001, tall)], [(w, tall * 0.98), (0.010, 0.42 * tall)], [(0.28 * w, 0.56 * tall), (w * 1.08, -0.002)]), "D": ([(0, -0.003), (0, tall + 0.004)], arc)}[which]
    for k, line_ in enumerate(lines):
        p = np.array(line_, float) - (w / 2, tall / 2)
        p = np.stack([np.interp(np.linspace(0, 1, 2 * len(p) + 1), np.linspace(0, 1, len(p)), p[:, i]) for i in range(2)], -1)
        d = np.gradient(p, axis=0)
        n = np.c_[-d[:, 1], d[:, 0]] / np.linalg.norm(d, axis=1)[:, None]
        q, wide = len(p), r * (1 + 0.16 * np.sin(np.arange(len(p)) * 2.1 + k))[:, None]
        y = np.full(q, -0.0229 - 0.0002 * k)
        a_, b_ = p + n * wide, p - n * wide
        m.add(np.vstack([np.c_[a_[:, 0], y, a_[:, 1]], np.c_[b_[:, 0], y, b_[:, 1]]]), [(q + i, q + i + 1, i + 1, i) for i in range(q - 1)], "plastic", plain("#d8d0b4" if which == "K" else "#86b0c4"))


def camp_light(m: Fine, a: Asset, far: bool) -> None:
    """Hangs from its bail at the origin: a lantern for camping, on batteries, one of their three; a frosted chimney between a foot and a cap of yellow plastic."""
    n, dark = 10 if far else 30, plain("#1d1d20")
    if not far:
        t = np.linspace(0, math.pi, 17)
        m.tube(np.c_[0.050 * np.cos(t), 0 * t, -0.052 + 0.052 * np.sin(t)], 0.0021, "metal", 7, STEEL)
    m.lathe([(0.0004, -0.040), (0.024, -0.041), (0.043, -0.050), (0.050, -0.058), (0.051, -0.072), (0.045, -0.076)][::-1], "plastic", n, tint=YELLOW)
    m.lathe([(0.041, -0.176), (0.0425, -0.150), (0.0425, -0.100), (0.040, -0.076)], "lit", n, tint=(1.0, 0.72, 0.38, 0.42))
    m.lathe([(0.0004, -0.250), (0.052, -0.250), (0.055, -0.246), (0.055, -0.190), (0.050, -0.180), (0.040, -0.176)], "plastic", n, tint=YELLOW)
    if far:
        return
    for q in np.arange(4) / 4 * 2 * math.pi + 0.4:  # the bars that keep a branch off the glass
        c, s = math.cos(q), math.sin(q)
        m.tube([(0.049 * c, 0.049 * s, -0.180), (0.0515 * c, 0.0515 * s, -0.128), (0.049 * c, 0.049 * s, -0.072)], 0.0026, "plastic", 7, dark, caps=False)
    m.push((0, -0.0548, -0.215), pitch=90)
    m.lathe([(0.011, 0.0), (0.0105, 0.006), (0.0004, 0.007)], "plastic", 16, tint=dark)
    m.pop()
    a.lamp("figure", (0, -0.10, -0.120), 0.16, (1, 0.56, 0.22), 0.05)


def back_couple_rungs() -> Asset:
    """Bits of board nailed up the trunk one over the other by somebody not yet tall, further apart the higher he got, a letter on each, K, D, K, D; one hangs by one nail. Where the tree divides two planks are left of a floor. The two of tonight have been as far as this and left a lantern on the fourth."""
    a = Asset("back_couple_rungs")
    at, yaw, _ = trunk()
    # From the tree to the lawn, in its own axes
    d = np.array((8.0, -10.0)) / math.hypot(8, 10)
    c, s = math.cos(yaw), math.sin(yaw)
    d = np.array((d[0] * c + d[1] * s, -d[0] * s + d[1] * c))
    side = np.array((-d[1], d[0]))

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(61)
        for i, h in enumerate((0.42, 0.74, 1.07, 1.42, 1.80, 2.20)):
            mid, r = at(h)
            p = mid + d * (r + 0.008)
            grey = tuple(float(q) for q in np.array((0.74, 0.70, 0.64)) * rng.uniform(0.85, 1.1)) + (0.3,)
            half, tall = float(rng.uniform(0.17, 0.23)), (0.085, 0.07, 0.092, 0.07, 0.085, 0.075)[i]
            fr = np.eye(4)
            fr[:3, :3], fr[:3, 3] = np.stack([np.array((*side, 0)), np.array((*-d, 0)), np.array((0, 0, 1.0))], -1), (*p, h)
            m.frames.append(m.frames[-1] @ fr)
            m.push(roll=(2, -4, 3, 1.5, 56, -3)[i], at=(0.0 if i != 4 else 0.10, 0, 0 if i != 4 else -0.10))
            beam(m, (-half, -0.011, 0), (half, -0.011, 0), 0.022, tall, far, grey)
            if not far:
                from by_grandmother import nail
                for x in (-0.05, 0.05) if i != 4 else (-0.10,):
                    nail(m, (x, -0.0225, float(rng.uniform(-0.015, 0.015))), (0, -1, 0), 0.0055)
                if i in (0, 1, 2, 5):  # whose turn it was
                    painted(m, "KDKD"[(0, 1, 2, 5).index(i)], 0.060)
                if i != 4:
                    ridge(m, [(x, -0.011, tall / 2) for x in np.linspace(-half, half, 9)], 0.026, 0.020, far, i)
            if i == 3:
                m.push((half - 0.030, -0.075, -0.012))
                camp_light(m, a, far)
                m.pop()
                if not far:
                    m.tube([(half - 0.030, -0.018, -0.004), (half - 0.030, -0.070, -0.006), (half - 0.030, -0.082, 0.004)], 0.0030, "metal", 8, STEEL)
            m.pop()
            m.pop()
        # The floor: two planks over a bearer in the fork
        mid, r = at(2.75)
        for k, (off, long, turn) in enumerate(((0.30, 0.62, 4), (0.49, 0.50, -7))):
            q = mid + d * (r * 0.4 + off)
            m.push((*q, 2.80 + 0.004 * k), yaw=math.degrees(math.atan2(side[1], side[0])) + turn)
            beam(m, (-long, 0, 0), (long, 0, 0), 0.15, 0.026, far, (0.70, 0.66, 0.60, 0.3))
            m.snow([(-long, -0.075, 0.013), (long, -0.075, 0.013), (long, 0.075, 0.013), (-long, 0.075, 0.013)], 0.07, 0.012, 0.6 if far else 0.16, 0.01, k)
            m.pop()
        for s_ in (-0.16, 0.16):
            p, q = mid + side * s_ - d * 0.02, mid + side * s_ + d * (r + 0.62)
            beam(m, (*p, 2.755), (*q, 2.755), 0.045, 0.06, far, (0.62, 0.58, 0.52, 0.3))
            p2, q2 = at(2.32)[0] + side * s_ * 0.6 + d * at(2.32)[1] * 0.8, mid + side * s_ + d * (r + 0.40)
            beam(m, (*p2, 2.32), (*q2, 2.735), 0.04, 0.045, far, (0.62, 0.58, 0.52, 0.3))
    both(a, draw, 0)
    return a


ASSETS: list[Callable[[], Asset]] = [back_couple_swing, back_couple_slab, back_couple_plot, back_couple_rungs]
