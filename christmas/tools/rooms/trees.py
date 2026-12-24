"""Trees indoors, garlands and wreaths: needles as fronds cut like fern leaves, dark at the stem and light at the tip, over a dark heart; lights set in among them, ornaments hung where they can be seen."""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
from kit import Asset, Mesh, Tint, srgb
from things import at, ball, dim, glow, slab, star

GOLDEN = math.pi * (3 - math.sqrt(5))
LIGHTS = {
    "multi": ("red", "green", "amber", "blue", "white", "pink"),
    "warm": ("white",),
    "red": ("red", "white"),
    "blue": ("blue", "blue", "green"),
    "amber": ("amber", "orange", "white"),
}


def frond(p: Mesh, root: np.ndarray, way: np.ndarray, long: float, wide: float, tint: Tint, sag: float = 0.12, teeth: int = 4, deep: float = 0.22) -> None:
    """A twig of needles: a saw-edged leaf folded a little along its middle."""
    way = way / np.linalg.norm(way)
    side = np.cross(way, (0, 0, 1.0))
    side /= max(np.linalg.norm(side), 1e-6)
    up = np.cross(side, way)
    s = np.linspace(0, 1, teeth + 1)
    spine = root + np.outer(s * long, way) - np.outer(s**2 * sag * long, (0, 0, 1.0))
    v, t = [*spine], [dim(tint, deep + (1 - deep) * k**1.1) for k in s]
    faces = []
    for i in range(teeth):
        reach = wide / 2 * (1 - 0.55 * s[i]) * (0.75 if i == 0 else 1)
        for sign in (-1, 1):
            tip = spine[i] * 0.35 + spine[i + 1] * 0.65 + way * long * 0.13 + side * sign * reach - up * reach * 0.28
            faces.append((i, len(v), i + 1) if sign < 0 else (i, i + 1, len(v)))
            v.append(tip)
            t.append(dim(tint, 0.75 + 0.55 * s[i]))
    p.add(np.array(v), faces, "needles", np.array(t), smooth=True)


def tree(a: Asset, room: str, rng: np.random.Generator, h: float = 2.05, r: float = 0.68, green: Tint = (0.34, 0.6, 0.5, 0), mat: str = "needles", fronds: int = 225, lights: str = "multi", minis: int = 90, c7: int = 0,
         balls: int = 56, tinsel: int = 4, top: str = "star", lean: float = 1.6, seen: float = -90, stand: float = 0.13, strands: int = 0, skirt: str = "#8c1c20", dyes: Sequence[str] | None = None,
         odd: bool = True, string: int = 60) -> None:
    """At the origin, h high over the floor with its topper. seen: direction (degrees) the viewer is in; its far side is left bare. tinsel: turns of garland. strands: hanging foil icicles.
    lean: degrees off plumb, for no one ever got it straight. top: star, angel, or none."""
    p = a.near
    view = np.array([math.cos(math.radians(seen)), math.sin(math.radians(seen)), 0])
    body = h - stand - 0.17
    if skirt:
        k = 16
        rad = r * 0.72 * (1 + 0.05 * np.sin(np.arange(k) * 2.1))
        an = np.arange(k) / k * 2 * math.pi
        ring = np.c_[rad * np.cos(an), rad * np.sin(an), np.full(k, 0.012)]
        t = srgb(skirt, "cloth_plain")
        p.add(np.vstack([ring, (0, 0, 0.06)]), [(i, (i + 1) % k, k) for i in range(k)], "cloth_plain", np.vstack([np.tile(t, (k, 1)), [dim(t, 0.6)]]), smooth=True)
        out = ring * [1.09, 1.09, 0.4]
        p.add(np.vstack([ring, out]), [(k + i, k + (i + 1) % k, (i + 1) % k, i) for i in range(k)], "wool", (0.9, 0.87, 0.8, 0), smooth=True)
    p.lathe([(0.13, 0.0), (0.11, 0.05), (0.035, 0.07), (0.03, stand + 0.2)], "bark_spruce", 7)
    with at(p, (0, 0, stand), yaw=float(rng.uniform(0, 360)), pitch=0):
        pass
    p.push((0, 0, stand), yaw=seen + 90 + 35, roll=lean)
    turned = p.frames[-1][:3, :3]
    view = np.linalg.solve(turned, p.frames[-2][:3, :3] @ view)
    view[2] = 0
    view /= np.linalg.norm(view)

    def reach(s: float | np.ndarray) -> np.ndarray:  # outline: full low down, a little ragged, thin at the top
        s = np.asarray(s, float)
        return r * (np.clip(1.04 - s, 0, 1) ** 0.86) * (0.86 + 0.14 * np.clip(s / 0.12, 0, 1)) * (1 + 0.045 * np.sin(s * 34 + 1))

    # the dark heart, so nobody sees through it
    p.lathe([(reach(0.0) * 0.35, 0.05), (reach(0.04) * 0.45, 0.09), (reach(0.4) * 0.36, 0.4 * body), (reach(0.8) * 0.22, 0.8 * body), (0.004, 0.97 * body)], mat, 9, tint=dim(green, 0.22 if mat == "needles" else 0.5))
    # Boughs in rough storeys, fewer and shorter toward the top. Two in five lift, the rest hang.
    for i in range(fronds):
        s = 1 - (1 - (i + 0.5) / fronds * 0.985) ** 0.62
        s = min(0.975, round(s * 15 + float(rng.uniform(-0.28, 0.28))) / 15 * 0.55 + s * 0.45)
        ang = i * GOLDEN + float(rng.uniform(-0.2, 0.2))
        out = np.array([math.cos(ang), math.sin(ang), 0])
        if out @ view < -0.35 and s < 0.93:
            continue
        big = float(reach(s))
        long = max(0.13, min(0.42, big * 0.8)) * float(rng.uniform(0.85, 1.15))
        lift = rng.random() < 0.3
        way = out + (0, 0, float(rng.uniform(0.0, 0.5)) if lift else float(rng.uniform(-1.15, -0.35)))
        way += np.cross((0, 0, 1), out) * float(rng.uniform(-0.45, 0.45))
        way /= np.linalg.norm(way)
        tip = out * big * float(rng.uniform(0.9, 1.1)) + (0, 0, s * body + 0.03)
        shade = float(rng.uniform(0.72, 1.3))
        t = (min(1, green[0] * shade * float(rng.uniform(0.8, 1.3))), min(1, green[1] * shade), min(1, green[2] * shade * float(rng.uniform(0.8, 1.15))), 0)
        frond(p, tip - way * long, way, long, 0.07 + long * 0.42, t, 0.1 if lift else -0.22, 5, 0.22 if mat == "needles" else 0.62)
    # More on the side one looks at, hanging steeply: boughs that point at the eye hide little of the heart.
    toward = math.atan2(view[1], view[0])
    more = fronds // 6
    for i in range(more):
        s = 0.1 + 0.8 * (i + 0.5) / more
        ang = toward + (((i * 0.618) % 1) * 2 - 1) * 1.05
        out = np.array([math.cos(ang), math.sin(ang), 0])
        big = float(reach(s))
        long = max(0.16, min(0.4, big * 0.75)) * float(rng.uniform(0.9, 1.15))
        way = out * 0.62 + np.cross((0, 0, 1), out) * float(rng.uniform(-0.55, 0.55)) + (0, 0, -1.0)
        way /= np.linalg.norm(way)
        frond(p, out * big * 0.82 + (0, 0, s * body + 0.02) - way * long, way, long, 0.09 + long * 0.5, dim(green, float(rng.uniform(0.7, 1.15))), -0.2, 5, 0.3 if mat == "needles" else 0.62)
    # the leader
    for ang in (0.3, 2.4, 4.5):
        frond(p, np.array([0, 0, body * 0.9]), np.array([math.cos(ang) * 0.22, math.sin(ang) * 0.22, 1.0]), body * 0.12 + 0.03, 0.1, green, 0, 3)

    def place(n: int, phase: float, lo: float = 0.03, hi: float = 0.95) -> list[tuple[float, np.ndarray]]:
        got = []
        for i in range(n * 2):
            s = lo + (hi - lo) * (1 - math.sqrt(1 - (i + 0.5) / (n * 2)))
            ang = i * GOLDEN + phase + float(rng.uniform(-0.25, 0.25))
            out = np.array([math.cos(ang), math.sin(ang), 0])
            if out @ view > -0.3:
                got.append((min(hi, max(lo, s + float(rng.uniform(-0.02, 0.02)))), out))
        return got

    # Lights: wound round by hand, so they bunch in places; most a little inside the needles, which then glow round them.
    names = LIGHTS[lights]
    for i, (s, out) in enumerate(place(int(minis * 0.62), 0.7, 0.02, 0.97)):
        q = out * float(reach(s)) * float(rng.uniform(0.97, 1.1)) + (0, 0, s * body + 0.03)
        d = out * 0.7 + rng.normal(0, 0.5, 3) + (0, 0, 0.35)
        a.bulb("mini", str(names[i % len(names)]), q, d, string=string, dead=bool(rng.random() < 0.03), blink=int(rng.random() < 0.1), clear=lights == "warm")
    big_ones = ("red", "green", "amber", "blue", "orange")
    for i, (s, out) in enumerate(place(int(c7 * 0.62), 2.2, 0.03, 0.9)):
        a.bulb("c7", big_ones[i % 5], out * float(reach(s)) * 0.93 + (0, 0, s * body + 0.04), out * 0.4 + (0, 0, 1.0), string=string + 1)
    # Garland: loops that sag between the boughs they rest on.
    if tinsel:
        fine = np.linspace(0, 1, 1200)
        turns = lambda u: u * tinsel * 2 * math.pi + 0.9 + 0.5 * np.sin(u * 17)
        run = np.r_[0, np.cumsum(np.hypot(np.diff(turns(fine)) * reach(0.06 + 0.84 * fine[1:]), 0))]
        u = np.interp(np.arange(0, run[-1], 0.034), run, fine)
        s, ang = 0.06 + 0.84 * u, turns(u)
        bow = np.abs(np.sin(ang * 2.5))
        rad = reach(s) * (0.99 + 0.07 * bow) + 0.012
        pts = np.c_[rad * np.cos(ang), rad * np.sin(ang), s * body + 0.1 - 0.13 * bow * (1 - 0.5 * u)]
        near = (np.cos(ang) * view[0] + np.sin(ang) * view[1]) > -0.35
        cut = np.flatnonzero(np.diff(near.astype(int)))
        for part in np.split(np.arange(len(u)), cut + 1):
            if len(part) > 3 and near[part[0]]:
                rr = np.where(np.arange(len(part)) % 2, 0.0145, 0.004) * (1 - 0.35 * u[part])
                p.tube(pts[part], rr, "tinsel", 3, (0.62, 0.62, 0.64, 0) if lights != "amber" else srgb("#c8a24a", "tinsel"), caps=False)
    if strands:
        for s, out in place(int(strands * 0.6), 4.1, 0.05, 0.9):
            q = out * float(reach(s)) * float(rng.uniform(0.95, 1.08)) + (0, 0, s * body)
            side = np.cross((0, 0, 1), out) * 0.004
            long = float(rng.uniform(0.1, 0.2))
            p.add(np.array([q - side, q + side, q + side * 0.6 - (0, 0, long), q - side * 0.6 - (0, 0, long)]), [(3, 2, 1, 0)], "tinsel", (0.7, 0.7, 0.72, 0))
    # Ornaments: forty years of them, no two the same size.
    dyes = dyes or ("#a81418", "#b8862c", "#a81418", "#1c5a34", "#b7b9c0", "#23407e", "#b8862c", "#9a3a62", "#b05020")
    for i, (s, out) in enumerate(place(int(balls * 0.62), 3.3, 0.04, 0.92)):
        size = float(rng.uniform(0.026, 0.044)) * (1.08 - 0.35 * s)
        q = out * (float(reach(s)) * float(rng.uniform(0.96, 1.07)) + 0.01) + (0, 0, s * body - 0.03)
        t = srgb(dyes[int(rng.integers(len(dyes)))], "chrome")
        kind = float(rng.random()) if odd else 0.0
        face = math.degrees(math.atan2(out[1], out[0])) + 90 + float(rng.uniform(-30, 30))
        if kind < 0.66:
            ball(p, q, size, "chrome", t, 7, 4)
            p.box(q + (-0.005, -0.005, size * 0.95), q + (0.005, 0.005, size * 1.25), "chrome", srgb("#c8a850", "chrome"), skip="btk")
        elif kind < 0.74:  # a glass drop
            p.lathe([(0.001, -size * 1.9), (size * 0.55, -size * 0.5), (size * 0.8, 0), (size * 0.4, size * 0.7), (0.003, size)], "chrome", 6, q, t)
        elif kind < 0.81:  # felt or tin star
            with at(p, q, face):
                star(p, size * 1.5, "chrome", t, 0.012)
        elif kind < 0.88:  # gingerbread man, cut by a child
            k = size * 1.5
            with at(p, q, face, roll=float(rng.uniform(-14, 14))):
                slab(p, [(x * k, z * k) for x, z in ((-0.45, -1), (-0.1, -0.9), (0, -0.5), (0.1, -0.9), (0.45, -1), (0.32, -0.1), (0.8, 0.15), (0.7, 0.42), (0.3, 0.35), (0.36, 0.8), (0, 1.05), (-0.36, 0.8), (-0.3, 0.35), (-0.7, 0.42), (-0.8, 0.15), (-0.32, -0.1))],
                     0.006, "paint", srgb("#8a4c22"))
        elif kind < 0.96:  # candy cane
            k = size * 1.6
            with at(p, q, face):
                pts = [(0.35 * k * math.cos(x) - 0.0, 0, 0.7 * k + 0.35 * k * math.sin(x)) for x in np.linspace(0, math.pi, 4)] + [(-0.35 * k, 0, 0.1 * k), (-0.35 * k, 0, -0.9 * k)]
                p.tube(pts, 0.0055, "plastic", 4, (0.9, 0.12, 0.1, 0) if i % 2 else (1, 0.95, 0.9, 0), caps=False)
        else:  # school photograph in a frame of glued sticks
            k = size * 1.15
            with at(p, q, face, roll=float(rng.uniform(-12, 12))):
                p.box((-k, 0, -k), (k, 0.006, k), "oak", skip="k")
                p.poly([(-k * 0.6, -0.002, -k * 0.6), (k * 0.6, -0.002, -k * 0.6), (k * 0.6, -0.002, k * 0.6), (-k * 0.6, -0.002, k * 0.6)], "paper", srgb("#8fa0b0", "paper"))
                ball(p, (0, -0.002, 0), k * 0.3, "paper", srgb("#c99a78", "paper"), 5, 2)
    tip = body + 0.02
    face = math.degrees(math.atan2(view[1], view[0])) + 90
    k_ = float(np.clip(h / 1.9, 0.5, 1))
    if top == "star":
        with at(p, (0, 0, tip + 0.09 * k_), face, roll=5, scale=k_):
            star(p, 0.1, "chrome", srgb("#8a5c18", "chrome"), 0.03)
            star(p, 0.06, "lit", glow("#ffb040", 1.4), 0.045)
        for i in range(5):
            k = math.pi / 2 + i * 2 * math.pi / 5
            with at(p, (0, 0, tip + 0.09 * k_), face, roll=5, scale=k_):
                a.bulb("mini", "white", (0.085 * math.cos(k), -0.022, 0.085 * math.sin(k)), (0, -1, 0), string=string, clear=True)
    elif top == "angel":
        with at(p, (0, 0, tip - 0.05), face, roll=4):
            p.lathe([(0.078, 0), (0.05, 0.09), (0.022, 0.17), (0.012, 0.185)], "curtain", 9, tint=(0.6, 0.56, 0.5, 0))
            ball(p, (0, 0, 0.212), 0.026, "paint", srgb("#d8a888"), 7, 4)
            ball(p, (0, 0.008, 0.221), 0.028, "paint", srgb("#a87830"), 7, 4)
            for sx in (-1, 1):
                p.poly([(0, 0.015, 0.09), (sx * 0.1, 0.03, 0.12), (sx * 0.115, 0.03, 0.225), (sx * 0.05, 0.02, 0.2), (0, 0.015, 0.165)][::sx], "tinsel", srgb("#d8b860", "tinsel"))
            a.bulb("mini", "white", (0, -0.02, 0.1), (0, -1, 0.2), string=string, clear=True)
    p.pop()


def ceramic(a: Asset, room: str, rng: np.random.Generator, h: float = 0.38, snowed: bool = False) -> None:
    """The one every grandmother had: glazed, green, with little plastic lights and one bulb inside."""
    p = a.near
    k = h / 0.38
    t = srgb("#1f5a38", "plastic") if not snowed else (0.95, 0.95, 0.93, 0)
    p.lathe([(0.1 * k, 0), (0.105 * k, 0.02 * k), (0.07 * k, 0.05 * k)], "plastic", 10, tint=srgb("#e0dcd0", "plastic"))
    for i in range(5):
        z, r0 = 0.045 + 0.062 * i, 0.128 - 0.022 * i
        sides = 12
        prof = [(r0 * k, z * k), (r0 * 0.96 * k, (z + 0.012) * k), ((r0 - 0.042) * k, (z + 0.07) * k)]
        p.lathe(prof, "plastic", sides, tint=t)
        for j in range(7 - i):
            an = j / (7 - i) * 6.283 + i
            q = np.array([r0 * 0.93 * k * math.cos(an), r0 * 0.93 * k * math.sin(an), (z + 0.022) * k])
            c = ("#ff3018", "#ffb020", "#30d050", "#3070ff", "#ff60a0")[(i + j) % 5]
            p.lathe([(0.007 * k, 0), (0.005 * k, 0.012 * k), (0.0004, 0.018 * k)], "lit", 4, q, glow(c, 2.2))
    with at(p, (0, 0, 0.385 * k)):
        star(p, 0.03 * k, "lit", glow("#ffc040", 2.5), 0.008)
    a.lamp("figure", (0, -0.17 * k, 0.16 * k), 0.012, (1, 0.45, 0.15), 0.08, room)


def garland(a: Asset, rng: np.random.Generator, points: Sequence[Sequence[float]], lights: str = "warm", every: float = 0.11, thick: float = 0.075, bows: Sequence[float] = (), string: int = 70, step: float = 0.062) -> None:
    """Evergreen rope along the points (seen from -y), with minis in it. bows: places along it, 0 to 1."""
    p = a.near
    q = np.asarray(points, float)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    along = lambda s: np.array([np.interp(s, run, q[:, k]) for k in range(3)])
    n = int(run[-1] / step)
    green = (0.36, 0.6, 0.5, 0)
    for i in range(n):
        s = (i + 0.5) * step
        c, d = along(s), along(min(run[-1], s + 0.03)) - along(max(0, s - 0.03))
        d /= max(np.linalg.norm(d), 1e-6)
        for _ in range(2):
            way = d * float(rng.choice([-1, 1])) * 0.7 + (0, float(rng.uniform(-0.8, -0.1)), float(rng.uniform(-1.1, 0.7)))
            frond(p, c, way, thick * float(rng.uniform(1.4, 2.2)), thick * 1.5, dim(green, float(rng.uniform(0.7, 1.3))), 0.15, 2, 0.35)
    names = LIGHTS[lights]
    for i in range(int(run[-1] / every)):
        c = along((i + 0.5) * every)
        a.bulb("mini", str(names[i % len(names)]), c + (0, -thick * 0.75, float(rng.uniform(-0.03, 0.035))), (float(rng.uniform(-0.5, 0.5)), -1, 0.3), string=string, clear=lights == "warm")
    for b in bows:
        bow(p, along(b * run[-1]) + (0, -thick * 0.8, 0), 0.075)


def bow(p: Mesh, c: Sequence[float], r: float = 0.08, tint: Tint | None = None) -> None:
    t = tint or srgb("#a81418", "cloth_plain")
    with at(p, c):
        for s in (-1, 1):
            p.add(np.array([(0, -0.01, 0), (s * r * 0.6, -0.035, r * 0.5), (s * r * 1.15, -0.02, r * 0.35), (s * r * 1.1, -0.015, -r * 0.3), (s * r * 0.6, -0.03, -r * 0.2)]), [(0, 4, 1)[::s], (1, 4, 3, 2)[::s]], "cloth_plain", np.array([dim(t, 0.5), dim(t, 1.2), t, dim(t, 0.8), dim(t, 0.8)]))
            p.poly([(s * 0.008, -0.012, 0), (s * r * 0.75, -0.015, -r * 1.5), (s * r * 0.35, -0.02, -r * 1.65)][:: -s], "cloth_plain", dim(t, 0.9))
        ball(p, (0, -0.025, 0), r * 0.2, "cloth_plain", dim(t, 0.9), 5, 3)


def wreath(a: Asset, rng: np.random.Generator, r: float = 0.22, lit: str = "", bowed: bool = True) -> None:
    """Hung on a wall at y 0, middle at the origin."""
    p = a.near
    n = max(12, int(r * 130))
    for i in range(n):
        t = i / n * 2 * math.pi
        c = np.array([r * math.cos(t), -0.02, r * math.sin(t)])
        for k in range(3):
            way = np.array([-math.sin(t), 0, math.cos(t)]) + np.array([math.cos(t), 0, math.sin(t)]) * float(rng.uniform(0.3, 0.9)) * (1, -1, 0.1)[k] + (0, (-0.45, -0.45, -0.9)[k], 0)
            frond(p, c, way, r * 0.62, r * 0.5, dim((0.36, 0.6, 0.5, 0), float(rng.uniform(0.7, 1.3))), 0.0, 2, 0.35)
    for i in range(7):
        t = i * 0.9 + 0.3
        ball(p, (r * math.cos(t), -0.065, r * math.sin(t)), 0.012, "plastic", srgb("#b01418", "plastic"), 4, 2)
    if lit:
        for i in range(12):
            t = (i + 0.5) / 12 * 2 * math.pi
            a.bulb("mini", str(LIGHTS[lit][i % len(LIGHTS[lit])]), (r * math.cos(t), -0.07, r * math.sin(t)), (0, -1, 0), string=71)
    if bowed:
        bow(p, (0, -0.06, -r * 0.95), r * 0.4)
