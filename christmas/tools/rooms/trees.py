"""Trees indoors, garlands and wreaths, of cards that carry a picture of a real spray (`sprig`). The page draws only the front of a face, so every card is turned to whoever stands at the window,
and has two faces where it could be seen edge-on. Bulbs, tinsel and ornaments hang outside the needles, where they shine."""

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


SPRAYS = {"small": (0.29, 0.71, 0.73, 0.94), "middle": (0.075, 0.895, 0.39, 0.69), "large": (0.04, 0.93, 0.02, 0.36)}
"""Where each lies in the picture: u from tip to stem, v from edge to edge."""


def unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-9)


def spray(p: Mesh, root: np.ndarray, way: np.ndarray, long: float, tint: Tint, eye: np.ndarray, kind: str = "middle", droop: float = 0.15, roll: float = 0.0, fat: float = 1.25, bends: int = 2, both: bool | None = None,
          deep: float = 0.55, flip: bool = False, ground: float = -9) -> np.ndarray:
    """One twig from its root along `way`, sinking by droop times its length at the tip. eye: the point it turns its face to, roll: radians off that. both: two faces; None: only where it is seen nearly
    edge-on. deep: how dark it is at the stem. ground: nothing hangs lower. Gives back its tip."""
    way = unit(np.asarray(way, float))
    u0, u1, v0, v1 = SPRAYS[kind]
    s = np.linspace(0, 1, bends + 1)
    line = root + np.outer(s * long, way) - np.outer(s**2 * droop * long, (0, 0, 1.0))
    look = unit(eye - line.mean(0))
    n = look - way * float(look @ way)
    n = unit(n if np.linalg.norm(n) > 0.05 else np.array([0, 0, 1.0]) - way * way[2])
    side = np.cross(way, n)
    n, side = n * math.cos(roll) + side * math.sin(roll), side * math.cos(roll) - n * math.sin(roll)
    half = long * (v1 - v0) / (u1 - u0) * fat / 2
    v = np.vstack([line - side * half, line + side * half])
    v[:, 2] = np.maximum(v[:, 2], ground)
    lo, hi = (v1, v0) if flip else (v0, v1)
    u = u1 + (u0 - u1) * s
    uv = np.vstack([np.c_[u, np.full(len(s), lo)], np.c_[u, np.full(len(s), hi)]])
    k = bends + 1
    faces = [(i, i + 1, k + i + 1, k + i) for i in range(bends)]
    shade = np.array([dim(tint, deep + (1 - deep) * t) for t in s])
    front = float(np.cross(way, side) @ look)
    if front < 0:
        faces = [q[::-1] for q in faces]
    if both or (both is None and abs(front) < 0.45):
        faces = faces + [q[::-1] for q in faces]
    p.add(v, faces, "sprig", np.vstack([shade, shade]), uv, smooth=True)
    return line[-1]


def frond(p: Mesh, root: np.ndarray, way: np.ndarray, long: float, wide: float, tint: Tint, eye: np.ndarray, sag: float = 0.12, teeth: int = 5, deep: float = 0.62) -> None:
    """A strip of cut foil, for the aluminium tree: a saw-edged leaf folded a little along its middle, turned to the eye."""
    way = unit(way)
    look = unit(eye - root)
    side = unit(np.cross(way, look) + np.cross(way, (0, 0, 0.7)))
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
    q0 = np.array(v)[list(faces[2])]
    front = float(unit(np.cross(q0[1] - q0[0], q0[2] - q0[0])) @ look)
    if front < 0:
        faces = [q[::-1] for q in faces]
    if abs(front) < 0.6:
        faces += [q[::-1] for q in faces]
    p.add(np.array(v), faces, "tinsel", np.array(t), smooth=True)


def tree(a: Asset, room: str, rng: np.random.Generator, h: float = 2.05, r: float = 0.68, green: Tint = (0.62, 1.0, 0.66, 0), mat: str = "sprig", fronds: int = 118, lights: str = "multi", minis: int = 52, c7: int = 26,
         balls: int = 56, tinsel: int = 4, top: str = "star", lean: float = 1.6, seen: float = -90, stand: float = 0.13, strands: int = 0, skirt: str = "#8c1c20", dyes: Sequence[str] | None = None,
         odd: bool = True, string: int = 60) -> None:
    """At the origin, h high over the floor with its topper. seen: direction (degrees) the viewer is in; its far side is left bare. tinsel: turns of garland. strands: hanging foil icicles.
    lean: degrees off plumb, for no one ever got it straight. top: star, angel, or none. fronds: boughs all round, of three sprays each. minis, c7: lights that can be seen."""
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
    p.push((0, 0, stand), yaw=seen + 90 + 35, roll=lean)
    turned = p.frames[-1][:3, :3]
    view = np.linalg.solve(turned, p.frames[-2][:3, :3] @ view)
    view[2] = 0
    view /= np.linalg.norm(view)
    eye = view * 2.7 + (0, 0, 1.15 - stand if h > 1.2 else 0.4)

    def reach(s: float | np.ndarray) -> np.ndarray:  # outline: full low down, a little ragged, thin at the top
        s = np.asarray(s, float)
        return r * (np.clip(1.04 - s, 0, 1) ** 0.86) * (0.86 + 0.14 * np.clip(s / 0.12, 0, 1)) * (1 + 0.045 * np.sin(s * 34 + 1))

    # the dark heart, so nobody sees through it: well inside, and green
    leaf = mat == "sprig"
    p.lathe([(reach(0.0) * 0.3, 0.05), (reach(0.04) * 0.42, 0.1), (reach(0.4) * 0.36, 0.4 * body), (reach(0.8) * 0.25, 0.8 * body), (0.004, 0.97 * body)], "needles" if leaf else mat, 9, tint=(0.26, 0.36, 0.28, 0) if leaf else dim(green, 0.5))

    def bough(s: float, out: np.ndarray, tone: float, inner: float = 1.0) -> None:
        """Out from the trunk: hanging low down, level in the middle, reaching up at the top. What points at the eye hangs steeper, or one would see only its end."""
        big = float(reach(s))
        long = float(np.clip(big * 0.86, 0.17 * min(1, h), 0.5)) * float(rng.uniform(0.86, 1.14))
        rise = -0.62 + 1.25 * max(0.0, s - 0.25) - 1.0 * max(0.0, float(out @ view)) ** 2 * (1.0 - 0.45 * s) + float(rng.uniform(-0.22, 0.22))
        across = np.cross((0, 0, 1), out)
        way = unit(out + across * float(rng.uniform(-0.3, 0.3)) + (0, 0, rise))
        end = out * big * inner * float(rng.uniform(0.9, 1.05)) + (0, 0, s * body + 0.05)
        t = (min(1, green[0] * tone * float(rng.uniform(0.8, 1.25))), min(1, green[1] * tone), min(1, green[2] * tone * float(rng.uniform(0.85, 1.15))), 0)
        if not leaf:
            frond(p, end - way * long, way, long, 0.07 + long * 0.42, t, eye)
            return
        end[2] = max(end[2], 0.2 * long + 0.06 - stand)  # nothing sweeps the floor
        root = end - way * long
        turn = float(rng.uniform(-0.45, 0.45))
        spray(p, root, way, long, t, eye, "large" if long > 0.3 else "middle", 0.14, turn, 1.3, flip=bool(rng.random() < 0.5), ground=0.02 - stand)
        look = unit(eye - end)
        side = unit(np.cross(way, look) + 1e-6)
        for q in (-1, 1):  # two lesser twigs, forking off its middle
            fork = unit(way + side * q * float(rng.uniform(0.5, 0.85)) + look * 0.12)
            if s < 0.12:
                fork = unit(fork * (1, 1, 0.4))
            spray(p, root + way * long * float(rng.uniform(0.2, 0.4)) + look * 0.012, fork, long * float(rng.uniform(0.55, 0.72)), dim(t, float(rng.uniform(0.85, 1.15))), eye, "middle" if rng.random() < 0.6 else "small", 0.2,
                  turn + q * 0.35, 1.3, flip=q > 0, ground=0.02 - stand)

    # An inner coat first, dark and close, then boughs in rough storeys, fewer and shorter toward the top.
    for layer, count, inner, tone in ((0, fronds // 3, 0.7, 0.5), (1, fronds, 1.0, 1.0)):
        for i in range(count):
            s = 1 - (1 - (i + 0.5) / count * 0.98) ** 0.6
            if layer:
                s = min(0.95, round(s * 14 + float(rng.uniform(-0.3, 0.3))) / 14 * 0.5 + s * 0.5)
            ang = i * GOLDEN + layer + float(rng.uniform(-0.2, 0.2))
            out = np.array([math.cos(ang), math.sin(ang), 0])
            if out @ view > (-0.3 if layer else -0.1) or (s > 0.9 and layer):
                bough(s, out, tone * float(rng.uniform(0.75, 1.2)), inner)
    # the leader, and the little candles of growth round it
    for i in range(5):
        ang = i * 2.51
        way = np.array([math.cos(ang) * 0.35, math.sin(ang) * 0.35, 1.0]) * (1, 1, 1) if i else np.array([0.02, 0, 1.0])
        if leaf:
            spray(p, np.array([0, 0, body * (0.86 if i else 0.84)]), way, body * (0.13 if i else 0.18), green, eye, "small", 0.0, i * 0.5, 1.5, 1, True)
        else:
            frond(p, np.array([0, 0, body * 0.88]), way, body * 0.13, 0.1, green, eye, 0, 3)

    def place(n: int, phase: float, lo: float = 0.03, hi: float = 0.95) -> list[tuple[float, np.ndarray]]:
        """About n places on the side that is seen, spread evenly over it."""
        got = []
        m = round(n / 0.6)
        for i in range(m):
            s = lo + (hi - lo) * (1 - math.sqrt(1 - (i + 0.5) / m))
            ang = i * GOLDEN + phase + float(rng.uniform(-0.2, 0.2))
            out = np.array([math.cos(ang), math.sin(ang), 0])
            if out @ view > -0.3:
                got.append((min(hi, max(lo, s + float(rng.uniform(-0.02, 0.02)))), out))
        return got

    # Lights, clipped to the ends of the twigs, outside the needles: big old bulbs standing up among the minis.
    names = LIGHTS[lights]
    for i, (s, out) in enumerate(place(minis, 0.7, 0.02, 0.97)):
        q = out * (float(reach(s)) * float(rng.uniform(1.02, 1.1)) + 0.012) + (0, 0, s * body + float(rng.uniform(-0.02, 0.05)))
        a.bulb("mini", str(names[i % len(names)]), q, out * 0.8 + rng.normal(0, 0.4, 3) + (0, 0, 0.35), string=string, dead=bool(rng.random() < 0.03), blink=int(rng.random() < 0.1), clear=lights == "warm")
    big_ones = {"multi": ("red", "green", "amber", "blue", "orange"), "warm": ("white",), "blue": ("blue", "green", "blue"), "amber": ("orange", "red", "amber")}.get(lights, names)
    for i, (s, out) in enumerate(place(c7, 2.2, 0.03, 0.9)):
        q = out * (float(reach(s)) * 1.04 + 0.018) + (0, 0, s * body + 0.02)
        d = unit(out * 0.35 + rng.normal(0, 0.12, 3) + (0, 0, 1.0))
        p.tube([q - d * 0.022, q + d * 0.002], [0.007, 0.0085], "plastic", 5, (0.05, 0.13, 0.06, 0), caps=False)
        a.bulb("c7", str(big_ones[i % len(big_ones)]), q, d, string=string + 1, dead=bool(rng.random() < 0.03), clear=lights == "warm")
    # Garland: loops that sag between the boughs they rest on.
    if tinsel:
        fine = np.linspace(0, 1, 1200)
        turns = lambda u: u * tinsel * 2 * math.pi + 0.9 + 0.5 * np.sin(u * 17)
        run = np.r_[0, np.cumsum(np.hypot(np.diff(turns(fine)) * reach(0.06 + 0.84 * fine[1:]), 0))]
        u = np.interp(np.arange(0, run[-1], 0.034), run, fine)
        s, ang = 0.06 + 0.84 * u, turns(u)
        bow = np.abs(np.sin(ang * 2.5))
        rad = reach(s) * (1.02 + 0.05 * bow) + 0.014
        pts = np.c_[rad * np.cos(ang), rad * np.sin(ang), s * body + 0.1 - 0.13 * bow * (1 - 0.5 * u)]
        near = (np.cos(ang) * view[0] + np.sin(ang) * view[1]) > -0.35
        cut = np.flatnonzero(np.diff(near.astype(int)))
        for part in np.split(np.arange(len(u)), cut + 1):
            if len(part) > 3 and near[part[0]]:
                rr = np.where(np.arange(len(part)) % 2, 0.0145, 0.004) * (1 - 0.35 * u[part])
                p.tube(pts[part], rr, "tinsel", 3, (0.62, 0.62, 0.64, 0) if lights != "amber" else srgb("#c8a24a", "tinsel"), caps=False)
    if strands:
        for s, out in place(strands, 4.1, 0.05, 0.93):  # laid on one by one by somebody patient, thrown by somebody else
            q = out * (float(reach(s)) * float(rng.uniform(0.98, 1.09)) + 0.01) + (0, 0, s * body + 0.02)
            side = unit(np.cross((0, 0, 1), unit(eye - q))) * 0.0032
            long = float(rng.uniform(0.09, 0.2))
            p.add(np.array([q - side, q + side, q + side * 0.6 - (0, 0, long), q - side * 0.6 - (0, 0, long)]), [(3, 2, 1, 0)], "tinsel", (0.85, 0.85, 0.88, 0))
    # Ornaments: forty years of them, no two the same size.
    dyes = dyes or ("#a81418", "#b8862c", "#a81418", "#1c5a34", "#b7b9c0", "#23407e", "#b8862c", "#9a3a62", "#b05020")
    for i, (s, out) in enumerate(place(round(balls * 0.62), 3.3, 0.04, 0.92)):
        size = float(rng.choice([0.024, 0.031, 0.038, 0.05])) * float(rng.uniform(0.9, 1.1)) * (1.08 - 0.4 * s) * min(1.0, 0.45 + h / 3)
        q = out * (float(reach(s)) * float(rng.uniform(0.99, 1.06)) + size * 0.5) + (0, 0, s * body - 0.03)
        t = srgb(dyes[int(rng.integers(len(dyes)))], "chrome")
        kind = float(rng.random()) if odd else 0.0
        face = math.degrees(math.atan2(out[1], out[0])) + 90 + float(rng.uniform(-30, 30))
        if kind < 0.66:
            ball(p, q, size, "chrome", t, 9 if size > 0.036 else 7, 5 if size > 0.036 else 4)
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
    green = (0.6, 1.0, 0.64, 0)
    for i in range(n):
        s = (i + 0.5) * step
        c, d = along(s), along(min(run[-1], s + 0.03)) - along(max(0, s - 0.03))
        d = unit(d)
        for k in range(3):
            way = d * (1 if (i + k) % 2 else -1) * 0.9 + (0, float(rng.uniform(-0.55, -0.1)), (0.55, -0.6, -0.1)[k] + float(rng.uniform(-0.3, 0.3)))
            spray(p, c, way, thick * float(rng.uniform(1.6, 2.3)), dim(green, float(rng.uniform(0.6, 1.15))), c + (float(rng.uniform(-0.4, 0.4)), -1.0, float(rng.uniform(-0.2, 0.5))), "small", 0.12, 0, 1.5, 1, True, flip=k == 1)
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
    n = max(12, int(r * 105))
    for i in range(n):
        t = i / n * 2 * math.pi
        c = np.array([r * math.cos(t), -0.02, r * math.sin(t)])
        for k in range(3):
            way = np.array([-math.sin(t), 0, math.cos(t)]) + np.array([math.cos(t), 0, math.sin(t)]) * float(rng.uniform(0.35, 0.85)) * (1, -1, 0.1)[k] + (0, (-0.3, -0.3, -0.55)[k], 0)
            spray(p, c, way, r * float(rng.uniform(0.6, 0.8)), dim((0.6, 1.0, 0.64, 0), float(rng.uniform(0.6, 1.15))), c + (float(rng.uniform(-0.5, 0.5)), -1.0, float(rng.uniform(-0.5, 0.5))), "small", 0, 0, 1.35, 1, False, flip=k == 1)
    for i in range(7):
        t = i * 0.9 + 0.3
        ball(p, (r * math.cos(t), -0.085, r * math.sin(t)), 0.012, "plastic", srgb("#b01418", "plastic"), 4, 2)
    if lit:
        for i in range(12):
            t = (i + 0.5) / 12 * 2 * math.pi
            a.bulb("mini", str(LIGHTS[lit][i % len(LIGHTS[lit])]), (r * math.cos(t), -0.095, r * math.sin(t)), (0, -1, 0), string=71)
    if bowed:
        bow(p, (0, -0.09, -r * 0.95), r * 0.4)
