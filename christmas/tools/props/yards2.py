"""More of what was put down a minute ago; see yards.py, whose helpers and rules these share."""

from __future__ import annotations

import itertools
from collections.abc import Callable

from card import carton, printed
from drape import fall, shapes
from drape import sheet as spread
from lying import crushed, scrap, torn
from pieces import cushion, ribbon, soft_box
from shape import (
    Array,
    Asset,
    Coat,
    Fine,
    Sculpt,
    ball,
    blender,
    both,
    clay,
    either,
    every,
    grown,
    lay,
    np,
    plain,
    rgb,
    settled,
    snowed,
)
from street import flag
from things import drift, heap, line, ridge, wire
from yards import DOOR, bar, dusting, sheet, slab


# --- couple: a cot to be put together, on the first evening in the house
def couple_step() -> Asset:
    """The cot's carton leans by the door, empty, its picture outward; the wreath's box lies open, tissue spilling; the instruction sheet has blown down the steps into the prints, a key still taped to it."""
    a = Asset("couple_step")
    z = 0.535

    def draw(m: Fine, far: bool) -> None:
        m.push((0, -DOOR, 0))
        card, ink, white = plain("#a98a60", "paper"), plain("#5b3d22", "paper"), plain("#cfc9ba", "paper")
        m.push((-0.86, -0.29, z), yaw=3, pitch=-9)
        w, d, h = 0.3, 0.07, 1.28
        if far:
            m.box((-w, -d, 0), (w, d, h), "paper", card, skip="t")
            m.poly([(-w, -d, h - 0.1), (w, -d, h - 0.1), (w, d, h - 0.1), (-w, d, h - 0.1)], "paper", plain("#5a462c", "paper"))
        else:
            box = carton(m, (2 * w, 2 * d, h), card, far, True, (-3.2, -0.5, 0.2, 2.6))
        old = len(m.faces)
        y = -d - 0.002
        if not far:
            m.poly([(-0.25, y, 0.36), (0.25, y, 0.36), (0.25, y, 1.0), (-0.25, y, 1.0)], "paper", white)
            y -= 0.0015
            stroke = lambda x0, z0, x1, z1: m.poly([(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], "paper", ink)
            for x in (-0.2, 0.188):  # The cot, drawn by whoever draws such things.
                stroke(x, 0.44, x + 0.014, 0.9)
            for q in (0.5, 0.76):
                stroke(-0.2, q, 0.2, q + 0.014)
            for x in np.linspace(-0.165, 0.158, 10):
                stroke(x, 0.51, x + 0.007, 0.765)
            stroke(-0.25, 0.2, 0.05, 0.23)
            stroke(-0.25, 0.14, -0.05, 0.155)
            printed(m, old, box, 2 * d)
        m.pop()
        m.push((0.70, -0.38, z + 0.012), yaw=-9)  # Clear of the iron post and of the door.
        green = plain("#27503a", "paper")
        m.box((-0.24, -0.24, 0.0), (0.24, 0.24, 0.13), "paper", green, skip="tb")
        m.box((-0.23, -0.23, 0.01), (0.23, 0.23, 0.02), "paper", card, skip="b")
        for lo, hi in (((-0.238, -0.238), (0.238, -0.232)), ((-0.238, 0.232), (0.238, 0.238)), ((-0.238, -0.232), (-0.232, 0.232)), ((0.232, -0.232), (0.238, 0.232))):
            m.box((*lo, 0.02), (*hi, 0.13), "paper", card, skip="b")
        for k, (x, y, w) in enumerate(((-0.08, 0.05, 0.34), (0.1, -0.06, 0.30), (0.02, -0.24, 0.26))[: 1 if far else 3]):
            rng = np.random.default_rng(30 + k)
            m.push((x, y, 0.024 + 0.02 * k), yaw=70 * k)
            scrap(m, crushed(torn(rng, w, w * 0.8, 0.006, 2), 2 if far else 7, rng, (30, 95), wild=0.4), "paper", plain("#d9d5cb", "paper"), plain("#cfcbc1", "paper"), sink=0.0)
            m.pop()
        m.pop()
        m.push((0.62, -0.98, z + 0.016), yaw=24, pitch=-1)  # Its lid, a ring of a wreath printed on it.
        m.box((-0.25, -0.25, 0.0), (0.25, 0.25, 0.025), "paper", green, skip="b")
        if not far:
            t = np.linspace(0, 2 * np.pi, 15)
            for r0, r1, zz, col in ((0.11, 0.19, 0.0265, "#8fa070"), (0.0, 0.0, 0, "")):
                if col:
                    m.add(np.vstack([np.stack([r * np.cos(t), r * np.sin(t), np.full(15, zz)], -1) for r in (r0, r1)]), [(i, 15 + i, 16 + i, i + 1) for i in range(14)], "paper", plain(col, "paper"))
            m.box((-0.03, -0.18, 0.027), (0.03, -0.12, 0.0285), "paper", plain("#a32420", "paper"), skip="b")
            dusting(m, (-0.2, 0.02), (0.22, 0.24), 0.026, 0.014, far, 5)
        m.pop()
        # The sheet, folded in eight and opened, half on the lowest step.
        m.push((0.34, -2.32, 0.03), yaw=-17, pitch=4)
        fold = lambda u, v: np.stack([(u - 0.5) * 0.62, (v - 0.5) * 0.44, 0.016 * np.abs(((u * 4) % 1) - 0.5) * 2 + 0.02 * np.abs(((v * 2) % 1) - 0.5) + 0.05 * np.clip(u - 0.75, 0, 1) * 4 * v], -1)
        nu, nv = (4, 2) if far else (8, 4)
        m.grid(fold, nu, nv, "paper", plain("#d8d5cc", "paper"), smooth=False)
        m.grid(lambda u, v: fold(1 - u, v) - (0, 0, 0.002), nu, nv, "paper", plain("#c8c5bc", "paper"), smooth=False)
        if not far:
            rng = np.random.default_rng(3)
            grey = plain("#4c4a48", "paper")
            for i in range(4):
                for j in range(2):
                    u, v = (i + 0.5) / 4, (j + 0.52) / 2
                    for _ in range(3):
                        du, dv, lu, lv = rng.uniform(-0.07, 0.03), rng.uniform(-0.16, 0.1), *((rng.uniform(0.05, 0.09), 0.012) if rng.uniform() < 0.5 else (0.008, rng.uniform(0.08, 0.16)))
                        q = np.array([(u + du, v + dv), (u + du + lu, v + dv), (u + du + lu, v + dv + lv), (u + du, v + dv + lv)])
                        m.poly([tuple(p) for p in fold(q[:, 0], q[:, 1]) + (0, 0, 0.002)], "paper", grey)
        m.pop()
        m.pop()
    both(a, draw)
    return a


# --- kids: something for the reindeer
def kids_treat() -> Asset:
    """An upturned crate in the snow, a paper napkin, a plate with carrots, one of them bitten through; a tin bowl of oats, scattered as if by a large nose; a jam jar with a candle to find it by."""
    a = Asset("kids_treat")

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(12)
        wood = lambda: (*(np.array((0.7, 0.55, 0.38)) * rng.uniform(0.85, 1.1)), 0.3)
        top = 0.33
        if far:
            m.box((-0.27, -0.19, -0.04), (0.27, 0.19, top), "wood_raw", (0.66, 0.52, 0.36, 0.3), skip="b")
        else:
            for x in (-0.255, 0.255):
                for y in (-0.175, 0.175):
                    m.bevel_box((x - 0.015, y - 0.015, -0.05), (x + 0.015, y + 0.015, top - 0.012), 0.004, "wood_raw", wood())
            for k, zz in enumerate((0.015, 0.125, 0.235)):
                for s in (-1, 1):
                    m.bevel_box((-0.275, s * 0.19 - 0.006, zz), (0.275, s * 0.19 + 0.006, zz + 0.085), 0.004, "wood_raw", wood())
                    m.bevel_box((s * 0.27 - 0.006, -0.184, zz), (s * 0.27 + 0.006, 0.184, zz + 0.085), 0.004, "wood_raw", wood())
            for y in np.linspace(-0.15, 0.15, 4):
                m.bevel_box((-0.276, y - 0.043, top - 0.012), (0.276, y + 0.043, top), 0.004, "wood_raw", wood())
        m.push((-0.11, -0.01, top + 0.001), yaw=12)  # Napkin: white with a red border.
        for r, zz, col in ((0.14, 0.0, "#a82c26"), (0.115, 0.0012, "#cfcabd")):
            m.poly([(-r, -r, zz), (r, -r, zz), (r, r, zz), (-r, r, zz)], "paper", plain(col, "paper"))
        n = 8 if far else 16
        m.lathe([(0.06, 0.002), (0.1, 0.012), (0.102, 0.014), (0.062, 0.006), (0.0, 0.006)], "plastic", n, tint=plain("#c7ccd4"))
        orange = plain("#c75c14", "cloth_plain")
        for x, y, yaw, long, bitten in ((-0.01, 0.025, 20, 0.15, False), (0.012, -0.012, -14, 0.16, False), (-0.02, -0.045, 50, 0.075, True)):
            m.push((x, y, 0.026), yaw=yaw)
            m.tube([(-long / 2, 0, 0), (0, 0, 0.001), (long / 2, 0, -0.004)], [0.017, 0.0145, 0.0115 if bitten else 0.003], "cloth_plain", 5 if far else 9, orange, caps=False)
            if not far:
                m.push((-long / 2, 0, 0), roll=-90)
                m.lathe([(0.0165, 0.0), (0.01, 0.006), (0, 0.007)], "cloth_plain", 7, tint=plain("#8a6a2a", "cloth_plain"))
                for i in range(4):
                    bar(m, (0, 0, 0.004), (0.02 * np.cos(i * 1.7), 0.02 * np.sin(i * 1.7), 0.05 + 0.012 * (i % 2)), 0.0022, "cloth_plain", plain("#4c6a2c", "cloth_plain"), far, 3)
                m.pop()
                if bitten:  # Two scoops of a small set of teeth, paler inside.
                    m.push((long / 2, 0, -0.004), roll=90)
                    m.lathe([(0.0118, 0.0), (0.007, -0.006), (0, -0.003)], "cloth_plain", 7, tint=plain("#dd9a3c", "cloth_plain"))
                    m.pop()
            m.pop()
        m.pop()
        # Oats in an enamel bowl, blue rim.
        m.push((0.14, 0.03, top))
        m.lathe([(0.045, 0.0), (0.075, 0.035), (0.092, 0.06), (0.096, 0.062), (0.09, 0.058), (0.078, 0.042)], "ice", n, tint=plain("#c8c9c4", "ice"))
        m.lathe([(0.0915, 0.058), (0.0965, 0.0635), (0.0905, 0.0605)], "ice", n, tint=plain("#28406e", "ice"))
        m.lathe([(0.08, 0.043), (0.05, 0.047), (0.0, 0.039)], "carpet", n, tint=plain("#b99a62", "carpet"))
        m.pop()
        if not far:
            oat = [plain(c, "paper") for c in ("#c0a468", "#a98a4e", "#d0b880")]
            for i in range(150):
                on = i < 45
                x, y = (rng.normal(0.12, 0.09), rng.normal(-0.06, 0.07)) if on else (rng.normal(0.3, 0.2), rng.normal(-0.4, 0.13))
                if on and (abs(x) > 0.26 or abs(y) > 0.18) or not on and abs(x) < 0.29 and y > -0.21:
                    continue
                t, r = rng.uniform(0, 6.28), 0.0055
                c, s = np.cos(t) * r, np.sin(t) * r
                zz = top + 0.003 if on else 0.012
                m.poly([(x - c, y - s, zz), (x + s * 0.5, y - c * 0.5, zz + 0.002), (x + c, y + s, zz), (x - s * 0.5, y + c * 0.5, zz + 0.003)], "paper", oat[i % 3])
            # A mug ring of melted snow where the jar stood before; the jar itself, wire round its neck.
        m.push((0.0, 0.135, top))
        m.lathe([(0.03, 0.0), (0.033, 0.006), (0.033, 0.075), (0.027, 0.088), (0.0285, 0.1)], "ice", n, tint=plain("#a9aea2", "ice"))
        m.lathe([(0.0335, 0.012), (0.0338, 0.062)], "lit", n, tint=(1.0, 0.42, 0.1, 0.10))
        if not far:
            m.lathe([(0.0055, 0.088), (0.004, 0.1), (0.0, 0.118)], "lit", 6, tint=(1.0, 0.55, 0.16, 0.9))
            t = np.linspace(0, np.pi, 9)
            m.tube([(0.03 * np.cos(q), 0, 0.095 + 0.09 * np.sin(q)) for q in t], 0.0012, "metal", 3, (0.4, 0.4, 0.4, 0), caps=False)
        m.pop()
        drift(m, (0.27, 0.19), 0.2, 0.07, far, 4, 0.3)
    both(a, draw, 0)
    a.lamp("candle", (0.0, 0.135, 0.44), 0.02, (1.0, 0.42, 0.10), 0.01)
    return a


def tricycle() -> Asset:
    """Left out since the first snow: red, a step at the back, streamers; the snow has filled its saddle and stands on the big wheel."""
    a = Asset("tricycle")

    def draw(m: Fine, far: bool) -> None:
        red, black, steel, cream = plain("#a8231d", "car"), plain("#1b1b1d", "rubber"), (0.55, 0.55, 0.57, 0), plain("#d5cfbd", "car")
        n = 4 if far else 10
        m.push((0, 0, -0.055), pitch=0, roll=2)

        def wheel(x: float, y: float, r: float, turn: float) -> None:
            m.push((x, y, r), yaw=90 + turn)
            t = np.linspace(0, 2 * np.pi, 11 if far else 25)
            m.tube([(r * 0.93 * np.cos(u), 0, r * 0.93 * np.sin(u)) for u in t], 0.017, "rubber", 3 if far else 8, black, caps=False)
            if not far:
                m.tube([(r * 0.82 * np.cos(u), 0, r * 0.82 * np.sin(u)) for u in t], 0.008, "chrome", 4, steel, caps=False)
                for i in range(10):
                    u = i / 10 * 2 * np.pi
                    m.tube([(0, 0.014 * (-1) ** i, 0), (r * 0.8 * np.cos(u), 0, r * 0.8 * np.sin(u))], 0.0026, "chrome", 3, steel, caps=False)
            m.tube([(0, -0.03, 0), (0, 0.03, 0)], 0.018, "chrome", n, steel)
            top = [(r * 0.96 * np.cos(u), 0, r * 0.96 * np.sin(u) + 0.013) for u in np.linspace(0.7, 2.44, 4 if far else 10)]
            ridge(m, top, 0.036, 0.034, far, int(r * 100))
            m.pop()
        wheel(0, -0.3, 0.175, 18)
        for s in (-1, 1):
            wheel(s * 0.21, 0.27, 0.115, 0)
        # Frame: one curved tube from the fork's head down to the rear step.
        m.tube(clay.smooth([(-0.008, -0.268, 0.455), (0, -0.13, 0.37), (0, 0.08, 0.25), (0, 0.27, 0.16)], 4 if far else 12), 0.0175, "car", n, red, caps=False)
        m.tube([(0, 0.02, 0.28), (0, 0.08, 0.4)], 0.011, "chrome", n, steel)
        bar(m, (-0.21, 0.27, 0.115), (0.21, 0.27, 0.115), 0.011, "chrome", steel, far)
        slab(m, (-0.17, 0.2, 0.15), (0.17, 0.38, 0.166), 0.007, "car", red, far)
        if not far:  # A red eye under the step's edge, for whoever comes up from behind with a lamp.
            m.push((0, 0.366, 0.133), pitch=-90)
            m.lathe([(0.019, 0.0), (0.0205, 0.006), (0.019, 0.0115), (0.0175, 0.0125)], "chrome", 16, tint=steel)
            m.lathe([(0.0175, 0.012), (0.012, 0.0150), (0.0, 0.0162)], "cat_eye", 16, tint=plain("#c01a14"))
            m.pop()
        m.push((0, -0.3, 0), yaw=18)
        for s in (-1, 1):
            m.tube([(s * 0.034, 0, 0.175), (s * 0.034, 0.01, 0.36), (0, 0.03, 0.41)], 0.0095, "car", n, red, caps=False)
            m.tube([(s * 0.02, 0, 0.175), (s * 0.075, 0, 0.175 + s * 0.055), (s * 0.13, 0, 0.175 + s * 0.055)], 0.006, "chrome", 3 if far else 6, steel)
            slab(m, (s * 0.115 - 0.035, -0.024, 0.165 + s * 0.055), (s * 0.115 + 0.035, 0.024, 0.186 + s * 0.055), 0.005, "rubber", black, far)
        m.tube([(0, 0.03, 0.4), (0, 0.05, 0.53)], 0.011, "chrome", n, steel)
        for s in (-1, 1):
            m.tube(clay.smooth([(0, 0.05, 0.53), (s * 0.08, 0.05, 0.55), (s * 0.15, 0.1, 0.56), (s * 0.17, 0.17, 0.55)], 4 if far else 9), 0.0095, "chrome", n, steel, caps=False)
            m.tube([(s * 0.166, 0.14, 0.553), (s * 0.176, 0.225, 0.545)], 0.0145, "plastic", n, plain("#d8d3c4"))
            if not far:
                for i, c in enumerate(("#b8242a", "#d8d4c8", "#2c57a4", "#d8b23c")):
                    o = np.array((s * 0.177, 0.226, 0.545))
                    m.tube([o, o + (s * 0.006 * i, 0.03, -0.03), o + (s * (0.016 * i - 0.02), 0.045 + 0.006 * i, -0.12)], 0.0022, "plastic", 3, plain(c), caps=False)
                ridge(m, [(s * 0.02 + s * 0.13 * q, 0.05 + 0.05 * q * q, 0.558 + 0.008 * q) for q in np.linspace(0, 1, 6)], 0.028, 0.02, far, s + 3)
        if not far:  # Fender over the big wheel.
            t = np.linspace(0.35, 2.5, 15)
            v = np.array([(x, (0.2) * np.cos(u), 0.175 + 0.2 * np.sin(u)) for u in t for x in (-0.03, 0.03)])
            m.add(v, [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(14)], "car", cream, smooth=True)
            m.add(v - (0, 0, 0.002), [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(14)], "car", cream, smooth=True)
        m.pop()
        # Saddle: a tractor's, heaped.
        m.lathe([(0.02, 0.395), (0.09, 0.405), (0.112, 0.432), (0.1, 0.43)] if far else [(0.02, 0.395), (0.066, 0.397), (0.090, 0.404), (0.106, 0.417), (0.113, 0.432), (0.110, 0.436), (0.1, 0.43)], "car", 7 if far else 24, (0, 0.09, 0), cream)
        heap(m, (0, 0.09, 0.42), (0.104, 0.112), 0.1, far, 2)
        dusting(m, (-0.16, 0.21), (0.16, 0.375), 0.166, 0.075, far, 8)
        drift(m, (0.14, 0.3), 0.26, 0.1, far, 6, 0.8)
        m.pop()
    both(a, draw)
    a.solid_box(-0.24, -0.45, 0.24, 0.42, 0.6)
    return a


# --- engineer
def engineer_signal() -> Asset:
    """A block signal from a branch line that was torn up, put in the lawn and wired to the house: green over dark red on a black target, a number plate, a ladder nobody needs, the relay box at its foot."""
    a = Asset("engineer_signal")

    def draw(m: Fine, far: bool) -> None:
        silver, black = plain("#8e9294", "metal"), plain("#131315", "metal")
        n = 5 if far else 18
        slab(m, (-0.22, -0.22, -0.15), (0.22, 0.22, 0.13), 0.02, "concrete", (0.5, 0.5, 0.5, 0.3), far)
        m.tube([(0, 0, 0.1), (0, 0, 3.35)], 0.052, "metal", n, silver)
        if not far:
            m.lathe([(0.12, 0.13), (0.12, 0.155), (0.075, 0.165), (0.07, 0.26), (0.053, 0.28)], "metal", 24, tint=silver)
            for t in np.arange(4) * np.pi / 2 + 0.78:
                m.lathe([(0.013, 0.155), (0.013, 0.185), (0, 0.187)], "metal", 6, (0.095 * np.cos(t), 0.095 * np.sin(t), 0), plain("#6a4a30", "metal"))
            m.lathe([(0.053, 3.33), (0.075, 3.35), (0.05, 3.4), (0.02, 3.43), (0, 3.44)], "metal", 10, tint=silver)
        # Two heads on one oval target.
        t = np.linspace(0, 2 * np.pi, 15 if far else 33)[:-1]
        o = np.stack([0.25 * np.cos(t), 2.82 + 0.25 * np.sin(t) + np.where(np.sin(t) > 0, 0.17, -0.17)], -1)
        for y, s in ((-0.1, 1), (-0.086, -1)):
            m.poly([(x, y, z) for x, z in o][::s], "metal", black)
        k = len(o)
        m.add(np.array([(x, y, z) for y in (-0.1, -0.086) for x, z in o]), [(i, k + i, k + (i + 1) % k, (i + 1) % k)[::-1] for i in range(k)], "metal", silver)
        for z, glow, glass in ((3.0, True, (0.10, 1.0, 0.32, 0.62)), (2.64, False, None)):
            m.box((-0.09, -0.086, z - 0.1), (0.09, 0.1, z + 0.1), "metal", black, skip="f")
            m.push((0, -0.1, z), pitch=90)
            r = 0.082
            if glow:
                m.lathe([(r, 0.0), (r * 0.7, 0.012), (r * 0.35, 0.02), (0, 0.022)], "lit", n + 4, tint=glass)
                if not far:  # Fresnel rings of the lens.
                    for q in (0.86, 0.62, 0.4):
                        m.lathe([(r * q + 0.002, 0.0), (r * q, 0.024 - 0.012 * q), (r * q - 0.0025, 0.012)], "glass_dark", 16, tint=plain("#0a2414", "glass_dark"))
            else:
                m.lathe([(r, 0.0), (r * 0.6, 0.014), (0, 0.02)], "glass_dark", n, tint=(1.0, 0.16, 0.1, 0))
            # The hood: a tube cut away below.
            nn = 5 if far else 12
            a0 = np.linspace(-0.55, np.pi + 0.55, nn)
            hood = np.array([(1.12 * r * np.cos(u) * (1 - 0.06 * f), 1.12 * r * np.sin(u) * (1 - 0.06 * f), (0.2 * (0.55 + 0.45 * np.clip(np.sin(u) + 0.5, 0, 1))) * f) for f in (0.0, 1.0) for u in a0])
            f = [(i, i + 1, nn + i + 1, nn + i) for i in range(nn - 1)]
            m.add(hood, f, "metal", black, smooth=True)
            m.add(hood * (0.97, 0.97, 1), [q[::-1] for q in f], "metal", black, smooth=True)
            m.pop()
            ridge(m, [(0, y, z + 1.12 * 0.082 + 0.002) for y in np.linspace(-0.295, -0.105, 4 if far else 7)], 0.075, 0.036, far, int(z * 10))
        # Number plate and the ladder up the back.
        m.box((-0.13, -0.068, 2.2), (0.13, -0.056, 2.32), "metal", plain("#c9c5b6", "metal"))
        if not far:
            m.push((0, 0, 0))
            for x, seg in ((-0.075, "2"), (0.0, "0"), (0.075, "7")):
                parts = {"2": ((0, 1, 1, 1), (1, 1, 1, 0.5), (0, 0.5, 1, 0.5), (0, 0.5, 0, 0), (0, 0, 1, 0)), "0": ((0, 1, 1, 1), (1, 1, 1, 0), (0, 1, 0, 0), (0, 0, 1, 0)), "7": ((0, 1, 1, 1), (1, 1, 0.4, 0))}[seg]
                for x0, z0, x1, z1 in parts:
                    p, q = np.array((x - 0.02 + 0.04 * x0, -0.0695, 2.225 + 0.07 * z0)), np.array((x - 0.02 + 0.04 * x1, -0.0695, 2.225 + 0.07 * z1))
                    m.tube([p, q], 0.0055, "metal", 3, black)
            m.pop()
        for s in (-1, 1):
            bar(m, (s * 0.13, 0.55, 0.0), (s * 0.11, 0.14, 3.0), 0.014, "metal", silver, far, 9)
        for i in range(4 if far else 9):
            f = (i + 0.6) / (4 if far else 9)
            y, z = 0.55 - 0.41 * f, 3.0 * f
            bar(m, (-0.13, y, z), (0.13, y, z), 0.0095, "metal", silver, far, 5)
            if not far:
                ridge(m, line((-0.11, y, z + 0.008), (0.11, y, z + 0.008), 5), 0.024, 0.018, far, i)
        bar(m, (0, 0.0, 2.95), (0, 0.15, 2.95), 0.012, "metal", silver, far, 5)
        # Relay box: grey, a door with a hasp, a conduit into the snow toward the house.
        grey = plain("#7d8584", "metal")
        slab(m, (0.36, -0.1, -0.05), (0.72, 0.18, 0.66), 0.012, "metal", grey, far)
        dusting(m, (0.35, -0.11), (0.73, 0.19), 0.66, 0.1, far, 2)
        if not far:
            slab(m, (0.385, -0.112, 0.05), (0.695, -0.1, 0.61), 0.004, "metal", plain("#8b9392", "metal"), far)
            m.box((0.66, -0.125, 0.3), (0.685, -0.112, 0.38), "metal", black)
            m.box((0.45, -0.1135, 0.44), (0.6, -0.1122, 0.5), "paper", plain("#c9b46a", "paper"))
            wire(m, [(0.36, 0.05, 0.12), (0.28, 0.04, 0.1), (0.16, 0.02, 0.2), (0.06, 0.03, 0.4)], 0.012, far, "#1a1a1c", 16, 9)
        heap(m, (0, 0, 3.42), 0.05, 0.05, far, 3)
        ridge(m, [(0.24 * np.cos(q), -0.093, 2.99 + 0.25 * np.sin(q)) for q in np.linspace(0.5, np.pi - 0.5, 5 if far else 11)], 0.03, 0.028, far, 5)
        drift(m, 0.22 if far else 0.255, 0.3, 0.17 if far else 0.095, far, 8, 0.4)
        drift(m, (0.18, 0.14), 0.24, 0.13, far, 9, 0.4, (0.54, 0.04, 0))
    both(a, draw)
    a.lamp("figure", (0, -0.2, 3.0), 0.035, (0.10, 1.0, 0.30), 0.08)
    a.solid_circle((0, 0), 0.24)
    a.solid_box(0.34, -0.12, 0.74, 0.2, 0.8)
    a.solid_box(-0.15, 0.14, 0.15, 0.58)
    a.sound("hum", (0.54, 0, 0.4))
    return a


# --- dark: papers pile up, and so does the post
def mailbox_full() -> Asset:
    """The dark house's box: its door has been hanging open for days, crammed with Christmas cards; the ones that would not go in lie on the snow, the oldest under it."""
    a = Asset("mailbox_full")

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(41)
        tin, wood = plain("#5a6a72", "metal"), (0.44, 0.4, 0.36, 0.5)
        m.push(roll=-3.5, pitch=1.5)
        slab(m, (-0.05, -0.02, -0.15), (0.05, 0.08, 1.06), 0.008, "wood_raw", wood, far)
        slab(m, (-0.045, -0.25, 1.0), (0.045, 0.2, 1.045), 0.008, "wood_raw", wood, far)
        m.push((0, 0, 1.05))
        long, wide, tall, n = 0.49, 0.17, 0.225, 4 if far else 15
        r = wide / 2
        t = np.linspace(0, np.pi, n)
        prof = np.array([(-r, 0.0), (r, 0.0), *np.stack([r * np.cos(t), tall - r + r * np.sin(t)], -1)])
        k = len(prof)
        ring = lambda y, s=1.0: np.stack([prof[:, 0] * s, np.full(k, y), tall / 2 + (prof[:, 1] - tall / 2) * s], -1)
        y0, y1 = -long / 2, long / 2
        side = [(k + i, k + (i + 1) % k, (i + 1) % k, i) for i in range(k)]
        m.add(np.vstack([ring(y0), ring(y1)]), side, "metal", tin, smooth=True)
        m.add(ring(y1), [range(k)[::-1]], "metal", tin)
        m.add(np.vstack([ring(y0, 0.98), ring(y0 + 0.3, 0.98)]), [f[::-1] for f in side], "metal", plain("#22282c", "metal"), smooth=True)
        m.add(ring(y0 + 0.2, 0.98), [range(k)], "rubber", plain("#0a0a0b", "rubber"))
        # The door, down.
        m.push((0, y0 - 0.004, 0.004), pitch=101)
        for yy, s in ((0.0, 1), (0.012, -1)):
            m.add(ring(yy, 1.0), [range(k)[::s]], "metal", tin)
        m.pop()
        if not far:
            flag(m, 0.09, True)
        # Cards: an armful, edges out.
        cols = ("#c9c4b6", "#b9322a", "#d6d0c0", "#2f5e3e", "#c9b98a", "#d9d4c6", "#8d2a34", "#b8c0c8")
        for i in range(5 if far else 22):
            x, z = rng.uniform(-0.045, 0.045), 0.02 + 0.0075 * i * (4 if far else 1)
            w, out = rng.uniform(0.055, 0.075), rng.uniform(0.02, 0.1)
            m.push((x * (1 - i / 40), y0 - out, z), yaw=rng.normal(0, 7), roll=rng.normal(0, 5), pitch=rng.normal(2, 3))
            m.box((-w, 0, 0), (w, 0.16, 0.005), "paper", plain(cols[i % 8], "paper"), skip="k")
            m.pop()
        m.grid(lambda u, v: np.stack([(0.087 + 0.1 * np.sin(np.pi * (0.17 + 0.66 * (1 - u))) ** 3 * np.sqrt(np.clip(1 - (2 * u - 1) ** 4, 0, 1)) * np.sqrt(np.clip(1 - np.abs(2 * v - 1) ** 5, 0, 1))) * np.cos(np.pi * (0.17 + 0.66 * (1 - u))), -0.255 + 0.5 * v,
                                       0.137 + (0.087 + 0.12 * np.sin(np.pi * (0.17 + 0.66 * (1 - u))) ** 3 * np.sqrt(np.clip(1 - (2 * u - 1) ** 4, 0, 1)) * np.sqrt(np.clip(1 - np.abs(2 * v - 1) ** 5, 0, 1))) * np.sin(np.pi * (0.17 + 0.66 * (1 - u)))], -1), 4 if far else 11, 3 if far else 12, "snow")
        m.pop()
        m.pop()
        # Fallen ones.
        for i, (x, y) in enumerate(((-0.12, -0.42), (0.1, -0.52), (0.24, -0.36), (-0.3, -0.3), (-0.02, -0.66), (0.36, -0.6))):
            m.push((x, y, 0.014 - 0.002 * i), yaw=rng.uniform(0, 180), pitch=rng.uniform(-9, 9), roll=rng.uniform(-8, 8))
            m.box((-0.075, -0.055, 0), (0.075, 0.055, 0.004), "paper", plain(cols[(i * 3) % 8], "paper"), skip="b")
            if not far:
                m.box((0.045, 0.025, 0.004), (0.066, 0.047, 0.0045), "paper", plain("#3f6a9c", "paper"), skip="b")
            m.pop()
            if i > 2:
                heap(m, (x + 0.02, y + 0.02, -0.01), (0.08, 0.055), 0.03, True, i, 0.8, 8)
        drift(m, (0.05, 0.06), 0.28, 0.17, far, 9, at=(0, 0.03, 0))
    both(a, draw)
    a.solid_circle((0, 0.03), 0.07, 1.2)
    return a


# --- candles: reading aloud
def candles_porch() -> Asset:
    """Two rocking chairs on the porch, turned to each other, a blanket thrown back off one; between them on a stool two cups and a book face down. They will be out again in the morning."""
    a = Asset("candles_porch")
    z = 0.765

    def chair(m: Fine, far: bool, col: str) -> None:
        paint, n = plain(col, "paint"), 3 if far else 8
        for s in (-1, 1):
            x = s * 0.25
            m.tube([(x, y, 0.03 + 0.16 * y * y) for y in np.linspace(-0.42, 0.46, 4 if far else 9)], 0.017, "paint", n, paint)
            m.tube([(x, -0.22, 0.04), (x, -0.23, 0.66)], [0.017, 0.02], "paint", n, paint)
            m.tube([(x, 0.22, 0.04), (x, 0.24, 0.5), (x * 0.96, 0.38, 1.12)], [0.017, 0.02, 0.015], "paint", n, paint)
            slab(m, (x - 0.035, -0.29, 0.655), (x + 0.035, 0.27, 0.677), 0.008, "paint", paint, far)
            if not far:
                bar(m, (x, -0.22, 0.2), (x, 0.22, 0.2), 0.011, "paint", paint, far, 6)
        for y, h in ((-0.22, 0.24), (0.22, 0.2)):
            bar(m, (-0.25, y, h), (0.25, y, h), 0.011, "paint", paint, far, 6)
        slab(m, (-0.27, -0.25, 0.4), (0.27, 0.24, 0.428), 0.01, "paint", paint, far)
        for i in range(3 if far else 7):
            x = np.linspace(-0.19, 0.19, 3 if far else 7)[i]
            m.tube([(x, 0.25, 0.43), (x, 0.31, 0.75), (x, 0.365, 1.02)], 0.009 if not far else 0.02, "paint", 3 if far else 6, paint, caps=False)
        slab(m, (-0.27, 0.35, 1.0), (0.27, 0.385, 1.13), 0.010, "paint", paint, far)

    def draw(m: Fine, far: bool) -> None:
        m.push((0, -DOOR, z))
        m.push((2.05, -0.72, 0), yaw=52)
        first = len(m.faces)
        chair(m, far, "#3a4a44")
        # Its blanket: thrown back over the arm and the seat, one corner on the boards.

        def rug(u: Array, v: Array) -> Array:
            x = -0.2 + 0.42 * u + 0.03 * np.sin(v * 9)
            run = v * 1.5
            y = np.where(run < 0.42, -0.24 + run, 0.18 + 0.02 * np.sin(u * 9))
            zz = np.where(run < 0.42, 0.436 + 0.012 * np.sin(u * 13 + run * 9) ** 2 + 0.05 * np.clip(run - 0.3, 0, 1), 0.44 + (run - 0.42) * 0.75)
            y = np.where(run > 0.42, 0.19 + (run - 0.42) * 0.17 + 0.012 * np.sin(u * 17), y)
            return np.stack([x, y - 0.01, zz], -1)
        plaid = (0.62, 0.42, 0.4, 0)
        hang = lambda u, v: np.stack([-0.2 + 0.4 * u + 0.05 * np.sin(v * 4), -0.25 - 0.035 * np.sin(v * 3.1) - 0.018 * np.sin(u * 15) * v - 0.16 * np.clip(v - 0.86, 0, 1) * 6 * 0.4, 0.44 - 0.43 * np.minimum(v / 0.88, 1) + 0.006 * np.sin(u * 20) * (v > 0.88)], -1)
        if far:
            sheet(m, lambda u, v: rug(u, v * 0.85), 3, 3, "plaid", plaid)
            sheet(m, hang, 3, 2, "plaid", plaid)
        else:
            # Let fall there: up the back, down into the seat, over its edge and onto the boards (drape.py).
            way = np.array([(0.315, 1.00), (0.255, 0.74), (0.20, 0.52), (0.11, 0.462), (-0.10, 0.455), (-0.255, 0.462), (-0.285, 0.40), (-0.29, 0.10), (-0.33, 0.03), (-0.46, 0.022)])
            run = np.r_[0, np.cumsum(np.hypot(*np.diff(way, axis=0).T))]
            nu, nv = 9, 22
            u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
            s = v * run[-1]
            q = np.stack([-0.19 + 0.40 * u + 0.05 * v + 0.008 * np.sin(v * 9), np.interp(s, run, way[:, 0]) - 0.03 * u * v, np.interp(s, run, way[:, 1]) + 0.006 * np.sin(u * 14) * (s < 1.0)], -1)
            x = fall(q, np.stack([u * 0.47, s * 1.03], -1), v < 0.01, onto=shapes(m, range(first, len(m.faces))), floor=0.004, seconds=1.6, stiff=0.35, thick=0.008, seed=3)
            spread(m, x, np.stack([u * 0.47, s * 1.03], -1), "plaid", plaid, 0.007, mm=3.2)
        m.pop()
        m.push((3.28, -0.66, 0), yaw=-46)
        chair(m, far, "#3a4a44")
        m.push((0, -0.005, 0.428), yaw=3)
        cushion(m, (0.225, 0.215), 0.082, "floral", (0.5, 0.45, 0.42, 0), (0.05, 0.12, 0.42), far, 10, plain("#5a2f33", "cloth_plain"), 4)
        m.pop()
        m.pop()
        # The stool between.
        m.push((2.68, -1.18, 0))
        oak = (0.6, 0.55, 0.5, 0.2)
        m.lathe([(0.0, 0.4), (0.165, 0.4), (0.17, 0.41), (0.165, 0.425), (0.0, 0.425)], "oak", 7 if far else 26, tint=oak)
        for t in np.arange(3) * 2.094 + 0.4:
            bar(m, (0.1 * np.cos(t), 0.1 * np.sin(t), 0.4), (0.15 * np.cos(t), 0.15 * np.sin(t), 0.0), 0.014, "oak", oak, far, 10)
        if not far:
            for x, y, col in ((-0.085, 0.05, "#c9c0a8"), (-0.02, 0.1, "#5a7890")):
                m.lathe([(0.026, 0.425), (0.035, 0.445), (0.036, 0.5), (0.033, 0.5), (0.032, 0.48)], "plastic", 16, (x, y, 0), plain(col))
                m.poly([(x + 0.0325 * np.cos(q), y + 0.0325 * np.sin(q), 0.484) for q in np.arange(16) / 16 * 6.283], "plastic", plain("#3a1c0c"))
                t = np.linspace(-1.4, 1.4, 6)
                m.tube([(x - 0.034 - 0.02 * np.cos(q), y, 0.465 + 0.02 * np.sin(q)) for q in t], 0.004, "plastic", 5, plain(col))
            m.push((0.045, -0.03, 0.427), yaw=32)
            for s in (-1, 1):  # Face down, open in the middle.
                m.push((0, 0, 0.034), roll=s * 17)
                m.box((min(0, s * 0.105), -0.075, -0.016), (max(0, s * 0.105), 0.075, -0.002), "paper", plain("#cdc4a8", "paper"))
                m.box((min(0, s * 0.11), -0.08, -0.002), (max(0, s * 0.11), 0.08, 0.002), "cloth_plain", plain("#5c1e22", "cloth_plain"))
                m.pop()
            m.pop()
        m.pop()
        m.pop()
    both(a, draw)
    for x, y in ((2.05, -0.72), (3.28, -0.66)):
        a.solid_circle((x, y - DOOR), 0.36, z + 1.1)
    return a


# --- grandmother
def grandmother_line() -> Asset:
    """Mittens she has knitted, pegged on a string along the front of the house from the porch post, a pair for each grandchild, smaller and smaller; the last pair has only one mitten."""
    a = Asset("grandmother_line")
    x0, x1, y = -0.98, -4.55, -0.62
    high = lambda x: 2.12 - 0.17 * (1 - ((x - (x0 + x1) / 2) / ((x1 - x0) / 2)) ** 2)

    def mitten(m: Fine, far: bool, size: float, col: str, cuff: str, s: int, stripe: str | None) -> None:
        t, c = plain(col, "wool"), plain(cuff, "wool")
        n = 5 if far else 9
        m.push((0, 0, 0), scale=(size, size * 0.5, size))
        m.tube([(0, 0, 0.0), (0, 0, -0.07)], [0.04, 0.036], "wool", n, c, caps=not far)
        m.tube([(0, 0, -0.065), (0, 0, -0.11), (0, 0, -0.17), (0, 0, -0.215), (0, 0, -0.235)] if not far else [(0, 0, -0.065), (0, 0, -0.17), (0, 0, -0.235)], [0.038, 0.05, 0.05, 0.036, 0.012] if not far else [0.04, 0.05, 0.015], "wool", n, t, caps=not far)
        if stripe and not far:
            m.tube([(0, 0, -0.125), (0, 0, -0.145)], 0.0515, "wool", n, plain(stripe, "wool"), caps=False)
        m.tube([(s * 0.03, 0, -0.1), (s * 0.068, 0, -0.135), (s * 0.078, 0, -0.17)], [0.02, 0.02, 0.009], "wool", 4 if far else 6, t, caps=not far)
        m.pop()

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(8)
        m.push((0, -DOOR, 0))
        xs = np.linspace(x0, x1, 6 if far else 30)
        m.tube([(x, y - 0.42 * (1 - (x - x1) / (x0 - x1)) * 0 - 0.46 * np.clip((x - x1) / (x0 - x1), 0, 1) ** 1.0, high(x)) for x in xs], 0.0028 if not far else 0.005, "cloth_plain", 3 if far else 4, plain("#cfc7b2", "cloth_plain"), caps=False)
        at = lambda x: (x, y - 0.46 * np.clip((x - x1) / (x0 - x1), 0, 1), high(x))
        # Twice round the porch post and tied; a hook on the corner of the house.
        post = np.array((-0.84, -1.08))
        t = np.linspace(np.pi, np.pi + (2 * np.pi if far else 4 * np.pi), 9 if far else 21)
        m.tube([(post[0] + 0.082 * np.cos(q), post[1] + 0.082 * np.sin(q), high(x0) - 0.004 * k / 4) for k, q in enumerate(t)], 0.0028 if not far else 0.005, "cloth_plain", 3 if far else 4, plain("#cfc7b2", "cloth_plain"), caps=False)
        m.tube([(post[0] - 0.082, post[1], high(x0)), (x0, y - 0.46, high(x0))], 0.0028 if not far else 0.005, "cloth_plain", 3 if far else 4, plain("#cfc7b2", "cloth_plain"), caps=False)
        m.tube([(x1, 0.02, 2.13), (x1, y, 2.13)], 0.009, "metal", 4 if far else 6, plain("#3a3a3c", "metal"))
        sets = [("#9c2a2c", "#d6cfbe", None), ("#2c4f80", "#2c4f80", "#d6cfbe"), ("#386a44", "#b8302c", None), ("#c79a34", "#6a3a24", None), ("#8a6a9c", "#d6cfbe", "#d6cfbe"), ("#b8b2a4", "#9c2a2c", "#9c2a2c"), ("#c66a7c", "#d6cfbe", None), ("#4a8a94", "#d6cfbe", None)]
        x = x0 - 0.3
        for i, (col, cuff, stripe) in enumerate(sets):
            size = 1.0 - 0.075 * i
            for s in (-1, 1):
                if i == len(sets) - 1 and s == 1:
                    break
                p = at(x)
                m.push((p[0], p[1] - 0.004, p[2] + 0.012), yaw=rng.normal(0, 14), roll=rng.normal(0, 4), pitch=rng.normal(0, 5))
                mitten(m, far, size, col, cuff, -s, stripe)
                if not far:  # The peg.
                    m.box((-0.006, -0.014, -0.035), (0.006, -0.003, 0.035), "wood_raw", (0.8, 0.66, 0.46, 0.1))
                    m.box((-0.006, 0.003, -0.035), (0.006, 0.014, 0.035), "wood_raw", (0.8, 0.66, 0.46, 0.1))
                    ridge(m, [(q, 0, 0.002) for q in np.linspace(-0.04, 0.04, 4) * size], 0.026, 0.012, far, i * 2 + s + 1)
                m.pop()
                x -= 0.17 * size + 0.02
            x -= 0.06
        if not far:  # The empty peg.
            p = at(x + 0.05)
            m.box((p[0] - 0.006, p[1] - 0.014, p[2] - 0.022), (p[0] + 0.006, p[1] + 0.014, p[2] + 0.047), "wood_raw", (0.8, 0.66, 0.46, 0.1))
        m.pop()
    both(a, draw, 0)
    return a


# --- den: every other weekend
def den_step() -> Asset:
    """A child's small suitcase on the step, stickers on its side, and a bear sitting on it, both snowed on a little: packed and put out in good time, to be fetched."""
    a = Asset("den_step")
    c = Sculpt((-0.16, -0.02, -0.14), (0.16, 0.36, 0.2), 0.0052)
    c.blob((0, 0.105, 0), (0.082, 0.1, 0.072), k=0.02)
    head = c.blob((0, 0.245, 0.012), (0.075, 0.068, 0.066), k=0.014)
    muzzle = c.blob((0, 0.228, 0.07), (0.034, 0.027, 0.03), k=0.006)
    ears = [c.blob((s * 0.058, 0.303, 0.0), (0.026, 0.026, 0.014), k=0.006) for s in (-1, 1)]
    feet = []
    for s in (-1, 1):
        c.limb([(s * 0.07, 0.165, 0.01, 0.03), (s * 0.105, 0.115, 0.045, 0.029), (s * 0.098, 0.075, 0.075, 0.026)], 0.01)
        c.limb([(s * 0.05, 0.045, 0.03, 0.036), (s * 0.075, 0.035, 0.1, 0.033)], 0.012)
        feet.append(c.blob((s * 0.078, 0.045, 0.128), (0.03, 0.036, 0.018), k=0.008))
    f = c.field()
    white = settled(f, 0.018, round_=0.018, lip=0.002, steep=0.95, seed=2, keep=lambda x, zz, y: (y > 0.2) * 1.0 + (zz > 0.07) * 0.6)
    pads = every(either(*(grown(q, 0.001) for q in feet)), lambda p: 0.135 - p[:, 2])
    coats = [Coat(either(grown(muzzle, 0.002), pads), "wool", rgb("#c6ab7c", "wool"), 0.01), Coat(ball((0, 0.24, 0.099), (0.0125, 0.009, 0.01)), "plastic", rgb("#1c120e"), 0.006, False)]
    del head, ears
    z = 0.345

    def draw(m: Fine, far: bool) -> None:
        m.push((0.72, -0.5 - DOOR, z), yaw=-16)
        shell, trim = plain("#3c6a8c", "plastic"), plain("#a9adb0", "metal")
        w, d, h = 0.235, 0.085, 0.33
        soft_box(m, (-w, -d, 0.0), (w, d, h), 0.030, "plastic", shell, far, 3)
        if not far:
            r = 0.030  # The band that covers the joint of its two halves, round the same corners.
            band = [(sx * (w - r) + r * np.cos(q), (h - r if up else r) + r * np.sin(q)) for sx, up, q0 in ((1, True, 0.0), (-1, True, np.pi / 2), (-1, False, np.pi), (1, False, 1.5 * np.pi)) for q in q0 + np.linspace(0, np.pi / 2, 6)]
            m.tube([(x, 0, zz) for x, zz in [*band, band[0]]], 0.0065, "metal", 8, trim, caps=False)
            for s in (-1, 1):
                slab(m, (s * 0.14 - 0.02, -0.016, h - 0.004), (s * 0.14 + 0.02, 0.016, h + 0.006), 0.003, "metal", trim, far)
            m.tube(clay.smooth([(-0.056, 0, h - 0.004), (-0.053, 0, h + 0.016), (-0.036, 0, h + 0.026), (0.0, 0, h + 0.028), (0.036, 0, h + 0.026), (0.053, 0, h + 0.016), (0.056, 0, h - 0.004)], 15), 0.008, "plastic", 9, plain("#1d2a34"))
            # Stickers: a sun, a rainbow, a star, a ball, a boat.
            y = -d - 0.0012
            disc = lambda x, zz, r, col, dy=0.0, n=22: m.poly([(x + r * np.cos(q), y - dy, zz + r * np.sin(q)) for q in np.arange(n) / n * 6.283], "paper", plain(col, "paper"))
            disc(-0.14, 0.22, 0.036, "#d8ae32")
            for k, col in enumerate(("#b32a28", "#d89a2c", "#3c7a46", "#33538e")):
                r = 0.062 - 0.011 * k
                t = np.linspace(0, np.pi, 15)
                m.add(np.array([(0.02 + q * np.cos(u), y - 0.0004 * k, 0.13 + q * np.sin(u)) for q in (r - 0.011, r) for u in t]), [(i, 15 + i, 16 + i, i + 1) for i in range(14)], "paper", plain(col, "paper"))
            star = [(0.15 + (0.034 if k % 2 == 0 else 0.014) * np.sin(k * np.pi / 5), y, 0.235 + (0.034 if k % 2 == 0 else 0.014) * np.cos(k * np.pi / 5)) for k in range(10)]
            for k in range(10):
                m.poly([(0.15, y, 0.235), star[k], star[(k + 1) % 10]][::-1], "paper", plain("#c9c4b2", "paper"))
            disc(-0.13, 0.09, 0.03, "#a83232")
            m.box((-0.16, y - 0.0008, 0.086), (-0.1, y, 0.094), "paper", plain("#d8d4c8", "paper"), skip="k")
            m.poly([(0.12, y, 0.08), (0.18, y, 0.08), (0.168, y, 0.062), (0.132, y, 0.062)][::-1], "paper", plain("#7a4a28", "paper"))
            m.poly([(0.147, y, 0.086), (0.18, y, 0.086), (0.147, y, 0.13)], "paper", plain("#cfcaba", "paper"))
            # A paper tag on a string.
            m.tube([(0.05, -0.005, h + 0.02), (0.075, -0.06, h - 0.01), (0.08, -0.095, h - 0.05)], 0.0012, "cloth_plain", 3, plain("#c9c0a8", "cloth_plain"), caps=False)
            m.poly([(0.055, -0.0955, h - 0.12), (0.105, -0.0955, h - 0.12), (0.105, -0.0955, h - 0.06), (0.08, -0.0955, h - 0.045), (0.055, -0.0955, h - 0.06)], "paper", plain("#c4a878", "paper"))
        m.push((-0.075, 0.006, h - 0.004), yaw=9, roll=-4)
        lay(m, f, 260 if far else 1700, "wool", rgb("#8a5c30", "wool"), coats, far=far)
        snowed(m, f, 50 if far else 260, white, far)
        if not far:
            for s in (-1, 1):
                m.push(tuple(blender(np.array((s * 0.03, 0.262, 0.071)))), pitch=90)
                m.lathe([(0.0075, 0.0), (0.005, 0.004), (0, 0.005)], "plastic", 7, tint=plain("#120e0c"))
                m.pop()
            red = plain("#a8282a", "cloth_plain")  # A ribbon round the neck.
            t = np.linspace(0, 2 * np.pi, 13)
            m.tube([(0.056 * np.sin(q), -0.012 - 0.05 * np.cos(q), 0.186 - 0.008 * np.cos(q)) for q in t], 0.0065, "cloth_plain", 7, red, caps=False)
            for s in (-1, 1):
                m.tube([(0, -0.064, 0.18), (s * 0.03, -0.074, 0.195), (s * 0.034, -0.074, 0.172), (0, -0.064, 0.178)], [0.004, 0.009, 0.009, 0.004], "cloth_plain", 7, red, caps=False)
                m.tube([(0, -0.064, 0.18), (s * 0.018, -0.078, 0.145)], [0.004, 0.007], "cloth_plain", 4, red, caps=False)
        m.pop()
        dusting(m, (0.075, -0.08), (0.232, 0.08), h, 0.028, far, 4)
        drift(m, (0.235, 0.085), 0.1, 0.05, far, 3, 0.35, (0, 0, -0.01))
        m.pop()
    both(a, draw, 0)
    a.solid_poly([(0.72 + c * np.cos(-0.28) - s * np.sin(-0.28), -0.5 - DOOR + c * np.sin(-0.28) + s * np.cos(-0.28)) for c, s in ((-0.235, -0.085), (0.235, -0.085), (0.235, 0.085), (-0.235, 0.085))], z + 0.65)
    return a


# --- dinner
def dinner_step() -> Asset:
    """What the kitchen had no room for, set out on the step to cool: a stock pot with its lid pushed aside, two pies, and wine bottles stood in the snow in a row at the foot of the stair."""
    a = Asset("dinner_step")
    z = 0.772

    def draw(m: Fine, far: bool) -> None:
        n = 9 if far else 26
        m.push((0, -DOOR, 0))
        steel = (0.7, 0.7, 0.72, 0.1)
        m.push((0.88, -0.36, z))
        m.lathe([(0.0, 0.0), (0.155, 0.0), (0.162, 0.01), (0.162, 0.235), (0.17, 0.24), (0.158, 0.24), (0.155, 0.19)], "chrome", n, tint=steel)
        m.poly([(0.156 * np.cos(q), 0.156 * np.sin(q), 0.195) for q in np.arange(n) / n * 6.283], "plastic", plain("#6a3a14"))
        m.push((0.045, -0.03, 0.246), roll=6, yaw=20)
        m.lathe([(0.168, -0.004), (0.17, 0.003), (0.1, 0.022), (0.02, 0.027), (0.012, 0.03), (0.012, 0.045), (0.026, 0.05), (0.0, 0.06)], "chrome", n, tint=steel)
        m.pop()
        if not far:
            for s in (-1, 1):
                m.tube([(s * 0.16, -0.045, 0.19), (s * 0.2, -0.04, 0.195), (s * 0.2, 0.04, 0.195), (s * 0.16, 0.045, 0.19)], 0.0075, "chrome", 9, steel)
            bar(m, (-0.1, 0.02, 0.19), (-0.19, 0.12, 0.34), 0.007, "wood_raw", (0.7, 0.52, 0.34, 0.1), far, 6)
        m.pop()
        for x, y, turn, col in ((0.96, -0.76, 0.3, "#b57a34"), (0.72, -1.02, 1.1, "#9a5a26")):
            m.push((x, y, z))
            m.lathe([(0.0, 0.0), (0.095, 0.0), (0.128, 0.034), (0.132, 0.036)] if far else [(0.0, 0.0), (0.092, 0.0), (0.098, 0.003), (0.127, 0.032), (0.130, 0.035), (0.139, 0.036), (0.140, 0.038)], "chrome", n, tint=steel)
            crust = plain(col, "carpet")
            m.lathe([(0.135, 0.034), (0.132, 0.05), (0.112, 0.05), (0.11, 0.042)] if far else [(0.134, 0.036), (0.1375, 0.042), (0.136, 0.049), (0.130, 0.054), (0.121, 0.055), (0.114, 0.051), (0.111, 0.042)], "carpet", n, tint=crust)
            m.lathe([(0.112, 0.042), (0.06, 0.05), (0.0, 0.052)], "carpet", n, tint=plain("#6e1c1a" if turn > 1 else "#c68a40", "carpet"))
            if not far:
                m.push(yaw=turn * 57)
                if turn > 1:
                    for k in np.linspace(-0.078, 0.078, 4):  # A lattice over cherries.
                        half = np.sqrt(0.112**2 - k * k)
                        m.box((-half, k - 0.009, 0.048), (half, k + 0.009, 0.059), "carpet", crust, skip="b")
                        m.box((k - 0.009, -half, 0.051), (k + 0.009, half, 0.062), "carpet", crust, skip="b")
                else:
                    for k in range(5):
                        t = k * 1.2566
                        m.poly([(0.03 * np.cos(t), 0.03 * np.sin(t), 0.0535), (0.07 * np.cos(t + 0.1), 0.07 * np.sin(t + 0.1), 0.052), (0.075 * np.cos(t), 0.075 * np.sin(t), 0.0515), (0.07 * np.cos(t - 0.1), 0.07 * np.sin(t - 0.1), 0.052)][::-1], "carpet", plain("#4a2810", "carpet"))
                m.pop()
            m.pop()
        # The row of bottles beside the stair, corks out of two, foil on the rest.
        for i in range(6):
            x = -1.86 + 0.125 * i
            m.push((x, -2.62 + 0.015 * (i % 2), -0.06 - 0.02 * (i % 3)), pitch=(4, -5, 2, 7, -3, 5)[i], roll=(-4, 3, 5, -2, 6, 1)[i])
            glass = plain("#1c3a22" if i % 3 else "#2a1a10")
            m.lathe([(0.038, 0.0), (0.038, 0.18), (0.015, 0.235), (0.0, 0.3)] if far else [(0.038, 0.0), (0.038, 0.176), (0.0365, 0.191), (0.0315, 0.206), (0.0225, 0.219), (0.0165, 0.232), (0.0145, 0.25), (0.0145, 0.29), (0.017, 0.292), (0.017, 0.305), (0, 0.305)], "plastic", 5 if far else 14, tint=glass)
            if not far:
                m.lathe([(0.0385, 0.08), (0.0388, 0.16)], "paper", 14, tint=plain("#c4b998", "paper"))
                if i not in (1, 4):
                    m.lathe([(0.0155, 0.24), (0.018, 0.29), (0.018, 0.307), (0, 0.308)], "chrome", 12, tint=plain(("#b89040", "#8c2420", "#b89040")[i % 3], "chrome"))
            m.pop()
            if not far:
                heap(m, (x, -2.62, -0.03), 0.07, 0.05, True, i, n=7)
        # A tea towel over the rail's end? No: folded under the pies' edge, against the frost.
        sheet(m, lambda u, v: np.stack([0.56 + 0.56 * u, -1.18 + 0.58 * v, z + 0.002 + 0.004 * np.sin(u * 9 + v * 7) ** 2 - 0.0], -1), 2 if far else 7, 2 if far else 5, "cloth_plain", plain("#8d2c2a", "cloth_plain"))
        m.pop()
    both(a, draw)
    return a


# --- icicles: a son who is in none of the photographs
def icicles_step() -> Asset:
    """On the perfect step, a little to one side: a scraped skateboard leaning on the brick, a cassette player whose headphones are still on the step where somebody sat, a cocoa mug, and one tiny snowman with bottle caps for eyes."""
    a = Asset("icicles_step")
    z = 0.562
    c = Sculpt((-0.1, -0.03, -0.1), (0.1, 0.26, 0.1), 0.005)
    for y, r in ((0.045, 0.062), (0.128, 0.044), (0.192, 0.031)):
        c.blob((0, y, 0), r, k=0.006)
    f = c.field()

    def draw(m: Fine, far: bool) -> None:
        m.push((0, -DOOR, 0))
        # The deck, underside out: stripes and a worn-off drawing.
        m.push((0.95, -0.83, z + 0.03), yaw=8, pitch=-14)

        # Round at both ends: rows close together where it narrows.
        q_ = np.array([-1.0, -0.4, 0.4, 1.0]) if far else np.r_[-0.72 - 0.28 * np.sin(np.linspace(np.pi / 2, 0, 9)), np.linspace(-0.72, 0.72, 8)[1:-1], 0.72 + 0.28 * np.sin(np.linspace(0, np.pi / 2, 9))]

        def deck(u: Array, v: Array, off: float = 0.0) -> Array:
            q = np.interp(v, np.linspace(0, 1, len(q_)), q_)
            half = 0.102 * np.sqrt(np.clip(1 - np.clip((np.abs(q) - 0.72) / 0.28, 0, 1) ** 2, 0.0, 1))
            return np.stack([(u - 0.5) * 2 * half, 0.075 * np.clip(np.abs(q) - 0.66, 0, 1) / 0.34 + off + 0.01 * (2 * u - 1) ** 2, 0.4 * (1 + q)], -1)
        nu, nv = (1, 3) if far else (6, len(q_) - 1)
        m.grid(deck, nu, nv, "paint", plain("#23211f", "paint"))
        m.grid(lambda u, v: deck(1 - u, v, 0.011), nu, nv, "rubber", plain("#121213", "rubber"))
        if not far:
            # Seven plies of maple show at its edge.
            w = np.linspace(0, 1, nv + 1)
            for s in (0.0, 1.0):
                e = np.full(nv + 1, s)
                p, q = deck(e, w), deck(e, w, 0.011)
                for k, col in enumerate(("#c79a62", "#9c3a2a", "#c79a62")):
                    i0, i1 = p + (q - p) * k / 3, p + (q - p) * (k + 1) / 3
                    m.add(np.vstack([i0, i1]), [(i, i + 1, nv + 2 + i, nv + 1 + i)[:: 1 if s == 0 else -1] for i in range(nv)], "wood_raw", plain(col, "wood_raw"))
            stripe = lambda z0, z1, col, u0=0.03, u1=0.97: m.grid(lambda u, v: np.stack([(u0 + (u1 - u0) * u - 0.5) * 0.204, np.full(len(u), -0.0008) + 0.01 * (2 * (u0 + (u1 - u0) * u) - 1) ** 2, z0 + (z1 - z0) * v], -1), 5, 1, "paint", plain(col, "paint"))
            # Stripes, a star somebody drew with a knife, and long pale scrapes from kerbs.
            for z0, z1, col in ((0.235, 0.275, "#b8331f"), (0.29, 0.308, "#c9a23a"), (0.492, 0.51, "#c9a23a"), (0.525, 0.565, "#b8331f")):
                stripe(z0, z1, col)
            for u0, u1, z0, z1 in ((0.30, 0.38, 0.32, 0.47), (0.55, 0.60, 0.27, 0.45), (0.66, 0.70, 0.36, 0.53), (0.16, 0.19, 0.30, 0.42)):
                m.grid(lambda u, v, a=u0, b=u1, c=z0, d=z1: np.stack([(a + (b - a) * u + 0.02 * v - 0.5) * 0.204, np.full(len(u), -0.0014) + 0.01 * (2 * (a + (b - a) * u) - 1) ** 2, c + (d - c) * v], -1), 1, 1, "wood_raw", plain("#a8895c", "wood_raw"))
        for zz in (0.17, 0.63):
            bar(m, (-0.075, -0.055, zz), (0.075, -0.055, zz), 0.009, "metal", (0.5, 0.5, 0.5, 0), far)
            m.box((-0.028, -0.05, zz - 0.03), (0.028, 0.0, zz + 0.03), "metal", (0.45, 0.45, 0.46, 0))
            for s in (-1, 1):
                m.push((s * 0.074, -0.055, zz), roll=90 * s)
                m.lathe([(0.0, 0.0), (0.021, 0.0), (0.0258, 0.005), (0.0265, 0.017), (0.0258, 0.029), (0.021, 0.034), (0.011, 0.030), (0.0, 0.030)] if not far else [(0.026, 0.0), (0.026, 0.034), (0.0, 0.034)], "plastic", 6 if far else 14, tint=plain("#c8bb9a"))
                m.pop()
        ridge(m, [(x, 0.08, 0.806) for x in np.linspace(-0.035, 0.035, 5)], 0.03, 0.02, far, 2)
        m.pop()
        # Cassette player and headphones, on a dry patch.
        m.push((0.68, -1.24, z - 0.005), yaw=28)
        slab(m, (-0.045, -0.06, 0.0), (0.045, 0.06, 0.032), 0.007, "plastic", plain("#b5a226"), far)
        if not far:
            m.box((-0.032, -0.03, 0.032), (0.032, 0.04, 0.0335), "glass_dark", plain("#151a20", "glass_dark"), skip="b")
            for s in (-1, 1):
                m.lathe([(0.0, 0.0338), (0.009, 0.0338)][::-1], "plastic", 8, (s * 0.014, 0.005, 0), plain("#d0ccc0"))
            for k in range(4):
                m.box((0.045, -0.045 + 0.02 * k, 0.008), (0.05, -0.032 + 0.02 * k, 0.022), "plastic", plain("#1c1c1e"))
        m.pop()
        t = np.linspace(0, np.pi, 5 if far else 13)
        m.push((0.42, -1.18, z + 0.004), yaw=-24)
        m.tube([(0.075 * np.cos(q), 0.075 * np.sin(q), 0.018 + 0.004 * np.sin(q)) for q in t], 0.0035, "metal", 3 if far else 5, (0.6, 0.6, 0.62, 0), caps=False)
        for s in (-1, 1):
            m.push((s * 0.076, -0.012, 0.018), roll=90 - s * 14)
            m.lathe([(0.0, -0.012), (0.026, -0.012), (0.027, 0.0), (0.022, 0.009), (0, 0.009)], "wool", 5 if far else 10, tint=plain("#c2571c", "wool"))
            m.pop()
        m.pop()
        wire(m, [(0.5, -1.22, z + 0.02), (0.55, -1.3, z + 0.006), (0.6, -1.21, z + 0.006), (0.55, -1.12, z + 0.006), (0.64, -1.18, z + 0.02)], 0.0016, far, "#18181a", 20, 3)
        m.lathe([(0.03, 0.0), (0.038, 0.004), (0.039, 0.088), (0.036, 0.088), (0.035, 0.05)], "plastic", 6 if far else 14, (0.3, -1.29, z), plain("#c8c3b8"))
        if not far:
            m.poly([(0.3 + 0.0355 * np.cos(q), -1.29 + 0.0355 * np.sin(q), z + 0.055) for q in np.arange(10) / 10 * 6.283], "plastic", plain("#3a1f12"))
            m.tube([(0.262 - 0.02 * np.cos(q), -1.29, z + 0.045 + 0.024 * np.sin(q)) for q in np.linspace(-1.4, 1.4, 6)], 0.0045, "plastic", 5, plain("#c8c3b8"))
        m.push((0.86, -1.32, z - 0.01), yaw=16)
        lay(m, f, 90 if far else 420, "snow", far=far)
        if not far:
            for s in (-1, 1):
                m.push((s * 0.012, -0.0285, 0.199), pitch=90)
                m.lathe([(0.0062, 0.0), (0.0066, 0.003), (0.0, 0.0035)], "metal", 8, tint=plain("#a82a24" if s > 0 else "#2c4f80", "metal"))
                m.pop()
                bar(m, (s * 0.038, 0, 0.135), (s * 0.095, -0.012, 0.16 + 0.02 * s), 0.0018, "wood_raw", (0.4, 0.32, 0.26, 0), far, 3)
        m.pop()
        m.pop()
    both(a, draw, 0)
    return a


# --- ladder: a girl of eight who films everything
def tripod_stool() -> Asset:
    """A camcorder's tripod in the yard, set low, a kitchen stool behind it to stand on; the camera is gone from it, and what it was looking at is the ladder. Its case lies open in the snow."""
    a = Asset("tripod_stool")

    def draw(m: Fine, far: bool) -> None:
        alu, black = (0.62, 0.62, 0.64, 0.1), plain("#161618")
        n = 4 if far else 11
        top = 0.98
        for t in (np.pi / 2, np.pi / 2 + 2.094, np.pi / 2 - 2.094):
            d = np.array((np.cos(t), np.sin(t), 0))
            foot, knee, hip = d * 0.44 + (0, 0, -0.06), d * 0.26 + (0, 0, 0.4), d * 0.045 + (0, 0, top - 0.04)
            m.tube([foot, knee], 0.0085, "metal", n, alu)
            m.tube([d * 0.275 + (0, 0, 0.36), hip], 0.0125, "metal", n, alu)
            if not far:
                m.tube([d * 0.28 + (0, 0, 0.35), d * 0.256 + (0, 0, 0.41)], 0.0165, "plastic", 12, black)
                bar(m, (0, 0, 0.5), d * 0.215 + (0, 0, 0.52), 0.005, "metal", alu, far, 4)
        m.tube([(0, 0, 0.45), (0, 0, top + 0.05)], 0.0125, "metal", n, alu)
        m.lathe([(0.03, top - 0.08), (0.05, top - 0.06), (0.05, top - 0.02), (0.022, top), (0.022, top + 0.05), (0.03, top + 0.055), (0.03, top + 0.08), (0.0, top + 0.08)] if far else [(0.03, top - 0.08), (0.041, top - 0.074), (0.048, top - 0.064), (0.0505, top - 0.052), (0.0505, top - 0.028), (0.047, top - 0.016), (0.037, top - 0.006), (0.024, top), (0.022, top + 0.006), (0.022, top + 0.05), (0.029, top + 0.053), (0.0315, top + 0.058), (0.0315, top + 0.074), (0.029, top + 0.079), (0.0, top + 0.08)], "plastic", 6 if far else 20, tint=black)
        m.push((0, 0, top + 0.09), pitch=-4)
        slab(m, (-0.032, -0.05, 0.0), (0.032, 0.05, 0.014), 0.004, "plastic", black, far)
        if not far:
            m.lathe([(0.0045, 0.014), (0.0045, 0.026), (0, 0.026)], "metal", 7, tint=alu)
        m.tube([(0.02, 0.03, 0.0), (0.05, 0.16, -0.07), (0.055, 0.25, -0.1)], 0.0055, "metal", n, alu)
        m.tube([(0.053, 0.2, -0.086), (0.0555, 0.265, -0.106)], 0.0125, "rubber", n, plain("#1a1a1b", "rubber"))
        m.pop()
        # The stool: chrome legs, red vinyl, two steps that swing out.
        m.push((0.03, 0.66, -0.05), yaw=8)
        red, chrome = plain("#9c2420"), (0.62, 0.62, 0.64, 0)
        h = 0.5
        for sx in (-1, 1):
            for sy in (-1, 1):
                m.tube([(sx * 0.19, sy * 0.18, 0), (sx * 0.14, sy * 0.13, h)], 0.0115, "chrome", n, chrome)
        for zz, half, sy in ((0.23, 0.155, -0.235),):
            slab(m, (-half, sy - 0.1, zz), (half, sy + 0.1, zz + 0.02), 0.006, "rubber", plain("#2a2a2c", "rubber"), far)
            for s in (-1, 1):
                bar(m, (s * half, sy - 0.09, 0), (s * half, sy - 0.05, zz), 0.0095, "chrome", chrome, far, 9)
                bar(m, (s * half, sy + 0.08, zz), (s * 0.165, -0.155, zz + 0.02), 0.0095, "chrome", chrome, far, 9)
        soft_box(m, (-0.17, -0.16, h), (0.17, 0.16, h + 0.05), 0.020, "plastic", red, far, 2)
        # Two small feet stood here not long ago.
        if not far:
            m.snow([(-0.16, -0.15, h + 0.05), (0.16, -0.15, h + 0.05), (0.16, -0.09, h + 0.05), (-0.16, -0.09, h + 0.05)], 0.012, 0.002, 0.05, 0.002, 1)
            m.snow([(-0.16, 0.08, h + 0.05), (0.16, 0.08, h + 0.05), (0.16, 0.15, h + 0.05), (-0.16, 0.15, h + 0.05)], 0.018, 0.002, 0.05, 0.002, 2)
            m.snow([(-0.15, -0.3, 0.25), (0.15, -0.3, 0.25), (0.15, -0.26, 0.25), (-0.15, -0.26, 0.25)], 0.012, 0.002, 0.05, 0.002, 3)
        m.pop()
        # The bag, unzipped: padded nylon, its lid thrown back on the snow, a hollow in the foam where the camera was, a spare cassette in the net of the lid.
        m.push((-0.62, 0.38, -0.022), yaw=34)
        bag, lining = plain("#2a3038", "cloth_plain"), plain("#6a2a2a", "cloth_plain")
        w, d, h = 0.17, 0.115, 0.20
        soft_box(m, (-w, -d, 0), (w, d, h + 0.012), 0.030, "cloth_plain", bag, far, 2, skip="bt")
        if far:
            m.poly([(-w, -d, h), (w, -d, h), (w, d, h), (-w, d, h)], "cloth_plain", lining)
        else:
            t = np.linspace(0, 2 * np.pi, 33)
            edge = lambda g, z: np.stack([np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.42 * (w - g), np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 0.42 * (d - g), np.full(33, z)], -1)
            rows = [(edge(-0.001, h + 0.012), bag), (edge(0.002, h + 0.022), bag), (edge(0.012, h + 0.022), lining), (edge(0.016, h + 0.004), lining), (edge(0.018, 0.10), lining), (edge(0.045, 0.092), lining), (edge(0.060, 0.050), lining), (edge(0.112, 0.048), lining)]
            for (p, _), (q, col) in itertools.pairwise(rows):
                m.add(np.vstack([p, q]), [(i, i + 1, 34 + i, 33 + i) for i in range(32)], "cloth_plain", col, np.vstack([p, q])[:, [0, 2]], smooth=True)
            m.add(rows[-1][0][:-1], [range(32)], "cloth_plain", tuple(c * 0.7 for c in lining[:3]) + (0.0,))
            m.tube(edge(-0.0015, h + 0.006)[::2], 0.0028, "metal", 4, plain("#6a6e72", "metal"), caps=False)  # Its zip.
            # A pocket in front, half open, and the strap's eyes.
            soft_box(m, (-0.115, -d - 0.022, 0.03), (0.115, -d + 0.004, 0.13), 0.012, "cloth_plain", plain("#232931", "cloth_plain"), steps=1)
            m.tube([(-0.10, -d - 0.0225, 0.118), (0.07, -d - 0.0225, 0.118)], 0.0022, "metal", 4, plain("#6a6e72", "metal"))
            m.box((0.07, -d - 0.026, 0.100), (0.076, -d - 0.0225, 0.120), "metal", plain("#8a8e90", "metal"))
        # The lid, hinged at the back, lying open.
        m.push((0, d - 0.004, h + 0.012), pitch=-118)
        soft_box(m, (-w, -0.004, -0.006), (w, 0.026, 2 * d - 0.012), 0.012, "cloth_plain", bag, far, 1)
        if not far:
            m.poly([(-w + 0.016, -0.0052, 0.012), (w - 0.016, -0.0052, 0.012), (w - 0.016, -0.0052, 2 * d - 0.032), (-w + 0.016, -0.0052, 2 * d - 0.032)], "cloth_plain", lining)
            m.push((0.05, -0.007, 0.085), roll=-9)
            soft_box(m, (-0.051, -0.014, -0.032), (0.051, 0.0, 0.032), 0.003, "plastic", plain("#1b1b1d"), steps=1)
            m.poly([(-0.036, -0.0146, -0.012), (0.036, -0.0146, -0.012), (0.036, -0.0146, 0.022), (-0.036, -0.0146, 0.022)], "paper", plain("#d8d4c6", "paper"))
            for x in (-0.018, 0.018):
                m.poly([(x + 0.0075 * np.cos(q), -0.0150, 0.004 + 0.0075 * np.sin(q)) for q in np.arange(9) / 9 * 6.283], "plastic", plain("#26262a"))
            m.pop()
        m.pop()
        if not far:
            ribbon(m, [(-w + 0.002, 0, 0.17), (-0.20, -0.02, 0.175), (-0.27, -0.07, 0.06), (-0.29, -0.17, 0.036), (-0.12, -0.27, 0.034), (0.10, -0.25, 0.036), (0.25, -0.14, 0.038), (0.225, -0.03, 0.14), (w - 0.002, 0, 0.17)], 0.032,
                   np.array([(0, 1, 0), (0, 1, 0.1), (0.3, 1, 0.3), (1, 0.4, 0), (0.2, 1, 0), (-0.2, 1, 0), (-1, 0.6, 0), (-0.2, 1, 0.2), (0, 1, 0)], float), "cloth_plain", plain("#16181c", "cloth_plain"), 41)
        m.pop()
    both(a, draw, 0)
    a.solid_circle((0, 0), 0.22, 1.0)
    a.solid_box(-0.2, 0.33, 0.26, 0.84, 0.55)
    return a


ASSETS: list[Callable[[], Asset]] = [couple_step, kids_treat, tricycle, engineer_signal, mailbox_full, candles_porch, grandmother_line, den_step, dinner_step, icicles_step, tripod_stool]
