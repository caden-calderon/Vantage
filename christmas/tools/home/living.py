"""The living room, as the owner of the page loves it, and the entry at its right end. World axes of the plan, floor at 0."""

from __future__ import annotations

import math

import numpy as np
from borrow import borrow, put
from kit import PLAIN, Asset, Mesh, srgb
from layout import CEIL, ENTRY
from rooms import Room, armchair, boot, cards, coat, cottage, crumple
from shell import rimmed
from small import (
    WEAVE,
    backed,
    blob,
    cable,
    carton,
    flatly,
    folded,
    garment,
    ink,
    lights_heap,
    photo,
    spill,
    tape,
    write,
)
from things import (
    afghan,
    at,
    ball,
    cookies,
    dim,
    disc,
    glow,
    lamp_table,
    level,
    milk,
    mug,
    picture,
    present,
    puff,
    quad,
    recorder,
    stocking,
    table,
)
from trees import tree, wreath
from walls import BRASS_C, SLATE, TRIM, on

PLUM = srgb("#46262a")
CREAM = "#d8cdb0"


def woven(p: Mesh, first: int) -> None:
    """Cloth is knit finer than the palette's, as rooms.furnish has it."""
    for i in range(first, len(p.faces)):
        if k := WEAVE.get(p.mats[i]):
            p.uvs[i] = p.uvs[i] * k


def drift(p: Mesh, x: float, y: float, rx: float, ry: float, tall: float, seed: int, n: int = 22) -> None:
    """Snow that blew in and settled: a low heap with an uneven rim, for the page to crumble."""
    rings = ((1.0, 0.0), (0.9, 0.35), (0.7, 0.72), (0.42, 0.94), (0.0, 1.0)) if n > 9 else ((1.0, 0.0), (0.6, 0.8), (0.0, 1.0))
    o = np.array(blob(0, 0, 1, seed, n))
    v = [(x + q[0] * rx * r, y + q[1] * ry * r, 0.003 + tall * h * (1 + 0.18 * math.sin(q[0] * 5 + seed + r * 4))) for r, h in rings[:-1] for q in o] + [(x, y, tall)]
    f = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(len(rings) - 2) for i in range(n)]
    f += [((len(rings) - 2) * n + i, (len(rings) - 2) * n + (i + 1) % n, len(v) - 1) for i in range(n)]
    first = len(p.faces)
    p.add(np.array(v), f, "snow", smooth=True)
    rimmed(p, first, wide=0.05)


def sole(p: Mesh, x: float, y: float, yaw: float, left: bool, mat: str, tint: tuple, k: float = 1.0) -> None:
    """One wet print of a man's boot, toe toward local +y."""
    s = -1 if left else 1
    with at(p, (x, y, 0), yaw, scale=(s * k, k, 1)):
        p.poly([(q[0], q[1], 0.0045) for q in ((-0.042, 0.0), (0.034, -0.005), (0.05, 0.06), (0.046, 0.12), (0.018, 0.155), (-0.018, 0.15), (-0.044, 0.1), (-0.05, 0.05))], mat, tint)
        p.poly([(q[0], q[1], 0.0045) for q in ((-0.03, -0.12), (0.0, -0.132), (0.03, -0.12), (0.036, -0.05), (-0.034, -0.05))], mat, tint)


def front_leaf(a: Asset, rng: np.random.Generator) -> None:
    """The front door, wide open, its wreath toward whoever comes in; the keys still in it."""
    p = a.near
    w, h, t = 0.885, 2.02, 0.022
    with at(p, (0.44, 0.185, 0), 71):  # as far as the wall lets it: nobody brushes the wreath
        a.solid_box(0, -0.03, w, 0.03)
        n, cx, cz, rx, rz = 20, w / 2, 1.2, 0.2, 0.5
        an = (np.arange(n) + 0.5) / n * 2 * math.pi
        oval = np.c_[cx + rx * np.cos(an), cz + rz * np.sin(an)]
        out = []
        for c, s in zip(np.cos(an), np.sin(an)):  # where a ray from the middle meets the edge of the leaf
            k = min((w / 2) / max(abs(c), 1e-9), ((h - cz) if s > 0 else (cz - 0.012)) / max(abs(s), 1e-9))
            out.append((cx + c * k, cz + s * k))
        corners = [(w, h), (0, h), (0, 0.012), (w, 0.012)]
        for side, paint in ((-1, ("trim", TRIM)), (1, ("paint", PLUM))):  # inside cream, outside plum
            y = side * t
            v = [(x, y, z) for x, z in oval] + [(x, y, z) for x, z in out] + [(x, y, z) for x, z in corners]
            f = []
            for i in range(n):
                j = (i + 1) % n
                quad_ = [i, n + i, n + j, j]
                for k, (x, z) in enumerate(corners):
                    a0, a1 = out[i], out[j]
                    if (abs(a0[0] - x) < 1e-6) != (abs(a1[0] - x) < 1e-6) and (abs(a0[1] - z) < 1e-6) != (abs(a1[1] - z) < 1e-6) and (abs(a0[0] - x) < 1e-6 or abs(a0[1] - z) < 1e-6) and (abs(a1[0] - x) < 1e-6 or abs(a1[1] - z) < 1e-6):
                        quad_ = [i, n + i, 2 * n + k, n + j, j]
                f.append(quad_ if side < 0 else quad_[::-1])
            p.add(np.array(v), f, *paint)
            ring = np.vstack([np.c_[cx + (rx + 0.012) * np.cos(an), np.full(n, y * 1.25), cz + (rz + 0.012) * np.sin(an)]])
            p.tube(np.vstack([ring, ring[:1]]), 0.014, paint[0], 5, paint[1], caps=False)
        p.box((0, -t, 0.012), (w, t, h), "trim", TRIM, skip="fk")
        # Leaded glass in it, clouded so that the parcel boy sees nothing.
        p.poly([(x, -0.002, z) for x, z in oval], "curtain", (0.62, 0.6, 0.52, 0))
        p.poly([(x, 0.002, z) for x, z in oval[::-1]], "curtain", (0.62, 0.6, 0.52, 0))
        lead = srgb("#6a5a38", "metal")
        for k in range(8):
            cc, ss = math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)
            p.tube([(cx + cc * rx * 0.55, 0, cz + ss * rz * 0.55), (cx + cc * rx, 0, cz + ss * rz)], 0.004, "metal", 4, lead, caps=False)
        for sx, sz in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            p.tube([(cx + sx * rx * 0.55, 0, cz), (cx, 0, cz + sz * rz * 0.55)], 0.004, "metal", 4, lead, caps=False)
            p.poly([(cx, -0.004, cz + sz * rz * 0.18), (cx + sx * rx * 0.18, -0.004, cz), (cx, -0.004, cz)][:: sx * sz], "curtain", srgb("#a83a34", "curtain"))
        ring = [(cx + rx * 0.55 * math.cos(q), 0, cz + rz * 0.55 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 13)]
        p.tube(ring, 0.005, "metal", 4, lead, caps=False)
        p.box((0.05, t, 0.03), (w - 0.05, t + 0.003, 0.2), "metal", (*srgb("#a58a5a", "metal")[:3], 0.3), skip="f")
        for s in (-1, 1):
            for z, prof in ((0.93, [(0.033, 0), (0.012, 0.01), (0.012, 0.032), (0.03, 0.044), (0.025, 0.062), (0.0005, 0.066)]), (1.1, [(0.03, 0), (0.028, 0.014), (0.0005, 0.017)])):
                with at(p, (w - 0.07, s * t, z), pitch=90 if s < 0 else -90):
                    p.lathe(prof, "chrome", 9, tint=BRASS_C)
        with at(p, (w - 0.07, t + 0.017, 1.1)):  # the bunch of keys, one of them in the lock
            p.box((-0.004, 0, -0.012), (0.004, 0.03, 0.012), "chrome", skip="f")
            p.tube([(0.014 * math.cos(q), 0.03, -0.022 + 0.014 * math.sin(q)) for q in np.linspace(0, 6.283, 8)], 0.0014, "chrome", 3, caps=False)
            for k, lean in enumerate((-16, 6, 22)):
                with at(p, (0, 0.031 + 0.002 * k, -0.036), roll=lean):
                    p.box((-0.006, 0, -0.05), (0.006, 0.0018, 0), "chrome", srgb(("#b08a40", "#9a9aa0", "#b08a40")[k], "chrome"))
            p.box((-0.012, 0.034, -0.11), (0.012, 0.038, -0.06), "plastic", srgb("#a02020", "plastic"))
        cable(p, [(w - 0.03, -t - 0.008, 1.42), (w - 0.035, -t - 0.012, 1.32), (w - 0.03, -t - 0.01, 1.24)], 0.004, BRASS_C, 3, mat="chrome")
        with at(p, (cx, t + 0.012, 1.5), 180):
            wreath(a, rng, 0.17, "warm")


def entry(a: Asset) -> None:
    p, rng, first = a.near, np.random.default_rng(51), len(a.near.faces)
    x0, y0, x1, y1 = ENTRY
    # Slate, laid in 1965 by somebody with an eye for it.
    level(p, x0, y0, x1, y1, 0.0, "concrete", srgb("#57524a", "concrete"))
    nx, ny = 5, 5
    gx, gy = np.meshgrid(np.linspace(0, 1, nx + 1), np.linspace(0, 1, ny + 1), indexing="ij")
    j = rng.uniform(-0.055, 0.055, (nx + 1, ny + 1, 2))
    j[[0, -1], :, 0] = 0
    j[:, [0, -1], 1] = 0
    gx, gy = x0 + (x1 - x0) * (gx + j[..., 0]), y0 + (y1 - y0) * (gy + j[..., 1])
    for i in range(nx):
        for k in range(ny):
            q = np.array([(gx[i + a_, k + b_], gy[i + a_, k + b_]) for a_, b_ in ((0, 0), (1, 0), (1, 1), (0, 1))])
            mid = q.mean(0)
            q = mid + (q - mid) * (1 - 0.013 / np.linalg.norm(q - mid, axis=1, keepdims=True))
            p.poly([(*v, 0.0035) for v in q], "concrete", dim(srgb(SLATE[int(rng.integers(4))], "concrete"), float(rng.uniform(0.75, 1.15))))
    p.box((x0 - 0.012, y0, 0), (x0 + 0.012, y1 + 0.012, 0.008), "metal", srgb("#a58a5a", "metal"), skip="b")
    p.box((x0, y1 - 0.012, 0), (x1, y1 + 0.012, 0.008), "metal", srgb("#a58a5a", "metal"), skip="b")
    front_leaf(a, rng)
    # The mat, kicked askew, and what the wind brought
    with at(p, (0.0, 0.53, 0.004), 5):
        p.bevel_box((-0.38, -0.23, 0), (0.38, 0.23, 0.016), 0.006, "wool", srgb("#5a4028", "wool"))
        with flatly(p, 0, 0, 0.0165):
            write(p, "WELCOME", 0, -0.02, 0.085, srgb("#2a1c12", "wool"), pen=0.2, mat="wool", middle=True)
    drift(p, -0.09, 0.30, 0.34, 0.2, 0.062, 3)
    drift(p, 0.17, 0.42, 0.2, 0.15, 0.036, 8)
    drift(p, -0.30, 0.55, 0.12, 0.11, 0.022, 5)
    for _ in range(9):  # lumps off a boot
        x, y = float(rng.uniform(-0.45, 0.35)), float(rng.uniform(0.6, 1.25))
        drift(p, x, y, 0.018, 0.015, 0.012, int(rng.integers(99)), 6)
    wet = (0.085, 0.08, 0.078, 0)
    for x, y, r, s in ((-0.12, 0.92, 0.15, 2), (0.22, 0.74, 0.1, 5), (-0.4, 0.78, 0.075, 9), (0.05, 1.3, 0.06, 4), (-0.26, 1.18, 0.035, 7)):
        spill(p, blob(x, y, r, s, 26 if r > 0.05 else 12), 0.0042, "plastic", wet)
    # In he came, five steps, each fainter, and there they end.
    soak = (0.075, 0.052, 0.036, 0)
    for i, (x, y, yaw, left) in enumerate(((-0.05, 1.12, 4, False), (-0.19, 1.45, 8, True), (-0.10, 1.95, 14, False), (-0.33, 2.3, 22, True), (-0.36, 2.72, 30, False))):
        stone = y < y1
        sole(p, x, y, yaw, left, "linoleum" if stone else "carpet", (0.16, 0.15, 0.14, 0) if stone else dim(soak, 1 + 0.25 * (i - 2)))
    # Pegs: hers, the baby's, a scarf; his and her mother's are bare.
    with on(p, "E", 0.95, 1.42, 1.62):
        p.bevel_box((-0.31, -0.02, -0.045), (0.31, 0, 0.045), 0.006, "oak", (0.44, 0.34, 0.26, 0))
        for k in range(5):
            x = -0.24 + 0.12 * k
            p.tube([(x, -0.018, 0), (x, -0.06, 0.006), (x, -0.066, 0.02)], [0.007, 0.007, 0.011], "oak", 6, (0.4, 0.3, 0.22, 0))
        with at(p, (-0.24, -0.015, -0.005)):
            coat(p, srgb("#8a2a50", "cloth_plain"), 0.72, rng, 0.3)
        for s in (-1, 1):  # mittens on a string through her sleeves
            with at(p, (-0.24 + s * 0.17, -0.1, -0.66)):
                puff(p, (-0.03, -0.018, -0.1), (0.03, 0.018, 0.0), 0.017, "wool", srgb("#d8cdb0", "wool"))
                puff(p, (0.02, -0.012, -0.055), (0.045, 0.012, -0.015), 0.011, "wool", srgb("#d8cdb0", "wool"))
        with at(p, (0.12, -0.015, -0.005)):
            coat(p, srgb("#5a86a8", "cloth_plain"), 0.38, rng, 0.2)
        for k in (0, 1):  # a long scarf over its peg
            p.grid(lambda u, v, k=k: np.c_[0.0 + 0.07 * (u - 0.5) + 0.035 * k, -0.045 - 0.03 * k + 0.006 * np.sin(v * 9), 0.012 - (0.62 + 0.13 * k) * (1 - v)], 2, 5, "wool", srgb("#1e4a30" if k else "#8c1a1c", "wool"))
    # A rubber tray, small boots that dripped into it, and his other shoes
    with on(p, "E", 0.95, 1.45, 0.004):
        p.box((-0.33, -0.34, 0), (0.33, -0.02, 0.012), "rubber", skip="b")
        for k, (x, yaw, scale, hue) in enumerate(((-0.24, 12, 0.72, "#8a2a50"), (-0.13, -4, 0.72, "#8a2a50"), (0.0, 5, 0.42, "#c8a030"), (0.07, 24, 0.42, "#c8a030"))):
            with at(p, (x, -0.14, 0.012), yaw, scale=scale):
                boot(p, srgb(hue, "plastic"))
        for x, yaw in ((0.18, 8), (0.28, -3)):
            with at(p, (x, -0.17, 0.012), yaw):
                p.box((-0.045, -0.14, 0), (0.045, 0.13, 0.025), "rubber", skip="b")
                puff(p, (-0.043, -0.135, 0.02), (0.043, 0.01, 0.075), 0.032, "plastic", srgb("#4a2f1c", "plastic"), skip="b")
                puff(p, (-0.04, -0.02, 0.02), (0.04, 0.125, 0.1), 0.03, "plastic", srgb("#4a2f1c", "plastic"), skip="b")
        spill(p, blob(-0.19, -0.2, 0.06, 3), 0.0128, "plastic", (0.05, 0.05, 0.055, 0))
    # The narrow table where everything lands. The coffee has a skin on it.
    a.solid_box(0.66, 1.78, 0.95, 2.28)
    a.solid_box(0.64, 1.1, 0.95, 1.76, 0.4)
    with on(p, "E", 0.95, 2.02):
        with at(p, (0, -0.15, 0)):
            table(p, 0.5, 0.27, 0.76, "walnut", (0.8, 0.7, 0.62, 0), shelf=True, over=0.025)
        with at(p, (0, 0, 1.45), roll=-0.8):  # a glass gone brown at its corners
            glass(p, 0.36, 0.5)
        with at(p, (0.17, -0.19, 0.76), 200):
            mug(p, srgb("#c9b48c", "trim"), inside="#241509")
            p.poly([(q[0], q[1], 0.0785) for q in blob(0.008, 0.004, 0.02, 4, 8)], "paint", srgb("#5a4028"))
        with at(p, (0.04, -0.2, 0.76), 12):  # the tester for old bulbs: a grey box, two contacts, a lamp that says yes
            p.bevel_box((-0.05, -0.03, 0), (0.05, 0.03, 0.04), 0.006, "plastic", srgb("#8a8a80", "plastic"))
            quad(p, -0.04, 0.008, 0.012, 0.03, "paper", ink("#c8503c"), -0.0305)
            ball(p, (0.032, -0.03, 0.02), 0.007, "lit", glow("#ff8020", 2.2), 6, 4)
            cable(p, [(0.05, 0, 0.015), (0.1, 0.04, 0.005), (0.09, 0.11, 0.004), (0.02, 0.12, 0.004)], 0.0022, srgb("#1a1a1a", "plastic"), 3)
        with at(p, (-0.13, -0.15, 0.76), -14):  # a carton of spares
            carton(p, 0.17, 0.12, 0.065, ink("#a8322c"), 0.03, ink("#c8b88c"), (125, 100, 95, 130))
            for i in range(7):
                x, y = -0.06 + 0.02 * i, -0.03 + 0.03 * (i % 3)
                p.lathe([(0.004, -0.02), (0.0125, -0.008), (0.0145, 0.004), (0.009, 0.02), (0.0006, 0.03)], "plastic", 7, (x, y, 0.05), srgb(("#a81414", "#1c3a8a", "#1c6a2c", "#c06010", "#c89018")[i % 5], "plastic"))
        with at(p, (0, -0.14, 0.166)):
            folded(p, 0.2, 0.16, 0.05, srgb("#8a6a3a", "wool"), "wool", 2)
        for i in range(4):  # the post
            with at(p, (0.2 - 0.004 * i, -0.09, 0.762 + 0.0025 * i), 8 * i - 14):
                level(p, -0.055, -0.035, 0.055, 0.035, 0, "paper", ink(("#e0d8c4", "#c8d0d8", "#e8e2d0", "#a83a34")[i]))
    closet(a, rng)
    # He was looking for the dead one. Half of them burn, on the floor, where he put them down.
    lights_heap(a, rng, [(0.93, 1.78, 0.3), (0.86, 1.8, 0.03), (0.6, 1.92, 0.012), (0.5, 2.1, 0.012), (0.62, 2.24, 0.03), (0.74, 2.08, 0.04), (0.6, 1.98, 0.05), (0.46, 2.0, 0.03), (0.42, 2.2, 0.012), (0.56, 2.34, 0.012), (0.7, 2.2, 0.05), (0.66, 2.02, 0.06), (0.52, 2.1, 0.06),
                         (0.5, 2.26, 0.05), (0.62, 2.12, 0.07), (0.72, 1.95, 0.05)], 0.15, (0, 0.55), 40)
    with on(p, "E", 0.95, 1.80, 0.3):
        p.box((-0.018, -0.035, -0.008), (0.018, -0.006, 0.03), "plastic", srgb("#12301c", "plastic"), skip="k")
    woven(p, first)


def closet(a: Asset, rng: np.random.Generator) -> None:
    """Behind the door in the corner: winter of four people, the sweeper, games on the shelf."""
    p = a.near
    a.solid_box(1.0, 3.5, 1.7, 4.3)
    p.box((1.05, 3.5, 1.78), (1.45, 4.3, 1.8), "trim", TRIM, skip="lfk")
    p.tube([(1.36, 3.5, 1.68), (1.36, 4.3, 1.68)], 0.014, "oak", 6, caps=False)
    for y, hue, long, w, yaw in ((3.64, "#2c3a30", 0.95, 0.46, 4), (3.86, "#7a2a34", 0.8, 0.4, 3), (4.06, "#3a4a6a", 0.7, 0.36, 9)):
        with at(p, (1.37, y, 1.69), yaw):  # across the rod
            garment(p, w * 0.92, long, srgb(hue, "cloth_plain"), rng, sleeves=0.56, deep=0.06)
    for z, hue, h, yaw in ((1.8, "#8a2420", 0.05, 0), (1.85, "#2a4a7a", 0.045, -5), (1.895, "#c8a030", 0.06, 4)):
        with at(p, (1.24, 3.7, z), 90 + yaw):
            p.box((-0.13, -0.17, 0), (0.13, 0.17, h - 0.002), "paper", ink(hue), skip="b")
    with at(p, (1.22, 4.06, 1.8), 80):
        folded(p, 0.34, 0.26, 0.16, srgb("#4a6a58", "wool"), "wool", 6)
    with at(p, (1.24, 4.12, 0), -96):  # an upright sweeper, its bag slack
        p.bevel_box((-0.15, -0.14, 0.01), (0.15, 0.1, 0.13), 0.03, "plastic", srgb("#8a3a2c", "plastic"))
        p.tube([(0, 0.06, 0.1), (0, 0.08, 0.6), (0, 0.09, 1.05), (0, 0.04, 1.14)], [0.014, 0.012, 0.012, 0.014], "chrome", 6)
        puff(p, (-0.085, -0.02, 0.18), (0.085, 0.07, 0.78), 0.05, "cloth_plain", srgb("#5a5a4a", "cloth_plain"), 0.02, wob=0.012)


def glass(p: Mesh, w: float, h: float) -> None:
    """A mirror in a moulded frame, middle at the origin."""
    b = 0.035
    for x0, z0, x1, z1 in ((-w / 2, -h / 2, w / 2, -h / 2 + b), (-w / 2, h / 2 - b, w / 2, h / 2), (-w / 2, -h / 2 + b, -w / 2 + b, h / 2 - b), (w / 2 - b, -h / 2 + b, w / 2, h / 2 - b)):
        p.bevel_box((x0, -0.026, z0), (x1, 0, z1), 0.007, "walnut", (0.9, 0.8, 0.7, 0))
    a, c = w / 2 - b, h / 2 - b
    v = np.array([(-a, -0.008, -c), (a, -0.008, -c), (a, -0.008, c), (-a, -0.008, c), (0, -0.008, 0)])
    dark, clear = (0.1, 0.085, 0.06, 0), (0.24, 0.24, 0.23, 0)
    p.add(v, [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], "chrome", np.array([dark, dark, dark, dark, clear]))


def tube_set(a: Asset, w: float, room: str, much: float) -> list[list[float]]:
    """The television: a big tube in a grey box, 1991. Its picture is one flat rectangle, laid 0 to 1 across and up, for the page to draw on. Gives its corners in the asset's axes."""
    p = a.near
    h, d = w * 0.82, w * 0.72
    dark, face = srgb("#232327", "plastic"), srgb("#1a1a1d", "plastic")
    sw, sh = w * 0.8, w * 0.6
    cz = h - 0.045 - sh / 2 - 0.02
    # Front frame round the glass, sloping in to it
    x0, x1, z0, z1 = -sw / 2, sw / 2, cz - sh / 2, cz + sh / 2
    outer, inner = [(-w / 2, 0.0, 0.012), (w / 2, 0.0, 0.012), (w / 2, 0.0, h), (-w / 2, 0.0, h)], [(x0, 0.022, z0), (x1, 0.022, z0), (x1, 0.022, z1), (x0, 0.022, z1)]
    lip = [(x0 - 0.02, 0.0, z0 - 0.02), (x1 + 0.02, 0.0, z0 - 0.02), (x1 + 0.02, 0.0, z1 + 0.02), (x0 - 0.02, 0.0, z1 + 0.02)]
    p.add(np.array(outer + lip), [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)], "plastic", dark)
    p.add(np.array(lip + inner), [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)], "plastic", face)
    p.box((-w / 2, 0, 0.012), (w / 2, d * 0.4, h), "plastic", dark, skip="f")
    p.bevel_box((-w * 0.4, d * 0.35, 0.03), (w * 0.4, d, h * 0.88), 0.03, "plastic", face)
    for i in range(6):
        p.box((-w * 0.3, d * 0.5 + 0.03 * i, h * 0.88), (w * 0.3, d * 0.5 + 0.03 * i + 0.012, h * 0.884), "plastic", dim(dark, 0.4), skip="b")
    corners = np.array([(x0, 0.0215, z0), (x1, 0.0215, z0), (x1, 0.0215, z1), (x0, 0.0215, z1)])
    p.add(corners, [(0, 1, 2, 3)], "screen", np.array([(0.25, 0.36, 0.75, 0.045), (0.25, 0.36, 0.75, 0.045), (0.34, 0.46, 0.85, 0.055), (0.34, 0.46, 0.85, 0.055)]), uv=np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float))
    # A flap with its sockets open, three plugs in it, buttons, the lamp that says it is on
    quad(p, 0.06, 0.03, 0.2, 0.062, "plastic", dim(dark, 0.35), -0.0006)
    for i, hue in enumerate(("#c8a818", "#c8c4b8", "#a81818")):
        with at(p, (0.09 + 0.032 * i, 0, 0.046), pitch=90):
            p.lathe([(0.006, 0), (0.006, 0.026), (0.003, 0.034)], "plastic", 6, tint=srgb(hue, "plastic"))
    PLUGS[:] = [p.world((0.122, -0.035, 0.044))]
    for i in range(6):
        p.box((-0.2 + 0.03 * i, -0.004, 0.04), (-0.182 + 0.03 * i, 0, 0.05), "plastic", srgb("#55555c", "plastic"), skip="k")
    quad(p, -w * 0.45, 0.042, -w * 0.45 + 0.008, 0.049, "lit", glow("#ff2010", 2.5), -0.0008)
    a.lamp("tv", (0, -0.14, cz), much, (0.63, 0.75, 1.0), 0.14, room)
    a.sound("tv", (0, 0, cz))
    return [[round(float(q), 4) for q in p.world(c)] for c in corners]


SCREEN: list[list[float]] = []
PLUGS: list[np.ndarray] = []
STEAM: list[list[float]] = []


def recorder_and_tapes(a: Asset, rng: np.random.Generator) -> None:
    """Under the set: the recorder that has blinked 12:00 since it was bought, and every Christmas they have."""
    p = a.near
    with at(p, (-0.13, -0.18, 0.165)):
        recorder(p)
        with at(p, (0.02, 0.05, 0.09), 4):
            tape(p, "XMAS 94")
        with at(p, (0.0, 0.045, 0.1155), -6):
            tape(p, "XMAS 95")
    with at(p, (0.2, -0.18, 0.166)):  # the rest, on their edges, and the family wrote on those too
        for i, (label, hue) in enumerate((("XMAS 91", "#1a1a1e"), ("BABY", "#1a1a1e"), ("XMAS 92", "#26262c"), ("", "#c4b8a0"), ("XMAS 93", "#1a1a1e"))):
            x = 0.012 + 0.0285 * i
            p.box((x - 0.0128, 0.004 * (i % 3), 0), (x + 0.0128, 0.104, 0.187), "plastic", srgb(hue, "plastic"), skip="b")
            quad(p, x - 0.0085, 0.02, x + 0.0085, 0.165, "paper", ink("#ddd6c2"), 0.004 * (i % 3) - 0.0008)
            if label:
                with at(p, (x + 0.0055, 0.004 * (i % 3) - 0.001, 0.03), roll=-90):
                    write(p, label, 0, 0, 0.0105, ink("#1c2a5a"), pen=0.17)


def living(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    rng = np.random.default_rng(29)
    c = Room(a, 5.35, 4.12, CEIL, 29, {"name": "living", "window": (1.95, 2.4, 1.45, 0.55), "lights": "multi"})
    with at(p, (-4.40, 0.18, 0)):
        k = len(p.faces)
        c.dress("drapes", "#b8a070")
        cloth = [k + i for i, m in enumerate(p.mats[k:]) if m == "curtain"]
        assert cloth == list(range(cloth[0], cloth[-1] + 1)), "the drapes are no longer one run of faces"
        backed(p, cloth[0], (0, 0.004, 0), cloth[-1] + 1)
    # --- The tree, at the glass: its good side to the room, but the street has to see one too
    tx, ty = -1.46, 0.97
    with at(p, (tx, ty, 0)):
        k = len(p.faces)
        tree(a, "living", rng, h=2.2, r=0.76, lights="multi", minis=60, c7=26, balls=58, strands=40, tinsel=0, fronds=150, seen=82, string=60)
        tree(a, "living", np.random.default_rng(5), h=2.2, r=0.72, lights="multi", minis=26, c7=14, balls=20, strands=0, tinsel=0, fronds=50, seen=-98, top="none", skirt="", string=62)
        for i in range(k, len(p.faces)):  # one walks round this tree: its heart is a mass of needles in shade, not a hole
            if p.mats[i] == "needles":
                p.tints[i] = np.tile((0.5, 0.78, 0.5, 0.0), (len(p.tints[i]), 1))
        festoon(p, 2.2, 0.76, 4, (0.6, 0.6, 0.62, 0))
        for x, y, z, much in ((0.2, 0.3, 0.75, 0.035), (0.16, 0.2, 1.25, 0.03), (0.1, 0.12, 1.65, 0.02)):  # so many small bulbs among the boughs light its heart: gathered into three
            a.lamp("figure", (x, y, z), much, (1, 0.45, 0.16), 0.08, "living")
        a.solid_circle((0, 0), 0.5)
    for x, y, yaw, w, d, h, paper, stack in ((-2.13, 1.32, 14, 0.4, 0.3, 0.2, 0, 0), (-2.1, 1.34, -9, 0.3, 0.24, 0.11, 4, 0.203), (-2.32, 0.92, -22, 0.34, 0.26, 0.15, 6, 0), (-1.75, 1.62, 32, 0.32, 0.22, 0.1, 3, 0), (-1.32, 1.66, -12, 0.42, 0.24, 0.17, 1, 0), (-1.3, 1.67, 9, 0.22, 0.2, 0.09, 5, 0.173),
                                          (-0.92, 1.42, 40, 0.26, 0.26, 0.24, 2, 0), (-2.2, 0.5, 5, 0.3, 0.22, 0.22, 7, 0)):
        with at(p, (x, y, stack), yaw):
            present(p, w, d, h, rng, paper)
    with at(p, (-1.72, 1.62, 0.1), 32):  # somebody has been at this one, just the one corner
        p.poly([(0.05, -0.112, -0.012), (0.161, -0.112, -0.05), (0.161, -0.111, 0.001), (0.09, -0.111, 0.001)], "paper", ink("#30508a"))
        p.grid(lambda u, v: np.c_[0.05 + 0.1 * u, -0.112 - 0.05 * v, -0.012 + 0.03 * v - 0.03 * u + 0.012 * np.sin(u * 9)], 3, 2, "paper", (0.8, 0.77, 0.7, 0))
    # --- What is left out for him, on her own small chair by the tree
    with at(p, (-2.56, 0.62, 0), 158):
        put(p, borrow("chair"), scale=0.72)
        top = 0.345
        with at(p, (0.0, -0.02, top)):
            level(p, -0.15, -0.14, 0.15, 0.13, 0.001, "cloth_plain", srgb("#a8262a", "cloth_plain"))
            with at(p, (-0.04, 0.02, 0.003)):
                cookies(p, rng, 5)
            with at(p, (0.115, -0.05, 0.002)):
                milk(p, 0.8)
            p.tube([(-0.12, -0.115, 0.014), (-0.02, -0.12, 0.012), (0.03, -0.122, 0.01)], [0.013, 0.009, 0.002], "paint", 6, srgb("#c86a18"))
        a.solid_circle((0, 0), 0.2, 0.9)
    # --- The sofa against the far wall, the quilt, the two lamps, the snow over it
    sx = -2.28
    with at(p, (sx, 3.84, 0)):
        couch(p, 2.0)
        a.solid_box(-1.0, -0.45, 1.0, 0.46, 0.9)
        afghan(p, 0.52, 0.66, ("#2a2420", "#c89030", "#a83c24", "#3a6a4a", "#c8bca0", "#34507a"))
        with at(p, (-0.68, 0.0, 0.45), -14, pitch=-14):
            cushion(p, 0.42, "plaid", (0.9, 0.62, 0.5, 0))
        with at(p, (-0.12, -0.06, 0.462), 12):  # a book on its face
            for s in (-1, 1):  # two thick halves leaning on each other, the boards standing out round the pages
                for x, y, z0, t, tint in ((0.112, 0.082, 0.0, 0.004, ink("#2e4632")), (0.106, 0.077, -0.013, 0.013, (0.95, 0.9, 0.78, 0))):
                    v = [(0, -y, 0.046 + z0), (s * x, -y, 0.016 + z0), (s * x, y, 0.016 + z0), (0, y, 0.046 + z0)]
                    v += [(a_, b_, c_ + t) for a_, b_, c_ in v]
                    f = [(4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6)]
                    p.add(np.array(v), f if s > 0 else [q[::-1] for q in f], "paper", tint)
            p.tube([(0, -0.082, 0.047), (0, 0.082, 0.047)], 0.006, "paper", 6, ink("#22351f"))
        with at(p, (0.2, -0.32, 0.462), -8):  # knitting put down in the middle of a row: one small sock is done
            with flatly(p, -0.02, 0.05, 0.004, 28):
                stocking(p, srgb("#c8a030", "wool"), cuff=srgb("#c8bca0", "wool"), tall=0.17, full=0.0)
            for q in (-1, 1):
                p.tube([(0.02, -0.09 + 0.03 * q, 0.016), (0.24, -0.03 - 0.05 * q, 0.022)], 0.0028, "metal", 4, srgb("#8a9aa8", "metal"))
                ball(p, (0.24, -0.03 - 0.05 * q, 0.022), 0.006, "plastic", srgb("#a02020", "plastic"), 5, 3)
            with flatly(p, 0.09, -0.02, 0.014, 60):
                p.grid(lambda u, v: np.c_[0.09 * (u - 0.5), 0.004 * np.sin(v * 7), -0.1 * v], 2, 3, "wool", srgb("#c8a030", "wool"))
            ball(p, (0.17, 0.05, 0.035), 0.036, "wool", srgb("#c8a030", "wool"), 11, 7)
            cable(p, [(0.06, 0.02, 0.02), (0.11, 0.06, 0.004), (0.15, 0.06, 0.006)], 0.0018, srgb("#c8a030", "wool"), 3, mat="wool")
    with on(p, "N", sx, 4.30, 1.62, roll=0.7):
        picture(p, 1.0, 0.66, "snow", rng, "metal", srgb("#8a6a30", "metal"), 0.07)
    for s, much in ((-1, 0.36), (1, 0.32)):
        with at(p, (sx + s * 1.3, 4.0, 0), 7 * s):
            put(p, borrow("plant_stand"), scale=(1.15, 1.15, 0.78))
            a.solid_circle((0, 0), 0.2)
            with at(p, (0, 0, 0.595)):
                lamp_table(a, "living", "ginger", 0.68, much)
            if s > 0:
                with at(p, (-0.13, -0.12, 0.597), 30):
                    photo(p, 0.11, 0.14, "school3", "metal", srgb("#a8843c", "metal"), 0.01, stand=True)
            else:
                with at(p, (0.13, -0.1, 0.597), -20):  # glasses on the paper's crossword
                    level(p, -0.08, -0.1, 0.08, 0.1, 0.002, "paper", ink("#cfc8b4"))
                    for q in range(9):
                        level(p, -0.05 + 0.025 * (q % 3) * 1.3, -0.04 + 0.03 * (q // 3), -0.03 + 0.025 * (q % 3) * 1.3, -0.018 + 0.03 * (q // 3), 0.0025, "paper", ink("#2a2620"))
    with on(p, "N", sx, 4.30, 2.17):
        cards(c, 1.9, 11)
    for s, what in ((-1, "wedding"), (1, "baby")):
        with on(p, "N", sx + s * 0.76, 4.30, 1.6, roll=-1.2 * s):
            photo(p, 0.25, 0.32, what, "walnut", border=0.022, mount=0.018)
    # --- The low table: cocoa for two, one of them hardly touched
    with at(p, (-2.4, 2.78, 0), -4):
        k = len(p.faces)
        put(p, borrow("table_low"), scale=(0.62, 0.92, 0.76))
        for i in range(k, len(p.faces)):
            p.uvs[i] = p.uvs[i] * 2.4
        top = float(borrow("table_low")["v"][:, 2].max()) * 0.76
        a.solid_box(-0.5, -0.27, 0.5, 0.27, top)
        with at(p, (0.18, -0.07, top)):
            for i, (x, y, hue) in enumerate(((0, 0, "#8c1a1c"), (0.15, 0.1, "#1e4a30"))):
                with at(p, (x, y, 0), 60 - 130 * i):
                    disc(p, (0, 0, 0.002), 0.052, "oak", (0.3, 0.24, 0.2, 0), 10)
                    with at(p, (0, 0, 0.003)):
                        mug(p, srgb(hue, "trim"), inside="#4a2814")
                        for k in range(5 - 3 * i):
                            t = k * 1.3
                            p.bevel_box((0.017 * math.cos(t) - 0.007, 0.017 * math.sin(t) - 0.007, 0.076), (0.017 * math.cos(t) + 0.007, 0.017 * math.sin(t) + 0.007, 0.088), 0.004, "trim", (0.68, 0.66, 0.62, 0))
                    STEAM.append([round(float(q), 3) for q in p.world((0, 0, 0.1))])
        with at(p, (-0.3, 0.02, top), 18):  # what is on tonight
            for i, hue in enumerate(("#c8bca0", "#24406e")):
                with at(p, (0.01 * i, 0, 0.004 * i), 11 * i):
                    p.box((-0.065, -0.09, 0), (0.065, 0.09, 0.005), "paper", ink(hue), skip="b")
            with flatly(p, 0.01, 0, 0.0095, 11):
                write(p, "TV WEEK", 0, 0.045, 0.026, ink("#e8d060"), pen=0.2, middle=True)
                quad(p, -0.045, -0.07, 0.045, 0.03, "paper", ink("#a83a34"), -0.0006)
        with at(p, (-0.08, -0.12, top), 64):  # its clicker
            p.bevel_box((-0.026, -0.09, 0), (0.026, 0.09, 0.022), 0.006, "plastic", srgb("#1c1c20", "plastic"))
            for i in range(10):
                level(p, -0.017 + 0.013 * (i % 3), -0.06 + 0.026 * (i // 3), -0.009 + 0.013 * (i % 3), -0.045 + 0.026 * (i // 3), 0.0226, "plastic", srgb("#8a8a90" if i else "#b02820", "plastic"))
        with at(p, (0.38, 0.12, top), -20):  # a cracker bowl of nuts, and the cracker for them
            p.lathe([(0.04, 0), (0.085, 0.035), (0.095, 0.05), (0.088, 0.05), (0.05, 0.018)], "walnut", 12)
            for i in range(9):
                t = i * 2.4
                ball(p, (0.017 * i**0.6 * math.cos(t), 0.017 * i**0.6 * math.sin(t), 0.036 + 0.006 * (i % 2)), 0.015, "oak", (0.42, 0.3, 0.2, 0), 5, 3)
    # --- His chair, her father's cardigan on it
    with at(p, (-3.72, 1.12, 0), 62):
        armchair(c, (1.5, 0.95, 0.9), "#3c5a4a")
        a.solid_box(-0.42, -0.42, 0.42, 0.42, 1.0)
    # --- The set, plugged into nothing now
    with on(p, "W", -4.38, 2.47), at(p, (0, -0.24, 0), -4):
        table(p, 0.84, 0.44, 0.5, "oak", (0.44, 0.35, 0.28, 0), shelf=True)
        a.solid_box(-0.43, -0.25, 0.43, 0.25)
        with at(p, (-0.02, -0.17, 0.5)):
            SCREEN[:] = tube_set(a, 0.66, "living", 0.09)
        recorder_and_tapes(a, rng)
        with at(p, (0.16, -0.08, 0.5 + 0.66 * 0.82), -16):  # this year's, still blank, and the pen for it
            p.box((-0.1, -0.05, 0), (0.1, 0.06, 0.026), "paper", ink("#24406e"), skip="b")
            with at(p, (-0.03, -0.055, 0.0265)):
                tape(p, "")
    p.tube([(-4.2, 2.71, 0.98), (-4.32, 2.8, 1.35), (-4.25, 2.88, 1.62)], 0.002, "metal", 3, caps=False)
    p.tube([(-4.2, 2.75, 0.98), (-4.12, 2.45, 1.3), (-4.18, 2.3, 1.52)], 0.002, "metal", 3, caps=False)
    # The lead goes over the carpet to where she stood, and ends
    end = cable(p, [np.linalg.solve(p.frames[-1], [*PLUGS[0], 1])[:3], (-3.82, 2.57, 0.42), (-3.8, 2.53, 0.012), (-3.74, 2.32, 0.007), (-3.6, 2.12, 0.007), (-3.42, 2.16, 0.007), (-3.25, 1.92, 0.007), (-3.0, 1.78, 0.007), (-2.93, 1.66, 0.01)], 0.0045, None, 4, 5)[-1]
    for i, hue in enumerate(("#c8a818", "#c8c4b8", "#a81818")):
        q = 0.9 + 0.5 * i
        tip = end + (0.09 * math.cos(q), 0.09 * math.sin(q) - 0.02, -0.003)
        p.tube([end, (end + tip) / 2 + (0.01, 0, 0), tip], 0.0022, "plastic", 3, srgb("#17171a", "plastic"), caps=False)
        way = np.array([math.cos(q), math.sin(q), 0])
        p.tube([tip, tip + way * 0.022, tip + way * 0.03], [0.005, 0.005, 0.002], "plastic", 6, srgb(hue, "plastic"))
    tripod(p, -2.86, 1.42)
    a.solid_circle((-2.86, 1.42), 0.16, 1.2)
    # --- Stockings on the shelf by the chair, four, the last one very small
    with on(p, "W", -4.40, 1.3, 1.42):
        p.box((-0.62, -0.15, 0), (0.62, 0, 0.022), "oak", (0.42, 0.34, 0.28, 0), skip="k")
        for x in (-0.5, 0.5):
            p.box((x - 0.012, -0.12, -0.12), (x + 0.012, 0, 0), "oak", (0.42, 0.34, 0.28, 0), skip="kt")
        for i, (x, hue, tall) in enumerate(((-0.42, "#6e1014", 0.42), (-0.13, "#17452a", 0.42), (0.15, "#7e1416", 0.4), (0.4, "#c8b890", 0.24))):
            with at(p, (x, -0.152, 0.004), roll=float(rng.uniform(-3, 3))):
                stocking(p, srgb(hue, "wool"), tall=tall, full=0.12, stripes=(0.8, 0.76, 0.68, 0) if i == 1 else None)
        for x, k, hue in ((-0.45, 1.0, "#d8c8a8"), (-0.2, 1.2, "#8a3a30"), (0.12, 0.9, "#c8b890")):
            with at(p, (x, -0.07, 0.022), 14 * k - 10):
                cottage(p, k, hue)
        a.lamp("figure", (-0.18, -0.2, 0.1), 0.02, (1, 0.5, 0.16), 0.05, "living")
        with at(p, (0.42, -0.08, 0.022), -12):
            photo(p, 0.13, 0.17, "four", "metal", srgb("#a8843c", "metal"), 0.012, stand=True)
    # --- On the carpet: the baby's afternoon
    with at(p, (-3.12, 0.82, 0), 20):
        p.grid(lambda u, v: np.c_[(u - 0.5) * 0.62, (v - 0.5) * 0.52, 0.007 + 0.005 * np.sin(u * 14) * np.sin(v * 11)], 6, 5, "wool", srgb("#8aa8b8", "wool"))
        for i, (x, y, hue) in enumerate(((0.05, 0.02, "#a83a34"), (0.115, 0.03, "#c8a030"), (0.08, 0.025, "#34507a"), (-0.14, -0.1, "#3a6a4a"))):
            with at(p, (x, y, 0.01 + 0.045 * (i == 2)), 17 * i):
                p.bevel_box((-0.0225, -0.0225, 0), (0.0225, 0.0225, 0.045), 0.004, "paint", srgb(hue))
        ring_stack(p, -0.12, 0.12)
    with at(p, (-2.0, 2.2, 0), 30):
        crumple(p, 0.07, ink("#1e4a30"), 4)
    # A basket for magazines, with too many
    with at(p, (-4.16, 1.72, 0), 90):
        p.box((-0.2, -0.13, 0.01), (0.2, 0.13, 0.24), "wood_raw", (0.5, 0.36, 0.2, 0), skip="bt")
        for x0, y0, x1, y1 in ((-0.2, -0.13, -0.2, 0.13), (-0.2, 0.13, 0.2, 0.13), (0.2, 0.13, 0.2, -0.13), (0.2, -0.13, -0.2, -0.13)):  # its inside
            p.poly([(x0 * 0.97, y0 * 0.95, 0.012), (x1 * 0.97, y1 * 0.95, 0.012), (x1 * 0.97, y1 * 0.95, 0.24), (x0 * 0.97, y0 * 0.95, 0.24)], "wood_raw", (0.3, 0.2, 0.12, 0))
        level(p, -0.19, -0.12, 0.19, 0.12, 0.014, "wood_raw", (0.25, 0.17, 0.1, 0))
        for i in range(8):
            with at(p, (-0.16 + 0.042 * i, 0, 0.02), roll=6 - 2 * i):
                p.box((-0.004, -0.1, 0), (0.004, 0.1, 0.27 + 0.012 * (i * 5 % 3)), "paper", ink(("#8a2420", "#c8b890", "#2a4a7a", "#d8d0c0", "#3a5a3a", "#b88a30")[i % 6]), skip="b")
    woven(p, first)


def cushion(p: Mesh, size: float, mat: str, tint: tuple, pipe: tuple = (0.45, 0.2, 0.18, 0)) -> None:
    """Fat in the middle, pinched at its corners, a cord sewn round its edge; stands on that edge, face toward -y."""
    def f(u: np.ndarray, v: np.ndarray, s: float) -> np.ndarray:
        a, b = u * 2 - 1, v * 2 - 1
        pinch = 1 - 0.1 * (1 - np.abs(a) ** 3) * np.abs(b) ** 3 - 0.1 * (1 - np.abs(b) ** 3) * np.abs(a) ** 3
        thick = 0.085 * ((1 - a**2) * (1 - b**2)).clip(0) ** 0.42
        return np.c_[a * size / 2 * pinch * s, -thick * s + 0.012 * np.sin(b * 2.2), (b * pinch + 1) * size / 2]
    for s in (1, -1):
        p.grid(lambda u, v, s=s: f(u, v, s), 8, 8, mat, tint)
    t = np.linspace(0, 1, 7)[:-1]
    edge = np.vstack([np.c_[t, t * 0], np.c_[t * 0 + 1, t], np.c_[1 - t, t * 0 + 1], np.c_[t * 0, 1 - t], [(0, 0)]])
    p.tube(f(edge[:, 0], edge[:, 1], 1), 0.006, "cloth_plain", 4, pipe, caps=False)


def festoon(p: Mesh, h: float, r: float, turns: int, tint: tuple, stand: float = 0.13) -> None:
    """Tinsel laid round the tree from top to bottom, resting on the boughs and sagging between: two crossed ribbons with ragged edges. Follows the outline trees.tree gives its boughs."""
    body = h - stand - 0.17
    fine = np.linspace(0, 1, 1500)
    reach = lambda s: r * (np.clip(1.04 - s, 0, 1) ** 0.86) * (0.86 + 0.14 * np.clip(s / 0.12, 0, 1))
    way = lambda u: u * turns * 2 * math.pi + 0.7 + 0.4 * np.sin(u * 13)
    run = np.r_[0, np.cumsum(np.diff(way(fine)) * reach(0.08 + 0.84 * fine[1:]))]
    u = np.interp(np.arange(0, run[-1], 0.03), run, fine)
    s, q = 0.08 + 0.84 * u, way(u)
    sag = np.abs(np.sin(q * 2.5))
    rad = reach(s) * (1.03 + 0.06 * sag) + 0.016
    c = np.c_[rad * np.cos(q), rad * np.sin(q), stand + s * body + 0.09 - 0.12 * sag * (1 - 0.5 * u)]
    out = np.c_[np.cos(q), np.sin(q), q * 0]
    up = np.array([0, 0, 1.0])
    wide = np.where(np.arange(len(u)) % 2, 0.017, 0.006)[:, None] * (1 - 0.3 * u[:, None])
    n = len(u)
    for d in (out * 0.8 + up * 0.6, up * 0.8 - out * 0.6):
        v = np.vstack([c - d * wide, c + d * wide])
        turn = 1 if np.cross(v[1] - v[0], v[n] - v[0]) @ (out[0] * 0.5 + up) > 0 else -1  # it shows its face outward and up
        p.add(v, [(i, i + 1, n + i + 1, n + i)[::turn] for i in range(n - 1)], "tinsel", np.array([dim(tint, 1.25 if (i % n) % 2 else 0.6) for i in range(2 * n)]))


def couch(p: Mesh, wide: float) -> None:
    """The burgundy one with rolled arms: things.sofa, but each cushion whole, so that one can look down between them. Front edge y -0.45, back 0.45."""
    mat, t, dark = "cloth_plain", srgb("#742c30", "cloth_plain"), srgb("#521c20", "cloth_plain")
    deep, seat, arm = 0.9, 0.44, 0.2
    p.box((-wide / 2 + 0.02, -deep / 2 + 0.05, 0.02), (wide / 2 - 0.02, deep / 2, 0.3), mat, dim(t, 0.8), skip="bk")
    p.box((-wide / 2 + 0.03, deep / 2 - 0.12, 0.05), (wide / 2 - 0.03, deep / 2, 0.82), mat, dim(t, 0.8), skip="b")
    for s in (-1, 1):
        a, b = sorted((s * wide / 2, s * (wide / 2 - arm)))
        puff(p, (a + 0.02, -deep / 2 + 0.03, 0.02), (b - 0.02, deep / 2 - 0.05, 0.52), 0.04, mat, t, skip="bkt", shade=0.25)
        c = (a + b) / 2 + s * 0.02
        p.tube([(c, -deep / 2 + 0.015, 0.55), (c, 0, 0.556), (c, deep / 2 - 0.1, 0.57)], 0.115, mat, 14, t, caps=False)
        for r_, y, k, n in ((0.115, 0.015, 0.9, 14), (0.05, 0.011, 0.0, 7)):
            p.poly([(c + r_ * math.cos(q), -deep / 2 + y, 0.55 + r_ * math.sin(q)) for q in np.arange(n) / n * 2 * math.pi], mat, dim(t, k) if k else dark)
    each = (wide - 2 * arm) / 3
    for i, sag in enumerate((-0.004, -0.016, 0.003)):  # the middle one is where she sits
        a, b = -wide / 2 + arm + each * i + 0.001, -wide / 2 + arm + each * (i + 1) - 0.001
        ends = ("l" if i == 0 else "") + ("r" if i == 2 else "")
        puff(p, (a, -deep / 2, 0.27), (b, deep / 2 - 0.2, seat + sag), 0.035, mat, dim(t, (1.0, 1.05, 0.96)[i]), 0.02, 2, skip="bk" + ends)
        with at(p, (0, deep / 2 - 0.2, seat - 0.02), pitch=-9):
            puff(p, (a, -0.1, 0), (b, 0.1, 0.48 + sag), 0.045, mat, dim(t, (0.96, 1.0, 1.05)[i]), 0.03, 2, skip="bk" + ends)


def ring_stack(p: Mesh, x: float, y: float) -> None:
    p.lathe([(0.055, 0), (0.05, 0.012), (0.012, 0.014), (0.01, 0.14), (0.0005, 0.145)], "plastic", 9, (x, y, 0.01), srgb("#c8b890", "plastic"))
    for i, hue in enumerate(("#a82020", "#c86a18", "#c8a818")):
        z, r = 0.036 + 0.026 * i, 0.052 - 0.007 * i
        p.lathe([(r * 0.5, z - 0.012), (r, z - 0.006), (r, z + 0.006), (r * 0.5, z + 0.012)], "plastic", 10, (x, y, 0), srgb(hue, "plastic"))
    p.lathe([(0.012, -0.011), (0.03, -0.006), (0.03, 0.006), (0.012, 0.011)], "plastic", 10, (x + 0.12, y - 0.02, 0.023), srgb("#2f6a3a", "plastic"))


def tripod(p: Mesh, x: float, y: float) -> None:
    """Hers, set low, its plate empty; it points at the tree."""
    dark = srgb("#26262a", "metal")
    top = 0.98
    for i in range(3):
        q = 0.4 + i * 2.094
        foot, knee = np.array([x + 0.3 * math.cos(q), y + 0.3 * math.sin(q), 0.0]), np.array([x + 0.14 * math.cos(q), y + 0.14 * math.sin(q), 0.52])
        p.tube([(x + 0.02 * math.cos(q), y + 0.02 * math.sin(q), top - 0.08), knee], 0.011, "metal", 5, srgb("#8a8a90", "metal"), caps=False)
        p.tube([knee, foot + (0, 0, 0.012)], 0.0075, "metal", 5, dark, caps=False)
        ball(p, foot + (0, 0, 0.012), 0.013, "rubber", PLAIN, 5, 3)
        p.tube([(x, y, 0.42), knee - (0, 0, 0.02)], 0.004, "metal", 3, dark, caps=False)
    p.tube([(x, y, 0.4), (x, y, top)], 0.012, "metal", 6, dark)
    with at(p, (x, y, top), -20):
        p.bevel_box((-0.03, -0.045, 0), (0.03, 0.045, 0.028), 0.006, "plastic", srgb("#1c1c20", "plastic"))
        p.tube([(0.02, 0.04, 0.01), (0.05, 0.16, -0.05), (0.055, 0.2, -0.065)], [0.005, 0.005, 0.01], "plastic", 5, srgb("#1c1c20", "plastic"))
