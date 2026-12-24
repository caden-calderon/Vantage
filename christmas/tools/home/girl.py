"""The girl's room: she is eight, films everything, and makes her own pictures. World axes of the plan, floor at 0."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
from borrow import borrow, put
from clutter import desk
from kit import Asset, Mesh, Tint, srgb
from layout import CEIL, FLOOR
from living import woven
from rooms import Room, bed, poster
from sills import bear, cloth
from small import cable, flatly, garment, ink, pencil, sheet
from things import (
    at,
    ball,
    books,
    cells,
    crumple,
    dim,
    disc,
    glow,
    lamp_table,
    level,
    puff,
    quad,
    rod,
    star,
)
from walls import DOORS, on

WHITE: Tint = (0.44, 0.42, 0.38, 0)
"""Furniture he painted for her, trim's own white gone a little warm."""
CURTAIN = srgb("#d8b460", "curtain")
CLAY: Tint = (0.8, 0.78, 0.72, 0)


def cel(p: Mesh, w: float, h: float, *, man: tuple[float, float, float] | None = None, step: int = 0, house: tuple[float, float] | None = None, moon: tuple[float, float, float] | None = None, tracks: tuple[float, float] | None = None,
        ladder: tuple[float, float] | None = None, hill: float = 0.3, blank: bool = False, bare: bool = False) -> None:
    """One picture of her film, in felt pen on typing paper: upright, middle at the origin, places in it from 0 to 1. man: x, foot and height; step: how his legs go (0 stands on his ball); house: x and size;
    moon: x, z, radius; tracks: from where to where; ladder: x and how high; bare: only the pencil has been over it."""
    sheet(p, w, h, (0.98, 0.95, 0.86, 0))
    if blank:
        return
    b, layer = 0.05 * w, [0.0008]
    x_, z_ = (lambda u: -w / 2 + b + u * (w - 2 * b)), (lambda v: -h / 2 + b + v * (h - 2 * b))

    def shape(points: list[tuple[float, float]], dye: str) -> None:
        layer[0] += 0.0003
        p.poly([(x, -layer[0], z) for x, z in points], "paper", ink(dye))

    def line(u: tuple[float, float], v: tuple[float, float], dye: str, pen: float = 0.02) -> None:
        d = np.array(v) - u
        n = np.array([-d[1], d[0]]) / max(float(np.linalg.norm(d)), 1e-9) * pen * h / 2
        shape([tuple(np.array(u) - n), tuple(np.array(v) - n), tuple(np.array(v) + n), tuple(np.array(u) + n)], dye)

    def spot(x: float, z: float, r: float, dye: str, n: int = 8) -> None:
        shape([(x + r * math.cos(t), z + r * math.sin(t)) for t in np.arange(n) / n * 2 * math.pi + 0.3], dye)

    pencil_ = "#8a8780"
    if bare:
        for k in range(3):
            line((x_(0), z_(hill) + 0.0004 * k), (x_(1), z_(hill + 0.04)), pencil_, 0.008)
    else:  # sky in strokes that do not quite meet, snow left as paper
        shape([(x_(0), z_(hill)), (x_(0.5), z_(hill + 0.07)), (x_(1), z_(hill + 0.02)), (x_(1), z_(1)), (x_(0), z_(1))], "#27386e")
        for k in range(3 if h > 0.1 else 0):
            line((x_(0.03), z_(0.5 + 0.17 * k)), (x_(0.6 + 0.12 * k), z_(0.53 + 0.17 * k)), "#3a4f8e", 0.05)
    if moon:
        spot(x_(moon[0]), z_(moon[1]), moon[2] * h, "#e8c84a" if not bare else "#d8d2c0", 10)
        spot(x_(moon[0]) + moon[2] * h * 0.3, z_(moon[1]) + moon[2] * h * 0.2, moon[2] * h * 0.16, "#c8a838" if not bare else pencil_, 6)
    if house:
        x, z, s = x_(house[0]), z_(hill - 0.04), house[1] * h
        shape([(x - s * 0.9, z), (x + s * 0.9, z), (x + s * 0.9, z + s * 0.7), (x - s * 0.9, z + s * 0.7)], "#a8483a")
        shape([(x - s * 1.1, z + s * 0.68), (x + s * 1.1, z + s * 0.68), (x + s * 0.7, z + s * 1.15), (x - s * 0.7, z + s * 1.15)], "#5a4038")
        shape([(x - s * 0.62, z + s * 0.22), (x - s * 0.2, z + s * 0.22), (x - s * 0.2, z + s * 0.52), (x - s * 0.62, z + s * 0.52)], "#f0d060")
        shape([(x + s * 0.2, z), (x + s * 0.5, z), (x + s * 0.5, z + s * 0.52), (x + s * 0.2, z + s * 0.52)], "#30303c" if step else "#7a5a30")
    if ladder:
        x, z0, z1 = x_(ladder[0]), z_(hill - 0.08), z_(ladder[1])
        for s in (-0.035, 0.035):
            line((x + s * h * 1.4, z0), (x + s * h, z1), "#c88a48", 0.018)
        for k in range(1, 7):
            z = z0 + (z1 - z0) * k / 7
            line((x - 0.045 * h, z), (x + 0.045 * h, z), "#c88a48", 0.014)
    if tracks:
        n = max(3, round(abs(tracks[1] - tracks[0]) * 11))
        for k in range(n):
            u = tracks[0] + (tracks[1] - tracks[0]) * (k + 0.5) / n
            spot(x_(u), z_(hill * 0.5 + (0.05 if k % 2 else -0.02)), 0.018 * h, "#8898b8", 5)
    if man:
        x, z, s = x_(man[0]), z_(man[1]), man[2] * h
        snow, coal = ("#f4f2ec", "#28242a") if not bare else ("#ebe7da", pencil_)
        if step:
            for k in (-1, 1):
                foot = (x + k * s * 0.13 * step + s * 0.03, z + (0.04 * s if k * step < 0 else 0))
                line((x + k * s * 0.05, z + s * 0.24), foot, coal, 0.022)
                line(foot, (foot[0] + s * 0.07, foot[1]), coal, 0.024)
        z += s * 0.14 if step else 0
        for r, c in ((0.21, 0.2), (0.15, 0.5), (0.11, 0.72)):
            spot(x, z + s * c, s * r * 1.06, "#7888b0" if not bare else pencil_)
            spot(x, z + s * c, s * r, snow)
        line((x - s * 0.13, z + s * 0.8), (x + s * 0.13, z + s * 0.8), coal, 0.018)
        shape([(x - s * 0.08, z + s * 0.8), (x + s * 0.08, z + s * 0.8), (x + s * 0.07, z + s * 0.95), (x - s * 0.07, z + s * 0.95)], coal)
        shape([(x + s * 0.02, z + s * 0.69), (x + s * 0.17, z + s * 0.7), (x + s * 0.02, z + s * 0.735)], "#e07a20" if not bare else pencil_)
        for k in (-1, 1):
            line((x + k * s * 0.12, z + s * 0.52), (x + k * s * 0.27, z + s * (0.6 if k * (step or 1) > 0 else 0.42)), "#6a4a2c", 0.015)


def seen_only(p: Mesh, first: int, *where: tuple[float, float, float, float, float, float]) -> None:
    """Leaves out every face that turns its back on all eyes there can be: undersides, what stands against a wall. where: boxes eyes may be in, (x0, y0, z0, x1, y1, z1); half a space sees a face if a corner of one does.
    Quads that run to a point (the poles of round things) become the triangles they are."""
    eyes = np.array([(x, y, z) for x0, y0, z0, x1, y1, z1 in where for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
    v, keep = np.vstack(p.verts), []
    for i in range(first, len(p.faces)):
        q = v[list(p.faces[i])]
        if len(q) == 4:
            thin = np.linalg.norm(q - np.roll(q, -1, 0), axis=1) < 7e-4
            if thin.sum() == 1:
                left = [k for k in range(4) if k != int(np.argmax(thin))]
                p.faces[i], p.uvs[i], p.tints[i], q = tuple(p.faces[i][k] for k in left), p.uvs[i][left], p.tints[i][left], q[left]
        c = q.mean(0)
        n = np.cross(q - c, np.roll(q, -1, 0) - c).sum(0)
        size = np.linalg.norm(n)
        if size > 1e-12 and ((eyes - c) @ (n / size)).max() > (0 if len(q) == 3 else -0.02):  # a quad may be bent a little
            keep.append(i)
    for part in (p.faces, p.uvs, p.mats, p.tints, p.smooth):
        part[first:] = [part[i] for i in keep]


def curtain_backs(p: Mesh, spans: tuple[tuple[float, float, int], ...], z0: float, z1: float, y: float, tint: Tint, hold: float = 0.36, keep: float = 0.62) -> None:
    """What the street sees of a curtain, in the wall's frame: the page draws only the front of a cloth. spans: from, to, tied to which side."""
    with at(p, (0, y + 0.012, 0), 180):
        for x0, x1, tie in spans:
            cloth(p, False, -x1, -x0, z0, z1, 0, tint, 1.0, 0.13, 0.02, -tie, hold=hold, keep=keep)


def closet_leaves(a: Asset) -> None:
    """Two leaves, folded half open: the first turns at the jamb, the second runs back to the track."""
    p, w, h, t, fold = a.near, 0.455, 2.0, 0.013, 62.0
    tip = (-8.635 + w * math.cos(math.radians(fold)), 2.572 - w * math.sin(math.radians(fold)))
    for (x, y), yaw, knob in (((-8.635, 2.572), -fold, False), (tip, fold, True)):
        with at(p, (x, y, 0), yaw):
            p.box((0.004, -t, 0.014), (w - 0.004, t, h), "oak", DOORS, skip="b")
            for z0, z1 in ((0.12, 0.92), (1.04, h - 0.1)):
                for s in (-1, 1):  # a sunk field on each face
                    with at(p, (w / 2, 0, 0), 0 if s < 0 else 180):
                        quad(p, -w / 2 + 0.07, z0, w / 2 - 0.07, z1, "oak", dim(DOORS, 0.7), -t - 0.0008)
                        quad(p, -w / 2 + 0.082, z0 + 0.016, w / 2 - 0.078, z1 - 0.008, "oak", dim(DOORS, 1.06), -t - 0.0016)
            if knob:
                ball(p, (0.05, -t - 0.02, 0.98), 0.017, "chrome", srgb("#b08a40", "chrome"), 6, 3)
    a.solid_poly([(-8.65, 2.55), (tip[0] - 0.02, tip[1] - 0.02), (tip[0] + 0.03, tip[1] - 0.02), (-8.19, 2.55)])
    a.solid_box(-8.65, 2.6, -7.72, 2.7)


def window_side(a: Asset, c: Room) -> None:
    """The bed under the window, the curtains tied back so that the lawn sees in."""
    p = a.near
    with on(p, "S", -7.40, 0.18):
        with at(p, (0, -0.098, 0)):
            rod(p, -0.86, 0.86, 2.115, srgb("#a87c34", "metal"))
        for s in (-1, 1):
            x0, x1 = sorted((s * 0.88, s * 0.34))
            cloth(p, True, x0, x1, 0.64, 2.11, -0.098, CURTAIN, 2.0 + s, 0.13, 0.03, s, hold=0.4, keep=0.56)
        curtain_backs(p, ((-0.88, -0.34, -1), (0.34, 0.88, 1)), 0.64, 2.11, -0.098, CURTAIN, 0.4, 0.56)
    with on(p, "W", -8.82, 0.725):
        bed(c, 0.95, 1.92, "horses", "trim", WHITE, pillows=1)
        a.solid_box(-0.5, -1.95, 0.5, 0, 0.6)


def desk_side(a: Asset) -> None:
    p = a.near
    with on(p, "E", -6.10, 1.80):
        with at(p, scale=(-1, 1, 1)):  # drawers toward the door
            desk(p, 1.12, 0.5, 0.72, "trim", WHITE)
        a.solid_box(-0.57, -0.51, 0.57, 0, 0.9)
        with at(p, (0.41, -0.15, 0.72)):
            lamp_table(a, "girl", "white", 0.5, 0.28, hue="#ff9a90")
    with at(p, (-6.80, 1.47, 0), 62):  # pushed back by somebody in a hurry
        put(p, borrow("chair"))
        a.solid_circle((0, 0), 0.2, 0.95)


STORY: tuple[dict, ...] = (
    {"house": (0.32, 0.34), "moon": (0.8, 0.78, 0.09)},
    {"house": (0.28, 0.34), "moon": (0.82, 0.76, 0.1), "man": (0.68, 0.1, 0.5)},
    {"house": (0.2, 0.28), "moon": (0.82, 0.74, 0.11), "man": (0.56, 0.08, 0.52), "step": 1},
    {"house": (0.1, 0.2), "moon": (0.8, 0.72, 0.13), "man": (0.52, 0.08, 0.56), "step": -1, "tracks": (0.12, 0.4)},
    {"moon": (0.66, 0.62, 0.24), "man": (0.26, 0.1, 0.36), "step": 1, "tracks": (0.0, 0.18), "hill": 0.22},
    {"moon": (0.7, 0.74, 0.17), "ladder": (0.62, 0.66), "tracks": (0.0, 0.56), "man": (0.3, 0.08, 0.4), "step": -1},
    {"moon": (0.66, 0.74, 0.18), "ladder": (0.6, 0.66), "tracks": (0.0, 0.55), "man": (0.6, 0.42, 0.3), "step": 1},
    {"moon": (0.66, 0.74, 0.18), "ladder": (0.6, 0.66), "tracks": (0.0, 0.55), "step": 1, "house": (0.12, 0.16)},
)
"""What she means to film: a snowman who gets up and walks. The ninth sheet is still white."""


def storyboard(p: Mesh, rng: np.random.Generator) -> None:
    """Over her desk, a pin through each, in rows that began straight."""
    w, h = 0.2, 0.148
    for i in range(9):
        x, z = -0.44 + 0.218 * (i % 4) + (0.02 if i > 7 else 0), 0.36 - 0.172 * (i // 4)
        with at(p, (x + float(rng.uniform(-0.004, 0.004)), -0.002 - 0.0004 * (i % 2), z), roll=float(rng.uniform(-2.6, 2.6)) if i < 8 else 8):
            cel(p, w, h, **(STORY[i] if i < 8 else {"blank": True}))
            with at(p, (0.0, -0.004, h / 2 - 0.009), pitch=90):  # its pin
                disc(p, (0, 0, 0.004), 0.0048, "plastic", srgb(("#c02a28", "#d8b020", "#2a62a8", "#e8e4d8")[i % 4], "plastic"), 6)


def snowman(p: Mesh, k: float = 1.0, legs: int = 0, head: bool = True) -> None:
    """Of modelling clay, a finger long, with matches for arms: one for every step he takes."""
    coal = srgb("#1c1a1e", "plastic")
    with at(p, scale=k):
        up = 0.022 if legs else 0
        for s in (-1, 1) if legs else ():
            p.tube([(s * 0.008, 0, 0.03), (s * 0.009, -0.004 - s * legs * 0.006, 0.014), (s * 0.009, -s * legs * 0.012, 0.004)], 0.0035, "wood_raw", 4, (0.5, 0.36, 0.22, 0), caps=False)
            ball(p, (s * 0.009, -s * legs * 0.012 - 0.004, 0.005), 0.0068, "plastic", coal, 5, 2, 0.7)
        for r, z in ((0.022, 0.019), (0.016, 0.047), *(((0.012, 0.068),) if head else ())):
            ball(p, (0, 0, z + up), r, "plastic", CLAY, 7, 4, 0.94)
        for s in (-1, 1):
            p.tube([(s * 0.013, 0, 0.05 + up), (s * 0.034, -0.004, 0.058 + up + s * legs * 0.006)], 0.0012, "wood_raw", 3, (0.4, 0.28, 0.18, 0))
        if head:
            p.lathe([(0.0145, 0.077 + up), (0.0145, 0.079 + up), (0.0095, 0.0795 + up), (0.009, 0.094 + up), (0.0004, 0.0945 + up)], "plastic", 8, tint=coal)
            p.tube([(0, -0.011, 0.069 + up), (0, -0.024, 0.068 + up)], [0.003, 0.0006], "plastic", 5, srgb("#d8701c", "plastic"))
            for s in (-1, 1):
                ball(p, (s * 0.0045, -0.0108, 0.0735 + up), 0.0016, "plastic", coal, 3, 2)


def fir(p: Mesh, tall: float, hue: str) -> None:
    """A tree of folded paper: four wings standing on a crease."""
    for k in range(4):
        with at(p, yaw=90 * k + 20):
            r = tall * 0.36
            edge = [(0, 0, 0.1 * tall), (r, 0, 0.1 * tall), (r * 0.5, 0, 0.42 * tall), (r * 0.72, 0, 0.42 * tall), (r * 0.26, 0, 0.72 * tall), (r * 0.42, 0, 0.72 * tall), (0, 0, tall)]
            t = dim(ink(hue), (1.0, 0.72, 1.2, 0.85)[k])
            p.poly([(x, -0.0004, z) for x, _, z in edge], "paper", t)
            p.poly([(x, 0.0004, z) for x, _, z in edge[::-1]], "paper", dim(t, 0.8))
    p.tube([(0, 0, 0), (0, 0, 0.14 * tall)], 0.004, "paper", 4, ink("#6a4a2c"), caps=False)


def stage(a: Asset, rng: np.random.Generator) -> None:
    """The half-done thing: a carton on its side, painted into a night, and in it what she films one step at a time. Back to the wall at y 0, open toward -y."""
    p = a.near
    w, d, h, t = 0.56, 0.32, 0.38, 0.005
    card, x, b = (0.82, 0.55, 0.3, 0), w / 2, w / 2 - t
    p.box((-x, -d, 0), (x, 0, h), "paper", card, skip="fkbt")
    lid = -0.15  # the front half of its upper side is cut away, to look and film down into it
    level(p, -x, lid, x, 0, h, "paper", card)
    deep, high, low = ink("#141c44"), ink("#1d2a62"), ink("#4a5a98")
    p.add(np.array([(-b, -t, t), (b, -t, t), (b, -t, 0.17), (-b, -t, 0.17), (b, -t, h - t), (-b, -t, h - t)]), [(0, 1, 2, 3), (3, 2, 4, 5)], "paper", np.array([low, low, high, high, deep, deep]))
    p.add(np.array([(-b, -d, t), (-b, -t, t), (-b, -t, h - t), (-b, -d, h - t)]), [range(4)], "paper", np.array([low, low, deep, deep]))
    p.add(np.array([(b, -t, t), (b, -d, t), (b, -d, h - t), (b, -t, h - t)]), [range(4)], "paper", np.array([low, low, deep, deep]))
    p.poly([(-b, lid, h - t), (-b, -t, h - t), (b, -t, h - t), (b, lid, h - t)], "paper", deep)
    for x0, x1, z0, z1 in ((-x, -b, 0, h), (b, x, 0, h), (-b, b, h - t, h)):  # the board's own edge
        quad(p, x0, z0, x1, z1, "paper", dim(card, 1.15), -d if x1 - x0 < 0.1 else lid)
    for x0, x1 in ((-x, -b), (b, x)):
        level(p, x0, -d, x1, lid, h, "paper", dim(card, 1.15))
    for s in (-1, 1):  # side flaps thrown wide and painted for curtains
        with at(p, (s * x, -d, 0), s * 62):
            q = [(0, 0, 0.004), (s * 0.17, 0, 0.004), (s * 0.17, 0, h - 0.004), (0, 0, h)][::s]
            p.poly([(u, -0.001, z) for u, _, z in q], "paper", ink("#9a2420"))
            p.poly([(u, 0.003, z) for u, _, z in q[::-1]], "paper", card)
            for k in range(3):
                u = s * (0.03 + 0.052 * k)
                p.poly([(u, -0.0016, 0.006), (u + 0.014, -0.0016, 0.006), (u + 0.01, -0.0016, h - 0.006), (u, -0.0016, h - 0.006)], "paper", ink("#6a1414"))
    # Snow: cotton wool over the floor and out onto the flap that lies on the carpet
    p.grid(lambda u, v: np.c_[-b + 2 * b * u, -d - 0.13 + (d + 0.125) * v, 0.007 + 0.009 * (1 + np.sin(u * 8 + 1) * np.sin(v * 5 + 1)) * (v > 0.05) + 0.05 * np.clip(v - 0.55, 0, 1) * (1 + np.sin(u * 5 + 2))], 9, 7, "wool", (0.9, 0.9, 0.88, 0))
    for _ in range(17):  # stars dabbed on
        u, z, r = float(rng.uniform(-b + 0.02, b - 0.02)), float(rng.uniform(0.2, h - 0.03)), float(rng.uniform(0.003, 0.007))
        p.poly([(u - r, -t - 0.001, z), (u, -t - 0.001, z - r), (u + r, -t - 0.001, z), (u, -t - 0.001, z + r)], "paper", ink("#f0dc88"))
    moon = (0.13, -0.10, 0.285)
    with at(p, moon, -8):  # a moon and two stars of card, on thread
        disc_ = [(0.036 * math.cos(q), 0.036 * math.sin(q)) for q in np.arange(14) / 14 * 2 * math.pi]
        p.poly([(u, 0, z) for u, z in disc_], "paper", ink("#f0d868"))
        p.poly([(u, 0.001, z) for u, z in disc_[::-1]], "paper", ink("#c8a848"))
        for u, z, r in ((-0.012, 0.01, 0.007), (0.012, -0.012, 0.009), (0.006, 0.018, 0.004)):
            p.poly([(u + r * math.cos(q), -0.0008, z + r * math.sin(q)) for q in np.arange(7) * 0.898], "paper", ink("#d0b04c"))
    p.tube([(0.13, -0.1, 0.32), (0.13, -0.1, h - t)], 0.0005, "plastic", 3, srgb("#d8d4c8", "plastic"), caps=False)
    for u, y, z, r in ((-0.17, -0.12, 0.3, 0.016), (0.02, -0.135, 0.32, 0.012), (-0.06, -0.08, 0.265, 0.011)):
        with at(p, (u, y, z), 14 * math.sin(u * 40)):
            star(p, r, "paper", ink("#f0d868"), 0.004)
        p.tube([(u, y, z + r), (u, y, h - t)], 0.0005, "plastic", 3, srgb("#d8d4c8", "plastic"), caps=False)
    for u, y, tall, hue in ((-0.23, -0.07, 0.17, "#2c5a3a"), (-0.17, -0.14, 0.13, "#3a6e44"), (0.235, -0.12, 0.15, "#2c5a3a"), (0.18, -0.055, 0.12, "#24503a")):
        with at(p, (u, y, 0.018), 40 * u):
            fir(p, tall, hue)
    with at(p, (-0.055, -0.075, 0.03), 9):  # the house, a matchbox in paint, one window cut through
        p.box((-0.05, -0.028, 0), (0.05, 0.028, 0.045), "paper", ink("#a8483a"), skip="b")
        p.add(np.array([(-0.058, -0.036, 0.042), (0.058, -0.036, 0.042), (0.058, 0.036, 0.042), (-0.058, 0.036, 0.042), (-0.058, 0, 0.072), (0.058, 0, 0.072)]), [(0, 1, 5, 4), (2, 3, 4, 5), (3, 0, 4), (1, 2, 5)], "paper", ink("#e8e4da"))
        for u in (-0.036, 0.024):
            quad(p, u, 0.014, u + 0.016, 0.03, "paper", ink("#f4d058"), -0.0286)
        quad(p, -0.007, 0, 0.009, 0.03, "paper", ink("#2a2430"), -0.0286)
    for u, y, yaw, legs in ((0.075, -0.235, 62, 1), (0.165, -0.3, 40, -1)):
        with at(p, (u, y, 0.016), yaw):
            snowman(p, 1.15, legs)
    for k in range(7):  # where he has been
        u = -0.02 + 0.014 * k
        p.poly([(u + r_ * 0.006, -0.155 - 0.0125 * k + (0.008 if k % 2 else 0) + s_ * 0.004, 0.0235) for r_, s_ in ((-1, 0), (0, -1), (1, 0), (0, 1))], "wool", (0.42, 0.44, 0.52, 0))


def beside_stage(a: Asset, rng: np.random.Generator) -> None:
    """In the stage's own frame: what lies on the carpet before it."""
    p = a.near
    with at(p, (-0.02, -0.63, 0.003), 14):  # he for the next step: no head yet, one arm, on a sheet of newspaper
        level(p, -0.13, -0.1, 0.13, 0.1, 0, "paper", ink("#b8b2a2"))
        for k in range(5):
            level(p, -0.11, 0.07 - 0.034 * k, 0.0 if k % 2 else 0.11, 0.082 - 0.034 * k, 0.0004, "paper", ink("#8a857a"))
        with at(p, (-0.02, 0.03, 0.026), 34), at(p, pitch=82):
            snowman(p, 1.2, 0, head=False)
        ball(p, (0.065, 0.012, 0.0135), 0.0142, "plastic", CLAY, 7, 4)
        ball(p, (0.069, -0.001, 0.018), 0.0019, "plastic", srgb("#1c1a1e", "plastic"), 4, 2)
        for x, y, r, hue in ((-0.085, -0.045, 0.024, "#e8e4da"), (-0.045, -0.066, 0.011, "#d8701c"), (0.09, 0.055, 0.013, "#1c1a1e")):
            ball(p, (x, y, r * 0.6), r, "plastic", srgb(hue, "plastic"), 6, 3, 0.62)
        for k in range(4):  # matches, for arms
            p.tube([(0.03 + 0.012 * k, -0.07, 0.003), (0.05 + 0.009 * k, -0.034 + 0.004 * k, 0.003)], 0.0013, "wood_raw", 3, (0.62, 0.46, 0.3, 0))
    # Her torch, lying where it lights him from the side
    with at(p, (0.31, -0.74, 0.031), 207):
        with at(p, pitch=90):  # its axis along -y, the lens in front
            p.lathe([(0.017, -0.17), (0.0185, -0.165), (0.0185, -0.03), (0.021, -0.02), (0.031, 0.018), (0.031, 0.036), (0.027, 0.037), (0.024, 0.03)], "plastic", 10, tint=srgb("#b82a24", "plastic"))
            p.lathe([(0.0315, 0.02), (0.0322, 0.024), (0.0322, 0.034), (0.0315, 0.036)], "chrome", 10)
            disc(p, (0, 0, -0.17), 0.017, "plastic", srgb("#701814", "plastic"), 10)
            p.lathe([(0.024, 0.031), (0.012, 0.033), (0.0004, 0.034)], "lit", 10, tint=glow("#ffe0a0", 6.5))
        p.bevel_box((-0.006, 0.06, 0.016), (0.006, 0.085, 0.024), 0.003, "plastic", srgb("#1c1c20", "plastic"))
    a.lamp("figure", (0.15, -0.41, 0.11), 0.03, (1, 0.62, 0.28), 0.02, "girl")  # where its beam comes down, so that the set has the light and not the carpet
    # The clapper: cardboard, blacking, a brad for its hinge
    with at(p, (-0.33, -0.66, 0.004), -26):
        black, chalk = ink("#1e1d22"), ink("#e8e4d8")
        for y0, y1, turn in ((0.0, 0.17, 0), (0.0, 0.034, 21)):
            with at(p, (-0.12, 0.172 if turn else 0, 0.0005 if not turn else 0.006), turn):
                p.box((0, y0, 0), (0.24, y1, 0.005), "paper", black, skip="b")
                z, (e, f) = 0.0056, ((0.136, 0.17) if not turn else (0.0, 0.034))
                for k in range(5):
                    u = 0.012 + 0.046 * k
                    s = 0.018 if turn else -0.018
                    p.poly([(u + 0.004, e + 0.002, z), (u + 0.026, e + 0.002, z), (u + 0.026 + s * 0.6, f - 0.002, z), (u + 0.004 + s * 0.6, f - 0.002, z)], "paper", chalk)
        for z in (0.09, 0.045):
            level(p, -0.108, z, 0.108, z + 0.0025, 0.0062, "paper", chalk)
        level(p, 0.0, 0.0475, 0.0025, 0.09, 0.0062, "paper", chalk)
        for q in ([(-0.075, 0.08), (-0.035, 0.08), (-0.06, 0.05)], [(0.045, 0.074), (0.055, 0.082), (0.055, 0.052)]):  # take 7, picture 1
            for (x0, y0), (x1, y1) in pairwise(q):
                n = np.array([-(y1 - y0), x1 - x0]) / math.hypot(x1 - x0, y1 - y0) * 0.0018
                p.poly([(x0 - n[0], y0 - n[1], 0.0064), (x1 - n[0], y1 - n[1], 0.0064), (x1 + n[0], y1 + n[1], 0.0064), (x0 + n[0], y0 + n[1], 0.0064)][::-1], "paper", chalk)
        ball(p, (-0.112, 0.178, 0.012), 0.005, "chrome", srgb("#b08a40", "chrome"), 6, 3)
    for k in range(11):  # snippets
        x, y, q = float(rng.uniform(-0.3, 0.12)), float(rng.uniform(-0.52, -0.46)) - 0.3 * (k % 3 == 0), float(rng.uniform(0, 6))
        r = float(rng.uniform(0.006, 0.014))
        p.poly([(x + r * math.cos(q + e), y + r * math.sin(q + e), 0.0035 + 0.0004 * k) for e in (0, 1.9, 4.0)], "paper", ink(("#2c5a3a", "#27386e", "#f0d868", "#a8483a")[k % 4]))


def desk_things(a: Asset, rng: np.random.Generator) -> None:
    p, top = a.near, 0.72
    with on(p, "E", -6.10, 1.80):
        for i in range(6):  # the walk, one step to a sheet; the last is only in pencil
            with at(p, (-0.47 + 0.135 * i, -0.385 + 0.006 * math.sin(i * 2.1), top + 0.0012 + 0.0004 * i), 3 * math.sin(i * 1.7)), flatly(p, 0, 0, 0):
                cel(p, 0.122, 0.092, man=(0.22 + 0.11 * i, 0.12, 0.62), step=(1, -1)[i % 2], moon=(0.86, 0.8, 0.09), hill=0.26, bare=i == 5)
        with at(p, (0.215, -0.33, top + 0.004), 63):
            pencil(p, 0, 0, 0, "#c8a020", 0.14, 0.001)
        for x, y, yaw, hue, long in ((-0.05, -0.27, 12, "#27386e", 0.13), (0.03, -0.255, -31, "#a8483a", 0.1), (0.13, -0.24, 74, "#2c7a4a", 0.12), (-0.12, -0.28, -8, "#e8c84a", 0.085)):
            pencil(p, x, y, yaw, hue, long, top + 0.004)
        with at(p, (0.2, -0.12, top)):  # a tin that held beans
            p.lathe([(0.034, 0), (0.034, 0.1), (0.031, 0.1), (0.031, 0.02)], "chrome", 8)
            for k in range(6):
                q, r = k * 2.4, 0.02
                p.tube([(r * 0.5 * math.cos(q), r * 0.5 * math.sin(q), 0.01), (r * 1.5 * math.cos(q), r * 1.5 * math.sin(q), 0.135 + 0.016 * (k % 3)), (r * 1.62 * math.cos(q), r * 1.62 * math.sin(q), 0.15 + 0.016 * (k % 3))], [0.0036, 0.0036, 0.0006], "paint", 5,
                       srgb(("#a8483a", "#27386e", "#d8b030", "#2c7a4a", "#6a3a78", "#c86a24", "#d8d0bc")[k]))
        with at(p, (-0.31, -0.12, top), 6):  # the recorder: she makes the sound of steps with it
            put(p, borrow("boombox"), scale=0.56)
        for k, (x, y, yaw) in enumerate(((-0.045, -0.15, 20), (-0.03, -0.14, -7))):  # cassettes
            with at(p, (x, y, top + 0.0165 * k), yaw):
                p.box((-0.054, -0.035, 0), (0.054, 0.035, 0.016), "plastic", srgb(("#2a2a30", "#c8c0b0")[k], "plastic"), skip="b")
                level(p, -0.046, -0.008, 0.046, 0.03, 0.0165, "paper", ink(("#e8d8a0", "#a83a34")[k]))
                level(p, -0.02, -0.002, 0.02, 0.012, 0.0169, "paper", ink("#2a2620"))
        with at(p, (0.11, -0.27, 0)):  # what did not come out right
            p.lathe([(0.1, 0.0), (0.13, 0.28), (0.122, 0.28), (0.095, 0.02)], "metal", 9, tint=srgb("#5a7a94", "metal"))
            for k in range(2):
                with at(p, (0.045 * math.cos(k * 2.1), 0.045 * math.sin(k * 2.1), 0.17 + 0.03 * k), 40 * k):
                    crumple(p, 0.055, (0.95, 0.92, 0.84, 0), k + 3)
    with at(p, (-6.80, 1.47, 0), 62):  # her clothes of today: a jumper over the back, trousers on the seat
        t = srgb("#668a70", "wool")
        path = np.array([(0.17, 0.62), (0.19, 0.8), (0.215, 0.955), (0.25, 0.985), (0.285, 0.955), (0.29, 0.75), (0.285, 0.5)])
        run = np.linspace(0, 1, len(path))
        cells(p, lambda u, v: np.c_[(u - 0.5) * (0.42 + 0.03 * np.sin(v * 9)), np.interp(v, run, path[:, 0]) + 0.007 * np.sin(u * 14 + v * 3) * np.where(v < 0.5, -1, 1), np.interp(v, run, path[:, 1]) + 0.012 * np.sin(u * 5)], 8, 8, "wool",
              lambda i, j: (0.8, 0.77, 0.7, 0) if j in (1, 6) else dim(t, 0.92 if (i + j) % 2 else 1.05))
        for s in (-1, 1):
            p.tube([(s * 0.2, 0.27, 0.93), (s * 0.25, 0.27, 0.78), (s * 0.235, 0.265, 0.55)], [0.045, 0.043, 0.034], "wool", 6, dim(t, 0.95))
        with at(p, (0.0, -0.05, 0.475), 12):
            p.bevel_box((-0.16, -0.15, 0), (0.16, 0.15, 0.028), 0.012, "cloth_plain", srgb("#3a5078", "cloth_plain"))
            p.bevel_box((-0.155, -0.15, 0.024), (0.15, 0.135, 0.05), 0.012, "cloth_plain", srgb("#456090", "cloth_plain"))


def on_bed(p: Mesh, rng: np.random.Generator) -> None:
    with at(p, (-7.98, 0.80, 0.525), 158):  # he looks down at the stage; the camera round his neck is of paper
        with at(p, scale=1.3):
            bear(p, True, 0)
        with at(p, (0.0, -0.082, 0.135), pitch=-10):
            p.box((-0.036, -0.03, -0.024), (0.036, 0, 0.024), "paper", ink("#26262c"))
            quad(p, -0.03, 0.008, 0.03, 0.018, "paper", ink("#d8d2c0"), -0.0306)
            with at(p, (0, -0.03, -0.004), pitch=90):
                p.lathe([(0.015, 0), (0.015, 0.024), (0.011, 0.024), (0.0004, 0.014)], "paper", 9, tint=ink("#5a5a64"))
            p.box((0.012, -0.022, 0.024), (0.028, -0.008, 0.031), "paper", ink("#b83028"), skip="b")
        for s in (-1, 1):
            p.tube([(s * 0.036, -0.09, 0.15), (s * 0.05, -0.055, 0.205), (s * 0.05, 0.0, 0.218), (0, 0.048, 0.22)], 0.0022, "wool", 3, srgb("#d8d0bc", "wool"), caps=False)
    with at(p, (-7.16, 0.62, 0.549), 24):  # the shoebox with everything that matters
        t, w, d, h = ink("#9a6a7a"), 0.16, 0.095, 0.1
        p.box((-w, -d, 0), (w, d, h), "paper", t, skip="bt")
        p.box((w - 0.003, -d + 0.003, 0.006), (-w + 0.003, d - 0.003, h), "paper", ink("#c8bca4"), skip="t")
        for k in range(6):  # shells, a pebble
            ball(p, (-0.11 + 0.034 * (k % 3), -0.045 + 0.05 * (k // 3), 0.045), 0.017, "trim", srgb(("#d8b8a0", "#8a8e94", "#e0d4c0", "#c89a7a", "#6a7a6a", "#d8c8b0")[k], "trim"), 5, 2, 0.7)
        p.lathe([(0.028, 0.04), (0.028, 0.052)], "chrome", 9, (0.02, -0.03, 0))  # a coin somebody laid on the rails
        disc(p, (0.02, -0.03, 0.052), 0.028, "chrome", srgb("#b08a50", "chrome"), 9)
        with at(p, (0.085, 0.02, 0.06), 70, pitch=16):
            level(p, -0.05, -0.035, 0.05, 0.035, 0, "paper", ink("#e4dcc8"))
            level(p, -0.044, -0.029, 0.044, 0.029, 0.0006, "paper", ink("#6a7a8a"))
            level(p, -0.02, -0.029, 0.012, 0.012, 0.001, "paper", ink("#8a5a48"))
        p.poly([(0.05, -0.075, 0.07), (0.16, -0.06, 0.115), (0.13, -0.045, 0.11), (0.06, -0.066, 0.072)], "paper", ink("#40506a"))  # a jay's feather
        with at(p, (0.05, 0.19, 0.012), 17, pitch=5):
            p.box((-w - 0.004, -d - 0.004, 0), (w + 0.004, d + 0.004, 0.026), "paper", dim(t, 1.15), skip="b")
            with flatly(p, -0.03, 0.0, 0.0268):
                star(p, 0.045, "paper", ink("#e8c84a"))


def dolls_house(p: Mesh) -> None:
    """He made it for her out of what was left of the floor: this house, open at the front, down to the ladder."""
    w, d, h, wall = 0.33, 0.24, 0.15, ink("#b8a888")
    p.box((-w - 0.02, -d - 0.05, 0), (w + 0.02, 0, 0.012), "wood_raw", (0.5, 0.42, 0.32, 0), skip="b")
    p.box((-w, -d, 0.012), (w, -0.01, h), "paint", wall, skip="fbt")
    level(p, -w, -d, w, -0.01, 0.0128, "oak", (0.45, 0.36, 0.28, 0))
    walls = (-w, -0.1, 0.12, w)
    for k, hue in enumerate(("#8a80a8", "#a8a07c", "#8a9a7a")):  # papered inside
        x0, x1 = walls[k], walls[k + 1]
        quad(p, x0 + 0.002, 0.0128, x1 - 0.002, h, "paper", ink(hue), -0.0106)
        for x, s in ((x0 + 0.002, 1), (x1 - 0.002, -1)):
            p.poly([(x, -d, 0.0128), (x, -0.0106, 0.0128), (x, -0.0106, h), (x, -d, h)][::s], "paper", dim(ink(hue), 0.85))
        quad(p, (x0 + x1) / 2 - 0.025, 0.07, (x0 + x1) / 2 + 0.025, 0.115, "paper", ink("#26304a"), -0.0112)
    for x in walls:
        quad(p, x - 0.003, 0.012, x + 0.003, h, "paint", (0.9, 0.86, 0.78, 0), -d - 0.0004)
    y0, y1, ridge = -d - 0.025, 0.0, (-0.125, h + 0.085)
    # The roof lifts off in halves: the right one of the front is off, to play; over the first room it is on
    x0, x1, off, slate = -w - 0.025, w + 0.025, -0.1, np.array([srgb("#4a4644")] * 5 + [srgb("#68605a")] * 3)
    p.add(np.array([(x0, y0, h), (off, y0, h), (off, y1, h), (x0, y1, h), (x1, y1, h), (x0, *ridge), (off, *ridge), (x1, *ridge)]), [(0, 1, 6, 5), (4, 3, 5, 7), (3, 0, 5)], "paint", slate)
    p.add(np.array([(off, y1, h), (x1, y1, h), (x1, ridge[0], ridge[1]), (off, ridge[0], ridge[1])]) - (0, 0.004, 0.004), [(0, 1, 2, 3)], "wood_raw", (0.6, 0.48, 0.34, 0))
    p.add(np.array([(off + 0.001, y0, h), (off + 0.001, y1, h), (off + 0.001, *ridge)]), [(0, 1, 2)], "wood_raw", (0.6, 0.48, 0.34, 0))
    p.box((0.1, -0.1, h + 0.05), (0.14, -0.06, h + 0.12), "paint", srgb("#8a4438"), skip="b")
    for x0, x1, yy, z, hue in ((-0.31, -0.2, -0.07, 0.045, "#b06a78"), (-0.31, -0.285, -0.07, 0.07, "#d8d0bc"), (-0.02, 0.09, -0.06, 0.05, "#5a86a0"), (-0.02, 0.09, -0.03, 0.08, "#4a7088"), (0.19, 0.28, -0.1, 0.055, "#e0d4b4")):
        p.box((x0, yy - 0.05, 0.0128), (x1, yy, z), "paint", srgb(hue), skip="b")
    p.lathe([(0.025, 0.025), (0.0004, 0.095)], "paint", 6, (-0.06, -0.17, 0), srgb("#2c5a3a"))
    for x, hue in ((0.02, "#a83a34"), (0.05, "#3a6a9a")):  # two of the four stand in the room, the others are who knows where
        p.lathe([(0.008, 0.0128), (0.005, 0.04), (0.0004, 0.041)], "paint", 6, (x, -0.17, 0), srgb(hue))
        ball(p, (x, -0.17, 0.047), 0.0068, "paint", srgb("#c49676"), 5, 3)
    with at(p, (-0.19, -d - 0.046, 0.012), pitch=-13):  # leaning at the eave
        for s in (-1, 1):
            p.tube([(s * 0.013, 0, 0), (s * 0.011, 0, 0.17)], 0.0022, "wood_raw", 4, (0.75, 0.58, 0.36, 0))
        for k in range(7):
            p.tube([(-0.013, 0, 0.016 + 0.022 * k), (0.013, 0, 0.016 + 0.022 * k)], 0.0016, "wood_raw", 3, (0.75, 0.58, 0.36, 0), caps=False)


def shelf_things(p: Mesh, rng: np.random.Generator) -> None:
    with at(p, (0, -0.185, 0)):
        books(p, -0.38, -0.06, rng, 0.24, 0.15)
    with at(p, (0.04, -0.1, 0)):  # marbles in a jam jar, to the brim
        p.lathe([(0.036, 0), (0.04, 0.012), (0.04, 0.075), (0.033, 0.09), (0.033, 0.1)], "glass_dark", 9, tint=(1, 1, 1, 0))
        for k in range(8):  # those that lie against the glass
            q = -2.9 + 0.85 * (k % 4) + 0.4 * (k // 4)
            ball(p, (0.034 * math.cos(q), 0.034 * math.sin(q), 0.018 + 0.021 * (k // 4) + 0.012 * (k % 2)), 0.011, "plastic", srgb(("#2a62a8", "#a83a34", "#d8c89a", "#2c7a4a", "#c87a24")[k % 5], "plastic"), 5, 2)
        p.lathe([(0.036, 0.1), (0.036, 0.114), (0.0004, 0.115)], "chrome", 9, tint=srgb("#a83a34", "chrome"))
    with at(p, (0.16, -0.1, 0.052), 25, roll=58):  # a humming top at rest on its side
        p.lathe([(0.0005, -0.062), (0.008, -0.05), (0.05, -0.006), (0.054, 0.003), (0.045, 0.014), (0.01, 0.03), (0.006, 0.075), (0.014, 0.079), (0.0004, 0.088)], "paint", 9, tint=srgb("#c8322c"))
        p.lathe([(0.0545, -0.002), (0.0555, 0.002), (0.0535, 0.006)], "paint", 9, tint=srgb("#e8c84a"))
    with at(p, (0.3, -0.1, 0), -14):  # a snow globe, a house in it; it has settled long ago
        p.lathe([(0.042, 0), (0.044, 0.01), (0.036, 0.03)], "oak", 10, tint=(0.4, 0.28, 0.2, 0))
        ball(p, (0, 0, 0.068), 0.043, "ice", (0.5, 0.58, 0.68, 0), 8, 4)
        p.poly([(-0.02, -0.0405, 0.05), (0.02, -0.0405, 0.05), (0.02, -0.0435, 0.07), (0.0, -0.043, 0.085), (-0.02, -0.0435, 0.07)], "paper", ink("#a83a34"))


def closet(a: Asset, rng: np.random.Generator) -> None:
    p = a.near
    p.box((-8.82, 2.83, 1.70), (-7.55, 3.25, 1.72), "trim", WHITE, skip="lrk")
    p.tube([(-8.82, 2.96, 1.60), (-7.55, 2.96, 1.60)], 0.014, "metal", 6, caps=False)
    for x, yaw, w, long, hue, sleeves in ((-8.32, 62, 0.3, 0.7, "#8a2f4a", 0.0), (-8.19, 74, 0.3, 0.62, "#4a6a9a", 0.0), (-8.02, 58, 0.31, 0.52, "#c8a848", 0.34), (-7.83, 70, 0.3, 0.5, "#c8b8a8", 0.0)):
        with at(p, (x, 2.96, 1.60), yaw):
            garment(p, w, long, srgb(hue, "cloth_plain"), rng, sleeves=sleeves, deep=0.045)
    with at(p, (-8.02, 3.0, 1.72)):  # games, worn at the corners, and the sleeping bag from camp
        z = 0.0
        for k, (w, d, h, hue, band) in enumerate(((0.44, 0.27, 0.05, "#2a4a7a", "#e0c040"), (0.4, 0.27, 0.045, "#a83028", "#e8e0cc"), (0.36, 0.25, 0.06, "#2c6a48", "#d87a2c"), (0.26, 0.2, 0.04, "#c8a030", "#30508a"))):
            with at(p, (0.24, -0.02, z), 4 * math.sin(k * 2.3)):
                p.box((-w / 2, -d / 2, 0), (w / 2, d / 2, h), "paper", ink(hue), skip="bk")
                quad(p, -w * 0.3, h * 0.25, w * 0.2, h * 0.75, "paper", ink(band), -d / 2 - 0.0008)
            z += h
        with at(p, (-0.28, -0.03, 0.115), 4):
            dye = srgb("#3f5e44", "cloth_plain")
            p.tube([(-0.25, 0, 0), (-0.2, 0, 0), (0.2, 0, 0), (0.25, 0, 0)], [0.098, 0.113, 0.113, 0.098], "cloth_plain", 9, dye)
            for s in (-1, 1):
                p.tube([(s * 0.13, 0, 0), (s * 0.155, 0, 0)], 0.1155, "cloth_plain", 9, srgb("#1c1c20", "cloth_plain"), caps=False)
                p.tube([(s * 0.2535 + 0 * q, 0.014 * q ** 0.5 * 2.2 * math.cos(q), 0.014 * q ** 0.5 * 2.2 * math.sin(q)) for q in np.linspace(0.4, 9.2, 9)], 0.005, "cloth_plain", 3, srgb("#a8483a", "cloth_plain"), caps=False)
    for x, y, yaw in ((-8.12, 2.86, 170), (-7.98, 2.82, 196)):  # roller skates
        with at(p, (x, y, 0), yaw):
            for sx in (-1, 1):
                for sy in (-0.075, 0.075):
                    p.tube([(sx * 0.024, sy, 0.024), (sx * 0.048, sy, 0.024)], 0.024, "plastic", 5, srgb("#c86a24", "plastic"))
            p.box((-0.034, -0.115, 0.045), (0.034, 0.105, 0.058), "metal")
            p.bevel_box((-0.036, -0.125, 0.056), (0.036, 0.03, 0.115), 0.022, "plastic", srgb("#d8d2c4", "plastic"))
            p.bevel_box((-0.036, -0.02, 0.056), (0.036, 0.1, 0.2), 0.022, "plastic", srgb("#d8d2c4", "plastic"))


def floor_things(p: Mesh, rng: np.random.Generator) -> None:
    for x, y, yaw in ((-7.45, 1.51, 204), (-7.29, 1.45, 172)):  # stepped out of
        with at(p, (x, y, 0), yaw):
            p.bevel_box((-0.038, -0.1, 0), (0.038, 0.1, 0.024), 0.011, "wool", srgb("#5a4468", "wool"))
            p.bevel_box((-0.041, -0.105, 0.012), (0.041, 0.012, 0.066), 0.024, "wool", srgb("#8a6a9a", "wool"))
            p.tube([(-0.036, 0.012, 0.03), (0, 0.004, 0.066), (0.036, 0.012, 0.03)], 0.011, "wool", 4, (0.8, 0.77, 0.7, 0))
    q = cable(p, [(-6.62, 1.02, 0.01), (-6.72, 1.12, 0.008), (-6.9, 1.27, 0.007), (-7.1, 1.29, 0.007), (-7.06, 1.4, 0.007), (-6.92, 1.36, 0.011), (-6.9, 1.27, 0.014), (-7.0, 1.24, 0.012), (-7.16, 1.36, 0.008)], 0.0045, srgb("#d8d0b8", "wool"), 3, 3, "wool")
    for end, way in ((q[0], q[0] - q[1]), (q[-1], q[-1] - q[-2])):  # the grips of a skipping rope
        way = way / np.linalg.norm(way) * (1, 1, 0)
        p.tube([(*end[:2], 0.012), (*(end + way * 0.02)[:2], 0.012), (*(end + way * 0.12)[:2], 0.012)], [0.007, 0.012, 0.01], "paint", 6, srgb("#c8322c"))
    # Her school bag on its hook by the door, and the badge she cut for it
    with on(p, "W", -7.45, 2.93, 1.30):
        p.box((-0.12, -0.014, -0.03), (0.12, 0, 0.03), "trim", WHITE, skip="k")
        for x in (-0.08, 0.08):
            p.tube([(x, -0.012, -0.005), (x, -0.045, 0), (x, -0.05, 0.02)], [0.006, 0.006, 0.009], "metal", 5, srgb("#a87c34", "metal"))
        dye = srgb("#30508a", "cloth_plain")
        with at(p, (-0.08, -0.02, 0)):
            p.tube([(-0.03, -0.03, -0.1), (0, -0.03, 0.006), (0.03, -0.03, -0.1)], 0.007, "cloth_plain", 4, dim(dye, 0.6), caps=False)
            puff(p, (-0.13, -0.13, -0.47), (0.13, -0.005, -0.08), 0.045, "cloth_plain", dye, 0.012, 2, wob=0.01, seed=3)
            puff(p, (-0.1, -0.175, -0.45), (0.1, -0.12, -0.26), 0.025, "cloth_plain", dim(dye, 0.8), 0.006, skip="k")
            with at(p, (0.045, -0.147, -0.18)):
                star(p, 0.034, "paper", ink("#e8c84a"), 0.004)


def glow_stars(p: Mesh, rng: np.random.Generator) -> None:
    """On the ceiling over her pillow, where one can reach from the bed: a dipper, and then whatever was left. One came down."""
    dipper = ((-8.5, 0.62), (-8.3, 0.7), (-8.13, 0.66), (-7.98, 0.75), (-7.92, 0.95), (-7.68, 0.97), (-7.66, 0.74))
    rest = ((-8.55, 1.15), (-8.25, 1.3), (-7.9, 1.42), (-7.45, 1.25), (-7.3, 0.7), (-8.1, 0.4), (-7.6, 0.42), (-8.6, 1.75), (-7.1, 1.05))
    for i, (x, y) in enumerate(dipper + rest):
        with at(p, (x, y, CEIL - 0.004), float(rng.uniform(0, 72)), pitch=90):
            star(p, 0.036 if i < 7 else float(rng.uniform(0.018, 0.034)), "lit", glow("#7dff9a", 0.5 if i < 7 else 0.32))
    with at(p, (-7.62, 1.36, 0.006), 31), flatly(p, 0, 0, 0):
        star(p, 0.03, "lit", glow("#7dff9a", 0.3))


def girl(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    rng = np.random.default_rng(71)
    c = Room(a, 2.72, 3.07, CEIL, 71, {"name": "girl"})
    closet_leaves(a)
    window_side(a, c)
    desk_side(a)
    # A low chest at the foot of the bed
    with on(p, "E", -6.10, 0.60):
        p.bevel_box((-0.36, -0.42, 0.0), (0.36, -0.01, 0.4), 0.012, "trim", WHITE)
        p.bevel_box((-0.375, -0.435, 0.4), (0.375, 0, 0.43), 0.01, "trim", dim(WHITE, 1.08))
        a.solid_box(-0.38, -0.44, 0.38, 0, 0.8)
    a.solid_box(-6.9, 0.18, -6.5, 1.0, 0.5)
    with on(p, "W", -8.62, 1.76):
        stage(a, rng)
        beside_stage(a, rng)
        a.solid_box(-0.3, -0.36, 0.3, 0.02, 0.42)
    with on(p, "E", -6.10, 1.80, 1.44):
        storyboard(p, rng)
    # Shelf over the stage
    with on(p, "W", -8.82, 1.76, 1.02):
        p.bevel_box((-0.4, -0.2, 0), (0.4, 0, 0.022), 0.006, "trim", WHITE)
        for x in (-0.3, 0.3):
            p.box((x - 0.01, -0.16, -0.13), (x + 0.01, 0, 0), "trim", WHITE, skip="kt")
    with on(p, "W", -8.815, 0.72, 1.62):
        poster(p, 0.6, 0.44, "planet", rng)
    with on(p, "E", -6.10, 0.62, 1.58), at(p, (0, -0.004, 0), roll=1.4):
        poster(p, 0.5, 0.62, "horse", rng)
    desk_things(a, rng)
    on_bed(p, rng)
    with on(p, "E", -6.10, 0.60, 0.43):
        dolls_house(p)
    with on(p, "W", -8.82, 1.76, 1.042):
        shelf_things(p, rng)
    closet(a, rng)
    floor_things(p, rng)
    glow_stars(p, rng)
    woven(p, first)
    seen_only(p, first, (-8.8, 0.2, FLOOR + 1.0, -6.1, 3.3, FLOOR + 1.9), (-7.6, 3.3, FLOOR + 1.2, -5.8, 4.3, FLOOR + 1.9), (-13, -9, 1.2, -3, 0, 2.1))
