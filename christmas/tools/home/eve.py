"""What stands otherwise once he has been: `eve_before` and `eve_after` lie on the girl's small chair by the tree (living.py says where, "eve"), `eve_gift` is one present more under it, `eve_parcels` lie by the little tree in the woods.
Things of their own, so that the page can take one away and put down the other while nobody looks (src/world/moving.ts). usage: tools/blender.sh -b --factory-startup -P tools/home/eve.py      HOME_OUT=DIR writes there instead of out/kit"""

from __future__ import annotations

import json
import math
import os
import sys
from collections.abc import Callable
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
for q in (HERE, HERE.parent / "houses", HERE.parent / "kit", HERE.parent / "rooms"):
    sys.path.insert(0, str(q))
import kit
import things
from kit import Asset, Mesh, fresh, srgb
from things import at, ball, cookies, dim, disc, milk, present

if "HOME_OUT" in os.environ:
    kit.KIT = Path(os.environ["HOME_OUT"]).resolve()
CARROT, GREEN = srgb("#f08a26"), srgb("#5c8a34")


def leaves(p: Mesh, x: float, y: float, z: float) -> None:
    """What is left of its green, cut short for the table."""
    for i in range(5):
        a = math.pi + 0.5 * (i - 2)
        p.tube([(x, y, z), (x + 0.014 * math.cos(a), y + 0.012 * math.sin(a), z + 0.003 + 0.002 * (i % 2)), (x + 0.024 * math.cos(a), y + 0.022 * math.sin(a), z + 0.001 + 0.003 * (i % 3))], [0.0016, 0.0013, 0.0006], "paint", 4, dim(GREEN, 0.8 + 0.12 * i))


def carrot(p: Mesh, long: float) -> None:
    """Lying from its thick end toward x; long below 1: the rest has been eaten, and not by a person."""
    s = np.linspace(0, long, 9)
    path = [(-0.12 + 0.15 * t, -0.115 - 0.007 * t, 0.0175 - 0.0125 * t + 0.0006 * math.sin(t * 40)) for t in s]
    p.tube(path, [0.0172 * (1 - 0.84 * t**1.4) * (1 + 0.03 * math.sin(t * 47)) for t in s], "paint", 10, CARROT)
    leaves(p, -0.121, -0.115, 0.0175)
    if long < 1:
        x, y, z = path[-1]
        for i, (a, b) in enumerate(((0.35, 0.3), (-0.4, 0.45), (0.0, -0.5))):  # broad teeth: ridges on the broken end, paler inside
            ball(p, (x + 0.0012, y + 0.008 * a * 1.2, z + 0.008 * b), 0.0075, "paint", (0.86, 0.42 + 0.03 * i, 0.12, 0), 8, 5, 0.9)


def before(p: Mesh) -> None:
    rng = np.random.default_rng(12)
    with at(p, (-0.04, 0.02, 0.003)):
        cookies(p, rng, 5)
    with at(p, (0.115, -0.05, 0.002)):
        milk(p, 0.8)
    carrot(p, 1.0)


def bell(p: Mesh, r: float) -> None:
    """Off a harness: two halves of brass with a seam, four slits meeting underneath, an eye on top with a rag of red ribbon through it. Lies on its side."""
    brass, dark = srgb("#c89a3c", "chrome"), (0.02, 0.015, 0.01, 0)
    a = np.linspace(-math.pi / 2, math.pi / 2, 13)
    p.lathe([(max(0.0005, r * math.cos(t)), r * math.sin(t)) for t in a], "chrome", 20, tint=brass)
    p.lathe([(r * 0.99, -r * 0.07), (r * 1.06, -r * 0.03), (r * 1.06, r * 0.03), (r * 0.99, r * 0.07)], "chrome", 20, tint=dim(brass, 0.85))
    for k in range(4):
        with at(p, yaw=90 * k + 20):
            t = np.linspace(-1.5, -0.45, 6)
            p.tube([(1.004 * r * math.cos(q), 0, 1.004 * r * math.sin(q)) for q in t], r * 0.055, "paint", 4, dark)
            ball(p, (1.0 * r * math.cos(-0.42), 0, r * math.sin(-0.42)), r * 0.1, "paint", dark, 6, 4)
    ring = [(0.2 * r * math.cos(q), 0, r * 1.12 + 0.2 * r * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 11)]
    p.tube(ring, r * 0.055, "chrome", 5, dim(brass, 0.8), caps=False)
    red = srgb("#a01820", "cloth_plain")
    for s, long in ((1, 3.1), (-1, 2.4)):
        q = np.linspace(0, 1, 7)
        mid = np.c_[s * r * 0.9 * np.sin(q * 2.2) * q**0.5, r * 0.25 * np.sin(q * 5 + s), r * 1.12 + r * long * q * 0.6]
        wide = r * 0.24
        v = np.vstack([mid - (0, wide, 0), mid + (0, wide, 0)])
        f = [(j, j + 1, 8 + j, 7 + j) for j in range(6)]
        p.add(v, f, "cloth_plain", red, smooth=True)
        p.add(v, [k_[::-1] for k_ in f], "cloth_plain", dim(red, 0.7), smooth=True)


def after(p: Mesh) -> None:
    rng, own = np.random.default_rng(4), np.random.default_rng(9)
    with at(p, (-0.04, 0.02, 0.003)):
        with at(p, (0.012, -0.012, 0), 4):  # one was left, with a man's bite out of it
            cookies(p, rng, 1)
        for _ in range(34):
            t, r = float(own.uniform(0, 6.283)), 0.078 * math.sqrt(float(own.uniform(0.05, 1)))
            s = float(own.uniform(0.0011, 0.0032))
            if math.hypot(r * math.cos(t) - 0.03, r * math.sin(t)) > 0.04:
                ball(p, (r * math.cos(t), r * math.sin(t), 0.0125 + s * 0.5), s, "paint", dim(srgb("#c48a48"), float(own.uniform(0.5, 1.1))), 5, 3, 0.7)
    with at(p, (0.118, -0.045, 0.002), 40):
        milk(p, 0.055)
        # Down its side where it ran back
        for i, (a, z) in enumerate(((0.3, 0.118), (0.55, 0.1), (0.8, 0.108), (3.4, 0.07))):
            r = 0.0302
            p.poly([(r * math.cos(a + q), r * math.sin(a + q), h) for q, h in ((-0.13, 0.012), (0.13, 0.012), (0.09, z), (-0.07, z + 0.004))], "glaze", (0.75 - 0.05 * i, 0.75 - 0.05 * i, 0.7, 0))
    carrot(p, 0.36)
    for i in range(6):
        ball(p, (-0.045 + 0.008 * i + 0.004 * math.sin(i * 9), -0.118 + 0.009 * math.sin(i * 5), 0.0028), 0.0016 + 0.0007 * (i % 3), "paint", dim(CARROT, 0.8 + 0.1 * (i % 3)), 5, 3)
    with at(p, (0.052, -0.112, 0.0155), 205, pitch=78):  # it came off, and nobody has missed it yet
        bell(p, 0.0135)


def gift(p: Mesh) -> None:
    """In a paper nobody in this house has bought."""
    things.PAPERS = (*things.PAPERS, ("#0f3d34", "#e2c878"))
    with at(p, (0, 0, 0.004)):
        present(p, 0.31, 0.23, 0.19, np.random.default_rng(3), len(things.PAPERS) - 1, True, "dots")
    disc(p, (0, 0, 0.004), 0.06, "paper", (0.02, 0.05, 0.04, 0), 8)


def parcels(p: Mesh) -> None:
    """Three, brown paper and red string, on the snow: no two for the same person."""
    things.PAPERS = (*things.PAPERS, ("#96703f", "#a01820"))
    red = srgb("#a81a20", "wool")
    for x, y, yaw, w, d, h in ((0, 0, 14, 0.32, 0.23, 0.13), (0.3, 0.12, -31, 0.2, 0.2, 0.17), (0.045, 0.015, 52, 0.17, 0.11, 0.07)):
        z = 0.131 if (w, d) == (0.17, 0.11) else -0.02
        with at(p, (x, y, z), yaw):
            present(p, w, d, h, np.random.default_rng(1), len(things.PAPERS) - 1, False, "plain")
            t = 0.0026
            for path in ([(0, -d / 2 - t, 0), (0, -d / 2 - t, h), (0, d / 2 + t, h + 0.001), (0, d / 2 + t, 0)], [(-w / 2 - 0.005, 0.01, 0), (-w / 2 - 0.004, 0.01, h + 0.001), (w / 2 + 0.004, 0.01, h + 0.001), (w / 2 + 0.005, 0.01, 0)]):
                p.tube(path, 0.0026, "wool", 5, red, caps=False)
            for s in (-1, 1):  # tied in a bow, and a sprig stuck under it
                q = np.linspace(0, math.pi, 8)
                p.tube([(s * 0.034 * math.sin(k) ** 0.8, 0.01 + 0.013 * math.cos(k) * math.sin(k), h + 0.004 + 0.009 * math.sin(k)) for k in q], 0.0023, "wool", 5, red, caps=False)
                p.tube([(0, 0.01, h + 0.005), (s * 0.02, -0.012, h + 0.005), (s * 0.026, -0.036, h + 0.003)], 0.0023, "wool", 5, red)
            for k in range(3):
                a = 1.1 + 0.55 * k
                p.tube([(0, 0.01, h + 0.006), (0.03 * math.cos(a), 0.01 + 0.03 * math.sin(a), h + 0.008), (0.056 * math.cos(a), 0.01 + 0.05 * math.sin(a), h + 0.006)], [0.0022, 0.004, 0.001], "paint", 5, dim(srgb("#24482a"), 0.8 + 0.2 * k))
            ball(p, (0.006, 0.02, h + 0.008), 0.0042, "plastic", srgb("#b01818", "plastic"), 7, 5)


EVE: dict[str, Callable[[Mesh], None]] = {"eve_before": before, "eve_after": after, "eve_gift": gift, "eve_parcels": parcels}

for name, make in EVE.items():
    fresh()
    a = Asset(name)
    make(a.near)
    a.far.box((0, 0, 0), (0.01, 0.01, 0.01), "paint")
    print(name, a.near.triangles, flush=True)
    a.save()
    # One version only: they are never seen from afar.
    col, note = bpy.data.collections[name], kit.KIT / f"{name}.json"
    bpy.data.objects.remove(col.objects[f"{name}.far"])
    bpy.data.libraries.write(str(kit.KIT / f"{name}.blend"), {col}, fake_user=True, compress=True)
    info = json.loads(note.read_text())
    del info["triangles"]["far"]
    note.write_text(json.dumps(info))
