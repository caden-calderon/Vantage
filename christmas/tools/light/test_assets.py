"""Plain things to try the light on before the real ones are there. usage: tools/blender.sh -b --factory-startup -P tools/light/test_assets.py -- [NAME ...]
test_house: a box with one room behind a window, curtains, a table lamp, a television, a snowy roof, a string of C9 along the eaves and a bush with bulbs under its snow.
test_wall: a wall and a floor with nine C9 ten centimetres off, to measure pools of light by."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
import kit  # noqa: E402
from kit import Asset, Mesh, fresh, srgb  # noqa: E402


def unwrap(ob: bpy.types.Object, size: int) -> None:
    """kit.unwrap, whose hold on the new layer is gone once Blender has been in edit mode."""
    if "light" not in ob.data.uv_layers:
        ob.data.uv_layers.new(name="light")
    ob.data.uv_layers.active = ob.data.uv_layers["light"]
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(50), island_margin=0)
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.average_islands_scale()
    bpy.ops.uv.pack_islands(margin=4.0 / size, rotate=True)
    bpy.ops.object.mode_set(mode="OBJECT")
    ob.data.uv_layers.active = ob.data.uv_layers["tile"]


kit.unwrap = unwrap

ORDER = ("red", "blue", "green", "orange", "amber")


def house_shape(m: Mesh, fine: bool) -> None:
    w, d, h, t = 5.0, 7.0, 2.7, 0.2
    x0, x1, z0, z1 = -2.4, 0.4, 0.8, 2.1
    green = srgb("#9fb09a", "siding")
    for lo, hi in (((-w, 0, 0), (x0, t, h)), ((x1, 0, 0), (w, t, h)), ((x0, 0, 0), (x1, t, z0)), ((x0, 0, z1), (x1, t, h))):
        m.box(lo, hi, "siding", green, skip="k")
        m.box((lo[0], lo[1] + t, lo[2]), (hi[0], hi[1] + 0.01, hi[2]), "plaster", skip="f")
    m.box((-w, t, 0), (-w + t, d, h), "siding", green)
    m.box((w - t, t, 0), (w, d, h), "siding", green)
    m.box((-w, d - t, 0), (w, d, h), "siding", green)
    m.box((-w + t, t, 0.0), (w - t, d - t, 0.3), "carpet", skip="b")
    m.box((-w + t, 3.6, 0.3), (w - t, 3.7, h), "plaster")
    m.box((1.6, t, 0.3), (1.7, 3.6, h), "plaster")
    m.box((-w, 0, h), (w, d, h + 0.05), "plaster")
    for x in (x0, x1 - 0.7):
        m.grid(lambda u, v, x=x: np.stack([x + 0.7 * u, 0.32 + 0.03 * np.sin(u * 30), 0.6 + 1.6 * v], -1), 24 if fine else 6, 1, "curtain")
    m.box((-1.4, 1.2, 0.3), (-0.8, 1.7, 0.95), "walnut")
    m.lathe([(0.16, 1.25), (0.1, 1.5)], "lit", 12, (-1.1, 1.45, 0), (1.0, 0.55, 0.2, 0.25))
    m.tube([(-1.1, 1.45, 0.95), (-1.1, 1.45, 1.25)], 0.02, "walnut", 6)
    m.box((0.8, 2.9, 0.3), (1.5, 3.4, 0.7), "walnut")
    m.box((0.85, 2.95, 0.7), (1.45, 3.4, 1.15), "plastic", srgb("#222222", "plastic"))
    m.poly([(0.89, 2.94, 0.74), (1.41, 2.94, 0.74), (1.41, 2.94, 1.11), (0.89, 2.94, 1.11)], "screen", (0.4, 0.6, 1.0, 0.1))
    r = h + 1.6
    for s in (0, 1):
        a, b = (-w - 0.3, -0.45, h - 0.1), (w + 0.3, -0.45, h - 0.1)
        c, e = (w + 0.3, d / 2, r), (-w - 0.3, d / 2, r)
        if s:
            a, b, c, e = (w + 0.3, d + 0.45, h - 0.1), (-w - 0.3, d + 0.45, h - 0.1), (-w - 0.3, d / 2, r), (w + 0.3, d / 2, r)
        m.poly([a, b, c, e], "shingle")
        m.poly([(*p[:2], p[2] - 0.08) for p in (e, c, b, a)], "trim")
        up = lambda p: (p[0], p[1], p[2] + 0.02)  # noqa: E731
        m.snow([up(a), up(b), up(c), up(e)], 0.15, 0.05, 0.3 if fine else 1.2)
    m.poly([(w, 0, h), (w, d, h), (w, d / 2, r - 0.1)], "siding", green)
    m.poly([(-w, d, h), (-w, 0, h), (-w, d / 2, r - 0.1)], "siding", green)
    heap = lambda k, z, kind, n: m.lathe([(k * math.sin(a) + 1e-4, z + 0.62 * k * (1 - math.cos(a))) for a in np.linspace(math.pi, 0, n)][::-1], kind, 20 if fine else 10, (3.2, -0.9, 0))  # noqa: E731
    heap(0.62, 0.0, "needles", 12 if fine else 7)
    m.lathe([(0.62 * math.sin(a) + 1e-4, 0.384 + 0.47 * math.cos(a)) for a in np.linspace(1.75, 0.0, 14 if fine else 7)], "snow", 36 if fine else 12, (3.2, -0.9, 0))


def test_house() -> Asset:
    a = Asset("test_house", house=True)
    house_shape(a.near, True)
    house_shape(a.far, False)
    for i, x in enumerate(np.arange(-5.0, 5.01, 0.305)):
        a.bulb("c9", ORDER[i % 5], (float(x), -0.5, 2.52), (0, -0.2, -0.98), string=0)
    for i in range(9):
        t, up = i * 2.4, 0.35 + 0.5 * ((i * 0.37) % 1)
        a.bulb("c9", ORDER[(i * 2) % 5], (3.2 + 0.5 * math.cos(t) * math.sin(up * 1.8), -0.9 + 0.5 * math.sin(t) * math.sin(up * 1.8), 0.384 + 0.37 * math.cos(up * 1.8)), (0, 0, 1), string=1, buried=0.8)
    a.lamp("table", (-1.1, 1.45, 1.38), 1.0, size=0.05, room="living")
    a.lamp("tv", (1.15, 2.85, 0.93), 0.35, (0.35, 0.55, 1.0), 0.2, room="living")
    a.solid_box(-5, 0, 5, 7)
    return a


def test_wall() -> Asset:
    a = Asset("test_wall", house=True)
    for m in (a.near, a.far):
        m.box((-2, 0, 0), (2, 0.2, 2.6), "trim")
        m.box((-0.05, -1.0, 0), (0.05, -0.9, 1.0), "trim")
    for i, c in enumerate(("red", "blue", "green", "orange", "amber", "white", "pink", "red", "white")):
        a.bulb("c9", c, (-1.6 + 0.4 * i, -0.1, 2.0), (0, 0, -1))
    a.solid_box(-2, 0, 2, 0.2)
    return a


for name in (sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []) or ["test_house", "test_wall"]:
    fresh()
    globals()[name]().save()
