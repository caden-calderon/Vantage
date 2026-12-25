"""Goes round a house as an inspector would, without its rooms: seconds instead of a minute. What the page does not draw (backs of faces) is not there here either, and the sky is a loud pink, so that a hole
shows at once.

usage: [FAR=1] HOUSES_QUICK=1 tools/blender.sh -b --factory-startup -P tools/houses/rounds.py -- NAME[,NAME...] [walk] [holes] [clash] [x,y,turn,pitch[,FOV[,z]] ...]
walk: a sheet from all round. holes: rays from where a walker can stand that meet the back of a face first. clash (with CLASH=1): what stands in what. A view: where one stands, turned so many degrees to the left of looking at the front, tipped up so many.
Pictures go to out/v4/shells/rounds (ROUNDS_OUT)."""

from __future__ import annotations

import itertools
import math
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "kit", HERE.parent / "rooms"):
    sys.path.insert(0, str(p))
import clash
import homes
from kit import ROOT, Asset, Mesh, fresh
from roof import snowfall
from shell import House

OUT = Path(os.environ.get("ROUNDS_OUT", ROOT / "out/v4/shells/rounds"))
FAR = bool(os.environ.get("FAR"))
View = tuple[float, float, float, float, float, float]
"""x, y, turn, pitch, fov, z"""
LOOSE = ("sprig", "needles", "snow", "ice", "curtain", "glass_dark", "lit")
"""Sheets and tufts whose backs one may well see for a moment"""


def built(name: str) -> tuple[Asset, House]:
    a, rooms = Asset(name, house=True), {}
    h = House(a, True, rooms)
    for fine in (True, False) if FAR else (True,):
        h = House(a, fine, rooms)
        homes.HOMES[name](h)
        snowfall(h)
    return a, h


def footprint(a: Asset) -> tuple[float, float, float, float]:
    """The walls alone, from what stops a walker: x0, y0, x1, y1."""
    big = [np.array(s["poly"]) for s in a.solids if "poly" in s and s["top"] > 3 and np.ptp(np.array(s["poly"]), axis=0).min() > 2]
    if not big:  # the two one can walk into bring their own
        big = [np.array([(-9.0, 0.0), (9.6, 7.6)] if a.name == "ladder" else [(-9.05, 0.0), (5.1, 7.8)])]
    if a.name in ("ladder", "grandmother"):
        big.append(np.array([(-9.0, 0.0), (9.6, 7.6)] if a.name == "ladder" else [(-4.7, 0.0), (5.1, 7.3)]))
    q = np.vstack(big)
    return (*q.min(0), *q.max(0))


def walk(a: Asset) -> list[View]:
    x0, y0, x1, y1 = footprint(a)
    xm, wide = (x0 + x1) / 2, x1 - x0
    out: list[View] = []
    n = max(3, round(wide / 5))
    for k in range(n):  # along the front: straight on, then close and up
        out.append((x0 + wide * (k + 0.5) / n, min(y0, 0) - 5.2, 0, 8, 70, 1.65))
    for k in range(n):
        out.append((x0 + wide * (k + 0.5) / n, min(y0, 0) - 2.7, 0, 38, 78, 1.65))
    for x, t in ((x0 - 1.3, -38), (x1 + 1.3, 38)):  # corners from below
        out.append((x, min(y0, 0) - 1.8, t, 42, 78, 1.65))
    for x, t in ((x0 - 5.5, -90), (x1 + 5.5, 90)):
        out.append((x, (y0 + y1) / 2, t, 8, 85, 1.65))
        out.append((x * 1.0 + (3.2 if t < 0 else -3.2), (y0 + y1) / 2, t, 42, 85, 1.65))
        out.append((x + (4.2 if t < 0 else -4.2), y0 - 1.5, t * 0.17, 14, 70, 1.65))
    for k in range(n):
        out.append((x1 - wide * (k + 0.5) / n, y1 + 5.2, 180, 8, 70, 1.65))
    for x, t in ((x0 - 1.3, -142), (xm, 180), (x1 + 1.3, 142)):
        out.append((x, y1 + 2.2, t, 40, 78, 1.65))
    return out


def scene(a: Asset) -> None:
    """Workbench, a third of a second for each picture, on whatever draws the screen; CYCLES=1 for true colours and light, ten seconds each."""
    sc = bpy.context.scene
    ob = (a.far if FAR else a.near).object(a.name)
    sc.collection.objects.link(ob)
    g = Mesh()
    g.box((-60, -60, -0.4), (60, 60, 0), "snow", skip="b")
    sc.collection.objects.link(g.object("ground"))
    cam = bpy.data.objects.new("eye", bpy.data.cameras.new("eye"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    if not os.environ.get("CYCLES"):
        sc.render.engine = "BLENDER_WORKBENCH"
        w = sc.world = bpy.data.worlds.new("day")
        w.color = (1.0, 0.08, 0.5)
        sc.view_settings.view_transform = "Standard"
        sc.view_settings.exposure = 0.75
        s = sc.display.shading
        s.light, s.color_type, s.show_backface_culling, s.show_shadows, s.shadow_intensity, s.show_cavity = "STUDIO", "TEXTURE", True, True, 0.35, True
        return
    for m in bpy.data.materials:
        if m.node_tree is None:
            continue
        t = m.node_tree
        out = next(n for n in t.nodes if n.type == "OUTPUT_MATERIAL")
        for n in t.nodes:
            if n.type == "BSDF_PRINCIPLED":
                n.inputs["Subsurface Weight"].default_value = 0
        was = out.inputs["Surface"].links[0].from_socket
        mix, gone, geo = t.nodes.new("ShaderNodeMixShader"), t.nodes.new("ShaderNodeBsdfTransparent"), t.nodes.new("ShaderNodeNewGeometry")
        path, both = t.nodes.new("ShaderNodeLightPath"), t.nodes.new("ShaderNodeMath")
        both.operation = "MULTIPLY"
        t.links.new(geo.outputs["Backfacing"], both.inputs[0])
        t.links.new(path.outputs["Is Camera Ray"], both.inputs[1])
        t.links.new(both.outputs[0], mix.inputs[0])
        t.links.new(was, mix.inputs[1])
        t.links.new(gone.outputs[0], mix.inputs[2])
        t.links.new(mix.outputs[0], out.inputs["Surface"])
    w = sc.world = bpy.data.worlds.new("day")
    w.use_nodes = True
    t = w.node_tree
    bg = next(n for n in t.nodes if n.type == "BACKGROUND")
    path, mix = t.nodes.new("ShaderNodeLightPath"), t.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    colour = [s for s in mix.inputs if s.type == "RGBA"]
    colour[0].default_value, colour[1].default_value = (0.75, 0.82, 1.0, 1), (1.0, 0.08, 0.55, 1)
    t.links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
    t.links.new(next(s for s in mix.outputs if s.type == "RGBA"), bg.inputs[0])
    bg.inputs[1].default_value = 0.9
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy, sun.data.angle = 1.6, 0.1
    sun.rotation_euler = (math.radians(50), 0, math.radians(-38))
    sc.collection.objects.link(sun)
    sc.render.engine = "CYCLES"
    c = sc.cycles
    c.device, c.samples, c.use_denoising, c.max_bounces, c.transparent_max_bounces = "CPU", int(os.environ.get("SAMPLES", "7")), True, 2, 24
    sc.render.use_persistent_data = True
    sc.view_settings.view_transform = "AgX"


def shoot(name: str, views: list[View], tag: str, size: tuple[int, int], cols: int) -> None:
    sc = bpy.context.scene
    sc.render.resolution_x, sc.render.resolution_y = size
    sc.render.image_settings.file_format = "JPEG"
    folder = OUT / f"{name}_{tag}"
    folder.mkdir(parents=True, exist_ok=True)
    for q in folder.glob("*.jpg"):
        q.unlink()
    for i, (x, y, turn, pitch, fov, z) in enumerate(views):
        cam = sc.camera
        cam.location = (x, y, z)
        cam.rotation_euler = (math.radians(90 + pitch), 0, math.radians(turn))
        cam.data.angle, cam.data.clip_start = math.radians(fov), 0.02
        sc.render.filepath = str(folder / f"{i:02d}.jpg")
        bpy.ops.render.render(write_still=True)
    n = len(views)
    cols = min(cols, n)
    rows = math.ceil(n / cols)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-start_number", "0", "-i", str(folder / "%02d.jpg"), "-vf", f"tile={cols}x{rows}:padding=4", "-frames:v", "1", "-q:v", "3", str(OUT / f"{name}_{tag}.jpg")], check=True)
    print(f"{OUT / f'{name}_{tag}.jpg'}: {n} views, numbered from the upper left", flush=True)


def holes(a: Asset, rays: int = 2600) -> None:
    """Where a walker meets the back of a face before any front: the page draws nothing there."""
    m = a.far if FAR else a.near
    v, faces = np.vstack(m.verts), m.faces
    tree = BVHTree.FromPolygons(v.tolist(), faces, epsilon=0.0)
    x0, y0, x1, y1 = footprint(a)
    eyes = []
    for off in (1.3, 3.2, 8.0):
        a0, b0, a1, b1 = x0 - off, min(y0, 0) - off, x1 + off, y1 + off
        edge = [(a0, b0), (a1, b0), (a1, b1), (a0, b1), (a0, b0)]
        for (p, q), (r, s) in itertools.pairwise(edge):
            n = max(3, round(math.hypot(r - p, s - q) / (2.2 if off < 4 else 5)))
            eyes += [(p + (r - p) * k / n, q + (s - q) * k / n, z) for k in range(n) for z in ((1.65,) if off > 4 else (0.9, 1.65))]
    rng = np.random.default_rng(3)
    lo, hi = np.array([x0 - 1, min(y0, 0) - 1, 0]), np.array([x1 + 1, y1 + 1, v[:, 2].max()])
    found: dict[tuple, list] = defaultdict(list)
    cast = 0
    for e in eyes:
        aim = rng.uniform(lo, hi, (rays, 3)) - e
        aim /= np.linalg.norm(aim, axis=1, keepdims=True)
        for d in aim:
            if d[2] < 0 and -e[2] / d[2] < 0.4:
                continue
            at, seen, way = Vector(e), None, Vector(d)
            cast += 1
            for _ in range(8):
                hit, normal, i, _ = tree.ray_cast(at, way)
                if hit is None or hit.z < 0:
                    break
                if normal.dot(way) < 0:
                    break
                if m.mats[i] not in LOOSE and seen is None:
                    seen = (m.mats[i], hit.copy(), e)
                at = hit + way * 0.001
            if seen:
                q = seen[1]
                found[(seen[0], round(q.x * 1.5) / 1.5, round(q.y * 1.5) / 1.5, round(q.z * 1.5) / 1.5)].append((tuple(round(c, 2) for c in q), tuple(round(float(c), 2) for c in e)))
    total = sum(map(len, found.values()))
    print(f"{a.name}{' far' if FAR else ''}: {total} of {cast} rays from {len(eyes)} places meet a back first", flush=True)
    for (mat, *_), hits in sorted(found.items(), key=lambda kv: -len(kv[1]))[: int(os.environ.get("MOST", "22"))]:
        print(f"   {len(hits):5d}  {mat:12s} at {hits[0][0]}  seen from {hits[0][1]}")


def main() -> None:
    words = sys.argv[sys.argv.index("--") + 1 :]
    for name in words[0].split(","):
        go(name, words[1:])


def go(name: str, rest: list[str]) -> None:
    fresh()
    a, _ = built(name)
    print(f"{name}: near {a.near.triangles}, far {a.far.triangles} triangles without rooms", flush=True)
    if "holes" in rest:
        holes(a)
    if "clash" in rest:  # with CLASH=1
        clash.report(name, a.near, OUT)
    views = []
    for w in rest:
        if w not in ("walk", "holes", "clash"):
            q = [float(t) for t in w.split(",")]
            views.append((*q[:4], q[4] if len(q) > 4 else 60, q[5] if len(q) > 5 else 1.65))
    if "walk" in rest or views:
        scene(a)
    if "walk" in rest:
        shoot(name, walk(a), "walk_far" if FAR else "walk", (520, 340), 5)
    if views:
        shoot(name, views, os.environ.get("TAG", "views"), tuple(map(int, os.environ.get("SIZE", "860x560").split("x"))), int(os.environ.get("COLS", "2")))


if __name__ == "__main__":
    main()
