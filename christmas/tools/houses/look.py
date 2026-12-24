"""A quick look on the processor, by plain slanting daylight or, with --night, by a house's own bulbs as tools/kit/night.py does it: needs no graphics card and no lock.

usage: tools/blender.sh -b --factory-startup -P tools/houses/look.py -- NAME x,y,z>x,y,z@FOV ... [--far] [--night] [--size 800x450] [--samples 12]    writes out/preview/look_NAME_N.png
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
import kit
from kit import ROOT, Mesh, fresh, load
from night import lights

if "HOUSES_OUT" in os.environ:
    kit.KIT = Path(os.environ["HOUSES_OUT"])


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :]
    opt = {"--size": "800x450", "--samples": "12"}
    words, far, night = [], False, False
    while args:
        w = args.pop(0)
        if w in opt:
            opt[w] = args.pop(0)
        elif w == "--far":
            far = True
        elif w == "--night":
            night = True
        else:
            words.append(w)
    name, views = words[0], words[1:]
    fresh()
    sc = bpy.context.scene
    col = load(name)
    sc.collection.children.link(col)
    for o in col.objects:
        o.hide_render = o.name.endswith(".pane") or o.name.endswith(".near" if far else ".far")
    info = json.loads((kit.KIT / f"{name}.json").read_text())
    before = set(sc.collection.objects)
    lights(info)
    if not night:
        for o in set(sc.collection.objects) - before:
            if o.type == "LIGHT":
                bpy.data.objects.remove(o)
    g = Mesh()
    g.box((-60, -60, -0.4), (60, 60, 0), "snow", skip="b")
    sc.collection.objects.link(g.object("ground"))
    world = sc.world = bpy.data.worlds.new("day")
    world.use_nodes = True
    bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs[0].default_value, bg.inputs[1].default_value = (0.55, 0.68, 0.9, 1), 0.45
    if night:
        bg.inputs[0].default_value, bg.inputs[1].default_value = (0.13, 0.24, 0.62, 1), 0.028
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy, sun.data.angle, sun.data.color = 1.9, 0.05, (1, 0.93, 0.8)
    sun.rotation_euler = (math.radians(52), 0, math.radians(-38))
    if not night:
        sc.collection.objects.link(sun)
    sc.render.engine = "CYCLES"
    c = sc.cycles
    c.device, c.samples, c.use_denoising, c.max_bounces = "CPU", int(opt["--samples"]), True, 4 if night else 3
    c.sample_clamp_indirect = 3
    w, h = map(int, opt["--size"].split("x"))
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.exposure = 2.3 if night else 0
    cam = bpy.data.objects.new("eye", bpy.data.cameras.new("eye"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    for i, v in enumerate(views, int(os.environ.get("LOOK_TAG", "0"))):
        v, _, f = v.partition("@")
        a, b = (Vector(tuple(map(float, p.split(",")))) for p in v.split(">"))
        cam.location = a
        cam.rotation_euler = (b - a).to_track_quat("-Z", "Y").to_euler()
        cam.data.angle, cam.data.clip_start = math.radians(float(f or 60)), 0.02
        sc.render.filepath = str(ROOT / f"out/preview/look_{name}_{i}.png")
        bpy.ops.render.render(write_still=True)


main()
