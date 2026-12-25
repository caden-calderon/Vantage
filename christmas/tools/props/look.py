"""Looks at many props in one go: each named one from a few sides, on one sheet. night.py's light, but one Blender for all, so the card is held briefly.

usage: tools/blender-gpu.sh -b --factory-startup -P tools/props/look.py -- NAME[:VIEW,VIEW] ... [--day] [--far] [--sodium] [--size 480x400] [--samples 24] [--across 4] [--out sheet] [--cpu]
VIEW: front, left, right, back, close, three (the front three-quarter, at eye height), or x,y,z>x,y,z@FOV written with / instead of commas.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "kit")]
import kit
import night
from kit import ROOT, Mesh, fresh, load

if "PROPS_OUT" in os.environ:
    kit.KIT = Path(os.environ["PROPS_OUT"])

SIDES = {"front": (0, -1, 0.15), "left": (-0.8, -0.75, 0.25), "right": (0.8, -0.75, 0.25), "back": (0.4, 1, 0.3), "side": (1, 0, 0.12), "rear": (0.62, 0.78, 0.22), "three": (-0.62, -0.78, 0.22), "high": (-0.5, -0.7, 0.8)}


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :]
    opt = {"--size": "480x400", "--samples": "24", "--across": "4", "--out": "sheet"}
    flags, words = set(), []
    while args:
        a = args.pop(0)
        if a in opt:
            opt[a] = args.pop(0)
        elif a.startswith("--"):
            flags.add(a)
        else:
            words.append(a)
    w, h = map(int, opt["--size"].split("x"))
    day, shots = "--day" in flags, []
    for word in words:
        name, _, views = word.partition(":")
        fresh()
        sc = bpy.context.scene
        col = load(name)
        sc.collection.children.link(col)
        for o in col.objects:
            o.hide_render = o.name.endswith(".near" if "--far" in flags else ".far")
            # Blue of snow is not colour: how far in from its rim.
            tint, slot = np.empty(len(o.data.loops) * 4, np.float32), np.empty(len(o.data.polygons), np.int32)
            o.data.color_attributes["tint"].data.foreach_get("color", tint)
            o.data.polygons.foreach_get("material_index", slot)
            white = np.repeat(np.isin(slot, [i for i, x in enumerate(o.data.materials) if x.name.startswith("snow")]), [p.loop_total for p in o.data.polygons])
            tint = tint.reshape(-1, 4)
            tint[white, 2] = tint[white, 0]
            o.data.color_attributes["tint"].data.foreach_set("color", tint.ravel())
        info = json.loads((kit.KIT / f"{name}.json").read_text())
        ground = Mesh()
        ground.box((-60, -60, -0.4), (60, 60, 0), "snow", skip="b")
        sc.collection.objects.link(ground.object("ground"))
        sc.world = bpy.data.worlds.new("sky")
        sc.world.use_nodes = True
        bg = next(n for n in sc.world.node_tree.nodes if n.type == "BACKGROUND")
        if day:
            bg.inputs[0].default_value, bg.inputs[1].default_value = (0.8, 0.88, 1, 1), 0.45
            sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
            sun.data.energy, sun.data.angle, sun.rotation_euler = 2.2, 0.1, (0.85, -0.25, -0.5)
            sc.collection.objects.link(sun)
        else:
            bg.inputs[0].default_value, bg.inputs[1].default_value = (0.13, 0.24, 0.62, 1), 0.028
            night.lights(info)
            if "--sodium" in flags:
                night.point("sodium", Vector((-7, -9, 8.2)), (12, 3.1, 0.0), 0.12)
        sc.render.engine = "CYCLES"
        if "--cpu" not in flags:
            night.gpu()
        c = sc.cycles
        c.samples, c.use_denoising, c.max_bounces, c.sample_clamp_indirect = int(opt["--samples"]), True, 4, 3
        sc.render.resolution_x, sc.render.resolution_y = w, h
        sc.view_settings.view_transform = "Standard" if day else "AgX"
        sc.view_settings.exposure = 0 if day else 2.6
        lo, hi = (np.array(v) for v in info["box"])
        # A cord runs off: look at the thing, not at its box.
        near = next(o for o in col.objects if o.name.endswith(".near"))
        tall = np.array([v.co for v in near.data.vertices])
        tall = tall[tall[:, 2] > min(0.1, hi[2] * 0.3)]
        lo, hi = tall.min(0), tall.max(0)
        lo[2] = min(lo[2], 0)
        mid, size = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
        cam = bpy.data.objects.new("eye", bpy.data.cameras.new("eye"))
        sc.collection.objects.link(cam)
        sc.camera = cam
        for v in (views or "three").split(","):
            fov, b = 40.0, Vector(mid)
            if ">" in v:
                v, _, f = v.replace("/", ",").partition("@")
                fov = float(f or 40)
                e, b = (Vector(tuple(map(float, p.split(",")))) for p in v.split(">"))
            elif v == "close":
                b = Vector((mid[0], mid[1], lo[2] + (hi[2] - lo[2]) * 0.74))
                e = b + Vector((-0.4, -0.95, 0.12)).normalized() * size * 0.75
            else:
                e = b + Vector(SIDES[v]).normalized() * size * 1.62
                e.z = max(e.z, 0.35)
            cam.location, cam.rotation_euler, cam.data.angle, cam.data.clip_start = e, (b - e).to_track_quat("-Z", "Y").to_euler(), math.radians(fov), 0.02
            sc.render.filepath = f"/tmp/vantage-look-{os.getpid()}-{len(shots)}.png"
            bpy.ops.render.render(write_still=True)
            i = bpy.data.images.load(sc.render.filepath)
            shots.append(np.array(i.pixels, np.float32).reshape(h, w, 4))
            bpy.data.images.remove(i)
    across = min(int(opt["--across"]), len(shots))
    down = math.ceil(len(shots) / across)
    sheet = np.ones((down * h, across * w, 4), np.float32) * 0.5
    for i, s in enumerate(shots):
        r, k = down - 1 - i // across, i % across
        sheet[r * h : (r + 1) * h, k * w : (k + 1) * w] = s
    im = bpy.data.images.new("sheet", across * w, down * h)
    im.pixels.foreach_set(sheet.ravel())
    im.filepath_raw, im.file_format = str(ROOT / f"out/preview/props_{opt['--out']}.png"), "PNG"
    im.save()
    print("wrote", im.filepath_raw, flush=True)


main()
