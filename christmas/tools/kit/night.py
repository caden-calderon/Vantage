"""Looks at an asset at night, lit by nothing but its own bulbs and lamps, a deep blue sky and, if asked, a sodium street lamp.

usage: tools/blender-gpu.sh -b --factory-startup -P tools/kit/night.py -- NAME [VIEW ...] [--size 1280x720] [--samples 96] [--far] [--day] [--sodium] [--gain 1.0]
VIEW: front, left, right, back, top, close, or x,y,z>x,y,z (from, looking at), or x,y,z>x,y,z@FOV. Writes out/preview/NAME_VIEW.png.
--day: plain even light, to judge shapes and colours. The snow it stands on is flat.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kit import KIT, ROOT, SIZE, Mesh, fresh, load, strength  # noqa: E402

LIGHT = 26.0
"""Watts Blender gives a point light that stands for one table lamp."""


def gpu() -> None:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
        except TypeError:
            continue
        found = [d for d in prefs.devices if d.type == kind]
        if found:
            for d in prefs.devices:
                d.use = d in found
            bpy.context.scene.cycles.device = "GPU"
            return


def point(name: str, at: Vector, rgb: tuple[float, float, float], size: float) -> None:
    y = max(rgb)
    if y <= 0:
        return
    d = bpy.data.lights.new(name, "POINT")
    d.color, d.energy, d.shadow_soft_size = [c / y for c in rgb], LIGHT * y, size
    o = bpy.data.objects.new(name, d)
    o.location = at
    bpy.context.scene.collection.objects.link(o)


def lights(info: dict) -> None:
    """Every bulb and lamp, as light and as a glowing shape."""
    shapes: dict[tuple, list] = {}
    for i, b in enumerate(info["bulbs"]):
        r, long = SIZE[b["kind"]]
        at, way = Vector(b["at"]), Vector(b["dir"])
        rgb = (0, 0, 0) if b["dead"] else strength(b["kind"], b["color"])
        shapes.setdefault((b["kind"], b["color"], b["dead"]), []).append((at, way, r, long, rgb))
        if not b["dead"]:
            point(f"bulb{i}", at + way * long * 0.5, rgb, r)
    for (kind, color, dead), many in shapes.items():
        m = Mesh()
        for at, way, r, long, _ in many:
            pts = [at + way * long * t for t in (0, 0.2, 0.45, 0.7, 0.9, 1.0)]
            m.tube([tuple(p) for p in pts], [r * 0.55, r * 0.93, r, r * 0.72, r * 0.35, r * 0.04], "plastic", 8)
        ob = m.object(f"glass {kind} {color}")
        rgb = many[0][4]
        mat = bpy.data.materials.new("glow")
        mat.use_nodes = True
        t = mat.node_tree
        t.nodes.clear()
        e, o = t.nodes.new("ShaderNodeEmission"), t.nodes.new("ShaderNodeOutputMaterial")
        # The light is already there as a point: this is only what the eye sees of it, held down so that painted red stays red.
        e.inputs["Color"].default_value = (*(c / max(max(rgb), 1e-9) for c in rgb), 1) if not dead else (0.02, 0.02, 0.02, 1)
        e.inputs["Strength"].default_value = 0.55 * (max(rgb) / 0.09) ** 0.3 if not dead else 1
        t.links.new(e.outputs[0], o.inputs[0])
        ob.data.materials.clear()
        ob.data.materials.append(mat)
        ob.visible_diffuse = ob.visible_glossy = ob.visible_shadow = ob.visible_transmission = False
        bpy.context.scene.collection.objects.link(ob)
    for i, l in enumerate(info["lamps"]):
        c = l["color"]
        y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
        point(f"lamp{i}", Vector(l["at"]), tuple(v / y * l["much"] for v in c), l["size"])


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :]
    opt = {"--size": "1280x720", "--samples": "96", "--gain": "1.0"}
    flags, words = set(), []
    while args:
        a = args.pop(0)
        if a in opt:
            opt[a] = args.pop(0)
        elif a.startswith("--"):
            flags.add(a)
        else:
            words.append(a)
    name, views = words[0], words[1:] or ["front"]
    fresh()
    sc = bpy.context.scene
    col = load(name)
    sc.collection.children.link(col)
    for o in col.objects:
        o.hide_render = o.name.endswith(".pane") or o.name.endswith(".near" if "--far" in flags else ".far")
    info = json.loads((KIT / f"{name}.json").read_text())
    ground = Mesh()
    ground.box((-60, -60, -0.4), (60, 60, 0), "snow", skip="b")
    g = ground.object("ground")
    sc.collection.objects.link(g)
    world = bpy.data.worlds.new("night")
    world.use_nodes = True
    sc.world = world
    bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    if "--day" in flags:
        bg.inputs[0].default_value, bg.inputs[1].default_value = (0.9, 0.95, 1, 1), 1.0
        sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
        sun.data.energy, sun.data.angle = 2.0, 0.2
        sun.rotation_euler = (0.8, 0.1, 0.6)
        sc.collection.objects.link(sun)
    else:
        bg.inputs[0].default_value, bg.inputs[1].default_value = (0.13, 0.24, 0.62, 1), 0.028
        lights(info)
        if "--sodium" in flags:
            point("sodium", Vector((9, -12, 8.2)), (12, 3.1, 0.0), 0.12)
    sc.render.engine = "CYCLES"
    gpu()
    c = sc.cycles
    c.samples, c.use_denoising, c.max_bounces, c.sample_clamp_indirect = int(opt["--samples"]), True, 5, 3
    try:
        c.denoiser = "OPENIMAGEDENOISE"
    except TypeError:
        pass
    w, h = map(int, opt["--size"].split("x"))
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.view_settings.view_transform = "Standard" if "--day" in flags else "AgX"
    sc.view_settings.exposure = math.log2(float(opt["--gain"])) + (0 if "--day" in flags else 2.6)
    lo, hi = (np.array(v) for v in info["box"])
    mid, size = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
    cam = bpy.data.objects.new("eye", bpy.data.cameras.new("eye"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    (ROOT / "out/preview").mkdir(parents=True, exist_ok=True)
    for i, v in enumerate(views):
        fov, at = 50.0, Vector((mid[0], mid[1], max(0.4, mid[2])))
        away = max(0.6, max((hi - lo)[2] * w / h, *(hi - lo)[:2]) * 0.62 / math.tan(math.radians(25)) + (hi - lo)[1] * 0.5)
        if ">" in v:
            v, _, f = v.partition("@")
            fov = float(f or 60)
            a, b = (Vector(tuple(map(float, p.split(",")))) for p in v.split(">"))
            word = f"view{i}"
        else:
            word = v
            d = {"front": (0.0, -1, 0.12), "left": (-0.8, -0.75, 0.2), "right": (0.8, -0.75, 0.2), "back": (0.3, 1, 0.25), "top": (0.1, -0.6, 1.2), "close": (-0.25, -0.6, 0.1)}[v]
            a, b = at + Vector(d) * away, at
            a.z = max(a.z, min(1.6, size))
        cam.location = a
        cam.rotation_euler = (b - a).to_track_quat("-Z", "Y").to_euler()
        cam.data.angle = math.radians(fov)
        cam.data.clip_start = 0.02
        sc.render.filepath = str(ROOT / f"out/preview/{name}_{word}{'_far' if '--far' in flags else ''}{'_day' if '--day' in flags else ''}.png")
        bpy.ops.render.render(write_still=True)
        print("wrote", sc.render.filepath, flush=True)


if __name__ == "__main__":
    main()
