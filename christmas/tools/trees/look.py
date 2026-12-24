"""Looks at trees, one level at a time, from the ground; or at a patch of woods with each tree at the level the page would draw.

usage: tools/blender-gpu.sh -b --factory-startup -P tools/trees/look.py -- NAME [VIEW ...] [--level near|far|speck] [--day] [--sodium] [--size 960x540] [--samples 24] [--gain 1]
       ... look.py -- woods [--day] [--seed 3]
       ... look.py -- row NAME ... [--level LEVEL]: side by side in one picture
Several looks: separate them with +.
VIEW: 3, 10, 30 (metres away, at eye height), up (close to the trunk, looking up), or x,y,z>x,y,z@FOV. `levels`: near, far and speck side by side from one place, by day against a bright sky.
Writes out/preview/trees/.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "kit"), str(Path(__file__).resolve().parent)]
import kit
from kit import KIT, ROOT, Mesh, fresh, load
from night import gpu, lights, point
from sketch import stands

if "--trial" in sys.argv:
    sys.argv.remove("--trial")
    kit.KIT = KIT = KIT / "trial"
OUT = ROOT / "out/preview/trees"


def world(day: bool, gain: float) -> None:
    sc = bpy.context.scene
    w = bpy.data.worlds.new("sky")
    w.use_nodes = True
    sc.world = w
    bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
    if day:
        bg.inputs[0].default_value, bg.inputs[1].default_value = (0.9, 0.95, 1, 1), 0.8
        d = bpy.data.lights.new("sun", "SUN")
        d.energy, d.angle = 1.6, 0.2
        sun = bpy.data.objects.new("sun", d)
        sun.rotation_euler = (0.8, 0.1, 0.6)
        sc.collection.objects.link(sun)
    else:
        bg.inputs[0].default_value, bg.inputs[1].default_value = (0.13, 0.24, 0.62, 1), 0.028
    sc.view_settings.view_transform = "Standard" if day else "AgX"
    sc.view_settings.exposure = math.log2(gain) + (-0.3 if day else 2.6)


def setup(size: str, samples: int) -> bpy.types.Object:
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    gpu()
    c = sc.cycles
    c.samples, c.use_denoising, c.max_bounces, c.sample_clamp_indirect = samples, True, 4, 3
    c.denoiser = "OPENIMAGEDENOISE"
    sc.render.resolution_x, sc.render.resolution_y = map(int, size.split("x"))
    cam = bpy.data.objects.new("eye", bpy.data.cameras.new("eye"))
    cam.data.clip_start = 0.02
    sc.collection.objects.link(cam)
    sc.camera = cam
    return cam


def shoot(cam: bpy.types.Object, a: tuple, b: tuple, fov: float, path: Path) -> None:
    cam.location = a
    cam.rotation_euler = (Vector(b) - Vector(a)).to_track_quat("-Z", "Y").to_euler()
    cam.data.angle = math.radians(fov)
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    print("wrote", path, flush=True)


def ground() -> None:
    m = Mesh()
    m.box((-90, -90, -0.4), (90, 90, 0), "snow", skip="b")
    bpy.context.scene.collection.objects.link(m.object("ground"))


def trees(name: str) -> list[bpy.types.Object]:
    """The levels of a tree, its snow white: blue is not a colour there, but how far in from the rim."""
    out = list(load(name).objects)
    for o in out:
        k = next((i for i, m in enumerate(o.data.materials) if m.name.startswith("snow")), None)
        for f in o.data.polygons:
            if f.material_index == k:
                for i in f.loop_indices:
                    c = o.data.color_attributes["tint"].data[i]
                    c.color = (c.color[0], c.color[1], c.color[0], c.color[3])
    return out


def stand(ob: bpy.types.Object, at: tuple[float, float], yaw: float = 0, scale: float = 1) -> bpy.types.Object:
    o = bpy.data.objects.new(ob.name, ob.data)
    o.location, o.rotation_euler, o.scale = (*at, 0), (0, 0, yaw), (scale,) * 3
    bpy.context.scene.collection.objects.link(o)
    return o


def woods(seed: int) -> None:
    """Forty trees as the plan would stand them, a trail, and a few lit bulbs far off."""
    cols: dict[str, dict] = {}
    for name, x, y, yaw, scale, far in stands(seed):
        if name not in cols:
            cols[name] = {o.name.split(".")[1]: o for o in trees(name)}
        stand(cols[name]["near" if far < 14 else "far" if far < 40 else "speck"], (x, y), yaw, scale)
    kinds = ("red", "blue", "green", "orange", "amber")
    row = [{"kind": "c9", "color": kinds[i % 5], "at": [-9 + i * 0.4, 52, 2.6 + 0.1 * math.sin(i)], "dir": [0, 0, -1], "dead": False} for i in range(50)]
    lights({"bulbs": row, "lamps": [{"at": [-3 + 6 * i, 51.5, 1.8], "color": (1, 0.42, 0.1), "much": 2, "size": 0.2} for i in range(3)]})


def main() -> None:
    """Several looks in one run are separated by `+`: starting Blender and the card takes longer than a picture."""
    args = sys.argv[sys.argv.index("--") + 1 :]
    while args:
        k = args.index("+") if "+" in args else len(args)
        one(args[:k])
        args = args[k + 1 :]


def one(args: list[str]) -> None:
    opt, flags, words = {"--size": "960x540", "--samples": "24", "--gain": "1", "--level": "near", "--seed": "3"}, set(), []
    while args:
        a = args.pop(0)
        if a in opt:
            opt[a] = args.pop(0)
        elif a.startswith("--"):
            flags.add(a)
        else:
            words.append(a)
    name, views = words[0], words[1:] or ["10"]
    day = "--day" in flags
    fresh()
    world(day, float(opt["--gain"]))
    ground()
    cam = setup(opt["--size"], int(opt["--samples"]))
    tail = "_day" if day else "_sodium" if "--sodium" in flags else ""
    if name == "woods":
        woods(int(opt["--seed"]))
        shoot(cam, (0, -1, 1.65), (0.4, 14, 2.3), 72, OUT / f"woods{tail}.png")
        return
    if name == "row":
        at = 0.0
        for n in views:
            box = json.loads((KIT / f"{n}.json").read_text())["box"]
            at -= box[0][0]
            stand(next(o for o in trees(n) if o.name.endswith(opt["--level"])), (at, 0))
            at += box[1][0] + 0.3
        shoot(cam, (at / 2, -at * 0.62, 1.65), (at / 2, 0, at * 0.17), 80, OUT / f"row{'' if opt['--level'] == 'near' else '_' + opt['--level']}{tail}.png")
        return
    parts = {o.name.split(".")[1]: o for o in trees(name)}
    info = json.loads((KIT / f"{name}.json").read_text())
    top = info["box"][1][2]
    if "levels" in views:
        wide = max(info["box"][1][0] - info["box"][0][0], 3) * 1.08
        order = [k for k in ("near", "far", "speck") if k in parts]
        for i, k in enumerate(order):
            stand(parts[k], ((i - (len(order) - 1) / 2) * wide, 0))
        away = wide * len(order) * 0.75
        shoot(cam, (0, -away, 1.65), (0, 0, top * 0.5), 70, OUT / f"{name}_levels{tail}.png")
        return
    level = opt["--level"]
    stand(parts[level], (0, 0))
    if not day:
        lights(info)
        if "--sodium" in flags:
            point("sodium", Vector((9, -12, 8.2)), (12, 3.1, 0.0), 0.12)
    for i, v in enumerate(views):
        if ">" in v:
            v, _, f = v.partition("@")
            a, b = (tuple(map(float, p.split(","))) for p in v.split(">"))
            fov, word = float(f or 60), f"view{i}"
        elif v == "up":
            a, b, fov, word = (0.9, -1.6, 1.65), (0, 0.4, top * 0.6), 80, "up"
        else:
            d = float(v)
            a, b = (d * 0.3, -d * 0.954, 1.65), (0, 0, 1.9 if d < 6 else min(top * 0.42, d * 0.5))
            fov, word = 72 if d < 20 else 40, v
        shoot(cam, a, b, fov, OUT / f"{name}_{word}{'' if level == 'near' else '_' + level}{tail}.png")


main()
