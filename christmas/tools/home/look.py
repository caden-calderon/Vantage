"""Stands somewhere in the house and looks, by its own lamps. On the processor, so several may run at once (tools/home/look.sh splits the views).
usage: tools/blender.sh -b --factory-startup -P tools/home/look.py -- VIEW ... [--size 640x360] [--samples 24] [--even] [--shell-from DIR] [--tag WORD] [--gpu] [--outside]
VIEW: a name from VIEWS or x,y,z>x,y,z@FOV in kit axes (floor at 0.38, eyes at 2.0). --outside: the front of the house stands too (always for porch and street). --even: plain light everywhere, for shapes and colours. Writes out/home/look/TAG_VIEW.png, or under $HOME_OUT/look, reading what was built there."""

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
from kit import ROOT, Mesh, fresh
from night import gpu, lights

VIEWS = {
    "porch": "0.1,-1.6,2.0>-0.6,2.5,1.3@62", "entry": "0.0,0.35,2.0>-2.6,3.6,1.2@68", "coats": "-0.9,2.3,2.0>0.9,1.2,1.1@62", "living": "0.3,3.6,2.0>-3.4,1.0,1.0@70", "sofa": "-1.7,1.9,1.9>-2.6,4.3,1.3@62",
    "tv": "-2.3,3.1,1.7>-4.3,2.0,1.1@55", "tree": "-3.6,3.3,1.9>-1.3,0.6,1.3@60", "dining": "1.2,2.8,2.0>2.7,1.2,1.0@66", "dining2": "2.9,4.1,2.0>2.3,1.0,1.0@60", "kitchen": "-0.2,4.6,2.0>2.6,7.0,1.2@72", "kitchen2": "2.7,5.4,2.0>-1.6,6.4,1.1@72",
    "sink": "1.6,6.1,1.95>1.9,7.6,1.3@62", "fridge": "0.6,5.5,1.95>0.3,7.0,1.4@50", "hall": "-3.6,3.75,2.0>-8.8,3.8,1.4@60", "hall2": "-8.2,3.83,2.0>-4.0,3.7,1.5@62", "girl": "-6.5,2.9,2.0>-8.2,0.6,0.9@74", "girl2": "-8.2,1.4,1.9>-6.3,1.9,1.0@72",
    "bath": "-5.45,3.1,2.0>-5.1,0.3,1.0@74", "baby": "-6.8,4.6,2.0>-8.3,7.2,1.1@72", "baby2": "-8.3,6.6,1.9>-6.4,5.6,1.0@74", "parents": "-4.9,4.7,2.0>-5.2,7.2,0.9@76", "parents2": "-5.5,6.95,2.0>-3.0,4.9,1.0@74", "street": "-2.0,-7.0,1.7>-2.0,0,1.6@62",
    "plan": "-2.55,3.8,17>-2.55,3.81,0@48",
}


def one_sided() -> None:
    """A face seen from behind is not there: the page draws fronts only, and a look that shows more flatters."""
    for m in bpy.data.materials:
        t = m.node_tree
        out = next((n for n in t.nodes if n.type == "OUTPUT_MATERIAL"), None) if t else None
        if not out or not out.inputs[0].links:
            continue
        was = out.inputs[0].links[0].from_socket
        seen, mix, gap = (t.nodes.new(k) for k in ("ShaderNodeNewGeometry", "ShaderNodeMixShader", "ShaderNodeBsdfTransparent"))
        for a, b in ((seen.outputs["Backfacing"], mix.inputs[0]), (was, mix.inputs[1]), (gap.outputs[0], mix.inputs[2]), (mix.outputs[0], out.inputs[0])):
            t.links.new(a, b)


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :]
    opt = {"--size": "560x315", "--samples": "16", "--shell-from": "out/home/kit", "--tag": "", "--gain": "1.0"}
    flags, words = set(), []
    while args:
        w = args.pop(0)
        if w in opt:
            opt[w] = args.pop(0)
        elif w.startswith("--"):
            flags.add(w)
        else:
            words.append(w)
    fresh()
    sc, home = bpy.context.scene, Path(os.environ.get("HOME_OUT", kit.KIT)).resolve()
    part = "far" if "--far" in flags else "near"
    for name, where in (("ladder_in", home), ("ladder", ROOT / opt["--shell-from"])):
        if not (where / f"{name}.json").exists() or (name == "ladder" and "--outside" not in flags and not {"porch", "street"} & set(words)):
            continue
        kit.KIT = where
        with bpy.data.libraries.load(str(where / f"{name}.blend")) as (source, into):
            into.collections = [c for c in source.collections if c == name]
        col = into.collections[0]
        sc.collection.children.link(col)
        for o in col.objects:
            o.hide_render = not o.name.split(".")[1].startswith(part)
            o.cycles.shadow_terminator_geometry_offset = 0  # as tools/light/cycles.py: thin sheets showed black cells the page never has
        info = json.loads((where / f"{name}.json").read_text())
        info["lamps"] = [l for l in info["lamps"] if l["kind"] != "window"]
        if "--even" not in flags:
            lights(info)
    g = Mesh()
    g.box((-60, -60, -0.4), (60, 60, 0), "snow", skip="b")
    sc.collection.objects.link(g.object("ground"))
    world = sc.world = bpy.data.worlds.new("night")
    world.use_nodes = True
    bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs[0].default_value, bg.inputs[1].default_value = ((1, 1, 1, 1), 1.0) if "--even" in flags else ((0.13, 0.24, 0.62, 1), 0.028)
    sc.render.engine = "CYCLES"
    c = sc.cycles
    sc.render.use_persistent_data = True
    c.use_adaptive_sampling, c.adaptive_threshold = True, 0.05
    c.device, c.samples, c.use_denoising, c.max_bounces, c.sample_clamp_indirect = "CPU", int(opt["--samples"]), True, 6, 3
    if "--gpu" in flags:
        gpu()
    sc.render.resolution_x, sc.render.resolution_y = map(int, opt["--size"].split("x"))
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.exposure = 2.6 + math.log2(float(opt["--gain"]))
    cam = bpy.data.objects.new("eye", bpy.data.cameras.new("eye"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    if "--even" in flags:  # a light at the eye and no roof: what is drawn is plain to see
        sun = bpy.data.objects.new("head", bpy.data.lights.new("head", "POINT"))
        sun.data.energy, sun.data.shadow_soft_size = 60, 0.6
        sc.collection.objects.link(sun)
        sc.view_settings.exposure = 0.3
    one_sided()
    out = home / "look" if "HOME_OUT" in os.environ else ROOT / "out/home/look"
    out.mkdir(parents=True, exist_ok=True)
    for word in words:
        v, _, f = VIEWS.get(word, word).partition("@")
        a, b = (Vector(tuple(map(float, q.split(",")))) for q in v.split(">"))
        cam.location = a
        cam.rotation_euler = (b - a).to_track_quat("-Z", "Y").to_euler()
        cam.data.angle, cam.data.clip_start = math.radians(float(f or 62)), 0.04
        if word == "plan":
            cam.data.clip_start = 17 - 2.6  # cut open under the ceiling
        if "--even" in flags:
            sun.location = a + Vector((0, 0, 0.2))
        name = word if word in VIEWS else "v" + "".join(ch if ch.isalnum() else "_" for ch in word)[:24]
        sc.render.filepath = str(out / f"{opt['--tag'] + '_' if opt['--tag'] else ''}{name}.png")
        bpy.ops.render.render(write_still=True)
        print("wrote", sc.render.filepath, flush=True)


main()
