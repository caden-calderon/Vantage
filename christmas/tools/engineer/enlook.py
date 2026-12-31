"""Stands somewhere in the house and looks, by its own lamps. On the processor, so several may run at once (tools/engineer/enlook.sh splits the views).
usage: tools/blender.sh -b --factory-startup -P tools/engineer/enlook.py -- VIEW ... [--size 640x360] [--samples 24] [--even] [--shell-from DIR] [--tag WORD] [--gpu]
VIEW: a name from VIEWS or x,y,z>x,y,z@FOV in kit axes (floor at 0.45, eyes at 2.05). By its own lamps the outside stands too, since the bulbs of the eaves shine in; --even leaves it away but for porch, street, front and behind. --even: plain light everywhere, for shapes and colours. Writes out/v5/engineer/look/TAG_VIEW.png, or under $HOUSE_OUT/look, reading what was built there."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
import kit
from kit import ROOT, Mesh, fresh
from night import gpu, lights

VIEWS = {
    "board": "-2.6,-2.6,1.8>-3.35,0,1.75@56", "enter": "0.0,-0.5,2.07>1.6,3.4,1.55@66", "door": "0.05,0.35,2.07>1.9,2.6,1.6@72", "bridge": "0.25,0.5,2.07>-0.05,2.6,2.55@66", "arm": "0.35,1.5,2.07>-0.6,3.4,1.35@66", "up": "-0.5,2.6,2.07>-0.6,5.0,3.6@70", "passage": "0.6,5.9,2.07>0.3,0.5,1.7@74",
    "hooks": "0.6,1.9,2.07>-1.05,0.9,1.5@70", "opening": "1.0,1.35,2.07>5.0,4.3,1.4@66", "street": "3.9,1.5,2.07>3.9,4.6,1.25@70", "street2": "1.8,3.6,2.07>4.6,4.2,1.35@66", "street3": "5.8,3.0,2.07>3.4,4.4,1.3@66", "own": "5.35,3.9,2.0>4.3,4.6,1.6@34", "home": "3.75,3.95,1.80>4.33,4.62,1.62@44", "walk": "4.02,4.33,1.66>4.34,4.62,1.60@40", "park": "4.6,2.6,1.95>3.8,3.8,1.55@52", "slate": "4.9,1.75,1.95>4.86,2.32,1.68@34", "train": "0.35,1.45,2.0>0.25,2.45,2.72@34", "engine": "1.0,1.9,2.35>0.64,2.45,2.72@14", "caboose": "0.0,1.8,2.5>-0.08,2.45,2.73@22", "trains2": "6.0,1.2,2.07>1.4,2.0,2.0@80",
    "fire": "5.7,2.4,2.07>8.4,4.4,1.3@72", "clocks": "5.4,2.2,2.07>6.9,5.2,2.1@66", "tree": "5.0,2.9,2.07>7.2,0.6,1.4@74", "window": "4.3,2.1,2.07>4.9,0.2,1.8@80", "panel": "3.6,1.35,2.07>3.6,2.4,1.35@60", "wire": "5.7,1.1,2.07>4.95,2.6,1.9@66",
    "kitchen": "1.6,6.5,2.07>6.5,6.7,1.35@78", "kitchen2": "8.0,6.9,2.07>2.6,6.6,1.3@78", "table": "4.4,7.1,2.07>3.6,5.5,1.4@66", "sink": "5.9,6.2,2.07>6.1,8.0,1.35@74", "range": "7.0,7.0,2.07>6.8,5.3,1.4@72", "back": "1.6,5.9,2.07>1.2,8.0,1.3@80",
    "bench": "-1.6,2.6,2.07>-3.7,1.8,1.4@78", "bench2": "-1.8,3.6,2.07>-3.5,0.6,1.5@76", "bench3": "-2.6,0.7,2.07>-2.3,5.9,1.4@76", "iron": "-2.75,2.2,2.05>-3.45,2.2,1.4@50", "loop": "-1.5,3.6,2.07>-2.8,0.6,2.6@80", "wash": "-0.45,7.0,2.07>-3.3,6.8,1.2@80",
    "pavement": "4.4,-8.0,1.7>4.6,0,1.7@40", "front": "0.0,-16.0,1.7>0.6,0,3.0@66", "chair": "6.9,4.3,1.55>4.0,3.4,1.3@66", "plan": "2.35,4.1,17>2.35,4.11,0@50",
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


def shades_let_light_through() -> None:
    """As the bake has it (tools/light/cycles.py, `tame`): what glows is there for the eye alone, and holds back no lamp."""
    for m in bpy.data.materials:
        name = m.name.split(".")[0]
        if name not in kit.PALETTE or kit.PALETTE[name].kind not in ("lit", "screen"):
            continue
        t = m.node_tree
        out = next(n for n in t.nodes if n.type == "OUTPUT_MATERIAL")
        was = out.inputs[0].links[0].from_socket
        path, mix, gap = (t.nodes.new(k) for k in ("ShaderNodeLightPath", "ShaderNodeMixShader", "ShaderNodeBsdfTransparent"))
        for a, b in ((path.outputs["Is Camera Ray"], mix.inputs[0]), (gap.outputs[0], mix.inputs[1]), (was, mix.inputs[2]), (mix.outputs[0], out.inputs[0])):
            t.links.new(a, b)


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :]
    opt = {"--size": "560x315", "--samples": "16", "--shell-from": "out/kit", "--tag": "", "--gain": "1.0"}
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
    sc, home = bpy.context.scene, Path(os.environ.get("HOUSE_OUT", kit.KIT)).resolve()
    part = "far" if "--far" in flags else "near"
    for name, where in (("engineer_in", home), ("engineer", ROOT / opt["--shell-from"])):
        if not (where / f"{name}.json").exists() or (name == "engineer" and "--even" in flags and not {"enter", "pavement", "front", "board"} & set(words)):
            continue
        kit.KIT = where
        with bpy.data.libraries.load(str(where / f"{name}.blend")) as (source, into):
            into.collections = [c for c in source.collections if c == name]
        col = into.collections[0]
        sc.collection.children.link(col)
        for o in col.objects:
            # From indoors the outside is only walls and sills that hold back light: the coarse one does, and is a fifth of the work.
            o.hide_render = not o.name.split(".")[1].startswith("far" if name == "engineer" and not {"enter", "pavement", "front", "board"} & set(words) else part)
            o.cycles.shadow_terminator_geometry_offset = 0  # as tools/light/cycles.py: thin sheets showed black cells the page never has
        info = json.loads((where / f"{name}.json").read_text())
        for ob in (o for o in col.objects if ".near" in o.name and info.get("pieces")):  # as it is before anything has been done, or with --home after
            v = np.array([w.co for w in ob.data.vertices])
            off = np.zeros(len(v), bool)
            for q in info["pieces"]:
                if q["does"] == ("goes" if "--home" in flags else "comes"):
                    off |= ((v > q["lo"]) & (v < q["hi"])).all(1)
            v[off] = (0, 0, -9)
            ob.data.vertices.foreach_set("co", v.ravel())
        info["lamps"] = [l for l in info["lamps"] if l["kind"] != "window"]
        if "--even" not in flags:
            lights(info)
    g = Mesh()
    if "--garden" in flags:  # what stands behind the house, on the plan's own snow
        sys.path[:0] = [str(ROOT / "tools/backs"), str(ROOT / "tools/props")]
        from by_engineer import SPOTS, height
        for name, (x, y) in SPOTS.items():
            with bpy.data.libraries.load(str(home / f"{name}.blend")) as (source, into):
                into.collections = [c for c in source.collections if c == name]
            sc.collection.children.link(into.collections[0])
            for o in into.collections[0].objects:
                o.location, o.hide_render = (x, y, height(x, y)), ".near" not in o.name
            info = json.loads((home / f"{name}.json").read_text())
            for lamp in info["lamps"]:
                lamp["at"] = [lamp["at"][0] + x, lamp["at"][1] + y, lamp["at"][2] + height(x, y)]
            if "--even" not in flags:
                lights(info)
        g.grid(lambda u, v: np.c_[-14 + 28 * u, 6 + 24 * v, [height(-14 + 28 * a, 6 + 24 * b) for a, b in zip(u, v, strict=True)]], 112, 96, "snow")
    else:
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
    shades_let_light_through()
    out = home / "look" if "HOUSE_OUT" in os.environ else ROOT / "out/v5/engineer/look"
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
