"""Stands somewhere in the house and looks, by its own lamps. On the processor, so several may run at once (tools/blue/blook.sh splits the views).
usage: tools/blender.sh -b --factory-startup -P tools/blue/blook.py -- VIEW ... [--size 640x360] [--samples 24] [--even] [--shell-from DIR] [--tag WORD] [--gpu]
VIEW: a name from VIEWS or x,y,z>x,y,z@FOV in kit axes (floor at 0.45, eyes at 2.05). By its own lamps the outside stands too, since the blue bulbs shine in; --even leaves it away but for porch, street, front and behind. --even: plain light everywhere, for shapes and colours. Writes out/v4/blue/look/TAG_VIEW.png, or under $BLUE_OUT/look, reading what was built there."""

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
    "wreath": "-0.65,-1.0,2.0>0.5,0.75,1.65@56", "porch": "0.2,-2.4,2.05>-0.15,1.5,1.5@60", "entry": "0.0,0.35,2.05>-0.45,4.6,1.5@76", "pegs": "0.35,1.6,2.05>-0.95,0.75,1.5@74", "coats": "-0.6,0.6,2.05>0.6,2.0,1.4@74", "passage": "-0.5,4.8,2.05>-0.4,0.2,1.5@76", "back_hall": "-0.4,4.75,2.05>-2.0,4.45,1.45@80",
    "stairs": "-0.15,2.4,2.05>-0.95,3.5,1.45@72", "living": "1.2,1.3,2.05>4.2,3.4,1.35@80", "hearth": "3.4,2.2,2.05>1.05,3.05,1.2@66", "window": "3.6,3.7,2.05>2.6,0.2,1.35@76", "to_table": "2.0,0.6,2.05>3.9,5.4,1.3@66", "kitchen": "0.15,4.65,2.05>3.6,6.6,1.25@80",
    "kitchen2": "4.3,6.8,2.05>1.0,4.6,1.25@80", "range": "2.3,6.3,2.05>1.9,4.1,1.35@72", "sink": "2.0,5.1,2.05>2.0,7.1,1.35@76", "table": "2.9,6.6,2.05>4.5,4.8,1.2@76", "back": "1.4,4.8,2.05>0.0,7.1,1.35@70", "music": "-1.2,2.4,2.05>-3.9,0.6,1.35@82",
    "music2": "-4.4,0.5,2.05>-1.6,3.0,1.4@80", "bedroom": "-2.15,4.6,2.05>-4.2,6.6,1.2@82", "bedroom2": "-4.4,6.8,2.05>-2.6,4.0,1.35@80", "closet": "-3.3,5.0,2.05>-4.1,3.7,1.4@60", "bath": "-0.95,5.25,2.05>-1.3,7.0,1.15@84", "bath2": "-0.8,6.3,2.05>-1.7,5.4,1.25@84",
    "street": "2.6,-7.0,1.7>2.2,0,1.6@58", "front": "0.0,-14.0,1.7>0.2,0,3.0@62", "chair": "3.6,0.95,1.55>0.6,-6.0,0.7@60", "behind": "-1.0,14,2.2>0,7.3,2.4@60", "plan": "0,3.65,17>0,3.66,0@46",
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
    sc, home = bpy.context.scene, Path(os.environ.get("BLUE_OUT", kit.KIT)).resolve()
    part = "far" if "--far" in flags else "near"
    for name, where in (("blue_in", home), ("blue", ROOT / opt["--shell-from"])):
        if not (where / f"{name}.json").exists() or (name == "blue" and "--even" in flags and not {"porch", "wreath", "street", "front", "behind"} & set(words)):
            continue
        kit.KIT = where
        with bpy.data.libraries.load(str(where / f"{name}.blend")) as (source, into):
            into.collections = [c for c in source.collections if c == name]
        col = into.collections[0]
        sc.collection.children.link(col)
        for o in col.objects:
            # From indoors the outside is only walls and sills that hold back light: the coarse one does, and is a fifth of the work.
            o.hide_render = not o.name.split(".")[1].startswith("far" if name == "blue" and not {"porch", "wreath", "street", "front", "behind"} & set(words) else part)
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
    shades_let_light_through()
    out = home / "look" if "BLUE_OUT" in os.environ else ROOT / "out/v4/blue/look"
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
