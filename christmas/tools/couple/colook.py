"""Stands somewhere in the house and looks, by its own lamps. On the processor, so several may run at once (tools/couple/colook.sh splits the views).
usage: tools/blender.sh -b --factory-startup -P tools/couple/colook.py -- VIEW ... [--size 640x360] [--samples 24] [--even] [--shell-from DIR] [--tag WORD] [--gpu]
VIEW: a name from VIEWS or x,y,z>x,y,z@FOV in kit axes (floor at 0.52, eyes at 2.12). By its own lamps the outside stands too, since its bulbs shine in; --even leaves it away but for porch, street, front and behind. --even: plain light everywhere, for shapes and colours. Writes out/v5/couple/look/TAG_VIEW.png, or under $COUPLE_OUT/look, reading what was built there."""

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
    "porch": "0.3,-2.6,2.1>0.4,2.5,1.6@62", "in": "0.3,3.35,2.12>-6.0,3.72,1.5@62", "hall": "-0.6,3.6,2.12>-6.5,3.7,1.5@62", "hall2": "-5.2,3.7,2.12>0,3.65,1.6@66", "nursery": "-5.8,3.3,2.12>-7.6,1.9,1.1@84", "nursery2": "-8.9,0.5,2.12>-6.2,3.2,1.2@86", "chart": "-4.6,3.65,2.0>-5.5,3.68,1.6@66",
    "living": "0.3,2.9,2.12>4.0,1.9,1.2@80", "living2": "6.4,0.6,2.12>1.0,3.2,1.3@84", "bay": "3.9,2.9,2.12>4.05,0.0,1.4@84", "wall": "3.6,0.7,2.12>3.6,4.1,1.5@88", "entry": "1.0,2.8,2.12>-0.9,0.9,1.3@78", "divider": "0.1,2.4,2.12>1.9,0.4,1.4@78",
    "kitchen": "1.0,4.6,2.12>4.6,7.2,1.3@82", "kitchen2": "6.4,7.2,2.12>2.0,4.6,1.3@84", "sink": "3.7,5.3,2.12>3.7,7.5,1.4@80", "fridge": "4.2,6.6,2.12>5.0,4.3,1.3@74", "dining": "-1.6,4.5,2.12>-0.7,7.3,1.2@86", "dining2": "0.2,7.3,2.12>-2.0,4.6,1.3@86",
    "empty": "-1.5,2.8,2.12>-3.8,0.6,1.3@86", "empty2": "-4.4,0.5,2.12>-1.8,2.6,1.3@86", "closet": "-3.9,2.2,2.12>-5.3,1.9,1.4@80", "bath": "-3.7,4.4,2.12>-3.3,7.2,1.1@84", "bath2": "-3.8,6.6,2.12>-2.8,4.8,1.3@84", "bedroom": "-4.8,4.5,2.12>-7.2,6.6,1.0@86", "bedroom2": "-8.2,7.3,2.12>-5.4,4.8,1.1@86",
    "wardrobe": "-6.9,5.6,2.12>-9.0,6.0,1.6@80", "street": "4.05,-5.0,1.7>4.05,1.5,1.5@52", "street2": "-7.0,-3.6,1.7>-7.2,3,1.5@46", "front": "-1.2,-13.0,1.7>-1.2,0,1.8@72", "behind": "-1.2,16,2.2>-1.2,7.8,1.8@66", "plan": "-1.25,3.9,19>-1.25,3.91,0@52",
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
    opt = {"--size": "560x315", "--samples": "16", "--shell-from": "out/v5/couple/shell", "--tag": "", "--gain": "1.0"}
    flags, words = set(), []
    while args:
        w = args.pop(0)
        if w in opt:
            opt[w] = args.pop(0)
        elif w.startswith("--"):
            flags.add(w)
        else:
            words.append(w)
    outside = "--outside" in flags or bool({"porch", "street", "street2", "front", "behind"} & set(words))  # then the shell in full
    fresh()
    sc, home = bpy.context.scene, Path(os.environ.get("COUPLE_OUT", kit.KIT)).resolve()
    part = "far" if "--far" in flags else "near"
    for name, where in (("couple_in", home), ("couple", ROOT / opt["--shell-from"])):
        if not (where / f"{name}.json").exists() or (name == "couple" and "--even" in flags and not outside):
            continue
        kit.KIT = where
        with bpy.data.libraries.load(str(where / f"{name}.blend")) as (source, into):
            into.collections = [c for c in source.collections if c == name]
        col = into.collections[0]
        sc.collection.children.link(col)
        for o in col.objects:
            # From indoors the outside is only walls and sills that hold back light: the coarse one does, and is a fifth of the work.
            o.hide_render = not o.name.split(".")[1].startswith("far" if name == "couple" and not outside else part)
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
    out = home / "look" if "COUPLE_OUT" in os.environ else ROOT / "out/v5/couple/look"
    out.mkdir(parents=True, exist_ok=True)
    for word in words:
        v, _, f = VIEWS.get(word, word).partition("@")
        a, b = (Vector(tuple(map(float, q.split(",")))) for q in v.split(">"))
        cam.location = a
        cam.rotation_euler = (b - a).to_track_quat("-Z", "Y").to_euler()
        cam.data.angle, cam.data.clip_start = math.radians(float(f or 62)), 0.04
        if word == "plan":
            cam.data.clip_start = 19 - 2.7  # cut open under the ceiling
        if "--even" in flags:
            sun.location = a + Vector((0, 0, 0.2))
        name = word if word in VIEWS else "v" + "".join(ch if ch.isalnum() else "_" for ch in word)[:24]
        sc.render.filepath = str(out / f"{opt['--tag'] + '_' if opt['--tag'] else ''}{name}.png")
        bpy.ops.render.render(write_still=True)
        print("wrote", sc.render.filepath, flush=True)


main()
