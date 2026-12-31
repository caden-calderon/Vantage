"""Stands somewhere in the house and looks, by its own lamps. On the processor, so several may run at once (tools/candles/calook.sh splits the views).
usage: tools/blender.sh -b --factory-startup -P tools/candles/calook.py -- VIEW ... [--size 640x360] [--samples 24] [--even] [--shell-from DIR] [--tag WORD] [--gpu]
VIEW: a name from VIEWS or x,y,z>x,y,z@FOV in kit axes (floors at 0.75 and 3.45, eyes at 2.37 and 5.07). By its own lamps the outside stands too, since its bulbs shine in; --even leaves it away but for porch, street, outside and behind. --even: plain light everywhere, for shapes and colours. Writes out/v5/candles/look/TAG_VIEW.png, or under $CANDLES_OUT/look, reading what was built there."""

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
    "porch": "0.0,-3.4,2.2>-0.2,2.5,2.1@62", "in": "0.0,0.5,2.35>-0.5,5.0,2.5@74", "stairs": "0.5,0.9,2.35>-1.3,4.6,3.3@74", "up": "-1.15,2.6,2.75>-1.3,6.0,4.4@74", "clock": "0.4,1.4,2.35>-0.2,4.0,1.9@66", "table": "-0.6,2.6,2.35>1.1,1.0,1.7@74", "hall2": "0.3,3.8,2.35>-0.4,0.3,1.9@78",
    "library": "-1.9,0.9,2.35>-5.6,4.4,1.5@80", "library2": "-2.4,2.0,2.35>-3.2,7.8,1.7@80", "fire": "-2.6,4.0,2.35>-6.2,4.0,1.5@74", "chairs": "-2.9,2.6,2.3>-4.9,4.0,1.2@70", "shelves": "-4.2,1.6,2.35>-1.8,5.6,1.8@74", "bay67": "-4.0,5.0,2.35>-1.8,6.0,1.8@72", "seat": "-2.7,5.4,2.35>-4.4,7.8,1.5@76", "front": "-3.2,4.6,2.35>-4.2,0.2,1.7@80",
    "dining": "1.5,1.2,2.35>5.6,3.6,1.6@80", "map": "3.8,0.9,2.35>4.4,4.0,2.0@80", "dining2": "6.1,3.6,2.35>1.6,0.6,1.5@80", "kitchen": "0.7,4.5,2.35>5.0,7.6,1.6@80", "kitchen2": "6.0,4.5,2.35>0.6,7.4,1.6@80", "sink": "4.4,5.6,2.35>4.6,7.8,1.7@76",
    "secret": "-3.1,5.0,2.35>-0.4,6.3,1.7@66", "desk": "-0.9,5.7,2.35>-0.8,7.8,1.6@74", "holes": "-1.35,6.0,2.35>0.05,6.2,2.0@84", "model": "-0.8,6.2,2.30>-0.85,4.5,1.4@74", "register": "-0.8,7.05,2.15>-0.8,7.5,1.50@46", "page": "-0.62,7.22,1.95>-0.62,7.50,1.53@30", "tick": "-0.57,7.38,1.72>-0.565,7.50,1.55@26", "holes2": "-0.75,5.85,2.35>0.0,5.85,2.25@60", "holes3": "-0.75,6.3,2.30>0.0,6.2,2.05@60",
    "landing": "0.3,5.6,5.05>0.0,0.2,4.6@72", "landing2": "0.2,0.8,5.05>-0.6,6.0,4.4@76", "spyglass": "0.5,1.5,5.0>0.0,0.3,4.3@66", "spare": "1.6,3.2,5.05>3.4,0.6,4.0@80", "spare2": "3.8,0.5,5.05>1.5,3.8,4.2@82", "bedroom": "-2.0,1.4,5.05>-5.4,2.4,4.0@80", "bedroom2": "-5.8,0.6,5.05>-2.2,3.4,4.1@82",
    "street": "-3.8,-5.0,1.7>-3.8,1.5,2.1@56", "street2": "4.0,-5.0,1.7>4.0,1.5,2.1@56", "outside": "0.1,-14.0,1.7>0.1,0,3.0@72", "behind": "0.1,18,1.9>0.1,8,2.6@66", "plan": "0.1,4.0,20>0.1,4.01,0@50", "planup": "0.1,4.0,22>0.1,4.01,0@44",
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
    opt = {"--size": "560x315", "--samples": "16", "--shell-from": "out/v5/candles/shell", "--tag": "", "--gain": "1.0"}
    flags, words = set(), []
    while args:
        w = args.pop(0)
        if w in opt:
            opt[w] = args.pop(0)
        elif w.startswith("--"):
            flags.add(w)
        else:
            words.append(w)
    outside = "--outside" in flags or bool({"porch", "street", "street2", "outside", "behind"} & set(words))  # then the shell in full
    fresh()
    sc, home = bpy.context.scene, Path(os.environ.get("CANDLES_OUT", kit.KIT)).resolve()
    part = "far" if "--far" in flags else "near"
    for name, where in (("candles_in", home), ("candles", ROOT / opt["--shell-from"])):
        if not (where / f"{name}.json").exists() or (name == "candles" and "--even" in flags and not outside):
            continue
        kit.KIT = where
        with bpy.data.libraries.load(str(where / f"{name}.blend")) as (source, into):
            into.collections = [c for c in source.collections if c == name]
        col = into.collections[0]
        sc.collection.children.link(col)
        for o in col.objects:
            # From indoors the outside is only walls and sills that hold back light: the coarse one does, and is a fifth of the work.
            o.hide_render = not o.name.split(".")[1].startswith("far" if name == "candles" and not outside else part)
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
    out = home / "look" if "CANDLES_OUT" in os.environ else ROOT / "out/v5/candles/look"
    out.mkdir(parents=True, exist_ok=True)
    for word in words:
        v, _, f = VIEWS.get(word, word).partition("@")
        a, b = (Vector(tuple(map(float, q.split(",")))) for q in v.split(">"))
        cam.location = a
        cam.rotation_euler = (b - a).to_track_quat("-Z", "Y").to_euler()
        cam.data.angle, cam.data.clip_start = math.radians(float(f or 62)), 0.04
        if word == "plan":
            cam.data.clip_start = 20 - 0.75 - 2.42  # cut open under the ceiling
        if word == "planup":
            cam.data.clip_start = 22 - 3.45 - 2.3
        if "--even" in flags:
            sun.location = a + Vector((0, 0, 0.2))
        name = word if word in VIEWS else "v" + "".join(ch if ch.isalnum() else "_" for ch in word)[:24]
        sc.render.filepath = str(out / f"{opt['--tag'] + '_' if opt['--tag'] else ''}{name}.png")
        bpy.ops.render.render(write_still=True)
        print("wrote", sc.render.filepath, flush=True)


main()
