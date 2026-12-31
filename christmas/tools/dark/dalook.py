"""Stands somewhere in the house and looks, by its own lamps. On the processor, so several may run at once (tools/dark/dalook.sh splits the views).
usage: tools/blender.sh -b --factory-startup -P tools/dark/dalook.py -- VIEW ... [--size 640x360] [--samples 24] [--even] [--shell-from DIR] [--tag WORD] [--gpu]
VIEW: a name from VIEWS or x,y,z>x,y,z@FOV in kit axes (floor at 0.42, eyes at 2.0). Without --even all the lights of the neighbourhood shine in, as plan.json has them. --off: the bulb is off, and what is luminous shines. --even: plain light everywhere, for shapes and colours. Writes out/v5/dark/look/TAG_VIEW.png, or under $DARK_OUT/look, reading what was built there."""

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
from palette import strength

VIEWS = {
    "porch": "0.1,-2.6,2.0>-0.1,1.5,1.5@62", "in": "0.0,0.5,2.0>-0.6,4.0,1.4@78", "living": "0.55,1.5,2.0>-3.4,1.9,1.2@80", "living2": "-3.6,3.1,2.0>0.4,1.0,1.3@80", "window": "-0.9,2.6,2.0>-2.9,0.2,1.25@74", "clock": "-0.4,1.6,2.0>0.95,2.95,1.8@60",
    "kitchen": "1.15,1.9,2.0>4.2,1.6,1.35@82", "sink": "2.6,1.9,2.0>2.75,0.2,1.35@74", "cards": "2.7,1.1,2.0>2.7,3.5,1.6@72", "table": "2.7,2.5,2.0>1.2,0.5,1.2@72", "fridge": "1.9,1.6,2.0>4.1,3.1,1.3@66", "through": "0.4,1.85,2.0>4.2,1.9,1.5@70",
    "back": "0.75,4.1,2.0>3.9,6.9,1.2@80", "back2": "4.0,4.6,2.0>0.8,6.4,1.2@80", "plants": "2.0,6.0,2.0>4.2,7.0,1.2@72", "hall": "0.3,4.15,2.0>-6.8,4.2,1.5@66", "hall2": "-5.4,4.2,2.0>0.4,4.2,1.3@70", "boxes": "-4.6,4.1,2.0>-6.6,4.25,1.0@66",
    "hers": "-4.6,3.3,2.0>-6.2,0.5,1.0@84", "hers2": "-6.4,0.7,2.0>-4.4,3.5,1.3@84", "bedroom": "-2.9,5.0,2.0>-6.0,6.6,1.0@80", "bedroom2": "-4.4,7.0,2.0>-3.4,4.9,1.3@84", "bath": "-1.15,4.95,2.0>-1.5,7.2,1.0@84", "bath2": "-1.5,6.2,2.0>-0.7,5.7,1.4@78",
    "garage": "4.7,4.4,1.95>7.4,5.8,0.9@84", "garage2": "7.3,6.9,1.65>5.2,0.6,1.0@80", "bench": "6.5,5.5,1.65>7.7,5.5,1.0@80", "line": "5.8,5.6,1.65>6.0,7.2,1.35@80",
    "street": "2.6,-7.0,1.7>1.2,0,1.6@58", "front": "0.4,-15.0,1.7>0.4,0,2.4@62", "pane": "2.6,-1.6,1.7>2.8,2.5,1.5@60", "behind": "0.0,15,2.2>0,7.3,2.0@64", "left": "-13,5,1.9>-7,3.4,1.8@60", "plan": "0.4,3.65,19>0.4,3.66,0@46",
}
OUTSIDE = {"porch", "street", "front", "behind", "pane", "left"}


def street() -> dict:
    """Every light of the neighbourhood as this house has it: bulbs and lamps of all that is placed in plan/plan.json, those of one colour that stand close together gathered into one, and of these the few hundred that matter here. Worked out once and kept beside the pictures."""
    kept = Path(os.environ.get("DARK_OUT", ROOT / "out/v5/dark")) / "street.json"
    if kept.exists():  # work it out anew by deleting it
        return json.loads(kept.read_text())
    plan, ground = json.loads((ROOT / "plan/plan.json").read_text()), np.load(ROOT / "plan/ground.npy")
    lots = {o["name"]: o for o in plan["lots"]}
    me, per = lots["dark"], ground.shape[1] / plan["tile"][0]
    w, d = plan["tile"]
    c, s = math.cos(me["yaw"]), math.sin(me["yaw"])
    many: dict[tuple, list] = {}
    for name, o in [*((n, o) for n, o in lots.items() if n != "dark"), *((t["asset"], t) for t in plan["things"])]:
        note = ROOT / f"out/kit/{name}.json"
        if not note.exists():
            continue
        info = json.loads(note.read_text())
        high = o["y"] if "y" in o else float(ground[int((o["z"] + d / 2) % d * per), int((o["x"] + w / 2) % w * per)])
        u, v, k = math.cos(o["yaw"]), math.sin(o["yaw"]), o.get("scale", 1)
        shining = [(b["at"], strength(b["kind"], b["color"])) for b in info["bulbs"] if not b["dead"]]
        shining += [(q["at"], tuple(x / (0.2126 * q["color"][0] + 0.7152 * q["color"][1] + 0.0722 * q["color"][2]) * q["much"] for x in q["color"])) for q in info["lamps"]]
        for (ax, ay, az), rgb in shining:
            x, z = o["x"] + k * (ax * u - ay * v), o["z"] + k * (-ax * v - ay * u)
            dx, dz = (x - me["x"] + w / 2) % w - w / 2, (z - me["z"] + d / 2) % d - d / 2
            q = np.array([dx * c - dz * s, -(dx * s + dz * c), high + k * az - me["y"]])
            if np.hypot(q[0], q[1]) > 78:
                continue
            tone = tuple(np.round(np.array(rgb) / max(rgb), 1))
            many.setdefault((*np.floor(q / ((2.0, 2.0, 0.6) if np.hypot(q[0], q[1]) > 20 else (0.7, 0.7, 0.3))).astype(int), tone), []).append((q, np.array(rgb)))
    out = []
    for some in many.values():
        rgb = sum(c for _, c in some)
        at = sum(q * c.max() for q, c in some) / sum(c.max() for _, c in some)
        out.append({"kind": "street", "at": at.tolist(), "color": rgb.tolist(), "much": float(0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]), "size": 0.05})
    weight = lambda q: q["much"] / max(1.0, float(np.sum(np.square(q["at"]))))
    out.sort(key=weight, reverse=True)
    whole, best = sum(map(weight, out)), out[:90]
    k = whole / sum(map(weight, best))
    print(len(out), "lights from the street, the first", len(best), f"give {1 / k:.0%} of it", flush=True)
    for q in best:
        q["much"] *= k
    kept.write_text(json.dumps({"bulbs": [], "lamps": best}))
    return {"bulbs": [], "lamps": best}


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
    opt = {"--size": "560x315", "--samples": "16", "--shell-from": "out/v5/dark/kit", "--tag": "", "--gain": "1.0"}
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
    sc, home = bpy.context.scene, Path(os.environ.get("DARK_OUT", kit.KIT)).resolve()
    part = "far" if "--far" in flags else "near"
    for name, where in (("dark_in", home), ("dark", ROOT / opt["--shell-from"]), *((("dark_glow", home),) if "--off" in flags else ())):
        if not (where / f"{name}.json").exists() or (name == "dark" and "--even" in flags and not OUTSIDE & set(words)):
            continue
        kit.KIT = where
        with bpy.data.libraries.load(str(where / f"{name}.blend")) as (source, into):
            into.collections = [c for c in source.collections if c == name]
        col = into.collections[0]
        sc.collection.children.link(col)
        for o in col.objects:
            # From indoors the outside is only walls and sills that hold back light: the coarse one does, and is a fifth of the work.
            o.hide_render = not o.name.split(".")[1].startswith("far" if name == "dark" and not OUTSIDE & set(words) else part)
            o.cycles.shadow_terminator_geometry_offset = 0  # as tools/light/cycles.py: thin sheets showed black cells the page never has
        info = json.loads((where / f"{name}.json").read_text())
        info["lamps"] = [q for q in info["lamps"] if q["kind"] != "window"]
        if "--off" in flags and name != "dark_glow":
            info["lamps"] = []
            for o in col.objects:
                for i, m in enumerate(o.data.materials):
                    if m.name.split(".")[0] == "lit":
                        o.data.materials[i] = kit.material("glaze")
        if "--even" not in flags:
            lights(info)
    if "--even" not in flags:
        lights(street())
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
    c.device, c.samples, c.use_denoising, c.max_bounces, c.sample_clamp_indirect = "CPU", int(opt["--samples"]), True, 4, 3
    if "--gpu" in flags:
        gpu()
    sc.render.resolution_x, sc.render.resolution_y = map(int, opt["--size"].split("x"))
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.exposure = 3.4 + math.log2(float(opt["--gain"]))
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
    out = home / "look" if "DARK_OUT" in os.environ else ROOT / "out/v5/dark/look"
    out.mkdir(parents=True, exist_ok=True)
    for word in words:
        v, _, f = VIEWS.get(word, word).partition("@")
        a, b = (Vector(tuple(map(float, q.split(",")))) for q in v.split(">"))
        cam.location = a
        cam.rotation_euler = (b - a).to_track_quat("-Z", "Y").to_euler()
        cam.data.angle, cam.data.clip_start = math.radians(float(f or 62)), 0.04
        if word == "plan":
            cam.data.clip_start = 19 - 2.6  # cut open under the ceiling
        if "--even" in flags:
            sun.location = a + Vector((0, 0, 0.2))
        name = word if word in VIEWS else "v" + "".join(ch if ch.isalnum() else "_" for ch in word)[:24]
        sc.render.filepath = str(out / f"{opt['--tag'] + '_' if opt['--tag'] else ''}{name}.png")
        bpy.ops.render.render(write_still=True)
        print("wrote", sc.render.filepath, flush=True)


main()
