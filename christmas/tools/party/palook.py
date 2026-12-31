"""Stands somewhere in the house and looks, by its own lamps. On the processor, so several may run at once (tools/party/palook.sh splits the views).
usage: tools/blender.sh -b --factory-startup -P tools/party/palook.py -- VIEW ... [--size 640x360] [--samples 24] [--even] [--shell-from DIR] [--tag WORD] [--gpu]
VIEW: a name from VIEWS or x,y,z>x,y,z@FOV in kit axes (floor at 0.35, eyes at 1.95). By its own lamps alone; --night: all the lights of the neighbourhood shine in as well, as plan.json has them (slow). --even: plain light everywhere, for shapes and colours. Writes out/v5/party/look/TAG_VIEW.png, or under $PARTY_OUT/look, reading what was built there."""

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
    "porch": "0.3,-2.6,1.95>-0.2,2.5,1.5@62", "in": "0.0,0.4,1.95>-0.7,7.6,1.35@78", "hall": "-0.3,2.9,1.95>-0.8,9.0,1.3@66", "hall2": "-0.8,7.0,1.95>0.1,0,1.4@70", "welcome": "0.2,1.2,1.95>-1.4,0.7,1.2@72", "years": "0.4,3.6,1.95>-1.4,4.2,1.8@70", "years2": "-0.9,3.6,1.95>0.95,4.1,1.8@70",
    "living": "1.15,2.3,1.95>5.6,1.9,1.1@84", "living2": "6.3,3.9,1.95>2.2,1.4,1.0@84", "fire": "3.6,1.0,1.95>3.6,4.2,1.2@86", "tree": "4.6,1.2,1.95>1.9,3.7,1.2@80", "stereo": "2.7,1.9,1.95>1.05,0.9,1.0@72", "sofa": "3.6,2.0,1.95>6.5,1.6,0.9@80", "shoes": "3.0,1.2,1.95>3.9,2.2,0.35@60", "gifts": "3.1,2.4,1.95>2.2,3.4,0.6@74",
    "seats": "0.6,6.1,1.95>5.2,5.7,1.1@72", "seats2": "1.7,7.3,1.95>4.7,5.2,0.9@80", "camera": "3.4,7.2,1.95>1.7,5.7,1.4@72", "instant": "1.7,6.7,1.95>1.4,7.5,1.0@62", "behind": "5.8,4.2,1.95>5.8,7.6,1.3@80", "canvas": "2.6,6.0,1.95>5.26,5.6,1.7@62", "corner": "4.4,7.35,1.95>5.8,7.0,1.2@70",
    "kitchen": "-1.75,2.0,1.95>-5.6,1.6,1.1@84", "kitchen2": "-6.2,3.4,1.95>-2.4,1.0,1.1@84", "table": "-3.0,2.6,1.95>-4.5,1.3,1.0@72", "slot": "-4.4,2.9,1.95>-4.6,7.0,1.3@80", "stove": "-3.0,5.0,1.95>-5.6,7.0,1.2@84", "stove2": "-4.6,6.6,1.95>-1.8,5.2,1.3@84", "phone": "-3.6,3.6,1.95>-2.55,3.7,1.5@60",
    "garage": "-6.9,3.2,1.8>-9.4,0.6,1.0@84", "garage2": "-9.6,6.9,1.67>-7.4,1.0,1.2@80", "drums": "-7.6,3.2,1.67>-8.6,0.6,0.9@78", "ice": "-7.6,4.2,1.67>-9.9,4.0,0.9@80", "cards": "-7.1,5.0,1.67>-8.5,6.6,0.7@76", "door": "-9.6,1.2,1.67>-6.8,3.6,1.1@80",
    "wing": "6.75,3.9,1.95>9.2,4.0,1.4@76", "coats": "6.95,3.1,1.95>8.6,1.4,0.8@84", "coats2": "6.95,0.5,1.95>8.8,2.6,0.9@84", "bath": "7.1,4.85,1.95>8.2,7.4,0.9@84", "bath2": "7.6,7.2,1.95>8.6,4.8,1.1@84",
    "street": "2.2,-7.0,1.7>1.2,0,1.6@62", "street2": "-3.2,-4.4,1.7>-4.6,1.5,1.4@50", "street3": "3.4,-4.6,1.7>3.9,2,1.2@50", "front": "-0.4,-15.0,1.7>-0.4,0,2.0@70", "behind_house": "-1.0,17,2.2>-0.6,7.8,1.7@66", "yard": "1.2,11.5,1.7>3.0,7.6,1.3@60", "fire_from_door": "-0.8,7.2,1.95>-1.6,13.4,0.6@62", "circle": "-0.7,10.6,1.7>-1.65,13.6,0.4@72", "circle2": "1.2,12.2,1.7>-2.0,13.6,0.4@72", "back_in": "-1.2,11.5,1.1>3.2,7.6,1.4@56", "yours": "-1.0,10.6,1.7>-1.2,11.7,0.4@50", "plan": "-0.4,3.9,19>-0.4,3.91,0@60",
}
OUTSIDE = {"porch", "street", "street2", "street3", "front", "behind_house", "yard", "back_in"}


def street() -> dict:
    """Every light of the neighbourhood as this house has it: bulbs and lamps of all that is placed in plan/plan.json, those of one colour that stand close together gathered into one, and of these the few hundred that matter here. Worked out once and kept beside the pictures."""
    kept = Path(os.environ.get("PARTY_OUT", ROOT / "out/v5/party")) / "street.json"
    if kept.exists():  # work it out anew by deleting it
        return json.loads(kept.read_text())
    plan, ground = json.loads((ROOT / "plan/plan.json").read_text()), np.load(ROOT / "plan/ground.npy")
    lots = {o["name"]: o for o in plan["lots"]}
    me, per = lots["party"], ground.shape[1] / plan["tile"][0]
    w, d = plan["tile"]
    c, s = math.cos(me["yaw"]), math.sin(me["yaw"])
    many: dict[tuple, list] = {}
    for name, o in [*((n, o) for n, o in lots.items() if n != "party"), *((t["asset"], t) for t in plan["things"])]:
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


def clear_glass() -> bpy.types.Material:
    if "clear" in bpy.data.materials:
        return bpy.data.materials["clear"]
    m = bpy.data.materials.new("clear")
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    n, link = t.nodes.new, t.links.new
    out, gap, shine, mix, facing = n("ShaderNodeOutputMaterial"), n("ShaderNodeBsdfTransparent"), n("ShaderNodeBsdfGlossy"), n("ShaderNodeMixShader"), n("ShaderNodeFresnel")
    shine.inputs["Roughness"].default_value = 0.03
    facing.inputs["IOR"].default_value = 1.45
    path, no = n("ShaderNodeLightPath"), n("ShaderNodeMath")
    no.operation = "MULTIPLY"
    link(facing.outputs[0], no.inputs[0])
    link(path.outputs["Is Camera Ray"], no.inputs[1])
    for a, b in ((no.outputs[0], mix.inputs[0]), (gap.outputs[0], mix.inputs[1]), (shine.outputs[0], mix.inputs[2]), (mix.outputs[0], out.inputs[0])):
        link(a, b)
    return m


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
    opt = {"--size": "560x315", "--samples": "16", "--shell-from": "out/v5/party/shell", "--tag": "", "--gain": "1.0"}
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
    sc, home = bpy.context.scene, Path(os.environ.get("PARTY_OUT", kit.KIT)).resolve()
    part = "far" if "--far" in flags else "near"
    for name, where in (("party_in", home), ("party", ROOT / opt["--shell-from"]), *((("party_glow", home),) if "--off" in flags else ())):
        if not (where / f"{name}.json").exists() or (name == "party" and "--even" in flags and not OUTSIDE & set(words)):
            continue
        kit.KIT = where
        with bpy.data.libraries.load(str(where / f"{name}.blend")) as (source, into):
            into.collections = [c for c in source.collections if c == name]
        col = into.collections[0]
        sc.collection.children.link(col)
        for o in col.objects:
            # From indoors the outside is only walls and sills that hold back light: the coarse one does, and is a fifth of the work.
            kind = o.name.split(".")[1]
            o.hide_render = not kind.startswith("far" if name == "party" and not OUTSIDE & set(words) else part) and not kind.startswith("pane")
            if kind.startswith("pane"):  # as the page has clear glass: nothing but what it throws back, more of it seen at a slant
                o.data.materials.clear()
                o.data.materials.append(clear_glass())
            o.cycles.shadow_terminator_geometry_offset = 0  # as tools/light/cycles.py: thin sheets showed black cells the page never has
        info = json.loads((where / f"{name}.json").read_text())
        info["lamps"] = [q for q in info["lamps"] if q["kind"] != "window"]
        if "--off" in flags and name != "party_glow":
            info["lamps"] = []
            for o in col.objects:
                for i, m in enumerate(o.data.materials):
                    if m.name.split(".")[0] == "lit":
                        o.data.materials[i] = kit.material("glaze")
        night = "--night" in flags or bool(OUTSIDE & set(words))
        if "--even" not in flags and (name == "party_in" or night):
            lights(info)
    if "--even" not in flags and "--night" in flags:
        lights(street())
    if "--yard" in flags:  # what stands behind the house, tools/backs/party.json, from out/v5/party/yard
        kit.KIT = ROOT / "out/v5/party/yard"
        for _, name, x, z, yaw, *_more in json.loads((ROOT / "tools/backs/party.json").read_text())["things"]:
            if not (kit.KIT / f"{name}.blend").exists():
                continue
            with bpy.data.libraries.load(str(kit.KIT / f"{name}.blend")) as (source, into):
                into.collections = [c for c in source.collections if c == name]
            place = bpy.data.objects.new(f"at {name}", None)
            sc.collection.objects.link(place)
            place.location, place.rotation_euler = (x, -z, 0), (0, 0, yaw)
            for o in into.collections[0].objects:
                if o.name.split(".")[1].startswith("near"):
                    sc.collection.objects.link(o)
                    o.parent = place
                    o.cycles.shadow_terminator_geometry_offset = 0
            info, k, w = json.loads((kit.KIT / f"{name}.json").read_text()), math.cos(yaw), math.sin(yaw)
            for q in [*info["bulbs"], *info["lamps"]]:
                a_, b_, c_ = q["at"]
                q["at"] = [x + a_ * k - b_ * w, -z + a_ * w + b_ * k, c_]
                if "dir" in q:
                    d_, e_, f_ = q["dir"]
                    q["dir"] = [d_ * k - e_ * w, d_ * w + e_ * k, f_]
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
    c.device, c.samples, c.use_denoising, c.max_bounces, c.sample_clamp_indirect = "CPU", int(opt["--samples"]), True, 3, 3
    if "--gpu" in flags:
        gpu()
    sc.render.resolution_x, sc.render.resolution_y = map(int, opt["--size"].split("x"))
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.exposure = 1.5 + math.log2(float(opt["--gain"]))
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
    out = home / "look" if "PARTY_OUT" in os.environ else ROOT / "out/v5/party/look"
    out.mkdir(parents=True, exist_ok=True)
    for word in words:
        v, _, f = VIEWS.get(word, word).partition("@")
        a, b = (Vector(tuple(map(float, q.split(",")))) for q in v.split(">"))
        cam.location = a
        cam.rotation_euler = (b - a).to_track_quat("-Z", "Y").to_euler()
        cam.data.angle, cam.data.clip_start = math.radians(float(f or 62)), 0.04
        if word == "plan":
            cam.data.clip_start = 19 - 2.65  # cut open under the ceiling
        if "--even" in flags:
            sun.location = a + Vector((0, 0, 0.2))
        name = word if word in VIEWS else "v" + "".join(ch if ch.isalnum() else "_" for ch in word)[:24]
        sc.render.filepath = str(out / f"{opt['--tag'] + '_' if opt['--tag'] else ''}{name}.png")
        bpy.ops.render.render(write_still=True)
        print("wrote", sc.render.filepath, flush=True)


main()
