"""The Blender side: a piece of the placed neighborhood as Cycles sees it, to bake what comes by way of other surfaces and to check our own light against.

    tools/blender-gpu.sh -b --factory-startup -P tools/light/cycles.py -- JOB.json

A job is written by house.py or look.py: {"middle": [x, z], "reach": metres, "ground": .npz with pos and index, "things": [{asset, part, x, y, z, yaw, scale, bake?}],
"lights": .npy of [x, y, z, r, g, b, size, group], "bake": [{object, group, size, samples, out}] or "views": [{from, to, fov, size, samples, out}]}.
Groups: 0 electric, 1 the second picture: blue is the sky, red sodium, green television, each in the channel whose reflectance suits it. Positions are the page's, results our units (world.py).
Lit things neither give light here nor stand in its way: the lamps inside them do that. Snow is plain matt white, and nothing shines: the page adds that itself.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "kit"), str(HERE)]
import kit  # noqa: E402
import night  # noqa: E402

NIGHT = night.LIGHT / math.pi
SKY = (0.13 * 0.028, 0.24 * 0.028, 0.62 * 0.028)


def spot(p: list[float]) -> Vector:
    """The page's axes to Blender's."""
    return Vector((p[0], -p[2], p[1]))


def tame() -> None:
    """The kit's materials with what the light pictures leave out taken off them."""
    for m in bpy.data.materials:
        if not m.use_nodes:
            continue
        t = m.node_tree
        name = m.name.split(".")[0]
        kind = kit.PALETTE[name].kind if name in kit.PALETTE else "matt"
        out = next((n for n in t.nodes if n.type == "OUTPUT_MATERIAL"), None)
        if kind in ("lit", "screen"):
            path, clear, mix, white = (t.nodes.new(k) for k in ("ShaderNodeLightPath", "ShaderNodeBsdfTransparent", "ShaderNodeMixShader", "ShaderNodeBsdfDiffuse"))
            glow = out.inputs["Surface"].links[0].from_node
            t.links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
            t.links.new(clear.outputs[0], mix.inputs[1])
            t.links.new((white if BAKING else glow).outputs[0], mix.inputs[2])
            t.links.new(mix.outputs[0], out.inputs["Surface"])
            continue
        for b in [n for n in t.nodes if n.type == "BSDF_PRINCIPLED"]:
            b.inputs["Specular IOR Level"].default_value = 0
            b.inputs["Metallic"].default_value = 0
            b.inputs["Subsurface Weight"].default_value = 0
            for link in [*b.inputs["Roughness"].links, *(b.inputs["Normal"].links if BAKING or FLAT else [])]:
                t.links.remove(link)
            b.inputs["Roughness"].default_value = 1


def stage(job: dict) -> dict[str, bpy.types.Object]:
    kit.fresh()
    sc = bpy.context.scene
    made, sources = {}, {}
    for k, t in enumerate(job["things"]):
        key = t["asset"]
        if key not in sources:
            sources[key] = {o.name.split(".")[1]: o for o in kit.load(key).objects}
        src = sources[key].get(t["part"], sources[key]["near"])
        o = src.copy()
        if t.get("bake"):
            o.data = src.data.copy()
            made[t["bake"]] = o
        o.name = f"thing{k}"
        o.matrix_world = Matrix.LocRotScale(spot([t["x"], t["y"], t["z"]]), Matrix.Rotation(t["yaw"], 3, "Z"), Vector((t["scale"],) * 3))
        o.cycles.shadow_terminator_geometry_offset = 0
        sc.collection.objects.link(o)
    g = np.load(job["ground"])
    me = bpy.data.meshes.new("land")
    p = g["pos"]
    me.from_pydata(np.stack([p[:, 0], -p[:, 2], p[:, 1]], -1), [], g["index"].tolist())
    me.shade_smooth()
    m = bpy.data.materials.new("land")
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1)
    me.materials.append(m)
    land = bpy.data.objects.new("land", me)
    land.cycles.shadow_terminator_geometry_offset = 0
    sc.collection.objects.link(land)
    tame()
    return made


def shine(rows: np.ndarray, group: int) -> list[bpy.types.Object]:
    """Lights of one group. Street lamps, marked by a group with .5 on it, shine down only."""
    made = []
    for i, r in enumerate(rows):
        if int(r[7]) != group or max(r[3:6]) <= 0:
            continue
        cone, y = r[7] % 1 > 0.2, float(max(r[3:6]))
        d = bpy.data.lights.new(f"light{i}", "SPOT" if cone else "POINT")
        d.color, d.energy, d.shadow_soft_size = [float(c) / y for c in r[3:6]], night.LIGHT * y, float(r[6])
        if cone:
            d.spot_size, d.spot_blend = math.radians(170), 0.35
        o = bpy.data.objects.new(d.name, d)
        o.location = spot(r[:3])
        bpy.context.scene.collection.objects.link(o)
        made.append(o)
    return made


def heaven(rgb: tuple[float, ...]) -> None:
    w = bpy.data.worlds.new("heaven")
    w.use_nodes = True
    next(n for n in w.node_tree.nodes if n.type == "BACKGROUND").inputs[0].default_value = (*rgb, 1)
    bpy.context.scene.world = w


def pixels(img: bpy.types.Image) -> np.ndarray:
    px = np.empty(img.size[0] * img.size[1] * 4, np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(img.size[1], img.size[0], 4)


def bake(job: dict, made: dict[str, bpy.types.Object], rows: np.ndarray) -> None:
    sc, c = bpy.context.scene, bpy.context.scene.cycles
    c.max_bounces = c.diffuse_bounces = 6
    c.transmission_bounces = c.transparent_max_bounces = 4
    c.use_adaptive_sampling = False
    for b in job["bake"]:
        t0 = time.time()
        ob = made[b["object"]]
        for k, o in made.items():
            o.hide_render = k != b["object"]
        lamps = shine(rows, b["group"])
        # The sky counts how much of it is open, so it is 1 all over: that is one unit of its own.
        heaven((0, 0, NIGHT) if b["group"] else (0, 0, 0))
        c.samples, c.sample_clamp_indirect = b["samples"], 0 if b["group"] else 12
        img = bpy.data.images.new("bake", b["size"], b["size"], float_buffer=True)
        img.colorspace_settings.name = "Non-Color"
        for m in ob.data.materials:
            n = m.node_tree.nodes.new("ShaderNodeTexImage")
            n.image = img
            m.node_tree.nodes.active = n
        ob.data.uv_layers.active = ob.data.uv_layers["light"]
        ob.data.uv_layers["light"].active_render = True
        bpy.ops.object.select_all(action="DESELECT")
        ob.select_set(True)
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.bake(type="DIFFUSE", pass_filter={"INDIRECT"}, margin=6, margin_type="EXTEND")
        np.save(b["out"], pixels(img)[..., :3] / NIGHT)
        for o in lamps:
            bpy.data.objects.remove(o)
        print(f"baked {b['object']} group {b['group']} at {b['size']}: {time.time() - t0:.1f} s", flush=True)


def views(job: dict, rows: np.ndarray) -> None:
    sc, c = bpy.context.scene, bpy.context.scene.cycles
    shine(rows, 0), shine(rows, 1)
    heaven(SKY)
    c.max_bounces, c.use_denoising, c.sample_clamp_indirect = 6, True, 10
    c.denoiser = "OPENIMAGEDENOISE"
    cam = bpy.data.objects.new("eye", bpy.data.cameras.new("eye"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    sc.render.image_settings.file_format, sc.render.image_settings.color_depth = "OPEN_EXR", "32"
    for v in job["views"]:
        t0 = time.time()
        c.samples = v["samples"]
        sc.render.resolution_x, sc.render.resolution_y = v["size"]
        a, b = spot(v["from"]), spot(v["to"])
        cam.location, cam.rotation_euler = a, (b - a).to_track_quat("-Z", "Y").to_euler()
        cam.data.angle, cam.data.clip_start = math.radians(v["fov"]), 0.02
        sc.render.filepath = v["out"] + ".exr"
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(sc.render.filepath)
        img.colorspace_settings.name = "Non-Color"
        np.save(v["out"], pixels(img)[::-1, :, :3])
        Path(sc.render.filepath).unlink()
        print(f"view {v['out']}: {time.time() - t0:.1f} s", flush=True)


job = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
BAKING, FLAT = "bake" in job, job.get("flat", False)
t0 = time.time()
made = stage(job)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
night.gpu()
print(f"stage: {time.time() - t0:.1f} s, on {bpy.context.preferences.addons['cycles'].preferences.compute_device_type}", flush=True)
lights = np.load(job["lights"])
if BAKING:
    bake(job, made, lights)
else:
    views(job, lights)
