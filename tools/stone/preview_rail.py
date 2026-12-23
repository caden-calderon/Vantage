"""Clay renders for judging the railing against the photographs.
blender -b --factory-startup -P preview_rail.py -- OUT VIEW,VIEW [cells a bay] [seed] [bare] [size]
Or what was built, with nothing but its baked light: ... -- OUT VIEW,VIEW baked DIR [near|far] [size]"""
import hashlib
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).parent))
import rail  # noqa: E402
from rail import BAY, Sculpt  # noqa: E402

CACHE = Path(__file__).resolve().parents[2] / "out/rail/cache"


def sculpt(part: str, seed: int, cells: int, snowy: bool, span: tuple[float, float] | None) -> Sculpt:
    """Sculpted once for each state of rail.py."""
    key = hashlib.sha1(Path(rail.__file__).read_bytes() + repr((part, seed, cells, snowy, span)).encode()).hexdigest()[:16]
    CACHE.mkdir(parents=True, exist_ok=True)
    file = CACHE / f"{part}-{key}.npz"
    if not file.exists():
        s = rail.sculpt(part, seed, BAY / cells, snowy, 4, span=span)
        np.savez(file, pts=s.pts.astype(np.float32), quads=s.quads.astype(np.int32), snow=s.snow)
    return Sculpt(**np.load(file))

# Eye, target, lens, parts needed.
VIEWS = {
    "deck": ((1.55, 1.35, 0.35), (3.42, 0.55, 1.25), 32, "post,bay"),
    "photo": ((2.72, 1.62, -0.62), (3.42, 0.75, 1.25), 30, "post,bay,cornice"),      # as 57838451.jpg
    "over": ((3.30, 1.62, -0.45), (3.66, 0.70, 1.5), 30, "post,bay,cornice"),        # as 57838437.jpg
    "unit": ((1.45, 1.45, -0.55), (3.45, 0.45, 1.05), 28, "whole"),
    "join": ((2.75, 0.75, 1.75), (3.30, 0.12, 2.25), 40, "whole"),
    "unitlake": ((5.9, 1.25, 0.1), (3.6, 0.35, 1.15), 34, "whole"),
    "lake": ((6.0, 1.0, -0.2), (3.5, 0.42, 1.25), 38, "post,bay,cornice"),           # as c_full.jpg
    "vase": ((2.75, 1.00, 0.72), (3.42, 0.78, 1.19), 45, "bay"),
    "panel": ((2.75, 0.60, 0.42), (3.35, 0.36, 0.62), 34, "post,bay"),
    "post": ((2.60, 0.95, -0.45), (3.40, 0.72, 0.05), 38, "post,bay"),
    "ledge": ((4.75, 0.55, 0.45), (3.80, -0.08, 0.95), 34, "post,bay,cornice"),
    "snow": ((2.95, 1.30, 0.55), (3.42, 0.98, 0.95), 38, "bay"),
    "foot": ((2.65, 0.55, 0.30), (3.25, 0.12, 0.70), 38, "post,bay"),
    "far": ((0.6, 1.62, -1.6), (3.4, 0.5, 2.6), 34, "post,bay,cornice"),
}
SPAN = {"vase": (0.75, 1.65), "panel": (0.0, 1.2), "post": (-0.5, 0.6), "ledge": (0.2, 1.7), "snow": (0.4, 1.5), "foot": (0.0, 1.3)}


def link(name: str, s, at: float) -> None:
    me = bpy.data.meshes.get(name)
    if me is None:
        me = bpy.data.meshes.new(name)
        p, q = s.pts.astype(np.float32), s.quads.astype(np.int32)
        me.vertices.add(len(p))
        me.vertices.foreach_set("co", np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1).ravel())
        me.loops.add(q.size)
        me.loops.foreach_set("vertex_index", q.ravel())
        me.polygons.add(len(q))
        me.polygons.foreach_set("loop_start", np.arange(len(q), dtype=np.int32) * 4)
        me.update(calc_edges=True)
        me.shade_smooth()
        me.attributes.new("snow", "FLOAT", "POINT").data.foreach_set("value", s.snow.astype(np.float32))
        me.materials.append(bpy.data.materials["stone"])
    ob = bpy.data.objects.new(name, me)
    ob.location = (0, -at, 0)
    bpy.context.scene.collection.objects.link(ob)


def stone() -> None:
    mat = bpy.data.materials.new("stone")
    mat.use_nodes = True
    t = mat.node_tree
    b = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Roughness"].default_value = 0.85
    a = t.nodes.new("ShaderNodeAttribute")
    a.attribute_name = "snow"
    m = t.nodes.new("ShaderNodeMix")
    m.data_type = "RGBA"
    m.inputs[6].default_value, m.inputs[7].default_value = (0.42, 0.40, 0.37, 1), (0.86, 0.88, 0.92, 1)
    t.links.new(a.outputs["Fac"], m.inputs[0])
    t.links.new(m.outputs[2], b.inputs["Base Color"])


def baked(folder: Path, lod: str) -> None:
    """The built bays in a row, drawn as the page would: light from the texture, stone and snow told apart by it, back faces dropped."""
    for k in (1, 2):
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(folder / f"rail_{k}.glb"))
        new = [o for o in bpy.data.objects if o not in before]
        ob = next(o for o in new if f"_{lod}" in o.name)
        mat = bpy.data.materials.new(f"baked{k}")
        mat.use_nodes = True
        t = mat.node_tree
        t.nodes.clear()

        def node(kind: str, **values):
            n = t.nodes.new("ShaderNode" + kind)
            for key, v in values.items():
                setattr(n, key, v)
            return n

        def maths(op: str, a, b):
            n = node("Math", operation=op)
            for i, v in enumerate((a, b)):
                if isinstance(v, (int, float)):
                    n.inputs[i].default_value = v
                else:
                    t.links.new(v, n.inputs[i])
            return n.outputs[0]
        parts = node("SeparateColor")
        if lod == "near":
            tex = node("TexImage", image=bpy.data.images.load(str(folder / f"rail_{k}.png")))
            tex.image.colorspace_settings.name = "Non-Color"
            t.links.new(tex.outputs["Color"], parts.inputs[0])
        else:
            t.links.new(node("Attribute", attribute_name="_LIGHT").outputs["Color"], parts.inputs[0])
        lamp, air = (maths("MULTIPLY", maths("MULTIPLY", parts.outputs[i], parts.outputs[i]), m) for i, m in ((0, 4.0), (1, 1.6)))
        light = maths("ADD", maths("MULTIPLY", lamp, 0.55), maths("MULTIPLY", air, 0.8))
        matter = maths("ADD", 0.42, maths("MULTIPLY", parts.outputs[2], 0.46))
        e, warm = node("Emission"), node("CombineColor")
        shade = maths("MULTIPLY", light, matter)
        for i, c in enumerate((1.0, 0.66, 0.30)):
            t.links.new(maths("MULTIPLY", shade, c), warm.inputs[i])
        t.links.new(warm.outputs[0], e.inputs["Color"])
        mix = node("MixShader")
        t.links.new(node("NewGeometry").outputs["Backfacing"], mix.inputs[0])
        t.links.new(e.outputs[0], mix.inputs[1])
        t.links.new(node("BsdfTransparent").outputs[0], mix.inputs[2])
        t.links.new(mix.outputs[0], node("OutputMaterial").inputs["Surface"])
        ob.data.materials.clear()
        ob.data.materials.append(mat)
        for i in range(k - 3, 12, 2):
            o = bpy.data.objects.new("bay", ob.data)
            o.rotation_mode = "QUATERNION"
            o.matrix_world = ob.matrix_world
            o.location = (0, -i * BAY, 0)
            bpy.context.scene.collection.objects.link(o)
        for o in new:
            bpy.data.objects.remove(o)


def stage(size: int) -> tuple:
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    w = bpy.data.worlds.new("w")
    w.use_nodes = True
    bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs[0].default_value, bg.inputs[1].default_value = (0.55, 0.62, 0.7, 1), 0.45
    sc.world = w
    sun = bpy.data.objects.new("s", bpy.data.lights.new("s", "SUN"))
    sun.data.energy, sun.data.angle = 2.2, 0.08
    cam = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
    cam.data.clip_start = 0.02
    for o in (sun, cam):
        sc.collection.objects.link(o)
    sc.camera = cam
    sc.render.engine = "CYCLES"
    sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.max_bounces = 10, True, 2
    sc.view_settings.view_transform = "Standard"
    sc.render.resolution_x, sc.render.resolution_y = size, size * 3 // 4
    sc.render.use_persistent_data = True
    sc.render.threads_mode, sc.render.threads = "FIXED", 5
    return sc, cam, sun


def shots(sc, cam, sun, out: str, views: list[str]) -> None:
    for v in views:
        eye, to, lens, _ = VIEWS[v]
        e, d = (Vector((p[0], -p[2], p[1])) for p in (eye, to))
        cam.location, cam.data.lens = e, lens
        d = d - e
        cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        sun.rotation_euler = Vector((-0.55 if eye[0] > 3.6 else 0.55, -0.75, -0.7)).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = f"{out}.{v}.png"
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    a = sys.argv[sys.argv.index("--") + 1:]
    out, views = a[0], a[1].split(",")
    if len(a) > 2 and a[2] == "baked":
        sc, cam, sun = stage(int(a[5]) if len(a) > 5 else 640)
        baked(Path(a[3]).resolve(), a[4] if len(a) > 4 else "near")
        shots(sc, cam, sun, out, views)
        sys.exit()
    cells, seed = int(a[2]) if len(a) > 2 else 476, int(a[3]) if len(a) > 3 else 1
    bare, size = len(a) > 4 and a[4] == "bare", int(a[5]) if len(a) > 5 else 480
    sc, cam, sun = stage(size)
    stone()
    span = SPAN.get(views[0]) if len(views) == 1 else None
    for part in ("post", "bay", "cornice", "whole"):
        if any(part in VIEWS[v][3] for v in views):
            for k in (0, 1) if span is None or part == "post" else (0,):
                t = time.time()
                s = sculpt(part, seed + k, cells, not bare, span)
                print(f"{part} {seed + k}: {time.time() - t:.1f}s, {len(s.pts)} vertices, {len(s.quads)} quads, {s.pts.min(0).round(3)} to {s.pts.max(0).round(3)}")
                for i in ((k,) if span and part != "post" else range(k, 4, 2) if part == "post" else range(k - 2, 3, 2)):
                    link(f"{part}{k}", s, i * BAY)
    shots(sc, cam, sun, out, views)
