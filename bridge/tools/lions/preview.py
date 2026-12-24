"""Clay renders for judging a sculpt. blender -b --factory-startup -P preview.py -- NAME OUT.png [H] [view,view]"""
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).parent))
from clay import Clay, mesh  # noqa: E402
from lion import POSES, dusting, lion, seat, weather  # noqa: E402

VIEWS = {"front": (0, 0.75, 3.6, 0.46), "q": (-2.1, 0.95, 2.9, 0.46), "side": (3.6, 0.8, 0.2, 0.46), "back": (-1.8, 1.2, -3.1, 0.46), "face": (-0.9, 0.95, 1.55, 0.88), "facef": (0.05, 0.9, 1.75, 0.88), "nape": (1.1, 1.1, -1.4, 0.85)}


def show(pts: np.ndarray, faces: np.ndarray, out: str, views: list[str], size: int = 480) -> None:
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    me = bpy.data.meshes.new("m")
    me.from_pydata(np.stack([pts[:, 0], -pts[:, 2], pts[:, 1]], 1), [], faces)
    me.shade_smooth()
    ob = bpy.data.objects.new("m", me)
    sc.collection.objects.link(ob)
    mat = bpy.data.materials.new("clay")
    mat.use_nodes = True
    b = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (0.55, 0.53, 0.5, 1)
    b.inputs["Roughness"].default_value = 0.85
    me.materials.append(mat)
    w = bpy.data.worlds.new("w")
    w.use_nodes = True
    bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs[0].default_value = (0.55, 0.62, 0.7, 1)
    bg.inputs[1].default_value = 0.35
    sc.world = w
    sun = bpy.data.objects.new("s", bpy.data.lights.new("s", "SUN"))
    sun.data.energy, sun.data.angle = 2.0, 0.12
    sc.collection.objects.link(sun)
    cam = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
    cam.data.lens = 78
    sc.collection.objects.link(cam)
    sc.camera = cam
    sc.render.engine = "CYCLES"
    sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.max_bounces = 10, True, 2
    sc.view_settings.view_transform = "Standard"
    sc.render.resolution_x = sc.render.resolution_y = size
    sc.render.use_persistent_data = True
    for v in views:
        x, y, z, ty = VIEWS[v]
        cam.location = (x, -z, y)
        cam.rotation_euler = (Vector((0, 0, ty)) - cam.location).to_track_quat("-Z", "Y").to_euler()
        d = Vector((0, 0, ty)) - cam.location
        side = d.cross(Vector((0, 0, 1))).normalized()
        sun.rotation_euler = (d.normalized() + side * 0.9 + Vector((0, 0, -0.9))).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = f"{out}.{v}.png"
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    a = sys.argv[sys.argv.index("--") + 1:]
    t = time.time()
    c = Clay((-0.54, -0.6, -0.54), (0.54, 1.34, 0.58), float(a[2]) if len(a) > 2 else 0.007)
    seat(c)
    lion(c, POSES[a[0]])
    weather(c, 5)
    t1 = time.time()
    if len(a) > 4:
        c.f = np.minimum(c.f, dusting(c, 1))
    p, f = mesh(c.f, c.lo, c.h)
    print(f"sculpt {t1 - t:.1f}s mesh {time.time() - t1:.1f}s {len(f)} quads")
    show(p, f, a[1], a[3].split(",") if len(a) > 3 else ["front", "q", "side", "back"])
    print(f"total {time.time() - t:.1f}s")
