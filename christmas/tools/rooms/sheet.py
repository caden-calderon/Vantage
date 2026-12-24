"""Contact sheet of the free models, to choose what is worth borrowing. usage: tools/blender-gpu.sh -b --factory-startup -P tools/rooms/sheet.py -- OUT.png NAME ..."""

import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/kit"))
from night import gpu

out, *names = sys.argv[sys.argv.index("--") + 1 :]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc, across = bpy.context.scene, math.ceil(math.sqrt(len(names) * 1.6))
for i, name in enumerate(names):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(next((ROOT / "out/assets/models" / name).glob("*.gltf"))))
    new = [o for o in bpy.data.objects if o not in before]
    bpy.context.view_layer.update()
    pts = [o.matrix_world @ Vector(c) for o in new if o.type == "MESH" for c in o.bound_box]
    lo, hi = Vector(map(min, zip(*pts))), Vector(map(max, zip(*pts)))
    k, mid = 0.8 / max(hi - lo), (lo + hi) / 2
    hub = bpy.data.objects.new("hub", None)
    sc.collection.objects.link(hub)
    for o in new:
        if o.parent is None:
            o.parent = hub
    hub.scale = (k,) * 3
    hub.rotation_euler = (0, 0, 0.5)
    hub.location = Vector((i % across, 0, -(i // across))) - hub.rotation_euler.to_matrix() @ mid * k
world = sc.world = bpy.data.worlds.new("w")
world.use_nodes = True
bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
bg.inputs[0].default_value, bg.inputs[1].default_value = (0.7, 0.75, 0.8, 1), 0.8
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy, sun.rotation_euler = 2.5, (0.9, 0.2, 0.5)
sc.collection.objects.link(sun)
rows = math.ceil(len(names) / across)
cam = bpy.data.objects.new("eye", bpy.data.cameras.new("eye"))
cam.data.type, cam.data.ortho_scale = "ORTHO", max(across, rows)
cam.location = ((across - 1) / 2, -10, 10 * math.tan(0.3) - (rows - 1) / 2)
cam.rotation_euler = (math.pi / 2 - 0.3, 0, 0)
sc.collection.objects.link(cam)
sc.camera = cam
sc.render.engine = "CYCLES"
gpu()
sc.cycles.samples, sc.cycles.use_denoising = 24, True
sc.render.resolution_x, sc.render.resolution_y = 170 * across, 170 * rows
sc.view_settings.view_transform = "Standard"
sc.render.filepath = out
bpy.ops.render.render(write_still=True)
print("SHEET", across, names)
