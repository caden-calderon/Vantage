"""A middle level of detail for baked stone: fewer triangles, the same texture, and its light on the vertices
too, for where a pixel covers so much of the texture that it would mix in unrelated patches. The close version gets the
same, as the average light round each point: the page measures the carving against it. Rerun after a bake.

    tools/blender-gpu.sh -b --factory-startup -P tools/mid.py -- [TRIANGLES] FILE.glb ...     # writes FILE_mid.glb beside each: _near and _mid
"""
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "lions"))
from bake import tint  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
want = int(args.pop(0)) if args[0].isdigit() else 3600
for path in map(Path, args):
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.import_scene.gltf(filepath=str(path))
    ob = next(o for o in bpy.data.objects if o.name.startswith(f"{path.stem}_near"))
    for o in list(bpy.data.objects):
        if o is not ob:
            bpy.data.objects.remove(o)
    whole = ob.copy()
    whole.data = ob.data.copy()
    ob.name = "work"
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    if ob.data.has_custom_normals:
        bpy.ops.mesh.customdata_custom_splitnormals_clear()
    # The file splits corners along texture seams; joined again, the surface thins out without tearing.
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=1e-5)
    bpy.ops.object.mode_set(mode="OBJECT")
    before = len(ob.data.polygons)
    m = ob.modifiers.new("d", "DECIMATE")
    m.ratio = want / before
    bpy.ops.object.modifier_apply(modifier="d")
    ob.data.shade_smooth()
    ob.data.set_sharp_from_angle(angle=0.9)
    ob.name = f"{path.stem}_mid"
    ob.data.materials.clear()
    img = bpy.data.images.load(str(path.with_suffix(".png")))
    img.colorspace_settings.name = "Non-Color"
    px = np.empty(img.size[0] * img.size[1] * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(img.size[1], img.size[0], 4)[..., :3]
    tint(ob, whole, px, count=60000, around=16)
    near = whole.copy()
    near.data = whole.data.copy()
    near.name = f"{path.stem}_near"
    near.data.materials.clear()
    tint(near, whole, px, count=60000, around=40)
    bpy.context.scene.collection.objects.link(near)
    near.select_set(True)
    bpy.data.images.remove(img)
    bpy.ops.export_scene.gltf(filepath=str(path.with_name(f"{path.stem}_mid.glb")), export_format="GLB", use_selection=True, export_apply=True, export_yup=True, export_materials="NONE", export_animations=False, export_attributes=True)
    print(f"{path.stem}: {before} to {len(ob.data.polygons)} triangles")
