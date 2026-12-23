"""Sculpt, light and export one lion on its seat. blender -b --factory-startup -P build.py -- NAME [CELL] [SIZE] [SAMPLES] [OUT_DIR]"""
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "stone")]
import bake as b  # noqa: E402
import rail  # noqa: E402
from clay import Clay, blur, mesh, rotation  # noqa: E402
from lion import POSES, dusting, lion, seat, weather  # noqa: E402

WIDTH, TOP = 0.36, 1.225        # the seat's width and the height of its top, metres
NEAR, FAR = 14000, 1500

a = sys.argv[sys.argv.index("--") + 1:]
name, cell, size, samples = a[0], float(a[1]) if len(a) > 1 else 0.0045, int(a[2]) if len(a) > 2 else 1024, int(a[3]) if len(a) > 3 else 192
out = Path(a[4]) if len(a) > 4 else Path(__file__).parents[2] / "public" / "lions"
out.mkdir(parents=True, exist_ok=True)
t0 = time.time()
sources = max(int(Path(m).stat().st_mtime) for m in (sys.modules["clay"].__file__, sys.modules["lion"].__file__))
kept = Path(__file__).parents[2] / "out" / "cache" / f"{name}-{cell}-{sources}.npz"
pose = POSES[name]
if kept.exists():
    was = np.load(kept)
    pts, quads, flag, rough = was["pts"], was["quads"], was["flag"], (was["far_pts"], was["far_quads"])
else:
    c = Clay((-0.54, -0.6, -0.54), (0.54, 1.36, 0.58), cell)
    seat(c)
    lion(c, pose)
    weather(c, pose.seed)
    stone = c.f
    snow = dusting(c, pose.seed)
    # A light blur closes the one-cell pinholes that would otherwise eat the light mesh's triangles.
    c.f = blur(np.minimum(stone, snow), 2)
    pts, quads = mesh(c.f, c.lo, c.h)
    rough = mesh(blur(c.f, 5)[::3, ::3, ::3], c.lo, c.h * 3)
    i = np.clip(np.round((pts - c.lo) / c.h).astype(int), 0, np.array(c.shape) - 1)
    flag = np.clip((stone[tuple(i.T)] - snow[tuple(i.T)]) / (3 * cell) + 0.35, 0, 1)
    kept.parent.mkdir(parents=True, exist_ok=True)
    np.savez(kept, pts=pts.astype(np.float32), quads=quads, flag=flag.astype(np.float32), far_pts=rough[0], far_quads=rough[1])
print(f"{name}: sculpt {time.time() - t0:.1f}s, {len(quads)} quads", flush=True)

# The lion faces the deck: its +z turns to -x.
place = lambda p: (p @ rotation(yaw=-90).T) * WIDTH + np.array([b.RAIL_X, TOP, 0])
pts = place(pts)
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
matt = b.matt()
high = b.add_mesh("high", pts, quads, flag)
high.data.materials.append(matt)
low = b.reduce(high, NEAR, f"{name}_near")
b.unwrap(low, size)
rough = b.add_mesh("rough", place(rough[0]), rough[1])
far = b.reduce(rough, FAR, f"{name}_far")
bpy.data.objects.remove(rough)
far.hide_render = True
b.surroundings(matt, rail=False)
# The real railing, so the lamps reach the lion only through the openings they really shine through.
cache = Path(__file__).parents[2] / "out" / "cache" / f"bay-{int(Path(rail.__file__).stat().st_mtime)}.npz"
if not cache.exists():
    bay = rail.sculpt("whole", 1, rail.BAY / 280, jobs=3)
    cache.parent.mkdir(parents=True, exist_ok=True)
    part = cache.with_name(f"{name}.part.npz")
    np.savez(part, pts=bay.pts, quads=bay.quads, snow=bay.snow)
    part.replace(cache)
bay = np.load(cache)
around = b.add_mesh("bay", bay["pts"], bay["quads"], bay["snow"])
around.data.materials.append(matt)
for i in range(-3, 3):
    o = around if i == 0 else bpy.data.objects.new("bay", around.data)
    if i:
        bpy.context.scene.collection.objects.link(o)
    o.location = (0, -i * rail.BAY, 0)
t1 = time.time()
px = b.bake(high, low, size, (b.RAIL_X, TOP + 0.2, 0), out / f"{name}.png", samples, 0.012)
b.tint(far, low, px)
for o in (low, far):
    o.data.transform(Matrix.Translation((-b.RAIL_X, 0, 0)))          # instances are placed by post
b.export([low, far], out / f"{name}.glb")
print(f"{name}: bake {time.time() - t1:.1f}s, near {len(low.data.polygons)} far {len(far.data.polygons)}, total {time.time() - t0:.1f}s")
