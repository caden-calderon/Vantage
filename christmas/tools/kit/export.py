"""Takes finished assets out of Blender as plain arrays, for tools/pack.py and the light.

usage: tools/blender.sh -b --factory-startup -P tools/kit/export.py -- [NAME ...]     (all that are newer than their arrays, without names)
Writes out/kit/NAME.npz: for each part (near, far, speck, pane) PART_pos, _nrm, _tile, _light, _tint (bytes, as painted), _mat (palette numbers), _index (triangles), and _corner:
which corner of the mesh in the .blend each vertex came from, so that light worked out on corners finds its way, and _loops, how many corners it had. Blender axes.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit
from kit import NUMBER, fresh, load

KIT = kit.KIT = Path(os.environ.get("KIT") or kit.KIT).resolve()
"""KIT=folder takes out what somebody built into a folder of their own."""


def arrays(ob: bpy.types.Object) -> dict[str, np.ndarray]:
    me = ob.data
    n = len(me.loops)
    me.calc_loop_triangles()
    tri = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("loops", tri)
    vert, co, nrm = np.empty(n, np.int32), np.empty(len(me.vertices) * 3, np.float32), np.empty(n * 3, np.float32)
    me.loops.foreach_get("vertex_index", vert)
    me.vertices.foreach_get("co", co)
    me.corner_normals.foreach_get("vector", nrm)
    face_mat, start = np.empty(len(me.polygons), np.int32), np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("material_index", face_mat)
    me.polygons.foreach_get("loop_start", start)
    face = np.searchsorted(start, np.arange(n), side="right") - 1
    slots = np.array([NUMBER[m.name.split(".")[0]] for m in me.materials], np.uint8)
    out = {"pos": co.reshape(-1, 3)[vert], "nrm": nrm.reshape(-1, 3), "mat": slots[face_mat[face]]}
    for layer in ("tile", "light"):
        if layer in me.uv_layers:
            uv = np.empty(n * 2, np.float32)
            me.uv_layers[layer].data.foreach_get("uv", uv)
            out[layer] = uv.reshape(-1, 2)
    if (c := me.color_attributes.get("tint")) is None or c.domain != "CORNER":
        raise SystemExit(f"{ob.name}: no tint on its corners")
    tint = np.empty(n * 4, np.float32)
    c.data.foreach_get("color" if c.data_type == "FLOAT_COLOR" else "color_srgb", tint)
    out["tint"] = np.round(np.clip(tint.reshape(-1, 4), 0, 1) * 255).astype(np.uint8)
    # Corners that agree in everything become one.
    key = np.column_stack([np.round(out["pos"] * 2e4), np.round(out["nrm"] * 250), np.round(out["tile"] * 2e3), *([np.round(out["light"] * 32768)] if "light" in out else []), out["tint"], out["mat"]]).astype(np.int32)
    _, first, back = np.unique(key, axis=0, return_index=True, return_inverse=True)
    index = back.ravel()[tri].reshape(-1, 3)
    p = out["pos"][first]
    area = np.linalg.norm(np.cross(p[index[:, 1]] - p[index[:, 0]], p[index[:, 2]] - p[index[:, 0]]), axis=1)
    index = index[area > 1e-9]
    return {k: v[first] for k, v in out.items()} | {"index": index.astype(np.uint32), "corner": first.astype(np.uint32), "loops": np.array([n], np.uint32)}


def main() -> None:
    names = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    for f in sorted(KIT.glob("*.blend")):
        out = f.with_suffix(".npz")
        if names and f.stem not in names or not names and (f.stem.startswith("test_") or out.exists() and out.stat().st_mtime > f.stat().st_mtime):
            continue
        fresh()
        try:
            col = load(f.stem)
            parts = {o.name.split(".")[1]: arrays(o) for o in col.objects if o.type == "MESH"}
        except (SystemExit, KeyError, IndexError, OSError, RuntimeError) as e:
            print(f"{f.stem}: left out, {e!r}", flush=True)
            continue
        np.savez(out, **{f"{part}_{k}": v for part, a in parts.items() for k, v in a.items()})
        print(f"{f.stem}: " + ", ".join(f"{part} {len(a['index'])} triangles, {len(a['pos'])} corners" for part, a in parts.items()), flush=True)


main()
