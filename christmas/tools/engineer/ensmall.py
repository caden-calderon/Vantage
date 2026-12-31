"""The street's own cars and posts in small: what stands outside at full size, thinned until it is right for something as long as a thumb. Made once from out/kit and kept in out/small, so that building again costs nothing."""

from __future__ import annotations

import bpy
import numpy as np
from kit import ROOT, Mesh, Tint

KEPT = ROOT / "out/small"
_known: dict[str, dict] = {}


def make(name: str, budget: int) -> dict:
    """The far version of an asset, decimated to so many triangles, with its materials and its paint."""
    before = set(bpy.data.objects)
    with bpy.data.libraries.load(str(ROOT / f"out/kit/{name}.blend")) as (source, into):
        into.objects = [o for o in source.objects if o == f"{name}.far"]
    ob = into.objects[0]
    ob.data = ob.data.copy()
    bpy.context.scene.collection.objects.link(ob)
    have = sum(len(q.vertices) - 2 for q in ob.data.polygons)
    bpy.context.view_layer.objects.active = ob
    ob.modifiers.new("thin", "DECIMATE").ratio = min(1.0, budget / have)
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.ops.object.modifier_apply(modifier="thin")
    me = ob.data
    v = np.array([q.co for q in me.vertices])
    tint = np.empty(len(me.loops) * 4, np.float32)
    me.color_attributes["tint"].data.foreach_get("color", tint)
    names = [m.name.split(".")[0] for m in me.materials]
    faces = np.array([(*q.vertices, *([-1] * (4 - len(q.vertices))))[:4] for q in me.polygons if len(q.vertices) < 5])
    loops = np.array([(*q.loop_indices, *([0] * (4 - len(q.vertices))))[:4] for q in me.polygons if len(q.vertices) < 5])
    mats = np.array([names[q.material_index] for q in me.polygons if len(q.vertices) < 5])
    out = {"v": v, "f": faces, "t": tint.reshape(-1, 4)[loops], "m": mats}
    KEPT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(KEPT / f"{name}_{budget}.npz", **out)
    for o in set(bpy.data.objects) - before:
        bpy.data.objects.remove(o)
    print(f"  small {name}: {have} -> {sum(3 if f[3] < 0 else 4 for f in faces) - 2 * len(faces)} triangles", flush=True)
    return out


def small(p: Mesh, name: str, budget: int, swap: dict[str, str] | None = None, dye: tuple[float, float, float] | None = None) -> None:
    """Puts it into the frame that is current, in metres of the real one. swap: another material for one of its own; dye: what its car paint is multiplied by."""
    key = f"{name}_{budget}"
    if key not in _known:
        path = KEPT / f"{key}.npz"
        _known[key] = dict(np.load(path)) if path.exists() else make(name, budget)
    b = _known[key]
    for mat in np.unique(b["m"]):
        rows = np.flatnonzero(b["m"] == mat)
        faces = [tuple(int(i) for i in f if i >= 0) for f in b["f"][rows]]
        used = np.unique(np.concatenate([np.array(f) for f in faces]))
        first = len(p.faces)
        p.add(b["v"][used], [tuple(np.searchsorted(used, f)) for f in faces], (swap or {}).get(str(mat), str(mat)), smooth=True)
        for i, (f, t) in enumerate(zip(faces, b["t"][rows], strict=True)):
            q = t[: len(f)].astype(float)
            if dye and mat == "car":
                q = np.c_[np.clip(q[:, :3] * dye, 0, 1), q[:, 3]]
            p.tints[first + i] = q


Paint = Tint
