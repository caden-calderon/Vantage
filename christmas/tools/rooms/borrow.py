"""Borrows a free model: thins it to a budget, reads its own colour picture into the corner tints, gives each face the nearest palette material, and keeps the result.

    from borrow import borrow, put
    put(a.near, borrow("Rockingchair_01"), at=(1, 2, 0), yaw=30)

Results lie in out/kit/borrow/NAME.npz; made on first use, or all at once: tools/blender.sh -b --factory-startup -P tools/rooms/borrow.py -- [NAME ...]
Local axes: middle of its footprint at the origin, standing on z 0, front toward -y, metres.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import NamedTuple

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/kit"))
from kit import TEX, Mesh

MODELS, CACHE = ROOT / "out/assets/models", ROOT / "out/kit/borrow"


class Loan(NamedTuple):
    model: str
    budget: int
    mats: tuple[str, ...]
    """palette materials its faces may take: the one whose own colour is nearest wins"""
    height: float = 0
    """metres it is scaled to stand; 0 keeps its own size"""
    turn: float = 0
    """degrees round z, so that its front looks toward -y"""
    only: str = ""
    """only the objects with this in their name"""
    crease: float = 40
    lift: float = 1.0
    """brightens its colours"""


# Only what is worth its triangles: carved, turned and woven things. Boxy things are cheaper and cleaner made by hand in things.py.
LOANS: dict[str, Loan] = {
    "sofa": Loan("sofa_03", 1500, ("cloth_plain",), lift=1.5),
    "armchair": Loan("ArmChair_01", 1900, ("cloth_plain", "walnut"), lift=1.0),
    "rocker": Loan("Rockingchair_01", 700, ("walnut",), lift=1.6),
    "rocker_near": Loan("Rockingchair_01", 2600, ("walnut",), lift=1.6),  # for a room one stands in: its arms and spindles stay round
    "chair": Loan("painted_wooden_chair_01", 230, ("trim",)),
    "ottoman": Loan("Ottoman_01", 220, ("cloth_plain",)),
    "clock_mantel": Loan("mantel_clock_01", 760, ("walnut", "trim"), lift=1.4),
    "clock_tall": Loan("vintage_grandfather_clock_01", 760, ("walnut",), lift=1.5),
    "boombox": Loan("boombox", 260, ("plastic",)),
    "pillows": Loan("throw_pillows_01", 320, ("cloth_plain",)),
    "tv_small": Loan("television_02", 220, ("plastic",)),
    "chandelier": Loan("Chandelier_01", 1100, ("metal", "trim"), height=0.62),
    "tea": Loan("tea_set_01", 420, ("trim",)),
    "table_round": Loan("round_wooden_table_01", 420, ("walnut",), lift=1.5),
    "table_low": Loan("WoodenTable_01", 240, ("walnut",), lift=1.2),
    "plant_stand": Loan("side_table_tall_01", 460, ("walnut",), lift=1.5),
    "drawers": Loan("vintage_wooden_drawer_01", 420, ("oak",)),
    "boots": Loan("rubber_boots", 420, ("plastic",)),
    "gamepad": Loan("gamepad", 260, ("plastic",)),
    "mirror": Loan("ornate_mirror_01", 480, ("metal",)),
    "chess": Loan("chess_set", 700, ("trim", "plastic")),
    "candelabra": Loan("brass_candleholders", 420, ("metal", "trim")),
    "stool": Loan("wooden_stool_01", 220, ("oak",)),
}


def lin(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def mean_of(mat: str) -> np.ndarray:
    """The palette material's own mean colour, linear."""
    im = bpy.data.images.load(str(TEX / f"{mat}_c.png"), check_existing=True)
    px = np.empty(len(im.pixels), np.float32)
    im.pixels.foreach_get(px)
    return lin(px.reshape(-1, 4)[::7, :3]).mean(0)


def colours(mat: bpy.types.Material | None) -> tuple[np.ndarray | None, np.ndarray]:
    """Its colour picture (h, w, 4) made small, colour linear, and its flat colour."""
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if mat and mat.node_tree else None
    if not bsdf:
        return None, np.array([0.3, 0.3, 0.3])
    sock = bsdf.inputs["Base Color"]
    seen, todo = set(), [k.from_node for k in sock.links]
    while todo:
        n = todo.pop()
        if n.type == "TEX_IMAGE":
            im = n.image
            w, h = im.size
            px = np.empty(w * h * 4, np.float32)
            im.pixels.foreach_get(px)
            px, k = px.reshape(h, w, 4), max(1, w // 256)
            px = px[: h // k * k, : w // k * k].reshape(h // k, k, w // k, k, 4)
            solid = px[..., 3:].copy()
            rgb = (lin(px[..., :3]) * solid).sum((1, 3)) / np.maximum(solid.sum((1, 3)), 1e-3)
            return np.concatenate([rgb, solid.mean((1, 3))], -1), np.array([0.3] * 3)
        if n not in seen:
            seen.add(n)
            todo += [k.from_node for i in n.inputs for k in i.links]
    return None, np.array(sock.default_value[:3])


def make(name: str) -> Path:
    loan, before = LOANS[name], set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(next((MODELS / loan.model).glob("*.gltf"))))
    bpy.context.view_layer.update()
    new = [o for o in bpy.data.objects if o not in before]
    parts = [o for o in new if o.type == "MESH" and loan.only in o.name]
    turn = Matrix.Rotation(math.radians(loan.turn), 4, "Z")
    verts, tris, uvs, which, mats = [], [], [], [], []
    count = 0
    for o in parts:
        me = o.data
        me.calc_loop_triangles()
        v = np.array([turn @ o.matrix_world @ x.co for x in me.vertices])
        uv = np.zeros(len(me.loops) * 2, np.float32)
        if me.uv_layers:
            me.uv_layers[0].data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)
        base = len(mats)
        mats += [colours(m) for m in me.materials] or [colours(None)]
        for t in me.loop_triangles:
            tris.append([i + count for i in t.vertices])
            uvs.append(uv[list(t.loops)])
            which.append(base + min(t.material_index, max(0, len(me.materials) - 1)))
        verts.append(v)
        count += len(v)
    v, f, uvs_, which_ = np.vstack(verts), np.array(tris), np.array(uvs), np.array(which)
    lo, hi = v.min(0), v.max(0)
    k = loan.height / (hi[2] - lo[2]) if loan.height else 1.0
    v = (v - [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]) * k
    tree = BVHTree.FromPolygons([Vector(p) for p in v], f.tolist(), all_triangles=True)

    me = bpy.data.meshes.new("thin")
    me.from_pydata(v, [], f.tolist())
    ob = bpy.data.objects.new("thin", me)
    bpy.context.scene.collection.objects.link(ob)
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    weld = ob.modifiers.new("weld", "WELD")
    weld.merge_threshold = float((hi - lo).max()) * k * 2e-4
    bpy.ops.object.modifier_apply(modifier="weld")
    have = sum(len(p.vertices) - 2 for p in ob.data.polygons)
    m = ob.modifiers.new("thin", "DECIMATE")
    m.ratio = min(1.0, loan.budget / have)
    bpy.ops.object.modifier_apply(modifier="thin")
    m = ob.modifiers.new("crease", "EDGE_SPLIT")
    m.split_angle = math.radians(loan.crease)
    bpy.ops.object.modifier_apply(modifier="crease")

    nv = np.array([p.co for p in ob.data.vertices])
    nf = [tuple(p.vertices) for p in ob.data.polygons]
    own = np.array([mean_of(x) for x in loan.mats])
    out_t, out_m = [], []
    for face in nf:
        c = nv[list(face)].mean(0)
        got = []
        for i in face:
            shade = []
            for s in (0.15, 0.35, 0.6):
                q = nv[i] * (1 - s) + c * s
                hit, _, t, _ = tree.find_nearest(Vector(q))
                if t is None:
                    continue
                a, b, e = v[f[t]]
                m_ = np.stack([b - a, e - a], -1)
                bc = np.linalg.lstsq(m_, np.array(hit) - a, rcond=None)[0]
                uv = uvs_[t].T @ np.array([1 - bc.sum(), *bc])
                pic, flat_ = mats[which_[t]]
                if pic is None:
                    shade.append(flat_)
                else:
                    y, x = int(uv[1] % 1 * pic.shape[0]) % pic.shape[0], int(uv[0] % 1 * pic.shape[1]) % pic.shape[1]
                    shade.append(pic[y, x, :3])
            got.append(np.mean(shade, 0) if shade else np.array([0.2] * 3))
        g = np.array(got) * loan.lift
        mean = g.mean(0)
        dist = [np.linalg.norm(np.log(mean + 0.02) - np.log(o + 0.02)) for o in own]
        j = int(np.argmin(dist))
        out_m.append(j)
        out_t.append(np.c_[np.clip(g / own[j] / 2, 0, 1), np.zeros(len(g))])
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name}.npz"
    flat_f = np.array([(*x, *([-1] * (4 - len(x)))) for x in nf])
    np.savez_compressed(path, v=nv, f=flat_f, t=np.array([np.vstack([t, np.zeros((4 - len(t), 4))]) for t in out_t]), m=np.array(out_m), mats=np.array(loan.mats))
    for o in [*new, ob]:
        bpy.data.objects.remove(o)
    print(f"BORROWED {name}: {have} -> {sum(len(x) - 2 for x in nf)} triangles, {np.round(nv.max(0) - nv.min(0), 2).tolist()} m", flush=True)
    return path


_kept: dict[str, dict] = {}


def borrow(name: str) -> dict:
    if name not in _kept:
        path = CACHE / f"{name}.npz"
        if not path.exists():
            make(name)
        with np.load(path) as z:
            _kept[name] = {k: z[k] for k in z.files}
    return _kept[name]


def put(p: Mesh, b: dict, at: tuple[float, float, float] = (0, 0, 0), yaw: float = 0, scale: float | tuple[float, float, float] = 1, dye: tuple[float, float, float] | None = None,
        cloth: str = "", dull: float = 0) -> None:
    """dye: multiplies its colours (1 leaves them). cloth: another palette material for the first of its materials. dull: 0..1 toward its mean brightness, so that a new dye is even."""
    p.push(at, yaw, scale=scale)
    v = b["v"]
    for j, mat in enumerate(b["mats"]):
        rows = np.flatnonzero(b["m"] == j)
        if not len(rows):
            continue
        t = b["t"][rows].copy()
        if j == 0 and (dye or dull):
            grey = t[..., :3].mean(-1, keepdims=True)
            t[..., :3] = t[..., :3] * (1 - dull) + dull * grey ** 0.5 * grey.mean() ** 0.5
            t[..., :3] = np.clip(t[..., :3] * np.array(dye or (1, 1, 1)), 0, 1)
        # Faces share their corners, split already where the model has an edge, or it would be all facets; each keeps its own colours.
        faces, first = [tuple(int(k) for k in f if k >= 0) for f in b["f"][rows]], len(p.faces)
        used = np.unique(np.concatenate([np.array(f) for f in faces]))
        p.add(v[used], [tuple(np.searchsorted(used, f)) for f in faces], cloth if cloth and j == 0 else str(mat), smooth=True)
        turned = np.linalg.det(p.frames[-1][:3, :3]) < 0
        for i, (f, tint) in enumerate(zip(faces, t)):
            p.tints[first + i] = tint[: len(f)][::-1] if turned else tint[: len(f)]
    p.pop()


if __name__ == "__main__":
    for n in (sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []) or list(LOANS):
        make(n)
