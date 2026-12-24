"""Turn a sculpt into something the page can draw: a light mesh, and one texture that already holds the light.

The lamps never move and every bay of the endless bridge is lit alike, so light is computed here, with real bounces:
  red   light from the lamp strip outside the railing      sqrt(value / STRIP_MAX)
  green light from the glowing, snow-filled air all round  sqrt(value / AIR_MAX)
  blue  how much of the surface is snow
Both lights are what a white matt surface would show (irradiance / pi).
Placement is for the +x railing; the page mirrors it for the other side.
"""
from __future__ import annotations

import math
import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import bpy
import numpy as np
from mathutils.kdtree import KDTree

STRIP_MAX, AIR_MAX = 4.0, 1.6
RAIL_X, LAMP = 3.42, (3.78, 0.02)
EDGE = (3.55, 1.0)
HALF_WIDTH = 3.28


def to_blender(p: np.ndarray) -> np.ndarray:
    """Scene axes (y up) to Blender's (z up)."""
    return np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1)


def add_mesh(name: str, pts: np.ndarray, faces: np.ndarray, snow: np.ndarray | None = None) -> bpy.types.Object:
    """pts in scene axes, metres."""
    me = bpy.data.meshes.new(name)
    q = np.asarray(faces, np.int32)
    me.vertices.add(len(pts))
    me.vertices.foreach_set("co", to_blender(pts).astype(np.float32).ravel())
    me.loops.add(q.size)
    me.loops.foreach_set("vertex_index", q.ravel())
    me.polygons.add(len(q))
    me.polygons.foreach_set("loop_start", np.arange(0, q.size, q.shape[1], dtype=np.int32))
    me.update(calc_edges=True)
    me.shade_smooth()
    if snow is not None:
        a = me.attributes.new("snow", "FLOAT", "POINT")
        a.data.foreach_set("value", snow.astype(np.float32))
    ob = bpy.data.objects.new(name, me)
    # Cycles starts rays off smooth faces a little way out, in proportion to their size: on a big plain block that is past the railing.
    ob.cycles.shadow_terminator_geometry_offset = 0
    bpy.context.scene.collection.objects.link(ob)
    return ob


def material(name: str, build) -> bpy.types.Material:
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    out = t.nodes.new("ShaderNodeOutputMaterial")
    t.links.new(build(t), out.inputs["Surface"])
    return m


def matt(stone: float = 0.55, snow: float = 0.88) -> bpy.types.Material:
    def build(t):
        b, a = t.nodes.new("ShaderNodeBsdfDiffuse"), t.nodes.new("ShaderNodeAttribute")
        a.attribute_name = "snow"
        mix = t.nodes.new("ShaderNodeMapRange")
        mix.inputs["To Min"].default_value, mix.inputs["To Max"].default_value = stone, snow
        t.links.new(a.outputs["Fac"], mix.inputs["Value"])
        t.links.new(mix.outputs["Result"], b.inputs["Color"])
        return b.outputs[0]
    return material("matt", build)


def mask() -> bpy.types.Material:
    def build(t):
        e, a = t.nodes.new("ShaderNodeEmission"), t.nodes.new("ShaderNodeAttribute")
        a.attribute_name = "snow"
        t.links.new(a.outputs["Fac"], e.inputs["Color"])
        return e.outputs[0]
    return material("mask", build)


def strip(length: float = 13.0) -> bpy.types.Object:
    """No longer than the railing beside it, or light floods the deck round the ends. The lamp: aimed up and a little outward, like `strength` in light.ts, and as strong: a facing surface r metres off gets 2/r."""
    rho = 0.012
    bpy.ops.mesh.primitive_cylinder_add(radius=rho, depth=length, location=(LAMP[0], 0, LAMP[1] + 0.02), rotation=(math.pi / 2, 0, 0), vertices=12, end_fill_type="NOTHING")
    ob = bpy.context.object

    def build(t):
        g, e = t.nodes.new("ShaderNodeNewGeometry"), t.nodes.new("ShaderNodeEmission")
        flat = t.nodes.new("ShaderNodeVectorMath")
        flat.operation = "MULTIPLY"
        flat.inputs[1].default_value = (1, 0, 1)
        unit = t.nodes.new("ShaderNodeVectorMath")
        unit.operation = "NORMALIZE"
        dot = t.nodes.new("ShaderNodeVectorMath")
        dot.operation = "DOT_PRODUCT"
        dot.inputs[1].default_value = (0.21, 0, 0.978)
        t.links.new(g.outputs["Incoming"], flat.inputs[0])
        t.links.new(flat.outputs[0], unit.inputs[0])
        t.links.new(unit.outputs[0], dot.inputs[0])
        pos = t.nodes.new("ShaderNodeMath")
        pos.operation = "MAXIMUM"
        pos.inputs[1].default_value = 0
        t.links.new(dot.outputs["Value"], pos.inputs[0])
        sq = t.nodes.new("ShaderNodeMath")
        sq.operation = "MULTIPLY"
        t.links.new(pos.outputs[0], sq.inputs[0])
        t.links.new(pos.outputs[0], sq.inputs[1])
        amp = t.nodes.new("ShaderNodeMath")
        amp.operation = "MULTIPLY_ADD"
        amp.inputs[1].default_value, amp.inputs[2].default_value = 0.95, 0.05
        t.links.new(sq.outputs[0], amp.inputs[0])
        k = t.nodes.new("ShaderNodeMath")
        k.operation = "MULTIPLY"
        k.inputs[1].default_value = 2 / (math.pi * rho) * math.pi        # times pi: the bake reports irradiance / pi
        t.links.new(amp.outputs[0], k.inputs[0])
        t.links.new(k.outputs[0], e.inputs["Strength"])
        return e.outputs[0]
    ob.data.materials.append(material("strip", build))
    return ob


def air_light(p: np.ndarray, v: np.ndarray) -> np.ndarray:
    """airLight from light.ts on level ground: p, v are (..., 3) in scene axes."""
    el = math.hypot(EDGE[0] - LAMP[0], EDGE[1] - LAMP[1])
    k, direct, many = 0.7, 0.0, 0.0
    for s in (-1, 1):
        dx, dy = p[..., 0] * s - LAMP[0], p[..., 1] - LAMP[1]
        r = np.maximum(np.hypot(dx, dy), 0.18)
        nx, ny = dx / r, dy / r
        across = -(nx * s * v[..., 0] + ny * v[..., 1])
        phase = 0.0
        for c, z in ((0.924, 0.383), (0.924, -0.383), (0.383, 0.924), (0.383, -0.924)):
            phase = phase + 0.25 * (1 - k * k) / (1 - k * (c * across - z * v[..., 2])) ** 2
        c = (EDGE[0] - LAMP[0]) / el * ny - (EDGE[1] - LAMP[1]) / el * nx
        t = np.clip((-c + 0.035) / 0.07, 0, 1)
        aim = np.maximum(0, nx * 0.21 + ny * 0.978)
        direct = direct + t * t * (3 - 2 * t) * (aim * aim * 0.95 + 0.05) * phase * np.exp(-0.03 * r) / r
        many = many + np.exp(-0.045 * r) / (r + 5)
    return direct + 0.1 * many


def sky(at: tuple[float, float, float], gain: float = 13.6) -> bpy.types.World:
    """The lit air as seen from one point, as an environment picture. One gain for every place, so what stands in the shaft is darker."""
    W, H = 256, 128
    lon = (np.arange(W) + 0.5) / W * 2 * math.pi - math.pi
    lat = (np.arange(H) + 0.5) / H * math.pi - math.pi / 2
    lon, lat = np.meshgrid(lon, lat)
    # Blender's equirect: centre of the picture looks along -Y... in its axes; longitude runs clockwise seen from above.
    bx, by, bz = np.sin(lon) * np.cos(lat), -np.cos(lon) * np.cos(lat), np.sin(lat)
    bx = -bx
    v = np.stack([bx, bz, -by], -1)
    total = np.zeros((H, W))
    d0, ext = 0.0, 0.024
    for d1 in np.geomspace(0.06, 90, 60):
        d = 0.5 * (d0 + d1)
        q = np.asarray(at) + v * d
        above = q[..., 1] > np.where(np.abs(q[..., 0]) < 4, 0.0, -2.1)
        total += np.where(above, air_light(q, v) * math.exp(-ext * d) * ext * (d1 - d0), 0)
        d0 = d1
    total = np.minimum(total, np.percentile(total, 99.5))
    total *= gain
    img = bpy.data.images.new("sky", W, H, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    px = np.ones((H, W, 4), np.float32)
    px[..., :3] = total[..., None]
    img.pixels.foreach_set(px.ravel())
    w = bpy.data.worlds.new("sky")
    w.use_nodes = True
    t = w.node_tree
    env = t.nodes.new("ShaderNodeTexEnvironment")
    env.image = img
    bg = next(n for n in t.nodes if n.type == "BACKGROUND")
    t.links.new(env.outputs["Color"], bg.inputs["Color"])
    return w


def slab(name: str, lo: tuple, hi: tuple, mat: bpy.types.Material) -> bpy.types.Object:
    x, y, z = zip(lo, hi)
    p = np.array([(i, j, k) for i in x for j in y for k in z], float)
    f = np.array([(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
    ob = add_mesh(name, p, f, np.full(8, 1.0 if name == "deck" else 0.3))
    ob.data.shade_flat()
    ob.data.materials.append(mat)
    return ob


def surroundings(mat: bpy.types.Material, rail: bool = True) -> None:
    """Plain stand-ins for the rest of the bridge, to shade and bounce light."""
    slab("deck", (-4, -0.3, -12), (HALF_WIDTH, 0, 12), mat)
    slab("ledge", (HALF_WIDTH, -0.3, -12), (4.1, -0.02, 12), mat)
    slab("far rail", (-3.55, 0, -12), (-3.3, 1, 12), mat)
    if rail:
        slab("panel", (3.32, 0, -12), (3.52, 0.58, 12), mat)
        slab("handrail", (3.31, 0.86, -12), (3.55, 1.0, 12), mat)
        for i in range(-2, 3):
            slab("post", (3.27, 0, i * 150 / 63 - 0.15), (3.57, 1.02, i * 150 / 63 + 0.15), mat)


def reduce(high: bpy.types.Object, tris: int, name: str) -> bpy.types.Object:
    ob = high.copy()
    ob.data = high.data.copy()
    ob.name = name
    bpy.context.scene.collection.objects.link(ob)
    m = ob.modifiers.new("d", "DECIMATE")
    m.ratio = tris / (len(ob.data.polygons) * (2 if len(ob.data.polygons[0].vertices) == 4 else 1))
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.modifier_apply(modifier="d")
    ob.data.validate()
    ob.data.shade_smooth()
    ob.select_set(False)
    return ob


def _spread(ob: bpy.types.Object, share: Callable[[np.ndarray], np.ndarray]) -> None:
    """Makes each piece of the texture larger or smaller: `share` gives how fine points (n, 3) in the page's axes should be, 1 is full."""
    me = ob.data
    n, faces = len(me.loops), len(me.polygons)
    uv, vert, co, first = np.empty(n * 2, np.float32), np.empty(n, np.int32), np.empty(len(me.vertices) * 3, np.float32), np.empty(faces, np.int32)
    me.uv_layers.active.data.foreach_get("uv", uv)
    me.loops.foreach_get("vertex_index", vert)
    me.vertices.foreach_get("co", co)
    me.polygons.foreach_get("loop_start", first)
    uv, co = uv.reshape(-1, 2), co.reshape(-1, 3)
    face = np.searchsorted(first, np.arange(n), side="right") - 1
    # Corners at one place in the texture belong together, and so do the corners of a face.
    _, at = np.unique(np.column_stack([vert, np.round(uv * 1e5).astype(np.int64)]), axis=0, return_inverse=True)
    at = at.ravel()
    piece = np.arange(faces)
    while True:
        low = np.full(at.max() + 1, faces)
        np.minimum.at(low, at, piece[face])
        new = piece.copy()
        np.minimum.at(new, face, low[at])
        if np.array_equal(new, piece):
            break
        piece = new
    k = piece[face]
    p = co[vert]
    many = np.maximum(np.bincount(k, minlength=faces), 1)
    fine = np.bincount(k, share(np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1)), faces) / many
    mid = np.stack([np.bincount(k, uv[:, i], faces) / many for i in (0, 1)], 1)
    me.uv_layers.active.data.foreach_set("uv", (mid[k] + (uv - mid[k]) * fine[k][:, None]).astype(np.float32).ravel())


def unwrap(ob: bpy.types.Object, size: int, share: Callable[[np.ndarray], np.ndarray] | None = None) -> None:
    """Lays the surface out flat. Where snow rounds everything off, both faces and the top can hang together in one piece too big to pack:
    a texture that comes out half empty is cut at gentler folds and laid out again."""
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    for fold in (80, 68, 56, 45):
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(fold), island_margin=0, area_weight=0.6)
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.average_islands_scale()
        if share:
            bpy.ops.object.mode_set(mode="OBJECT")
            _spread(ob, share)
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.pack_islands(margin=3.0 / size, rotate=True)
        bpy.ops.object.mode_set(mode="OBJECT")
        full = _filled(ob)
        print(f"texture {full:.0%} full, cut at folds of {fold} degrees", flush=True)
        if full > 0.5:
            return
    raise RuntimeError("the light texture cannot be packed")


def _filled(ob: bpy.types.Object) -> float:
    """How much of the texture the surface covers."""
    me = ob.data
    me.calc_loop_triangles()
    tri, uv = np.empty(len(me.loop_triangles) * 3, np.int32), np.empty(len(me.loops) * 2, np.float32)
    me.loop_triangles.foreach_get("loops", tri)
    me.uv_layers.active.data.foreach_get("uv", uv)
    c = uv.reshape(-1, 2)[tri.reshape(-1, 3)]
    e, f = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
    return float(np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]).sum() / 2)


def use_gpu() -> str:
    """The graphics card if this Blender can drive it (nixpkgs' cannot; see README). DEVICE=CPU, CUDA or OPTIX decides otherwise."""
    prefs = bpy.context.preferences.addons["cycles"].preferences
    want = os.environ.get("DEVICE")
    for kind in (want,) if want else ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
        except TypeError:
            continue
        found = [d for d in prefs.devices if d.type == kind]
        for d in prefs.devices:
            d.use = d in found
        if found:
            bpy.context.scene.cycles.device = "GPU"
            return f"{found[0].name}, {kind}"
    bpy.context.scene.cycles.device = "CPU"
    return "processor"


def bake(high: bpy.types.Object, low: bpy.types.Object, size: int, eye: tuple[float, float, float], out: Path, samples: int, reach: float) -> np.ndarray:
    """Three passes from the sculpt onto the light mesh's texture. The scene must hold only what should shade it."""
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    print("bake on", use_gpu(), flush=True)
    c = sc.cycles
    c.max_bounces = c.diffuse_bounces = 4
    c.sample_clamp_indirect = 4
    c.use_adaptive_sampling = False
    img = bpy.data.images.new("bake", size, size, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    lit = high.data.materials[0]
    low.data.materials.clear()

    def target(t):
        n = t.nodes.new("ShaderNodeTexImage")
        n.image = img
        t.nodes.active = n
        return t.nodes.new("ShaderNodeBsdfDiffuse").outputs[0]
    low.data.materials.append(material("target", target))
    low.hide_render = False
    lamp = strip()
    bpy.ops.object.select_all(action="DESELECT")
    high.select_set(True)
    low.select_set(True)
    bpy.context.view_layer.objects.active = low
    opts = dict(use_selected_to_active=True, cage_extrusion=reach, max_ray_distance=reach * 2.2, margin=6, margin_type="EXTEND")
    # The light mesh must not shade the sculpt it is baked from.
    for flag in ("visible_camera", "visible_diffuse", "visible_glossy", "visible_transmission", "visible_shadow", "visible_volume_scatter"):
        setattr(low, flag, False)
    dark = bpy.data.worlds.new("dark")
    dark.use_nodes = True
    next(n for n in dark.node_tree.nodes if n.type == "BACKGROUND").inputs["Strength"].default_value = 0
    got = []
    for name in ("strip", "air", "snow"):
        t = time.time()
        sc.world = sky(eye) if name == "air" else dark
        lamp.hide_render = name != "strip"
        if name == "snow":
            high.data.materials[0] = mask()
            c.samples = 4
            bpy.ops.object.bake(type="EMIT", **opts)
            high.data.materials[0] = lit
        else:
            c.samples = samples
            bpy.ops.object.bake(type="DIFFUSE", pass_filter={"DIRECT", "INDIRECT"}, **opts)
        px = np.empty(size * size * 4, np.float32)
        img.pixels.foreach_get(px)
        got.append(px.reshape(size, size, 4)[..., 0].copy())
        print(f"bake {name}: {time.time() - t:.1f}s, 99% {np.percentile(got[-1], 99):.2f}, median {np.median(got[-1][got[-1] > 0]) if (got[-1] > 0).any() else 0:.3f}", flush=True)
    bpy.data.objects.remove(lamp)
    done = bpy.data.images.new("out", size, size)
    done.colorspace_settings.name = "Non-Color"
    px = np.ones((size, size, 4), np.float32)
    got[0], got[1] = denoise(got[0]), denoise(got[1])
    px[..., 0] = np.sqrt(np.clip(got[0] / STRIP_MAX, 0, 1))
    px[..., 1] = np.sqrt(np.clip(got[1] / AIR_MAX, 0, 1))
    px[..., 2] = np.clip(got[2], 0, 1)
    done.pixels.foreach_set(px.ravel())
    done.filepath_raw = str(out)
    done.file_format = "PNG"
    done.save()
    return px.reshape(size, size, 4)[..., :3]


def tint(far: bpy.types.Object, low: bpy.types.Object, px: np.ndarray, count: int = 80000, around: int = 60) -> None:
    """The distant version carries its light on its vertices: the average of the texture round each one."""
    me = low.data
    me.calc_loop_triangles()
    tri = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("loops", tri)
    vert = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", vert)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers.active.data.foreach_get("uv", uv)
    tri, co, uv = tri.reshape(-1, 3), co.reshape(-1, 3), uv.reshape(-1, 2)
    p = co[vert[tri]]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area = np.linalg.norm(n, axis=1)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(tri), count, p=area / area.sum())
    w = rng.dirichlet((1, 1, 1), count)
    at = (p[pick] * w[..., None]).sum(1)
    st = (uv[tri[pick]] * w[..., None]).sum(1)
    size = px.shape[0]
    ij = np.clip((st * size).astype(int), 0, size - 1)
    val = px[ij[:, 1], ij[:, 0]] ** np.array([2, 2, 1])
    n = n[pick] / np.maximum(area[pick], 1e-12)[:, None]
    tree = KDTree(count)
    for i, q in enumerate(at):
        tree.insert(q, i)
    tree.balance()
    a = far.data.attributes.new("_LIGHT", "FLOAT_VECTOR", "POINT")
    for i, v in enumerate(far.data.vertices):
        near = np.array([k for _, k, _ in tree.find_n(v.co, around)])
        face = np.clip(n[near] @ np.array(v.normal), 0.05, 1)
        a.data[i].vector = np.sqrt((val[near] * face[:, None]).sum(0) / face.sum())


def denoise(px: np.ndarray) -> np.ndarray:
    """Clean render noise out of a (H, W) light picture with Open Image Denoise, through the compositor."""
    h, w = px.shape
    img = bpy.data.images.new("noisy", w, h, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    buf = np.ones((h, w, 4), np.float32)
    buf[..., :3] = px[..., None]
    img.pixels.foreach_set(buf.ravel())
    folder = tempfile.TemporaryDirectory()
    path = str(Path(folder.name) / "clean.exr")
    sc = bpy.data.scenes.new("clean")
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    sc.render.resolution_x, sc.render.resolution_y = w, h
    g = bpy.data.node_groups.new("clean", "CompositorNodeTree")
    sc.compositing_node_group = g
    g.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    a, d, o = g.nodes.new("CompositorNodeImage"), g.nodes.new("CompositorNodeDenoise"), g.nodes.new("NodeGroupOutput")
    a.image = img
    g.links.new(a.outputs["Image"], d.inputs["Image"])
    g.links.new(d.outputs["Image"], o.inputs[0])
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_depth = "32"
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True, scene=sc.name)
    out = bpy.data.images.load(path)
    out.colorspace_settings.name = "Non-Color"
    got = np.empty(w * h * 4, np.float32)
    out.pixels.foreach_get(got)
    bpy.data.scenes.remove(sc)
    folder.cleanup()
    return got.reshape(h, w, 4)[..., 0]


def export(objects: list[bpy.types.Object], out: Path) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for o in objects:
        o.hide_render = False
        o.data.materials.clear()
        for a in [a.name for a in o.data.attributes if a.name == "snow"]:
            o.data.attributes.remove(o.data.attributes[a])
        o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(out), export_format="GLB", use_selection=True, export_apply=True, export_yup=True, export_materials="NONE", export_animations=False, export_attributes=True)
