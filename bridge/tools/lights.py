"""The other hills' lights, for stone that is already sculpted and baked. Only the light is new: shapes and texture layout are read
from the .glb files and stay as they are, and so does the first picture (lamps, glowing air, snow).

    tools/blender-gpu.sh -b --factory-startup -P tools/lights.py -- [NAME ...] [SAMPLES=64]     # writes baked/*/NAME_more.bin, and _more.png for railings

Six lights, each grey. Every mood mixes them in its own colours; src/scenes/bridge/moods.ts says how.
  out    a broad low sky outside the railing, as before dawn
  in     the same sky from the deck's side
  high   a high even overcast
  fire   a fire on the deck, in this bay; for a lion, in the bay after its post
  next   fires in the bays either side; for a lion, in the bay before its post
  below  the ice, shining up
All are what a white matt surface would show (irradiance / pi), as sqrt(value / MOST). A sky gives 1 to a surface that faces it squarely, and the ice's
own brightness is 1. A fire gives 1 to what faces it a metre off, and is kept times the square of the distance to it: the page divides that out again.

They are soft, and the first picture has the carving, so a lion carries them on its corners alone: its texture is hundreds of small patches that would
run into each other at any size worth its memory. A railing's corners lie too far apart for that. It gets a picture, the first three lights left, the others right.
NAME_more.bin has the lights for the corners of _near, _mid and _far, six bytes each in the files' order.
The sculpts are made again to take the light from; how well they match the ones shipped is checked against the old picture's snow.
"""
from __future__ import annotations

import json
import math
import struct
import sys
import time
from collections.abc import Callable
from pathlib import Path

import bpy
import numpy as np
from mathutils.kdtree import KDTree

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "lions"), str(HERE / "stone")]
import bake as b  # noqa: E402
import rail  # noqa: E402
from clay import rotation  # noqa: E402

ROOT = HERE.parent
CACHE = ROOT / "out" / "cache"
BAY, RAIL_X = rail.BAY, b.RAIL_X
LIGHTS = ("out", "in", "high", "fire", "next", "below")
MOST = {"out": 1.25, "in": 1.25, "high": 1.1, "fire": 1.5, "next": 1.5, "below": 0.4}
RAIL_SIZE, LION_SIZE = 896, 1024
# Where a fire stands: at the panel's foot, midway between two posts. FIRE in src/scenes/bridge/fires.ts.
FIRE, EMBER = (3.06, 0.27, BAY / 2), 0.05
ICE, SHORE = -2.1, 5.4


# Lights ----------------------------------------------------------------------------------------------------------------

def low_sky(v: np.ndarray) -> np.ndarray:
    """A band of light along the horizon toward +x, wide and soft. `duskAir` in light.ts shows the same one."""
    flat = np.maximum(np.hypot(v[..., 0], v[..., 2]), 1e-6)
    up = np.degrees(np.arcsin(np.clip(v[..., 1], -1, 1)))
    return np.where(up > 0, np.exp(-up / 13), 0.12) * np.maximum(v[..., 0] / flat, 0) ** 1.5


def overcast(v: np.ndarray) -> np.ndarray:
    return np.where(v[..., 1] > 0, (1 + 2 * v[..., 1]) / 3, 0.0)


def world(name: str, light: Callable[[np.ndarray], np.ndarray], facing: tuple[float, float, float]) -> bpy.types.World:
    """A sky that gives 1 to a surface looking along `facing`. Directions run as in `sky` in bake.py."""
    W, H = 512, 256
    lon, lat = np.meshgrid((np.arange(W) + 0.5) / W * 2 * math.pi - math.pi, (np.arange(H) + 0.5) / H * math.pi - math.pi / 2)
    v = np.stack([-np.sin(lon) * np.cos(lat), np.sin(lat), np.cos(lon) * np.cos(lat)], -1)
    got = light(v)
    share = np.cos(lat) * (2 * math.pi / W) * (math.pi / H)
    got = got / ((got * np.maximum(v @ np.array(facing, float), 0) * share).sum() / math.pi)
    img = bpy.data.images.new(name, W, H, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    px = np.ones((H, W, 4), np.float32)
    px[..., :3] = got[..., None]
    img.pixels.foreach_set(px.ravel())
    w = bpy.data.worlds.new(name)
    w.use_nodes = True
    t = w.node_tree
    env = t.nodes.new("ShaderNodeTexEnvironment")
    env.image = img
    t.links.new(env.outputs["Color"], next(n for n in t.nodes if n.type == "BACKGROUND").inputs["Color"])
    return w


def shining(name: str, strength: float, falls: float = 0) -> bpy.types.Material:
    """Gives light; if `falls`, less and less of it by so many metres outward."""
    def build(t):
        e = t.nodes.new("ShaderNodeEmission")
        e.inputs["Strength"].default_value = strength
        if falls:
            g, s, m = t.nodes.new("ShaderNodeNewGeometry"), t.nodes.new("ShaderNodeSeparateXYZ"), t.nodes.new("ShaderNodeMath")
            t.links.new(g.outputs["Position"], s.inputs[0])
            less = t.nodes.new("ShaderNodeMath")
            less.operation = "MULTIPLY_ADD"
            less.inputs[1].default_value, less.inputs[2].default_value = -1 / falls, SHORE / falls
            t.links.new(s.outputs["X"], less.inputs[0])
            m.operation = "EXPONENT"
            t.links.new(less.outputs[0], m.inputs[0])
            t.links.new(m.outputs[0], e.inputs["Strength"])
        return e.outputs[0]
    return b.material(name, build)


def ball(at: tuple[float, float, float], r: float, mat: bpy.types.Material) -> bpy.types.Object:
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=r, location=(at[0], -at[2], at[1]))
    ob = bpy.context.object
    ob.data.materials.append(mat)
    return ob


def lamps(lion: bool) -> dict[str, list[bpy.types.Object]]:
    """What shines in each light, besides the skies. The bay after a post is number 0."""
    hot = shining("fire", 1 / EMBER ** 2)
    fires = {n: ball((FIRE[0], FIRE[1], FIRE[2] + n * BAY), EMBER, hot) for n in (range(-3, 3) if lion else range(-2, 3))}
    # The bowl keeps its light off the ground close by.
    for n in fires:
        bpy.ops.mesh.primitive_cylinder_add(radius=0.1, depth=0.03, location=(FIRE[0], -FIRE[2] - n * BAY, 0.19))
        bpy.context.object.data.materials.append(b.material("iron", lambda t: _dark(t)))
    # A bay's second light is what comes from either side of it; how much of it from which is told apart in the page.
    ice = b.add_mesh("ice", np.array([(SHORE, ICE, -40), (45, ICE, -40), (45, ICE, 40), (SHORE, ICE, 40)], float), np.array([(0, 3, 2, 1)]))
    ice.data.materials.append(shining("ice", 1, 9))
    return {"fire": [fires[0]], "next": [fires[-1]] if lion else [fires[-1], fires[1]], "below": [ice], "none": list(fires.values())}


def _dark(t):
    n = t.nodes.new("ShaderNodeBsdfDiffuse")
    n.inputs["Color"].default_value = (0.03, 0.03, 0.03, 1)
    return n.outputs[0]


# Stone -----------------------------------------------------------------------------------------------------------------

def kept(name: str, make: Callable[[], rail.Sculpt]) -> dict[str, np.ndarray]:
    path = CACHE / f"{name}-{int(Path(rail.__file__).stat().st_mtime)}.npz"
    if not path.exists():
        s = make()
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, pts=s.pts.astype(np.float32), quads=s.quads, snow=s.snow)
    return dict(np.load(path))


def rows(ob: bpy.types.Object, which: range) -> None:
    for i in which:
        if i:
            o = bpy.data.objects.new("again", ob.data)
            o.location = (0, -i * BAY, 0)
            bpy.context.scene.collection.objects.link(o)


def rail_scene(seed: int, matt: bpy.types.Material) -> bpy.types.Object:
    """As `build` in stone/rail.py: the bay, its neighbours, and plain blocks for the rest."""
    fine = kept(f"rail-{seed}", lambda: rail.sculpt("whole", seed, BAY / 816, jobs=4, span=(-rail.POST - 0.02, BAY - rail.POST + 0.02)))
    high = b.add_mesh("high", fine["pts"], fine["quads"], fine["snow"])
    plain = kept("rail-1-280", lambda: rail.sculpt("whole", 1, BAY / 280, jobs=4))
    middle = plain["pts"][plain["quads"], 2].mean(1)
    around = b.add_mesh("around", plain["pts"], plain["quads"][(middle > 0.021 - rail.POST) & (middle < BAY - rail.POST - 0.021)], plain["snow"])
    around.data.materials.append(matt)
    rows(around, range(-3, 4))
    around.hide_render = True
    b.slab("deck", (-4, -0.3, -12), (3.2, -0.004, 12), matt)
    b.slab("far rail", (-3.55, 0, -12), (-3.3, 1, 12), matt)
    for i in range(-3, 4):
        b.slab("seat", (3.25, 1.035, i * BAY - 0.17), (3.59, 1.225, i * BAY + 0.17), matt)
        b.slab("lion", (3.29, 1.225, i * BAY - 0.12), (3.55, 1.60, i * BAY + 0.12), matt)
    return high


def lion_scene(name: str, matt: bpy.types.Material) -> bpy.types.Object:
    """As lions/build.py, from the sculpt it keeps."""
    found = sorted(CACHE.glob(f"{name}-0.0045-*.npz"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise SystemExit(f"{name} is not in {CACHE}: run tools/lions/build.py for it first")
    was = np.load(found[-1])
    high = b.add_mesh("high", (was["pts"] @ rotation(yaw=-90).T) * 0.36 + np.array([RAIL_X, 1.225, 0]), was["quads"], was["flag"])
    b.surroundings(matt, rail=False)
    bay = kept("rail-1-280", lambda: rail.sculpt("whole", 1, BAY / 280, jobs=4))
    around = b.add_mesh("bay", bay["pts"], bay["quads"], bay["snow"])
    around.data.materials.append(matt)
    rows(around, range(-3, 3))
    return high


def shipped(path: Path, lion: bool) -> bpy.types.Object:
    """The close mesh the page draws, back where it was lit."""
    bpy.ops.import_scene.gltf(filepath=str(path))
    low = next(o for o in bpy.data.objects if o.name.startswith(f"{path.stem}_near"))
    for o in list(bpy.data.objects):
        if o is not low:
            bpy.data.objects.remove(o)
    low.location.x += RAIL_X
    bpy.context.view_layer.objects.active = low
    low.select_set(True)
    if low.data.has_custom_normals:
        bpy.ops.mesh.customdata_custom_splitnormals_clear()
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=1e-5)
    bpy.ops.object.mode_set(mode="OBJECT")
    (low.data.shade_smooth if lion else low.data.shade_flat)()
    return low


# Work ------------------------------------------------------------------------------------------------------------------

def take(high: bpy.types.Object, low: bpy.types.Object, lit: dict[str, list[bpy.types.Object]], size: int, samples: int, old: np.ndarray, lion: bool) -> dict[str, np.ndarray]:
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    print("light on", b.use_gpu(), flush=True)
    c = sc.cycles
    c.max_bounces = c.diffuse_bounces = 4
    c.sample_clamp_indirect = 4
    c.use_adaptive_sampling = False
    low.data.materials.clear()
    for flag in ("visible_camera", "visible_diffuse", "visible_glossy", "visible_transmission", "visible_shadow", "visible_volume_scatter"):
        setattr(low, flag, False)
    skies = {"out": world("out", low_sky, (1, 0, 0)), "in": world("in", lambda v: low_sky(v * (-1, 1, 1)), (-1, 0, 0)), "high": world("high", overcast, (0, 1, 0)), "dark": world("dark", overcast, (0, 1, 0))}
    next(n for n in skies["dark"].node_tree.nodes if n.type == "BACKGROUND").inputs["Strength"].default_value = 0
    everything = {o for obs in lit.values() for o in obs}

    def one(name: str, side: int, kind: str, n: int, all_: bool = False) -> np.ndarray:
        img = bpy.data.images.new("bake", side, side, float_buffer=True)
        img.colorspace_settings.name = "Non-Color"

        def target(t):
            node = t.nodes.new("ShaderNodeTexImage")
            node.image = img
            t.nodes.active = node
            return t.nodes.new("ShaderNodeBsdfDiffuse").outputs[0]
        low.data.materials.clear()
        low.data.materials.append(b.material("target", target))
        bpy.ops.object.select_all(action="DESELECT")
        high.select_set(True)
        low.select_set(True)
        bpy.context.view_layer.objects.active = low
        c.samples = n
        t = time.time()
        bpy.ops.object.bake(type=kind, use_selected_to_active=True, cage_extrusion=0.012, max_ray_distance=0.0264, margin=max(3, 6 * side // 2048), margin_type="EXTEND",
                            **({} if kind == "EMIT" else {"pass_filter": {"DIRECT", "INDIRECT"}}))
        px = np.empty(side * side * 4, np.float32)
        img.pixels.foreach_get(px)
        bpy.data.images.remove(img)
        px = px.reshape(side, side, 4)[..., :3] if all_ else px.reshape(side, side, 4)[..., 0]
        print(f"bake {name}: {time.time() - t:.1f}s, 99% {np.percentile(px, 99):.3f}, median {np.median(px[px > 0]) if (px > 0).any() else 0:.4f}", flush=True)
        return px

    # First the snow: the shipped picture holds the same thing, so any difference is a difference in the sculpt.
    matt = high.data.materials[0]
    high.data.materials[0] = b.mask()
    snow = one("snow", old.shape[0], "EMIT", 4)
    high.data.materials[0] = matt
    on = (snow > 0) | (old > 0)
    off = np.abs(np.clip(snow, 0, 1) - old)[on]
    print(f"the sculpt against the one shipped: snow differs by {off.mean():.4f} on average, by more than 0.1 on {np.mean(off > 0.1):.2%}", flush=True)
    if np.mean(off > 0.1) > 0.03:
        raise SystemExit("this is another sculpt than the one shipped")

    # Where each spot of the picture is, for how far it lies from a fire.
    at = one("place", size, "POSITION", 1, True)[..., [0, 2, 1]] * (1, 1, -1)
    fires = {"fire": [0], "next": [-1] if lion else [-1, 1]}
    got = {}
    for name in LIGHTS:
        sc.world = skies.get(name, skies["dark"])
        for o in everything:
            o.hide_render = o not in lit.get(name, [])
        light = b.denoise(one(name, size, "DIFFUSE", samples))
        if name in fires:
            light = light * np.minimum.reduce([((at - np.array(FIRE) - (0, 0, n * BAY)) ** 2).sum(-1) for n in fires[name]])
        print(f"{name}: at most {np.percentile(light, 99.9):.3f} of {MOST[name]}", flush=True)
        got[name] = np.clip(light / MOST[name], 0, 1) ** 0.5
    return got


def corners(path: Path, end: str) -> dict[str, np.ndarray]:
    """A mesh of a .glb as it lies in the file: tools/pack.mjs reads the corners in the same order."""
    raw = path.read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    j = json.loads(raw[20:20 + n])
    node = next(q for q in j["nodes"] if q["name"].endswith(end))
    p = j["meshes"][node["mesh"]]["primitives"][0]

    def get(i: int) -> np.ndarray:
        a = j["accessors"][i]
        v = j["bufferViews"][a["bufferView"]]
        size = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        kind = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a["componentType"]]
        return np.frombuffer(raw, kind, a["count"] * size, 28 + n + v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, size)
    out = {k: get(p["attributes"][name]) for k, name in (("pos", "POSITION"), ("normal", "NORMAL"), ("uv", "TEXCOORD_0")) if name in p["attributes"]}
    out["pos"] = out["pos"] + np.array(node.get("translation", (0, 0, 0)), np.float32)
    return {**out, "tri": get(p["indices"]).reshape(-1, 3).astype(np.int64)}


def spread(near: dict[str, np.ndarray], to: dict[str, np.ndarray], px: np.ndarray, count: int, around: int) -> np.ndarray:
    """The light round each corner of a coarser mesh, as `tint` in bake.py."""
    at, _, _, n, val = scatter(near, px, count)
    tree = KDTree(count)
    for i, q in enumerate(at):
        tree.insert(q, i)
    tree.balance()
    out = np.empty((len(to["pos"]), px.shape[2]))
    for i, (q, m) in enumerate(zip(to["pos"], to["normal"])):
        close = np.array([k for _, k, _ in tree.find_n(q, around)])
        face = np.clip(n[close] @ m, 0.05, 1)
        out[i] = (val[close] * face[:, None]).sum(0) / face.sum()
    return np.sqrt(out)


def scatter(near: dict[str, np.ndarray], px: np.ndarray, count: int) -> tuple[np.ndarray, ...]:
    """Points all over a mesh: where, on which triangle, how far toward each of its corners, facing where, and the light there."""
    p = near["pos"][near["tri"]]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area = np.linalg.norm(n, axis=1)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(p), count, p=area / area.sum())
    w = rng.dirichlet((1, 1, 1), count)
    st = (near["uv"][near["tri"][pick]] * w[..., None]).sum(1)
    # The files count v from the top.
    size = px.shape[0]
    ij = np.clip((st * size).astype(int), 0, size - 1)
    return (p[pick] * w[..., None]).sum(1), pick, w, n[pick] / np.maximum(area[pick], 1e-12)[:, None], px[size - 1 - ij[:, 1], ij[:, 0]] ** 2


def fit(near: dict[str, np.ndarray], px: np.ndarray, count: int = 600000) -> np.ndarray:
    """The light for each corner that, drawn out across the triangles, comes closest to the picture: sharper than an average round each."""
    _, pick, w, _, val = scatter(near, px, count)
    # Corners split along the texture's seams are one; those split at a sharp edge are not.
    _, one = np.unique(np.round(np.column_stack([near["pos"] * 2e4, near["normal"] * 20])).astype(np.int64), axis=0, return_inverse=True)
    one = one.ravel()
    k, many, val = one[near["tri"][pick]], one.max() + 1, np.sqrt(val)

    def back(x: np.ndarray) -> np.ndarray:
        return np.stack([np.bincount(k.ravel(), (x[:, None, c] * w).ravel(), many) for c in range(x.shape[1])], 1)
    weight = np.bincount(k.ravel(), w.ravel(), many)[:, None]
    mean = back(val) / np.maximum(weight, 1e-9)
    # Held a little to the average, so that corners few points fall near do not run off.
    hold = 0.06 * weight + 0.05
    x = mean.copy()
    rest = back(val - (x[k] * w[..., None]).sum(1))
    way, size = rest.copy(), (rest ** 2).sum(0)
    for _ in range(40):
        push = back((way[k] * w[..., None]).sum(1)) + hold * way
        step = size / np.maximum((way * push).sum(0), 1e-20)
        x += step * way
        rest -= step * push
        new = (rest ** 2).sum(0)
        way, size = rest + new / np.maximum(size, 1e-20) * way, new
    print("off by (rms)", np.round(np.sqrt(((val - (x[k] * w[..., None]).sum(1)) ** 2).mean(0)), 4), "of", np.round(val.mean(0), 3), flush=True)
    return x[one]


def picture(path: Path) -> np.ndarray:
    img = bpy.data.images.load(str(path))
    img.colorspace_settings.name = "Non-Color"
    px = np.empty(img.size[0] * img.size[1] * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(img.size[1], img.size[0], 4)[..., :3].copy()
    bpy.data.images.remove(img)
    return px


def light(path: Path, samples: int) -> None:
    t0 = time.time()
    name, lion = path.stem, path.parent.name == "lions"
    size = LION_SIZE if lion else RAIL_SIZE
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    low, matt = shipped(path, lion), b.matt()
    high = lion_scene(name, matt) if lion else rail_scene(int(name.split("_")[1]), matt)
    high.data.materials.append(matt)
    print(f"{name}: stone {time.time() - t0:.1f}s", flush=True)
    got = take(high, low, lamps(lion), size, samples, picture(path.with_suffix(".png"))[..., 2], lion)
    px = np.stack([got[k] for k in LIGHTS], -1).astype(np.float32)
    if not lion:
        done = bpy.data.images.new("out", size * 2, size)
        done.colorspace_settings.name = "Non-Color"
        both = np.ones((size, size * 2, 4), np.float32)
        both[:, :size, :3], both[:, size:, :3] = px[..., :3], px[..., 3:]
        done.pixels.foreach_set(both.ravel())
        done.filepath_raw, done.file_format = str(path.with_name(f"{name}_more.png")), "PNG"
        done.save()
    middle = path.with_name(f"{name}_mid.glb")
    near = corners(middle, "_near")
    all_ = [fit(near, px), spread(near, corners(middle, "_mid"), px, 60000, 16), spread(near, corners(path, "_far"), px, 80000, 60)]
    path.with_name(f"{name}_more.bin").write_bytes((np.clip(np.concatenate(all_), 0, 1) * 255 + 0.5).astype(np.uint8).tobytes())
    print(f"{name}: all six lights in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:]
    names = [x for x in args if not x.isdigit()]
    files = [p for kind in ("stone", "lions") for p in sorted((ROOT / "baked" / kind).glob("*.glb")) if not p.stem.endswith("_mid") and (not names or p.stem in names)]
    for f in files:
        light(f, next((int(x) for x in args if x.isdigit()), 64))
