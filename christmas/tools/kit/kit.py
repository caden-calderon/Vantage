"""What every builder of houses, rooms, props and trees works with: faces gathered with their material, texture coordinates in metres and tint, and the way an
asset is saved. docs/PLAN.md, "Asset contract", says what must hold; `Asset.save` checks it and refuses what does not.

Blender axes: x right as seen from the front, y away from the viewer (a front faces -y), z up, metres, origin on the ground under the middle of the front.

    a = Asset("mailbox")
    p = a.near
    p.box((-0.05, -0.05, 0), (0.05, 0.05, 1.1), "wood_raw")
    a.bulb("c9", "red", (0, -0.1, 1.0), (0, 0, -1), string=0)
    a.solid_circle((0, 0), 0.12)
    a.far_from_near(0.2)      # or fill a.far by hand
    a.save()
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clash
from palette import BULB, LUMENS, NUMBER, PALETTE, SIZE, strength

ROOT = Path(__file__).resolve().parents[2]
WATCH = bool(os.environ.get("CLASH"))
"""Whether to look for things that stand in one another: see clash.py."""
KIT, TEX = ROOT / "out/kit", ROOT / "out/kit/tex"
Vec = Sequence[float]
Tint = tuple[float, ...]
PLAIN: Tint = (0.5, 0.5, 0.5, 0.0)


def srgb(hex_: str, base: str = "paint") -> Tint:
    """The tint that turns a neutral material (its mean colour) into this colour: srgb("#7a1f1f") for a red door. Brighter than twice the material is cut off."""
    lin = lambda v: v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    want = [lin(int(hex_.lstrip("#")[i : i + 2], 16) / 255) for i in (0, 2, 4)]
    mean = PALETTE[base].base or (128, 128, 128)
    return (*(min(1.0, w / lin(m / 255) / 2) for w, m in zip(want, mean)), 0.0)


class Mesh:
    """Faces gathered one by one. Corners are not shared between faces with different materials, tints or creases; `smooth` faces of one call are."""

    def __init__(self) -> None:
        self.verts: list[np.ndarray] = []
        self.count = 0
        self.faces: list[tuple[int, ...]] = []
        self.uvs: list[np.ndarray] = []
        self.mats: list[str] = []
        self.tints: list[np.ndarray] = []
        self.smooth: list[bool] = []
        self.frames: list[np.ndarray] = [np.eye(4)]

    # --- Everything is placed in the current frame, so a dormer or a wing can be built where it is easy and put where it goes.
    def push(self, at: Vec = (0, 0, 0), yaw: float = 0, pitch: float = 0, roll: float = 0, scale: float | Vec = 1) -> None:
        """Degrees: yaw turns x toward y, pitch tips y up toward z, roll tips z toward x."""
        a, b, c = map(math.radians, (yaw, pitch, roll))
        rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
        ry = np.array([[math.cos(c), 0, math.sin(c)], [0, 1, 0], [-math.sin(c), 0, math.cos(c)]])
        m = np.eye(4)
        m[:3, :3] = rz @ rx @ ry * (np.asarray(scale, float) if np.ndim(scale) else scale)
        m[:3, 3] = at
        self.frames.append(self.frames[-1] @ m)

    def pop(self) -> None:
        self.frames.pop()

    def world(self, p: Vec) -> np.ndarray:
        m = self.frames[-1]
        return m[:3, :3] @ np.asarray(p, float) + m[:3, 3]

    def turned(self, d: Vec) -> np.ndarray:
        v = self.frames[-1][:3, :3] @ np.asarray(d, float)
        return v / np.linalg.norm(v)

    # --- Faces
    def add(self, verts: np.ndarray, faces: Iterable[Sequence[int]], mat: str, tint: Tint | np.ndarray = PLAIN, uv: np.ndarray | None = None, smooth: bool = False) -> None:
        """Corners (n, 3) and faces of indices, counterclockwise seen from outside. uv: metres, one (2) for each corner; left out, each face is laid flat with v up it.
        tint: one for all, or one for each corner."""
        if mat not in PALETTE:
            raise ValueError(f"no material called {mat}")
        m = self.frames[-1]
        v = np.asarray(verts, float) @ m[:3, :3].T + m[:3, 3]
        flip = np.linalg.det(m[:3, :3]) < 0
        t = np.asarray(tint, float)
        faces = list(faces)
        for f in faces:
            f = tuple(int(i) for i in f)
            if flip:
                f = f[::-1]
            p = v[list(f)]
            self.faces.append(tuple(i + self.count for i in f))
            self.uvs.append(uv[list(f)] if uv is not None else flat(p))
            self.tints.append(np.tile(t, (len(f), 1)) if t.ndim == 1 else t[list(f)])
            self.mats.append(mat)
            self.smooth.append(smooth)
        self.verts.append(v)
        self.count += len(v)
        if WATCH:
            clash.remember(self, v, [f[::-1] for f in faces] if flip else faces)

    def poly(self, points: Sequence[Vec], mat: str, tint: Tint = PLAIN, uv: np.ndarray | None = None) -> None:
        """One flat face, counterclockwise from outside."""
        self.add(np.asarray(points, float), [range(len(points))], mat, tint, uv)

    def box(self, lo: Vec, hi: Vec, mat: str, tint: Tint = PLAIN, skip: str = "") -> None:
        """skip: letters of faces left out: l r (x), f k (front -y, back), b t (bottom, top)."""
        (a, b, c), (d, e, f) = lo, hi
        v = np.array([(a, b, c), (d, b, c), (d, e, c), (a, e, c), (a, b, f), (d, b, f), (d, e, f), (a, e, f)], float)
        sides = {"b": (0, 3, 2, 1), "t": (4, 5, 6, 7), "f": (0, 1, 5, 4), "r": (1, 2, 6, 5), "k": (2, 3, 7, 6), "l": (3, 0, 4, 7)}
        self.add(v, [q for k, q in sides.items() if k not in skip], mat, tint)

    def bevel_box(self, lo: Vec, hi: Vec, r: float, mat: str, tint: Tint = PLAIN) -> None:
        """A box with chamfered edges, shaded smooth: for anything a hand would find rounded, and to catch light along its edges."""
        lo_, hi_ = np.asarray(lo, float), np.asarray(hi, float)
        mid, half = (lo_ + hi_) / 2, (hi_ - lo_) / 2
        r = min(r, half.min() * 0.95)
        v, faces, index = [], [], {}
        for s in np.ndindex(2, 2, 2):
            for ax in range(3):
                p = (np.array(s) * 2 - 1) * (half - r)
                p[ax] = (s[ax] * 2 - 1) * half[ax]
                index[(*s, ax)] = len(v)
                v.append(mid + p)
        for ax in range(3):
            u, w = (ax + 1) % 3, (ax + 2) % 3
            for side in (0, 1):
                q = []
                for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    s = [0, 0, 0]
                    s[ax], s[u], s[w] = side, a, b
                    q.append(index[(*s, ax)])
                faces.append(q if side else q[::-1])
            for a in (0, 1):
                for b in (0, 1):
                    s0, s1 = [0, 0, 0], [0, 0, 0]
                    s0[u], s0[w], s1[u], s1[w], s1[ax] = a, b, a, b, 1
                    q = [index[(*s0, u)], index[(*s1, u)], index[(*s1, w)], index[(*s0, w)]]
                    faces.append(q if a == b else q[::-1])
        for s in np.ndindex(2, 2, 2):
            q = [index[(*s, k)] for k in range(3)]
            faces.append(q if sum(s) % 2 else q[::-1])
        # Every face looks outward, whichever way it was put together.
        p = np.array(v)
        faces = [q if np.cross(p[q[1]] - p[q[0]], p[q[2]] - p[q[0]]) @ (p[q].mean(0) - mid) > 0 else q[::-1] for q in faces]
        self.add(p, faces, mat, tint, smooth=True)

    def tube(self, points: Sequence[Vec], radius: float | Sequence[float], mat: str, sides: int = 8, tint: Tint = PLAIN, caps: bool = True) -> None:
        """A round bar along the points."""
        p = np.asarray(points, float)
        r = np.broadcast_to(np.asarray(radius, float), (len(p),))
        d = np.gradient(p, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        u = np.cross(d[0], (0, 0, 1) if abs(d[0][2]) < 0.9 else (1, 0, 0))
        u /= np.linalg.norm(u)
        rings, uv = [], []
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        a = np.arange(sides + 1) / sides * 2 * math.pi
        for i in range(len(p)):
            u = u - d[i] * (u @ d[i])
            if np.linalg.norm(u) < 1e-6:  # it turned square into its own side: any other side will do, or 0/0 throws the ring to the origin
                u = np.cross(d[i], (0, 0, 1) if abs(d[i][2]) < 0.9 else (1, 0, 0))
            u /= np.linalg.norm(u)
            w = np.cross(d[i], u)
            rings.append(p[i] + r[i] * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * w))
            uv.append(np.stack([a * max(r.max(), 1e-4), np.full(sides + 1, run[i])], -1))
        n = sides + 1
        faces = [(i * n + k, i * n + k + 1, (i + 1) * n + k + 1, (i + 1) * n + k) for i in range(len(p) - 1) for k in range(sides)]
        self.add(np.vstack(rings), faces, mat, tint, np.vstack(uv), smooth=True)
        if caps:
            for i, turn in ((0, -1), (len(p) - 1, 1)):
                if r[i] > 1e-4:
                    self.add(rings[i][:-1], [range(sides)[::turn]], mat, tint)

    def lathe(self, profile: Sequence[tuple[float, float]], mat: str, sides: int = 16, at: Vec = (0, 0, 0), tint: Tint = PLAIN) -> None:
        """Turned round the z axis: (radius, height) from bottom to top, outside."""
        a = np.arange(sides + 1) / sides * 2 * math.pi
        q = np.asarray(profile, float)
        run = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
        v = np.vstack([np.stack([r * np.cos(a), r * np.sin(a), np.full(sides + 1, z)], -1) for r, z in q]) + np.asarray(at, float)
        uv = np.vstack([np.stack([a * max(q[:, 0].max(), 1e-4), np.full(sides + 1, s)], -1) for s in run])
        n = sides + 1
        self.add(v, [(i * n + k, i * n + k + 1, (i + 1) * n + k + 1, (i + 1) * n + k) for i in range(len(q) - 1) for k in range(sides)], mat, tint, uv, smooth=True)

    through: Mesh | None = None
    """Where clear glass goes, in the insides one can walk into: a mesh of its own that the page draws last."""

    def clear(self, profile: Sequence[tuple[float, float]] = (), sides: int = 14, points: Sequence[Vec] = ()) -> bool:
        """Clear glass, in the frame that is current: turned round z as `lathe` does, or one flat pane. False where there is none to be had; then draw its rims alone."""
        if self.through is None:
            return False
        g = self.through
        g.frames.append(self.frames[-1])
        if len(profile):
            g.lathe(profile, "glass_dark", sides)
        if len(points):
            g.poly(points, "glass_dark")
        g.frames.pop()
        return True

    def grid(self, fn: Callable[[np.ndarray, np.ndarray], np.ndarray], nu: int, nv: int, mat: str, tint: Tint = PLAIN, smooth: bool = True) -> None:
        """A sheet: fn(u, v), both 0 to 1, gives points (n, 3). The outside is where u crossed with v points."""
        u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
        p = np.asarray(fn(u.ravel(), v.ravel()), float)
        q = p.reshape(nv + 1, nu + 1, 3)
        run = lambda ax: np.concatenate([np.zeros_like(q[:1, :, 0] if ax == 0 else q[:, :1, 0]), np.cumsum(np.linalg.norm(np.diff(q, axis=ax), axis=-1), axis=ax)], axis=ax)
        uv = np.stack([run(1), run(0)], -1).reshape(-1, 2)
        n = nu + 1
        self.add(p, [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(nv) for i in range(nu)], mat, tint, uv, smooth)

    def snow(self, outline: Sequence[Vec], thick: float = 0.14, lip: float = 0.05, cell: float = 0.25, bumps: float = 0.018, seed: int = 0) -> None:
        """Snow lying on a flat or sloping four-cornered surface (corners counterclockwise from above): full in the middle, rounded off at the edges, hanging a little over them."""
        a, b, c, d = (np.asarray(p, float) for p in outline)
        nu = max(3, round(max(np.linalg.norm(b - a), np.linalg.norm(c - d)) / cell)) + 4
        nv = max(3, round(max(np.linalg.norm(d - a), np.linalg.norm(c - b)) / cell)) + 4
        rng = np.random.default_rng(seed)
        wide, tall = max(np.linalg.norm(b - a), 1e-3), max(np.linalg.norm(d - a), 1e-3)
        ease = lambda n, size: np.r_[0, 0.02 * min(1, 0.5 / size), 0.12 * min(1, 1.2 / size), np.linspace(0.3 * min(1, 0.9 / size), 1 - 0.3 * min(1, 0.9 / size), n - 5), 1 - 0.12 * min(1, 1.2 / size), 1 - 0.02 * min(1, 0.5 / size), 1]
        us, vs = ease(nu, wide), ease(nv, tall)
        phase = rng.uniform(0, 6.28, 8)

        def at(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            u, v = np.interp(u, np.linspace(0, 1, len(us)), us), np.interp(v, np.linspace(0, 1, len(vs)), vs)
            p = (a * (1 - u)[:, None] + b * u[:, None]) * (1 - v)[:, None] + (d * (1 - u)[:, None] + c * u[:, None]) * v[:, None]
            eu, ev = np.minimum(u, 1 - u) * wide, np.minimum(v, 1 - v) * tall
            e = np.minimum(eu, ev)
            r = max(thick * 0.9, 1e-3)
            t = np.clip(e / r, 0, 1)
            h = thick * np.sqrt(np.clip(1 - (1 - t) ** 2, 0, 1))
            x, y = u * wide, v * tall
            h = h + t * bumps * (np.sin(x * 1.9 + phase[0] + 1.3 * np.sin(y * 1.1 + phase[1])) + 0.6 * np.sin(y * 2.7 + phase[2] + x * 0.8) + 0.35 * np.sin(x * 6.1 + phase[3]) * np.sin(y * 5.3 + phase[4]))
            # The rim bulges out over the edge and curls under.
            su, sv = np.where(u < 0.5, -1, 1) * np.clip(1 - eu / r, 0, 1), np.where(v < 0.5, -1, 1) * np.clip(1 - ev / r, 0, 1)
            bulge = lip * np.sin(np.pi * np.clip(e / r, 0, 1) ** 0.5 * 0.5 + 0.6)
            o = p + ((b - a) / wide) * (su * bulge)[:, None] + ((d - a) / tall) * (sv * bulge)[:, None]
            o[:, 2] += h - np.where(e < 1e-6, 0.02, 0)
            return o

        self.grid(at, nu, nv, "snow")

    @property
    def triangles(self) -> int:
        return sum(len(f) - 2 for f in self.faces)

    def object(self, name: str) -> bpy.types.Object:
        me = bpy.data.meshes.new(name)
        me.from_pydata(np.vstack(self.verts) if self.verts else [], [], self.faces)
        names = list(dict.fromkeys(self.mats))
        for n in names:
            me.materials.append(material(n))
        me.polygons.foreach_set("material_index", [names.index(m) for m in self.mats])
        me.polygons.foreach_set("use_smooth", self.smooth)
        me.uv_layers.new(name="tile").data.foreach_set("uv", np.vstack(self.uvs).astype(np.float32).ravel())
        # As floats: Blender takes bytes for sRGB and would hand shaders something else than was painted.
        me.color_attributes.new("tint", "FLOAT_COLOR", "CORNER").data.foreach_set("color", np.clip(np.vstack(self.tints), 0, 1).astype(np.float32).ravel())
        me.validate(clean_customdata=False)
        me.update()
        return bpy.data.objects.new(name, me)


def flat(p: np.ndarray) -> np.ndarray:
    """A face laid flat, metres: v runs up it (or along y if it lies level), u across. Neighbours in one plane line up."""
    n = np.zeros(3)
    for i in range(len(p)):
        n += np.cross(p[i], p[(i + 1) % len(p)])
    n /= max(np.linalg.norm(n), 1e-12)
    up = np.array([0.0, 0, 1]) if abs(n[2]) < 0.995 else np.array([0.0, 1, 0])
    u = np.cross(up, n)
    u /= np.linalg.norm(u)
    return np.stack([p @ u, p @ np.cross(n, u)], -1)


def material(name: str) -> bpy.types.Material:
    """The palette's material as Cycles sees it: for previews, and the same reflectance the light is baked with."""
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    s, m = PALETTE[name], bpy.data.materials.new(name)
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    n, link = t.nodes.new, t.links.new
    out, tint, uv, fit = n("ShaderNodeOutputMaterial"), n("ShaderNodeVertexColor"), n("ShaderNodeUVMap"), n("ShaderNodeMapping")
    tint.layer_name, uv.uv_map = "tint", "tile"
    if s.kind in ("lit", "screen"):
        e, k = n("ShaderNodeEmission"), n("ShaderNodeMath")
        k.operation = "MULTIPLY"
        k.inputs[1].default_value = 8.0
        link(tint.outputs["Alpha"], k.inputs[0])
        link(k.outputs[0], e.inputs["Strength"])
        link(tint.outputs["Color"], e.inputs["Color"])
        link(e.outputs[0], out.inputs["Surface"])
        return m
    fit.inputs["Scale"].default_value = (1 / s.metres,) * 3
    link(uv.outputs[0], fit.inputs[0])

    def image(kind: str, space: str) -> bpy.types.Node:
        i = n("ShaderNodeTexImage")
        i.image = bpy.data.images.load(str(TEX / f"{name}_{kind}.png"), check_existing=True)
        i.image.colorspace_settings.name = space
        link(fit.outputs[0], i.inputs[0])
        return i

    colour, relief = image("c", "sRGB"), image("n", "Non-Color")
    mul, b, sep, bump = n("ShaderNodeVectorMath"), n("ShaderNodeBsdfPrincipled"), n("ShaderNodeSeparateColor"), n("ShaderNodeNormalMap")
    twice = n("ShaderNodeVectorMath")
    mul.operation, twice.operation = "MULTIPLY", "SCALE"
    twice.inputs["Scale"].default_value = 2
    link(tint.outputs["Color"], twice.inputs[0])
    link(colour.outputs[0], mul.inputs[0])
    link(twice.outputs[0], mul.inputs[1])
    link(relief.outputs[0], sep.inputs[0])
    link(sep.outputs["Blue"], b.inputs["Roughness"])
    # The third part of the normal follows from the other two.
    whole, fix = n("ShaderNodeCombineColor"), n("ShaderNodeValue")
    fix.outputs[0].default_value = 0.97
    link(sep.outputs["Red"], whole.inputs[0])
    link(sep.outputs["Green"], whole.inputs[1])
    link(fix.outputs[0], whole.inputs[2])
    link(whole.outputs[0], bump.inputs["Color"])
    bump.uv_map = "tile"
    link(bump.outputs[0], b.inputs["Normal"])
    link(mul.outputs[0], b.inputs["Base Color"])
    if s.kind == "snow":
        b.inputs["Subsurface Weight"].default_value = 1.0
        b.inputs["Subsurface Radius"].default_value = (1.0, 0.9, 0.8)
        b.inputs["Subsurface Scale"].default_value = 0.03
    if s.kind == "leaf":
        # Cut out by how solid the picture says it is.
        gap, mix = n("ShaderNodeBsdfTransparent"), n("ShaderNodeMixShader")
        link(sep.outputs["Blue"], mix.inputs[0])
        link(gap.outputs[0], mix.inputs[1])
        link(b.outputs[0], mix.inputs[2])
        link(mix.outputs[0], out.inputs["Surface"])
    elif s.kind == "cloth":
        thin, mix = n("ShaderNodeBsdfTranslucent"), n("ShaderNodeMixShader")
        link(mul.outputs[0], thin.inputs["Color"])
        mix.inputs[0].default_value = 0.55
        link(b.outputs[0], mix.inputs[1])
        link(thin.outputs[0], mix.inputs[2])
        link(mix.outputs[0], out.inputs["Surface"])
    else:
        link(b.outputs[0], out.inputs["Surface"])
    return m


class Asset:
    """One thing: its meshes, its lights, what stops a walker, what it sounds like."""

    def __init__(self, name: str, house: bool = False) -> None:
        self.name, self.house = name, house
        self.near, self.far, self.pane = Mesh(), Mesh(), Mesh()
        if name.endswith("_in"):
            self.near.through = self.pane
        self.bulbs: list[dict] = []
        self.lamps: list[dict] = []
        self.solids: list[dict] = []
        self.sounds: list[dict] = []
        self.rooms: list[dict] = []
        self.floors: list[dict] = []
        self.pieces: list[dict] = []
        self.deeds: list[dict] = []
        self._ratio: float | None = None

    def bulb(self, kind: str, color: str, at: Vec, dir: Vec = (0, 0, -1), string: int = 0, dead: bool = False, blink: int = 0, buried: float = 0, clear: bool = False) -> None:
        """at: the socket's end of the glass. clear: transparent glass with the wire showing; otherwise painted. `near.frames` applies."""
        assert kind in LUMENS and color in BULB, (kind, color)
        p, d = self.near.world(at), self.near.turned(dir)
        self.bulbs.append({"kind": kind, "color": color, "at": [round(float(v), 4) for v in p], "dir": [round(float(v), 3) for v in d], "string": string, "dead": dead, "blink": blink,
                           "buried": round(float(buried), 3), "clear": clear})

    def lamp(self, kind: str, at: Vec, much: float = 1.0, color: Vec = (1, 0.42, 0.10), size: float = 0.04, room: str = "") -> None:
        """Light that is not a string's: porch, table, ceiling, candle, fire, tv, figure, sodium. much: against a 60 W table lamp."""
        self.lamps.append({"kind": kind, "at": [round(float(v), 4) for v in self.near.world(at)], "much": much, "color": list(color), "size": size, "room": room})

    upper: float | None = None
    """In a house with rooms upstairs: how high over the ground (the asset's z) that floor lies. Solids built in a frame from there on up stop only who is up there, the others only who is below."""

    def _level(self) -> dict[str, float]:
        if self.upper is None:
            return {}
        z = float(self.near.world((0, 0, 0))[2])
        return {"z": round(self.upper if z > self.upper - 0.3 else self.near.frames[1][2, 3], 3)}

    def solid_box(self, x0: float, y0: float, x1: float, y1: float, top: float = 9) -> None:
        self.solid_poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], top)

    def solid_poly(self, points: Sequence[tuple[float, float]], top: float = 9) -> None:
        self.solids.append({"poly": [[round(float(v), 3) for v in self.near.world((*p, 0))[:2]] for p in points], "top": top, **self._level()})

    def solid_circle(self, at: tuple[float, float], r: float, top: float = 9) -> None:
        self.solids.append({"at": [round(float(v), 3) for v in self.near.world((*at, 0))[:2]], "r": r, "top": top, **self._level()})

    def floor(self, poly: Sequence[tuple[float, float]], z: float, kind: str = "carpet") -> None:
        """Where one can walk inside a house, and what is underfoot: carpet, wood, lino, tile, concrete, snow."""
        self.floors.append({"poly": [[round(float(v), 3) for v in self.near.world((*p, 0))[:2]] for p in poly], "z": round(float(self.near.world((0, 0, z))[2]), 3), "kind": kind})

    def sound(self, kind: str, at: Vec) -> None:
        self.sounds.append({"kind": kind, "at": [round(float(v), 3) for v in self.near.world(at)]})

    def deed(self, name: str, box: tuple[float, float, float, float], on: str = "enter", after: str = "", upper: bool = False, flash: Sequence[Vec] | None = None) -> None:
        """Something a visitor does by walking there, which the page remembers for the night (src/world/deeds.ts): on "enter" or "leave" of x0, y0, x1, y1, once, and only after another deed if one is named.
        upper: on the upper floor. flash: a photographer's lamp goes off in that moment, from where and toward what; and, if whoever set it off is next door by then, where it jumps out of that room and toward what. Only in a house's inside; asset axes."""
        assert on in ("enter", "leave"), on
        self.deeds.append({"name": name, "box": list(box), "on": on, "after": after, "upper": upper, "flash": [list(v) for v in flash] if flash else None})

    def piece(self, name: str, lo: Vec, hi: Vec, does: str, when: str, hinge: tuple[float, float] | None = None, turn: float = 0, takes: float = 0, until: str = "") -> None:
        """Whatever of `near` and `far` lies in that box answers to a deed. does: "swings" round a hinge by `turn` degrees (seen from above, against the clock) in `takes` seconds; "comes" (it is there only from then on); "goes"; "blinks" once a second until the deed is done, while the house has power.
        until: with "comes", another deed that takes it away again. when: a deed's name, "been:HOUSE" (the visitor has stood at that door), or "lit:HOUSE" with does="burns": there while that house has light. Build it where it stands BEFORE the deed if it swings; what comes is built where it will be.
        The box must hold the thing whole and cut through nothing else: tools/pack.py checks. Solids inside of it swing, come and go with it; the light on it is baked as it is built. Asset axes, not a frame's."""
        assert does in ("swings", "comes", "goes", "burns", "blinks") and (does != "swings" or hinge), (name, does)
        assert not until or does == "comes", (name, until)
        self.pieces.append({"until": until, "name": name, "lo": list(lo), "hi": list(hi), "does": does, "when": when, "hinge": hinge, "turn": turn, "takes": takes})

    def far_from_near(self, ratio: float) -> None:
        """The distant version is the near one thinned out: fine for props. Houses are better built twice."""
        self._ratio = ratio

    def save(self, picture: int = 2048) -> None:
        if WATCH:
            clash.report(self.name, self.near, KIT)
        col = bpy.data.collections.new(self.name)
        bpy.context.scene.collection.children.link(col)
        made: dict[str, bpy.types.Object] = {}
        for part in ("near", "far", "pane"):
            mesh: Mesh = getattr(self, part)
            if part == "far" and self._ratio:
                ob = made["near"].copy()
                ob.data = made["near"].data.copy()
                ob.name = ob.data.name = f"{self.name}.far"
                col.objects.link(ob)
                bpy.context.view_layer.objects.active = ob
                ob.modifiers.new("thin", "DECIMATE").ratio = self._ratio
                bpy.ops.object.select_all(action="DESELECT")
                ob.select_set(True)
                bpy.ops.object.modifier_apply(modifier="thin")
                made[part] = ob
                continue
            if not mesh.faces:
                if part != "pane":
                    raise SystemExit(f"{self.name}: nothing in {part}")
                continue
            ob = made[part] = mesh.object(f"{self.name}.{part}")
            col.objects.link(ob)
        if self.house:
            for part in ("near", "far"):
                unwrap(made[part], picture)
        info = {"name": self.name, "house": self.house, "bulbs": self.bulbs, "lamps": self.lamps, "solids": self.solids, "sounds": self.sounds, "rooms": self.rooms, "floors": self.floors, "pieces": self.pieces, "deeds": self.deeds, "picture": picture if self.house else 0,
                "triangles": {k: tris(o) for k, o in made.items()}}
        box = np.array([v.co for v in made["near"].data.vertices])
        info["box"] = [np.round(box.min(0), 3).tolist(), np.round(box.max(0), 3).tolist()]
        KIT.mkdir(parents=True, exist_ok=True)
        (KIT / f"{self.name}.json").write_text(json.dumps(info))
        bpy.data.libraries.write(str(KIT / f"{self.name}.blend"), {col}, fake_user=True, compress=True)
        print(f"{self.name}: {info['triangles']} triangles, {len(self.bulbs)} bulbs, {len(self.lamps)} lamps, box {info['box']}", flush=True)


def tris(ob: bpy.types.Object) -> int:
    return sum(len(p.vertices) - 2 for p in ob.data.polygons)


def unwrap(ob: bpy.types.Object, size: int) -> None:
    """Lays the surface out flat once, without overlaps, for its picture of light."""
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    layer = ob.data.uv_layers.new(name="light")
    ob.data.uv_layers.active = layer
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(50), island_margin=0)
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.average_islands_scale()
    bpy.ops.uv.pack_islands(margin=4.0 / size, rotate=True)
    bpy.ops.object.mode_set(mode="OBJECT")
    uv = np.empty(len(ob.data.loops) * 2, np.float32)
    layer.data.foreach_get("uv", uv)
    if uv.min() < -1e-4 or uv.max() > 1.0001:
        raise SystemExit(f"{ob.name}: the light map runs outside its picture")
    ob.data.uv_layers.active = ob.data.uv_layers["tile"]


def load(name: str) -> bpy.types.Collection:
    """An asset someone saved."""
    with bpy.data.libraries.load(str(KIT / f"{name}.blend")) as (source, into):
        into.collections = [c for c in source.collections if c == name]
    return into.collections[0]


def fresh() -> None:
    """An empty Blender."""
    bpy.ops.wm.read_factory_settings(use_empty=True)


__all__ = ["BULB", "KIT", "LUMENS", "NUMBER", "PALETTE", "PLAIN", "ROOT", "SIZE", "TEX", "Asset", "Mesh", "flat", "fresh", "load", "material", "srgb", "strength", "tris", "unwrap"]
