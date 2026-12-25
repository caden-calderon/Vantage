"""Plastic film: a sack drawn over what is in it, tied, and set down. Blender's own cloth does the hanging, once; the outcome is kept in out/cloth, as tools/kit/drape.py keeps its.

    v, f = sack([(corners, faces), ...], reach=(0.3, 0.27), tall=0.62, onto=[...])     # corners and triangles, metres, z up; the ground is z 0
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence

import bpy
from kit import ROOT
from shape import Array, np

KEPT = ROOT / "out/cloth"
Solid = tuple[Array, list[tuple[int, ...]]]


def block(size: Sequence[float], at: Sequence[float], yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0) -> Solid:
    """A box, to fill a sack with."""
    a, b, c = np.radians((yaw, pitch, roll))
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    ry = np.array([[np.cos(c), 0, np.sin(c)], [0, 1, 0], [-np.sin(c), 0, np.cos(c)]])
    v = np.array([(x, y, z) for z in (-0.5, 0.5) for x, y in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))]) * size
    return v @ (rz @ rx @ ry).T + at, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def ball(r: float | Sequence[float], at: Sequence[float], n: int = 12) -> Solid:
    """Something soft and round: crumpled paper, a cushion."""
    m = n // 2
    v = [(np.sin(p) * np.cos(t), np.sin(p) * np.sin(t), -np.cos(p)) for p in np.linspace(0.12, np.pi - 0.12, m) for t in np.arange(n) / n * 2 * np.pi]
    f = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(m - 1) for i in range(n)]
    return np.array(v) * np.broadcast_to(r, 3) + at, [*f, tuple(range(n))[::-1], tuple(range((m - 1) * n, m * n))]


def sack(filling: Sequence[Solid], reach: tuple[float, float], tall: float, at: tuple[float, float] = (0, 0), onto: Sequence[Solid] = (), lean: tuple[float, float] = (0, 0), slack: float = 1.14, around: int = 48, up: int = 34,
         frames: int = 48, seed: int = 0, bend: float = 0.5, suck: float = -0.25, open_: bool = False, mass: float = 0.12) -> tuple[Array, Array]:
    """reach: how far it goes to each side before it falls in. tall: height of the tie. lean: where the tie is, off its middle. slack: how much more film there is than it needs to go round. Its rows run from the middle of the
    bottom to the ragged end above the tie, `around` corners each. open_: not tied at all, a bag that slumps between the two ends where its strap is sewn on, its mouth there at `tall`."""
    key = hashlib.sha1(repr([(np.round(v, 4).tolist(), f) for v, f in (*filling, *onto)] + [reach, tall, at, lean, slack, around, up, frames, seed, bend, suck, 7] + ([open_, mass, 2] if open_ else [])).encode()).hexdigest()[:20]
    file = KEPT / f"sack_{key}.npz"
    n = around
    faces = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(up - 1) for i in range(n)]
    if file.exists():
        return np.load(file)["v"].astype(float), np.array(faces)
    rng = np.random.default_rng(seed)
    t = np.arange(n) / n * 2 * np.pi
    phase = rng.uniform(0, 6.28, 2)  # The same for all rows, or they would fight one another.
    knot = up - 6
    rows, flat = [], []
    run, was = 0.0, (0.0, 0.0)
    girth = slack * (reach[0] + reach[1]) / 2
    for j in range(up):
        # First out along the ground, then up the side, in over the top to the tie, and flaring out above it.
        if open_:
            s = j / (up - 1)
            r, z = np.interp(s, (0, 0.24, 0.31, 1), (0.03, 0.92, 1.0, 1.0)), np.interp(s, (0, 0.24, 0.31, 1), (0.008, 0.008, 0.04, tall))
        elif j < knot:
            s = j / (knot - 1)
            r = np.interp(s, (0, 0.22, 0.30, 0.55, 0.78, 0.93, 1), (0.03, 0.86, 1.0, 1.02, 0.78, 0.22, 0.05))
            z = np.interp(s, (0, 0.22, 0.30, 0.55, 0.78, 0.93, 1), (0.008, 0.008, 0.06, 0.52 * tall, 0.86 * tall, 0.98 * tall, tall))
        else:
            s = (j - knot + 1) / (up - knot)
            r, z = 0.05 + 0.16 * s, tall + 0.10 * s
        k = np.clip((z / tall - 0.4) / 0.6, 0, 1)
        fold = 1 + 0.05 * (np.sin(t * 9 + phase[0] + z * 3) + 0.7 * np.sin(t * 5 + phase[1] - z * 5)) * min(1, r * 3)
        rows.append(np.stack([at[0] + lean[0] * k + reach[0] * r * fold * np.cos(t), at[1] + lean[1] * k + reach[1] * r * fold * np.sin(t), np.full(n, z)], -1))
        # Cut as a tube: as wide at the tie as round its belly.
        wide = girth * np.interp(j / (up - 1), (0, 0.2, 1), (0.05, 0.92, 1.0))
        if j:
            run += 1.05 * float(np.hypot(r * girth - was[0], z - was[1]))
        was = (r * girth, z)
        flat.append(np.stack([wide * np.cos(t), wide * np.sin(t), np.full(n, run)], -1))
    v = np.vstack(rows)
    scene = bpy.context.scene
    made = []

    def thing(name: str, q: Array, f: list) -> bpy.types.Object:
        me = bpy.data.meshes.new(name)
        me.from_pydata(q.tolist(), [], f)
        o = bpy.data.objects.new(name, me)
        scene.collection.objects.link(o)
        made.append(o)
        return o

    ground = (np.array([(-3, -3, 0), (3, -3, 0), (3, 3, 0), (-3, 3, 0), (-3, -3, -0.5), (3, -3, -0.5), (3, 3, -0.5), (-3, 3, -0.5)], float), [(0, 1, 2, 3), (7, 6, 5, 4), (4, 5, 1, 0), (5, 6, 2, 1), (6, 7, 3, 2), (7, 4, 0, 3)])
    for i, (q, f) in enumerate((ground, *filling, *onto)):
        o = thing(f"solid{i}", q, [tuple(int(k) for k in g) for g in f])
        o.modifiers.new("hit", "COLLISION")
        o.collision.thickness_outer, o.collision.cloth_friction, o.collision.damping = 0.006, 12, 0.6
    o = thing("film", v, faces)
    # An open bag is stiff only where its strap is sewn on, at both ends.
    o.vertex_groups.new(name="tie").add([(up - 1 - k) * n + (i + e) % n for k in range(3) for i in (0, n // 2) for e in (-1, 0, 1)] if open_ else [j * n + i for j in (knot - 1, knot) for i in range(n)], 1.0, "REPLACE")
    o.shape_key_add(name="Basis")
    rest = o.shape_key_add(name="cut")
    rest.value = 0.0  # else it would start out as it was cut, not as it was gathered
    rest.data.foreach_set("co", np.vstack(flat).astype(np.float32).ravel())
    c = o.modifiers.new("cloth", "CLOTH")
    s, hit = c.settings, c.collision_settings
    s.quality, s.mass, s.air_damping = 7, mass, 1.5
    s.tension_stiffness, s.compression_stiffness, s.shear_stiffness, s.bending_stiffness = 22, 6, 5, bend
    s.rest_shape_key = rest
    s.vertex_group_mass = "tie"
    s.pin_stiffness = 1
    hit.use_collision, hit.distance_min, hit.collision_quality = True, 0.004, 4
    hit.use_self_collision, hit.self_distance_min = True, 0.0035
    # Sucked onto what it holds, as film is once the air is pressed out of it.
    s.use_pressure, s.uniform_pressure_force = not open_, suck
    c.point_cache.frame_start, c.point_cache.frame_end = 1, frames
    for f in range(1, frames + 1):
        scene.frame_set(f)
    got = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    x = np.empty(len(got.vertices) * 3, np.float32)
    got.vertices.foreach_get("co", x)
    for q in made:
        bpy.data.objects.remove(q)
    scene.frame_set(1)
    x = x.reshape(-1, 3)
    if not np.isfinite(x).all() or np.ptp(x, axis=0).max() > 3 * max(reach) + tall:
        raise SystemExit("film: the sack flew apart")
    KEPT.mkdir(parents=True, exist_ok=True)
    part = file.with_name(f"sack_{key}.{os.getpid()}.npz")
    np.savez(part, v=x)
    part.replace(file)
    return x.astype(float), np.array(faces)


__all__ = ["ball", "block", "sack"]
