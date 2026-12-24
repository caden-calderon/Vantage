"""What passes over, high up: one reindeer in harness, and the sleigh. Seen only from far below and the side, at night, so the outline is everything.

Both fly toward -y and have their origin on the harness line, the height at which the traces run from collar to sleigh. Deer: origin at the girth; its traces reach back TRACE metres, to the
collar of the one behind. Sleigh: origin where the traces meet it, everything else lies behind (+y).
Deer's legs are shells of their own, told apart by the alpha of their tint: LEGS. The page swings each about the axis along x through its HIP.
"""

from __future__ import annotations

import json

import bpy
from kit import KIT
from shape import (
    Array,
    Asset,
    Coat,
    Fine,
    Fn,
    Sculpt,
    Vec,
    ball,
    between,
    blender,
    clay,
    either,
    every,
    grown,
    inside,
    lay,
    np,
    plain,
    rgb,
)

HOOF = 0.95
"""The harness line stands this high over the hoofs; the shoulder is 1.3 m up."""
HIP = 0.05
"""Height of every hip over the harness line."""
FRONT, HIND = -0.42, 0.48
"""Where the hips lie along y."""
LEGS = {"front left": 0.25, "front right": 0.5, "hind left": 0.75, "hind right": 1.0}
"""The deer's own left, which is +x."""
TRACE = 2.0


class Aloft(Asset):
    """Near level only: it is one thing in the sky, never swapped."""

    def save(self, picture: int = 2048) -> None:
        self.far.box((0, 0, 0), (0.01, 0.01, 0.01), "paint")
        super().save(picture)
        col, note = bpy.data.collections[self.name], KIT / f"{self.name}.json"
        bpy.data.objects.remove(col.objects[f"{self.name}.far"])
        bpy.data.libraries.write(str(KIT / f"{self.name}.blend"), {col}, fake_user=True, compress=True)
        info = json.loads(note.read_text())
        del info["triangles"]["far"]
        note.write_text(json.dumps(info))


def belt(m: Fine, c: Sculpt, middle: Vec, tilt: float, r: float, mat: str, tint: tuple[float, ...], n: int = 14, sides: int = 4, off: float = 0.004) -> Array:
    """A strap all round a body, in a plane across it that leans by `tilt` degrees."""
    t = np.radians(tilt)
    pts = []
    for a in np.linspace(0, 2 * np.pi, n + 1):
        d = np.array([np.sin(a), np.cos(a) * np.cos(t), np.cos(a) * np.sin(t)])
        pts.append(c.skin(middle, d, 0.6) + d * off)
    p = blender(np.array(pts))
    m.tube(p, r, mat, sides, tint, caps=False)
    return p


def bell(m: Fine, at: Array, r: float) -> None:
    m.lathe([(0, -r), (r * 0.8, -r * 0.55), (r, 0.0), (r * 0.65, r * 0.7), (0, r)], "metal", 6, tuple(at), plain("#c99a3a", "metal"))


def sky_deer() -> Asset:
    a = Aloft("sky_deer")
    a.near = Fine()
    m = a.near
    c = Sculpt((-0.36, -0.5, -1.0), (0.36, 0.8, 1.5), 0.0145)
    c.blob((0, 0.04, 0.33), (0.215, 0.285, 0.3), k=0.05)
    c.blob((0, 0.05, -0.08), (0.225, 0.25, 0.46), k=0.08)
    c.blob((0, 0.11, -0.47), (0.185, 0.215, 0.25), k=0.08)
    c.blob((0, 0.25, 0.28), (0.1, 0.1, 0.24), k=0.08)
    for s in (-1, 1):  # Haunch and shoulder.
        c.blob((s * 0.115, 0.0, -0.5), (0.105, 0.23, 0.17), k=0.06)
        c.blob((s * 0.12, 0.0, 0.4), (0.09, 0.18, 0.13), k=0.06)
    c.limb([(0, 0.14, 0.46, 0.19), (0, 0.22, 0.72, 0.15), (0, 0.36, 0.93, 0.105)], 0.08)
    mane = c.limb([(0, -0.13, 0.54, 0.1), (0, -0.07, 0.74, 0.105), (0, 0.1, 0.89, 0.075)], 0.06)
    tail = c.limb([(0, 0.24, -0.66, 0.045), (0, 0.23, -0.78, 0.055), (0, 0.15, -0.87, 0.02)], 0.03)
    c.push((0, 0.45, 1.03), clay.rotation(pitch=-20))
    c.blob((0, 0, 0), (0.08, 0.088, 0.11), k=0.04)
    c.limb([(0, -0.01, 0.07, 0.07), (0, -0.04, 0.2, 0.054), (0, -0.05, 0.31, 0.056)], 0.03)
    for s in (-1, 1):
        c.limb([(s * 0.06, 0.04, -0.04, 0.022), (s * 0.13, 0.045, -0.08, 0.036), (s * 0.19, 0.03, -0.11, 0.01)], 0.02)
    nose = ball(c.world((0, -0.04, 0.36)), 0.045)
    root = [c.world((s * 0.045, 0.07, -0.02)) for s in (-1, 1)]
    c.pop()
    fur, pale, dark = (np.array(rgb(x, "cloth_plain")) for x in ("#6b5341", "#c4b6a0", "#33271f"))

    def coat(p: Array, n: Array, tint: Array, tags: list[str]) -> Array:
        """Brown above, pale mane, belly and rump, dark along the shins; no edges, so it costs nothing."""
        k = np.clip(1.1 - mane(p) / 0.09, 0, 1) + np.clip((-0.08 - p[:, 1]) / 0.1, 0, 1) * 0.6 + np.clip(1 - tail(p) / 0.09, 0, 1)
        k = np.clip(k, 0, 1)[:, None]
        out = fur * (1 - k) + pale * k
        j = np.clip(-nose(p) / 0.02 + 0.6, 0, 1)[:, None]
        return out * (1 - j) + dark * j
    f = c.field()
    lay(m, f, 900, "cloth_plain", fur, wash=coat)

    shin = lambda p, n, tint, tags: fur + (dark - fur) * np.clip((-0.15 - p[:, 1]) / 0.35, 0, 1)[:, None]
    for name, alpha in LEGS.items():
        s = 1 if "left" in name else -1
        x, z = s * 0.125, -(FRONT if "front" in name else HIND)
        q = Sculpt((x - 0.16, -HOOF - 0.03, z - 0.32), (x + 0.16, HIP + 0.16, z + 0.26), 0.011)
        if "front" in name:
            q.limb([(x, HIP, z, 0.08), (x, -0.18, z - 0.01, 0.062), (x, -0.42, z + 0.035, 0.042), (x, -0.64, z - 0.01, 0.031), (x, -0.83, z - 0.03, 0.034)], 0.02)
            foot = (x, -0.895, z - 0.012)
        else:
            q.limb([(x * 0.85, HIP, z, 0.085), (x, -0.16, z + 0.04, 0.085), (x, -0.39, z - 0.11, 0.046), (x, -0.64, z - 0.075, 0.032), (x, -0.83, z - 0.06, 0.035)], 0.02)
            foot = (x, -0.895, z - 0.04)
        q.limb([(foot[0], foot[1] + 0.03, foot[2] - 0.01, 0.036), (foot[0], foot[1] - 0.03, foot[2] + 0.055, 0.046)], 0.015)
        lay(m, q.field(), 170, "cloth_plain", fur, wash=shin, wear=alpha)

    # Antlers: back and out from the brow, then up and forward again, tines on the front edge, a shovel over the face.
    horn = plain("#8d7a62", "cloth_plain")
    for s, r0 in zip((-1, 1), root):
        beam = clay.smooth([(*(r0 - (0, 0.03, 0)), 0.026), (r0[0] + s * 0.11, r0[1] + 0.13, r0[2] - 0.17, 0.024), (r0[0] + s * 0.27, r0[1] + 0.36, r0[2] - 0.25, 0.022), (r0[0] + s * 0.34, r0[1] + 0.62, r0[2] - 0.12, 0.02),
                            (r0[0] + s * 0.27, r0[1] + 0.8, r0[2] + 0.1, 0.01)], 9)
        m.tube(blender(beam[:, :3]), beam[:, 3], "cloth_plain", 5, horn, caps=False)
        for i, d, long in ((1, (s * 0.02, 0.12, 0.3), 1.0), (4, (s * 0.12, 0.13, -0.12), 0.7), (6, (s * 0.03, 0.12, -0.17), 1.0), (7, (s * 0.04, 0.2, -0.05), 1.0)):
            b = beam[i, :3]
            m.tube(blender(np.array([b, b + np.array(d) * 0.55 * long + (0, 0.02, 0), b + np.array(d) * long])), [0.018, 0.017, 0.006], "cloth_plain", 4, horn, caps=False)
        b = beam[8, :3]
        for d in ((s * -0.03, 0.05, 0.15), (s * 0.02, 0.16, 0.05)):
            m.tube(blender(np.array([b - np.array(d) * 0.1, b + np.array(d)])), [0.015, 0.005], "cloth_plain", 4, horn, caps=False)

    red = plain("#7d1d1a", "cloth_plain")
    ring = belt(m, c, (0, 0.06, 0.47), 28, 0.019, "cloth_plain", red, 12)
    girth = belt(m, c, (0, 0.06, 0.0), 0, 0.017, "cloth_plain", red, 12)
    for i in (3, 4, 5, 6, 7, 8, 9):
        bell(m, ring[i] + (0, -0.018, -0.028), 0.027)
    for i in (4, 6, 8):
        bell(m, girth[i] + (0, 0, -0.024), 0.022)
    for s in (-1, 1):  # Traces: collar to girth, and back to whoever comes behind.
        m.tube([(s * 0.215, -0.47, 0.03), (s * 0.225, -0.2, 0.0), (s * 0.225, 0.3, 0.0), (s * 0.225, TRACE, 0.0)], 0.0085, "rubber", 3, plain("#2a1d16", "rubber"), caps=False)
    return a


def curl(at: Vec, r: float, turns: float, start: float, n: int, way: int = 1, shrink: float = 0.25) -> Array:
    """A volute in the plane of y and z, page axes, ending in its eye."""
    t = np.linspace(0, 1, n)
    a, q = start + way * t * turns * 2 * np.pi, r * (1 - (1 - shrink) * t**0.8)
    return np.stack([np.full(n, at[0]), at[1] + q * np.sin(a), at[2] + q * np.cos(a)], -1)


def sky_sleigh() -> Asset:
    a = Aloft("sky_sleigh")
    a.near = Fine()
    m = a.near
    rng = np.random.default_rng(24)
    # The tub, by its side view (z, y): a dash that rolls forward, a low place to climb in, a high back that rolls out.
    side = [(-0.36, 0.33), (-0.42, 0.45), (-0.58, 0.47), (-0.72, 0.33), (-0.84, 0.12), (-1.05, -0.01), (-1.3, 0.0), (-1.6, 0.14), (-1.95, 0.4), (-2.3, 0.63), (-2.62, 0.75), (-2.86, 0.7), (-2.93, 0.56), (-2.83, 0.5),
            (-2.72, 0.2), (-2.56, -0.12), (-2.3, -0.31), (-1.8, -0.36), (-1.2, -0.35), (-0.86, -0.26), (-0.66, -0.06), (-0.54, 0.18), (-0.47, 0.28)]
    loop = clay.smooth([*side[-2:], *side, *side[:2]], 6 * (len(side) + 3) + 1)[6 * 2 : 6 * (len(side) + 2)]
    hole = [(-0.8, 1.0), (-0.78, 0.35), (-0.92, -0.08), (-1.15, -0.27), (-2.25, -0.25), (-2.47, -0.06), (-2.64, 0.24), (-2.74, 0.56), (-2.74, 1.0)]
    wide = lambda y, z: (0.5 + 0.13 * np.clip((y + 0.3) / 0.9, 0, 1.2)) * (1 - 0.3 * np.clip((z + 1.2) / 0.8, 0, 1) ** 1.5) + 0.05 * np.sin(np.clip((y + 0.36) / 0.7, 0, 1) * np.pi)
    c = Sculpt((-0.76, -0.45, -3.02), (0.76, 0.86, -0.28), 0.018)
    ax = [v.ravel() for v in c.axes()]
    zz, yy = np.meshgrid(ax[2], ax[1])
    flat = np.stack([np.zeros(zz.size), yy.ravel(), zz.ravel()], -1)
    out, in_ = (np.concatenate([inside(q)(x) for x in np.array_split(flat, 20)]).reshape(zz.shape) for q in (loop, hole))
    x = np.abs(ax[0])[:, None, None]
    w = wide(yy, zz)
    solid = np.maximum(out[None], (x - w[None]) * 0.95)
    c.f = clay.blur(np.maximum(solid, -np.maximum(in_[None], x - w[None] + 0.05)).astype(np.float32), 1)
    tub = c.field()
    red, gold = rgb("#6e1a18", "paint"), plain("#c79a3e", "metal")
    lay(m, tub, 1150, "paint", red, wash=lambda p, n, t, g: t * (0.75 + 0.35 * np.clip((p[:, 1] + 0.35) / 0.8, 0, 1))[:, None])
    # Gilding: along the rim of both sides, and two volutes and a leaf on each.
    rim = np.array(loop)
    for s in (-1, 1):
        p = np.stack([s * (wide(rim[:, 1], rim[:, 0]) + 0.004), rim[:, 1], rim[:, 0]], -1)
        m.tube(blender(np.vstack([p, p[:1]])[::4]), 0.021, "metal", 3, gold, caps=False)
        for at, r, turns, start, way in (((-0.02, -2.32), 0.24, 1.6, 0.4, 1), ((-0.13, -1.72), 0.15, 1.5, 0.3, -1), ((0.02, -0.92), 0.12, 1.4, 2.8, 1)):
            q = curl((0, at[0] + 0.12, at[1]), r, turns, start, 15, way)
            q[:, 0] = s * (wide(q[:, 1], q[:, 2]) + 0.006)
            m.tube(blender(q), np.linspace(0.021, 0.012, 15), "metal", 3, gold, caps=False)
    for z in (-1.4, -2.0):  # Ribs under the floor, as seen from below.
        m.box((-0.52, -z - 0.04, -0.40), (0.52, -z + 0.04, -0.33), "wood_raw", (0.35, 0.28, 0.22, 0))
    # Runners: steel on ash, sweeping up in front into a curl that stands clear of the dash.
    ash, iron = plain("#8a5a2c", "paint"), plain("#5a5c60", "metal")
    for s in (-1, 1):
        x0 = s * 0.47
        run = clay.smooth([(x0, -0.7, -3.08), (x0, -0.74, -2.7), (x0, -0.75, -1.6), (x0, -0.74, -0.75), (x0, -0.62, -0.28), (x0, -0.32, 0.0), (x0, 0.02, 0.03)], 16)
        tip = curl((x0, 0.05, -0.17), 0.2, 1.35, 0.0, 16, 1, 0.22)
        line = np.vstack([run[:-1], tip])
        m.tube(blender(line), np.r_[np.full(len(run) - 1, 0.034), np.linspace(0.034, 0.018, 16)], "paint", 5, ash)
        m.tube(blender(run[:13] - (0, 0.034, 0)), 0.018, "metal", 3, iron)
        m.lathe([(0, -0.05), (0.045, -0.025), (0.045, 0.025), (0, 0.05)], "metal", 8, tuple(blender(tip[-1])), gold)
        for z, lean in ((-2.45, -0.16), (-1.72, 0.0), (-1.05, 0.16)):  # Bent knees between runner and floor.
            for d in (-1, 1):
                m.tube(blender(clay.smooth([(x0, -0.72, z + d * 0.2 + lean), (x0, -0.55, z + d * 0.07), (x0 * 0.96, -0.32, z + d * 0.04)], 4)), 0.022, "paint", 4, ash, caps=False)
        m.tube(blender(np.array([(x0, -0.55, -2.45), (x0, -0.55, -1.05)])), 0.016, "paint", 4, ash)
    for z in (-2.45, -1.72, -1.05):
        m.tube(blender(np.array([(-0.47, -0.55, z), (0.47, -0.55, z)])), 0.02, "paint", 5, ash, caps=False)
    m.tube([(-0.47, 0.02, -0.02), (0.47, 0.02, -0.02)], 0.022, "paint", 5, ash)

    # The sack, heaped over the back, its neck tied, square things pushing out from inside.
    c = Sculpt((-0.72, -0.1, -3.2), (0.72, 1.75, -1.85), 0.021)
    c.blob((0, 0.42, -2.3), (0.5, 0.48, 0.34), k=0.1)
    c.blob((0.06, 0.8, -2.5), (0.5, 0.42, 0.44), k=0.12)
    c.blob((-0.15, 0.95, -2.72), (0.32, 0.25, 0.28), k=0.1)
    for at, half, turn in (((0.3, 0.86, -2.34), (0.19, 0.16, 0.14), (25, 20, 30)), ((-0.3, 0.95, -2.42), (0.15, 0.2, 0.15), (-30, 15, -18)), ((0.18, 1.05, -2.72), (0.17, 0.13, 0.17), (50, -20, 10)), ((-0.12, 1.0, -2.84), (0.17, 0.13, 0.1), (10, 30, 25))):
        c.block(at, half, clay.rotation(*turn), 0.03, 0.09)
    neck = [(0.02, 1.08, -2.5, 0.24), (0.05, 1.28, -2.54, 0.1), (0.07, 1.37, -2.55, 0.075), (0.1, 1.48, -2.58, 0.13), (0.12, 1.56, -2.6, 0.15)]
    c.limb(neck, 0.05)
    x, y, z = (np.broadcast_to(v, c.shape) for v in c.axes())
    around = np.arctan2(x - 0.07, z + 2.55)
    c.f = (c.f + 0.022 * (1 - np.abs(np.sin(around * 5 + 0.7 * np.sin(y * 7)))) * np.clip((y - 0.9) / 0.35, 0, 1)).astype(np.float32)
    lay(m, c.field(), 800, "cloth_plain", rgb("#6d5230", "cloth_plain"), wash=lambda p, n, t, g: t * (0.72 + 0.4 * np.clip(n[:, 1] * 0.5 + 0.5, 0, 1))[:, None])
    m.push(tuple(blender((0.065, 1.34, -2.548))), pitch=6, roll=4)
    m.lathe([(0.085, -0.02), (0.11, 0.0), (0.085, 0.02)], "cloth_plain", 9, tint=plain("#8f1d1b", "cloth_plain"))
    m.pop()
    # Two parcels and a rocking horse's worth of shape that would not go in.
    for at, half, yaw, col, tie in (((-0.42, 2.18, 0.72), (0.15, 0.13, 0.13), 20, "#2f5a34", "#c9a24a"), ((0.44, 2.2, 0.62), (0.12, 0.16, 0.1), -14, "#2c4678", "#d8d2c4")):
        m.push(at, yaw=yaw, roll=8)
        h = np.array(half)
        m.box(tuple(-h), tuple(h), "paper", plain(col, "paper"))
        m.box((-0.018, -h[1] - 0.004, -h[2] - 0.004), (0.018, h[1] + 0.004, h[2] + 0.004), "paper", plain(tie, "paper"))
        m.box((-h[0] - 0.004, -0.018, -h[2] - 0.004), (h[0] + 0.004, 0.018, h[2] + 0.004), "paper", plain(tie, "paper"))
        m.pop()

    # Whoever drives: a broad back, collar up to a hat blown flat by the wind; from in front there is only collar and beard.
    c = Sculpt((-0.56, -0.12, -2.3), (0.56, 1.5, -0.95), 0.0165)
    c.blob((0, 0.42, -1.78), (0.33, 0.4, 0.28), k=0.08)
    c.blob((0, 0.74, -1.78), (0.35, 0.2, 0.235), k=0.1)
    c.blob((0, 0.16, -1.5), (0.4, 0.17, 0.42), k=0.1)
    for s in (-1, 1):
        c.limb([(s * 0.3, 0.76, -1.76, 0.13), (s * 0.39, 0.5, -1.58, 0.125), (s * 0.22, 0.43, -1.25, 0.09)], 0.05)
    cuffs = [c.limb([(s * 0.235, 0.435, -1.28, 0.108), (s * 0.215, 0.43, -1.235, 0.108)], 0.01) for s in (-1, 1)]
    mitts = [c.blob((s * 0.19, 0.42, -1.13), (0.07, 0.065, 0.095), k=0.01) for s in (-1, 1)]
    head = c.blob((0, 1.04, -1.7), (0.15, 0.16, 0.155), k=0.04)
    collar = c.ring((0, 0.9, -1.74), (0.17, 0.15), (0.09, 0.075), clay.rotation(pitch=14), k=0.03)
    beard = c.limb([(0.0, 1.0, -1.6, 0.115), (0.03, 0.86, -1.52, 0.115), (0.07, 0.7, -1.5, 0.05)], 0.03)
    c.limb([(0, 1.14, -1.73, 0.145), (0.0, 1.27, -1.82, 0.11), (0.02, 1.3, -1.98, 0.07), (0.04, 1.22, -2.12, 0.04)], 0.02)
    brim = c.ring((0, 1.12, -1.7), (0.135, 0.14), (0.045, 0.042), clay.rotation(pitch=12), k=0.01)
    tuft = c.blob((0.045, 1.17, -2.16), 0.062, k=0.01)
    white: Fn = either(*(grown(g, 0.006) for g in (*cuffs, collar, beard, brim, tuft)))
    rug = every(between(1, -1, 0.31), lambda p: -1.62 - p[:, 2])
    coats = [Coat(rug, "cloth_plain", rgb("#33422f", "cloth_plain"), 0.06), Coat(every(grown(head, 0.004), lambda p: p[:, 1] - 1.1), "cloth_plain", rgb("#231a16", "cloth_plain"), 0.05), Coat(white, "wool", rgb("#d6cfc0", "wool"), 0.04),
             Coat(either(*(grown(g, 0.004) for g in mitts)), "cloth_plain", rgb("#2a2320", "cloth_plain"), 0.04)]
    lay(m, c.field(), 1250, "cloth_plain", rgb("#83201c", "cloth_plain"), coats)

    # Reins: from the mittens over the dash to where the traces begin.
    for s in (-1, 1):
        q = clay.smooth([(s * 0.19, 0.42, -1.04), (s * 0.18, 0.44, -0.75), (s * 0.2, 0.36, -0.4), (s * 0.225, 0.12, 0.0), (s * 0.225, 0.08, 0.5)], 12)
        m.tube(blender(q), 0.0095, "rubber", 3, plain("#2a1d16", "rubber"), caps=False)
        m.tube([(s * 0.225, -0.35, 0.0), (s * 0.225, 0.0, 0.0), (s * 0.3, 0.4, -0.18)], 0.012, "rubber", 3, plain("#2a1d16", "rubber"), caps=False)

    # A storm lantern swings from a crook at the back corner, on the driver's left.
    pole = clay.smooth([(0.5, -0.1, -2.2), (0.6, 0.6, -2.12), (0.64, 1.3, -2.05), (0.66, 1.56, -1.93), (0.67, 1.6, -1.76), (0.67, 1.5, -1.66)], 16)
    m.tube(blender(pole), 0.017, "wood_raw", 5, (0.4, 0.3, 0.2, 0))
    m.push(tuple(blender(pole[-1])), pitch=-9)
    tin = plain("#3c3a36", "metal")
    m.tube([(0, 0, 0.0), (0, 0, -0.05)], 0.006, "metal", 4, tin)
    m.lathe([(0.015, -0.05), (0.05, -0.085), (0.062, -0.1), (0.0, -0.1)][::-1], "metal", 8, tint=tin)
    m.lathe([(0.03, -0.265), (0.052, -0.22), (0.052, -0.16), (0.036, -0.1)], "lit", 8, tint=(1.0, 0.45, 0.12, 0.62))
    m.lathe([(0.0, -0.31), (0.062, -0.31), (0.062, -0.27), (0.03, -0.262)], "metal", 8, tint=tin)
    for t in np.arange(4) * np.pi / 2:
        m.tube([(0.06 * np.cos(t), 0.06 * np.sin(t), -0.29), (0.062 * np.cos(t), 0.062 * np.sin(t), -0.1)], 0.004, "metal", 3, tin, caps=False)
    a.lamp("figure", (0, 0, -0.19), 0.25, (1.0, 0.42, 0.10), 0.05)
    m.pop()
    del rng
    return a


ASSETS = [sky_deer, sky_sleigh]
