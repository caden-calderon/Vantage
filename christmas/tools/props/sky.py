"""What passes over, high up: one reindeer in harness, and the sleigh with whoever drives it. Seen from far below and the side, at night, by eye never for certain; through twelve times zoom it has to hold.

Both fly toward -y and have their origin on the harness line, the height at which the traces run from collar to sleigh. Deer: origin at the girth. Sleigh: origin where the traces meet it, all else lies
behind (+y). Everything moves by bones, which src/world/omen.ts turns: each corner says which two it hangs on and how much on the second. The first one's number is the alpha of `tint`, the second's is u of
`tile`, its share is v; the page lays no texture on what is up there. Where the bones turn (page axes: x its left, y up, z ahead) stands in both files: PIVOTS here, JOINTS there.
All colours are tints of `paint`, whatever the material says, since the page knows only one here.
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
    blender,
    clay,
    either,
    every,
    grown,
    inside,
    lay,
    np,
    rgb,
)

TORSO, RUMP, NECK, HEAD = range(4)
FORE, HIND = (4, 7), (10, 14)
"""First bone of each leg, left (+x) and right. Fore: shoulder to knee, shank, foot; hind: thigh, shin, shank, foot."""
TRACE, REIN, YOKE = 18, 19, 20
"""Not of this deer: where its traces and reins end on whoever comes behind, and the place halfway to the one beside it."""
APART = 2.45
"""From one deer to the next behind it."""
PIVOTS = {
    RUMP: (0, 0.12, -0.2), NECK: (0, 0.16, 0.46), HEAD: (0, 0.35, 0.95),
    FORE[0]: (0.115, 0.08, 0.4), FORE[0] + 1: (0.12, -0.5, 0.4), FORE[0] + 2: (0.12, -0.79, 0.395),
    HIND[0]: (0.105, 0.12, -0.5), HIND[0] + 1: (0.115, -0.17, -0.4), HIND[0] + 2: (0.12, -0.44, -0.71), HIND[0] + 3: (0.12, -0.79, -0.675),
}
"""Of the left; the right is its mirror image."""
RING, HOOK = (0.215, 0.2, 0.43), (0.232, 0.0, 0.44)
"""Where reins and traces hang on the collar."""
Rig = tuple[Array, Array, Array]
"""For each corner: a bone, another, and how much it hangs on the second."""


def ease(x: Array, a: float, b: float) -> Array:
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def hung(a: int, b: int | None = None, share: float | Array = 0.0) -> Fn:
    """A rig for things that hang on the same two bones all over."""
    return lambda p: (np.full(len(p), a), np.full(len(p), a if b is None else b), np.broadcast_to(np.asarray(share, float), len(p)))  # type: ignore[return-value]


Tint = tuple[float, ...]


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


class Rigged(Fine):
    """A mesh whose corners know their bones."""

    def rig(self, first: int, fn: Fn) -> None:
        """Hangs every face from number `first` on, by its corners' places in page axes."""
        if first == len(self.faces):
            return
        v = np.vstack(self.verts)
        long = [len(f) for f in self.faces[first:]]
        p = v[np.concatenate([np.array(f) for f in self.faces[first:]])]
        a, b, w = fn(np.stack([p[:, 0], p[:, 2], -p[:, 1]], -1))
        at = 0
        for i, n in zip(range(first, len(self.faces)), long):
            s = slice(at, at + n)
            self.tints[i] = np.concatenate([np.asarray(self.tints[i])[:, :3], a[s, None] / 255], 1)
            self.uvs[i] = np.stack([b[s], w[s]], -1)
            at += n

    def hose(self, rings: Array, sides: int, tint: Tint, tip: bool = False) -> None:
        """A limb lying mostly along y: rows of x, y, z, half width, half depth (page axes)."""
        t = np.arange(sides + 1) / sides * 2 * np.pi
        d = np.gradient(rings[:, :3], axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        side = np.array([1.0, 0, 0])
        rows = []
        for (x, y, z, rx, rz), k in zip(rings, d):
            u = side - k * (side @ k)
            u /= np.linalg.norm(u)
            w = np.cross(k, u)
            rows.append(np.array([x, y, z]) + rx * np.cos(t)[:, None] * u + rz * np.sin(t)[:, None] * w)
        n = sides + 1
        f = [(i * n + k, i * n + k + 1, (i + 1) * n + k + 1, (i + 1) * n + k) for i in range(len(rows) - 1) for k in range(sides)]
        v = blender(np.vstack(rows))
        self.add(v, f, "paint", tint, smooth=True)
        if tip:
            self.add(v[-n:-1], [range(sides)], "paint", tint)


def hue(color: str) -> tuple[float, ...]:
    return (*rgb(color, "paint"), 0.0)


def belt(c: Sculpt, middle: Vec, tilt: float, n: int = 14, off: float = 0.006) -> Array:
    """The way of a strap all round a body, in a plane across it that leans by `tilt` degrees. Page axes."""
    t = np.radians(tilt)
    pts = []
    for a in np.linspace(0, 2 * np.pi, n + 1):
        d = np.array([np.sin(a), np.cos(a) * np.cos(t), np.cos(a) * np.sin(t)])
        pts.append(c.skin(middle, d, 0.6) + d * off)
    return np.array(pts)


def bell(m: Fine, at: Array, r: float) -> None:
    m.lathe([(0, -r), (r * 0.9, -r * 0.45), (r * 0.8, r * 0.5), (0, r)], "metal", 5, tuple(blender(at)), hue("#c99a3a"))


def flesh(p: Array, legs: float = 1.0) -> Rig:
    """How body, neck and head hang on their bones: long soft ways from one to the next, so that nothing ever tears."""
    x, y, z = p.T
    a, b, w = np.full(len(p), TORSO), np.full(len(p), TORSO), np.zeros(len(p))
    back = z < 0.02
    b[back], w[back] = RUMP, ease(-z[back], -0.02, 0.32)
    lo, hi = np.array(PIVOTS[NECK])[1:], np.array(PIVOTS[HEAD])[1:]
    along = (np.stack([y, z], -1) - lo) @ (hi - lo) / ((hi - lo) @ (hi - lo))
    # The mane hangs from the neck, whatever is under it.
    along = np.where(z > 0.42, along, -1)
    fore = along > -0.25
    b[fore], w[fore] = NECK, ease(along[fore], -0.25, 0.4)
    skull = along > 0.72
    a[skull], b[skull], w[skull] = NECK, HEAD, ease(along[skull], 0.78, 1.06)
    # Shoulder and haunch go along with the leg under them, less and less upward and toward the middle. A strap over them does not.
    for s in (0, 1):
        side = np.where(s == 0, x, -x)
        arm = legs * ease(-y, -0.2, 0.16) * ease(side, 0.01, 0.1) * (1 - ease(np.abs(z - 0.37), 0.1, 0.24))
        on = (arm > 0.01) & (arm > w) & (z > 0.05)
        a[on], b[on], w[on] = TORSO, FORE[s], arm[on]
        ham = legs * ease(-y, -0.26, 0.13) * ease(side, 0.0, 0.09) * ease(-z, 0.2, 0.42)
        on = (ham > 0.01) & (z < -0.2)
        a[on], b[on], w[on] = RUMP, HIND[s], ham[on]
    return a, b, w


def limb(first: int, turns: Vec, soft: float = 0.07) -> Fn:
    """A leg: bone after bone, each taking over round the height at which it turns."""
    def fn(p: Array) -> Rig:
        y = p[:, 1]
        a, b, w = np.full(len(p), first), np.full(len(p), first), np.zeros(len(p))
        for i, at in enumerate(turns):
            on = y < at + soft
            a[on], b[on], w[on] = first + i, first + i + 1, ease(-y[on], -at - soft, -at + soft)
        return a, b, w
    return fn


def sky_deer() -> Asset:
    a = Aloft("sky_deer")
    a.near = m = Rigged()
    c = Sculpt((-0.36, -0.52, -1.05), (0.36, 0.82, 1.5), 0.0135)
    # A barrel, deep in front and drawn up behind; withers, loins, a rump that falls away.
    c.blob((0, 0.045, 0.22), (0.21, 0.285, 0.34), k=0.05)
    c.blob((0, 0.065, -0.12), (0.205, 0.225, 0.4), k=0.08)
    c.blob((0, 0.13, -0.46), (0.155, 0.19, 0.27), k=0.08)
    c.blob((0, 0.28, 0.27), (0.07, 0.09, 0.24), k=0.1)
    c.blob((0, -0.09, 0.43), (0.125, 0.16, 0.17), k=0.07)
    for s in (-1, 1):  # Haunch with the thigh under it, shoulder with the upper arm.
        c.blob((s * 0.1, 0.05, -0.51), (0.09, 0.215, 0.17), k=0.06)
        c.limb([(s * 0.106, 0.0, -0.5, 0.13), (s * 0.113, -0.13, -0.45, 0.098), (s * 0.117, -0.24, -0.5, 0.06)], 0.05)
        c.blob((s * 0.115, 0.03, 0.4), (0.082, 0.2, 0.12), k=0.06)
        c.limb([(s * 0.12, -0.05, 0.37, 0.085), (s * 0.12, -0.2, 0.385, 0.06), (s * 0.12, -0.29, 0.395, 0.043)], 0.04)
    # The neck goes out more than up, as theirs does; under it hangs the winter mane in locks.
    c.limb([(0, 0.12, 0.42, 0.19), (0, 0.18, 0.69, 0.152), (0, 0.3, 0.92, 0.11)], 0.08)
    locks = [c.limb([(0, -0.1, 0.55, 0.09), (0, -0.07, 0.72, 0.105), (0, 0.05, 0.88, 0.075)], 0.06)]
    for i, (y, z, long) in enumerate(((-0.13, 0.5, 0.12), (-0.15, 0.58, 0.16), (-0.14, 0.66, 0.17), (-0.11, 0.74, 0.16), (-0.05, 0.82, 0.12))):
        for s in (-1, 1):
            locks.append(c.limb([(s * 0.035, y + 0.05, z, 0.05), (s * (0.045 + 0.01 * (i % 2)), y - long * 0.55, z - 0.02, 0.034), (s * 0.035, y - long, z - 0.055, 0.006)], 0.02))
    mane = either(*locks)
    tail = c.limb([(0, 0.22, -0.68, 0.045), (0, 0.24, -0.79, 0.05), (0, 0.19, -0.88, 0.014)], 0.03)
    c.push((0, 0.375, 1.02), clay.rotation(pitch=-20))
    c.blob((0, 0.005, -0.005), (0.075, 0.085, 0.11), k=0.04)
    c.limb([(0, -0.005, 0.07, 0.068), (0, -0.03, 0.2, 0.05), (0, -0.036, 0.31, 0.05)], 0.03)
    c.blob((0, -0.036, 0.325), (0.054, 0.05, 0.045), k=0.02)
    c.limb([(0, -0.07, 0.02, 0.04), (0, -0.078, 0.16, 0.03), (0, -0.08, 0.28, 0.026)], 0.02)
    for s in (-1, 1):
        c.blob((s * 0.052, 0.024, 0.06), (0.024, 0.02, 0.03), k=0.02)
        c.limb([(s * 0.055, 0.045, -0.045, 0.02), (s * 0.125, 0.06, -0.085, 0.036), (s * 0.19, 0.05, -0.125, 0.007)], 0.02)
    # The nose itself: a berry on the end of the muzzle. The page makes the first deer's shine. (JOINTS in omen.ts knows where it is.)
    nose = c.world((0, -0.018, 0.372))
    muzzle = ball(c.world((0, -0.05, 0.3)), (0.075, 0.075, 0.09))
    eyes = [c.world((s * 0.071, 0.026, 0.066)) for s in (-1, 1)]
    root = [c.world((s * 0.04, 0.068, -0.015)) for s in (-1, 1)]
    bit = [c.world((s * 0.058, -0.045, 0.235)) for s in (-1, 1)]
    cheek = [c.world((s * 0.076, 0.045, -0.03)) for s in (-1, 1)]
    c.pop()
    fur, pale, dark, shin = (np.array(hue(x)[:3]) for x in ("#66503f", "#b5a78f", "#4a3a2f", "#5d4838"))

    def coat(p: Array, n: Array, tint: Array, tags: list[str]) -> Array:
        """Brown above and dark along the back, mane, belly, rump and muzzle pale, as they are in winter; no edges, so it costs nothing."""
        x, y, z = p.T
        k = np.clip(1.15 - mane(p) / 0.07, 0, 1) + ease(-y, 0.05, 0.22) * (0.42 - 0.3 * ease(np.abs(x), 0.09, 0.15) * ease(np.abs(z), 0.2, 0.34)) + np.clip(1.1 - tail(p) / 0.07, 0, 1) + ease(-z, 0.66, 0.74) * ease(y, -0.05, 0.1) * 0.9
        # One lighter stripe where the shoulder ends, a darker one under it.
        k = np.clip(k + 0.22 * np.exp(-(((y - 0.02) / 0.06) ** 2)) * (np.abs(z) < 0.45), 0, 1)[:, None]
        out = (fur * (1 - 0.35 * ease(y, 0.2, 0.34) * (z < 0.5))[:, None]) * (1 - k) + pale * k
        for part, colour in ((ease(-muzzle(p), -0.012, 0.01), pale * 0.8), (ease(-y, 0.1, 0.27) * ease(np.abs(x), 0.03, 0.08) * np.maximum(ease(-z, 0.24, 0.4), ease(z, 0.22, 0.3) * ease(-z, -0.54, -0.46)), shin)):
            out = out * (1 - part[:, None]) + colour * part[:, None]
        return out
    first = len(m.faces)
    lay(m, c.field(), 1270, "paint", fur, wash=coat)
    m.rig(first, flesh)

    def hair(y: Array) -> Array:
        """Darker down the shank, and a pale sock over the hoof."""
        sock = ease(-y, 0.74, 0.8)[:, None]
        return (shin + (dark - shin) * ease(-y, 0.2, 0.5)[:, None]) * (1 - sock) + pale * sock
    for left, (front, hind) in enumerate(zip(FORE, HIND)):
        s = 1 if left == 0 else -1
        for first_, turns, rows in (
            (front, (-0.5, -0.79), [(0.12, -0.16, 0.385, 0.05, 0.062), (0.12, -0.28, 0.395, 0.042, 0.052), (0.12, -0.39, 0.4, 0.031, 0.037), (0.12, -0.455, 0.402, 0.031, 0.036), (0.12, -0.5, 0.404, 0.033, 0.038), (0.12, -0.55, 0.4, 0.027, 0.03),
                                   (0.12, -0.65, 0.396, 0.022, 0.025), (0.12, -0.745, 0.394, 0.022, 0.026), (0.12, -0.79, 0.392, 0.028, 0.034), (0.12, -0.84, 0.402, 0.027, 0.03), (0.12, -0.885, 0.415, 0.03, 0.032)]),
            (hind, (-0.17, -0.44, -0.79), [(0.112, -0.08, -0.46, 0.07, 0.115), (0.115, -0.17, -0.455, 0.06, 0.1), (0.117, -0.26, -0.525, 0.045, 0.07), (0.119, -0.345, -0.615, 0.031, 0.047), (0.12, -0.4, -0.682, 0.028, 0.044), (0.12, -0.445, -0.71, 0.03, 0.043),
                                          (0.12, -0.5, -0.705, 0.027, 0.033), (0.12, -0.62, -0.69, 0.023, 0.026), (0.12, -0.745, -0.678, 0.023, 0.026), (0.12, -0.79, -0.674, 0.028, 0.034), (0.12, -0.84, -0.66, 0.027, 0.03), (0.12, -0.885, -0.645, 0.03, 0.032)]),
        ):
            q = np.array(rows) * (s, 1, 1, 1, 1)
            first = len(m.faces)
            m.hose(q, 7, hue("#3f2f26"))
            # The hoof is cloven: two toes, spread a little, and the two dewclaws behind them.
            x, _, z = q[-1, :3]
            for t in (-1, 1):
                toe = np.array([(x + t * 0.017, -0.868, z - 0.005, 0.019, 0.03), (x + t * 0.023, -0.92, z + 0.022, 0.025, 0.042), (x + t * 0.027, -0.95, z + 0.045, 0.021, 0.045)])
                m.hose(toe, 5, hue("#120e0c"), tip=True)
                m.hose(np.array([(x + t * 0.02, -0.83, z - 0.035, 0.012, 0.012), (x + t * 0.026, -0.868, z - 0.052, 0.005, 0.005)]), 3, hue("#120e0c"))
            v = np.vstack(m.verts)
            for i in range(first, len(m.faces)):
                if m.tints[i][0, 0] > hue("#120e0c")[0] + 1e-6:
                    m.tints[i] = np.concatenate([hair(v[list(m.faces[i]), 2]), np.zeros((len(m.faces[i]), 1))], 1)
            m.rig(first, limb(first_, turns, 0.055))

    # Antlers: out and back from the brow, up in a wide bow and forward again; a brow tine flat over the face, one above it, one behind, and a hand of points at the top.
    first, horn = len(m.faces), hue("#9a866c")
    for s, r0 in zip((-1, 1), root):
        beam = clay.smooth([(*(r0 - (0, 0.03, 0)), 0.026), (r0[0] + s * 0.1, r0[1] + 0.13, r0[2] - 0.18, 0.023), (r0[0] + s * 0.25, r0[1] + 0.37, r0[2] - 0.27, 0.021), (r0[0] + s * 0.33, r0[1] + 0.63, r0[2] - 0.13, 0.02),
                            (r0[0] + s * 0.27, r0[1] + 0.82, r0[2] + 0.1, 0.012)], 11)
        m.tube(blender(beam[:, :3]), beam[:, 3], "paint", 5, horn, caps=False)
        brow = 1.0 if s < 0 else 0.62  # Only one side grows its shovel wide.
        for i, d, long, r in ((1, (s * -0.02, 0.1, 0.3), brow, 0.018), (2, (s * 0.07, 0.16, 0.24), 0.95, 0.017), (5, (s * 0.07, 0.03, -0.17), 0.8, 0.015), (7, (s * 0.02, 0.13, -0.15), 1.0, 0.016), (8, (s * 0.05, 0.2, -0.04), 1.0, 0.016), (9, (s * -0.02, 0.18, 0.05), 0.9, 0.014),
                              (10, (s * -0.05, 0.07, 0.15), 0.9, 0.012)):
            b, d = beam[i, :3], np.array(d) * long
            m.tube(blender(np.array([b, b + d * 0.55 + (0, -0.02, 0), b + d])), [r, r * 0.85, 0.003], "paint", 3, horn, caps=False)
        b = beam[1, :3] + np.array((s * -0.02, 0.1, 0.3)) * brow * 0.6
        for d in ((0.0, 0.1, 0.07), (0.0, -0.05, 0.11)):
            m.tube(blender(np.array([b, b + np.array(d) * brow])), [0.015, 0.003], "paint", 4, horn, caps=False)
    m.rig(first, hung(HEAD))

    # Eyes, and the nose: `lit`, by which the page knows it.
    first = len(m.faces)
    for e in eyes:
        m.lathe([(0, -0.014), (0.012, -0.006), (0.012, 0.006), (0, 0.014)], "paint", 5, tuple(blender(e)), hue("#0c0806"))
    r = 0.031
    m.lathe([(r * np.sin(t), -r * np.cos(t)) for t in np.linspace(0, np.pi, 6)], "lit", 8, tuple(blender(nose)), hue("#2a1a16"))
    m.rig(first, hung(HEAD))

    # Harness. Collar round the foot of the neck, girth, a strap along the back between them; bells on both.
    red, hide = hue("#8a1f1a"), hue("#2e1c12")
    ring, girth = belt(c, (0, 0.06, 0.45), -26, 14, 0.008), belt(c, (0, 0.06, 0.0), 0, 14, 0.012)
    first = len(m.faces)
    m.tube(blender(ring), 0.024, "paint", 5, red, caps=False)
    m.tube(blender(girth), 0.016, "paint", 4, red, caps=False)
    m.tube(blender(np.array([ring[0], c.skin((0, 0.1, 0.25), (0, 1, 0)) + (0, 0.008, 0), girth[0]])), 0.013, "paint", 4, red, caps=False)
    for i in (4, 5, 6, 8, 9, 10):
        bell(m, ring[i] + (0, -0.026, 0.026), 0.025)
    m.rig(first, lambda p: flesh(p, 0.0))
    # What hangs on the collar's rings moves with the body and not with the skin.
    first = len(m.faces)
    for s in (-1, 1):
        for p, r in ((RING, 0.022), (HOOK, 0.026)):
            m.lathe([(r * 0.8, -0.007), (r * 1.25, 0.0), (r * 0.8, 0.007)], "metal", 7, tuple(blender(np.array(p) * (s, 1, 1))), hue("#b98d38"))
    m.rig(first, hung(TORSO))
    # Halter: over the nose, up the cheeks, round behind the ears.
    first = len(m.faces)
    hoop = lambda at, rx, ry, n: [np.array(at) + (rx * np.cos(t), ry * np.sin(t) * np.cos(0.38), ry * np.sin(t) * np.sin(0.38)) for t in np.linspace(0, 2 * np.pi, n + 1)]
    mid = (bit[0] + bit[1]) / 2
    m.tube(blender(np.array(hoop(mid + (0, 0.012, 0.004), 0.061, 0.063, 8))), 0.008, "paint", 3, red, caps=False)
    for b, k in zip(bit, cheek):
        m.tube(blender(np.array([b, k, (k[0] * 0.5, k[1] + 0.055, k[2] - 0.01)])), 0.008, "paint", 3, red, caps=False)
    m.rig(first, hung(HEAD))

    def line(points: Array, r: float, a_: int, b_: int, share: Array, tint: tuple[float, ...]) -> None:
        """A strap of the harness from something on one bone to something on another. Its rows know their share, however it hangs."""
        n0 = len(m.faces)
        m.tube(blender(points), r, "paint", 3, tint, caps=False)
        at = points[:, None]
        m.rig(n0, lambda p: (np.full(len(p), a_), np.full(len(p), b_), np.asarray(share)[np.linalg.norm(p[None] - at, axis=2).argmin(0)]))
    for s, b in zip((-1, 1), bit):
        side = np.array((s, 1, 1))
        # Traces: from the collar along the flank, through the girth's loop, on to the collar behind. The last ones end at the sleigh.
        t = np.linspace(0, 1, 9)
        z = HOOK[2] - APART * t
        line(np.stack([np.full(9, s * (HOOK[0] + 0.004)), HOOK[1] - 0.045 * np.sin(np.pi * t) ** 2 * (z < 0), z], -1), 0.0105, TORSO, TRACE, np.clip((HOOK[2] - z) / APART, 0, 1), hide)
        # Reins: from the bit to the collar's ring, outside the neck, and from ring to ring back to whose hands they are in.
        near = np.array([b * (1 - k) + np.array(RING) * side * k + (s * 0.03 * np.sin(np.pi * k), -0.015 * np.sin(np.pi * k), 0) for k in np.linspace(0, 1, 5)])
        line(near, 0.0075, HEAD, TORSO, np.linspace(0, 1, 5), hide)
        far = np.array([np.array(RING) * side + (0, -0.06 * np.sin(np.pi * k), -APART * k) for k in t])
        line(far, 0.0075, TORSO, REIN, t, hide)
    # The yoke strap, from the collar's lowest point halfway to the next deer's. All its rings lie nearly in one place, and only their share takes them apart; once for either hand, or one would be inside out.
    t = np.linspace(0, 1, 5)
    for s in (-1, 1):
        line(np.stack([s * 0.03 * t, np.full(5, ring[7][1] - 0.012), np.full(5, ring[7][2])], -1), 0.0105, TORSO, YOKE, t, hide)
    return a


def curl(at: Vec, r: float, turns: float, start: float, n: int, way: int = 1, shrink: float = 0.25) -> Array:
    """A volute in the plane of y and z, page axes, ending in its eye."""
    t = np.linspace(0, 1, n)
    a, q = start + way * t * turns * 2 * np.pi, r * (1 - (1 - shrink) * t**0.8)
    return np.stack([np.full(n, at[0]), at[1] + q * np.sin(a), at[2] + q * np.cos(a)], -1)


SLEIGH, LANTERN, DRIVER, CAP = range(4)
"""The sleigh's bones: all of it, the lantern on its hook, who sits in it, and the end of a cap that blows about."""
HANDS = 0.2, 0.64, -1.13
"""The left one; the reins come to it. The same stands in omen.ts, with the other places things turn about."""
CROOK = 0.67, 1.5, -1.66


def sky_sleigh() -> Asset:
    a = Aloft("sky_sleigh")
    a.near = m = Rigged()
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
    red, gold = hue("#7a1d1a"), hue("#c79a3e")
    lay(m, c.field(), 1040, "paint", red[:3], wash=lambda p, n, t, g: t * (0.7 + 0.4 * np.clip((p[:, 1] + 0.35) / 0.8, 0, 1))[:, None])
    # Gilding: along the rim of both sides, and volutes on each.
    rim = np.array(loop)
    for s in (-1, 1):
        p = np.stack([s * (wide(rim[:, 1], rim[:, 0]) + 0.004), rim[:, 1], rim[:, 0]], -1)
        m.tube(blender(np.vstack([p, p[:1]])[::4]), 0.021, "paint", 4, gold, caps=False)
        for at, r, turns, start, way in (((-0.02, -2.32), 0.24, 1.6, 0.4, 1), ((-0.13, -1.72), 0.15, 1.5, 0.3, -1), ((0.02, -0.92), 0.12, 1.4, 2.8, 1)):
            q = curl((0, at[0] + 0.12, at[1]), r, turns, start, 15, way)
            q[:, 0] = s * (wide(q[:, 1], q[:, 2]) + 0.006)
            m.tube(blender(q), np.linspace(0.021, 0.012, 15), "paint", 3, gold, caps=False)
    ash, iron, hide = hue("#8a5a2c"), hue("#5a5c60"), hue("#2e1c12")
    for z in (-1.4, -2.0):  # Ribs under the floor, as seen from below.
        m.box((-0.52, -z - 0.04, -0.40), (0.52, -z + 0.04, -0.33), "paint", hue("#5b4028"))
    # Runners: steel on ash, sweeping up in front into a curl that stands clear of the dash.
    for s in (-1, 1):
        x0 = s * 0.47
        run = clay.smooth([(x0, -0.7, -3.08), (x0, -0.74, -2.7), (x0, -0.75, -1.6), (x0, -0.74, -0.75), (x0, -0.62, -0.28), (x0, -0.32, 0.0), (x0, 0.02, 0.03)], 16)
        tip = curl((x0, 0.05, -0.17), 0.2, 1.35, 0.0, 16, 1, 0.22)
        way = np.vstack([run[:-1], tip])
        m.tube(blender(way), np.r_[np.full(len(run) - 1, 0.034), np.linspace(0.034, 0.018, 16)], "paint", 6, ash)
        m.tube(blender(run[:13] - (0, 0.034, 0)), 0.018, "paint", 3, iron)
        m.lathe([(0, -0.05), (0.045, -0.025), (0.045, 0.025), (0, 0.05)], "paint", 8, tuple(blender(tip[-1])), gold)
        for z, lean in ((-2.45, -0.16), (-1.72, 0.0), (-1.05, 0.16)):  # Bent knees between runner and floor.
            for d in (-1, 1):
                m.tube(blender(clay.smooth([(x0, -0.72, z + d * 0.2 + lean), (x0, -0.55, z + d * 0.07), (x0 * 0.96, -0.32, z + d * 0.04)], 4)), 0.022, "paint", 4, ash, caps=False)
        m.tube(blender(np.array([(x0, -0.55, -2.45), (x0, -0.55, -1.05)])), 0.016, "paint", 4, ash)
    for z in (-2.45, -1.72, -1.05):
        m.tube(blender(np.array([(-0.47, -0.55, z), (0.47, -0.55, z)])), 0.02, "paint", 5, ash, caps=False)
    # What the last pair pulls on: a bar across the curls, held to either by an iron strap, with an eye for each trace.
    m.tube(blender(np.array([(x, 0.0, 0.085) for x in (-0.84, -0.47, 0, 0.47, 0.84)])), [0.017, 0.026, 0.028, 0.026, 0.017], "paint", 6, ash)
    for s in (-1, 1):
        m.tube(blender(np.array([(s * 0.47, 0.05, 0.02), (s * 0.47, 0.03, 0.125), (s * 0.47, -0.05, 0.02)])), 0.013, "paint", 4, iron, caps=False)
        for x0 in PULL:
            m.lathe([(0.016, -0.007), (0.026, 0.0), (0.016, 0.007)], "paint", 6, tuple(blender(np.array((s * x0, 0, 0.115)))), iron)

    # The bench he sits on, buttoned leather against a high back.
    green = hue("#27402c")
    for lo, hi, r in (((-0.47, 1.5, -0.02), (0.47, 1.98, 0.09), 0.03), ((-0.49, 1.96, -0.1), (0.49, 2.05, 0.62), 0.03)):
        m.bevel_box(lo, hi, r, "paint", green)

    # The sack stands on the floor behind it and leans on the back, heavy at the bottom, its neck tied and fallen over. Things push out from inside.
    c = Sculpt((-0.68, -0.32, -3.12), (0.68, 1.62, -1.98), 0.019)
    c.blob((0, 0.1, -2.29), (0.42, 0.3, 0.2), k=0.1)
    c.blob((0, 0.46, -2.4), (0.49, 0.42, 0.31), k=0.12)
    c.blob((0.04, 0.82, -2.46), (0.42, 0.33, 0.3), k=0.12)
    for at, half, turn in (((0.27, 0.78, -2.36), (0.17, 0.15, 0.13), (25, 20, 30)), ((-0.27, 0.82, -2.42), (0.14, 0.18, 0.14), (-30, 15, -18)), ((0.18, 0.95, -2.63), (0.15, 0.12, 0.13), (50, -20, 10)), ((-0.12, 0.92, -2.68), (0.15, 0.12, 0.1), (10, 30, 25))):
        c.block(at, half, clay.rotation(*turn), 0.03, 0.09)
    c.limb([(0.02, 1.0, -2.55, 0.23), (0.04, 1.16, -2.58, 0.12), (0.05, 1.25, -2.6, 0.068), (0.08, 1.35, -2.64, 0.1), (0.13, 1.43, -2.72, 0.13), (0.16, 1.4, -2.83, 0.1)], 0.05)
    x, y, z = (np.broadcast_to(v, c.shape) for v in c.axes())
    around = np.arctan2(x - 0.05, z + 2.6)
    c.f = (c.f + 0.026 * (1 - np.abs(np.sin(around * 4.5 + 0.7 * np.sin(y * 7)))) * np.clip((y - 0.75) / 0.35, 0, 1) + 0.012 * np.sin(y * 17 + 3 * np.sin(around * 2)) * np.clip((0.55 - y) / 0.3, 0, 1)).astype(np.float32)
    lay(m, c.field(), 760, "paint", rgb("#7d6038"), wash=lambda p, n, t, g: t * (0.66 + 0.46 * np.clip(n[:, 1] * 0.5 + 0.5, 0, 1))[:, None])
    m.push(tuple(blender(np.array((0.05, 1.25, -2.6)))), pitch=14, roll=5)
    m.lathe([(0.066, -0.022), (0.088, 0.0), (0.066, 0.022)], "paint", 10, tint=hue("#a02420"))
    m.pop()
    for at, half, yaw, col, tie in (((-0.43, 2.16, 0.64), (0.13, 0.11, 0.14), 20, "#2f5a34", "#c9a24a"), ((0.45, 2.17, 0.6), (0.11, 0.12, 0.11), -14, "#2c4678", "#d8d2c4")):  # Two parcels that would not go in, wedged beside it.
        m.push(at, yaw=yaw, roll=8)
        h = np.array(half)
        m.box(tuple(-h), tuple(h), "paint", hue(col))
        m.box((-0.018, -h[1] - 0.004, -h[2] - 0.004), (0.018, h[1] + 0.004, h[2] + 0.004), "paint", hue(tie))
        m.box((-h[0] - 0.004, -0.018, -h[2] - 0.004), (h[0] + 0.004, 0.018, h[2] + 0.004), "paint", hue(tie))
        m.pop()

    # A storm lantern hangs from a crook at the back corner, on the driver's left.
    pole = clay.smooth([(0.5, -0.1, -2.2), (0.6, 0.6, -2.12), (0.64, 1.3, -2.05), (0.66, 1.56, -1.93), (0.67, 1.6, -1.76), CROOK], 16)
    m.tube(blender(pole), np.linspace(0.02, 0.013, 16), "paint", 5, hue("#4a3524"))
    m.rig(0, hung(SLEIGH))
    first, tin = len(m.faces), hue("#4c4942")
    m.push(tuple(blender(np.array(CROOK))))
    m.tube([(0, 0, 0.012), (0, 0, -0.055)], 0.005, "paint", 4, tin)
    m.lathe([(0.0, -0.045), (0.02, -0.052), (0.052, -0.085), (0.064, -0.1), (0.0, -0.1)][::-1], "paint", 9, tint=tin)
    m.lathe([(0.032, -0.265), (0.052, -0.22), (0.052, -0.16), (0.036, -0.1)], "lit", 9, tint=(1.0, 0.45, 0.12, 0))
    m.lathe([(0.0, -0.315), (0.064, -0.31), (0.064, -0.272), (0.03, -0.262)], "paint", 9, tint=tin)
    for t in np.arange(4) * np.pi / 2:
        m.tube([(0.06 * np.cos(t), 0.06 * np.sin(t), -0.29), (0.062 * np.cos(t), 0.062 * np.sin(t), -0.1)], 0.004, "paint", 3, tin, caps=False)
    a.lamp("figure", (0, 0, -0.19), 0.25, (1.0, 0.42, 0.10), 0.05)
    m.pop()
    m.rig(first, hung(LANTERN))
    driver(m, hide)
    return a


PULL = 0.32, 0.78
"""How far from the middle the last pair's traces are hooked in: half the way between two deer, less and more than half a deer."""


def driver(m: Rigged, hide: Tint) -> None:
    """Whoever drives sits on the bench, boots on the floor, leans back a little and holds the reins in both fists before his belt."""
    first = len(m.faces)
    c = Sculpt((-0.56, -0.3, -2.28), (0.56, 1.62, -0.86), 0.0135)
    c.blob((0, 0.25, -1.73), (0.3, 0.2, 0.25), k=0.06)
    c.blob((0, 0.44, -1.655), (0.325, 0.28, 0.305), k=0.08)
    c.blob((0, 0.74, -1.74), (0.285, 0.24, 0.215), k=0.1)
    for s in (-1, 1):  # Thighs along the bench, knees over its edge, shins down into boots.
        c.limb([(s * 0.15, 0.2, -1.66, 0.135), (s * 0.19, 0.2, -1.36, 0.115), (s * 0.2, 0.12, -1.22, 0.1), (s * 0.2, -0.06, -1.15, 0.09)], 0.04)
    boots = [c.limb([(s * 0.2, -0.02, -1.15, 0.088), (s * 0.2, -0.19, -1.13, 0.072), (s * 0.2, -0.2, -1.03, 0.066), (s * 0.21, -0.215, -0.96, 0.05)], 0.012) for s in (-1, 1)]
    skirt = c.ring((0, 0.235, -1.675), (0.3, 0.275), (0.055, 0.05), clay.rotation(pitch=-4), k=0.02)
    # Sleeves: from the shoulder down to an elbow held off the ribs, then forward and in to the fists.
    x0, y0, z0 = HANDS
    for s in (-1, 1):
        c.limb([(s * 0.25, 0.83, -1.74, 0.12), (s * 0.37, 0.68, -1.7, 0.115), (s * 0.415, 0.52, -1.55, 0.105), (s * 0.31, 0.56, -1.33, 0.092), (s * 0.235, 0.62, -1.22, 0.082)], 0.035)
    cuffs = [c.limb([(s * 0.245, 0.612, -1.235, 0.098), (s * 0.224, 0.626, -1.198, 0.096)], 0.008) for s in (-1, 1)]
    fists = []
    for s in (-1, 1):
        fists += [c.blob((s * x0, y0, z0), (0.052, 0.062, 0.062), k=0.014), c.limb([(s * (x0 - 0.02), y0 + 0.035, z0 - 0.01, 0.026), (s * (x0 - 0.045), y0 + 0.055, z0 + 0.035, 0.021)], 0.01),
                  c.limb([(s * (x0 + 0.005), y0 + 0.02, z0 - 0.06, 0.05), (s * x0, y0, z0, 0.05)], 0.01)]
        for k in range(3):  # Fingers closed over the leather.
            fists.append(c.limb([(s * (x0 + 0.03), y0 + 0.03 - 0.03 * k, z0 + 0.03, 0.018), (s * (x0 - 0.015), y0 + 0.026 - 0.03 * k, z0 + 0.06, 0.017)], 0.004))
    head = c.blob((0, 1.13, -1.68), (0.128, 0.155, 0.142), k=0.05)
    face = c.blob((0, 1.11, -1.6), (0.105, 0.115, 0.095), k=0.03)
    nose = c.blob((0, 1.105, -1.495), (0.029, 0.027, 0.03), k=0.012)
    cheeks = [c.blob((s * 0.058, 1.098, -1.533), (0.036, 0.032, 0.028), k=0.012) for s in (-1, 1)]
    collar = c.ring((0, 0.955, -1.715), (0.165, 0.135), (0.075, 0.058), clay.rotation(pitch=10), k=0.02)
    # A beard down to his belt, in locks, over it a moustache; hair behind his ears.
    locks = [c.limb([(x * 0.55, 1.035, -1.56, 0.062), (x * 0.95, 0.93, -1.5, 0.062), (x * 0.8 + 0.012 * i, 0.8 - 0.05 * (1 - abs(x) * 7), -1.44 - 0.1 * abs(x), 0.045), (x * 0.45 + 0.03, 0.665 + 0.7 * abs(x), -1.425 - 0.2 * abs(x), 0.012)], 0.014)
             for i, x in enumerate((-0.12, -0.06, 0.0, 0.065, 0.125))]
    locks += [c.limb([(s * 0.008, 1.072, -1.492, 0.022), (s * 0.055, 1.052, -1.497, 0.025), (s * 0.105, 1.03, -1.53, 0.01)], 0.006) for s in (-1, 1)]
    locks += [c.limb([(s * 0.115, 1.15, -1.66, 0.04), (s * 0.125, 1.03, -1.65, 0.052), (s * 0.09, 0.97, -1.63, 0.04)], 0.012) for s in (-1, 1)]
    locks += [c.limb([(-0.09, 1.09, -1.78, 0.06), (0, 1.07, -1.82, 0.065), (0.09, 1.09, -1.78, 0.06)], 0.02)]
    cap = c.limb([(0, 1.21, -1.69, 0.137), (0, 1.32, -1.76, 0.108), (0.02, 1.38, -1.89, 0.075), (0.045, 1.34, -2.03, 0.05), (0.06, 1.26, -2.12, 0.032)], 0.012)
    brim = c.ring((0, 1.205, -1.685), (0.128, 0.135), (0.036, 0.042), clay.rotation(pitch=13), k=0.006)
    tuft = c.blob((0.065, 1.215, -2.155), 0.056, k=0.006)
    # The coat pulls into folds at elbow and waist.
    x, y, z = (np.broadcast_to(v, c.shape) for v in c.axes())
    c.f = (c.f + 0.007 * np.sin(24 * y + 9 * np.abs(x) + 6 * z) * np.clip((0.82 - y) / 0.2, 0, 1) * np.clip((y - 0.05) / 0.1, 0, 1) * (np.abs(x) > 0.2)).astype(np.float32)
    front = lambda p: np.maximum(np.maximum(np.abs(p[:, 0]) - 0.036, -1.62 - p[:, 2]), np.maximum(p[:, 1] - 0.9, 0.2 - p[:, 1]))
    middle = lambda p: np.maximum(np.abs(p[:, 1] - 0.43 - 0.1 * (p[:, 2] + 1.6)) - 0.043, np.maximum(np.abs(p[:, 0]) - 0.31, np.abs(p[:, 2] + 1.68) - 0.31))
    grow = lambda fns, by=0.005: either(*(grown(f, by) for f in fns))
    coats = [
        Coat(every(grown(head, 0.03), grown(face, 9)), "paint", rgb("#d8d0c2"), 0.05),
        Coat(grow([face, nose, *cheeks], 0.012), "paint", rgb("#c08263"), 0.03),
        Coat(grow([nose, *cheeks], 0.001), "paint", rgb("#b4573f"), 0.02),
        Coat(front, "paint", rgb("#d9d2c4"), 0.05),
        Coat(middle, "paint", rgb("#15110f"), 0.04),
        Coat(grow(boots, 0.014), "paint", rgb("#191412"), 0.05),
        Coat(grow([cap]), "paint", rgb("#93201b"), 0.05),
        Coat(grow([*cuffs, collar, skirt, brim, tuft], 0.011), "paint", rgb("#dcd5c8"), 0.04),
        Coat(grow(locks, 0.004), "paint", rgb("#e4ded2"), 0.04),
        Coat(grow(fists, 0.009), "paint", rgb("#2b211c"), 0.03),
    ]
    lay(m, c.field(), 2720, "paint", rgb("#93201b"), coats, wash=lambda p, n, t, g: t * (0.8 + 0.25 * np.clip(n[:, 1] * 0.5 + 0.5, 0, 1))[:, None])
    # A buckle, and two eyes under white brows.
    q = c.skin((0, 0.44, -1.68), (0, 0, 1)) + (0, 0, 0.006)
    m.tube(blender(np.array([q + (sx * 0.055, sy * 0.05, 0) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))])), 0.011, "paint", 4, hue("#c99a3a"), caps=False)
    for s in (-1, 1):
        e = c.skin((s * 0.044, 1.135, -1.62), (0, 0, 1))
        m.lathe([(0, -0.012), (0.012, -0.004), (0.012, 0.004), (0, 0.012)], "paint", 5, tuple(blender(e - (0, 0, 0.004))), hue("#120d0b"))
        m.tube(blender(np.array([e + (-s * 0.02, 0.022, 0.0), e + (s * 0.006, 0.031, 0.003), e + (s * 0.032, 0.022, -0.012)])), [0.006, 0.009, 0.004], "paint", 4, hue("#e4ded2"), caps=False)
    # The ends of the reins, out of the back of either fist and down over his knees.
    for s in (-1, 1):
        for d in (-0.012, 0.012):
            m.tube(blender(clay.smooth([(s * x0 + d, y0 + 0.012, z0 + 0.1), (s * x0 + d, y0, z0), (s * x0 + d * 3, y0 - 0.1, z0 - 0.055), (s * (x0 - 0.03) + d * 4, y0 - 0.27, z0 - 0.09), (s * (x0 - 0.05) + d * 5, 0.29, z0 - 0.16)], 8)), 0.0075, "paint", 3, hide, caps=False)

    def pose(p: Array) -> Rig:
        """From the bench upward he goes along with the reins; the end of his cap flies behind him."""
        n = len(p)
        sway = ease(p[:, 1], 0.12, 0.42)
        a, b, w = np.full(n, SLEIGH), np.full(n, DRIVER), sway
        tail = (p[:, 1] > 1.2) & (p[:, 2] < -1.76)
        a[tail], b[tail], w[tail] = DRIVER, CAP, ease(-p[tail, 2], 1.76, 2.0)
        return a, b, w
    m.rig(first, pose)


ASSETS = [sky_deer, sky_sleigh]
