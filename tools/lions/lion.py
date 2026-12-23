"""The Seventeen-Arch Bridge's post lions, after photographs of the real ones.

Units: the carved seat is 1 wide and the lion a little over 1 tall. x right, y up, z forward; the seat's top is y = 0.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from clay import Array, Clay, ellipsoid, noise, rotation, settle


@dataclass
class Pose:
    seed: int = 1
    yaw: float = 0          # head
    pitch: float = -8
    roll: float = 0
    tall: float = 1.0       # stretch of the neck
    mouth: float = 0.6      # how far open
    ears: float = 0.0       # 0 folded back, 1 pricked
    ball: int = 0           # paw resting on a ball: -1, 0, 1
    raised: int = 0         # which front paw is on something, so its leg bends
    cubs: list[tuple] = field(default_factory=list)  # (x, y, z, yaw, pitch, roll, size)
    bell: bool = True


def dome_curl(c: Clay, at: Array, out: Array, r: float, hand: float, turns: float, spin: float, k: float) -> None:
    """A snail-shell curl of mane lying on a surface that faces `out`."""
    w = out / np.linalg.norm(out)
    u = np.cross([0, 1, 0], w)
    u = u / max(np.linalg.norm(u), 1e-6)
    m = np.stack([u, np.cross(w, u), w], 1)

    def fn(x, y, z):
        rho = np.sqrt(x * x + y * y) / r
        ph = rho * turns - np.arctan2(y, x) * hand / (2 * np.pi) + spin
        ridge = np.abs(ph - np.round(ph)) * 2           # 0 on the strand, 1 in the groove
        cut = 0.016 * ridge**2 * np.clip(rho * 4, 0, 1) * np.clip((1.02 - rho) * 3, 0, 1)
        return ellipsoid(x, y, z, (r, r, r * 0.6)) + cut * (r / 0.06)
    c.shape_at(fn, at, r * 1.1, m, k)


def head(c: Clay, p: Pose, fine: bool) -> None:
    """Frame: origin between the cheeks, +z where the face looks."""
    # Skull, high forehead with the two swellings above the brow.
    c.blob((0, 0.095, -0.015), (0.2, 0.195, 0.2), k=0.05)
    for s in (-1, 1):
        c.blob((s * 0.07, 0.165, 0.085), (0.105, 0.1, 0.1), k=0.05)
        c.blob((s * 0.135, -0.05, 0.05), (0.075, 0.115, 0.1), k=0.05)      # cheek
    # Muzzle: short, very wide, flat on top.
    c.blob((0, -0.062, 0.18), (0.135, 0.055, 0.105), k=0.04)
    c.blob((0, 0.0, 0.17), (0.045, 0.045, 0.07), k=0.04)                   # bridge between the eyes
    # Lower jaw drops with the mouth.
    drop = 0.018 + 0.026 * p.mouth
    c.blob((0, -0.125 - drop, 0.1), (0.125, 0.055, 0.112), k=0.03)
    c.blob((0, -0.17 - drop, 0.09), (0.1, 0.045, 0.095), k=0.03)
    # The mouth: one wide cut that deepens and climbs at the corners.
    gap = 0.011 + 0.012 * p.mouth
    c.tube([(-0.165, -0.045, 0.085, gap * 1.1), (-0.13, -0.095, 0.15, gap * 1.35), (-0.07, -0.118 - drop * 0.3, 0.215, gap), (0, -0.122 - drop * 0.3, 0.24, gap * 0.9),
            (0.07, -0.118 - drop * 0.3, 0.215, gap), (0.13, -0.095, 0.15, gap * 1.35), (0.165, -0.045, 0.085, gap * 1.1)], k=0.012, mode="carve")
    c.blob((0, -0.112 - drop * 0.35, 0.14), (0.115, 0.01 + 0.016 * p.mouth, 0.12), k=0.015, mode="carve")
    if fine:
        # Teeth: a worn row in the shadow, a fang at each corner.
        for i in range(-3, 4):
            c.blob((i * 0.026, -0.112, 0.205 - 0.012 * abs(i)), (0.012, 0.016, 0.01), k=0.004)
        for s in (-1, 1):
            c.tube([(s * 0.1, -0.095, 0.182, 0.013), (s * 0.1, -0.122 - drop * 0.3, 0.178, 0.009)], k=0.006)
        c.blob((0, -0.142 - drop * 0.6, 0.15), (0.06, 0.014, 0.08), k=0.01)   # tongue
    # Upper lip: a thick rolled edge, dipping in the middle, swept up and back into the grin.
    c.tube([(-0.172, -0.012, 0.07, 0.016), (-0.158, -0.052, 0.115, 0.022), (-0.12, -0.084, 0.198, 0.029), (-0.055, -0.085, 0.262, 0.031), (0, -0.098, 0.276, 0.027),
            (0.055, -0.085, 0.262, 0.031), (0.12, -0.084, 0.198, 0.029), (0.158, -0.052, 0.115, 0.022), (0.172, -0.012, 0.07, 0.016)], k=0.02)
    # Lower lip.
    c.tube([(-0.15, -0.075, 0.075, 0.014), (-0.118, -0.12 - drop * 0.7, 0.15, 0.018), (-0.06, -0.135 - drop, 0.198, 0.02), (0, -0.137 - drop, 0.208, 0.02),
            (0.06, -0.135 - drop, 0.198, 0.02), (0.118, -0.12 - drop * 0.7, 0.15, 0.018), (0.15, -0.075, 0.075, 0.014)], k=0.012)
    # Nose: broad and frog-like, with flared wings.
    c.blob((0, -0.018, 0.272), (0.056, 0.04, 0.046), rotation(pitch=14), k=0.02)
    for s in (-1, 1):
        c.blob((s * 0.066, -0.026, 0.262), (0.042, 0.034, 0.042), rotation(yaw=s * 25), k=0.01)
        c.blob((s * 0.045, -0.042, 0.304), (0.017, 0.012, 0.02), rotation(yaw=s * 20), k=0.008, mode="carve")
        c.blob((s * 0.1, -0.048, 0.205), (0.05, 0.034, 0.05), k=0.018)      # whisker pad
        # Eye: a round ball in a deep almond lid, under a heavy brow.
        c.blob((s * 0.09, 0.03, 0.172), (0.062, 0.048, 0.05), rotation(yaw=s * 32, roll=s * 6), k=0.02, mode="carve")
        c.blob((s * 0.092, 0.026, 0.15), (0.043, 0.041, 0.044), k=0.004)
        c.tube([(s * 0.036, 0.004, 0.196, 0.011), (s * 0.07, 0.058, 0.196, 0.015), (s * 0.12, 0.068, 0.168, 0.015), (s * 0.162, 0.036, 0.112, 0.01)], k=0.008)
        c.tube([(s * 0.036, 0.002, 0.196, 0.01), (s * 0.08, -0.018, 0.19, 0.011), (s * 0.128, -0.008, 0.16, 0.011), (s * 0.162, 0.034, 0.112, 0.009)], k=0.008)
        c.tube([(s * 0.018, 0.052, 0.212, 0.022), (s * 0.062, 0.093, 0.2, 0.033), (s * 0.128, 0.1, 0.152, 0.033), (s * 0.186, 0.06, 0.078, 0.022)], k=0.035)
        if fine:
            c.blob((s * 0.099, 0.02, 0.194), (0.011, 0.011, 0.01), k=0.006, mode="carve")   # drilled pupil
            for i in range(5):                                                # hairs combed off the brow
                a = i / 4
                x, y, z = 0.045 + 0.115 * a, 0.095 + 0.022 * np.sin(a * 3.1), 0.232 - 0.09 * a * a - 0.03 * a
                c.tube([(s * x, y, z + 0.012, 0.004), (s * (x + 0.012), y + 0.028, z - 0.004, 0.0035)], k=0.008, mode="carve")
        # The fold that starts at the mouth's corner, sweeps back and curls under the jaw.
        c.tube([(s * 0.168, -0.005, 0.075, 0.014), (s * 0.196, -0.045, 0.045, 0.02), (s * 0.192, -0.11, 0.04, 0.021), (s * 0.16, -0.165, 0.065, 0.02),
                (s * 0.128, -0.17, 0.095, 0.016)], k=0.014)
        # Ear: a broad leaf set high on the temple, folded over and hanging back.
        c.push((s * (0.176 + 0.01 * p.ears), 0.175 + 0.02 * p.ears, 0.04), rotation(yaw=s * 66, pitch=16, roll=s * (150 - 90 * p.ears)))
        c.blob((0, 0.05, 0.008), (0.056, 0.082, 0.036), k=0.016)
        c.blob((0, 0.05, 0.046), (0.032, 0.058, 0.022), k=0.01, mode="carve")
        c.tube([(-0.034, -0.02, 0.022, 0.014), (-0.05, 0.045, 0.026, 0.018), (-0.018, 0.12, 0.026, 0.018), (0.028, 0.112, 0.028, 0.018), (0.05, 0.045, 0.026, 0.018), (0.034, -0.02, 0.022, 0.014)], k=0.008)
        c.pop()
    # Beard: a block of combed strands from chin to chest.
    c.blob((0, -0.215 - drop * 0.6, 0.05), (0.095, 0.075, 0.09), k=0.03)
    if fine:
        for i in range(-4, 5):
            x = i * 0.021
            c.tube([(x, -0.175 - drop, 0.178 - abs(x) * 0.35, 0.011), (x * 1.08, -0.225 - drop, 0.152 - abs(x) * 0.3, 0.012), (x * 1.25, -0.29 - drop, 0.135 - abs(x) * 0.3, 0.008)], k=0.006)


def mane(c: Clay, rng: np.random.Generator, fine: bool) -> None:
    """In the head's frame: a heavy cap of hair behind the ears, falling to the shoulders, set with rows of curls."""
    lumps = [((0, 0.05, -0.075), (0.212, 0.205, 0.172)), ((0, -0.12, -0.085), (0.23, 0.2, 0.172)), ((0, -0.27, -0.075), (0.24, 0.15, 0.185))]
    for at, r in lumps:
        c.blob(at, r, k=0.05)

    def outer(y: float, phi: float, pitch: float):
        """Where a ray from the neck's axis leaves the hair."""
        d = np.array([np.sin(phi) * np.cos(pitch), np.sin(pitch), -np.cos(phi) * np.cos(pitch)])
        o = np.array([0, y, -0.05])
        best = 0.0
        for at, r in lumps:
            q, e = (o - np.array(at)) / r, d / np.array(r)
            a, b, cc = e @ e, q @ e, q @ q - 1
            disc = b * b - a * cc
            if disc > 0:
                best = max(best, (-b + np.sqrt(disc)) / a)
        return o + d * best, d
    rows = [(0.06, 72, 2, 60), (0.07, 46, 4, 38), (0.05, 20, 5, 36), (-0.035, 4, 6, 34), (-0.125, 0, 5, 36), (-0.215, -6, 6, 34), (-0.3, -12, 5, 36)]
    for j, (y, up, n, gap) in enumerate(rows):
        for i in range(n):
            phi = np.radians((i - (n - 1) / 2) * gap + rng.uniform(-3, 3))
            at, d = outer(y, phi, np.radians(up))
            r = rng.uniform(0.066, 0.074)
            dome_curl(c, at - d * 0.002, d, r, 1 if phi >= 0 else -1, 2.4 if fine else 1.4, rng.uniform(0, 1), 0.008)
    # Locks between the ears and the curls, and down beside the jaw.
    for s in (-1, 1):
        for i in range(4):
            y = 0.06 - i * 0.075
            c.tube([(s * 0.17, y, 0.02 - i * 0.004, 0.012), (s * 0.212, y - 0.025, -0.015, 0.02), (s * 0.222, y - 0.06, -0.05, 0.016)], k=0.008)


def paw(c: Clay, at: tuple[float, float, float], yaw: float, size: float, fine: bool) -> None:
    """Four fat toes, each with two knuckles and a claw."""
    c.push(at, rotation(yaw=yaw), size)
    c.blob((0, 0.07, -0.01), (0.108, 0.092, 0.11), k=0.03)
    for i in range(4):
        x = (i - 1.5) * 0.052
        z = 0.07 - 0.012 * (abs(i - 1.5) - 0.5) * 2
        c.push((x, 0, z), rotation(yaw=(i - 1.5) * 9))
        c.blob((0, 0.072, -0.012), (0.033, 0.042, 0.046), k=0.016)
        c.blob((0, 0.042, 0.03), (0.033, 0.042, 0.036), k=0.012)
        c.tube([(0, 0.026, 0.056, 0.013), (0, 0.011, 0.066, 0.009)], k=0.006)
        c.pop()
    c.pop()


def ball(c: Clay, at: tuple[float, float, float], r: float) -> None:
    """The embroidered ball: bands both ways, with worked panels between."""
    def fn(x, y, z):
        rho = np.sqrt(x * x + y * y + z * z)
        lat, lon = np.arcsin(np.clip(y / np.maximum(rho, 1e-6), -1, 1)), np.arctan2(x, z)
        band = np.minimum(np.abs(lat), np.abs(((lon / (np.pi / 2)) % 1) - 0.5) * (np.pi / 2) * np.cos(lat))
        rib = np.clip(1 - np.abs(band - 0.0) / 0.13, 0, 1)
        weave = np.cos(lat * 22) * np.cos(lon * 14)
        return rho - r - 0.008 * np.clip(rib * 3, 0, 1) - 0.005 * weave * (rib <= 0)
    c.shape_at(fn, at, r * 1.15, k=0.01)


def body(c: Clay, p: Pose, fine: bool) -> None:
    # Barrel chest on straight legs, back falling away to the haunches.
    c.blob((0, 0.435, 0.085), (0.305, 0.185, 0.215), k=0.06)
    c.tube([(0, 0.46, 0.0, 0.25), (0, 0.34, -0.12, 0.24), (0, 0.21, -0.25, 0.205)], k=0.05, n=7)
    c.tube([(0, 0.52, 0.0, 0.22), (0, 0.68, 0.01, 0.2)], k=0.07)
    for s in (-1, 1):
        c.blob((s * 0.238, 0.41, 0.075), (0.118, 0.155, 0.15), rotation(pitch=-10), k=0.04)   # shoulder
        up = 0.19 if p.raised == s else 0.0
        fwd = 0.07 if up else 0.0
        foot = (s * 0.245, 0.08 + up, 0.235 + fwd)
        c.tube([(s * 0.24, 0.38, 0.095, 0.112), (s * 0.243, 0.24 + up * 0.75, 0.14 + fwd * 0.9, 0.1), (s * 0.243, 0.11 + up, 0.19 + fwd, 0.092)], k=0.03)
        paw(c, (foot[0], up, foot[2]), s * 6, 1.08, fine)
        if fine:   # sinews down the front of the leg
            for o in (-0.34, 0.34):
                y = np.linspace(0.33, 0.17 + up * 0.8, 5)
                c.drape([(s * 0.242, v, 0.1 + 0.06 * i / 4 + fwd * i / 4) for i, v in enumerate(y)], [(o, 0, 1)] * 5, [0.003, 0.009, 0.01, 0.009, 0.003], sink=-0.002, k=0.012, mode="carve")
        # Tuft behind the elbow.
        c.tube([(s * 0.3, 0.33, 0.0, 0.02), (s * 0.325, 0.27, -0.03, 0.026), (s * 0.315, 0.2, -0.005, 0.01)], k=0.012)
        # Haunch, shin and hind foot.
        c.blob((s * 0.285, 0.2, -0.225), (0.13, 0.19, 0.21), rotation(pitch=14), k=0.035)
        c.tube([(s * 0.325, 0.18, -0.07, 0.075), (s * 0.33, 0.1, -0.1, 0.065), (s * 0.34, 0.055, -0.07, 0.06)], k=0.03)
        paw(c, (s * 0.36, 0, -0.03), s * 8, 0.9, fine)
        if fine:   # a curl with trailing flames on shoulder and hip, in low relief
            for (x, y, z), size in (((0.18, 0.44, 0.05), 0.6), ((0.18, 0.22, -0.22), 0.7)):
                turn = [(s, size * q * np.cos(a), size * q * np.sin(a)) for q, a in zip(np.linspace(0.12, 0.62, 13), np.linspace(0, 9.4, 13))]
                c.drape((s * x, y, z), turn, np.r_[np.full(11, 0.012), 0.01, 0.006], sink=0.003, k=0.01)
                for j in range(3):
                    lock = [(s, size * (0.5 - 0.35 * j + 0.3 * t * t), -size * (0.62 + 0.75 * t)) for t in np.linspace(0, 1, 5)]
                    c.drape((s * x, y, z), lock, [0.01, 0.015, 0.014, 0.01, 0.004], sink=0.003, k=0.01)
    # Belly hollow between the legs reads as a deep shadow.
    c.blob((0, 0.14, 0.25), (0.115, 0.17, 0.17), k=0.05, mode="carve")
    # Spine ridge and a flat tail of three locks lying up the back.
    for i in range(6):
        t = i / 5
        c.blob((0, 0.53 - 0.27 * t, -0.24 - 0.17 * t), (0.03, 0.035, 0.028), k=0.014)
    for x, h, r in ((0, 0.38, 0.055), (-0.085, 0.31, 0.05), (0.085, 0.31, 0.05)):
        c.tube([(x * 0.4, 0.04, -0.42, r * 0.8), (x * 1.1, 0.15, -0.445, r), (x * 1.3, h * 0.8, -0.425, r * 0.85), (x * 0.9, h, -0.39, r * 0.3)], k=0.014)
        if fine:
            c.tube([(x * 0.6, 0.08, -0.468, 0.004), (x * 1.1, 0.17, -0.502, 0.008), (x * 1.3, h * 0.8, -0.474, 0.005)], k=0.014, mode="carve")
    # Collar: a strap round the shoulders with a knot, and the bell on the breastbone.
    around = np.linspace(-np.pi, np.pi, 25)
    for drop, r in ((0.028, 0.03), (0.0, 0.011), (0.058, 0.011)) if fine else ((0.02, 0.02),):
        c.drape((0, 0.585 - drop, 0.03), [(np.sin(a), -0.28 * (0.5 + 0.5 * np.cos(a)) ** 2, np.cos(a)) for a in around], r, sink=0.023 if r == 0.03 else 0.002, k=0.01)
    if p.bell:
        front = c.skin((0, 0.425, 0.05), (0, 0, 1))
        c.blob(front, (0.062, 0.062, 0.052), k=0.012)
        c.blob(front + (0, 0.004, 0.002), (0.066, 0.008, 0.055), k=0.005)
        knot = c.skin((0, 0.515, 0.05), (0, 0, 1)) - (0, 0, 0.007)
        for s in (-1, 1):
            c.tube([(*(knot + (0, 0.018, 0.004)), 0.011), (*(knot + (s * 0.034, 0.03, 0.002)), 0.012), (*(knot + (s * 0.038, -0.006, 0.004)), 0.011), (*(knot + (0, -0.016, 0.006)), 0.011)], k=0.005)
    if p.ball:
        ball(c, (p.ball * 0.245, 0.125, 0.325), 0.135)


def lion(c: Clay, p: Pose, fine: bool = True) -> None:
    rng = np.random.default_rng(p.seed)
    body(c, p, fine)
    c.push((0, 0.835 + 0.06 * (p.tall - 1), 0.05), rotation(p.yaw, p.pitch, p.roll), 1.08)
    mane(c, rng, fine)
    head(c, p, fine)
    c.pop()
    for i, (x, y, z, yaw, pitch, roll, size) in enumerate(p.cubs):
        c.push((x, y, z), rotation(yaw, pitch, roll), size)
        lion(c, Pose(seed=p.seed * 10 + i, yaw=rng.uniform(-25, 25), pitch=rng.uniform(-5, 15), mouth=rng.uniform(0, 1), bell=False), fine=False)
        c.pop()


def seat(c: Clay) -> None:
    """The carved block under the lion: a cloth hangs over each face, worked with flowers in hexagons, above two rolls of moulding."""
    ys = np.array([-0.6, -0.55, -0.5, -0.455, -0.41, -0.38, -0.34, -0.29, -0.24, -0.2, -0.16, -0.13, 0.0])
    ws = np.array([0.39, 0.395, 0.425, 0.43, 0.41, 0.36, 0.355, 0.42, 0.445, 0.435, 0.4, 0.46, 0.46])

    def fn(x, y, z):
        x, y, z = np.broadcast_arrays(x, y - 0.3, z)                       # frame sits at the block's middle
        ax, az = np.abs(x), np.abs(z)
        side = ax > az
        u, w = np.where(side, z, x), np.maximum(ax, az)
        wide = np.interp(y, ys, ws).astype(np.float32)
        # Ruyi scrolls at the corners of the mouldings.
        for cx, cy in ((0.37, -0.255), (0.33, -0.475)):
            rho = np.hypot(np.abs(u) - cx, y - cy)
            wide += np.where(rho < 0.085, 0.016 * np.cos(rho * 95), 0)
        hang = 0.5 + (y + 0.075) * 1.12                                      # half width of the cloth at this height
        cloth = np.where(y > -0.075, 1.0, np.clip((hang - np.abs(u)) / 0.012, 0, 1))
        rim = np.clip(1 - np.abs(hang - np.abs(u) - 0.032) / 0.013, 0, 1) * (y < -0.05)
        # Hexagons: distance to the nearest cell's edge.
        a = 0.108
        hy, best, cu, cv = y + 0.135, None, None, None
        for ou, ov in ((0, 0), (a, a * np.sqrt(3))):
            pu, pv = (u - ou + a) % (2 * a) - a, (hy - ov + a * np.sqrt(3)) % (2 * a * np.sqrt(3)) - a * np.sqrt(3)
            e = np.maximum(np.abs(pu), 0.5 * np.abs(pu) + 0.8660254 * np.abs(pv))
            if best is None:
                best, cu, cv = e, pu, pv
            else:
                q = e < best
                best, cu, cv = np.where(q, e, best), np.where(q, pu, cu), np.where(q, pv, cv)
        rho, th = np.hypot(cu, cv), np.arctan2(cv, cu)
        petals = np.clip((0.042 + 0.012 * np.abs(np.cos(th * 3)) - rho) / 0.012, 0, 1) * (0.6 + 0.4 * np.abs(np.cos(th * 3)))
        heart = np.clip((0.016 - rho) / 0.006, 0, 1)
        line = np.clip(1 - np.abs(best - a + 0.014) / 0.009, 0, 1)
        work = np.where((hang - np.abs(u) > 0.05) | (y > -0.02), 1, 0) * (y < -0.028) * np.maximum(np.maximum(line, petals), heart * 1.3)
        wide = np.where(cloth > 0, np.maximum(wide, 0.472 * cloth + wide * (1 - cloth)), wide) + 0.012 * rim * cloth + 0.011 * work * cloth
        corner = 0.018 * np.clip(1 - (w - np.minimum(ax, az)) / 0.02, 0, 1)
        return np.maximum(np.maximum((w - wide + corner) * 0.65, y), -0.56 - y)
    c.shape_at(fn, (0, -0.3, 0), (0.56, 0.36, 0.56), k=0.012)


def weather(c: Clay, seed: int) -> None:
    """Two and a half centuries: softened edges, uneven faces, pits."""
    rng = np.random.default_rng(seed)
    n = lambda size: noise(c.shape, size, c.h, rng)
    pits = np.clip(n(0.016) * 0.6 + n(0.05) * 0.5 - 0.42, 0, 1)
    c.f += 0.0045 * n(0.085) + 0.0022 * n(0.03) + 0.0014 * n(0.012) + 0.014 * pits


def dusting(c: Clay, seed: int, depth: float = 0.24) -> Array:
    """Settled snow, deeper here and there, blown thin on the windward side."""
    rng = np.random.default_rng(seed + 100)
    x, _, z = c.axes()
    deep = depth * (0.72 + 0.4 * noise(c.shape, 0.22, c.h, rng) + 0.25 * noise(c.shape, 0.07, c.h, rng)) * (1 - 0.35 * np.clip(-x - z, 0, 0.6))
    return settle(c.f, c.h, np.maximum(deep, 0).astype(np.float32), 0.009)


POSES: dict[str, Pose] = {
    "ball": Pose(seed=1, yaw=-14, pitch=-6, mouth=0.9, ball=1, raised=1),
    "pinned": Pose(seed=2, yaw=10, pitch=-10, mouth=0.2, raised=-1, cubs=[(-0.22, 0.12, 0.27, 190, -78, 0, 0.36), (0.02, 0.0, 0.22, 14, 0, 0, 0.36)]),
    "climber": Pose(seed=3, yaw=22, pitch=-5, roll=4, mouth=0.7, cubs=[(-0.25, 0.2, 0.25, 172, 22, 0, 0.42)]),
    "roar": Pose(seed=4, yaw=-28, pitch=2, mouth=1.4, ears=0.12, cubs=[(0.0, 0.0, 0.2, -30, 0, 0, 0.4)]),
    "rider": Pose(seed=5, yaw=16, pitch=-9, mouth=0.4, ball=-1, raised=-1, cubs=[(0.12, 0.33, -0.3, 160, -28, 0, 0.36)]),
    "calm": Pose(seed=6, yaw=4, pitch=-12, mouth=0.0, tall=1.1),
    "pair": Pose(seed=7, yaw=-22, pitch=-4, roll=-5, mouth=0.8, cubs=[(-0.03, 0.0, 0.24, -50, 0, 0, 0.4), (0.03, 0.02, 0.36, 70, -40, 0, 0.3)]),
    "gazer": Pose(seed=8, yaw=32, pitch=-2, mouth=0.5, ears=0.2, ball=1, raised=1, cubs=[(-0.05, 0.0, 0.22, 40, 0, 0, 0.36)]),
}
