"""Plastic light-up figures: one maker's, blow-moulded in milky polyethylene, sprayed outside with a few colours, a bulb or two inside. Generic on purpose: nobody's character."""

from __future__ import annotations

from collections.abc import Sequence

from shape import (
    WARM,
    Asset,
    Coat,
    Field,
    Fine,
    Fn,
    Sculpt,
    Vec,
    ball,
    between,
    blender,
    both,
    clay,
    cord,
    either,
    every,
    grown,
    inside,
    lay,
    np,
    plain,
    rgb,
    settled,
    snowed,
)
from shape import seam as thread_

# What the lamp inside looks like through each paint (linear). Black and brown let next to nothing through: they are ordinary painted plastic.
WHITE = WARM
RED = (0.42, 0.022, 0.008)
GREEN = (0.03, 0.12, 0.022)
SKIN = (0.95, 0.27, 0.085)
CHEEK = (0.85, 0.12, 0.045)
GOLD = (0.8, 0.26, 0.02)
BLUE = (0.045, 0.085, 0.15)
BROWN = (0.24, 0.06, 0.012)
TAN = (0.62, 0.22, 0.045)
FLAME = (1.0, 0.40, 0.055)
BLACK = rgb("#17171a")


def hollow(field: Field, bulbs: list[tuple[Vec, float]], near: float, soak: float, side: int = 2) -> Fn:
    """How bright each spot of a hollow shell is with one small bulb in its belly: hot in front of the bulb, a tenth of that at hands, feet and crown. Milky plastic is thick where it was pressed
    into a crease and along the seam, thin where it was blown far out; and what turns away to the side is seen through more of it (side: the axis these figures are looked at along)."""
    def fn(p: np.ndarray, n: np.ndarray) -> np.ndarray:
        g = np.zeros(len(p))
        for at, much in bulbs:
            d = p - np.asarray(at, float)
            r = np.linalg.norm(d, axis=1)
            facing = np.clip(np.sum(d * n, 1) / np.maximum(r, 1e-6), 0, 1)
            g += much * (0.3 + 0.7 * facing) / (1 + (r / near) ** 2) ** 1.25 * 2.6 + much * soak * np.exp(-r / 0.3)
        # Relief at three sizes: a wrinkle, a fold, the hollow between arm and belly.
        for deep, most in ((0.008, 0.45), (0.022, 0.55), (0.05, 0.4)):
            open_ = np.clip(field.at(p + n * deep) / deep, 0, 1.0)
            g = g * (1 - most + most * open_**1.5)
        thin = np.clip(-field.at(p - n * 0.02) / 0.02, 0, 1)  # A ridge has little behind it and was drawn out thin.
        g = g * (1.12 - 0.2 * thin)
        g = g * (0.34 + 0.66 * np.abs(n[:, side]) ** 0.7)
        return 0.85 * g**1.4  # Eyes and film even out what glows: here the bulb has to win.
    return fn


def airbrushed(base: tuple[float, ...], coats: list[Coat], glow: Fn, soft: float, field: Field) -> Fn:
    """Paint blown on through a mask, thirty winters ago: its edges run out over a few millimetres, it is thin and uneven, and right in front of the bulb the plastic shines through."""
    lit = [c for c in coats if c.mat == "lit" and not c.spine]
    rng = np.random.default_rng(len(coats))
    waves = rng.normal(size=(5, 3)) * 70

    def fn(p: np.ndarray, n: np.ndarray, tint: np.ndarray, tags: list[str]) -> np.ndarray:
        out = np.tile(np.asarray(base[:3], float), (len(p), 1))
        for c in lit:
            s = min(soft, 0.45 * c.size)
            a = np.clip(0.5 - c.fn(p) / (2 * s), 0, 1)[:, None]
            a = a * a * (3 - 2 * a)
            out = out * (1 - a) + np.asarray(c.rgb[:3], float) * a
        worn = 0.5 + 0.5 * np.sin(p[:, 0] * 31 + 2 * np.sin(p[:, 1] * 23)) * np.cos(p[:, 1] * 27 + p[:, 2] * 19)
        thin = 0.04 + 0.08 * worn + 0.04 * np.clip(glow(p, n) - 0.9, 0, 1.6)
        # Knees, noses, knuckles, the crest of a fold: there thirty winters of garages have rubbed it off.
        high = np.clip(1.25 + field.at(p - n * 0.014) / 0.014 * 1.25, 0, 1)
        rubbed = np.clip(np.sin(p @ waves.T + np.arange(5)).sum(1) / 2.2, 0, 1)
        thin = np.clip(thin + 0.75 * high * rubbed, 0, 0.62)[:, None]
        out = out * (1 - thin) + np.asarray(WHITE) * 0.8 * thin
        solid = np.array([t == "solid" for t in tags])
        out[solid] = tint[solid]
        return out
    return fn


def show(m: Fine, field: Field, coats: list[Coat], bulbs: list[tuple[Vec, float]], far: bool, near_n: int, far_n: int, base: tuple[float, ...] = WHITE, snow: float = 0.0, seam: bool = True,
         seed: int = 0, caps: int = 700, near: float = 0.11, soak: float = 0.05, soft: float = 0.007, **more: object) -> None:
    """The figure, its seam and the snow on it. What it gives to the snow round it is set by hand below (`a.lamp`, 0.01 to 0.06 of a 60 W lamp): the skin is held down so that its colours stay colours."""
    glow = hollow(field, bulbs, near, soak)
    coats = [c._replace(tag="solid") if c.mat != "lit" else c for c in coats]
    paint = airbrushed(base, coats, glow, soft, field)
    if seam and not far:
        # Where the halves of the mould met: a ridge of thick plastic down each side.
        light = glow
        coats = [*coats, Coat(lambda p: np.abs(p[:, 2]) - 0.0024, "lit", base, 9, False, [(lambda p: p[:, 2], None)], tag="seam")]
        # It stands out a millimetre or two: one flank of it bright, the other in its own shade.
        glow = lambda p, n: light(p, n) * (1 - 0.35 * np.exp(-((p[:, 2] / 0.008) ** 2)) - 0.3 * np.clip(p[:, 2] / 0.0024, -1, 1) * np.exp(-((p[:, 2] / 0.0034) ** 2)))
    lay(m, field, far_n if far else near_n, "lit", base, coats, glow, far, longest=0.12 if far else 0.05, wash=paint, bend=(lambda p: 0.002 * np.exp(-((p[:, 2] / 0.002) ** 2))) if seam and not far else None)
    if snow:
        snowed(m, field, caps // 6 if far else caps, settled(field, snow, round_=snow * 0.8, lip=0.004, seed=seed, least=0.04, ragged=0.012, **{"steep": 0.9, **more}), far)


def pleats(c: Sculpt, low: float, high: float, many: float, deep: float, seed: int, only: Fn | None = None) -> None:
    """Folds hanging down a garment, pressed into the mould: deepest at the hem, none at `high`; they wander and join a little on their way."""
    x, y, z = (np.broadcast_to(v, c.shape) for v in c.axes())
    rng = np.random.default_rng(seed)
    q = rng.uniform(0, 6.28, 4)
    a = np.arctan2(x, z)
    way = a * many + 0.9 * np.sin(y * 9 + q[0]) + 0.8 * np.sin(2 * a + q[1]) + 0.5 * np.sin(5 * a + q[2])
    # Round on the ridges, sharp in the valleys, as cloth falls.
    fold = 1 - np.abs(np.sin(way / 2)) ** 0.7
    much = np.clip((high - y) / (high - low), 0, 1) ** 0.7 * (y > low - 0.05)
    if only is not None:
        much = much * np.clip(only(np.stack([x.ravel(), y.ravel(), z.ravel()], -1)).reshape(c.shape) / 0.02, 0, 1)
    c.f = (c.f + deep * fold * much * (np.abs(c.f) < 0.06)).astype(np.float32)


def sunk(m: Fine, rx: float, ry: float, far: bool, seed: int, at: Vec = (0, 0, 0)) -> None:
    """What it stands in: it was put out before the last snow, which came up round its feet, and the bulb has melted it back a finger's breadth from the plastic."""
    n = 8 if far else 22
    ph = np.random.default_rng(seed).uniform(0, 6.28, 4)
    a = np.arange(n + 1) / n * 2 * np.pi
    wave = 1 + 0.42 * np.sin(a + ph[0]) + 0.26 * np.sin(2 * a + ph[1]) + 0.12 * np.sin(5 * a + ph[3])
    v = []
    for out, z in ((0.004, -0.03), (0.012, 0.008), (0.03, 0.024), (0.08, 0.017), (0.15, 0.006), (0.26, -0.025)) if not far else ((0.01, 0.0), (0.04, 0.022), (0.24, -0.025)):
        high = z * (1 + 0.6 * np.sin(a + ph[2]) + 0.3 * np.sin(4 * a + ph[3])) if z > 0 else z
        v.append(np.stack([at[0] + np.cos(a) * (rx + out * wave), at[1] + np.sin(a) * (ry + out * wave), at[2] + high * np.ones(n + 1)], -1))
    p = np.vstack(v)
    j = n + 1
    m.add(p, [(i * j + q, (i + 1) * j + q, (i + 1) * j + q + 1, i * j + q + 1) for i in range(len(v) - 1) for q in range(n)], "snow", (0.47, 0.47, 0.5, 0.0), uv=p[:, :2], smooth=True)


def visage(c: Sculpt, beard: bool) -> tuple[list[Coat], Fn]:
    """A bowed face, eyes closed, in a frame whose front is +z and whose middle is between nose and brow: 13 cm from chin to crown. Simple, as the mould maker had it from a holy card. Gives its paint."""
    c.blob((0, 0.006, 0.012), (0.049, 0.062, 0.053), k=0.0)
    c.blob((0, -0.03, 0.026), (0.034, 0.034, 0.034), k=0.02)
    for s in (-1, 1):
        c.blob((s * 0.0205, 0.0045, 0.0655), (0.0125, 0.0075, 0.0055), k=0.012, mode="carve")
        c.blob((s * 0.0205, 0.0015, 0.0535), (0.0105, 0.0078, 0.0085), k=0.004)  # the lid, round over the eye
        c.blob((s * 0.0235, -0.019, 0.046), (0.0155, 0.0145, 0.0125), k=0.014)
    nose = c.limb([(0, 0.017, 0.0605, 0.0042), (0, 0.003, 0.0665, 0.0046), (0, -0.0095, 0.0715, 0.0062)], 0.006)
    for s in (-1, 1):
        c.blob((s * 0.0058, -0.0115, 0.0655), (0.0042, 0.0038, 0.0052), k=0.004)
    c.blob((0, -0.0475, 0.0465), (0.0125, 0.0105, 0.0115), k=0.012)
    lips = [c.limb([(-0.0118, -0.0282, 0.0545, 0.0013), (-0.0035, -0.0262, 0.0608, 0.0026), (0, -0.0272, 0.0612, 0.0023), (0.0035, -0.0262, 0.0608, 0.0026), (0.0118, -0.0282, 0.0545, 0.0013)], 0.003),
            c.limb([(-0.009, -0.0302, 0.0545, 0.0013), (0, -0.0328, 0.0597, 0.0033), (0.009, -0.0302, 0.0545, 0.0013)], 0.003)]
    whisk: list[Fn] = []
    if beard:
        whisk = [c.blob((0, -0.062, 0.034), (0.034, 0.036, 0.028), k=0.012, groove=lambda x, y, z: 0.0022 * np.sin(x * 420 + 6 * np.sin(y * 60)))]
        whisk += [c.limb([(s * 0.047, 0.004, 0.018, 0.007), (s * 0.044, -0.026, 0.027, 0.011), (s * 0.03, -0.048, 0.037, 0.013)], 0.008) for s in (-1, 1)]
        whisk += [c.limb([(s * 0.002, -0.0205, 0.0635, 0.0036), (s * 0.012, -0.0245, 0.0595, 0.0046), (s * 0.0205, -0.036, 0.049, 0.0035)], 0.003) for s in (-1, 1)]
    hair = [c.limb([(0, 0.0535, 0.043, 0.008), (s * 0.026, 0.044, 0.044, 0.0105), (s * 0.044, 0.016, 0.03, 0.0095), (s * 0.05, -0.02, 0.014, 0.0085)], 0.005) for s in (-1, 1)]
    r, _, k = c.stack[-1]
    own = lambda p: (p - c.world((0, 0, 0))) @ r / k  # the paint is measured in the face's own frame
    front: Fn = lambda p: 0.02 - own(p)[:, 2]

    def drawn(points: Sequence[Vec], half: float, rgb_: Vec) -> Coat:
        q = [c.world((x, y, 0.06)) for x, y in points]  # type: ignore[misc]
        return thread_([(v[0], v[1]) for v in q], half * k, (0, 1), front, "plastic", rgb_)
    coats = [Coat(lambda p: np.linalg.norm((own(p) - (0, -0.005, 0.03)) * (1, 0.8, 0.3), axis=1) - 0.2, "lit", SKIN, 0.03)]
    coats += [Coat(ball(tuple(c.world((s * 0.027, -0.018, 0.053))), 0.0135 * k), "lit", (0.9, 0.17, 0.06), 0.03, False) for s in (-1, 1)]
    coats += [Coat(either(*(grown(g, 0.0014) for g in lips)), "lit", (0.72, 0.085, 0.04), 0.005, False), Coat(every(grown(either(*hair), 0.0045), front), "lit", (0.2, 0.05, 0.012), 0.012)]
    if whisk:
        coats += [Coat(grown(either(*whisk), 0.0045), "lit", (0.2, 0.055, 0.014), 0.01)]
    for s in (-1, 1):
        coats += [drawn([(s * 0.0098, 0.0018), (s * 0.0145, -0.0026), (s * 0.0205, -0.0044), (s * 0.0262, -0.0028), (s * 0.0312, 0.0018)], 0.00085, rgb("#2a1710")),
                  drawn([(s * 0.0092, 0.0195), (s * 0.0185, 0.0222), (s * 0.0305, 0.0165)], 0.0011, rgb("#4a2c1a"))]
    del nose
    return coats, front


def dots(m: Fine, at: list[tuple[Vec, float]], color: str, far: bool, flat: float = 0.5) -> None:
    """Eyes, buttons: painted lumps of black plastic. Places in page axes, turned to look forward."""
    if far:
        return
    for p, r in at:
        m.push(blender(np.asarray(p, float)), pitch=90, scale=(1, 1, flat))
        t = np.linspace(0, np.pi / 2, 4)
        m.lathe([(r * np.cos(a), r * np.sin(a)) for a in t], "plastic", 8, tint=plain(color))
        m.pop()


def figure_santa() -> Asset:
    a = Asset("figure_santa")
    c = Sculpt((-0.36, -0.06, -0.24), (0.36, 1.12, 0.26), 0.0045)
    c.blob((0, 0.0, 0), (0.2, 0.05, 0.145), k=0.02)
    boots = [c.blob((s * 0.082, 0.07, 0.035), (0.076, 0.075, 0.118), k=0.012) for s in (-1, 1)]
    for s in (-1, 1):
        c.limb([(s * 0.08, 0.1, 0, 0.074), (s * 0.084, 0.24, 0, 0.09), (s * 0.075, 0.38, 0, 0.1)], 0.02)
    fur = [c.ring((s * 0.082, 0.155, 0.002), (0.064, 0.066), 0.027, k=0.006) for s in (-1, 1)]
    # The coat: a pear, with the hem standing off the legs.
    c.blob((0, 0.42, 0), (0.198, 0.13, 0.152), k=0.03)
    c.blob((0, 0.53, 0.025), (0.196, 0.165, 0.168), k=0.04)
    c.blob((0, 0.69, 0.0), (0.17, 0.14, 0.125), k=0.05)
    fur.append(c.ring((0, 0.345, 0), (0.168, 0.128), (0.036, 0.031), k=0.01))
    # Folds pressed into the mould, by someone who had seen folds.
    for x, y0, y1, lean in ((-0.12, 0.40, 0.47, 0.02), (0.13, 0.39, 0.46, -0.015), (-0.055, 0.39, 0.44, 0.01), (0.07, 0.395, 0.45, 0.0), (-0.14, 0.57, 0.64, -0.03), (0.09, 0.6, 0.66, 0.03)):
        z = c.skin((x, (y0 + y1) / 2, 0), (0, 0, 1))[2]
        c.limb([(x, y0, z + 0.004, 0.004), (x + lean * 0.5, (y0 + y1) / 2, z + 0.004, 0.0075), (x + lean, y1, z, 0.003)], 0.016, "carve")
    belt = c.ring((0, 0.505, 0.022), (0.185, 0.158), (0.017, 0.027), k=0.004)
    buckle = every(between(0, -0.036, 0.036), between(1, 0.473, 0.537), lambda p: 0.1 - p[:, 2])
    hole = every(between(0, -0.02, 0.02), between(1, 0.489, 0.521), lambda p: 0.1 - p[:, 2])
    c.block((0, 0.505, 0.193), (0.036, 0.032, 0.014), round_=0.007, k=0.004)
    pleats(c, 0.33, 0.62, 9, 0.013, 5, lambda p: np.abs(p[:, 0]) - 0.03)
    pleats(c, 0.12, 0.33, 7, 0.009, 6)
    front = every(between(0, -0.021, 0.021), between(1, 0.345, 0.7), lambda p: -p[:, 2])
    c.limb([(0, 0.35, 0.153, 0.02), (0, 0.45, 0.177, 0.018)], 0.008)
    c.limb([(0, 0.56, 0.182, 0.018), (0, 0.66, 0.155, 0.018)], 0.008)
    # Arms: one hand on the belly, the other up in a wave, all in one hollow with the body.
    sleeve = [(0.155, 0.75, 0, 0.066), (0.225, 0.64, 0.02, 0.068), (0.215, 0.565, 0.09, 0.056), (0.135, 0.56, 0.158, 0.043)]
    c.limb(sleeve, 0.014)
    wave = [(-0.15, 0.75, 0, 0.064), (-0.235, 0.7, 0.02, 0.066), (-0.262, 0.775, 0.05, 0.053), (-0.255, 0.845, 0.065, 0.043)]
    c.limb(wave, 0.014)
    fur += [c.blob((0.138, 0.563, 0.162), (0.026, 0.055, 0.045), clay.rotation(yaw=-25), k=0.006), c.blob((-0.257, 0.85, 0.066), (0.053, 0.026, 0.05), k=0.006)]
    mitts = [c.blob((0.085, 0.565, 0.186), (0.047, 0.043, 0.03), k=0.006), c.limb([(0.09, 0.58, 0.19, 0.016), (0.075, 0.61, 0.185, 0.014)], 0.008),
             c.limb([(-0.255, 0.885, 0.068, 0.036), (-0.262, 0.945, 0.07, 0.032)], 0.006), c.limb([(-0.235, 0.895, 0.075, 0.014), (-0.212, 0.925, 0.08, 0.013)], 0.006)]
    # Head
    c.blob((0, 0.865, 0.01), (0.088, 0.095, 0.085), k=0.02)
    face = every(ball((0, 0.878, 0.075), (0.066, 0.046, 0.07)), lambda p: 0.03 - p[:, 2])
    beard = [c.blob((0, 0.775, 0.082), (0.098, 0.082, 0.06), k=0.012), c.blob((0.0, 0.705, 0.105), (0.062, 0.075, 0.05), k=0.02)]
    beard += [c.blob((s * 0.078, 0.845, 0.032), (0.03, 0.062, 0.045), k=0.012) for s in (-1, 1)] + [c.blob((0, 0.84, -0.03), (0.1, 0.08, 0.075), k=0.02)] + [c.blob((s * 0.076, 0.9, 0.026), (0.026, 0.034, 0.048), k=0.012) for s in (-1, 1)]
    for x, y, lean in ((-0.055, 0.77, 0.012), (-0.022, 0.73, 0.006), (0.02, 0.735, -0.004), (0.055, 0.77, -0.014)):
        z = c.skin((x, y, 0.03), (0, 0, 1))[2]
        c.limb([(x, y + 0.035, z + 0.002, 0.003), (x + lean, y, z + 0.004, 0.007), (x + lean * 0.4, y - 0.045, z - 0.004, 0.003)], 0.01, "carve")
    beard += [c.limb([(0, 0.838, 0.125, 0.012), (s * 0.034, 0.832, 0.127, 0.018), (s * 0.074, 0.843, 0.1, 0.007)], 0.004) for s in (-1, 1)]
    mouth = c.blob((0, 0.808, 0.142), (0.017, 0.008, 0.012), k=0.004, mode="carve")
    cheeks = [c.blob((s * 0.041, 0.866, 0.083), (0.022, 0.02, 0.018), k=0.01) for s in (-1, 1)]
    nose = c.blob((0, 0.868, 0.104), (0.017, 0.015, 0.018), k=0.004)
    brows = [c.limb([(s * 0.014, 0.911, 0.092, 0.005), (s * 0.032, 0.914, 0.088, 0.007), (s * 0.054, 0.9, 0.075, 0.004)], 0.003) for s in (-1, 1)]
    c.limb([(0, 0.93, -0.012, 0.088), (0, 0.985, -0.022, 0.072), (0.028, 1.035, -0.03, 0.046), (0.082, 1.04, -0.03, 0.028), (0.112, 1.0, -0.025, 0.02)], 0.01)
    hat = [c.ring((0, 0.932, -0.006), (0.078, 0.075), (0.024, 0.025), clay.rotation(pitch=8), k=0.005), c.blob((0.118, 0.975, -0.022), 0.03, k=0.005)]
    f = c.field()
    coats = [Coat(between(1, -1, 0.024), "lit", WHITE, 0.03), Coat(either(*(grown(g, 0.003) for g in fur + hat), *(grown(g, 0.007) for g in beard)), "lit", WHITE, 0.016), Coat(front, "lit", WHITE, 0.02),
             Coat(face, "lit", SKIN, 0.012), Coat(either(*(grown(b, 0.002) for b in brows)), "lit", WHITE, 0.008, False), Coat(either(*(grown(k, -0.001) for k in cheeks), grown(nose, 0.001)), "lit", CHEEK, 0.009, False),
             Coat(grown(mouth, 0.003), "lit", (0.3, 0.02, 0.01), 0.006, False),
             Coat(grown(either(*mitts), 0.003), "lit", GREEN, 0.016), Coat(every(grown(belt, 0.006), lambda p: np.abs(p[:, 1] - 0.505) - 0.027), "plastic", BLACK, 0.018),
             Coat(buckle, "lit", GOLD, 0.014), Coat(hole, "plastic", BLACK, 0.012, False), Coat(every(grown(either(*boots), 0.004), between(1, 0.022, 0.137)), "plastic", BLACK, 0.02)]
    bulbs = [((0, 0.52, 0.05), 1.75), ((0, 0.76, 0.02), 0.13), ((0, 0.22, 0.0), 0.10)]

    def draw(m: Fine, far: bool) -> None:
        m.push((0, 0, -0.04), yaw=2, roll=2.6, pitch=1.6)
        show(m, f, coats, bulbs, far, 4060, 720, RED, 0.026, seed=3, caps=420, near=0.13, keep=lambda x, z, y: (y > 0.7) * np.clip((y - 0.6) / 0.35, 0.45, 1))
        dots(m, [((-0.027, 0.886, 0.089), 0.0095), ((0.027, 0.886, 0.089), 0.0095)], "#101014", far)
        m.pop()
        cord(m, [(0.05, 0.14, 0.03), (0.08, 0.3, 0.004), (0.32, 0.42, 0.006), (0.55, 0.36, -0.004), (0.8, 0.55, -0.012)], far=far)
        sunk(m, 0.165, 0.13, far, 3, (0, -0.02, 0))
    both(a, draw)
    a.lamp("figure", (0, -0.03, 0.52), 0.0197, WARM, 0.05)
    a.solid_circle((0, 0), 0.24, 1.0)
    return a


def figure_snowman() -> Asset:
    a = Asset("figure_snowman")
    c = Sculpt((-0.36, -0.06, -0.27), (0.36, 1.06, 0.3), 0.0045)
    c.blob((0, 0.0, 0), (0.19, 0.05, 0.16), k=0.02)
    c.blob((0, 0.215, 0), (0.235, 0.215, 0.205), k=0.02)
    c.blob((0, 0.5, 0.005), (0.18, 0.165, 0.16), k=0.025)
    c.blob((0, 0.725, 0.01), (0.135, 0.125, 0.125), k=0.02)
    brim = c.ring((0, 0.822, 0.0), (0.075, 0.072), (0.09, 0.013), clay.rotation(pitch=5, roll=-6), k=0.006)
    c.push((0, 0.82, 0), clay.rotation(pitch=5, roll=-6))
    crown = [c.limb([(0, 0, 0, 0.098), (0, 0.1, 0, 0.094), (0, 0.125, 0, 0.094)], 0.006)]
    c.block((0, 0.235, 0), (0.2, 0.05, 0.2), round_=0.004, k=0.012, mode="carve")
    band = c._own(between(1, 0.018, 0.052), (0, 0, 0), None)
    c.pop()
    scarf = [c.ring((0, 0.617, 0.008), (0.115, 0.108), (0.036, 0.032), clay.rotation(roll=4), k=0.006),
             c.limb([(0.06, 0.61, 0.13, 0.03), (0.085, 0.54, 0.165, 0.034), (0.09, 0.44, 0.17, 0.036)], 0.006), c.limb([(0.05, 0.6, 0.14, 0.026), (0.03, 0.53, 0.17, 0.03), (0.02, 0.49, 0.172, 0.03)], 0.006)]
    c.block((0.09, 0.4, 0.17), (0.06, 0.02, 0.06), round_=0.003, k=0.004, mode="carve")
    for arm in ([(-0.15, 0.55, 0.03, 0.035), (-0.215, 0.48, 0.08, 0.036), (-0.17, 0.41, 0.15, 0.03)], [(0.15, 0.55, 0.02, 0.035), (0.225, 0.5, 0.05, 0.036), (0.215, 0.42, 0.12, 0.03)]):
        c.limb(arm, 0.012)
    mitts = [c.blob((-0.14, 0.4, 0.17), (0.043, 0.036, 0.034), k=0.006), c.blob((0.2, 0.395, 0.145), (0.036, 0.043, 0.036), k=0.006)]
    nose = c.limb([(0, 0.728, 0.125, 0.021), (0.004, 0.722, 0.185, 0.009)], 0.004)
    smile = c.limb([(-0.062, 0.69, 0.108, 0.005), (-0.03, 0.664, 0.125, 0.0065), (0.03, 0.664, 0.125, 0.0065), (0.062, 0.69, 0.108, 0.005)], 0.003, "carve")
    cheeks = [ball((s * 0.067, 0.703, 0.105), 0.019) for s in (-1, 1)]
    f = c.field()
    coats = [Coat(either(*cheeks), "lit", (1.0, 0.24, 0.09), 0.01, False), Coat(grown(nose, 0.001), "lit", (0.85, 0.13, 0.01), 0.009, True), Coat(grown(smile, 0.003), "plastic", BLACK, 0.008, False),
             Coat(grown(either(*scarf), 0.003), "lit", GREEN, 0.016), Coat(every(grown(either(*scarf[1:]), 0.006), lambda p: np.abs(p[:, 1] - 0.455) - 0.011), "lit", RED, 0.014, False),
             Coat(every(grown(either(*scarf[1:]), 0.006), lambda p: np.abs(p[:, 1] - 0.495) - 0.006), "lit", RED, 0.014, False),
             Coat(grown(either(*mitts), 0.003), "lit", RED, 0.014), Coat(either(grown(brim, 0.003), every(grown(crown[0], 0.004), lambda p: 0.822 - p[:, 1])), "plastic", BLACK, 0.018),
             Coat(every(grown(crown[0], 0.006), band), "lit", RED, 0.018)]
    bulbs = [((0, 0.30, 0.03), 1.7), ((0, 0.62, 0.01), 0.16)]

    def draw(m: Fine, far: bool) -> None:
        m.push((0, 0, -0.04), yaw=-3, roll=-2.4, pitch=-1.2)
        show(m, f, coats, bulbs, far, 3790, 700, WHITE, 0.03, seed=5, caps=480, near=0.14, keep=lambda x, z, y: (y > 0.8) * 1.0)
        dots(m, [((-0.041, 0.752, 0.125), 0.013), ((0.041, 0.752, 0.125), 0.013), ((0, 0.52, 0.163), 0.015), ((0, 0.45, 0.158), 0.015), ((0, 0.31, 0.184), 0.016)], "#101014", far, 0.6)
        m.pop()
        cord(m, [(-0.05, 0.18, 0.03), (-0.1, 0.33, 0.004), (0.1, 0.5, 0.006), (0.35, 0.44, -0.004), (0.6, 0.6, -0.012)], far=far)
        sunk(m, 0.2, 0.17, far, 5)
    both(a, draw)
    a.lamp("figure", (0, -0.02, 0.25), 0.0558, WARM, 0.05)
    a.solid_circle((0, 0), 0.26, 1.0)
    return a


def figure_candle() -> Asset:
    a = Asset("figure_candle")
    c = Sculpt((-0.17, -0.06, -0.17), (0.17, 1.02, 0.17), 0.004)
    c.limb([(0, 0.0, 0, 0.104), (0, 0.035, 0, 0.104)], 0.0)
    c.limb([(0, 0.0, 0, 0.082), (0, 0.4, 0, 0.078), (0, 0.72, 0, 0.076)], 0.02)
    c.block((0, 0.80, 0), (0.12, 0.052, 0.12), round_=0.004, k=0.006, mode="carve")
    # Wax that ran down, thicker at the ends.
    rng = np.random.default_rng(4)
    wax = [c.ring((0, 0.735, 0), (0.063, 0.063), 0.02, k=0.006), c.blob((0, 0.742, 0), (0.07, 0.018, 0.07), k=0.006)]
    for i in range(9):
        t, long = i / 9 * 2 * np.pi + rng.uniform(-0.15, 0.15), rng.uniform(0.05, 0.19) * (1.3 if i % 3 == 0 else 0.8)
        x, z = np.sin(t) * 0.077, np.cos(t) * 0.077
        wax.append(c.limb([(x, 0.735, z, 0.013), (x * 1.03, 0.735 - long * 0.6, z * 1.03, 0.011), (x * 1.04, 0.735 - long, z * 1.04, 0.0155)], 0.006))
    flame = [c.limb([(0, 0.75, 0, 0.018), (0, 0.79, 0, 0.034), (0, 0.835, 0, 0.044), (0, 0.885, 0, 0.034), (0.004, 0.93, 0, 0.016), (0.008, 0.972, 0, 0.004)], 0.006)]
    # A sprig of holly in relief.
    leaf = []
    for x, y, lean in ((-0.038, 0.33, 28), (0.034, 0.345, -34), (0.005, 0.27, 86)):
        c.push((x, y, 0.074), clay.rotation(roll=lean, yaw=x * 420))
        leaf.append(c.blob((0, 0, 0), (0.05, 0.023, 0.012), k=0.004, groove=lambda x, y, z: 0.0035 * np.cos(x * 210) * np.sign(1)))
        c.pop()
    berry = [c.blob((x, y, 0.09), 0.0125, k=0.003) for x, y in ((-0.012, 0.312), (0.012, 0.316), (0.001, 0.334))]
    f = c.field()
    coats = [Coat(grown(either(*wax), 0.002), "lit", WHITE, 0.012), Coat(every(grown(flame[0], 0.004), lambda p: 0.762 - p[:, 1]), "lit", FLAME, 0.014),
             Coat(grown(either(*leaf), 0.003), "lit", GREEN, 0.011), Coat(grown(either(*berry), 0.001), "lit", (0.9, 0.05, 0.015), 0.008, False), Coat(between(1, -1, 0.03), "lit", GOLD, 0.03)]

    def draw(m: Fine, far: bool) -> None:
        m.push((0, 0, -0.03), roll=-1.5)
        # Two bulbs: one low in the column, one in the flame.
        show(m, f, coats, [((0, 0.27, 0), 1.3), ((0, 0.835, 0), 0.9)], far, 4200, 540, RED, 0.0, near=0.1, soak=0.1)
        m.pop()
        cord(m, [(0, 0.08, 0.03), (0.03, 0.2, 0.004), (-0.2, 0.33, 0.006), (-0.5, 0.3, -0.012)], far=far)
        snow_patch(m, [(0.018, 0.045, 0.72)], far)
        sunk(m, 0.104, 0.104, far, 7)
    both(a, draw)
    a.lamp("figure", (0, 0, 0.5), 0.0101, WARM, 0.05)
    a.solid_circle((0, 0), 0.13, 0.95)
    return a


def snow_patch(m: Fine, at: list[tuple[float, float, float]], far: bool, r: float = 0.034, tall: float = 0.03) -> None:
    """A little heap where a cap would melt: places in the kit's axes."""
    for x, y, z in at:
        t = np.linspace(0, np.pi / 2, 3 if far else 5)
        m.lathe([(r * np.cos(u), tall * np.sin(u)) for u in t], "snow", 6 if far else 12, (x, y, z))


def figure_cane() -> Asset:
    a = Asset("figure_cane")

    def draw(m: Fine, far: bool) -> None:
        t = np.linspace(0, np.pi * 1.06, 14)
        path = clay.smooth([(0, y, 0) for y in np.linspace(-0.04, 0.74, 9)] + [(0.105 - 0.105 * np.cos(u), 0.79 + 0.115 * np.sin(u), 0) for u in t], 24 if far else 62)
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        way = np.gradient(path, axis=0)
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        side = np.stack([way[:, 1], -way[:, 0], np.zeros(len(path))], -1)
        # The faces wind round with the stripes, so paint runs along edges: a broad stripe and a hairline beside it.
        turns = [0, 0.09, 0.18, 0.27, 0.36, 0.45, 0.55, 0.66, 0.72, 0.8, 0.9] if not far else [0, 0.15, 0.3, 0.45, 0.72]
        red = [True] * (5 if not far else 3) + [False] * 6
        if not far:
            red[7] = True
        n = len(turns)
        r = np.where(run > run[-1] - 0.012, 0.026, 0.037)
        ang = np.array(turns)[None] * 2 * np.pi - run[:, None] / 0.17 * 2 * np.pi
        out = np.cos(ang)[..., None] * side[:, None] + np.sin(ang)[..., None] * np.array([0, 0, 1.0])
        p = path[:, None] + out * r[:, None, None]
        glow = sum(much / (1 + ((p[..., 1] - y) / 0.12) ** 2) for y, much in ((0.27, 1.9), (0.64, 0.4))) + 0.04
        glow *= 0.32 + 0.68 * np.abs(out[..., 2]) ** 0.7  # As in `hollow`: dim where it turns away.
        # Behind the bend no bulb shines straight in.
        glow *= np.where(p[..., 0] > 0.12, 0.6, 1) * (1 - 0.35 * np.exp(-((out[..., 2] / 0.12) ** 2)) * (out[..., 0] ** 2 > 0.9))
        m.push((-0.06, 0, -0.03), roll=3)
        for k in range(n):
            k1 = (k + 1) % n
            rgb_ = RED if red[k] else WHITE
            i = np.arange(len(path) - 1)
            v = np.concatenate([p[:, k], p[:, k1]])
            q = np.stack([i, i + len(path), i + len(path) + 1, i + 1], -1)
            tint = np.concatenate([np.tile(rgb_, (len(v), 1)), np.concatenate([glow[:, k], glow[:, k1]])[:, None] / 8], 1)
            m.add(blender(v), q[:, ::-1] if np.dot(np.cross(v[q[0, 1]] - v[q[0, 0]], v[q[0, 2]] - v[q[0, 0]]), out[0, k]) < 0 else q, "lit", tint, smooth=True)
        end = np.vstack([p[-1], path[-1:] + way[-1:] * 0.008])
        order = [(k, (k + 1) % n, n) for k in range(n)]
        flip = np.dot(np.cross(end[1] - end[0], end[n] - end[0]), way[-1]) < 0
        m.add(blender(end), [o[::-1] if flip else o for o in order], "lit", (*WHITE, float(glow[-1].mean() / 8)))
        m.lathe([(0.075, -0.03), (0.075, 0.006), (0.066, 0.014), (0.03, 0.02)], "lit", 8 if far else 16, tint=(*WHITE, 0.05))
        bent = [(0.105 - 0.105 * np.cos(u), 0.79 + 0.115 * np.sin(u)) for u in np.linspace(0.55, 2.2, 5 if far else 10)]
        rr = np.sin(np.linspace(0.12, np.pi - 0.12, len(bent))) ** 0.6 * 0.034
        m.tube([(x, 0, z + 0.03) for x, z in bent], rr, "snow", 5 if far else 9)
        m.pop()
        cord(m, [(-0.06, 0.05, 0.02), (-0.05, 0.2, 0.004), (0.2, 0.33, 0.006), (0.5, 0.3, -0.012)], far=far)
        sunk(m, 0.075, 0.075, far, 9, (-0.06, 0, 0))
    both(a, draw)
    a.lamp("figure", (-0.06, 0, 0.4), 0.0111, WARM, 0.04)
    a.solid_circle((-0.04, 0), 0.1, 0.9)
    return a


def figure_deer() -> Asset:
    """Seen from its side, head turned to the street."""
    a = Asset("figure_deer")
    c = Sculpt((-0.42, -0.06, -0.24), (0.46, 1.2, 0.34), 0.0048)
    c.blob((0, 0.53, 0), (0.235, 0.115, 0.1), clay.rotation(roll=4), k=0.03)
    c.blob((0.15, 0.55, 0), (0.115, 0.13, 0.098), k=0.05)
    c.blob((-0.165, 0.54, 0), (0.105, 0.12, 0.102), k=0.05)
    c.limb([(0.18, 0.58, 0, 0.082), (0.235, 0.7, 0.005, 0.06), (0.26, 0.815, 0.02, 0.047)], 0.05)
    hoof = []
    for x, z, knee, foot in ((0.185, 0.05, 0.01, 0.0), (0.15, -0.05, 0.03, 0.055), (-0.19, 0.052, -0.035, -0.01), (-0.2, -0.052, -0.03, -0.05)):
        back = x < 0
        c.limb([(x, 0.5, z, 0.06 if back else 0.045), (x + (0.03 if back else 0.0), 0.36, z, 0.036 if back else 0.028), (x + knee, 0.24, z, 0.0215), (x + knee * 0.6 + foot * 0.6, 0.12, z, 0.0185), (x + foot, 0.03, z, 0.0195)], 0.02)
        hoof.append(c.limb([(x + foot, 0.045, z, 0.02), (x + foot + 0.006, 0.0, z, 0.027)], 0.004))
    tail = c.limb([(-0.255, 0.6, 0, 0.022), (-0.29, 0.615, 0, 0.026), (-0.315, 0.585, 0, 0.012)], 0.012)
    # The head, turned a good way toward the viewer.
    c.push((0.262, 0.86, 0.025), clay.rotation(yaw=48, pitch=-10))
    c.blob((0, 0, 0), (0.056, 0.058, 0.066), k=0.025)
    c.limb([(0, -0.01, 0.04, 0.042), (0, -0.026, 0.1, 0.032), (0, -0.03, 0.128, 0.026)], 0.02)
    nose = c.blob((0, -0.018, 0.152), (0.016, 0.0125, 0.011), k=0.004)
    ear, inner = [], []
    for s in (-1, 1):
        ear.append(c.limb([(s * 0.042, 0.03, -0.015, 0.014), (s * 0.085, 0.045, -0.022, 0.024), (s * 0.13, 0.05, -0.025, 0.006)], 0.008))
        inner.append(c.blob((s * 0.088, 0.045, 0.005), (0.03, 0.012, 0.012), k=0.004, mode="carve"))
    horn = []
    for s in (-1, 1):
        horn += [c.limb([(s * 0.022, 0.045, -0.01, 0.0125), (s * 0.05, 0.11, -0.03, 0.0125), (s * 0.095, 0.18, -0.035, 0.011), (s * 0.092, 0.255, -0.02, 0.0085)], 0.006),
                 c.limb([(s * 0.052, 0.115, -0.03, 0.0105), (s * 0.05, 0.16, 0.005, 0.009), (s * 0.042, 0.2, 0.015, 0.0075)], 0.008),
                 c.limb([(s * 0.092, 0.175, -0.035, 0.010), (s * 0.135, 0.21, -0.045, 0.009), (s * 0.15, 0.25, -0.04, 0.0075)], 0.008)]
    eyes = [((s * 0.047, 0.012, 0.038), 0.0095) for s in (-1, 1)]
    eyes = [(tuple(c.world(p)), r) for p, r in eyes]
    c.pop()
    f = c.field()
    rng = np.random.default_rng(3)
    spots = [ball((x, y, z), r) for x, y, z, r in zip(rng.uniform(-0.23, 0.12, 22), rng.uniform(0.575, 0.65, 22), np.tile((0.075, -0.075), 11), rng.uniform(0.013, 0.02, 22))]
    # Fawn sprayed over the back and neck, belly and throat left bare.
    saddle: Fn = lambda p: (0.535 + 0.03 * np.sin(p[:, 0] * 17) + np.clip(p[:, 0] - 0.17, 0, 1) * 1.2 + np.clip(p[:, 2], 0, 1) * 0.35 - p[:, 1])
    coats = [Coat(every(saddle, grown(tail, 9)), "lit", TAN, 0.03), Coat(either(*spots), "lit", WHITE, 0.011, False), Coat(grown(either(*horn), 0.004), "lit", BROWN, 0.012), Coat(grown(either(*inner), 0.0), "lit", CHEEK, 0.01, False),
             Coat(grown(nose, 0.002), "plastic", BLACK, 0.007, False), Coat(every(grown(either(*hoof), 0.004), between(1, -1, 0.055)), "plastic", rgb("#33211a"), 0.014)]

    def draw(m: Fine, far: bool) -> None:
        m.push((0, 0, -0.045), yaw=1, roll=-1.5)
        show(m, f, coats, [((0.09, 0.54, 0), 1.5), ((-0.14, 0.53, 0), 0.4)], far, 4150, 800, WHITE, 0.034, near=0.12, caps=440, seed=8, soft=0.02, keep=lambda x, z, y: (x < 0.12) * 1.0)
        dots(m, [(p, r) for p, r in eyes], "#101014", far, 1.0)
        m.pop()
        cord(m, [(-0.2, 0.05, 0.3), (-0.26, 0.09, 0.12), (-0.3, 0.2, 0.004), (-0.5, 0.42, 0.006), (-0.9, 0.5, -0.012)], far=far)
        if not far:
            for k, (x, y) in enumerate(((0.185, -0.05), (0.2, 0.05), (-0.2, -0.052), (-0.24, 0.052))):
                sunk(m, 0.022, 0.022, True, k, (x, y, 0.0))
    both(a, draw)
    a.lamp("figure", (0.05, 0, 0.54), 0.0282, WARM, 0.05)
    a.solid_box(-0.3, -0.14, 0.32, 0.12, 0.9)
    return a


def person(m: Fine, far: bool, tall: float, robe: tuple[float, ...], cloak: tuple[float, ...], kneel: bool, bow: float, beard: bool = False, staff: bool = False, seed: int = 0) -> None:
    """A praying figure in a cloak: one mould for all of them, near enough."""
    c = Sculpt((-0.24, -0.05, -0.26), (0.26, 0.86, 0.27), 0.005)
    c.push((0, 0, 0), None, tall / 0.8)
    hem = 0.33 if kneel else 0.0
    if kneel:
        c.blob((0, 0.05, -0.03), (0.17, 0.1, 0.2), k=0.03)
        c.blob((0, 0.15, -0.02), (0.135, 0.15, 0.13), k=0.05)
    else:
        c.limb([(0, 0.0, 0, 0.15), (0, 0.25, 0, 0.12), (0, 0.45, 0, 0.115), (0, 0.55, 0, 0.1)], 0.02)
    y = -0.2 * bool(kneel)
    c.blob((0, 0.47 + y, 0), (0.13, 0.13, 0.1), k=0.05)
    head_at = (0, 0.665 + y, 0.02 + bow * 0.05)
    c.push(head_at, clay.rotation(pitch=-bow * 30))
    c.blob((0, 0.005, -0.012), (0.083, 0.094, 0.085), k=0.02)
    c.blob((0, -0.006, 0.05), (0.052, 0.068, 0.062), k=0.006, mode="carve")
    # The face is a sculpture of its own, twice as fine, set into the hood.
    middle = c.world((0, -0.006, 0.0))
    fine = Sculpt(middle - 0.115, middle + 0.115, 0.0029)
    fine.stack = [c.stack[-1]]
    fine.push((0, -0.006, 0.004))
    features, front_ = visage(fine, beard)
    head = fine.field()
    c.pop()
    for s in (-1, 1):
        c.limb([(s * 0.105, 0.55 + y, 0, 0.056), (s * 0.135, 0.43 + y, 0.05, 0.052), (s * 0.055, 0.435 + y, 0.125, 0.042)], 0.02)
    hands = [c.limb([(s * 0.02, 0.44 + y, 0.145, 0.02), (s * 0.008, 0.5 + y, 0.155, 0.013)], 0.004) for s in (-1, 1)]
    # The cloak's folds hang from the shoulders.
    # First the many small ones, then a few deep ones.
    pleats(c, 0.02, (0.56 + y) * tall / 0.8, 9, 0.02 * tall / 0.8, seed)
    rng = np.random.default_rng(seed)
    low = 0.06
    for t in np.linspace(-2.6, 2.6, 13):
        if abs(t) < 0.35:
            continue
        t += rng.uniform(-0.08, 0.08)
        pts = []
        for h_, sink in ((0.5 + y, 0.004), ((0.5 + y + low) / 2, 0.012), (low, 0.011)):
            d = (np.sin(t), 0, np.cos(t))
            q = c.skin((0, h_, -0.01), d)
            pts.append((*(q + np.array(d) * 0.006), 0.006 + sink))
        c.limb(pts, 0.02, "carve")
    front = every(lambda p: np.abs(p[:, 0]) - (0.035 + 0.1 * np.clip((0.62 + y) * tall / 0.8 - p[:, 1], 0, 1)), lambda p: -p[:, 2], lambda p: p[:, 1] - (0.58 + y) * tall / 0.8)
    pole = c.limb([(0.165, 0.0, 0.09, 0.0095), (0.16, 0.45, 0.1, 0.0095), (0.155, 0.74, 0.09, 0.0095), (0.12, 0.8, 0.09, 0.0095), (0.09, 0.76, 0.09, 0.0085)], 0.003) if staff else None
    c.pop()
    del hem
    f = c.field()
    coats = [Coat(front, "lit", robe, 0.024), Coat(grown(either(*hands), 0.003), "lit", SKIN, 0.01)]
    if pole:
        coats += [Coat(grown(pole, 0.003), "lit", BROWN, 0.012)]
    s = tall / 0.8
    bulbs = [((0, (0.33 + y * 0.7) * s, 0.03), 1.5), ((0, (0.60 + y) * s, 0.02), 0.34)]
    show(m, f, coats, bulbs, far, 1480, 190, cloak, 0.016, near=0.1, caps=150, seed=seed, seam=False, keep=lambda x, z, q: (q > (0.665 + y) * s) * 1.0)
    # The hood shades it a little at the brow; the light comes up from the breast.
    glow = hollow(head, bulbs, 0.1, 0.05)
    lit = lambda p, n: np.clip(0.1 + 0.42 * glow(p, n), 0.06, 0.34) * (0.72 + 0.28 * np.clip(n[:, 2], 0, 1)) * (1 - 0.35 * np.clip((p[:, 1] - middle[1]) / (0.07 * s), 0, 1))
    lay(m, head, 90 if far else 700, "lit", SKIN, features, lit, far, longest=0.03, wash=airbrushed(SKIN, [q._replace(tag="solid") if q.mat != "lit" else q for q in features], lit, 0.008, head), drop=lambda p: 0.016 - front_(p))


def figure_nativity() -> Asset:
    a = Asset("figure_nativity")

    def draw(m: Fine, far: bool) -> None:
        for x, y, yaw, args in ((-0.42, 0.02, 32, (0.86, (0.9, 0.42, 0.16), BLUE, True, 0.75, False, False, 1)), (0.40, 0.12, -28, (0.8, TAN, (0.36, 0.045, 0.012), False, 0.5, True, True, 2)),
                                (0.83, -0.16, -52, (0.72, WHITE, (0.09, 0.115, 0.018), True, 0.35, False, False, 3))):
            m.push((x, y, -0.03), yaw=yaw)
            person(m, far, *args)
            m.pop()
            sunk(m, 0.17 if args[3] else 0.15, 0.17 if args[3] else 0.15, far, args[-1], (x, y, 0))
        # The crib: a trough on crossed legs, straw, a child asleep.
        c = Sculpt((-0.25, -0.05, -0.17), (0.25, 0.4, 0.17), 0.0045)
        for s in (-1, 1):
            for z in (-1, 1):
                c.limb([(s * 0.15, 0, z * 0.09, 0.014), (s * 0.13, 0.24, -z * 0.1, 0.014)], 0.004)
        c.push((0, 0.2, 0))
        tub = c.shape_at(lambda x, y, z: np.maximum(np.maximum(np.abs(x) - 0.185 - y * 0.2, np.abs(z) - 0.075 - y * 0.45), np.abs(y) - 0.055), (0, 0, 0), (0.2, 0.06, 0.12), k=0.004)
        c.pop()
        del tub
        straw = [c.blob((0, 0.252, 0), (0.185, 0.035, 0.098), k=0.006, groove=lambda x, y, z: 0.004 * np.sin(x * 160 + z * 60) * np.sin(z * 150))]
        child = [c.limb([(-0.05, 0.285, 0, 0.042), (0.06, 0.282, 0, 0.038), (0.125, 0.275, 0, 0.026)], 0.008)]
        head = c.blob((-0.105, 0.3, 0.004), (0.04, 0.038, 0.037), k=0.004)
        halo = c.ring((-0.125, 0.29, 0), (0.05, 0.055), (0.011, 0.01), clay.rotation(roll=20), k=0.004)
        f = c.field()
        m.push((0, -0.1, -0.02), yaw=-6)
        show(m, f, [Coat(grown(either(*straw), 0.003), "lit", GOLD, 0.018), Coat(grown(halo, 0.002), "lit", (1, 0.4, 0.05), 0.011), Coat(grown(child[0], 0.003), "lit", WHITE, 0.014), Coat(grown(head, 0.002), "lit", SKIN, 0.011),
                      *(thread_([(-0.118 + dx, 0.3185), (-0.112 + dx, 0.3165), (-0.106 + dx, 0.3185)], 0.0009, (0, 1), lambda p: 0.03 - p[:, 2], "plastic", rgb("#2a1710")) for dx in (0.0,))],
                      [((0, 0.24, 0), 1.3)], far, 1300, 130, BROWN, 0.0, seam=False, near=0.1)
        m.pop()
        cord(m, [(-0.42, 0.18, 0.02), (-0.3, 0.32, 0.004), (0.1, 0.25, 0.006), (0.35, 0.36, 0.004), (0.8, 0.3, 0.005), (1.2, 0.6, -0.012)], far=far)
    both(a, draw)
    for x, y, z, much in ((-0.42, 0, 0.25, 0.0082), (0.4, 0.1, 0.3, 0.0082), (0.83, -0.16, 0.2, 0.0068), (0, -0.1, 0.24, 0.0041)):
        a.lamp("figure", (x, y, z), much, WARM, 0.05)
    for x, y, r in ((-0.42, 0.02, 0.2), (0.4, 0.12, 0.17), (0.83, -0.16, 0.17)):  # The manger is too low to stop anybody.
        a.solid_circle((x, y), r, 0.7)
    return a


def figure_star() -> Asset:
    """The star over Bethlehem, on a broomstick."""
    a = Asset("figure_star")
    c = Sculpt((-0.36, 0.75, -0.09), (0.36, 1.86, 0.09), 0.005)
    tips = [(0.36, 90), (0.13, 112.5), (0.21, 135), (0.115, 157.5), (0.3, 180), (0.115, 202.5), (0.21, 225), (0.13, 247.5), (0.52, 270), (0.13, 292.5), (0.21, 315), (0.115, 337.5), (0.3, 0), (0.115, 22.5), (0.21, 45), (0.13, 67.5)]
    out = [(r * np.cos(np.radians(t)), 1.42 + r * np.sin(np.radians(t))) for r, t in tips]
    flat = inside(out, (0, 1))
    x, y, z = np.meshgrid(*[v.ravel() for v in c.axes()], indexing="ij")
    d = np.concatenate([flat(q) for q in np.array_split(np.stack([x[:, :, 0].ravel(), y[:, :, 0].ravel()], -1), 40)]).reshape(x.shape[:2])
    c.f = np.maximum(np.maximum(np.abs(z) - np.clip(-d * 0.95, 0, 0.075)[..., None], d[..., None]), -0.05).astype(np.float32)
    f = c.field()
    core = ball((0, 1.42, 0), 0.105)
    rim: Fn = lambda p: -0.012 - flat(p)

    def draw(m: Fine, far: bool) -> None:
        m.push((0, 0, 0), roll=-2.5)
        show(m, f, [Coat(rim, "lit", GOLD, 0.02, False), Coat(grown(core, 0), "lit", (1, 0.5, 0.18), 0.03, False)], [((0, 1.42, 0), 1.9)], far, 2300, 380, FLAME, 0.03, near=0.13, soak=0.2, caps=300, seam=False, steep=2.5)
        m.tube([(0, 0.03, -0.2), (0, 0.03, 1.3)], 0.013, "wood_raw", 5 if far else 8)
        m.pop()
        cord(m, [(0.03, 0.05, 1.3), (0.06, 0.05, 1.05), (0.045, 0.052, 0.6), (0.06, 0.06, 0.2), (0.12, 0.13, 0.01), (0.35, 0.3, 0.005), (0.7, 0.35, -0.012)], far=far)
    both(a, draw)
    a.lamp("figure", (0.06, 0, 1.42), 0.0356, WARM, 0.05)
    a.solid_circle((0, 0.03), 0.07, 1.8)
    return a


ASSETS = [figure_santa, figure_snowman, figure_deer, figure_candle, figure_cane, figure_nativity, figure_star]
