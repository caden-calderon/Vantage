"""Behind the retired teachers' house: thirteen apple trees of three years, in rows like desks, each wrapped for the night and called by its number. One has nothing round it; its sacking lies folded on the bench,
beside two cushions and a cup that still steams. By the kitchen step hangs the bell of their school; somebody has just let go of its rope.
Where every tree stands is said here once (`TREES`), and tools/backs/candles.json is made from it: out/v5/candles/yard/places.py. An asset looks as in the lot: x to the right as seen from the street, y away from it, so that the bench looks toward -y.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import NamedTuple

from by_grandmother import beam
from by_ladder import land, over
from handtools import loft
from kit import Mesh, Tint
from shape import Array, Asset, Fine, both, clay, np, plain
from things import heap, ridge


def said(file: str, name: str) -> object:
    """A constant of the house's inside, read out of its file: those modules share names with the props' own and cannot be imported beside them."""
    tree = ast.parse((Path(__file__).resolve().parents[1] / "candles" / file).read_text())
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == name)


NUMBERS: dict[str, str] = said("camodel.py", "NUMBERS")  # type: ignore[assignment]
ORDER: tuple[str, ...] = said("casecret.py", "ORDER")  # type: ignore[assignment]
LOT = "candles"
SACK = np.array(plain("#94794c", "cloth_plain")[:3])
RIME = np.array(plain("#c4c8c8", "cloth_plain")[:3])
STRING: Tint = plain("#c9b891", "cloth_plain")
ZINC: Tint = plain("#a9aeae", "metal")
BARK, YOUNG = np.array((0.42, 0.40, 0.39)), np.array((0.40, 0.28, 0.24))
"""An apple's stem is grey and brown and smooth; what has grown this summer is dark red."""

COLUMNS = (4.9, 2.7, 0.5, -1.7, -3.9)
LANES = (15.2, 13.0, 10.8)
"""How far behind the front the three rows stand. Read as she reads them from the bench: her left is the lot's right."""
BENCH = (-0.6, 17.75)
BESIDE = (1.15, 17.35)
"""Where 1532 stands: not in its row but by the bench, where the lantern is, as a desk is pulled up to the teacher's. Its own place, the last of the front row, has a stake and nothing else."""
"""Before the second aisle, so that nothing stands between it and the round window."""


class Kind(NamedTuple):
    """What one of the trees is like. neck: where the sacking ends and the first limb begins; limbs: azimuth in degrees, height over the neck, length, how steep it starts (degrees from upright)."""

    tall: float
    neck: float
    seed: int
    bend: float
    limbs: tuple[tuple[float, float, float, float], ...]
    apples: int = 0


KINDS = {
    "a": Kind(2.18, 0.80, 11, 0.05, ((10, 0.05, 0.86, 52), (140, 0.12, 0.80, 48), (255, 0.20, 0.72, 50), (70, 0.42, 0.58, 44), (200, 0.56, 0.50, 42)), 1),
    "b": Kind(2.02, 0.74, 23, -0.08, ((35, 0.04, 0.78, 58), (165, 0.09, 0.90, 46), (290, 0.16, 0.74, 54), (110, 0.36, 0.60, 48), (235, 0.50, 0.46, 40))),
    "c": Kind(2.34, 0.82, 37, 0.03, ((90, 0.05, 0.92, 44), (215, 0.13, 0.84, 50), (330, 0.22, 0.80, 46), (150, 0.46, 0.60, 40), (20, 0.62, 0.52, 38)), 1),
    "last": Kind(1.86, 0.76, 41, 0.04, ((60, 0.05, 0.74, 54), (185, 0.11, 0.70, 48), (310, 0.17, 0.72, 50), (120, 0.38, 0.46, 44))),
    "bare": Kind(2.10, 0.78, 53, -0.05, ((25, 0.05, 0.84, 52), (150, 0.12, 0.78, 50), (270, 0.21, 0.76, 48), (85, 0.44, 0.56, 42), (205, 0.55, 0.50, 44)), 1),
}


class Tree(NamedTuple):
    house: str
    x: float
    y: float
    kind: str
    yaw: float
    scale: float


def _trees() -> tuple[Tree, ...]:
    """In the order of the register. Each is turned so that its lowest limbs keep clear of its stake, which stands at -x with all of them."""
    kinds = ("a", "c", "b", "a", "bare", "b", "a", "c", "b", "a", "c", "b", "last")
    sizes = (0.98, 0.94, 1.04, 0.90, 1.0, 0.96, 1.05, 0.90, 0.92, 1.0, 1.0, 1.06, 1.0)
    out = []
    for i, name in enumerate(ORDER):
        k, turn = kinds[i], (0.0, 131.0, 47.0, 221.0, 0.0, 305.0, 88.0, 169.0, 262.0, 19.0, 197.0, 118.0, 0.0)[i]
        best = max(range(-40, 41, 5), key=lambda d: min(abs((az + turn + d - 180 + 180) % 360 - 180) for az, up, *_ in KINDS[k].limbs if up < 0.3) - 0.3 * abs(d))
        yaw = 0.0 if k in ("last", "bare") else math.radians((turn + best) % 360)
        x, y = BESIDE if k == "bare" else (COLUMNS[i % 5], LANES[i // 5])
        out.append(Tree(name, x, y, k, round(yaw, 3), sizes[i]))
    return tuple(out)


TREES = _trees()
THINGS = [*((f"candles_tree_{t.kind}", t.x, -t.y, t.yaw, t.scale) for t in TREES), ("candles_rows", 0.0, -13.0, 0, 1), ("candles_bench", BENCH[0], -BENCH[1], 0, 1), ("candles_bell", 2.55, -9.15, 0, 1)]


# --- Wood
class Limb(NamedTuple):
    p: Array
    r: Array
    sides: int
    order: int


@cache
def grown(kind: str) -> tuple[Limb, ...]:
    """Stem, limbs, this year's shoots, and the short knuckles an apple flowers on."""
    k = KINDS[kind]
    rng = np.random.default_rng(k.seed)
    out = []
    top = k.tall
    stem = clay.smooth([(0, 0, -0.06), (0.006, -0.004, 0.35 * k.neck), (-0.004, 0.004, k.neck), (k.bend * 0.5, 0.018, k.neck + 0.36 * (top - k.neck)), (k.bend * 0.3, -0.02, k.neck + 0.7 * (top - k.neck)), (k.bend, 0.01, top)], 11)
    r = np.interp(stem[:, 2], (-0.06, 0.0, 0.1, k.neck, k.neck + 0.45, top), (0.036, 0.034, 0.029, 0.0235, 0.0135, 0.0030))
    out.append(Limb(stem, r, 6, 0))
    for az, up, long, steep in k.limbs:
        at = np.array([np.interp(k.neck + up, stem[:, 2], stem[:, j]) for j in range(3)])
        t, a = math.radians(az), math.radians(steep)
        d = np.array((math.sin(a) * math.cos(t), math.sin(a) * math.sin(t), math.cos(a)))
        side = np.array((-math.sin(t), math.cos(t), 0))
        q = [at]
        for j in range(4):  # it bends upward as it goes, a little to and fro at each year's knot
            d = d + (0, 0, 0.17) + side * rng.uniform(-0.20, 0.20)
            d /= np.linalg.norm(d)
            q.append(q[-1] + d * long / 4 * (1.12, 1.08, 0.95, 0.85)[j])
        q = np.array(q)
        own = 0.0125 - 0.0065 * up
        w = own * np.array((1.12, 0.86, 0.68, 0.46, 0.24))
        out.append(Limb(q, w, 6 if up < 0.3 else 5, 1))
        for j in range(3 if up < 0.3 else 2):  # shoots
            u = (0.42, 0.66, 0.84)[j] + rng.uniform(-0.05, 0.05)
            i = min(int(u * 4), 3)
            s = q[i] + (q[i + 1] - q[i]) * (u * 4 - i)
            along = (q[i + 1] - q[i]) / np.linalg.norm(q[i + 1] - q[i])
            e = along * 0.62 + side * (0.75 if j % 2 else -0.75) * rng.uniform(0.8, 1.2) + (0, 0, 0.35)
            e /= np.linalg.norm(e)
            n = float(rng.uniform(0.17, 0.34)) * (1.1 - 0.35 * u)
            bend = e + (0, 0, 0.30)
            out.append(Limb(np.array([s, s + e * n * 0.5, s + e * n * 0.5 + bend / np.linalg.norm(bend) * n * 0.5]), np.array((0.0036, 0.0028, 0.0017)), 3, 2))
        for u in (0.24, 0.55):  # knuckles
            i = min(int(u * 4), 3)
            s = q[i] + (q[i + 1] - q[i]) * (u * 4 - i)
            e = np.array((0, 0, 0.8)) + side * rng.uniform(-1, 1) + d * 0.3
            e /= np.linalg.norm(e)
            out.append(Limb(np.array([s, s + e * 0.022, s + e * 0.036]), np.array((0.0042, 0.0058, 0.0012)), 3, 3))
    return tuple(out)


def wood(m: Fine, kind: str, far: bool, bare: bool = False) -> None:
    k = KINDS[kind]
    for b in grown(kind):
        if far and b.order > 1:
            if b.order == 2:
                m.tube([b.p[0], b.p[-1]], [0.0052, 0.004], "bark_maple", 3, (*(YOUNG * 0.9), 0.0), caps=False)
            continue
        p, r = b.p, b.r
        if b.order == 0 and not bare:  # nothing under the sacking
            some = p[:, 2] > k.neck - 0.20
            p, r = p[some], r[some]
        if far:
            p, r = p[:: 2 if b.order else 3], r[:: 2 if b.order else 3]
            if b.order == 0:
                p, r = np.vstack([p, b.p[-1]]), np.r_[r, b.r[-1]]
        n = 4 if far and b.order == 0 else 3 if far else b.sides
        first = len(m.tints)
        m.tube(p, r, "bark_maple", n, (0.5, 0.5, 0.5, 0.0), caps=False)
        age = np.clip((r - 0.003) / 0.012, 0, 1)
        ring = np.array([YOUNG * (1 - q) + BARK * q for q in age])
        for f in range(first, len(m.tints)):  # darker toward the tips and under each fork
            j = (f - first) // n
            c = np.stack([ring[j], ring[j], ring[j + 1], ring[j + 1]])
            m.tints[f] = np.c_[c, np.zeros(4)]


def lying(m: Fine, kind: str, far: bool) -> None:
    """Snow along whatever is flat enough to hold it: in lengths, thicker here and thinner there, gone where the wind has shaken the end of a shoot."""
    rng = np.random.default_rng(KINDS[kind].seed + 5)
    for b in grown(kind):
        if b.order not in (1, 2) or far and b.order == 2:
            continue
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(b.p, axis=0), axis=1))]
        stretches = ((0.04, rng.uniform(0.34, 0.50)), (rng.uniform(0.54, 0.62), rng.uniform(0.80, 0.93))) if b.order == 1 else ((0.08, rng.uniform(0.5, 0.95)),)
        for lo, hi in stretches:
            if b.order == 2 and rng.uniform() < 0.25:
                continue
            n = 2 if far else 4 if b.order == 1 else 3
            s = np.linspace(lo, hi, n) * run[-1]
            p = np.stack([np.interp(s, run, b.p[:, j]) for j in range(3)], -1)
            r = np.interp(s, run, b.r)
            d = np.gradient(p, axis=0)
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            flat = np.sqrt(1 - d[:, 2] ** 2)
            up = np.array((0, 0, 1.0)) - d * d[:, 2:]
            up /= np.linalg.norm(up, axis=1, keepdims=True)
            side = np.cross(d, up)
            much = np.clip((flat - 0.35) / 0.4, 0.15, 1) * rng.uniform(0.65, 1.25, n)
            much[[0, -1]] *= 0.25
            half, tall = np.maximum(r * 1.05, 0.0042) * (0.55 + 0.45 * np.minimum(much, 1)), (0.0055 + 0.95 * r) * much
            prof = ((-1, 0.0), (0, 1.0), (1, 0.0)) if far or b.order == 2 else ((-1.0, -0.1), (-0.62, 0.78), (0.55, 0.86), (1.0, -0.1))
            v = np.stack([p + side * (x * half)[:, None] + up * (r * (0.45 if abs(x) > 0.9 else 0.9) + z * tall)[:, None] for x, z in prof], 1).reshape(-1, 3)
            w = len(prof)
            m.add(v, [(i * w + j, i * w + j + 1, (i + 1) * w + j + 1, (i + 1) * w + j)[::-1] for i in range(n - 1) for j in range(w - 1)], "snow", uv=v[:, :2] + v[:, 2:], smooth=True)


def shrivelled(m: Fine, kind: str) -> None:
    """The one nobody reached: brown, drawn together round its stalk, a pinch of snow in the hollow."""
    limbs = [b for b in grown(kind) if b.order == 1]
    b = limbs[1]
    q = b.p[2] + (b.p[3] - b.p[2]) * 0.4
    m.tube([q, q + (0.004, 0.006, -0.010), q + (0.003, 0.007, -0.030)], 0.0014, "bark_maple", 3, (*YOUNG, 0.0), caps=False)
    m.push(tuple(q + (0.003, 0.007, -0.052)))
    a = np.arange(9) / 8 * 2 * np.pi
    rows = ((0.0015, 0.018), (0.013, 0.025), (0.0225, 0.010), (0.0165, -0.013), (0.001, -0.018))
    v = np.vstack([np.c_[r * np.cos(a) * (1 + 0.13 * np.sin(3 * a + 4 * z / 0.02)), r * np.sin(a) * (1 + 0.10 * np.cos(4 * a + z * 90)), np.full(9, z) + 0.003 * np.sin(2 * a)] for r, z in rows])
    red = np.array(plain("#6a2a18", "glaze")[:3])
    ink = np.c_[np.clip(red * (0.8 + 0.5 * np.sin(np.tile(a, 5) + 1)[:, None] ** 2), 0, 1), np.zeros(len(v))]
    m.add(v, [(i * 9 + j, i * 9 + j + 1, (i + 1) * 9 + j + 1, (i + 1) * 9 + j)[::-1] for i in range(4) for j in range(8)], "glaze", ink, smooth=True)
    heap(m, (0.001, 0, 0.0205), 0.0135, 0.009, True, 3, 1.0, 6)
    m.pop()


# --- Sacking
SIDES = 14
FOLDS = np.array((0.0, 0.52, 0.86, 1.36, 1.78, 2.22, 2.74, 3.10, 3.64, 4.02, 4.52, 4.92, 5.46, 5.84, 6.62))
"""Where its folds run up the stem, out and in by turns; the last lies over the first."""


def tied(kind: str) -> tuple[float, float, float]:
    n = KINDS[kind].neck
    return 0.15 * n, 0.51 * n, 0.87 * n


def cloth(kind: str, loose: bool = False) -> tuple[Array, Array, Array]:
    """The sleeve: corners (rows, SIDES + 1, 3), how deep each lies in a fold, and the rows' heights. It sags on each string and is drawn in by it. loose: the uppermost string is not on yet."""
    k = KINDS[kind]
    ties = tied(kind)
    h = [-0.03, ties[0] - 0.026, ties[0], ties[0] + 0.024, ties[0] + 0.10, (ties[0] + ties[1]) / 2 + 0.02, ties[1] - 0.026, ties[1], ties[1] + 0.024, ties[1] + 0.10, (ties[1] + ties[2]) / 2 + 0.02, ties[2] - 0.022, ties[2], ties[2] + 0.022, ties[2] + 0.052]
    r = [0.072, 0.049, 0.0415, 0.050, 0.064, 0.055, 0.045, 0.0375, 0.047, 0.060, 0.050, 0.041, 0.0345, 0.042, 0.053]
    if loose:
        h[10:] = [ties[2] - 0.08, ties[2] - 0.02, ties[2] + 0.03, ties[2] + 0.06, ties[2] + 0.075]
        r[9:] = [0.060, 0.062, 0.067, 0.074, 0.083, 0.090]
    h_, r_ = np.array(h), np.array(r)
    ph = np.random.default_rng(k.seed + 9).uniform(0, 6.28, 6)
    near = np.exp(-((np.abs(h_[:, None] - np.array(ties[: 2 if loose else 3])).min(1) / 0.045) ** 2))
    a, z = np.meshgrid(FOLDS, h_)
    n_ = near[:, None]
    sign = np.where(np.arange(SIDES + 1) % 2 == 0, 1.0, -1.0)
    sign[-1] = 0.6
    vary = 0.75 + 0.45 * np.sin(np.arange(SIDES + 1) * 2.3 + ph[0])
    # Narrow pleats beside the string, wide slack bellies between two of them
    out = sign * vary * (0.0062 * n_ + 0.0026 * (1 - n_)) + (1 - n_) * (0.0060 * np.sin(2 * a + ph[1] + 5 * z) + 0.0045 * np.sin(3 * a + ph[2] - 9 * z))
    out[:, -1] += 0.0065
    out = np.where(np.abs(h_[:, None] - np.array(ties[: 2 if loose else 3])).min(1)[:, None] < 1e-6, out * 0.55, out)
    R = r_[:, None] + out
    turn = 0.05 * np.sin(6 * z + ph[3]) + (1 - n_) * 0.07 * np.sin(5 * a + ph[4] + 7 * z)
    lift = np.zeros_like(R)
    lift[-1] = 0.010 * np.sin(FOLDS * 1.7 + ph[5]) + 0.006 * np.sin(FOLDS * 5 + ph[1])
    lift[-1, -1] += 0.012
    stem = grown(kind)[0].p
    cx, cy = np.interp(h_, stem[:, 2], stem[:, 0]), np.interp(h_, stem[:, 2], stem[:, 1])
    v = np.stack([cx[:, None] + R * np.cos(a + turn), cy[:, None] + R * np.sin(a + turn), z + lift], -1)
    return v, out, h_


def tent(m: Mesh, path: Array, out: Array, r: float, tint: Tint, up: Array | None = None) -> None:
    """A string that lies on something: two faces along a path, its back left out. out: which way it stands off, for each point."""
    d = np.gradient(path, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    out = out / np.linalg.norm(out, axis=1, keepdims=True)
    s = np.cross(d, out)
    v = np.vstack([path + s * r, path + out * r, path - s * r])
    n = len(path)
    m.add(v, [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(2) for i in range(n - 1)], "cloth_plain", tint, smooth=True)


def string(m: Fine, kind: str, which: int, turns: int = 2, ends: bool = True, loose: bool = False) -> Array:
    """Round and round from fold to fold, and a knot; gives the place of the knot."""
    v, _, h = cloth(kind, loose)
    i = int(np.abs(h - tied(kind)[which]).argmin())
    ring = v[i, 0:-1:2]
    c = v[i, :-1].mean(0)
    p = np.array([ring[j % len(ring)] for j in range(turns * len(ring) + 1)])
    p[:, 2] = c[2] + np.linspace(-0.0036, 0.0036, len(p)) * (turns - 1) + 0.0012 * np.sin(np.arange(len(p)) * 2.6)
    o = (p - c) * (1, 1, 0)
    p = p + o / np.linalg.norm(o, axis=1, keepdims=True) * 0.0012
    tent(m, p, o, 0.0034, STRING)
    way = o[0] / np.linalg.norm(o[0])
    side = np.cross((0, 0, 1), way)
    at = p[0] + way * 0.0035 + (0, 0, 0.003)
    m.add(at + np.array([side * 0.0085, way * 0.006, -side * 0.0085, (0, 0, 0.0065), (0, 0, -0.0065), -way * 0.004]), [(0, 1, 3), (1, 2, 3), (1, 0, 4), (2, 1, 4)], "cloth_plain", STRING, smooth=True)
    if ends:
        for s, long in ((1, 0.052), (-1, 0.040)):
            q = np.array([at, at + side * s * 0.016 + way * 0.007 - (0, 0, 0.010), at + side * s * 0.021 + way * 0.004 - (0, 0, long)])
            m.tube(q, 0.0026, "cloth_plain", 3, STRING, caps=False)
    return at


def wrapping(m: Fine, kind: str, far: bool, loose: bool = False) -> None:
    v, deep, h = cloth(kind, loose)
    k = KINDS[kind]
    rng = np.random.default_rng(k.seed + 2)
    if far:
        v, deep, h = v[[0, 2, 4, 7, 9, 12, 14]][:, ::2], deep[[0, 2, 4, 7, 9, 12, 14]][:, ::2], h[[0, 2, 4, 7, 9, 12, 14]]
    n, rows = v.shape[1], len(h)
    dark = np.clip(1.0 + deep * 55, 0.55, 1.22)
    # Frost: on the backs of the folds, most near the snow and where the cloth hangs out
    out = v - v[:, :-1].mean(1)[:, None]
    wide = np.linalg.norm(out[..., :2], axis=-1)
    rime = np.clip(0.05 + deep * 38 + 0.34 * np.exp(-np.clip(h, 0, None) / 0.10)[:, None] + 9 * (wide - 0.055) + rng.uniform(-0.09, 0.09, deep.shape), 0, 0.62)[..., None]
    c = np.clip(SACK * dark[..., None], 0, 1) * (1 - rime) + RIME * rime
    c = np.concatenate([c, np.zeros((rows, n, 1))], -1).reshape(-1, 4)
    a = np.linspace(0, 1, n)
    uv = np.stack(np.broadcast_arrays(a[None] * 0.36, h[:, None]), -1).reshape(-1, 2)
    f = [(i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j) for i in range(rows - 1) for j in range(n - 1)]
    p = v.reshape(-1, 3)
    m.add(p, f, "cloth_plain", c, uv, smooth=True)
    # Within the frill one sees its other side
    last = (rows - 2) * n if not loose else max(rows - 5, 0) * n
    m.add(p[last:], [q[::-1] for q in ((i - last // n) * n + j + np.array((0, 1, n + 1, n)) for i in range(last // n, rows - 1) for j in range(n - 1))], "cloth_plain", c[last:] * (0.5, 0.5, 0.5, 1), smooth=True)
    if far:
        return
    # The edge that lies over the rest: as thick as sacking is
    e = v[:, -1]
    away = out[:, -1] / np.linalg.norm(out[:, -1], axis=1, keepdims=True)
    q = np.vstack([e, e - away * (0.011, 0.011, 0)])
    m.add(q, [(i, rows + i, rows + i + 1, i + 1) for i in range(rows - 1)], "cloth_plain", (*(SACK * 0.55), 0.0))


def footing(m: Fine, r: float, tall: float, wide: float, far: bool, seed: int, at: Sequence[float] = (0, 0)) -> None:
    """Snow that has blown against something thin: close round it, higher in the lee, gone under the lawn's own at a foot's distance."""
    rng = np.random.default_rng(seed)
    n = 5 if far else 10
    a = np.arange(n + 1) / n * 2 * np.pi
    ph = rng.uniform(0, 6.28, 3)
    lump = 1 + 0.35 * np.sin(a + ph[0]) + 0.16 * np.sin(3 * a + ph[1])
    rows = [(r - 0.015, tall * lump), (r + 0.32 * wide, 0.42 * tall * lump), (r + wide * (1 + 0.2 * np.sin(2 * a + ph[2])), np.full(n + 1, -0.05))]
    v = np.vstack([np.stack([at[0] + q * np.cos(a), at[1] + q * np.sin(a), z], -1) for q, z in rows])
    m.add(v, [(i * (n + 1) + j, (i + 1) * (n + 1) + j, (i + 1) * (n + 1) + j + 1, i * (n + 1) + j + 1) for i in range(2) for j in range(n)], "snow", uv=v[:, :2], smooth=True)


def tree(kind: str) -> Asset:
    a = Asset(f"candles_tree_{kind}")
    k = KINDS[kind]

    def draw(m: Fine, far: bool) -> None:
        wood(m, kind, far)
        lying(m, kind, far)
        wrapping(m, kind, far)
        footing(m, 0.066, 0.055, 0.22, far, k.seed)
        if not far:
            for i in range(3):
                string(m, kind, i)
            if k.apples:
                shrivelled(m, kind)
    both(a, draw, 0)
    a.solid_circle((0, 0), 0.055, k.neck)
    return a


def candles_tree_a() -> Asset:
    """Wrapped from the snow to its first fork, tied three times."""
    return tree("a")


def candles_tree_b() -> Asset:
    """The broad one."""
    return tree("b")


def candles_tree_c() -> Asset:
    """The tallest."""
    return tree("c")


def candles_tree_bare() -> Asset:
    """1532: nothing round it. Where it was grafted its stem has a knee; three pale rings where string has been every winter but this one."""
    a = Asset("candles_tree_bare")
    k = KINDS["bare"]

    def draw(m: Fine, far: bool) -> None:
        lying(m, "bare", far)
        footing(m, 0.030, 0.06, 0.20, far, k.seed)
        wood(m, "bare", far, True)
        if far:
            return
        loft(m, [((0.002, -0.001, z), (r, 0, 0), (0, r * 0.94, 0), 2) for z, r in ((0.085, 0.029), (0.105, 0.0365), (0.13, 0.0385), (0.155, 0.033), (0.185, 0.0275))], "bark_maple", (*(BARK * 0.8), 0.0), 9, caps=False)
        for z in tied("bare"):
            r = float(np.interp(z, grown("bare")[0].p[:, 2], grown("bare")[0].r)) + 0.0009
            c = [np.interp(z, grown("bare")[0].p[:, 2], grown("bare")[0].p[:, j]) for j in (0, 1)]
            m.lathe([(r, z - 0.006), (r, z + 0.006)], "bark_maple", 9, (*c, 0), (0.62, 0.57, 0.50, 0.0))
        s = np.array([(0.030 * math.cos(q), 0.030 * math.sin(q)) for q in np.linspace(2.2, 4.0, 5)])  # the wind has blown some against it
        v = np.vstack([np.c_[s * (1.02 + 0.10 * math.sin(math.pi * u)), np.full(5, 0.03 + 0.62 * u)] for u in np.linspace(0, 1, 6)])
        m.add(v, [(i * 5 + j, i * 5 + j + 1, (i + 1) * 5 + j + 1, (i + 1) * 5 + j) for i in range(5) for j in range(4)], "snow", uv=v[:, 1:], smooth=True)
        shrivelled(m, "bare")
    both(a, draw, 0)
    a.solid_circle((0, 0), 0.05, k.neck)
    return a


# --- What was left at the last one
def bundle(m: Fine, w: float, d: float, layers: int, thick: float, seed: int, far: bool) -> None:
    """Sacking folded and folded again, lying on its frame's floor: each layer rounds over at the fold in front, its raw edges behind."""
    rng = np.random.default_rng(seed)
    for i in range(1 if far else layers):
        t = thick * (layers if far else 1)
        z0 = thick * i
        dx, dy = (0, 0) if far else rng.uniform(-0.006, 0.006, 2)
        rows = []
        for u in (0, 1) if far else (0.0, 0.03, 0.5, 0.97, 1.0):
            e = 0.55 if u in (0.0, 1.0) and not far else 1.0
            rows.append(((dx + w * (u - 0.5), dy + 0.004 * math.sin(5 * u + i), z0 + t * 0.52 + 0.003 * math.sin(4 * u + 2 * i)), (0, d / 2 * (0.97 + 0.03 * e) * (1 + 0.012 * math.sin(6 * u + i)), 0), (0, 0, t * 0.55 * e), 3.2))
        shade = 0.92 + 0.10 * (i % 2)
        loft(m, rows, "cloth_plain", (*(SACK * shade), 0.0), 6 if far else 10)


def spade(m: Fine, far: bool) -> None:
    """A garden spade, its foot at the origin, z its handle: ash, a riveted socket, a D to hold it by."""
    ash, steel = plain("#a5834f", "wood_raw"), plain("#6e7072", "metal")
    n = 4 if far else 9
    m.tube([(0, 0, 0.36), (0, 0.004, 0.60), (0, 0, 0.94)], [0.0165, 0.0165, 0.0155], "wood_raw", n, ash, caps=False)
    for s in (-1, 1):
        m.tube([(0, 0, 0.93), (s * 0.030, 0, 0.968), (s * 0.048, 0, 1.02)], [0.012, 0.0085, 0.0090], "wood_raw", 3 if far else 6, ash, caps=False)
    m.tube([(-0.055, 0, 1.022), (0, 0, 1.025), (0.055, 0, 1.022)], [0.0145, 0.0160, 0.0145], "wood_raw", n, ash)
    m.tube([(0, 0, 0.24), (0, 0, 0.32), (0, 0, 0.47)], [0.021, 0.021, 0.0185], "metal", n, steel)

    def blade(u: Array, v: Array) -> Array:
        w = 0.092 - 0.010 * v
        return np.stack([(u - 0.5) * 2 * w, 0.016 * (1 - ((u - 0.5) * 2) ** 2) - 0.006, 0.30 * (1 - v) + 0.0 * u], -1)
    nu, nv = (2, 1) if far else (6, 2)
    m.grid(blade, nu, nv, "metal", steel)
    m.grid(lambda u, v: blade(1 - u, v) - (0, 0.0022, 0), nu, nv, "metal", steel)
    m.box((-0.092, -0.013, 0.298), (0.092, 0.006, 0.303), "metal", steel)


def candles_tree_last() -> Asset:
    """1644, half done: two strings are on, the third is not; the sacking still gapes at its neck. The string runs down to its ball in the snow. Two more pieces lie there, one folded, one not, and the spade stands in the snow."""
    a = Asset("candles_tree_last")
    k = KINDS["last"]
    low = over(LOT, COLUMNS[2], -LANES[2])

    def draw(m: Fine, far: bool) -> None:
        wood(m, "last", far)
        lying(m, "last", far)
        wrapping(m, "last", far, True)
        footing(m, 0.066, 0.05, 0.22, far, k.seed)
        m.push((-0.30, -0.36, float(low(-0.30, -0.36)) - 0.17), yaw=24, pitch=5, roll=-4)
        spade(m, far)
        m.pop()
        footing(m, 0.05, 0.035, 0.12, far, 6, (-0.30, -0.36))
        at = np.array((0.36, -0.30, float(low(0.36, -0.30)) + 0.036))
        m.push(tuple(at), yaw=20, pitch=24)
        r = 0.047
        m.lathe([(0.012, -0.043), (0.030, -0.036), (0.044, -0.018), (0.0475, 0.0), (0.044, 0.018), (0.030, 0.036), (0.012, 0.043)], "cloth_plain", 7 if far else 14, tint=tuple(c * 0.86 for c in STRING[:3]) + (0.0,))
        if not far:
            for i in range(7):  # wound every way
                g, t = 0.9 * i, np.linspace(0, 2 * np.pi, 13)
                u, w = np.array((math.cos(g), math.sin(g), 0)), np.array((-0.55 * math.sin(g), 0.55 * math.cos(g), 0.835))
                c = np.cross(u, w) * 0.010 * math.sin(2.1 * i)
                o = np.cos(t)[:, None] * u + np.sin(t)[:, None] * w
                tent(m, o * r + c, o, 0.0034, STRING if i % 2 else tuple(q * 0.92 for q in STRING[:3]) + (0.0,))
        m.pop()
        if not far:
            string(m, "last", 0, loose=True)
            knot = string(m, "last", 1, 2, False, True)
            mid = (knot + at) / 2
            q = clay.smooth([tuple(knot), tuple(knot + (0.018, -0.004, -0.10)), (mid[0] - 0.05, mid[1] + 0.05, 0.10), (0.20, -0.10, float(low(0.20, -0.10)) + 0.005), (0.30, -0.12, float(low(0.30, -0.12)) + 0.004), (0.37, -0.20, float(low(0.37, -0.20)) + 0.004), tuple(at + (0.02, 0.040, 0.004))], 17)
            m.tube(q, 0.0025, "cloth_plain", 3, STRING, caps=False)
        m.push((0.05, -0.52, float(low(0.05, -0.52)) + 0.002), yaw=-14)
        bundle(m, 0.34, 0.26, 3, 0.015, 4, far)
        m.pop()
        # The other as it was let fall
        z = float(low(0.44, -0.62))

        def dropped(u: Array, v: Array) -> Array:
            x, y = (u - 0.5) * 0.50, (v - 0.5) * 0.36
            up = 0.012 + 0.030 * np.abs(np.sin(7 * x + 9 * y + 0.6)) * np.sin(np.pi * u) ** 0.4 * np.sin(np.pi * v) ** 0.5 + 0.018 * np.sin(17 * x - 6 * y) ** 2 - 0.010 * (np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v)) < 0.02)
            back = np.clip(u + v - 1.62, 0, 1)  # one corner has turned over
            return np.stack([x - back * 0.42, y - back * 0.36, up + 0.05 * np.sin(np.pi * np.clip(back / 0.38, 0, 1))], -1)
        m.push((0.44, -0.62, z), yaw=31)
        nu, nv = (3, 2) if far else (12, 8)
        m.grid(dropped, nu, nv, "cloth_plain", (*SACK, 0.0))
        m.grid(lambda u, v: dropped(1 - u, v) - (0, 0, 0.0025), nu, nv, "cloth_plain", (*(SACK * 0.72), 0.0))
        m.pop()
    both(a, draw, 0)
    a.solid_circle((0, 0), 0.055, k.neck)
    return a


# --- Stakes and numbers
FIGURES: dict[str, tuple[tuple[tuple[float, float], ...], ...]] = {
    "0": (((0.30, 1.0), (0.07, 0.82), (0.0, 0.5), (0.07, 0.18), (0.30, 0.0), (0.53, 0.18), (0.60, 0.5), (0.53, 0.82), (0.30, 1.0)),),
    "1": (((0.10, 0.80), (0.33, 1.0), (0.33, 0.0)),),
    "2": (((0.03, 0.80), (0.14, 0.96), (0.42, 0.97), (0.57, 0.78), (0.48, 0.52), (0.0, 0.0), (0.60, 0.0)),),
    "3": (((0.04, 0.92), (0.30, 1.0), (0.55, 0.80), (0.28, 0.55), (0.60, 0.30), (0.32, 0.0), (0.0, 0.10)),),
    "4": (((0.46, 0.0), (0.46, 1.0), (0.0, 0.30), (0.62, 0.30)),),
    "5": (((0.55, 1.0), (0.09, 1.0), (0.05, 0.56), (0.36, 0.62), (0.60, 0.34), (0.38, 0.02), (0.0, 0.08)),),
    "6": (((0.50, 0.98), (0.14, 0.66), (0.0, 0.28), (0.28, 0.0), (0.58, 0.24), (0.36, 0.54), (0.04, 0.38)),),
    "7": (((0.0, 1.0), (0.60, 1.0), (0.20, 0.0)),),
    "8": (((0.30, 0.54), (0.06, 0.76), (0.30, 1.0), (0.54, 0.76), (0.30, 0.54), (0.0, 0.26), (0.30, 0.0), (0.60, 0.26), (0.30, 0.54)),),
    "9": (((0.10, 0.02), (0.46, 0.34), (0.60, 0.72), (0.32, 1.0), (0.02, 0.76), (0.24, 0.46), (0.56, 0.62)),),
}


def stamped(m: Fine, word: str, high: float, seed: int) -> None:
    """Punched in one figure at a time with a hammer, so that no two stand quite level; middle at the origin, read from -y."""
    rng = np.random.default_rng(seed)
    ink = (0.05, 0.05, 0.055, 0.0)
    for i, c in enumerate(word):
        x0, z0 = (i - 1.5) * 0.84 * high - 0.30 * high + rng.uniform(-0.03, 0.03) * high, -high / 2 + rng.uniform(-0.05, 0.05) * high
        lean = rng.uniform(-0.07, 0.07)
        for line in FIGURES[c]:
            q = np.array(line) * high
            q = np.c_[x0 + q[:, 0] + lean * q[:, 1], z0 + q[:, 1] - lean * q[:, 0]]
            d = np.gradient(q, axis=0)
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            w = 0.075 * high
            v = np.vstack([np.c_[q[:, 0] - s * d[:, 1] * w, np.zeros(len(q)), q[:, 1] + s * d[:, 0] * w] for s in (1, -1)])
            n = len(q)
            m.add(v, [(n + j, n + j + 1, j + 1, j) for j in range(n - 1)], "metal", ink)


STAKE = -0.105


def candles_rows() -> Asset:
    """What makes rows of them: a stake to each, all on one side and all of one height; a strap of old inner tube from it round the stem; and a tag of zinc, turned to the bench."""
    a = Asset("candles_rows")
    at = lambda t: (t.x, t.y - 13.0)

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(3)
        for i, t in enumerate(TREES):
            x, y = at(t)
            z = float(land(LOT, t.x, -t.y) - land(LOT, 0.0, -13.0))
            m.push((x, y, z))
            k = KINDS[t.kind]
            neck, lean = (k.neck - 0.035) * t.scale, rng.uniform(-0.006, 0.006, 2)
            grey = 0.85 + 0.2 * rng.uniform()
            n = 4 if far else 7
            m.push(yaw=float(rng.uniform(0, 360)))
            m.pop()
            loft(m, [((STAKE + lean[0] * (1 - h / 0.93), lean[1] * (1 - h / 0.93), h), (r, 0, 0), (0, r, 0), 2.6) for h, r in ((-0.1, 0.0195), (0.90, 0.0185), (0.93, 0.0145))], "wood_raw", (0.74 * grey, 0.68 * grey, 0.60 * grey, 0.0), n)
            if not far:
                heap(m, (STAKE, 0, 0.928), 0.0155, 0.016, True, i)
                c, s = math.cos(t.yaw), math.sin(t.yaw)
                stem = grown(t.kind)[0]
                q = np.array([np.interp(neck / t.scale, stem.p[:, 2], stem.p[:, j]) for j in range(2)]) * t.scale
                q = np.array((q[0] * c - q[1] * s, q[0] * s + q[1] * c))
                r = float(np.interp(neck / t.scale, stem.p[:, 2], stem.r)) * t.scale + 0.0015
                rubber = plain("#3a3634", "rubber")
                # An eight laid flat: round the stem, crossed, round the stake
                w = [(STAKE - 0.021, 0.0), (STAKE - 0.008, 0.021), (q[0] - 0.020, q[1] - r * 0.9), (q[0] + r * 0.75, q[1] - r * 0.75), (q[0] + r * 1.05, q[1]), (q[0] + r * 0.75, q[1] + r * 0.75), (q[0] - 0.020, q[1] + r * 0.9), (STAKE - 0.008, -0.021), (STAKE - 0.021, 0.0)]
                h = neck + 0.004 * np.sin(np.arange(9) * 1.4)
                v = np.vstack([np.c_[np.array(w), h + e] for e in (-0.009, 0.009)])
                f = [(j, j + 1, 10 + j, 9 + j) for j in range(8)]
                m.add(v, f, "rubber", rubber, smooth=True)
                m.add(v, [g[::-1] for g in f], "rubber", rubber, smooth=True)
                # The tag hangs over the frill of the sacking, by a wire round the neck
                turn = float(rng.uniform(-13, 13))
                if t.kind == "bare":
                    edge, low = 0.030, neck - 0.10
                else:
                    v_ = cloth(t.kind, t.kind == "last")[0][-3:].reshape(-1, 3)
                    top = v_ @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) * t.scale
                    edge, low = float(top[np.abs(top[:, 0] - q[0]) < 0.035, 1].max()) + 0.004, float(top[:, 2].min()) - 0.018
                m.push((q[0], edge, low), yaw=180 + turn, pitch=-4)
                wire = np.array([(0, 0.0, 0.010), (0.003, 0.0005, 0.036 if t.kind != "last" else 0.075), (0.004, edge - q[1] - r - 0.004, neck - low + 0.010)])
                m.tube(wire, 0.0012, "metal", 3, ZINC, caps=False)
                w_, h_ = 0.033, 0.0145
                out = [(-w_, -h_ * 0.55), (-w_ * 0.86, -h_), (w_ * 0.86, -h_), (w_, -h_ * 0.55), (w_, h_ * 0.55), (w_ * 0.86, h_), (-w_ * 0.86, h_), (-w_, h_ * 0.55)]
                for face, side in ((-0.0012, 1), (0.0, -1)):
                    m.poly([(px, face, pz) for px, pz in out][::side], "metal", tuple(g * (0.92 + 0.12 * rng.uniform()) for g in ZINC[:3]) + (0.0,))
                m.push((0, -0.0017, -0.0015))
                stamped(m, NUMBERS[t.house], 0.0148, 70 + i)
                m.pop()
                m.pop()
            m.pop()
        # The place of 1532 in the front row: its stake, and nothing tied to it
        x, y = COLUMNS[ORDER.index("dark") % 5], LANES[0]
        m.push((x, y - 13.0, float(land(LOT, x, -y) - land(LOT, 0.0, -13.0))))
        loft(m, [((STAKE + 0.004 * (1 - h / 0.93), 0.0, h), (r, 0, 0), (0, r, 0), 2.6) for h, r in ((-0.1, 0.0195), (0.90, 0.0185), (0.93, 0.0145))], "wood_raw", (0.70, 0.64, 0.57, 0.0), 4 if far else 7)
        if not far:
            heap(m, (STAKE, 0, 0.928), 0.0155, 0.016, True, 5)
        m.pop()
    both(a, draw, 0)
    return a


# --- The bench
HALF, SEAT = 0.95, 0.425
GREEN: Tint = plain("#2e4a38", "paint")


def cast(m: Fine, x: float, path: Sequence[tuple[float, float]], n: int, far: bool, w: float = 0.034, thick: float = 0.020) -> None:
    """A bar of cast iron in the plane y, z: flat, with a rounded back to it on both sides."""
    p = clay.smooth(path, 4 if far else n)
    d = np.gradient(p, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    iron = plain("#20261f", "paint")
    loft(m, [((x, y, z), (thick / 2, 0, 0), (0, -dz * w / 2, dy * w / 2), 2.8) for (y, z), (dy, dz) in zip(p, d)], "paint", iron, 4 if far else 6)


def mug(m: Fine, turn: float, line: str, full: float) -> None:
    """Their kitchen's: white, a line under the rim."""
    china = plain("#d8d2c2", "glaze")
    m.lathe([(0.026, 0.0), (0.0335, 0.004), (0.0365, 0.022), (0.0372, 0.078), (0.0378, 0.081), (0.0362, 0.082), (0.0345, 0.078), (0.0335, full)], "glaze", 15, tint=china)
    m.lathe([(0.0376, 0.068), (0.0379, 0.0735)], "glaze", 15, tint=plain(line, "glaze"))
    m.lathe([(0.0337, full), (0.0004, full)], "glaze", 15, tint=plain("#4a2712", "glaze"))
    t = np.radians(turn)
    m.tube([(0.036 * math.cos(t) + e * math.cos(t), 0.036 * math.sin(t) + e * math.sin(t), z) for e, z in ((-0.002, 0.066), (0.018, 0.068), (0.027, 0.052), (0.020, 0.030), (-0.001, 0.020))], (0.0052, 0.0046, 0.0044, 0.0044, 0.005), "glaze", 6, china, caps=False)


def cushion(m: Fine, w: float, d: float, h: float, mat: str, tint: Tint, seed: int, far: bool) -> None:
    """Flat from forty winters of being sat on, and just now sat on once more."""
    ph = np.random.default_rng(seed).uniform(0, 6.28, 3)
    n = 10 if far else 22
    a = np.arange(n + 1) / n * 2 * np.pi
    x, y = np.cos(a), np.sin(a)
    r = (np.abs(x) ** 4.5 + np.abs(y) ** 4.5) ** (-1 / 4.5)
    x, y = x * r, y * r
    rows = ((0.95, 0.0), (1.0, 0.45), (0.95, 0.80), (0.55, 0.62), (0.0, 0.52)) if far else ((0.93, 0.0), (0.985, 0.20), (1.0, 0.42), (0.985, 0.62), (0.92, 0.86), (0.78, 0.92), (0.50, 0.64), (0.0, 0.54))
    v = []
    for q, z in rows:
        puff = 1 + 0.10 * np.sin(2 * a + ph[0]) * (q > 0.6) + 0.05 * np.sin(7 * a + ph[1]) * (q > 0.7)
        v.append(np.c_[q * w / 2 * x, q * d / 2 * y, h * z * puff])
    p, k = np.vstack(v), n + 1
    m.add(p, [(i * k + j, i * k + j + 1, (i + 1) * k + j + 1, (i + 1) * k + j) for i in range(len(rows) - 1) for j in range(n)], mat, tint, p[:, :2], smooth=True)
    if not far:  # its piping
        q = np.c_[1.004 * w / 2 * x, 1.004 * d / 2 * y, np.full(n + 1, h * 0.43)]
        tent(m, q, np.c_[x, y, 0 * x], 0.0042, tuple(c * 0.62 for c in tint[:3]) + (0.0,))


def lantern(m: Fine, a: Asset | None, far: bool) -> None:
    """A barn lantern, its paint gone at the edges, burning low and yellow."""
    red, n = plain("#7a2a1e", "paint"), 7 if far else 14
    m.lathe([(0.0, 0.0), (0.066, 0.0), (0.070, 0.005), (0.070, 0.036), (0.062, 0.046), (0.030, 0.054), (0.030, 0.068), (0.040, 0.074)], "paint", n, tint=red)
    lit = ((1.0, 0.44, 0.12, 0.05), (1.0, 0.54, 0.18, 0.13), (1.0, 0.50, 0.16, 0.08), (1.0, 0.38, 0.09, 0.03))
    m.lathe([(0.036, 0.074), (0.049, 0.103), (0.046, 0.135), (0.034, 0.166)], "lit", n, tint=np.repeat(lit, n + 1, 0))  # type: ignore[arg-type]
    m.lathe([(0.038, 0.164), (0.044, 0.170), (0.040, 0.192), (0.026, 0.202), (0.026, 0.222), (0.036, 0.226), (0.026, 0.240), (0.0, 0.244)], "paint", n, tint=red)
    for s in (-1, 1):
        m.tube(clay.smooth([(s * 0.060, 0, 0.040), (s * 0.077, 0, 0.075), (s * 0.077, 0, 0.165), (s * 0.058, 0, 0.206), (s * 0.026, 0, 0.212)], 5 if far else 8), 0.0062, "paint", 3 if far else 5, red, caps=False)
    if far:
        return
    for z in (0.120,):  # the guard round the glass
        t = np.linspace(0, 2 * np.pi, 15)
        m.tube(np.c_[0.0535 * np.cos(t), 0.0535 * np.sin(t), np.full(15, z)], 0.0014, "metal", 3, ZINC, caps=False)
    t = np.linspace(0, np.pi, 10)  # the bail has fallen to one side
    m.tube(np.c_[0.076 * np.cos(t), 0.080 * np.sin(t), 0.186 - 0.040 * np.sin(t)], 0.0019, "metal", 4, ZINC, caps=False)
    if a is not None:
        a.lamp("porch", (0, 0, 0.120), 0.42, (1.0, 0.50, 0.16), 0.03)


CUPS = ((0.545, -0.115), (0.660, -0.150))


def candles_bench() -> Asset:
    """The school's, cast iron and green slats, its back to the woods: two cushions beside each other, a lantern, a flask, two cups, and at the end toward 1532 its sacking, folded, the string laid on it."""
    a = Asset("candles_bench")

    def draw(m: Fine, far: bool) -> None:
        for s in (-1, 1):
            x = s * (HALF - 0.05)
            cast(m, x, [(-0.285, -0.05), (-0.265, 0.03), (-0.215, 0.13), (-0.225, 0.28), (-0.258, 0.42), (-0.268, 0.56), (-0.215, 0.645), (-0.08, 0.655), (0.10, 0.635), (0.235, 0.645)], 13, far)
            cast(m, x, [(0.330, -0.05), (0.300, 0.03), (0.215, 0.14), (0.175, 0.30), (0.205, 0.46), (0.255, 0.66), (0.315, 0.86)], 9, far)
            cast(m, x, [(-0.245, 0.398), (-0.02, 0.378), (0.185, 0.386)], 4, far)
            cast(m, x, [(-0.205, 0.17), (-0.10, 0.255), (0.0, 0.268), (0.10, 0.255), (0.195, 0.19)], 5, far, 0.024, 0.014)
        rng = np.random.default_rng(8)
        for y, z in ((-0.222, 0.412), (-0.140, 0.411), (-0.058, 0.409), (0.024, 0.408), (0.106, 0.410)):
            slat(m, (0, y, z), (0, 0.035, 0), (0, 0, 0.0135), rng, far)
        for u in (0.10, 0.36, 0.62, 0.88):
            y, z = 0.192 + 0.102 * u, 0.49 + 0.36 * u
            slat(m, (0, y - 0.024, z), (0, 0.010, 0.036), (0, -0.0125, 0.0035), rng, far)
        if far:
            m.box((-0.80, -0.16, SEAT), (-0.46, 0.10, SEAT + 0.06), "cloth_plain", (*SACK, 0.0), skip="b")
        else:
            m.push((-0.64, -0.055, SEAT), yaw=2)
            bundle(m, 0.36, 0.27, 3, 0.0185, 7, far)
            for i in range(2):  # its three strings, wound round two fingers
                t = np.linspace(0, 2 * np.pi, 13)
                m.tube(np.c_[0.05 + (0.034 + 0.004 * i) * np.cos(t + i), -0.02 + 0.026 * np.sin(t + i), 0.0625 + 0.004 * i + 0.002 * np.sin(3 * t)], 0.0028, "cloth_plain", 3, STRING, caps=False)
            m.tube([(0.05, -0.048, 0.064), (0.052, -0.02, 0.074), (0.048, 0.010, 0.064)], 0.0030, "cloth_plain", 3, STRING, caps=False)
            m.pop()
        for x, yaw, mat, tint, seed in ((-0.185, 3, "floral", (0.52, 0.48, 0.46, 0.0), 1), (0.255, -2, "cloth_plain", plain("#4c5a3c", "cloth_plain"), 2)):
            m.push((x, -0.05, SEAT - 0.002), yaw=yaw)
            cushion(m, 0.41, 0.36, 0.056, mat, tint, seed, far)
            m.pop()
        # The flask, its cup and stopper back on
        m.push((0.600, 0.045, SEAT), yaw=30)
        k, tin = 6 if far else 16, plain("#8d9092", "metal")
        m.lathe([(0.0, 0.0), (0.043, 0.0), (0.046, 0.004), (0.046, 0.026)], "metal", k, tint=tin)
        m.lathe([(0.0452, 0.026), (0.0452, 0.205)], "plaid", k, tint=(0.52, 0.36, 0.30, 0.0))
        m.lathe([(0.046, 0.205), (0.046, 0.214), (0.036, 0.236), (0.0355, 0.242)], "metal", k, tint=tin)
        m.lathe([(0.0385, 0.240), (0.0375, 0.296), (0.034, 0.303), (0.0, 0.304)], "plastic", k, tint=plain("#8a2f22"))
        m.pop()
        for i, (x, y) in enumerate(CUPS):
            m.push((x, y, SEAT))
            if far:
                m.lathe([(0.033, 0.0), (0.037, 0.08), (0.0, 0.07)], "glaze", 6, tint=plain("#d8d2c2", "glaze"))
            else:
                mug(m, (200, -40)[i], ("#3a5a8a", "#8a3a30")[i], (0.030, 0.060)[i])
            m.pop()
        m.push((0.800, 0.010, SEAT), yaw=14)
        lantern(m, None if far else a, far)
        m.pop()
        # Snow: swept off the seat with an arm, left where the arm did not reach
        for x0, x1, k in ((-0.88, -0.50, 1), (0.42, 0.60, 2), (0.70, 0.88, 3)):
            ridge(m, [(x, 0.285, 0.836) for x in np.linspace(x0, x1, 3 if far else 6)], 0.028, 0.040, far, k)
        for s in (-1, 1):
            ridge(m, [(s * (HALF - 0.05), y, 0.672 - 0.02 * abs(y - 0.02)) for y in np.linspace(-0.05, 0.20, 3 if far else 5)], 0.026, 0.028, far, 5 + s)
            for y in (-0.275, 0.315):
                footing(m, 0.028, 0.05, 0.16, far, int(9 + s + 10 * y), (s * (HALF - 0.05), y))
        if not far:
            ridge(m, [(x, 0.106, SEAT - 0.002) for x in np.linspace(-0.86, -0.44, 6)], 0.050, 0.020, far, 12)
    both(a, draw, 0)
    a.solid_poly([(-HALF, -0.28), (HALF, -0.28), (HALF, 0.32), (-HALF, 0.32)], 0.86)
    return a


def slat(m: Fine, at: Sequence[float], half: Sequence[float], thick: Sequence[float], rng: np.random.Generator, far: bool) -> None:
    """One board between the two ends; its green worn thin where people have sat."""
    x = (-HALF, HALF) if far else (-HALF, -0.42, 0.5, HALF)
    worn = np.array(plain("#5d6a52", "paint"))
    tint = [tuple(np.array(GREEN) * (1 - w) + worn * w) for w in ([0.2] * 2 if far else [0.0, *rng.uniform(0.25, 0.6, 2), 0.0])]
    loft(m, [((q, at[1], at[2] + (0 if far else 0.0012 * math.sin(9 * q + 30 * at[1]))), half, thick, 5) for q in x], "paint", tint, 4 if far else 8)


# --- The bell
BELL = (0.0, 0.33, 2.02)
"""Its mouth, from the post's foot; above whoever walks under it."""


def candles_bell() -> Asset:
    """The school's, bought when it was shut: brass gone brown but for the lip, where the clapper has beaten it bright for sixty years. No snow on it. The rope swings out still."""
    a = Asset("candles_bell")

    def draw(m: Fine, far: bool) -> None:
        beam(m, (0, 0, -0.25), (0, 0, 2.46), 0.092, 0.092, far, (0.66, 0.62, 0.56, 0.0), (0, 1, 0))
        m.push((0, 0, 2.46), yaw=45)  # its cap, four falls
        r = 0.088
        q = np.array([(r * math.cos(t), r * math.sin(t), 0) for t in np.arange(4) * np.pi / 2] + [(0, 0, 0.045)])
        m.add(q, [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4), (3, 2, 1, 0)], "wood_raw", (0.62, 0.58, 0.52, 0.0))
        m.pop()
        heap(m, (0, 0, 2.468), 0.066, 0.058, far, 2, 0.55, 0 if far else 14)
        iron, y, z = plain("#26262a", "paint"), BELL[1], BELL[2] + 0.30

        def flat(points: Sequence[tuple[float, float]], n: int, w: float = 0.026, t: float = 0.011) -> None:
            p = clay.smooth(points, 4 if far else n)
            loft(m, [((0, *c), (w / 2, 0, 0), (0, -e[1] * t / 2, e[0] * t / 2), 3.5) for c, e in zip(p, _along(p))], "paint", iron, 4 if far else 8)
        flat([(0.052, z + 0.012), (0.20, z + 0.030), (y - 0.02, z + 0.030), (y + 0.045, z + 0.018), (y + 0.052, z - 0.010), (y + 0.030, z - 0.012)], 10)
        flat([(0.052, z - 0.30), (0.075, z - 0.20), (0.14, z - 0.08), (0.235, z - 0.005), (0.27, z + 0.022)], 8, 0.020, 0.010)
        m.box((-0.022, 0.046, z - 0.34), (0.022, 0.054, z + 0.06), "paint", iron)
        if not far:
            for h in (z - 0.32, z - 0.12, z + 0.04):
                m.push((0, 0.054, h), pitch=-90)
                m.lathe([(0.010, 0.0), (0.009, 0.006), (0.0, 0.007)], "paint", 6, tint=iron)
                m.pop()
        m.push(BELL)
        n = 9 if far else 24
        dull, bright = np.array(plain("#7a5a26", "metal")), np.array(plain("#c89a44", "metal"))
        rows = ((0.1235, 0.000, 1.0), (0.1265, 0.004, 1.0), (0.1225, 0.016, 0.75), (0.1080, 0.042, 0.25), (0.0935, 0.082, 0.10), (0.0850, 0.128, 0.05), (0.0800, 0.158, 0.30), (0.0815, 0.163, 0.35), (0.0780, 0.170, 0.05), (0.0660, 0.194, 0.0), (0.0400, 0.212, 0.0), (0.0180, 0.217, 0.0), (0.0004, 0.218, 0.0))
        rows = rows[::3] if far else rows
        ink = np.repeat([dull * (1 - b) + bright * b for *_, b in rows], n + 1, 0)
        m.lathe([(r_, z_) for r_, z_, _ in rows], "metal", n, tint=ink)  # type: ignore[arg-type]
        m.lathe([(0.0004, 0.185), (0.074, 0.140), (0.088, 0.070), (0.1235, 0.0)], "metal", n, tint=tuple(dull * 0.55))
        if not far:
            t = np.linspace(-0.2, np.pi + 0.2, 9)  # the crown it hangs by, through the arm's hook
            m.tube(np.c_[0.024 * np.cos(t), 0 * t, 0.232 + 0.036 * np.sin(t)], 0.0082, "metal", 7, tuple(dull), caps=False)
            m.tube([(0, 0.0, 0.180), (0.006, 0.010, 0.10), (0.014, 0.022, 0.005)], 0.0058, "metal", 6, iron, caps=False)
            m.push((0.014, 0.022, -0.004))
            m.lathe([(0.0004, -0.024), (0.016, -0.018), (0.0225, 0.0), (0.016, 0.018), (0.006, 0.024)], "metal", 11, tint=iron)
            m.pop()
        # The rope: let go a moment ago, so its end is not under the bell
        way = clay.smooth([(0.014, 0.022, -0.024), (0.022, 0.032, -0.16), (0.018, 0.026, -0.36), (0.034, 0.040, -0.56), (0.085, 0.078, -0.74), (0.150, 0.125, -0.86)], 5 if far else 17)
        hemp = plain("#c8bda0", "cloth_plain")
        m.tube(way, 0.0072, "cloth_plain", 3 if far else 7, hemp, caps=False)
        d = way[-1] - way[-2]
        d /= np.linalg.norm(d)
        c = way[-1]
        u = np.cross(d, (0, 0, 1.0))
        u /= np.linalg.norm(u)
        w = np.cross(d, u)
        # A knot to hold it by, grey from hands, and the end of it come undone
        loft(m, [(c + d * s, u * r_, w * r_, 2) for s, r_ in ((-0.018, 0.0075), (-0.008, 0.0170), (0.010, 0.0215), (0.030, 0.0185), (0.043, 0.0095))], "cloth_plain", tuple(q * 0.62 for q in hemp[:3]) + (0.0,), 5 if far else 10)
        if not far:
            for i in range(5):
                g = i * 1.257
                o = u * math.cos(g) + w * math.sin(g)
                m.tube([c + d * 0.040, c + d * 0.062 + o * 0.010, c + d * 0.090 + o * 0.013 + (0, 0, -0.006)], (0.0042, 0.0034, 0.0012), "cloth_plain", 3, hemp, caps=False)
        m.pop()
        footing(m, 0.062, 0.10, 0.26, far, 4)
    both(a, draw, 0)
    a.solid_circle((0, 0), 0.07, 2.4)
    a.sound("candles_bell_rope", (0, BELL[1], 1.6))
    return a


def _along(p: Array) -> Array:
    d = np.gradient(p, axis=0)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


ASSETS = [candles_tree_a, candles_tree_b, candles_tree_c, candles_tree_bare, candles_tree_last, candles_rows, candles_bench, candles_bell]
