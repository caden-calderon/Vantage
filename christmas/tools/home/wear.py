"""What the four of them wear out of doors: coats on pegs, scarves, mittens, boots, his shoes; what hangs in the closet. Metres, z up, the wall at y 0 and the room toward -y; what stands is on z 0 with its toe toward -y."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import bpy
import numpy as np
from drape import fall
from forms import bend, loops, oblong
from kit import PLAIN, Mesh, Tint, srgb
from mathutils.kdtree import KDTree
from small import true_folds
from things import at, ball, dim


def tubed(p: Mesh, path: Sequence[Sequence[float]], size: Sequence[tuple[float, float]], mat: str, tint: Tint, sides: int = 12, fine: int = 3, wrinkle: float = 0.0, seed: int = 0, shade: float = 0.0) -> np.ndarray:
    """A sleeve: a soft tube through the points, size (across, front to back) at each, creased round about where an arm would bend. Gives its line."""
    q = bend(path, fine)
    s = np.linspace(0, len(path) - 1, len(q))
    a, b = (np.interp(s, range(len(path)), np.array(size)[:, k]) for k in (0, 1))
    d = np.gradient(q, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    y = np.array([0.0, 1, 0])
    out, tone = [], []
    t = np.arange(sides) / sides * 2 * math.pi
    for i in range(len(q)):
        x = np.cross(y, d[i])
        x /= np.linalg.norm(x)
        w = np.cross(d[i], x)
        k = 1 + wrinkle * np.sin(i * 2.3 + seed + 1.2 * np.sin(t + seed))
        out.append(q[i] + (a[i] * k * np.cos(t))[:, None] * x + (b[i] * k * np.sin(t))[:, None] * w)
        tone.append(np.c_[np.outer(1 - shade * (0.5 + 0.5 * np.sin(i * 2.3 + seed + 1.2 * np.sin(t + seed + 0.6))), tint[:3]), np.zeros(sides)])
    v, n = np.vstack(out), sides
    p.add(v, [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(len(q) - 1) for i in range(n)], mat, np.vstack(tone), smooth=True)
    return q


def thinned(v: np.ndarray, quads: Sequence[Sequence[int]], most: int) -> tuple[np.ndarray, np.ndarray]:
    """Corners and triangles of a sheet, at most so many: fewer where it is flat, more where it bends."""
    me = bpy.data.meshes.new("sewn")
    me.from_pydata(v.tolist(), [], quads)
    ob = bpy.data.objects.new("sewn", me)
    bpy.context.scene.collection.objects.link(ob)
    thin = ob.modifiers.new("thin", "DECIMATE")
    thin.ratio, thin.use_collapse_triangulate = min(1.0, most / (2 * len(quads))), True
    got = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    got.calc_loop_triangles()
    co, tri = np.empty(len(got.vertices) * 3, np.float32), np.empty(len(got.loop_triangles) * 3, np.int32)
    got.vertices.foreach_get("co", co)
    got.loop_triangles.foreach_get("vertices", tri)
    ob.to_mesh_clear()
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    return co.reshape(-1, 3).astype(float), tri.reshape(-1, 3)


def sewn(p: Mesh, q: np.ndarray, tone: np.ndarray, hue: Tint | Callable[[float], Tint], most: int, toward: Sequence[float], mat: str = "cloth_plain", weave: tuple[float, float] = (1, 1)) -> None:
    """A finely worked sheet (rows, columns, 3) in at most so many triangles, which then lie where it bends. tone: how light, for each corner. weave: how much finer its stuff is along its rows and columns. toward: the side it is seen from; an array of its shape: outward at each corner."""
    nv, nu = q.shape[:2]
    a, b = np.gradient(q, axis=1), np.gradient(q, axis=0)
    way = np.cross(a, b)
    ahead = 1 if (way * np.asarray(toward, float)).sum() > 0 else -1
    run = lambda d, ax: np.cumsum(np.linalg.norm(d, axis=-1), axis=ax)
    flat = np.stack([run(a, 1), run(b, 0)], -1).reshape(-1, 2) * weave
    co, tri = thinned(q.reshape(-1, 3), [(j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i)[::ahead] for j in range(nv - 1) for i in range(nu - 1)], most)
    tree = KDTree(nv * nu)
    for i, v in enumerate(q.reshape(-1, 3).tolist()):
        tree.insert(v, i)
    tree.balance()
    near = [tree.find(v)[1] for v in co.tolist()]
    dye = np.array([hue(float(z))[:3] for z in q.reshape(-1, 3)[near, 2]]) if callable(hue) else np.asarray(hue[:3], float)[None]
    p.add(co, tri, mat, np.c_[np.clip(tone.ravel()[near][:, None] * dye, 0, 1), np.zeros(len(co))], flat[near], True)


def pushed(q: np.ndarray, off: np.ndarray, toward: np.ndarray) -> np.ndarray:
    """A sheet's corners moved along its own outward side by `off`."""
    way = np.cross(np.gradient(q, axis=1), np.gradient(q, axis=0))
    way /= np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-12)
    return q + way * np.sign((way * toward).sum()) * off[..., None]


def gathers(rng: np.random.Generator, x: np.ndarray, w: np.ndarray, tall: float, every: float, deep: float) -> np.ndarray:
    """What the thread draws together where padding is sewn across: short creases that run out of each seam into the roll, no two alike. x: metres along the seam; w: rolls, whole numbers at the seams. Metres in."""
    out = np.zeros_like(x)
    lo, hi = float(x.min()), float(x.max())
    for k in range(math.floor(float(w.min())), math.ceil(float(w.max())) + 1):
        for up in (-1, 1):
            d = (w - k) * up * tall
            on = (d >= -1e-9) & (d < tall * 0.8)
            if not on.any():
                continue
            xs, ds, sum_ = x[on], d[on], np.zeros(int(on.sum()))
            n = max(2, round((hi - lo) / every))
            for c in lo + (np.arange(n) + rng.uniform(0.1, 0.9, n)) / n * (hi - lo):
                long, lean = rng.uniform(0.12, 0.42) * tall, rng.normal(0, 0.28)
                sum_ += rng.uniform(0.45, 1.0) * np.exp(-(((xs - c - lean * ds) / (0.0034 + 0.11 * ds)) ** 2) - (ds / long) ** 2)
            out[on] += np.minimum(sum_, 1.3) * deep
    return out


def soft(x: np.ndarray | float, a: float, b: float) -> np.ndarray:
    """0 before a, 1 after b, eased between; a may be the greater."""
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def eased_in(z: np.ndarray, table: Sequence[tuple[float, float]], blur: float = 0.012) -> np.ndarray:
    """A table read without its corners: heights rising, metres."""
    h, v = np.array(table, float).T
    s = np.linspace(-1, 1, 9)
    return sum(np.interp(z + blur * k, h, v) for k in s) / len(s)


def tufted(p: Mesh, line: np.ndarray, out: np.ndarray, r: float, tint: Tint, most: int, rng: np.random.Generator) -> None:
    """Long fur along a line: a soft strip, and on it flat locks that lie over one another like shingles, combed outward, their tips breaking the outline. out: which way that is at each point."""
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    n, sides = 25, 6
    at_ = np.linspace(0, run[-1], n)
    line, e = (np.stack([np.interp(at_, run, q[:, k]) for k in range(3)], -1) for q in (line, out))
    d = np.gradient(line, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    e = e - d * (e * d).sum(1, keepdims=True)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    f = np.cross(d, e)
    f *= np.sign((0.6 * f[:, 2] - f[:, 1]).sum())  # the side one sees
    fat = r * 0.72 * np.sqrt(np.clip(np.minimum(at_, run[-1] - at_) / (r * 1.1), 0.03, 1)) * (0.3 + 0.7 * soft(np.abs(at_ / run[-1] - 0.5), 0.07, 0.18))  # to a point at both ends, crushed behind the peg
    t = np.arange(sides + 1) / sides * 2 * math.pi
    round_ = np.cos(t)[None, :, None] * e[:, None] + np.sin(t)[None, :, None] * f[:, None]
    sewn(p, line[:, None] + fat[:, None, None] * round_, np.full(round_.shape[:2], 0.82), tint, 10**6, round_, "wool", (6, 0.8))
    count = (most - 2 * sides * (n - 1)) // 3
    v, tone, uv = [], [], []
    for i in range(count):
        s = (i + rng.random()) / count * (n - 1)
        k, a = min(int(s), n - 2), rng.uniform(-1.5, 2.3)  # from under its outer edge over the top toward the neck
        if abs(s / (n - 1) - 0.5) < 0.1:
            continue
        if abs(s / (n - 1) - 0.5) < 0.2:  # there its own cloth hides the rest
            a = rng.uniform(-1.4, -0.3)
        off, along = math.cos(a) * e[k] + math.sin(a) * f[k], math.sin(a) * e[k] - math.cos(a) * f[k]
        comb = along * (1 if a > 0 else -1) + off * rng.uniform(0.02, 0.34) + d[k] * (0.6 * math.sin(s * 1.7 + a) + rng.normal(0, 0.18)) + (0, 0, -0.1)
        comb /= np.linalg.norm(comb)
        side = np.cross(comb, off)
        side /= np.linalg.norm(side)
        top = np.cross(side, comb)
        top *= np.sign(top @ off)
        deep = fat[k] + (fat[k + 1] - fat[k]) * (s - k)
        root = line[k] + (line[k + 1] - line[k]) * (s - k) + off * deep * 0.94
        long, half = r * rng.uniform(0.75, 1.3), r * rng.uniform(0.26, 0.42)
        tip = root + comb * long + d[k] * rng.normal(0, 0.12) * long
        l, m, g = root - side * half - top * half * 0.25, root + top * half * 0.22, root + side * half - top * half * 0.25
        one, h = rng.uniform(0.9, 1.08), rng.uniform(0, 6)
        strands = [(h, 0.0), (h + half * 10, 0.0), (h + half * 20, 0.0), (h + half * 10, long * 0.8)]  # the pile of the wool drawn out along it, as hair
        v += [l, m, g, tip, l, g, tip]
        tone += [0.8 * one, 0.86 * one, 0.8 * one, 1.12 * one, 0.6 * one, 0.6 * one, 0.95 * one]
        uv += [*strands, strands[0], strands[2], strands[3]]
    q = np.array(v)
    faces = []
    for h in range(0, len(q), 7):
        ahead = np.cross(q[h + 1] - q[h], q[h + 3] - q[h]) @ (q[h + 1] - (q[h] + q[h + 2]) / 2) > 0
        faces += [g if ahead else g[::-1] for g in ((h, h + 1, h + 3), (h + 1, h + 2, h + 3), (h + 5, h + 4, h + 6))]
    p.add(q, faces, "wool", np.c_[np.clip(np.outer(tone, tint[:3]), 0, 1), np.zeros(len(q))], np.array(uv), True)


def fore_(z: np.ndarray, long: float, g: float) -> np.ndarray:
    """How far a hung coat's front stands off the wall's side of it, by height."""
    low, corner, side = -long, -0.118 * g, -0.052 * g
    return eased_in(z, [(low, 0.085 * g), (low + 0.045 * g, 0.105 * g), (low * 0.7, 0.116 * g), (low * 0.42, 0.112 * g), (-0.19 * g, 0.105 * g), (corner, 0.099 * g), (-0.084 * g, 0.076 * g), (side, 0.04 * g)], 0.014 * g)


def half_(z: np.ndarray, long: float, g: float) -> np.ndarray:
    """How wide it is there, from its middle."""
    low = -long
    return eased_in(z, [(low, 0.158 * g), (low + 0.05 * g, 0.172 * g), (low * 0.6, 0.176 * g), (-0.24 * g, 0.172 * g), (-0.165 * g, 0.158 * g), (-0.125 * g, 0.136 * g), (-0.09 * g, 0.104 * g), (-0.052 * g, 0.069 * g)], 0.012 * g)


def front_of(long: float, wide: float) -> Callable[..., np.ndarray]:
    """For what is sewn or buttoned on a parka of that size: front(x, down, off) is a place on it."""
    g = wide / 0.36

    def front(x: float, d: float, off: float = 0.0) -> np.ndarray:
        z = np.array([-d])
        y0, far = float(fore_(z, long, g)[0]), float(half_(z, long, g)[0])
        k = min(abs(x) / far, 0.98) ** 1.25
        return np.array([x, -y0 * (0.44 + 0.56 * (1 - k * k) ** 0.4) - off, -d])
    return front


def parka(p: Mesh, tint: Tint, long: float, wide: float, seed: int = 0, lining: Tint | None = None, fur: Tint | None = None, rolls: int = 7, hang: bool = True, *, hue: Callable[[float], Tint] | None = None, quilt: float = 1.0, zip_: bool = True,
          collar: Tint | None = None, pile: str = "cloth_plain", hooded: bool | None = None, fine: float = 1.0, welts: bool = True) -> np.ndarray:
    """A quilted winter coat hung by the loop in its collar: the peg at the origin, the wall behind at y 0.02 and more. It is open to a third of its length, so that its front corners fall apart and the collar folds over with them, lining outward; sewn across in rolls that sag;
    pockets on the slant, elastic in its hem, a hood behind where there is fur or it is a child's. Gives where its cuffs end."""
    # hue: its colour by height, if it is not all one. quilt: 1 is nylon with its filling, 0 plain wool, which falls in folds instead. zip_: or it is buttoned, one front over the other. welts: pockets on the slant. collar, pile: of another stuff.
    dye = hue or tint
    here = lambda z: hue(z) if hue else tint
    lining = lining or dim(tint, 0.45)
    rng = np.random.default_rng(seed * 7 + 1)
    g, tall = wide / 0.36, long / rolls
    much = 1.0 if long > 0.6 else 0.42
    much *= (0.8 if fur is None and long > 0.6 else 1.0) * fine
    shut, low = -0.35 * long, -long  # where the slider stands; the hem
    corner, side = -0.118 * g, -0.052 * g  # heights of the collar's front corners and of its sides
    # The seam of the neck, from one front corner round the back to the other
    neck_ = bend([(-0.052, -0.098, corner / g - 0.006), (-0.070, -0.076, -0.084), (-0.062, -0.041, -0.056), (-0.034, -0.020, -0.049), (0, -0.015, -0.046), (0.034, -0.020, -0.049), (0.062, -0.041, -0.056), (0.070, -0.076, -0.084), (0.050, -0.100, corner / g + 0.002)], 8) * g
    ends_at = {-1: neck_[0], 1: neck_[-1]}

    def edge(z: np.ndarray, s: int) -> np.ndarray:
        """How far from the middle the front edge is: together below, apart above."""
        t = np.clip((z - shut) / (corner - shut), 0, 1)
        return 0.0045 * g + (abs(ends_at[s][0]) - 0.0045 * g) * (0.45 * t + 0.55 * t**1.8) * soft(t, -0.02, 0.12)

    middle = lambda z: 0.0035 * g * np.sin(z * 11 / g + seed) * soft(z, corner, shut)  # a zip hangs nearly straight, never quite
    fore = lambda z: fore_(z, long, g)
    out_ = lambda z: half_(z, long, g)
    r = 0.0065 * min(g, 1)
    zs = np.unique(np.r_[np.linspace(low, side, round(175 * long / 0.72) + 20), corner])
    under = []
    for s in (-1, 1):  # --- the shell, one half after the other
        e0 = edge(zs, s) + (0.0055 * min(1, g) if zip_ else -0.0040 * g)
        top = zs > ends_at[s][2]
        half_neck = neck_[len(neck_) // 2 :] if s > 0 else neck_[: len(neck_) // 2 + 1][::-1]
        cut = half_neck[np.argmax(half_neck[:, 0] * s) - 3 :]
        order = np.argsort(cut[:, 2])
        e0 = np.where(top, np.interp(zs, cut[order, 2], np.abs(cut[order, 0])) + 0.002, e0)
        far = np.maximum(out_(zs), e0 + 0.004)
        th = np.r_[np.linspace(0, 1.25, 62), np.linspace(1.3, 2.3, 10)]
        roll = np.linspace(math.pi, 0.25, 7)  # the front edge, turned in
        z = np.repeat(zs[:, None], len(roll) + len(th), 1)
        y0 = fore(zs)
        mid_y = 0.44 * y0
        plan = lambda q, k: np.sign(q) * np.abs(q) ** k
        xs = (e0 + r)[:, None] + (far - e0 - r)[:, None] * plan(np.sin(th), 0.8)
        ys = -(mid_y[:, None] + np.where(np.cos(th) > 0, (y0 - mid_y)[:, None], (mid_y - 0.002)[:, None]) * plan(np.cos(th), 0.8))
        x = np.c_[(e0 + r)[:, None] - r * np.sin(roll), xs]
        y = np.c_[-y0[:, None] + r - r * np.cos(roll), ys]
        x = x * s + middle(z)
        q = np.stack([x, y, z], -1)
        away = np.stack([x - np.sign(x) * 0.05 * g, y + mid_y[:, None], 0 * z], -1)
        a = np.abs(x - middle(z))
        # Seams that hang through between where they are held, a little more in each roll further down
        band = 0.028 * g  # the hem's own, elastic
        sag = 0.007 * g * np.sin(np.clip((a - 0.01) / (0.17 * g), 0, 1) * math.pi) * (0.5 + 0.5 * (z / low)) + 0.0022 * np.sin(a * 41 / g + seed + z * 9) - 0.10 * np.clip(a - 0.09 * g, 0, 1) * soft(z, -0.22 * g, -0.1 * g)
        w = (z + sag - low - band) / ((-low - band) / rolls)
        f = w - np.floor(w)
        puff = np.clip(np.sin(math.pi * np.clip(f, 0, 1) ** 0.84), 0, 1) ** 0.62  # fuller below: the filling has settled
        full = 0.0155 * (tall / 0.09) * (1 - 0.5 * soft(z, -0.2 * g, -0.09 * g)) * (0.9 + 0.13 * np.sin(np.floor(w) * 2.4 + a * 23 / g + seed) + 0.1 * np.sin(np.floor(w) * 4.1 + a * 47 / g))
        placket = 1 - 0.72 * np.exp(-(((a - e0[:, None] - 0.010) / 0.008) ** 2)) * soft(a, 0, 0.004)
        placket[:, : len(roll)] *= 0.3
        cr = gathers(rng, a, w, tall, 0.021 * min(1, 0.4 + 0.6 * g), 0.0068 * (tall / 0.09))
        hidden = np.r_[np.zeros(len(roll)), soft(th, 1.15, 1.45)]  # under the sleeve and against the wall
        cr *= quilt * (1 - hidden) * soft(a - e0[:, None], 0.0, 0.012) * (1 - 0.35 * soft(z, -0.2 * g, -0.1 * g))
        ang = np.arctan2(a, -z - 0.01)
        pull = 0.005 * g * np.sin(ang * 17 + seed + 6 * z / long) * soft(z, -0.42 * g, -0.2 * g) * soft(z, -0.075 * g, -0.12 * g) * soft(a - e0[:, None], 0.004, 0.03)
        flute = (0.007 * np.sin(a * 37 / g + seed * 1.7 + s) + 0.004 * np.sin(a * 71 / g + seed)) * g * soft(z, 0.45 * low, low)
        hem = soft(z, low + band * 1.15, low + band * 0.85)
        ribs = (1 - hidden) * np.abs(np.sin(a * math.pi / (0.0125 * g) + 1.3 * np.sin(a * 60 + seed)))
        puff = 1 - quilt * (1 - puff)
        full = full * (0.25 + 0.75 * quilt)
        hem = hem * quilt
        flute = flute + (1 - quilt) * g * (0.0085 * np.sin(a * 33 / g + seed * 2.3 + s) + 0.0040 * np.sin(a * 61 / g + seed + 2 * z)) * soft(z, -0.17 * g, -0.42 * g) * (1 - 0.6 * soft(a, 0.05 * g, 0.0))
        off = (full * puff * placket - cr) * (1 - hem) + hem * (0.004 * np.sin(np.clip((z - low) / band, 0, 1) * math.pi) ** 0.6 + 0.0035 * ribs - 0.001) - 0.005 * quilt * np.exp(-(((z - low - band) / 0.006) ** 2)) + (pull + flute) * soft(a - e0[:, None], 0, 0.03)
        # The pocket: a slanting cut that draws the filling in
        pa, pz = (0.7 * wide / 2, low * 0.715), (0.5 * wide / 2, low * 0.568)
        dx, dz = pb = (pa[0] - pz[0], pa[1] - pz[1])
        run = ((a - pz[0]) * dx + (z - pz[1]) * dz) / (pb[0] ** 2 + pb[1] ** 2)
        dist = ((a - pz[0]) * dz - (z - pz[1]) * dx) / math.hypot(*pb)
        inside = soft(run, -0.12, 0.04) * soft(run, 1.12, 0.96) * (1.0 if welts else 0.0)
        off = off * (1 - 0.8 * inside * np.exp(-((dist / (0.017 * g)) ** 2))) + 0.003 * inside * np.exp(-((dist / (0.03 * g)) ** 2))
        off[:, : len(roll)] *= np.linspace(0, 0.6, len(roll))
        off *= soft(z, side, side - 0.02 * g) * (1 - 0.6 * hidden * soft(z, low * 0.9, low * 0.75))
        tone = 0.70 + 0.32 * np.clip(puff, 0, 1) * (1 - hem) + 0.24 * hem - 0.16 * np.clip(cr / (0.0068 * (tall / 0.09)), 0, 1) * (1 - hem)
        tone = np.clip(tone - 0.35 * inside * np.exp(-((dist / 0.006) ** 2)), 0.3, 1.1)
        q = pushed(q, off, away)
        # Apart above, each front leans out and over, the one more than the other
        lift = soft(z, shut, corner) * np.exp(-(((a - e0[:, None]) / (0.045 * g)) ** 2)) * soft(z, side, corner)
        q[..., 1] -= (0.010 + 0.004 * s) * g * lift
        q[..., 1] = np.minimum(q[..., 1], 0.012)
        under.append(q[0, len(roll) :])
        sewn(p, q, tone, dye, round(970 * much), away)
        # Its pocket's welt, a strip over the cut
        if not welts and not zip_:
            continue
        marks = []
        for t in (0.0, 0.33, 0.67, 1.0):
            miss = (a - pz[0] - dx * t) ** 2 + (z - pz[1] - dz * t) ** 2 + 9.0 * (np.arange(a.shape[1]) > len(roll) + 62)  # on its front, not behind
            marks.append(q.reshape(-1, 3)[int(np.argmin(miss))])
        way = bend(marks, 2)
        way[:, 1] -= 0.002
        fat = 0.0068 * min(1, 0.35 + 0.65 * g)
        if welts:
            p.tube(way, [fat * 0.5, *[fat] * (len(way) - 2), fat * 0.5], "cloth_plain", 6, dim(here(low * 0.64), 0.86))
        # The zip's tape along this edge, and its teeth
        if not zip_:
            if s > 0:  # what lies under the buttons: the other front's edge, in shadow
                zz = np.linspace(low + 0.004, shut + 0.02 * g, 9)
                under_ = np.stack([np.c_[w + middle(zz), -fore(zz) + 0.012, zz] for w in (-0.016, 0.016)])
                sewn(p, under_, np.full(under_.shape[:2], 0.42), dye, 10**6, (0, -1, 0))
            continue
        zz = np.r_[low + 0.001, np.linspace(low + 0.03 * g, shut, 6), np.linspace(shut, ends_at[s][2], 8)[1:]]
        ex = edge(zz, s)
        ey = -fore(zz) + r * 0.8 - (0.010 + 0.004 * s) * g * soft(zz, shut, corner) * soft(zz, side, corner)
        ey -= 0.007 * g * soft(zz, low + 0.045 * g, low + 0.02 * g)
        line = np.c_[s * (ex - 0.0032) + middle(zz), ey, zz]
        black = srgb("#222226", "cloth_plain")
        tape = np.stack([line + (np.outer(1 - 0.1 * soft(zz, low + 0.05 * g, low + 0.02 * g), (s * 0.012, 0, 0)) + (0, 0.001, 0)), line], 0)
        sewn(p, tape, np.ones(tape.shape[:2]), black, 10**6, (0, -1, 0))
        sewn(p, tape[:, 5:] + (0, 0.0012, 0), np.ones((2, tape.shape[1] - 5)), black, 10**6, (0, 1, 0))
        p.tube(line + (0, -0.0008, 0), 0.0024, "plastic", 4, srgb("#2c2c31", "plastic"), caps=False)
        if s > 0:
            pull_ = np.array([middle(np.array(shut)), -float(fore(np.array([shut]))[0]) - 0.001, shut])
    if zip_:
        p.bevel_box(pull_ + (-0.0055, -0.005, -0.006), pull_ + (0.0055, 0.003, 0.007), 0.0018, "chrome", (0.4, 0.4, 0.4, 0))
        with at(p, pull_ + (0.0005, -0.0058, -0.001), 0, pitch=-6, roll=5):
            p.bevel_box((-0.0032, -0.0016, -0.026), (0.0032, 0, 0.002), 0.0008, "chrome", (0.36, 0.36, 0.36, 0))
    # --- The lining: from one front edge round its back to the other, one piece, closed below
    zi = np.linspace(shut - 0.05 * g, side + 0.004, 40)
    y0, wide_, open_ = fore(zi), out_(zi), soft(zi, shut - 0.05 * g, shut + 0.05 * g)
    rows = []
    for j, z in enumerate(zi):
        l, r_ = (float(edge(np.array(z), s)) if z <= ends_at[s][2] else float(0.071 * g - 0.018 * g * soft(z, corner + 0.03 * g, corner)) for s in (-1, 1))
        f = -float(y0[j])
        reach, back = max(min(0.115 * g, float(wide_[j]) - 0.03 * g), 0.064 * g), -0.020 * g + (f + 0.03 * g + 0.020 * g) * (1 - open_[j])
        side_ = lambda e, s, f=f, reach=reach, back=back: [(s * (e + 0.003), f + 0.009), (s * (e + 0.016), f + 0.013), (s * (e * 0.4 + max(reach, e + 0.01) * 0.6), f + 0.018 + 0.1 * (back - f)), (s * max(reach, e + 0.02), (f + back) / 2), (s * reach * 0.75, back * 0.8 + f * 0.2)]
        row = bend([*side_(l, -1), (-0.03 * g, back), (0, back), (0.03 * g, back), *side_(r_, 1)[::-1]], 5)
        rows.append(np.c_[row, np.full(len(row), z)])
    q = np.array(rows)
    fold = 0.004 * g * np.sin(q[..., 0] * 75 / g + 5 * q[..., 2] / g + seed)
    q[..., 1] += fold * soft(np.abs(q[..., 0]), 0.1 * g, 0.03 * g) * open_[:, None]
    deep = np.clip((q[..., 1] + y0[:, None]) / (0.09 * g), 0, 1)
    sewn(p, q, (1.0 - 0.45 * deep) * (0.45 + 0.55 * soft(q[..., 2], shut - 0.03, shut + 0.12 * g)) + 10 * fold, lining, round(140 * much), (0, -1, 0))
    # --- Under the hem: turned in, dark further up
    rim = np.vstack([under[1][::5], under[0][::-5], under[1][:1]])
    mid = np.array([0, float(rim[:, 1].min() + rim[:, 1].max()) / 2, low])
    ring = lambda k, z: mid + (rim - mid) * (k, k, 1) + (0, 0, z)
    q = np.stack([ring(0.985, 0.014), ring(0.96, -0.001), ring(0.87, 0.04), ring(0.02, 0.06)])
    sewn(p, q, np.repeat([[0.75], [0.7], [0.2], [0.08]], len(rim), 1), here(low), 10**6, (0, 0, -1))
    # --- The collar, of one piece with the fronts and falling over with them
    n = len(neck_)
    u = np.linspace(-1, 1, n)
    d = np.gradient(neck_, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    over = np.cross(d, (0, 0, 1.0))
    over /= np.linalg.norm(over, axis=1, keepdims=True)
    over *= np.sign((over * (neck_ - (0, -0.06 * g, 0))).sum(1, keepdims=True))
    b_ = np.abs(u)
    out = over + np.c_[0 * u, -0.5 * soft(b_, 0.6, 1.0), 0 * u]
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    up = np.cross(out, d)
    up *= np.sign(up[:, 2:])
    high = g**0.7 * (0.030 + 0.022 * soft(b_, 0.0, 0.6))
    start, bow = 0.02 + 0.2 * soft(b_, 0.15, 0.6), (0.55 * soft(b_, 0.2, 0.5) + 1.15 * soft(b_, 0.72, 1.0)) * np.where(u < 0, 1.2, 0.85)
    m = 15
    c = neck_ - up * 0.011
    mids, sides = [], []
    for i in range(m):
        t = i / (m - 1)
        lean = start + bow * t**1.2
        way = np.cos(lean)[:, None] * up + np.sin(lean)[:, None] * out
        mids.append(c)
        sides.append(np.sin(lean)[:, None] * -up + np.cos(lean)[:, None] * out)
        c = c + way * (high / (m - 1))[:, None]
    mids, sides, t = np.array(mids), np.array(sides), np.linspace(0, 1, m)[:, None]
    pad = (0.0026 + 0.0034 * np.abs(np.sin(t * 2 * math.pi)) ** 0.7) * np.sqrt(np.clip(1 - np.clip((t - 0.9) / 0.1, 0, 1) ** 2, 0, 1)) * np.sqrt(np.clip(1 - np.clip((b_ - 0.97) / 0.03, 0, 1) ** 2, 0.04, 1)) * min(1, 0.4 + 0.6 * g)
    crease = 0.0016 * g * np.sin(u * 47 + seed + 2 * np.sin(t * 3)) * np.exp(-(((t - 0.5) / 0.22) ** 2)) + 0.0014 * g * np.sin(u * 31 + seed)
    outer, inner = mids + sides * (pad + crease)[..., None], mids - sides * (pad - crease)[..., None]
    seam = 0.74 + 0.3 * np.broadcast_to(np.abs(np.sin(t * 2 * math.pi)) ** 0.6, pad.shape)
    neck_dye = collar or here(0.0)
    sewn(p, outer, seam, neck_dye, round(240 * max(much, 0.65)), sides, pile)
    sewn(p, inner, 0.8 + 0.25 * seam, collar or lining, round(180 * max(much, 0.65)), -sides, pile)
    lip = mids[-1]
    way = np.vstack([mids[[3, 7, 11, 14], 0], lip[2:-2][:: max(1, (n - 5) // 18)], lip[-3:-2], mids[[14, 11, 7, 3], -1]])
    p.tube(way, 0.0021, pile, 4, dim(neck_dye, 0.9), caps=False)
    ends = []
    # --- The sleeves, straight down from shoulders that have dropped
    arm = min(long * 0.8, 0.6) if long > 0.5 else long * 0.92
    for s in (-1, 1):
        r = wide * 0.138
        head, foot_ = -0.072 * g, -arm
        z1 = np.r_[np.linspace(foot_, head - 0.045 * g, round(120 * arm / 0.58)), head - 0.045 * g * (1 - np.sin(np.linspace(0, 1, 15) * math.pi / 2)[1:])]
        cx = eased_in(z1, [(foot_, 0.203 * g), (foot_ * 0.6, 0.199 * g), (-0.24 * g, 0.190 * g), (-0.16 * g, 0.170 * g), (-0.11 * g, 0.142 * g), (head, 0.112 * g)], 0.02 * g)
        cy = -eased_in(z1, [(foot_, 0.106 * g), (foot_ * 0.75, 0.086 * g), (foot_ * 0.45, 0.066 * g), (head, 0.047 * g)], 0.03 * g)
        dome = np.sqrt(np.clip(1 - np.clip((z1 - (head - 0.075 * g)) / (0.075 * g), 0, 1) ** 2, 0.0004, 1))
        rx = r * dome * eased_in(z1, [(foot_, 0.60), (foot_ + 0.022 * g, 0.84), (foot_ * 0.75, 0.94), (foot_ * 0.5, 0.92), (-0.2 * g, 1.0), (head, 1.0)], 0.01 * g)
        ry = r * dome * eased_in(z1, [(foot_, 0.56), (foot_ + 0.022 * g, 0.76), (foot_ * 0.6, 0.76), (-0.2 * g, 0.8), (head, 0.72)], 0.01 * g)
        t = np.linspace(0, 2 * math.pi, 65) + math.pi / 2  # its seam toward the wall
        z = np.repeat(z1[:, None], 65, 1)
        plan = lambda q: np.sign(q) * np.abs(q) ** 0.9
        mid_ = np.c_[s * cx, cy, z1]
        away = np.stack(np.broadcast_arrays(rx[:, None] * plan(np.cos(t)), ry[:, None] * plan(np.sin(t)), np.where(z > head - 0.06 * g, 0.03 * g, 0)), -1)
        q = mid_[:, None] + away * (1, 1, 0)
        around = t * r
        rear = np.maximum(soft(np.sin(t), 0.25, 0.7), soft(-np.cos(t) * s, 0.75, 0.95))  # what the wall and the coat hide
        high_ = tall * 0.94
        w = (z - foot_ - 0.012 * g + 0.005 * g * np.sin(t + 0.8 + s) + 0.0025 * np.sin(2 * t + z * 20 + seed) + 0.12 * (q[..., 0] * s - cx[:, None]) * soft(z, -0.25 * g, -0.12 * g)) / high_
        f = w - np.floor(w)
        puff = np.sin(math.pi * f**0.84) ** 0.62
        puff = 1 - quilt * (1 - puff)
        full = (0.25 + 0.75 * quilt) * 0.0108 * (tall / 0.09) * (1 - 0.35 * soft(z, -0.17 * g, head)) * (0.92 + 0.14 * np.sin(np.floor(w) * 2.9 + t * 2 + seed)) * dome[:, None]
        cr = gathers(rng, np.broadcast_to(around, z.shape), w, high_, 0.023 * min(1, 0.4 + 0.6 * g), 0.0058 * (tall / 0.09)) * dome[:, None] * (1 - rear) * quilt
        # Where an elbow has been: folds that run aslant across its inside, and one deep one
        elbow = foot_ * 0.56
        bent = sum(k * np.exp(-(((z - elbow - h - 0.018 * g * np.cos(t - 1.2 * s - 1.5)) / (0.0065 * g)) ** 2)) for h, k in ((0.0, 1.0), (0.034 * g, 0.65), (-0.030 * g, 0.7))) * (1 - rear) * (0.35 + 0.65 * soft(np.cos(t - (math.pi * 1.5 - 0.7 * s)), -0.5, 0.7))
        slack = 0.005 * g * np.sin(t * 3 + z * 13 / g + seed + s) * dome[:, None]
        q = pushed(q, (full * puff * (1 - 0.55 * rear) - cr - (0.0085 + 0.005 * (1 - quilt)) * g * bent + slack * (2 - quilt)) * soft(z, foot_, foot_ + 0.014 * g), away)
        q[:, -1] = q[:, 0]
        q[..., 1] = np.minimum(q[..., 1], 0.012)
        tone = 0.70 + 0.32 * puff - 0.16 * np.clip(cr / (0.0058 * (tall / 0.09)), 0, 1) - 0.2 * bent
        tone *= 1 - 0.35 * soft(-np.cos(t) * s, 0.2, 1.0) * soft(z, -0.1 * g, -0.2 * g)  # its inner side, close to the coat
        sewn(p, q, np.clip(tone, 0.3, 1.1), dye, round(680 * much), away)
        # The knitted cuff, drawn in, turned under, dark within
        n = 16 if g > 0.8 else 12
        t_ = np.arange(n) / n * 2 * math.pi
        tip, rib = mid_[0], 1 + 0.035 * np.cos(np.arange(n) * math.pi)
        ring = lambda k, z, rib=rib, tip=tip, t_=t_, r=r, n=n: tip + np.c_[r * k * rib * np.cos(t_), r * k * 0.92 * rib * np.sin(t_), np.full(n, z)]
        ct = here(foot_)
        t0 = [dim(ct, k * (0.62 + 0.38 * quilt) if quilt < 1 and j > 2 else k / (0.62 + 0.38 * quilt)) for j, k in enumerate((0.42, 0.62, 0.62, 0.35, 0.1))]
        cuff = [ring(0.625, 0.007), ring(0.62, -0.004), ring(0.61, -0.04 * g), ring(0.53, -0.0405 * g), ring(0.46, -0.012 * g)]
        ribbed = np.repeat(np.array(t0), n, 0) * np.r_[np.tile(np.where(np.arange(n) % 2, 0.78, 1.12), len(cuff))][:, None]
        k = len(cuff)
        faces: list[Sequence[int]] = [(j * n + i, (j + 1) * n + i, (j + 1) * n + (i + 1) % n, j * n + (i + 1) % n) for j in range(k - 1) for i in range(n)]
        p.add(np.vstack(cuff), [*faces, range((k - 1) * n, k * n)[::-1]], "wool" if quilt > 0.5 else "cloth_plain", ribbed, None, True)
        ends.append(tip + (0, 0, -0.04 * g))
    if (fur or long < 0.6) if hooded is None else hooded:
        # --- The hood, thrown back: its cloth comes out of the seam behind the collar, bulges over the shoulders and is caught between coat and wall; its rim lies round it
        rim = bend([(-0.082, -0.108, -0.122), (-0.112, -0.094, -0.092), (-0.127, -0.056, -0.050), (-0.108, -0.018, -0.004), (-0.062, 0.000, 0.012), (0, 0.010, -0.046), (0.060, 0.000, 0.004), (0.110, -0.020, -0.014), (0.131, -0.060, -0.056), (0.112, -0.097, -0.096), (0.080, -0.112, -0.120)], 3) * g
        n = len(rim)
        rim0, n = rim, 81
        rim = np.stack([np.interp(np.linspace(0, len(rim0) - 1, n), np.arange(len(rim0)), rim0[:, k]) for k in range(3)], -1)
        root = np.stack([np.interp(np.linspace(0, len(neck_) - 1, n), np.arange(len(neck_)), neck_[:, k]) for k in range(3)], -1) + (0, 0.004, -0.006)
        root += np.c_[0.10 * root[:, 0], 0 * root[:, :2]]
        t = np.linspace(0, 1, 16)[:, None, None]
        u = np.linspace(0, 1, n)
        bulge = np.sin(math.pi * t[..., 0]) ** 0.7 * (0.028 * g) * soft(np.minimum(u, 1 - u), 0, 0.2)
        q = root * (1 - t) + rim * t
        way = np.array([0, -0.25, 1.0]) + np.c_[np.sign(rim[:, 0]) * 0.3, 0 * u, 0 * u]
        q = q + bulge[..., None] * way
        folds = 0.0045 * g * np.sin(u * 39 + seed + 3 * t[..., 0]) + 0.003 * g * np.sin(u * 83 + seed * 2 - 4 * t[..., 0])
        q = q + (folds * np.sin(math.pi * t[..., 0]))[..., None] * way
        q[..., 1] = np.minimum(q[..., 1], 0.018)
        sewn(p, q, 0.86 + 22 * folds / g, tint, round(250 * much), (0, -0.3, 1))
        if fur:
            tufted(p, rim0, np.c_[rim0[:, 0], rim0[:, 1] * 0.35 - 0.02, rim0[:, 2] * 0.4 + 0.035], 0.021 * g, fur, 1190, rng)
        else:
            p.tube(rim0, [0.004, *[0.0085 * g**0.5 + 0.0008 * math.sin(k * 1.9) for k in range(len(rim0) - 2)], 0.004], "cloth_plain", 5, dim(tint, 0.95))
    if hang:
        q = np.array([(-0.019, -0.0265, -0.087), (0.019, -0.0265, -0.086), (0.019, -0.0255, -0.067), (-0.019, -0.0255, -0.068)]) * (g, 1, g)
        p.poly(q, "cloth_plain", (0.8, 0.77, 0.7, 0))  # a name on white tape
        p.tube(bend([(-0.013, -0.027, -0.060 * g), (-0.0115, -0.022, -0.03), (-0.0098, -0.009, -0.006), (0, -0.0065, 0.0042), (0.0098, -0.009, -0.006), (0.0115, -0.022, -0.03), (0.013, -0.027, -0.060 * g)], 2), 0.0024, "cloth_plain", 5, dim(lining, 1.3), caps=False)
    return np.array(ends)


def mitten(p: Mesh, tint: Tint, k: float = 1.0, cuff: Tint | None = None) -> None:
    """Knitted, hanging by its cuff from the origin, flat side toward the room, thumb toward +x."""
    n = 12
    t = np.arange(n) / n * 2 * math.pi
    ring = lambda x, z, a, b: np.c_[x + a * np.cos(t), b * np.sin(t), np.full(n, z)] * k
    # From its round tip up to the ribs
    hand = [ring(-0.001, -0.128, 0.008, 0.005), ring(-0.001, -0.124, 0.022, 0.011), ring(-0.001, -0.11, 0.031, 0.015), ring(0, -0.085, 0.035, 0.0165), ring(0, -0.06, 0.034, 0.0165), ring(0, -0.045, 0.027, 0.0145)]
    loops(p, hand, "wool", tint, first=True)
    loops(p, [ring(0, -0.045, 0.0275, 0.015), ring(0, -0.03, 0.0285, 0.0155), ring(0, -0.015, 0.028, 0.0155), ring(0, 0.0, 0.0295, 0.016), ring(0, 0.001, 0.024, 0.012), ring(0, -0.02, 0.02, 0.01)], "wool", [cuff or tint, dim(cuff or tint, 0.8), cuff or tint, dim(cuff or tint, 0.8), dim(tint, 0.6), dim(tint, 0.2)], cap=True)
    tubed(p, np.array([(0.02, 0, -0.058), (0.038, 0, -0.068), (0.046, 0, -0.084), (0.047, 0, -0.096)]) * k, np.array([(0.012, 0.012), (0.0135, 0.0125), (0.0115, 0.011), (0.004, 0.004)]) * k, "wool", tint, 8, 2)


def scarf(p: Mesh, dyes: Sequence[Tint], ends: tuple[float, float], wide: float = 0.15, seed: int = 0) -> None:
    """Long and knitted, thrown over a peg at the origin that sticks out toward -y: both ends hang, one longer, striped near the fringe."""
    for s, long in ((-1, ends[0]), (1, ends[1])):
        nu, nv = 6, max(8, round(long / 0.055))
        u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
        narrow = np.interp(v, [0, 0.55, 0.9, 1], [1, 0.86, 0.5, 0.36])
        q = np.stack([(u - 0.5) * wide * narrow + s * 0.024 * (1 - v * 0.6) + 0.006 * np.sin(v * 9 + seed), -0.035 - 0.012 * (s > 0) - 0.012 * np.sin(u * 9 + seed + s) * (0.4 + 0.6 * v), 0.008 - long * (1 - v)], -1)
        rest = np.stack([u * wide, v * long], -1)
        x = fall(q, rest, v > 1 - 0.06 / long, wall=-0.008 - 0.012 * (s > 0), seconds=1.0, stiff=0.25, rounds=10, seed=seed + s)
        n = nu + 1
        rows = [dyes[1 + (j // 2) % (len(dyes) - 1)] if 1 < j < 8 and j % 4 < 2 else dyes[0] for j in range(nv)]
        x, rest, _, was = true_folds(x, rest, np.broadcast_to(np.array(rows, float)[:, None], (nv, nu, 4)), mm=1.0)
        nu, nv, n = x.shape[1] - 1, x.shape[0] - 1, x.shape[1]
        a, b = np.gradient(x, axis=1), np.gradient(x, axis=0)
        way = np.cross(a, b)
        way /= np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-9)
        for j in range(nv):
            for side in (1, -1):
                w = (x + way * 0.004 * side)[j : j + 2].reshape(-1, 3)
                f = [(i, i + 1, n + i + 1, n + i)[::side] for i in range(nu)]
                p.add(w, f, "wool", rows[int(was[j])], rest[j : j + 2].reshape(-1, 2), True)
        for i in range(9):  # its fringe
            c = x[0, 0] + (x[0, -1] - x[0, 0]) * (i + 0.5) / 9
            p.tube([c + (0, 0, 0.004), c + (0.002 * math.sin(i * 2), 0, -0.022), c + (0.006 * math.sin(i * 2.7), 0.002, -0.05)], [0.0042, 0.0034, 0.0022], "wool", 3, dyes[0], caps=False)
    # Over the peg, and running out into what hangs
    way = bend([(-0.022, -0.038, -0.098), (-0.034, -0.043, -0.05), (-0.029, -0.046, -0.006), (0, -0.046, 0.013), (0.029, -0.047, -0.006), (0.036, -0.048, -0.05), (0.026, -0.046, -0.105)], 2)
    p.tube(way, np.interp(np.linspace(0, 6, len(way)), range(7), [0.002, 0.017, 0.0235, 0.026, 0.0235, 0.018, 0.002]), "wool", 10, dyes[0], caps=False)


def foot(k: float = 1.0, n: int = 16, left: bool = False) -> np.ndarray:
    """The outline of a sole, toe toward -y, counterclockwise: a right one, 0.29 long."""
    line = [(0.0, 0.145), (0.024, 0.138), (0.034, 0.112), (0.034, 0.07), (0.031, 0.02), (0.038, -0.03), (0.047, -0.075), (0.044, -0.115), (0.024, -0.14), (-0.004, -0.146), (-0.03, -0.128), (-0.041, -0.09), (-0.039, -0.045), (-0.029, 0.01), (-0.031, 0.07), (-0.031, 0.115)]
    q = np.array(line)[::-1] * k
    if left:
        q = (q * (-1, 1))[::-1]
    return q


def boot(p: Mesh, t: Tint, tall: float = 0.28, k: float = 0.72, left: bool = False, fleece: Tint = (0.8, 0.77, 0.7, 0), lean: float = 0.0) -> None:
    """A child's snow boot: a shell of rubber with a ridge round it, cleats, a shaft of quilted nylon that has sunk a little, a cord at the top, fleece. k: against a man's foot."""
    o = foot(1.0, left=left)
    n = len(o)
    mid = np.array([0.0, 0.055])
    a = np.arctan2(o[:, 1] - mid[1], o[:, 0] - mid[0])
    with at(p, scale=k):
        z3 = lambda ring, z: np.c_[ring, np.full(n, z) if np.ndim(z) == 0 else z]
        toe = 0.012 * np.clip((-o[:, 1] - 0.08) / 0.06, 0, 1)  # it curls up in front
        grow = lambda g: o * (1 + g) + (0, 0.002)
        cleat = 0.006 * (np.arange(n) % 2)
        loops(p, [z3(grow(-0.02), toe + cleat), z3(grow(0.03), toe + 0.006), z3(grow(0.05), toe + 0.024), z3(grow(0.05), toe + 0.031), z3(grow(0.0), toe + 0.034)], "rubber", PLAIN, first=True)
        # The foot closes over the instep into the ankle, whose middle lies behind
        ank = np.c_[0.0 + 0.052 * np.cos(a), mid[1] + 0.056 * np.sin(a)]
        rows, tone = [], []
        for z, s, g in ((0.033, 0.0, 0.0), (0.05, 0.03, 0.01), (0.072, 0.16, 0.0), (0.09, 0.42, 0.0), (0.105, 0.75, 0.0), (0.122, 1.0, -0.02)):
            q = o * (1 - s) * (1 + g) + ank * s * (1 + g)
            rows.append(z3(q, z + toe * (1 - s)))
            tone.append(dim(t, 0.85 + 0.15 * (z > 0.04)))
        loops(p, rows, "plastic", tone)
        loops(p, [z3(o * 1.03, 0.048 + toe), z3(o * 1.05, 0.052 + toe), z3(o * 1.02, 0.057 + toe)], "plastic", dim(t, 1.25))
        up, tone = [], []
        m = 4 if k > 0.6 else 2
        for i in range(m * 2 + 1):  # the shaft in soft rolls, fallen in on itself
            f = i / (m * 2)
            z = 0.12 + (tall / k - 0.14) * f
            r = 0.98 + 0.13 * f + 0.05 * (i % 2)
            up.append(np.c_[lean * f**2 + 0.052 * r * np.cos(a), mid[1] + 0.012 * f + 0.057 * r * np.sin(a), np.full(n, z) + 0.006 * np.sin(a * 2 + i) * f])
            tone.append(dim(t, 1.06 if i % 2 else 0.62))
        loops(p, up, "cloth_plain", tone)
        top = up[-1]
        c = top.mean(0)
        ring = lambda g, dz: c + (top - c) * (g, g, 1) + (0, 0, dz)
        loops(p, [ring(0.98, -0.004), ring(1.12, 0.008), ring(1.04, 0.025), ring(0.86, 0.02), ring(0.74, -0.08)], "wool", [fleece] * 3 + [dim(fleece, 0.8), dim(fleece, 0.1)], cap=True)
        for s in (-1, 1):  # the cord that draws it shut
            e = c + np.array([s * 0.008, -0.068, -0.028])
            p.tube([e, e + (s * 0.004, -0.006, -0.03), e + (s * 0.01, -0.003, -0.06)], 0.0032, "cloth_plain", 4, dim(fleece, 0.9), caps=False)
        ball(p, c + (0, -0.072, -0.026), 0.0085, "plastic", srgb("#1c1c20", "plastic"), 7, 4)


def shoe(p: Mesh, t: Tint, left: bool = False) -> None:
    """His, of brown leather, for work that is not dirty: welt, heel, a cap over the toes, tongue, laces still tied, trodden down a little at the back where he slips in."""
    o = foot(1.0, left=left)
    n = len(o)
    toe = 0.007 * np.clip((-o[:, 1] - 0.09) / 0.05, 0, 1)
    z3 = lambda ring, z: np.c_[ring, np.full(n, z) if np.ndim(z) == 0 else z]
    heel = np.where(o[:, 1] > 0.06, 0.0, 0.012)  # daylight under the arch
    loops(p, [z3(o * 0.99, heel + toe), z3(o * 1.0, 0.024 + toe), z3(o * 1.045, 0.026 + toe), z3(o * 1.045, 0.032 + toe), z3(o * 0.98, 0.0335 + toe)], "rubber", [PLAIN, PLAIN, dim(srgb("#6a4a30", "rubber"), 1), dim(srgb("#6a4a30", "rubber"), 1), PLAIN], first=True)
    # The upper: rings that draw in from the welt to the opening, which lies behind the laces
    a = np.arctan2(o[:, 1] - 0.045, o[:, 0])
    top = np.c_[0.027 * np.cos(a), 0.068 + 0.062 * np.sin(a)]
    back = np.clip((o[:, 1] - 0.03) / 0.1, 0, 1)
    rows, tone = [], []
    for s, z, g in ((0.0, 0.033, 0.0), (0.02, 0.044, 0.02), (0.1, 0.058, 0.0), (0.3, 0.07, -0.02), (0.6, 0.08, -0.03), (1.0, 0.0, 0.0)):
        q = (o * (1 - s) + top * s) * (1 + g)
        front = np.clip((-q[:, 1] - 0.02) / 0.12, 0, 1)
        high = z + toe * (1 - s) - 0.012 * front * s * 2 if s < 1 else 0.088 + 0.012 * back - 0.004 * np.abs(np.cos(a))
        if s < 1:
            high = high + 0.012 * back * s
        rows.append(z3(q, high))
        crease = 0.12 * np.exp(-(((q[:, 1] + 0.055) / 0.014) ** 2)) + 0.1 * np.exp(-(((q[:, 1] + 0.032) / 0.01) ** 2))
        rub = 0.25 * np.clip((-q[:, 1] - 0.1) / 0.04, 0, 1)
        tone.append(np.c_[np.outer((0.92 + 0.08 * (s > 0.05)) * (1 - crease + rub), t[:3]), np.zeros(n)])
    v = np.vstack(rows)
    p.add(v, [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(5) for i in range(n)], "plastic", np.vstack(tone), smooth=True)
    rim = rows[-1]
    p.tube(np.vstack([rim, rim[:1]]), 0.0034, "plastic", 5, dim(t, 0.7), caps=False)
    c = rim.mean(0)
    loops(p, [rim, c + (rim - c) * (0.86, 0.9, 1) + (0, 0, -0.012), c + (rim - c) * (0.95, 0.97, 1) + (0, -0.004, -0.045)], "cloth_plain", [dim(t, 0.5), srgb("#8a7050", "cloth_plain"), dim(srgb("#5a4630", "cloth_plain"), 0.5)], cap=True)
    q = bend([(0, 0.022, 0.108), (0, 0.0, 0.092), (0, -0.03, 0.078), (0, -0.06, 0.066)], 2)  # the tongue between its two flaps
    p.add(np.vstack([q + (s * 0.017, 0, -0.002) for s in (-1, 1)]), [(i, i + 1, 8 + i, 7 + i) for i in range(6)], "plastic", dim(t, 0.85), smooth=True)
    lace = srgb("#2a1c12", "cloth_plain")
    for i in range(4):
        y, z = 0.0 - 0.0155 * i, 0.0955 - 0.0062 * i
        p.tube([(-0.02, y, z - 0.005), (0, y - 0.003, z + 0.0015), (0.02, y, z - 0.005)], 0.0019, "cloth_plain", 4, lace, caps=False)
    for s in (-1, 1):
        p.tube(bend([(0, 0.0, 0.098), (s * 0.018, 0.006, 0.106), (s * 0.034, -0.006, 0.092), (s * 0.018, -0.008, 0.094), (0, 0.0, 0.098)], 2), 0.0017, "cloth_plain", 4, lace, caps=False)
        p.tube([(0, 0.0, 0.098), (s * 0.014, -0.02, 0.092), (s * 0.03, -0.034, 0.07)], 0.0017, "cloth_plain", 4, lace, caps=False)


def hanging(p: Mesh, wide: float, long: float, tint: Tint, seed: int, mat: str = "cloth_plain", open_: bool = True, arm: float = 0.58) -> None:
    """A coat on its hanger, seen from its side as often as from in front: hook at the origin, its shoulders across x; front toward -y. Lapels, a vent of dark between them."""
    steel: Tint = (0.4, 0.4, 0.42, 0)
    p.tube(bend([(0.0, 0, -0.085), (0, 0, -0.03), (0.016, 0, 0.0), (0.0, 0, 0.016), (-0.013, 0, 0.004)], 2), 0.0021, "metal", 4, steel, caps=False)
    p.tube(bend([(-wide * 0.43, 0, -0.135), (-wide * 0.2, 0, -0.1), (0, 0, -0.085), (wide * 0.2, 0, -0.1), (wide * 0.43, 0, -0.135)], 2), [0.007, *[0.009] * 7, 0.007], "oak", 6, (0.5, 0.4, 0.3, 0))
    n, m = 12, 6
    t = np.arange(n) / n * 2 * math.pi
    rows, tone = [], []
    for j in range(m + 1):
        f = j / m
        z = -0.1 - 0.02 * (f == 0) * 0 - long * (1 - f)
        half = wide / 2 * np.interp(f, [0, 0.5, 0.86, 0.95, 1], [0.98, 0.9, 1.0, 0.86, 0.28])
        deep = np.interp(f, [0, 0.8, 0.95, 1], [0.075, 0.07, 0.05, 0.035])
        fold = 1 + 0.16 * (1 - f) ** 1.2 * np.sin(t * 5 + seed) + 0.07 * (1 - f) * np.sin(t * 9 + seed * 2)
        rows.append(np.c_[half * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.8, deep * np.sin(t) * fold, z - 0.035 * np.abs(np.cos(t)) * (f > 0.9) * 0.6 + 0.006 * np.sin(t * 3 + seed) * (f == 0)])
        tone.append(np.c_[np.outer(np.clip(0.95 + 0.16 * (fold - 1) / 0.16 * (1 if f < 0.9 else 0), 0.7, 1.15), tint[:3]), np.zeros(n)])
    v = np.vstack(rows)
    p.add(v, [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(m) for i in range(n)], mat, np.vstack(tone), smooth=True)
    p.poly(rows[0][::-1], mat, dim(tint, 0.15))
    ring = rows[-1]  # the collar, turned down
    c = ring.mean(0)
    p.tube(np.vstack([ring, ring[:1]]) + (0, 0, 0.004), 0.014, mat, 6, dim(tint, 1.08), caps=False)
    p.poly(ring + (0, 0, 0.002), mat, dim(tint, 0.2))
    if open_:
        for s in (-1, 1):
            f_ = [(s * 0.004, -0.083, -0.1 - long * 0.42), (s * 0.052, -0.081, -0.1 - long * 0.17), (s * 0.075, -0.074, -0.1 - long * 0.1), (s * 0.05, -0.058, -0.1), (s * 0.03, -0.054, -0.098)]
            p.poly(f_[::s], mat, dim(tint, 1.12)), p.poly([(x, y + 0.004, z) for x, y, z in f_][::-s], mat, dim(tint, 0.6))
        for i in range(3):
            ball(p, (0.014, -0.0825, c[2] - long * (0.47 + 0.15 * i)), 0.0095, "plastic", srgb("#1c1610", "plastic"), 7, 3, 0.9)
    for s in (-1, 1):
        path = [(s * wide * 0.42, 0, -0.15), (s * wide * 0.52, 0, -0.24), (s * wide * 0.545, -0.012, -0.1 - arm * 0.6), (s * wide * 0.53, -0.035, -0.1 - arm)]
        line = tubed(p, path, [(0.05, 0.056), (0.05, 0.06), (0.046, 0.054), (0.04, 0.047)], mat, dim(tint, 0.97), 8, 2, 0.04, seed + s, 0.18)
        q = np.arange(10) / 10 * 2 * math.pi
        p.poly(np.c_[line[-1][0] + 0.036 * np.cos(q), line[-1][1] + 0.042 * np.sin(q), np.full(10, line[-1][2] + 0.006)][::-1], mat, dim(tint, 0.12))


def sweeper(p: Mesh) -> None:
    """An upright of 1980: hood with a lamp and a bumper, its handle locked, the bag slack on its spring, the flex wound on two hooks. Front toward -y."""
    red, grey = srgb("#8a2c24", "plastic"), srgb("#2a2a2c", "plastic")
    o = lambda x0, y0, x1, y1, r, z, dz=0.0: np.c_[(q := oblong(x0, y0, x1, y1, r, 3)), z + dz * np.clip((q[:, 1] - y0) / (y1 - y0), 0, 1)]
    loops(p, [o(-0.172, -0.172, 0.172, 0.13, 0.05, 0.018), o(-0.178, -0.178, 0.178, 0.135, 0.055, 0.026), o(-0.178, -0.178, 0.178, 0.135, 0.055, 0.044), o(-0.168, -0.168, 0.168, 0.13, 0.05, 0.05)], "rubber", PLAIN, first=True)
    loops(p, [o(-0.168, -0.168, 0.168, 0.13, 0.05, 0.05), o(-0.165, -0.165, 0.165, 0.128, 0.05, 0.07), o(-0.15, -0.14, 0.15, 0.12, 0.05, 0.092, 0.012), o(-0.1, -0.08, 0.1, 0.1, 0.045, 0.112, 0.03), o(-0.07, -0.03, 0.07, 0.085, 0.04, 0.145, 0.02)], "plastic", [dim(red, 0.8), red, red, red, dim(red, 0.9)], cap=True)
    p.bevel_box((-0.055, -0.158, 0.071), (0.055, -0.138, 0.091), 0.006, "enamel", (0.62, 0.6, 0.52, 0))
    for s in (-1, 1):
        with at(p, (s * 0.165, 0.09, 0.034), roll=90):
            p.lathe([(0.0005, -0.014), (0.03, -0.012), (0.033, -0.006), (0.033, 0.006), (0.03, 0.012), (0.0005, 0.014)], "rubber", 14)
    p.tube(bend([(0, 0.06, 0.13), (0, 0.095, 0.4), (0, 0.115, 0.9), (0, 0.11, 1.08), (0, 0.065, 1.16), (0, 0.0, 1.165)], 2), [0.013, 0.012, *[0.0115] * 5, 0.0125, *[0.0155] * 3], "chrome", 8, (0.46, 0.45, 0.43, 0))
    p.tube(bend([(0, 0.105, 1.09), (0, 0.065, 1.16), (0, 0.0, 1.165)], 2), 0.0165, "rubber", 9)
    # The bag: cloth, full below, hanging in from its clip
    n = 16
    t = np.arange(n) / n * 2 * math.pi
    rows, tone, bag = [], [], srgb("#4f4a40", "cloth_plain")
    for z, w, d, y in ((0.15, 0.03, 0.025, 0.02), (0.17, 0.06, 0.045, 0.0), (0.24, 0.088, 0.07, -0.012), (0.34, 0.092, 0.07, -0.005), (0.46, 0.08, 0.05, 0.02), (0.6, 0.074, 0.034, 0.045), (0.74, 0.07, 0.024, 0.062), (0.84, 0.066, 0.016, 0.075), (0.86, 0.06, 0.008, 0.078)):
        k = 1 + 0.1 * np.sin(t * 4 + z * 14) * (z < 0.7)
        rows.append(np.c_[w * np.cos(t) * (1 + 0.04 * np.sin(z * 40)), y + d * np.sin(t) * k, z + 0.006 * np.sin(t * 3 + z * 20)])
        tone.append(np.c_[np.outer(0.95 + 0.14 * np.sin(t * 4 + z * 14), bag[:3]), np.zeros(n)])
    v = np.vstack(rows)
    p.add(v, [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(8) for i in range(n)], "cloth_plain", np.vstack(tone), smooth=True)
    p.bevel_box((-0.068, 0.062, 0.848), (0.068, 0.09, 0.872), 0.005, "plastic", grey)
    p.tube([(0, 0.078, 0.87), (0, 0.1, 0.96)], 0.005, "chrome", 5, caps=False)
    for z in (0.56, 0.93):  # its flex, a loop too short left hanging
        p.tube([(0, 0.12, z), (0, 0.15, z), (0, 0.155, z + 0.014 * (1 if z > 0.8 else -1))], 0.006, "plastic", 5, grey)
    for i in range(3):
        x = 0.011 + 0.0065 * i
        p.tube(bend([(x, 0.135, 0.94), (x + 0.008, 0.139, 0.75), (x, 0.135, 0.55), (0, 0.14, 0.535 - 0.004 * i), (-x, 0.135, 0.55), (-x - 0.008, 0.139, 0.75), (-x, 0.135, 0.94), (0, 0.14, 0.95 + 0.004 * i), (x, 0.135, 0.94)], 1), 0.0032, "plastic", 4, grey, caps=False)



def robe(p: Mesh, tint: Tint, long: float, half: Sequence[tuple[float, float]], deep: Sequence[tuple[float, float]], mat: str = "cloth_plain", folds: float = 0.012, waves: int = 5, seed: int = 0, n: int = 40, m: int = 10, wall: float = -0.004) -> np.ndarray:
    """What is cut long and hangs against a door, whole all round: from the neck at the origin down. half, deep: (how far down, metres; half its width, its depth there); its folds grow toward the hem. Gives its rows, (m + 1, n, 3), from
    the hem up; corner n * 3 // 4 of a row is the middle of its front."""
    t = np.arange(n) / n * 2 * math.pi
    down = np.unique(np.r_[np.linspace(0, long, m - 3), [q for q, _ in half if q > 0.001]])[::-1]
    rows, tone = [], []
    for z in down:
        a, b = np.interp(z, *np.array(half).T), np.interp(z, *np.array(deep).T)
        f = z / long
        w = folds * f**0.8 * (np.sin(t * waves + seed) + 0.5 * np.sin(t * (waves * 2 - 1) + seed * 1.7 + z * 2))
        x = (a + w) * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.85
        y = -b / 2 + (b / 2 + w * 1.3) * np.sin(t)
        rows.append(np.c_[x, np.minimum(y - 0.004, wall), -z + 0.03 * np.abs(np.cos(t)) * (z < 0.05) * 0 - 0.008 * np.sin(t * 2 + seed) * (f == 1)])
        tone.append(np.c_[np.outer(np.clip(0.98 + 7 * w, 0.72, 1.12), tint[:3]), np.zeros(n)])
    v, k = np.vstack(rows), len(rows)
    p.add(v, [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(k - 1) for i in range(n)], mat, np.vstack(tone), smooth=True)
    p.poly(rows[0][::-1], mat, dim(tint, 0.2))
    return np.array(rows)


def front(rows: np.ndarray, x: float, z: float, off: float = 0.003) -> np.ndarray:
    """The place on a robe's front at x and height z."""
    n = rows.shape[1]
    half = rows[:, n // 2 :, :]
    zs = half[..., 2].mean(1)
    y = [float(np.interp(x, r[:, 0], r[:, 1])) for r in half]
    return np.array([x, float(np.interp(z, zs, y)) - off, z])


def uniform(p: Mesh, white: Tint) -> None:
    """A nurse's, short sleeves and buttons all the way, on a wire hanger whose hook is at the origin."""
    p.tube(bend([(0, -0.018, -0.068), (0, -0.018, -0.02), (0.018, -0.018, 0.002), (0.012, -0.012, 0.03), (0.0, 0.012, 0.115)], 2), 0.0024, "metal", 5, caps=False)
    p.tube(bend([(-0.19, -0.035, -0.128), (-0.05, -0.02, -0.08), (0, -0.018, -0.068), (0.05, -0.02, -0.08), (0.19, -0.035, -0.128)], 2), 0.0045, "metal", 5, caps=False)
    with at(p, (0, 0, -0.082)):
        rows = robe(p, white, 1.0, ((0, 0.055), (0.012, 0.09), (0.05, 0.19), (0.12, 0.196), (0.2, 0.19), (0.39, 0.158), (0.44, 0.16), (0.58, 0.195), (1.0, 0.235)), ((0, 0.035), (0.06, 0.07), (0.2, 0.095), (0.4, 0.075), (0.6, 0.085), (1.0, 0.1)), "cloth_plain", 0.011, 6, 2)
        on_ = lambda x, z, off=0.003: front(rows, x, z, off)
        for s in (-1, 1):
            path = [(s * 0.15, -0.045, -0.06), (s * 0.21, -0.05, -0.11), (s * 0.245, -0.052, -0.19), (s * 0.258, -0.054, -0.245)]
            line = tubed(p, path, [(0.05, 0.036), (0.062, 0.042), (0.066, 0.045), (0.068, 0.046)], "cloth_plain", dim(white, 0.97), 12, 2, 0.03, s, 0.1)
            way = line[-1] - line[-2]
            tubed(p, [line[-1] - way * 0.9, line[-1], line[-1] + way * 0.15], [(0.072, 0.049), (0.073, 0.05), (0.066, 0.045)], "cloth_plain", dim(white, 1.05), 12, 1)
            t = np.arange(12) / 12 * 2 * math.pi
            p.poly(np.c_[line[-1][0] + 0.066 * np.cos(t), line[-1][1] + 0.044 * np.sin(t), np.full(12, line[-1][2] + 0.008)][::-1], "cloth_plain", dim(white, 0.2))
            o = [on_(s * 0.004, -0.115, 0.007), on_(s * 0.05, -0.1, 0.013), on_(s * 0.088, -0.062, 0.012), (s * 0.058, -0.03, 0.006), (s * 0.03, -0.045, -0.004), on_(s * 0.022, -0.05, 0.008)]  # a pointed collar
            p.poly(o[::s], "cloth_plain", dim(white, 1.1))
        p.add(np.array([on_(-0.03, -0.052, 0.002), on_(0.0, -0.11, 0.002), on_(0.03, -0.052, 0.002), (0.034, -0.02, 0.0), (-0.034, -0.02, 0.0)]), [(0, 1, 2, 3, 4)], "cloth_plain", dim(white, 0.45))
        zs = np.linspace(-0.12, -0.985, 9)
        p.tube([on_(0.012, z, 0.0012) for z in zs], 0.0016, "cloth_plain", 4, dim(white, 0.62), caps=False)  # the edge that buttons over
        for i in range(8):
            c = on_(0.0, -0.15 - 0.095 * i, 0.0035)
            with at(p, c, pitch=90):
                p.lathe([(0.0062, 0), (0.0058, 0.0016), (0.0004, 0.0012)], "plastic", 9, tint=dim(white, 0.72))
        for z, k in ((-0.395, 0.6), (-0.43, 0.6)):  # its belt, sewn on
            ring = [on_(x, z, 0.001) for x in np.linspace(-0.15, 0.15, 9)]
            p.tube(ring, 0.0017, "cloth_plain", 4, dim(white, k), caps=False)
        for x, z, w, h in ((0.095, -0.24, 0.075, 0.085), (-0.105, -0.6, 0.11, 0.13), (0.105, -0.6, 0.11, 0.13)):  # pockets
            q = [on_(x + a * w / 2, z + b * h / 2, 0.0035) for b in (-1, 1) for a in (-1, 0, 1)]
            p.add(np.array([*q, *(np.array(c) + (0, -0.0008, 0.016 * (1 if i > 2 else 0) * 0) for i, c in enumerate(q))]), [(0, 1, 4, 3), (1, 2, 5, 4)], "cloth_plain", dim(white, 0.93), smooth=True)
            p.tube([q[3], q[4], q[5]], 0.0022, "cloth_plain", 4, dim(white, 0.7), caps=False)
        for x, hue in ((0.08, "#24407a"), (0.096, "#b01c1c")):  # what she writes with
            c = on_(x, -0.2, 0.004)
            p.tube([c + (0, 0, -0.02), c + (0, -0.002, 0.03)], 0.0036, "plastic", 7, srgb(hue, "plastic"))
        c = on_(-0.09, -0.19, 0.006)
        with at(p, c, 10, roll=3):  # a badge without a name
            p.bevel_box((-0.032, -0.002, -0.02), (0.032, 0.001, 0.02), 0.001, "plastic", (0.62, 0.62, 0.6, 0))
            p.poly([(-0.03, -0.0024, 0.008), (0.03, -0.0024, 0.008), (0.03, -0.0024, 0.0175), (-0.03, -0.0024, 0.0175)], "plastic", srgb("#2a6a7a", "plastic"))
            p.poly([(-0.027, -0.0024, -0.016), (-0.01, -0.0024, -0.016), (-0.01, -0.0024, 0.004), (-0.027, -0.0024, 0.004)], "paper", srgb("#8a6a50", "paper"))
            for z in (-0.002, -0.01):
                p.poly([(-0.004, -0.0024, z), (0.026, -0.0024, z), (0.026, -0.0024, z + 0.003), (-0.004, -0.0024, z + 0.003)], "paper", srgb("#3a3a3a", "paper"))


def gown(p: Mesh, t: Tint) -> None:
    """A dressing gown on a hook at the origin, by the loop in its collar: all its cloth falls from one spot; quilted shawl collar, turned-up sleeves, its belt still through one loop."""
    pale = dim(t, 1.3)
    with at(p, (0, 0, -0.01)):
        rows = robe(p, t, 1.16, ((0, 0.05), (0.03, 0.1), (0.1, 0.165), (0.25, 0.19), (0.5, 0.19), (0.8, 0.215), (1.16, 0.25)), ((0, 0.05), (0.1, 0.12), (0.3, 0.13), (0.6, 0.105), (1.16, 0.115)), "wool", 0.017, 5, 4)
        on_ = lambda x, z, off=0.003: front(rows, x, z, off)
        for s in (-1, 1):
            path = [(s * 0.1, -0.06, -0.075), (s * 0.18, -0.068, -0.17), (s * 0.225, -0.072, -0.34), (s * 0.232, -0.082, -0.52), (s * 0.222, -0.092, -0.63)]
            line = tubed(p, path, [(0.05, 0.042), (0.064, 0.05), (0.064, 0.052), (0.066, 0.054), (0.068, 0.056)], "wool", dim(t, 0.95), 12, 2, 0.05, s + 3, 0.2)
            way = (line[-1] - line[-2]) / np.linalg.norm(line[-1] - line[-2])
            c = line[-1]
            tubed(p, [c - way * 0.075, c - way * 0.07, c - way * 0.03, c + way * 0.004, c + way * 0.008], [(0.068, 0.056), (0.077, 0.064), (0.079, 0.066), (0.077, 0.064), (0.06, 0.05)], "wool", pale, 12, 1, 0.02, s)
            a = np.arange(12) / 12 * 2 * math.pi
            p.poly(np.c_[c[0] + 0.062 * np.cos(a), c[1] + 0.052 * np.sin(a), np.full(12, c[2] - 0.004)][::-1], "wool", dim(t, 0.2))
            zs, xs = (0.0, -0.06, -0.16, -0.3, -0.46, -0.58), (0.03, 0.062, 0.075, 0.056, 0.03, 0.012)
            q = [(s * 0.045, -0.035, 0.006), *(on_(s * x, z, 0.007) for x, z in zip(xs[1:], zs[1:]))]
            p.tube(bend(q, 2), [0.016, 0.02, 0.024, 0.026, 0.027, 0.026, 0.024, 0.021, 0.018, 0.015, 0.01], "wool", 8, pale, caps=False)
        q = np.linspace(0, math.pi, 6)
        p.tube(np.c_[0.047 * np.cos(q), -0.035 + 0.02 * np.sin(q), 0.006 + 0.006 * np.sin(q)], 0.017, "wool", 8, pale, caps=False)
        zs = np.array([-0.05, -0.12, -0.2, -0.3, -0.4, -0.5])
        ws = np.array([0.05, 0.066, 0.066, 0.05, 0.03, 0.006])
        p.add(np.array([on_(e * a, z, 0.006) for z, a in zip(zs, ws) for e in (-1, 0, 1)]), [(3 * j + i, 3 * j + 3 + i, 3 * j + 4 + i, 3 * j + 1 + i) for j in range(5) for i in (0, 1)], "wool", dim(t, 0.38), smooth=True)  # the lining, in the dark between
        for x, z1, seed in ((-0.02, -1.0, 0.0), (0.03, -0.86, 1.0)):  # both ends of its belt
            zs = np.linspace(-0.5, z1, 5)
            line = np.array([on_(x * (1 + 0.6 * i / 4) + 0.006 * math.sin(i * 2 + seed), z, 0.007) for i, z in enumerate(zs)])
            p.tube(line, [0.008, 0.0085, 0.0085, 0.0085, 0.0075], "wool", 6, dim(t, 1.18))
        for s in (-1, 1):  # the loops for it, and two patch pockets
            c = on_(s * 0.17, -0.5, 0.002)
            p.tube([c + (0, 0, 0.03), c + (0, -0.008, 0.015), c + (0, -0.008, -0.015), c + (0, 0, -0.03)], 0.0025, "wool", 4, dim(t, 0.8), caps=False)
            p.tube([on_(s * 0.06, -0.655, 0.004), on_(s * 0.115, -0.65, 0.005), on_(s * 0.17, -0.655, 0.004)], 0.0075, "wool", 6, pale)
    p.tube(bend([(0, -0.004, -0.012), (0, -0.04, -0.018), (0, -0.06, -0.004), (0, -0.064, 0.018)], 1), 0.0048, "chrome", 6, srgb("#b08a40", "chrome"))
    p.tube([(-0.02, -0.03, -0.012), (-0.008, -0.05, 0.004), (0.008, -0.05, 0.004), (0.02, -0.03, -0.012)], 0.0028, "wool", 4, dim(t, 0.7), caps=False)
