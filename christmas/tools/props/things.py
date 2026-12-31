"""Small shared pieces for park.py and street.py: logs, bars with snow on them, icicles, a dome or a long loaf of snow, somebody else's scanned model as plain faces."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import bpy
from kit import ROOT
from shape import Array, Fine, Vec, clay, np, plain, thin


def heap(m: Fine, at: Vec, r: float | tuple[float, float], tall: float, far: bool = False, seed: int = 0, square: float = 1.0, n: int = 0) -> None:
    """A dome of snow with a rounded lip, `square` under 1 fills out toward its corners."""
    rx, ry = (r, r) if np.isscalar(r) else r
    rng = np.random.default_rng(abs(seed))
    ph = rng.uniform(0, 6.28, 3)
    n = n or (8 if far else 18)
    rows = np.array([(0.93, 0.0), (1.02, 0.2), (1.0, 0.42), (0.86, 0.78), (0.55, 0.96), (0.0, 1.0)] if not far else [(1.0, 0.0), (0.92, 0.6), (0.0, 1.0)])
    a = np.arange(n + 1) / n * 2 * np.pi
    c, s = np.cos(a), np.sin(a)
    c, s = np.sign(c) * np.abs(c) ** square, np.sign(s) * np.abs(s) ** square
    v, uv = [], []
    for q, z in rows:
        wob = 1 + (0.035 * np.sin(2 * a + ph[0]) + 0.025 * np.sin(5 * a + ph[1])) * q
        v.append(np.stack([at[0] + rx * q * c * wob, at[1] + ry * q * s * wob, at[2] + tall * z * (1 + 0.05 * np.sin(3 * a + ph[2]) * q)], -1))
        uv.append(v[-1][:, :2])
    k = n + 1
    m.add(np.vstack(v), [(i * k + j, i * k + j + 1, (i + 1) * k + j + 1, (i + 1) * k + j) for i in range(len(rows) - 1) for j in range(n)], "snow", uv=np.vstack(uv), smooth=True)


def drift(m: Fine, r: float | tuple[float, float], wide: float, tall: float, far: bool = False, seed: int = 0, square: float = 1.0, at: Vec = (0, 0, 0)) -> None:
    """The snow a thing stands in: hugs it (r: its half sizes) up to `tall`, uneven, higher on the lee side, and runs out under the ground's own snow, so that no edge shows."""
    rx, ry = (r, r) if np.isscalar(r) else r
    ph = np.random.default_rng(seed).uniform(0, 6.28, 4)
    n = 6 if far else 22
    a = np.arange(n + 1) / n * 2 * np.pi
    c, s = np.cos(a), np.sin(a)
    # As far as the corner of a square reaches, if it is one.
    k = 1 / np.maximum(np.abs(c) ** (2 / square) + np.abs(s) ** (2 / square), 1e-9) ** (square / 2)
    high = tall * (0.8 + 0.28 * np.sin(a + ph[0]) + 0.16 * np.sin(3 * a + ph[1]))
    v = []
    for u in (0.0, 1.0) if far else (0.0, 0.3, 0.62, 1.0):
        out = wide * u * (1 + 0.22 * np.sin(2 * a + ph[2]) + 0.1 * np.sin(5 * a + ph[3]))
        v.append(np.stack([at[0] + c * (k * (rx - 0.04) + out), at[1] + s * (k * (ry - 0.04) + out), at[2] + high * (1 - u) ** 1.8 - (0.09 * u**2 if far else 0.12 * u**2.4)], -1))
    p = np.vstack(v)
    j = n + 1
    m.add(p, [(i * j + q, (i + 1) * j + q, (i + 1) * j + q + 1, i * j + q + 1) for i in range(len(v) - 1) for q in range(n)], "snow", (0.45, 0.45, 0.5, 0.0), uv=p[:, :2], smooth=True)


def turned(m: Fine, profile: Sequence[tuple[float, float]], mat: str, n: int, tint: Callable[[Array, Array, Array], Array], warp: Callable[[Array, Array], Array] | None = None, smooth: bool = True) -> None:
    """As the kit's lathe, but worn: warp(angle, height) is how far out each corner has moved, tint(angle, height, radius) its colour (n, 3)."""
    a = np.arange(n + 1) / n * 2 * np.pi
    q = np.asarray(profile, float)
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    A, r, z, s = np.tile(a, len(q)), *(np.repeat(x, n + 1) for x in (q[:, 0], q[:, 1], run))
    if warp is not None:
        r = r + warp(A, z)
    j = n + 1
    colour = np.c_[np.clip(tint(A, z, r), 0, 1), np.full(len(A), 0.3)]
    m.add(np.stack([r * np.cos(A), r * np.sin(A), z], -1), [(i * j + k, i * j + k + 1, (i + 1) * j + k + 1, (i + 1) * j + k) for i in range(len(q) - 1) for k in range(n)], mat, colour,
          np.stack([A * q[:, 0].max(), s], -1), smooth=smooth)


def ridge(m: Fine, points: Sequence[Vec], wide: float | Array, tall: float, far: bool = False, seed: int = 0, taper: bool = True) -> None:
    """Snow lying along a bar: half as wide as `wide` to each side, flat below, round above. Points run along the top of the bar."""
    p = np.asarray(points, float)
    rng = np.random.default_rng(seed)
    d = np.gradient(p, axis=0)
    side = np.stack([-d[:, 1], d[:, 0], np.zeros(len(p))], -1)
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-6)
    a = np.linspace(-0.25, np.pi + 0.25, 4 if far else 7)
    size = 1 + rng.uniform(-0.14, 0.14, len(p))
    if taper:
        size = size * np.clip(np.minimum(np.arange(len(p)), np.arange(len(p))[::-1]) + 0.12, 0, 1)
    v = p[:, None] + side[:, None] * (np.cos(a)[None, :, None] * (np.broadcast_to(wide, len(p)) / 2 * np.sqrt(size))[:, None, None]) + np.array([0, 0, 1.0]) * ((np.sin(a) * tall)[None] * size[:, None])[..., None]
    k = len(a)
    v = v.reshape(-1, 3)
    m.add(v, [(i * k + j, i * k + j + 1, (i + 1) * k + j + 1, (i + 1) * k + j) for i in range(len(p) - 1) for j in range(k - 1)], "snow", uv=v[:, :2] + v[:, 2:], smooth=True)


def line(a: Vec, b: Vec, n: int) -> Array:
    return np.asarray(a, float) + np.linspace(0, 1, n)[:, None] * (np.asarray(b, float) - np.asarray(a, float))


def log(m: Fine, a: Vec, b: Vec, r: float, far: bool, seed: int = 0, bark: str = "bark_maple") -> None:
    rng = np.random.default_rng(seed)
    p = line(a, b, 2 if far else 4)
    q = r * rng.uniform(0.93, 1.05, len(p))
    n = 6 if far else 11
    m.tube(p, q, bark, n, (0.5, 0.46, 0.42, 0), caps=False)
    d = (p[-1] - p[0]) / np.linalg.norm(p[-1] - p[0])
    pale = rng.uniform(0.62, 0.95)
    for i, s in ((0, -1), (-1, 1)):
        u = np.cross(d, (0, 0, 1) if abs(d[2]) < 0.9 else (1, 0, 0))
        u /= np.linalg.norm(u)
        w = np.cross(d, u)
        t = np.arange(n) / n * 2 * np.pi
        ring = p[i] + q[i] * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * w)
        m.add(np.vstack([ring, p[i] + d * s * 0.004]), [(j, (j + 1) % n, n)[:: s] for j in range(n)], "wood_raw", (pale, pale * 0.86, pale * 0.66, 0))


def icicle(m: Fine, at: Vec, long: float, r: float, sides: int = 5, lean: float = 0.0) -> None:
    t = np.linspace(0, 1, 5)
    m.tube([(at[0] + lean * long * v * v, at[1], at[2] - long * v) for v in t], [r, r * 0.82, r * 0.5, r * 0.28, r * 0.05], "ice", sides, (0.75, 0.78, 0.82, 0), caps=False)


def scanned(name: str, triangles: int, tall: float, only: int = 0) -> tuple[Array, Array, Array]:
    """A model from docs/research/assets.md (Poly Haven, CC0): corners in metres standing on the origin, `tall` high, its triangles and smooth normals. Only its shape is used.
    only: where the file holds two side by side, -1 for the left one, 1 for the right."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(next((ROOT / f"out/assets/models/{name}").glob("*.gltf"))))
    vs, fs, n = [], [], 0
    for o in [o for o in bpy.data.objects if o not in before]:
        if o.type == "MESH":
            me = o.data
            me.calc_loop_triangles()
            v = np.array([o.matrix_world @ p.co for p in me.vertices])
            f = np.array([t.vertices[:] for t in me.loop_triangles])
            vs.append(v)
            fs.append(f + n)
            n += len(v)
        bpy.data.objects.remove(o)
    v, f = np.vstack(vs), np.vstack(fs)
    # Corners split for the texture's sake are joined again.
    _, first, back = np.unique(np.round(v, 5), axis=0, return_index=True, return_inverse=True)
    v, f = v[first], back.reshape(-1)[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    if only:
        ax = int(np.ptp(v[:, :2], axis=0).argmax())
        mid = (v[:, ax].min() + v[:, ax].max()) / 2
        f = f[((v[:, ax] - mid) * only > 0)[f].all(1)]
        used, f = np.unique(f, return_inverse=True)
        v, f = v[used], f.reshape(-1, 3)
    lo, hi = v.min(0), v.max(0)
    v = (v - [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]) * tall / (hi[2] - lo[2])
    v, f = thin(v, f, triangles)
    f = f[np.sort(np.unique(np.sort(f, 1), axis=0, return_index=True)[1])]
    face = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    normal = np.zeros_like(v)
    for k in range(3):
        np.add.at(normal, f[:, k], face)
    return v, f, normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)




def wire(m: Fine, points: Sequence[Vec], r: float, far: bool, color: str = "#16301c", n: int = 0, sides: int = 5, mat: str = "rubber") -> Array:
    """A smooth cable; returns its line."""
    p = clay.smooth(points, n or (len(points) - 1) * (2 if far else 6) + 1)
    m.tube(p, r, mat, 3 if far else sides, plain(color, mat), caps=False)
    return p


MAPLE = np.array([(90, 1.0), (75, 0.6), (47, 0.94), (31, 0.55), (3, 0.74), (-32, 0.4), (-90, 0.24), (212, 0.4), (177, 0.74), (149, 0.55), (133, 0.94), (105, 0.6)], float) * (np.pi / 180, 1)
"""The outline of a maple leaf round the place where its stem meets it: angle and how far out, its tip up."""


def leaf_lines(rng: np.random.Generator) -> tuple[Array, Array, Array]:
    """One leaf of size 1, flat: x and y of its corners, and how far each has curled up as it dried: the points most, one side more than the other."""
    a, r = MAPLE.T
    r = r * rng.uniform(0.85, 1.12, len(r))
    x, y = np.cos(a) * r * rng.uniform(0.75, 0.95), np.sin(a) * r + 0.1
    return x, y, np.clip(rng.uniform(0.15, 0.6) * np.abs(x) ** 1.5 + rng.uniform(-0.1, 0.45) * x + rng.uniform(0, 0.4) * np.maximum(y, 0) ** 2, 0.02, 0.8)


__all__ = ["drift", "heap", "icicle", "leaf_lines", "line", "log", "ridge", "scanned", "turned", "wire"]
