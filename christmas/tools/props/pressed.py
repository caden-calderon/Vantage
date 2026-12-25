"""Pieces for what comes out of a press or a mould: boxes and plates whose flat faces stay flat and whose edges are truly round (each corner carries the normal of its own big face, so a chamfer one face wide
catches a clean line of light), screws, stickers, and a cap of snow that follows the outline it lies on. The kit's axes; for street.py, kerb.py and park.py."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from car_parts import curved
from shape import Array, Fine, Vec, np

Tint = Sequence[float]


def adorn(m: Fine, v: Array, faces: Sequence[Sequence[int]], normal: Array, mat: str, tint: Tint | Array) -> None:
    """Faces with a normal for each corner, in the current frame."""
    old = len(m.faces)
    m.add(v, faces, mat, tint, smooth=True)
    turn = np.linalg.inv(m.frames[-1][:3, :3])
    n = np.asarray(normal, float) @ turn
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    flip = np.linalg.det(m.frames[-1][:3, :3]) < 0
    for k, f in enumerate(faces):
        m.normals[old + k] = n[list(f[::-1] if flip else f)]


def case(m: Fine, lo: Vec, hi: Vec, r: float, mat: str, tint: Tint = (0.5, 0.5, 0.5, 0.0), skip: str = "") -> None:
    """A box with rounded edges. skip: sides left out with their edges, as the kit's box: l r f k b t.
    r 0: a plain box, for what is far off."""
    if r <= 0:
        m.box(lo, hi, mat, tuple(tint), skip)
        return
    a, b = np.asarray(lo, float), np.asarray(hi, float)
    mid, half = (a + b) / 2, (b - a) / 2
    r = min(r, half.min() * 0.95)
    v, normal, index = [], [], {}
    for s in np.ndindex(2, 2, 2):
        for ax in range(3):
            p = (np.array(s) * 2 - 1) * (half - r)
            p[ax] = (s[ax] * 2 - 1) * half[ax]
            index[(*s, ax)] = len(v)
            v.append(mid + p)
            normal.append(np.eye(3)[ax] * (s[ax] * 2 - 1))
    gone = {{"l": (0, 0), "r": (0, 1), "f": (1, 0), "k": (1, 1), "b": (2, 0), "t": (2, 1)}[c] for c in skip}
    faces = []
    for ax in range(3):
        u, w = (ax + 1) % 3, (ax + 2) % 3
        for side in (0, 1):
            if (ax, side) not in gone:
                q = []
                for c, d in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    s = [0, 0, 0]
                    s[ax], s[u], s[w] = side, c, d
                    q.append(index[(*s, ax)])
                faces.append(q)
        for c in (0, 1):
            for d in (0, 1):
                if (u, c) in gone or (w, d) in gone:
                    continue
                s0, s1 = [0, 0, 0], [0, 0, 0]
                s0[u], s0[w], s1[u], s1[w], s1[ax] = c, d, c, d, 1
                faces.append([index[(*s0, u)], index[(*s1, u)], index[(*s1, w)], index[(*s0, w)]])
    for s in np.ndindex(2, 2, 2):
        if not any((k, s[k]) in gone for k in range(3)):
            faces.append([index[(*s, k)] for k in range(3)])
    p = np.array(v)
    faces = [q if np.cross(p[q[1]] - p[q[0]], p[q[2]] - p[q[0]]) @ (p[q].mean(0) - mid) > 0 else q[::-1] for q in faces]
    adorn(m, p, faces, np.array(normal), mat, tint)


def plate(m: Fine, outline: Array, y0: float, y1: float, r: float, mat: str, tint: Tint = (0.5, 0.5, 0.5, 0.0), back: bool = True, dent: Callable[[Array], Array] | None = None) -> None:
    """A thick sheet standing upright, its face at y0 looking toward -y, its outline (x, z) counterclockwise as seen from there; the rim is rounded by r."""
    q = np.asarray(outline, float)
    if np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]) < 0:
        q = q[::-1]
    d = np.roll(q, -1, 0) - q
    e = np.stack([d[:, 1], -d[:, 0]], -1) / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    n = e + np.roll(e, 1, 0)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    k = len(q)
    at = lambda p, y: np.stack([p[:, 0], np.full(k, y), p[:, 1]], -1)
    out = np.stack([n[:, 0], np.zeros(k), n[:, 1]], -1)
    front, rear = np.tile((0.0, -1, 0), (k, 1)), np.tile((0.0, 1, 0), (k, 1))
    rows = [at(q - n * r, y0), at(q, y0 + r), at(q, y1 - (r if back else 0))]
    normals = [front, out, out]
    if back:
        rows.append(at(q - n * r, y1))
        normals.append(rear)
    v = np.vstack(rows)
    if dent is not None:
        v = v + dent(v)
    faces = [(j * k + i, (j + 1) * k + i, (j + 1) * k + (i + 1) % k, j * k + (i + 1) % k)[::-1] for j in range(len(rows) - 1) for i in range(k)]
    faces.append(tuple(range(k)))
    if back:
        faces.append(tuple(range(3 * k, 4 * k))[::-1])
    # The sides by the way they look; face and back are known, and need not be convex.
    many, n3 = (len(rows) - 1) * k, np.vstack(normals)
    faces[:many] = [f if np.cross(v[f[1]] - v[f[0]], v[f[2]] - v[f[0]]) @ n3[list(f)].sum(0) > 0 else tuple(f[::-1]) for f in faces[:many]]
    adorn(m, v, faces, np.vstack(normals), mat, tint)


def rounded(x0: float, z0: float, x1: float, z1: float, r: float, arc: int = 3) -> Array:
    return curved([(x0, z0, r), (x1, z0, r), (x1, z1, r), (x0, z1, r)], 9.0, arc)


def screw(m: Fine, x: float, z: float, y: float, r: float = 0.005, mat: str = "chrome", tint: Tint = (0.42, 0.42, 0.43, 0.0), turn: float = 0.4) -> None:
    """A round head on a face that looks toward -y, and the slot in it."""
    a = np.arange(7) * 2 * np.pi / 7
    ring = np.stack([x + r * np.cos(a), np.full(7, y), z + r * np.sin(a)], -1)
    top = np.array([x, y - r * 0.55, z])
    n = np.vstack([np.stack([np.cos(a), np.full(7, -0.5), np.sin(a)], -1), [(0, -1, 0)]])
    adorn(m, np.vstack([ring, top]), [(i, (i + 1) % 7, 7) for i in range(7)], n, mat, tint)
    c, s = np.cos(turn) * r * 0.75, np.sin(turn) * r * 0.75
    w = np.array([-s, 0, c]) * 0.22
    d = np.array([c, 0, s])
    o = top - (0, 0.0003, 0)
    m.add(np.array([o - d - w, o + d - w, o + d + w, o - d + w]), [(0, 1, 2, 3)], "rubber", (0.3, 0.3, 0.3, 0))


def cap(m: Fine, outline: Array, z: float, thick: float, far: bool, seed: int = 0, lip: float = 0.02, lean: tuple[float, float] = (0.0, 0.0), level: Callable[[Array], Array] | None = None, bites: float = 1.0) -> None:
    """Snow on something level with a convex outline (x, y), counterclockwise from above: upright, crumbling edges that hang over a little, a back of slow waves, here and there a piece broken off.
    lean: how much higher it lies toward +x and +y; level: the height of what it lies on, for places (n, 2)."""
    q = np.asarray(outline, float)
    if np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]) < 0:
        q = q[::-1]
    # Even steps round it.
    shut = np.vstack([q, q[:1]])
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(shut, axis=0), axis=1))]
    k = max(8, min(12 if far else 40, round(run[-1] / (0.12 if far else 0.055))))
    s = np.arange(k) / k * run[-1]
    q = np.stack([np.interp(s, run, shut[:, i]) for i in (0, 1)], -1)
    mid, size = q.mean(0), np.ptp(q, axis=0)
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 6.28, 8)
    a = np.arange(k) / k * 2 * np.pi
    wob = 0.6 * np.sin(2 * a + ph[0]) + 0.5 * np.sin(5 * a + ph[1]) + 0.35 * np.sin(9 * a + ph[2])
    bite = np.clip(np.sin(3 * a + ph[3]) + 0.6 * np.sin(7 * a + ph[4]) - 0.75, 0, 1) * bites
    in_ = (mid - q) / np.maximum(np.linalg.norm(mid - q, axis=1, keepdims=True), 1e-9)
    deep = min(size.min() / 2, thick)
    rows = []
    # (how far in as a share of the depth of its edge, how high)
    for part, high in ((-1, -0.10), (-0.7, 0.16), (0.05, 0.62), (0.45, 0.88), (1.0, 1.0)) if not far else ((-0.8, -0.06), (0.1, 0.7), (1.0, 1.0)):
        by = part * lip * (1 + 0.5 * wob) if part < 0 else part * deep * 0.72
        p = q + in_ * (by + bite * lip * 1.8 * (part < 0.6))[:, None]
        rows.append((p, high * (1 - 0.45 * bite * (part < 0.6))))
    inner = rows[-1][0]
    for t in (0.5,) if not far else ():
        rows.append((inner + (mid - inner) * t, np.full(k, 1.03)))
    v = []
    for p, high in rows:
        e = (p - mid) / np.maximum(size, 1e-6)
        wave = 1 + 0.07 * np.sin(p[:, 0] * 9 / max(size[0], 0.3) + ph[5]) + 0.06 * np.sin(p[:, 1] * 8 / max(size[1], 0.3) + ph[6]) + e[:, 0] * lean[0] + e[:, 1] * lean[1]
        base = z if level is None else level(p)
        v.append(np.stack([p[:, 0], p[:, 1], base + thick * high * wave], -1))
    base = z if level is None else float(level(mid[None])[0])
    v.append(np.array([[mid[0], mid[1], base + thick * 1.04]]))
    n = len(rows)
    faces = [(j * k + i, j * k + (i + 1) % k, (j + 1) * k + (i + 1) % k, (j + 1) * k + i) for j in range(n - 1) for i in range(k)] + [((n - 1) * k + i, (n - 1) * k + (i + 1) % k, n * k) for i in range(k)]
    p = np.vstack(v)
    m.add(p, faces, "snow", uv=p[:, :2] + p[:, 2:], smooth=True)


def sticker(m: Fine, x: float, z: float, y: float, w: float, h: float, ground: Tint, marks: Sequence[tuple[float, float, float, float, Tint]] = (), turn: float = 0.0, torn: float = 0.0) -> None:
    """Paper stuck on a face that looks toward -y; marks: from, to (shares of it) and colour. torn: how much of its upper right corner has gone."""
    c, s = np.cos(turn), np.sin(turn)

    def at(u: float, v: float, d: float) -> tuple[float, float, float]:
        a, b = (u - 0.5) * w, (v - 0.5) * h
        return (x + a * c - b * s, y - d, z + a * s + b * c)
    o = [(0, 0), (1, 0), (1, 1 - torn), (1 - torn * 0.55, 1 - torn * 0.5), (1 - torn * 1.2, 1), (0, 1)] if torn else [(0, 0), (1, 0), (1, 1), (0, 1)]
    m.poly([at(u, v, 0.0006) for u, v in o], "paper", ground)
    for u0, v0, u1, v1, col in marks:
        m.poly([at(u, v, 0.0011) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))], "paper", col)


__all__ = ["adorn", "cap", "case", "plate", "rounded", "screw", "sticker"]
