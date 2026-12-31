"""Small things several props share: boxes rounded as plastic is, ribbon and its bows, a rolled newspaper, a mitten."""

from __future__ import annotations

from collections.abc import Sequence

from prints import where
from shape import Array, Fine, Vec, clay, np, plain

Tint = tuple[float, ...]


def soft_box(m: Fine, lo: Vec, hi: Vec, r: float, mat: str, tint: Tint, far: bool = False, steps: int = 2, skip: str = "") -> None:
    """A box with round edges and corners, `steps` faces to each quarter turn, and normals to match. skip: b, t: bottom or top left out."""
    if far:
        m.box(lo, hi, mat, tint, skip)
        return
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    r = min(r, half.min() * 0.98)
    t = np.tan(np.linspace(0, np.pi / 4, steps + 1))
    for ax in range(3):
        u, w = (ax + 1) % 3, (ax + 2) % 3
        for s in (-1, 1):
            if ax == 2 and ("b" if s < 0 else "t") in skip:
                continue
            a, b = (np.r_[-(half[k] - r) - r * t[::-1], (half[k] - r) + r * t] for k in (u, w))
            g, h = np.meshgrid(a, b)
            p = np.zeros((g.size, 3))
            p[:, u], p[:, w], p[:, ax] = g.ravel(), h.ravel(), s * half[ax]
            inner = np.clip(p, -(half - r), half - r)
            d = p - inner
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            k = len(a)
            f = [(j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i)[::s] for j in range(len(b) - 1) for i in range(k - 1)]
            old = len(m.faces)
            m.add(mid + inner + d * r, f, mat, tint, np.stack([g.ravel(), h.ravel()], -1), smooth=True)
            turned = d @ np.linalg.inv(m.frames[-1][:3, :3])
            turned /= np.linalg.norm(turned, axis=1, keepdims=True)
            for i, q in enumerate(f):
                m.normals[old + i] = turned[list(q)]


def ribbon(m: Fine, pts: Sequence[Vec], wide: float, side: Vec | Array, mat: str, tint: Tint, n: int = 0, curl: float = 0.0) -> None:
    """A band along points, seen from both sides; side: which way its width lies, one or one for each point. curl: how far its edges are bent up, metres."""
    p = clay.smooth(pts, n or (len(pts) - 1) * 3 + 1) if len(pts) > 2 else np.asarray(pts, float)
    s = np.asarray(side, float)
    if s.ndim > 1:
        s = np.stack([np.interp(np.linspace(0, 1, len(p)), np.linspace(0, 1, len(s)), s[:, k]) for k in range(3)], -1)
    s = np.broadcast_to(s, p.shape)
    s = s / np.linalg.norm(s, axis=1, keepdims=True) * wide / 2
    d = np.gradient(p, axis=0)
    up = np.cross(d, s)
    up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-9)
    k = len(p)
    rows = [p - s, p + up * curl, p + s] if curl else [p - s, p + s]
    v = np.vstack(rows)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    uv = np.vstack([np.stack([run, np.full(k, j * wide / (len(rows) - 1))], -1) for j in range(len(rows))])
    f = [(j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i) for j in range(len(rows) - 1) for i in range(k - 1)]
    m.add(v, f, mat, tint, uv, smooth=True)
    m.add(v, [q[::-1] for q in f], mat, (*(c * 0.8 for c in tint[:3]), 0.0), uv, smooth=True)


def bow(m: Fine, size: float, mat: str, tint: Tint, wide: float = 0.035, tails: Sequence[float] = (0.13, 0.16), droop: float = 0.35) -> None:
    """A tied bow on a wall behind it (y 0, seen from -y): two loops that gape, a knot, two tails cut on the slant. size: how far a loop reaches."""
    for s in (-1, 1):
        a = [(0, -0.012, 0.0), (s * size * 0.45, -0.034, 0.32 * size), (s * size * 0.95, -0.040, 0.16 * size - droop * 0.2 * size), (s * size * 0.98, -0.022, -droop * 0.45 * size), (s * size * 0.5, -0.010, -0.16 * size), (0, -0.010, 0.0)]
        # Its width stands away from the wall at the knot and turns upright in the loop.
        ribbon(m, a, wide, np.array([(0, 0.35, 1.0), (-0.25 * s, 0.75, 1.0), (0, 0.9, 0.5), (0, 0.9, 0.5), (-0.25 * s, 0.6, 1.0), (0, 0.35, 1.0)]), mat, tint, 11)
        long = tails[0] if s < 0 else tails[1]
        ribbon(m, [(0, -0.013, -0.004), (s * 0.028, -0.024, -0.35 * long), (s * 0.040, -0.014, -0.75 * long), (s * (0.052 + 0.01 * s), -0.018, -long)], wide * 0.86, (1.0, 0.25 * s, 0.35 * s), mat, tint, 7)
    soft_box(m, (-0.014, -0.036, -0.018), (0.014, -0.002, 0.018), 0.010, mat, tuple(c * 0.92 for c in tint[:3]) + (0.0,), steps=1)


def rolled(m: Fine, r: float, long: float, far: bool = False, n: int = 14, band: bool = True, print_: str = "newspaper", tint: Tint = (0.46, 0.45, 0.42, 0.0)) -> None:
    """A newspaper folded and rolled, lying along y from 0 to -long round the frame's origin, its open end toward -y: one sees the turns of it. band: a rubber one round its middle."""
    if far:
        m.tube([(0, 0, 0), (0, -long, 0)], r, "paper", 6, plain("#aeaa9e", "paper"))
        return
    t = np.linspace(0, 2 * np.pi, n + 1)
    # Not quite round: it was folded before it was rolled, and its last edge lies on top.
    rr = r * (1 + 0.05 * np.cos(2 * t + 0.6)) + 0.0022 * t / (2 * np.pi)
    u0, v0, u1, v1 = where("wares", print_, 2 * np.pi * r, long)
    v = np.vstack([np.stack([rr * np.sin(t), np.full(n + 1, y), rr * np.cos(t)], -1) for y in (0.0, -long)])
    uv = np.vstack([np.stack([u0 + (u1 - u0) * t / (2 * np.pi), np.full(n + 1, w)], -1) for w in (v1, v0)])
    k = n + 1
    m.add(v, [(i, k + i, k + i + 1, i + 1) for i in range(n)], "wares", tint, uv, smooth=True)
    pale, deep = plain("#b5b1a4", "paper"), plain("#5b5850", "paper")
    for y, s in ((0.0, 1), (-long, -1)):
        rings = [1.0, 0.82, 0.62, 0.42, 0.22]
        for j, (a, b) in enumerate(zip(rings, rings[1:] + [0.0])):
            # Each turn of the roll stands a little back from the last, light on its edge and dark behind it.
            q = np.vstack([np.stack([w * rr * np.sin(t), np.full(k, y - s * d), w * rr * np.cos(t)], -1) for w, d in ((a, 0.0025 * j), (b, 0.0025 * j + 0.0035))])
            c = np.vstack([np.tile(pale, (k, 1)), np.tile(deep, (k, 1))])
            m.add(q, [(i, i + 1, k + i + 1, k + i)[::s] for i in range(n)], "paper", c)
    if band:
        y = -long * 0.46
        m.add(np.vstack([np.stack([(rr + 0.0012) * np.sin(t), np.full(k, y + d), (rr + 0.0012) * np.cos(t)], -1) for d in (0.003, -0.003)]), [(i, k + i, k + i + 1, i + 1) for i in range(n)], "rubber", plain("#a5532a", "rubber"), smooth=True)


def mitten(m: Fine, line: Sequence[Vec], size: float, tint: Tint, cuff: Tint, thumb: int = 1, flat: float = 0.42, n: int = 14, far: bool = False, stripe: Tint | None = None) -> None:
    """A knitted mitten along a line from the edge of its cuff to its tip, its width along x: it can hang, lie or be folded over something. thumb: to which side. The line is stretched to 0.235 * size."""
    p = clay.smooth(line, 9 if far else 25) if len(line) > 2 else np.asarray(line[0], float) + np.linspace(0, 1, 9 if far else 25)[:, None] * (np.asarray(line[1], float) - np.asarray(line[0], float))
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    s = np.array((0.0, 0.02, 0.058, 0.066, 0.10, 0.135, 0.17, 0.205, 0.225, 0.235)) / 0.235
    half = np.array((0.039, 0.040, 0.036, 0.037, 0.047, 0.050, 0.049, 0.040, 0.026, 0.008)) * size
    if far:
        s, half = s[[0, 3, 6, 9]], half[[0, 3, 6, 9]]
        n = 5
    else:  # More places where it bends, over its knuckles and round its tip.
        at = np.sort(np.r_[s, np.array((0.083, 0.1175, 0.153, 0.188, 0.216, 0.231)) / 0.235])
        half = np.interp(at, s, half) + np.interp(at, np.array((0.0, 0.2, 0.216, 0.226, 0.231, 0.235)) / 0.235, (0, 0, 0.0025, 0.0, 0.0045, 0)) * size
        s = at
    q = np.stack([np.interp(s * run[-1], run, p[:, k]) for k in range(3)], -1)
    d = np.gradient(q, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    out = np.cross((1.0, 0, 0), d)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    t = np.arange(n + 1) / n * 2 * np.pi
    ring = lambda c, w, h, o: c + w * np.cos(t)[:, None] * np.array((1.0, 0, 0)) + h * np.sin(t)[:, None] * o
    rows = [ring(c, w, w * flat, o) for c, w, o in zip(q, half, out)]
    k = n + 1
    for j in range(len(rows) - 1):
        knit = cuff if s[j + 1] < 0.27 else stripe if stripe and 0.5 < s[j + 1] < 0.64 else tint
        m.add(np.vstack([rows[j], rows[j + 1]]), [(i, k + i, k + i + 1, i + 1) for i in range(n)], "wool", knit, np.stack([np.tile(t * 0.04 * size, 2), np.repeat((s[j], s[j + 1]), k) * 0.235], -1), smooth=True)
    if not far:  # Open where the hand went in.
        deep = ring(q[1] + d[0] * 0.01, half[1] * 0.86, half[1] * 0.86 * flat, out[0])
        m.add(np.vstack([rows[0], deep]), [(i, i + 1, k + i + 1, k + i) for i in range(n)], "wool", tuple(c * 0.55 for c in cuff[:3]) + (0.0,), smooth=True)
        m.add(deep[:-1], [range(n)[::-1]], "wool", (0.06, 0.05, 0.05, 0.0))
    a, b = (int(np.abs(s - w).argmin()) for w in (0.40, 0.70))
    root, tip = q[a] + np.array((thumb * half[a] * 0.72, 0, 0)), q[b] + np.array((thumb * half[b] * 1.55, 0, 0))
    m.tube([root, (root + tip) / 2 + np.array((thumb * 0.008 * size, 0, 0)), tip], np.array((0.017, 0.0165, 0.008)) * size, "wool", 4 if far else 10, tint)


def cushion(m: Fine, half: tuple[float, float], tall: float, mat: str, tint: Tint, dent: tuple[float, float, float] = (0.0, 0.0, 0.4), far: bool = False, n: int = 14, cord: Tint | None = None, seed: int = 0) -> None:
    """A stuffed cushion lying on the frame's floor, somebody has sat on it: fullest between middle and edge, its sides drawn in between the corners, a corded seam all round. half: half its width and depth, to the seam.
    dent: where it gave way (shares of the half sizes) and how much of its fullness went there."""
    if far:
        m.box((-half[0], -half[1], 0), (half[0], half[1], tall * 0.8), mat, tint, "b")
        return
    rng = np.random.default_rng(seed)
    t = np.sin(np.linspace(-1, 1, n + 1) * np.pi / 2)
    u, v = np.meshgrid(t, t)
    ph = rng.uniform(0, 6.28, 3)
    x, y = u * (1 - 0.075 * (1 - v**2) * np.abs(u) ** 3), v * (1 - 0.075 * (1 - u**2) * np.abs(v) ** 3)
    full = np.sqrt(np.clip(1 - u**4, 0, 1) * np.clip(1 - v**4, 0, 1))
    pull = 1 + 0.05 * np.sin(9 * u + ph[0]) * v**4 + 0.05 * np.sin(8 * v + ph[1]) * u**4
    sat = 1 - dent[2] * np.exp(-(((u - dent[0]) / 0.52) ** 2 + ((v - dent[1]) / 0.48) ** 2))
    low = 0.30 * tall * np.clip(np.maximum(np.abs(u), np.abs(v)), 0, 1) ** 6
    k = n + 1
    f = [(j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i) for j in range(n) for i in range(n)]
    at = np.stack([x * half[0], y * half[1]], -1)
    up = np.where(full > 0, low + (tall - 0.30 * tall * np.clip(np.maximum(np.abs(u), np.abs(v)), 0, 1) ** 6) * full**0.9 * pull * sat, low)
    m.add(np.c_[at.reshape(-1, 2), up.ravel()], f, mat, tint, at.reshape(-1, 2), smooth=True)
    rim = [(0, i) for i in range(n)] + [(j, n) for j in range(n)] + [(n, i) for i in range(n, 0, -1)] + [(j, 0) for j in range(n, 0, -1)]
    seam = np.array([(*at[j, i], low[j, i]) for j, i in rim])
    g = len(seam)
    foot = np.vstack([seam, seam * (0.90, 0.90, 0)])
    m.add(foot, [(g + i, g + (i + 1) % g, (i + 1) % g, i) for i in range(g)], mat, tuple(c * 0.75 for c in tint[:3]) + (0.0,), foot[:, :2], smooth=True)
    m.tube(np.vstack([seam, seam[:1]]), 0.0045, "cloth_plain", 3, cord or tuple(c * 0.7 for c in tint[:3]) + (0.0,), caps=False)


__all__ = ["bow", "cushion", "mitten", "ribbon", "rolled", "soft_box"]
