"""The night's snow on a car: one load over roof, bonnet and boot that sags over their edges, slid down the glass, and was brushed off here and there."""

from __future__ import annotations

from collections.abc import Callable

from shape import Array, Field, clay, nearest, np, soft


def load(field: Field, thick: float, keep: Callable[[Array, Array, Array], Array], h: float = 0.019, round_: float = 0.13, sag: float = 0.042, steep: float = 1.25, seed: int = 0, least: float = 0.05,
         torn: float = 0.03, floor: float = 0.5) -> Field:
    """As shape.settled, but its edge hangs over in tongues, up to `sag` out and down, and its back is wind-worn: long low waves, a crust, and lumps where some of it has slid.
    keep(x, z, y): how much of the thickness is left. floor: nothing settles lower than this."""
    lo = field.lo.copy()
    hi = lo + (np.array(field.f.shape) - 1) * field.h
    x, z = np.arange(lo[0] - 4 * h, hi[0] + 4 * h, h), np.arange(lo[2] - 4 * h, hi[2] + 4 * h, h)
    ix, iz = (np.clip(np.round((v - lo[a]) / field.h).astype(int), 0, field.f.shape[a] - 1) for v, a in ((x, 0), (z, 2)))
    col = field.f[ix][:, :, iz].transpose(0, 2, 1)
    solid = col < 0
    any_ = solid.any(2)
    top = col.shape[2] - 1 - solid[..., ::-1].argmax(2)
    up = np.minimum(top + 1, col.shape[2] - 1)
    a, b = np.take_along_axis(col, top[..., None], 2)[..., 0], np.take_along_axis(col, up[..., None], 2)[..., 0]
    height = np.where(any_, lo[1] + (top + np.clip(a / np.minimum(a - b, -1e-6), 0, 1)) * field.h, 0.0)
    _, r, c = nearest(any_)
    height = height[r, c]
    slope = np.hypot(*np.gradient(soft(height, 1), h))
    gx, gz = np.meshgrid(x, z, indexing="ij")
    much = np.clip(keep(gx, gz, height), 0, 1.3)
    on = any_ & (slope < steep) & (much > 0.04) & (height > floor)
    away, _, _ = nearest(~on)
    core = away * h > least / 2
    far, _, _ = nearest(core)
    on &= far * h < least / 2 + h
    out, r, c = nearest(on)
    deep_in, _, _ = nearest(~on)
    height = np.where(on, height, height[r, c])
    much = np.where(on, much, much[r, c])
    rng = np.random.default_rng(seed)
    noise = lambda cells: clay.noise((len(x), len(z), 1), cells, h, rng)[..., 0]
    tongue = np.clip(0.45 + 0.55 * noise(0.42) + 0.25 * noise(0.15), 0, 1)
    # Over the edge of a panel it hangs; where it ends on open glass it breaks off.
    edge = soft(np.clip(much, 0, 1), 3)
    lip = 0.010 + sag * tongue * edge
    e = np.where(on, deep_in - 0.5, 0.5 - out) * h + lip - torn * np.clip(noise(0.3) + 0.6 * noise(0.1) + 0.1, 0, 1.3) * (1 - 0.6 * edge)
    much = soft(much, 2)
    waves = 0.10 * noise(0.7) + 0.055 * noise(0.24) + 0.022 * noise(0.085)
    full = thick * much * (1 + waves)
    rim = np.maximum(round_ * np.clip(much, 0.3, 1) * (0.8 + 0.35 * tongue), 1e-3)
    t = np.clip(e / rim, 0, 1)
    deep = full * (1 - (1 - t) ** 2.3) ** 0.55
    # What hangs over has sunk.
    drop = np.where(on, 0.0, (out * h) ** 1.25 * 3.2)
    base = height - drop
    y0, y1 = max(base[on].min(), floor) - 0.03 - 3 * h, (height + deep)[on].max() + 4 * h
    y = np.arange(y0, y1, h)
    q = y[None, :, None]
    f = np.maximum(q - (base + deep)[:, None], (base - 0.016)[:, None] - q)
    f = np.maximum(f, np.where(e < 0, -e, -e * 0.8)[:, None])
    f = clay.blur(np.clip(f, -6 * h, 6 * h).astype(np.float32), 2)
    return Field(f, np.array([x[0], y[0], z[0]]), h)
