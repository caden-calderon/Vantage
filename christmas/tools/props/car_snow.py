"""The night's snow on a car: one load over roof, bonnet and boot that sags over their edges, slid down the glass, and was brushed off here and there."""

from __future__ import annotations

from collections.abc import Callable

from shape import Array, Field, clay, nearest, np, soft


def load(field: Field, thick: float, keep: Callable[[Array, Array, Array], Array], h: float = 0.017, sag: float = 0.022, steep: float = 1.25, seed: int = 0, least: float = 0.11, torn: float = 0.075,
         floor: float = 0.5) -> Field:
    """As shape.settled, for sheet metal. Loose snow holds a steep, crumbling edge where a panel falls away: full to within a hand of it, broken off here and there down to the paint, hanging over a
    little elsewhere; its back is long low waves. keep(x, z, y): how much of the thickness is left. floor: nothing settles lower than this."""
    lo = field.lo.copy()
    hi = lo + (np.array(field.f.shape) - 1) * field.h
    x, z = np.arange(lo[0] - 3 * h, hi[0] + 3 * h, h), np.arange(lo[2] - 3 * h, hi[2] + 3 * h, h)
    # The uppermost metal over each spot, read between the cells of the grid.
    col = field.f
    solid = col < 0
    any_ = solid.any(1)
    top = col.shape[1] - 1 - solid[:, ::-1].argmax(1)
    up = np.minimum(top + 1, col.shape[1] - 1)
    a, b = (np.take_along_axis(col, k[:, None], 1)[:, 0] for k in (top, up))
    high = np.where(any_, lo[1] + (top + np.clip(a / np.minimum(a - b, -1e-6), 0, 1)) * field.h, 0.0)
    ix, iz = (np.clip(np.round((v - lo[k]) / field.h).astype(int), 0, field.f.shape[k] - 1) for v, k in ((x, 0), (z, 2)))
    any_, height = any_[np.ix_(ix, iz)], high[np.ix_(ix, iz)]
    _, r, c = nearest(any_)
    height = height[r, c]
    slope = np.hypot(*np.gradient(soft(height, 2), h))
    gx, gz = np.meshgrid(x, z, indexing="ij")
    much = np.clip(keep(gx, gz, height), 0, 1.3)
    rng = np.random.default_rng(seed)
    noise = lambda cells: clay.noise((len(x), len(z), 1), cells, h, rng)[..., 0]
    big, small, fine = noise(0.36), noise(0.17), noise(0.055)
    # Along its edges pieces have broken off.
    on = any_ & (slope < steep) & (much > 0.05) & (height > floor)
    away, _, _ = nearest(~on)
    on &= away * h > torn * np.clip(1.5 * big + 0.45 * small - 0.25, 0, 1.6)
    on = soft(on.astype(float), 4) > 0.5  # No steps from the grid.
    away, _, _ = nearest(~on)
    core = away * h > least / 2
    far, _, _ = nearest(core)
    on &= far * h < least / 2 + h
    out, r, c = nearest(on)
    deep_in, _, _ = nearest(~on)
    height = soft(np.where(on, height, height[r, c]), 1)
    much = soft(np.where(on, much, much[r, c]), 2)
    lip = 0.004 + sag * np.clip(0.4 + 0.9 * big + 0.3 * small, 0, 1) * np.clip(much, 0, 1)
    e = np.where(on, deep_in - 0.5, 0.5 - out) * h + lip + 0.006 * fine
    full = thick * much * (1 + 0.09 * noise(0.62) + 0.05 * noise(0.21) + 0.018 * fine)
    # Round at its shoulder, upright below it: as wide as it is deep, no more.
    rim = np.maximum(full * (0.62 + 0.30 * np.clip(big, -1, 1)), 0.012)
    t = np.clip(e / rim, 0, 1)
    deep = full * (1 - (1 - t) ** 2.4) ** 0.62
    base = height - np.where(on, 0.0, (out * h) ** 1.25 * 2.4)
    y0, y1 = max(base[on].min(), floor) - 0.03 - 3 * h, (height + deep)[on].max() + 4 * h
    y = np.arange(y0, y1, h)
    q = y[None, :, None]
    f = np.maximum(q - (base + deep)[:, None], (base - 0.016)[:, None] - q)
    f = np.maximum(f, np.where(e < 0, -e, -e * 0.8)[:, None])
    f = clay.blur(np.clip(f, -6 * h, 6 * h).astype(np.float32), 1)
    return Field(f, np.array([x[0], y[0], z[0]]), h)
