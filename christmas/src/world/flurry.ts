import {
  ClampToEdgeWrapping, Data3DTexture, DataTexture, LinearFilter, LinearMipmapLinearFilter, RedFormat, RGFormat, RepeatWrapping, type Texture, UnsignedByteType,
} from 'three/webgpu';
import { seeded } from '../core/random';

/** Metres covered by the far-snow tile: goes into the world's tile a whole number of times. */
export const TILE = 8;
const TILE_PX = 1024;

function finish<T extends Texture>(t: T): T {
  t.type = UnsignedByteType;
  t.magFilter = LinearFilter;
  t.minFilter = LinearMipmapLinearFilter;
  t.generateMipmaps = true;
  t.unpackAlignment = 1;
  t.needsUpdate = true;
  return t;
}

/** Sixteen snowflake aggregates, 4 by 4: loose clusters of small crystals, none of them round. */
export function clumps(): DataTexture {
  const cell = 64, n = cell * 4, out = new Uint8Array(n * n), rand = seeded(11);
  for (let c = 0; c < 16; c++) {
    const v = new Float32Array(cell * cell), parts = 5 + Math.floor(rand() * 9), at: [number, number][] = [[0, 0]];
    for (let i = 0; i < parts; i++) {
      const from = at[Math.floor(rand() * at.length)], turn = rand() * 6.2832, step = 3 + rand() * 6;
      const x = from[0] + Math.cos(turn) * step, y = from[1] + Math.sin(turn) * step * 0.8;
      if (Math.hypot(x, y) > 19) continue;
      at.push([x, y]);
    }
    for (const [x, y] of at) {
      const size = 3.5 + rand() * 5, spin = rand() * 3.1416, arms = rand() < 0.6 ? 3 : 1, weight = 0.45 + rand() * 0.5;
      for (let py = 0; py < cell; py++) for (let px = 0; px < cell; px++) {
        const dx = px - 31.5 - x, dy = py - 31.5 - y, r = Math.hypot(dx, dy);
        if (r > size * 2) continue;
        // A crystal: a soft core with needles through it.
        let a = 0.55 * Math.exp((-r * r) / (size * size * 0.22));
        for (let k = 0; k < arms; k++) {
          const t = spin + (k * Math.PI) / 3, across = -dx * Math.sin(t) + dy * Math.cos(t), along = dx * Math.cos(t) + dy * Math.sin(t);
          a = Math.max(a, Math.exp(-across * across * 0.55 - (along * along) / (size * size * 0.6)));
        }
        v[py * cell + px] = 1 - (1 - v[py * cell + px]) * (1 - a * weight);
      }
    }
    const ox = (c % 4) * cell, oy = (c >> 2) * cell;
    for (let y = 0; y < cell; y++) for (let x = 0; x < cell; x++) {
      const rim = Math.min(x, y, cell - 1 - x, cell - 1 - y);
      out[(oy + y) * n + ox + x] = 255 * v[y * cell + x] * Math.min(1, rim / 5);
    }
  }
  const t = finish(new DataTexture(out, n, n, RedFormat));
  t.wrapS = t.wrapT = ClampToEdgeWrapping;
  return t;
}

/** Far snow, seen as sheets: short soft streaks along the way it falls. Red for sheets across the bridge, green for sheets along it. */
export function veilTile(fallAcross: number, fallAlong: number, count = 7000): DataTexture {
  const n = TILE_PX, out = new Uint8Array(n * n * 2), rand = seeded(23);
  const lean = [Math.atan(fallAcross), Math.atan(fallAlong)];
  for (let ch = 0; ch < 2; ch++) for (let i = 0; i < count; i++) {
    const x = rand() * n, y = rand() * n, turn = lean[ch] + (rand() - 0.5) * 0.7;
    // Mostly faint, a few bright: the spread is what makes it read as depth.
    const bright = 0.14 + 0.86 * rand() ** 4, wide = 0.5 + 0.35 * rand(), long = wide * (1.3 + 1.6 * rand());
    const sx = Math.sin(turn), sy = Math.cos(turn), reach = Math.ceil(long * 2.4);
    for (let v = -reach; v <= reach; v++) for (let u = -reach; u <= reach; u++) {
      const dx = Math.floor(x) + u - x, dy = Math.floor(y) + v - y, a = dx * sx + dy * sy, b = dx * sy - dy * sx;
      const p = (((Math.floor(y) + v + n) % n) * n + ((Math.floor(x) + u + n) % n)) * 2 + ch;
      out[p] = Math.min(255, out[p] + 255 * bright * Math.exp((-a * a) / (2 * long * long) - (b * b) / (2 * wide * wide)));
    }
  }
  const t = finish(new DataTexture(out, n, n, RGFormat));
  t.wrapS = t.wrapT = RepeatWrapping;
  return t;
}

/** Cloudy noise that repeats in every direction, averaging about one half. */
export function cloud(): Data3DTexture {
  const n = 64, sum = new Float32Array(n ** 3), rand = seeded(37);
  for (const [cells, weight] of [[4, 1], [8, 0.55], [16, 0.3], [32, 0.16]]) {
    const grid = Float32Array.from({ length: cells ** 3 }, rand), step = cells / n, mix = (a: number, b: number, t: number) => a + (b - a) * t;
    // Every axis meets the grid the same way, so where each texel falls in it is worked out once.
    const at = Int32Array.from({ length: n }, (_, i) => Math.floor(i * step)), next = at.map((k) => (k + 1) % cells);
    const ease = Float64Array.from({ length: n }, (_, i) => { const t = i * step - at[i]; return t * t * (3 - 2 * t); });
    for (let z = 0, i = 0; z < n; z++) for (let y = 0; y < n; y++) {
      const z0 = at[z] * cells, z1 = next[z] * cells, a = (z0 + at[y]) * cells, b = (z0 + next[y]) * cells, c = (z1 + at[y]) * cells, d = (z1 + next[y]) * cells;
      for (let x = 0; x < n; x++, i++) {
        const p = at[x], q = next[x], u = ease[x], v = ease[y];
        sum[i] += weight * mix(mix(mix(grid[a + p], grid[a + q], u), mix(grid[b + p], grid[b + q], u), v), mix(mix(grid[c + p], grid[c + q], u), mix(grid[d + p], grid[d + q], u), v), ease[z]);
      }
    }
  }
  const sorted = Float32Array.from(sum).sort(), lo = sorted[Math.floor(sum.length * 0.02)], hi = sorted[Math.floor(sum.length * 0.98)];
  const out = Uint8Array.from(sum, (v) => 255 * Math.max(0, Math.min(1, (v - lo) / (hi - lo))));
  const t = new Data3DTexture(out, n, n, n);
  t.format = RedFormat;
  finish(t);
  t.minFilter = LinearFilter;
  t.generateMipmaps = false;
  t.wrapS = t.wrapT = t.wrapR = RepeatWrapping;
  return t;
}
