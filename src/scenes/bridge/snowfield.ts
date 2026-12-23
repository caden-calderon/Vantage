import { DataTexture, LinearFilter, LinearMipmapLinearFilter, RepeatWrapping } from 'three/webgpu';
import { seeded } from '../../core/random';

const N = 512;

/** Average over a box, wrapping round, three times over: close to a Gaussian, and the same in every direction. */
function blur(src: Float32Array, rx: number, ry: number): Float32Array {
  let a = src.slice(), b = new Float32Array(N * N);
  const sums = new Float64Array(N), wrap = N - 1, kx = 1 / (2 * rx + 1), ky = 1 / (2 * ry + 1);
  for (let round = 0; round < 3; round++) {
    for (let row = 0; row < N * N; row += N) {
      let sum = 0;
      for (let i = -rx; i <= rx; i++) sum += a[row + (i & wrap)];
      for (let i = 0; i < N; i++) { b[row + i] = sum * kx; sum += a[row + ((i + rx + 1) & wrap)] - a[row + ((i - rx) & wrap)]; }
    }
    // Down the columns, but a row at a time: far kinder to the cache.
    sums.fill(0);
    for (let j = -ry; j <= ry; j++) for (let i = 0, o = (j & wrap) * N; i < N; i++) sums[i] += b[o + i];
    for (let j = 0; j < N; j++) {
      const o = j * N, next = ((j + ry + 1) & wrap) * N, last = ((j - ry) & wrap) * N;
      for (let i = 0; i < N; i++) { a[o + i] = sums[i] * ky; sums[i] += b[next + i] - b[last + i]; }
    }
  }
  return a;
}

/** Bumps of about one size: what is left between two blurs, with an even spread of one. */
function bumps(fine: Float32Array, coarse: Float32Array): Float32Array {
  const out = new Float32Array(N * N);
  let sum = 0;
  for (let i = 0; i < out.length; i++) { const v = (out[i] = fine[i] - coarse[i]); sum += v * v; }
  const k = 1 / Math.sqrt(sum / out.length);
  for (let i = 0; i < out.length; i++) out[i] *= k;
  return out;
}

/** Red and green: slope, 0.5 is level, 1 is 45 degrees. Blue: height. Alpha: a slow blotchiness. `texel` in metres. */
function relief(h: Float32Array, blotch: Float32Array, texel: number, tall: number): DataTexture {
  const data = new Uint8Array(N * N * 4), byte = (v: number) => Math.max(0, Math.min(255, Math.round(v * 255)));
  for (let j = 0, k = 0; j < N; j++) for (let i = 0; i < N; i++, k++) {
    const l = h[j * N + ((i + N - 1) % N)], r = h[j * N + ((i + 1) % N)], b = h[((j + N - 1) % N) * N + i], f = h[((j + 1) % N) * N + i];
    data[k * 4] = byte(0.5 + (r - l) / (4 * texel)); data[k * 4 + 1] = byte(0.5 + (f - b) / (4 * texel));
    data[k * 4 + 2] = byte(0.5 + h[k] / tall); data[k * 4 + 3] = byte(0.5 + blotch[k] * 0.18);
  }
  const t = new DataTexture(data, N, N);
  t.wrapS = t.wrapT = RepeatWrapping;
  t.magFilter = LinearFilter; t.minFilter = LinearMipmapLinearFilter;
  t.generateMipmaps = true; t.anisotropy = 8;
  t.needsUpdate = true;
  return t;
}

/** Metres one tile of each texture covers, and the height its blue channel spans. */
export const GRAIN = 0.6, LUMPS = 4, GRAIN_TALL = 0.008, LUMPS_TALL = 0.04;

/** Undisturbed snow at two scales: grains and crumbs of millimetres, and the lumps and wind ripples of a night's fall. */
export function snowfield(): { grain: DataTexture; lumps: DataTexture } {
  const rand = seeded(55), white = Float32Array.from({ length: N * N }, () => rand() - 0.5);
  const mix = (out: Float32Array, h: Float32Array, k: number) => { for (let i = 0; i < out.length; i++) out[i] += h[i] * k; };

  // Bumps from about 2 to 60 texels across, each scale twice the last. Both textures are built from the same ones.
  const soft = [1, 3, 7, 15, 31, 63].map((r) => blur(white, r, r)), size = soft.slice(1).map((c, i) => bumps(soft[i], c));
  // The same slow pattern moved along, so blotches do not sit on the lumps they came from.
  const slow = size[4].map((_, i) => size[4][(i + 131 * N + 77) & (N * N - 1)]);

  const fine = new Float32Array(N * N), t = GRAIN / N;
  [0.0005, 0.0004, 0.0003, 0.0003].forEach((k, i) => mix(fine, size[i], k));
  // Crumbs: little balls of snow lying about.
  for (let c = 0; c < 420; c++) {
    const r = 1.3 + 5 * rand() ** 4, x = rand() * N, y = rand() * N;
    for (let j = -7; j <= 7; j++) for (let i = -7; i <= 7; i++) {
      const u = Math.floor(x) + i, v = Math.floor(y) + j, q = 1 - ((u + 0.5 - x) ** 2 + (v + 0.5 - y) ** 2) / (r * r);
      if (q > 0) fine[((v + N) % N) * N + ((u + N) % N)] += Math.sqrt(q) * r * t;
    }
  }
  const broad = new Float32Array(N * N);
  [0.0001, 0.0003, 0.0008, 0.0022, 0.0065].forEach((k, i) => mix(broad, size[i], k));
  // Wind ripples: long across the wind, in some places only.
  const ripple = bumps(blur(white, 16, 4), blur(white, 33, 9));
  for (let i = 0; i < ripple.length; i++) broad[i] += ripple[i] * 0.0022 * Math.max(0, Math.min(1, 0.5 + slow[i] * 0.6));
  return { grain: relief(fine, slow, t, GRAIN_TALL), lumps: relief(broad, slow, LUMPS / N, LUMPS_TALL) };
}
