import { DataTexture, LinearFilter, LinearMipmapLinearFilter } from 'three/webgpu';
import { noise2, seeded } from '../core/random';

/** Which picture on the sheet is what: 0 is the walker's own boot, 1 a stretch of tyre, 2 to 4 other people's boots, 5 clods of broken snow. */
export const CELLS = { tyre: 1, clods: 5, scuff: 6, patch: 7 };

const W = 128, H = 256;
/** Metres across and along one picture. */
const ACROSS = 0.22, ALONG = 0.42;

interface Boot { heel: number; waist: number; ball: number; toe: number; length: number; arch: number; toes?: number[][]; tread(x: number, y: number): number }

const wave = (t: number) => 0.5 + 0.5 * Math.cos(t * Math.PI * 2);
const step = (a: number, b: number, x: number) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

/** Deep blocks round the edge, chevrons down the middle. */
const lugs = (x: number, y: number) => {
  const edge = step(0.024, 0.03, Math.abs(x)), chevron = wave((y + Math.abs(x) * 0.6) / 0.021), block = wave(y / 0.017);
  return step(0.55, 0.8, edge * block + (1 - edge) * chevron);
};
const BOOTS: Boot[] = [
  { heel: 0.037, waist: 0.032, ball: 0.05, toe: 0.04, length: 0.295, arch: 0.35, tread: lugs },
  // Toes: how far inward, how far ahead, how big.
  { heel: 0.027, waist: 0.019, ball: 0.038, toe: 0.036, length: 0.225, arch: 0.5, tread: () => 0,
    toes: [[-0.025, 0.121, 0.0135], [-0.004, 0.129, 0.0092], [0.0125, 0.124, 0.0085], [0.0255, 0.113, 0.008], [0.036, 0.099, 0.0075]] },
  { heel: 0.035, waist: 0.031, ball: 0.047, toe: 0.036, length: 0.285, arch: 0.75, tread: (x, y) => step(0.5, 0.85, wave((y + 0.004 * Math.sin(x * 260)) / 0.016)) },
  { heel: 0.034, waist: 0.036, ball: 0.048, toe: 0.039, length: 0.28, arch: 0.1, tread: (x, y) => 0.7 * step(0.55, 0.9, wave((y + 0.005 * Math.abs(((x * 90) % 2 + 2) % 2 - 1)) / 0.012)) },
  { heel: 0.034, waist: 0.027, ball: 0.045, toe: 0.03, length: 0.295, arch: 1, tread: () => 0.08 },
  { heel: 0.03, waist: 0.027, ball: 0.042, toe: 0.031, length: 0.255, arch: 0.9, tread: (x, y) => step(0.6, 0.9, wave(x / 0.014) * wave(y / 0.014)) },
];

/** The sole as four discs from heel to toe: middle across, middle along, radius. */
function discs(b: Boot): Float64Array {
  const half = b.length / 2;
  // On bare feet the ball is the front, wide and square, and the toes stand before it.
  if (b.toes) return Float64Array.of(0, -half + b.heel, b.heel, 0.012, -half * 0.12, b.waist, 0.004, half * 0.5, b.ball, -0.006, half * 0.62, b.toe);
  return Float64Array.of(0, -half + b.heel, b.heel, 0.004, -half * 0.18, b.waist, -0.004, half * 0.36, b.ball, -0.007, half - b.toe, b.toe);
}

/** Distance to the outline of a sole, negative inside: the discs joined up. */
function outline(d: Float64Array, x: number, y: number, toes?: number[][]): number {
  let near = 1;
  for (let i = 0; i < 9; i += 3) {
    const px = x - d[i], py = y - d[i + 1], ex = d[i + 3] - d[i], ey = d[i + 4] - d[i + 1];
    const t = Math.max(0, Math.min(1, (px * ex + py * ey) / (ex * ex + ey * ey))), qx = px - ex * t, qy = py - ey * t;
    near = Math.min(near, Math.sqrt(qx * qx + qy * qy) - d[i + 2] - (d[i + 5] - d[i + 2]) * t * t * (3 - 2 * t));
  }
  if (toes) for (const [a, b, r] of toes) near = Math.min(near, Math.hypot(x - a, y - b) - r);
  return near;
}

/**
 * Pictures of what feet do to snow, 1.7 mm a texel. Red: how far the floor stands up toward the surface (tread, arch).
 * Green: how much of the old surface is pressed away. Blue: snow pushed up and thrown about. Alpha: how grey and dense.
 */
export function bootSheet(): DataTexture {
  const data = new Uint8ClampedArray(W * 4 * H * 2 * 4), rand = seeded(301);
  const floor = new Float32Array(W * H), cover = new Float32Array(W * H), up = new Float32Array(W * H), grey = new Float32Array(W * H);
  // Two sheets of unevenness at three scales, each used four ways round, so no two pictures crumble alike.
  const rough = [0, 1].map((s) => [75, 210, 26].map((scale) => {
    const out = new Float32Array(W * H);
    for (let j = 0, k = 0; j < H; j++) for (let i = 0; i < W; i++, k++) out[k] = noise2((i / W) * ACROSS * scale + s * 91.3, (j / H) * ALONG * scale) - 0.5;
    return out;
  }));
  for (let cell = 0; cell < 8; cell++) {
    const seed = cell * 37.7, b = cell === CELLS.tyre || cell === CELLS.clods ? undefined : BOOTS[cell], sole = b ? discs(b) : new Float64Array(12), [some, small, large] = rough[cell & 1];
    for (let j = 0, k = 0; j < H; j++) for (let i = 0; i < W; i++, k++) {
      const x = ((i + 0.5) / W - 0.5) * ACROSS, y = ((j + 0.5) / H - 0.5) * ALONG;
      floor[k] = cover[k] = up[k] = grey[k] = 0;
      const clean = b ? outline(sole, x, y, b.toes) : 0;
      if (clean > 0.05) continue;
      const o = (cell & 4 ? H - 1 - j : j) * W + (cell & 2 ? W - 1 - i : i), n1 = some[o], n2 = small[o], broad = large[o];
      // Nothing may reach the picture's border.
      const inside = step(0, 0.02, 0.11 - Math.abs(x)) * step(0, 0.025, 0.21 - Math.abs(y));
      if (b) {
        const d = clean + n1 * 0.0045 + n2 * 0.0035, half = b.length / 2;
        // The boot scrapes forward out of its own hole.
        const past = y - half + 0.02, scrape = past > 0 ? step(0.62, 0.2, past / 0.075) * step(0.03, 0.012, Math.abs(x + 0.006) + n1 * 0.02) * (0.35 + 0.4 * n2) : 0;
        const deep = step(0.004, -0.0065, d);
        const raised = b.arch * step(0.03, 0.012, Math.abs(y + half * 0.24)) * 0.85;
        cover[k] = Math.max(deep, scrape) * inside;
        floor[k] = deep > 0.02 ? Math.min(1, Math.max(raised, 0.62 * b.tread(x, y) * step(0.002, -0.008, d)) + (n2 * 0.4 + n1 * 0.35 + broad * 0.3) * 0.5) : 0.7;
        up[k] = (Math.exp(-(((d - 0.012) / 0.0105) ** 2)) * Math.max(0, 0.3 + 1.7 * broad + 1.3 * n1 + 0.6 * n2) + Math.max(0, n2 - 0.1) * step(0.04, 0.008, d) * step(-0.002, 0.006, d)) * inside;
        grey[k] = Math.max(deep * (1 - 0.6 * floor[k]) * (1 + 0.5 * n1), scrape * 0.5);
      } else if (cell === CELLS.tyre) {
        // Each stretch lies half over the one before and fades out toward both ends, so no seam shows. Blocks in the middle, a ridge pushed up here and there on either side.
        const u = Math.abs(x) / 0.085, run = step(1, 0.35, Math.abs(y) / 0.205), edge = step(1.12, 0.84, u + n1 * 0.3 + broad * 0.25) * run, block = step(0.35, 0.75, wave((y + Math.abs(x) * 0.5) / 0.035)) * step(0.1, 0.3, Math.abs(Math.sin(x * 74)));
        cover[k] = edge * (0.8 + 0.25 * broad);
        floor[k] = Math.max(0, 0.45 * block + (n1 + n2) * 0.35);
        up[k] = Math.max(0, 0.1 + 2.2 * broad + 1.4 * n1) * Math.exp(-(((u - 1.15) / 0.12) ** 2)) * 0.45 * run;
        grey[k] = edge * (0.75 - 0.3 * block + 0.3 * n1);
      } else if (cell === CELLS.clods) {
        // Broken crusts, flat-topped and jagged, sinking into powder toward the heap's edge.
        const heap = step(1, 0.25, Math.hypot(x / 0.1, y / 0.19) + broad * 0.7), crust = broad * 1.5 + n1 * 0.9;
        up[k] = inside * heap * Math.max(0, 0.55 * step(0.02, 0.16, crust) * (0.75 + 0.8 * broad) + 0.3 * step(0.05, 0.2, n1 - broad * 0.5) + 0.25 * (broad + 0.5) + n2 * 0.12);
      } else if (cell === CELLS.scuff) {
        const lane = noise2(x * 130 + seed, y * 9) - 0.5, wide = step(1, 0.35, Math.hypot(x / 0.055, y / 0.15) + n1 * 0.6 + lane * 0.7);
        cover[k] = wide * (0.55 + lane) * inside;
        floor[k] = 0.5 + lane;
        up[k] = Math.max(0, n2 + n1) * step(1.6, 0.8, Math.hypot(x / 0.055, y / 0.15)) * step(-0.05, 0.1, y) * 0.9 * inside;
        grey[k] = wide * 0.5;
      } else {
        const soft = step(1, 0.3, Math.hypot(x / 0.1, y / 0.195) + broad * 0.9);
        cover[k] = soft * (0.5 + 0.7 * n1 + 0.6 * broad) * inside;
        floor[k] = 0.5 + n1 + n2 * 0.5;
        up[k] = Math.max(0, n1 + n2 * 0.6 - 0.12) * soft * 0.5;
        grey[k] = 0.35 + 0.3 * n1;
      }
    }
    // Crumbs, most of them just outside the edge and ahead of the toe.
    for (let c = 0; c < (b ? 46 : cell === CELLS.tyre ? 0 : cell === CELLS.clods ? 9 : cell === CELLS.scuff ? 40 : 14); c++) {
      let x = 0, y = 0;
      for (let tries = 0; tries < 12; tries++) {
        x = (rand() - 0.5) * 0.19; y = (rand() - 0.42) * 0.36;
        const d = b ? outline(sole, x, y, b.toes) : 0.01;
        if (d > 0.004 && d < 0.012 + 0.03 * rand() + (y > 0.1 ? 0.03 : 0)) break;
      }
      const r = cell === CELLS.clods ? 0.003 + 0.009 * rand() ** 2 : 0.0028 + 0.0075 * rand() ** 2.2, ci = (x / ACROSS + 0.5) * W, cj = (y / ALONG + 0.5) * H, rt = (r / ACROSS) * W;
      for (let j = Math.max(2, Math.floor(cj - rt)); j <= Math.min(H - 3, cj + rt); j++) for (let i = Math.max(2, Math.floor(ci - rt)); i <= Math.min(W - 3, ci + rt); i++) {
        const q = 1 - ((i - ci) ** 2 + (j - cj) ** 2) / (rt * rt);
        if (q > 0) up[j * W + i] = Math.max(up[j * W + i], Math.min(1, (Math.sqrt(q) * r * 1.5) / (cell === CELLS.clods ? 0.045 : 0.016)));
      }
    }
    for (let j = 0, k = 0; j < H; j++) for (let i = 0; i < W; i++, k++) {
      const o = (((cell >> 2) * H + j) * W * 4 + (cell & 3) * W + i) * 4;
      // The array clamps and rounds.
      data[o] = floor[k] * 255; data[o + 1] = cover[k] * 255; data[o + 2] = up[k] * 255; data[o + 3] = grey[k] * 255;
    }
  }
  const sheet = new DataTexture(new Uint8Array(data.buffer), W * 4, H * 2);
  sheet.magFilter = LinearFilter;
  sheet.minFilter = LinearMipmapLinearFilter;
  sheet.generateMipmaps = true;
  // The far map squeezes a print hard along the bridge and hardly at all across it.
  sheet.anisotropy = 16;
  sheet.needsUpdate = true;
  return sheet;
}
