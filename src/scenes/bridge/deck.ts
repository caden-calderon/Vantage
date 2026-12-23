import { BufferAttribute, BufferGeometry, DoubleSide, Mesh, type Node, NodeMaterial } from 'three/webgpu';
import { cameraPosition, normalWorld, positionWorld, sampler, screenCoordinate, texture, varying, vec4 } from 'three/tsl';
import { shader } from '../../core/shader';
import { LOWEST, NEAR_LENGTH, type PrintMaps, RANGE } from './footprints';
import { HALF_WIDTH, RISE, SWELL, WRAP, deckHeight } from './layout';
import { deckLight } from './light';
import { moodAt, tint } from './moods';
import { GRAIN, LUMPS, LUMPS_TALL, snowfield } from './snowfield';
import { type Shade, stormShade } from './shade';
import { awake } from './strange';
import { stormLight } from './storm';
import type { View } from './view';

const f = (n: number) => n.toFixed(6);
/** Untrodden snow lies deeper toward the foot of the railing, by this many metres over this width. */
const BANK = 0.035, BANK_WIDTH = 0.5;
const bank = (x: number) => { const t = Math.max(0, Math.min(1, (Math.abs(x) - (HALF_WIDTH - 0.06 - BANK_WIDTH)) / BANK_WIDTH)); return BANK * t * t; };

/**
 * A tile of texture turned by an angle. Nudged so that a whole number of tiles fits WRAP along z, in both directions,
 * and moving the walker back never shows. Returns the rows of the matrix from metres to tiles.
 */
function turned(tile: number, angle: number): string {
  const whole = (n: number) => Math.round(n * WRAP) / WRAP, c = Math.cos(angle) / tile, s = Math.sin(angle) / tile;
  return `mat2x2f(${f(c)}, ${f(s)}, ${whole(-s).toFixed(8)}, ${whole(c).toFixed(8)})`;
}

/** Height and greyness of the trodden snow at a spot: the sharp map near the walker, the far one beyond it. */
const printAt = shader(`
fn printAt(q: vec2f, lod: f32, far: f32, sharp: texture_2d<f32>, smp: sampler, wide: texture_2d<f32>) -> vec2f {
  let x = q.x / ${f(HALF_WIDTH * 2)} + 0.5;
  var s = vec2f(0.0);
  if (far < 1.0) { s += (1.0 - far) * textureSampleLevel(sharp, smp, vec2f(x, q.y / ${f(NEAR_LENGTH)}), lod).rg; }
  if (far > 0.0) { s += far * textureSampleLevel(wide, smp, vec2f(x, q.y / ${f(SWELL)}), max(0.0, lod - 1.6)).rg; }
  return vec2f(s.x * ${RANGE} - ${LOWEST}, s.y);
}`);

const glint = shader(`
fn glint(q: vec2f, v: vec3f, px: f32) -> f32 {
  let size = ${f(WRAP / 131072)};
  let g = q / size;
  let i = vec2i(floor(g));
  var h = u32(i.x + 4096) * 374761393u + u32(i.y & 131071) * 668265263u;
  h = (h ^ (h >> 13u)) * 1274126177u; h = h ^ (h >> 16u);
  let r = vec4f(vec4u(h, h >> 8u, h >> 16u, h >> 24u) & vec4u(255u)) / 255.0;
  // A flat of ice tilted some way, seen when it throws one bright side or the other at the eye.
  let n = normalize(vec3f(r.x - 0.5, 0.62, r.y - 0.5));
  let m = reflect(v, n);
  let c = max(dot(m, vec3f(0.86, 0.45, 0.24)), dot(m, vec3f(-0.86, 0.45, -0.24)));
  let away = length(fract(g) - 0.25 - 0.5 * r.zw) * size;
  let dot_ = 1.0 - smoothstep(0.0007, 0.0007 + px, away);
  return smoothstep(0.985, 0.998, c) * dot_ * min(1.0, 0.0016 / px) * step(0.93, r.w);
}`);

/** The snow underfoot: relief from the print maps, lit from the sides by the glowing air. */
export class Deck {
  readonly mesh: Mesh;
  private owned: { dispose(): void }[] = [];

  constructor(v: View, prints: PrintMaps, shade: Shade, wake: Node<'vec3'>) {
    const { moods, power, ambient } = v;
    // Three swells long, moved along a swell at a time; finer across where the snow banks up.
    const across = [...Array.from({ length: 17 }, (_, i) => (i / 16) * 2.7), 2.8, 2.88, 2.96, 3.04, 3.1, 3.16, 3.22, HALF_WIDTH + 0.02];
    const xs = [...across.slice(1).reverse().map((x) => -x), ...across], NX = xs.length - 1, NZ = 900;
    const pos = new Float32Array((NX + 1) * (NZ + 1) * 3), up = new Float32Array(pos.length), idx: number[] = [];
    for (let j = 0, k = 0; j <= NZ; j++) for (let i = 0; i <= NX; i++, k += 3) {
      const z = (j / NZ - 0.5) * SWELL * 3;
      pos[k] = xs[i]; pos[k + 1] = deckHeight(z) + bank(xs[i]); pos[k + 2] = z;
      up[k + 1] = 1;
      if (i < NX && j < NZ) { const a = j * (NX + 1) + i; idx.push(a, a + NX + 1, a + 1, a + 1, a + NX + 1, a + NX + 2); }
    }
    const deck = new BufferGeometry();
    deck.setAttribute('position', new BufferAttribute(pos, 3));
    deck.setAttribute('normal', new BufferAttribute(up, 3));
    deck.setIndex(idx);

    const { grain, lumps } = snowfield();
    const sharp = texture(prints.near), wide = texture(prints.far), fine = texture(grain), broad = texture(lumps);
    const color = shader<'vec3'>(`
fn snowDeck(p: vec3f, eye: vec3f, sharp: texture_2d<f32>, smp: sampler, wide: texture_2d<f32>, fine: texture_2d<f32>, broad: texture_2d<f32>, tile: sampler, glow: vec3f, power: f32, ambient: f32) -> vec3f {
  let dx = dpdx(p.xz); let dy = dpdy(p.xz);
  let away = distance(p, eye);
  let v = (p - eye) / away;
  // How fast the line of sight sinks toward the deck, which itself slopes.
  let sink = min(-0.03, v.y + ${f((RISE * Math.PI) / SWELL)} * sin(p.z * ${f((2 * Math.PI) / SWELL)}) * v.z);
  // Size of a pixel on the snow: its narrow way, and its long way.
  let px = min(length(dx), length(dy)); let long = max(length(dx), length(dy));
  let lod = max(0.0, log2(max(px * 1.6, long * 0.35) / 0.0031));
  let far = smoothstep(3.2, 4.0, abs(p.z - eye.z));

  // Look into the relief: march from just above the snow to the floor of the deepest print.
  var q = p.xz;
  let close = 1.0 - smoothstep(5.0, 8.0, away);
  if (close > 0.0) {
    let slant = v.xz / sink * close;
    const TOP = 0.012; const STEPS = 9;
    let drop = (TOP + 0.034) / f32(STEPS);
    var y = TOP; var before = 0.0;
    for (var i = 0; i <= STEPS; i++) {
      let gap = y - printAt(p.xz + slant * y, lod, far, sharp, smp, wide).x;
      if (gap <= 0.0) { y += drop * select(0.0, gap / (gap - before), i > 0); break; }
      before = gap;
      y -= drop;
    }
    q = p.xz + slant * y;
  }

  let here = printAt(q, lod, far, sharp, smp, wide);
  let h = here.x;
  let w = max(0.0034, px);
  let r1 = printAt(q + vec2f(w, 0.0), lod, far, sharp, smp, wide).x; let l1 = printAt(q - vec2f(w, 0.0), lod, far, sharp, smp, wide).x;
  let wz = mix(w, max(w, 0.02), far);
  let f1 = printAt(q + vec2f(0.0, wz), lod, far, sharp, smp, wide).x; let b1 = printAt(q - vec2f(0.0, wz), lod, far, sharp, smp, wide).x;
  var slope = vec2f(r1 - l1, 0.0) / (2.0 * w) + vec2f(0.0, f1 - b1) / (2.0 * wz);

  // What stands between this spot and the bright air: the steepest rise of the snow each way.
  let reach = max(1.0, px / 0.006);
  let r2 = printAt(q + vec2f(0.017, 0.006) * reach, lod, far, sharp, smp, wide).x; let r3 = printAt(q + vec2f(0.042, -0.014) * reach, lod, far, sharp, smp, wide).x;
  let l2 = printAt(q - vec2f(0.017, 0.006) * reach, lod, far, sharp, smp, wide).x; let l3 = printAt(q - vec2f(0.042, -0.014) * reach, lod, far, sharp, smp, wide).x;
  let f2 = printAt(q + vec2f(0.008, 0.04) * reach, lod, far, sharp, smp, wide).x; let b2 = printAt(q - vec2f(0.008, 0.04) * reach, lod, far, sharp, smp, wide).x;
  let right = max(max((r1 - h) / w * 0.7, (r2 - h) / (0.018 * reach)), (r3 - h) / (0.044 * reach));
  let left = max(max((l1 - h) / w * 0.7, (l2 - h) / (0.018 * reach)), (l3 - h) / (0.044 * reach));
  let along = max(0.0, max(f2, b2) - h) / (0.041 * reach);
  var open = 1.0 - vec3f(0.9, 0.9, 0.7) * smoothstep(vec3f(0.1), vec3f(1.5), vec3f(right, left, along));

  // Loose snow: two turned layers of each scale, so no tile shows. Trodden snow keeps less of it.
  const G1 = ${turned(GRAIN, 0.47)}; const G2 = ${turned(GRAIN * 1.7, 2.1)};
  const L1 = ${turned(LUMPS, 0.9)}; const L2 = ${turned(LUMPS * 2.63, 2.6)};
  // Grains are finer than a pixel some way off, and even out to their mean.
  let grains = 1.0 - smoothstep(10.0, 15.0, away);
  var g1 = vec4f(0.5); var g2 = vec4f(0.5);
  if (grains > 0.0) {
    g1 = mix(g1, textureSampleGrad(fine, tile, G1 * q, G1 * dx, G1 * dy), grains); g2 = mix(g2, textureSampleGrad(fine, tile, G2 * q, G2 * dx, G2 * dy), grains);
  }
  let l_1 = textureSampleGrad(broad, tile, L1 * q, L1 * dx, L1 * dy); let l_2 = textureSampleGrad(broad, tile, L2 * q, L2 * dx, L2 * dy);
  let pressed = clamp(here.y, 0.0, 1.0);
  let bankside = smoothstep(${f(HALF_WIDTH - 0.75)}, ${f(HALF_WIDTH - 0.2)}, abs(p.x));
  let loose = 1.0 - 0.65 * pressed;
  let g1s = (g1.rg * 2.0 - 1.0) * G1 * ${f(GRAIN)}; let g2s = (g2.rg * 2.0 - 1.0) * G2 * ${f(GRAIN * 1.7)};
  let l1s = (l_1.rg * 2.0 - 1.0) * L1 * ${f(LUMPS)}; let l2s = (l_2.rg * 2.0 - 1.0) * L2 * ${f(LUMPS * 2.63)};
  // Light soaks through loose grains and evens them out; pressed snow keeps a harder face.
  slope += (g1s * 0.8 + g2s * 0.6) * mix(0.25, 0.6, pressed) + (l1s + l2s) * loose;
  let bankAt = clamp((abs(p.x) - ${f(HALF_WIDTH - 0.06 - BANK_WIDTH)}) / ${f(BANK_WIDTH)}, 0.0, 1.0);
  slope.x += sign(p.x) * ${f((2 * BANK) / BANK_WIDTH)} * bankAt;

  // Slabs under the snow: joints settle a little, and worn spots let the stone through.
  let blotch = (l_1.a + l_2.a - 1.0) * 2.7;
  let lump = (l_1.b + l_2.b - 1.0) * ${f(LUMPS_TALL)};
  let row = q.y / ${f(SWELL / 140)};
  let line = abs(fract(row) - 0.5) * ${f(SWELL / 140)};
  let col = q.x / 0.82 + 0.5 * (floor(row) % 2.0);
  let seam = min(${f(SWELL / 280)} - line, (0.5 - abs(fract(col) - 0.5)) * 0.82);
  let joint = (1.0 - smoothstep(0.004, 0.022 + long, seam)) * 0.02 / (0.02 + long) * smoothstep(-0.2, 0.9, blotch + pressed * 0.8) * (1.0 - bankside);
  let thin = 0.036 + h * 1.0 + lump * 0.5 - 0.007 * joint;
  let bare = smoothstep(0.011, 0.002, thin + (g1.b - 0.5) * 0.012) * smoothstep(-0.3, 0.8, blotch) * (1.0 - bankside);

  let n = normalize(vec3f(-slope.x, 1.0, -slope.y));
  // Small hollows between grains and lumps hold a little shade too.
  let nook = clamp(1.0 + ((g1.b - 0.5) * 0.6 + (g2.b - 0.5) * 0.4 + lump * 7.0) * (1.0 - 0.5 * bankside), 0.7, 1.2);
  let e = deckLight(p.x, n, open) * nook;
  // Thin edges let the glow behind them through.
  let edge = clamp((h - 0.25 * (r2 + l2 + f2 + b2)) / 0.012, 0.0, 1.0) * (1.0 - far);

  let trodden = clamp(0.1 + 0.16 * blotch, 0.0, 0.3) * (1.0 - bankside) * smoothstep(2.9, 1.2, abs(p.x + 0.4 * blotch));
  let grey = clamp(pressed * 0.85 + trodden + 0.25 * joint, 0.0, 1.0);
  var albedo = mix(vec3f(0.89, 0.88, 0.86), vec3f(0.44, 0.44, 0.43), grey);
  albedo = mix(albedo, vec3f(0.2, 0.19, 0.175) * (0.8 + 0.5 * g2.b), bare * 0.85);
  let sparkle = select(0.0, glint(q, v, px), away < 7.0) * (1.0 - smoothstep(4.0, 7.0, away)) * (1.0 - 0.7 * pressed);
  return glow * ambient * power * (albedo * e * (1.0 + 0.22 * edge) + 3.5 * sparkle * open.x * open.y);
}`, [deckLight, printAt, glint])({ p: positionWorld, eye: cameraPosition, sharp, smp: sampler(sharp), wide, fine, broad, tile: sampler(fine), glow: varying(tint({ mood: moodAt({ z: positionWorld.z, ...moods.place }), row: 1, ...moods.paints }).mul(awake({ z: positionWorld.z, wake }))), power, ambient });
    const clear = shader<'float'>(`fn clear(p: vec3f, eye: vec3f) -> f32 { return exp(-0.02 * distance(p, eye)); }`);
    const material = new NodeMaterial();
    material.fragmentNode = vec4(color.add(stormLight({ n: normalWorld, ...v.storm.lit, shade: stormShade({ p: positionWorld, n: normalWorld, flash: v.storm.flash, ...shade.place, pixel: screenCoordinate.xy }) }).mul(0.8)) as never, clear({ p: positionWorld, eye: cameraPosition }));
    material.side = DoubleSide;
    this.mesh = new Mesh(deck, material);
    this.owned.push(deck, material, grain, lumps);
  }

  follow(z: number): void { this.mesh.position.z = Math.round(z / SWELL) * SWELL; }

  dispose(): void { for (const d of this.owned) d.dispose(); }
}
