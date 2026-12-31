import { BufferAttribute, DataTexture, DataUtils, HalfFloatType, InstancedBufferAttribute, InstancedBufferGeometry, LinearFilter, LinearMipmapLinearFilter, Mesh, NodeMaterial, RGBAFormat, RepeatWrapping, type Frustum, Box3, type Vector3 } from 'three/webgpu';
import { attribute, cameraPosition, cameraProjectionMatrix, cameraViewMatrix, positionGeometry, sampler, texture, varyingProperty } from 'three/tsl';
import { shader } from '../core/shader';
import { DISTANCE } from './haze';
import type { World } from './data';
import { D, W, mod, way } from './layout';
import { type Light, airAt, torchAt, heaven } from './light';
import { LOWEST, MIDDLE, type Prints, SHARP } from './prints';
import { GRAIN, LUMPS, LUMPS_TALL, snowfield } from './snowfield';
import type { View } from './view';
import { Fn as flow } from 'three/tsl';

const Fn = flow as unknown as (f: () => unknown) => () => never;
const f = (n: number) => n.toFixed(6);
/** Cells of the height picture in a metre; metres to a piece of ground. */
const FINE = 4, PIECE = 16, SIZE = `vec2f(${f(1 / W)}, ${f(1 / D)})`;
/** Coarser and coarser ground: cells left out, and how far each is used. */
const LEVELS = [{ step: 1, to: 20 }, { step: 2, to: 42 }, { step: 4, to: 72 }, { step: 8, to: 999 }];

/** A tile of texture turned by an angle and nudged so that whole numbers of it fit the world both ways. Rows of the matrix from metres to tiles. */
function turned(tile: number, angle: number): string {
  const x = (n: number) => (Math.round(n * W) / W).toFixed(8), z = (n: number) => (Math.round(n * D) / D).toFixed(8), c = Math.cos(angle) / tile, s = Math.sin(angle) / tile;
  return `mat2x2f(${x(c)}, ${x(s)}, ${z(-s)}, ${z(c)})`;
}

/** Height and greyness of the trodden snow at a spot, against snow nobody has walked: the sharp window near the walker, the middle one, and the whole tile beyond. */
const printAt = shader<'vec2'>(`
fn printAt(q: vec2f, lod: f32, far: vec2f, sharp: texture_2d<f32>, middle: texture_2d<f32>, wide: texture_2d<f32>, smp: sampler) -> vec2f {
  var s = vec2f(0.0);
  if (far.x < 1.0) { s += (1.0 - far.x) * textureSampleLevel(sharp, smp, q * ${f(1 / SHARP.side)}, lod).rg; }
  if (far.x > 0.0 && far.y < 1.0) { s += far.x * (1.0 - far.y) * textureSampleLevel(middle, smp, q * ${f(1 / MIDDLE.side)}, max(0.0, lod - 2.0)).rg; }
  if (far.y > 0.0) { s += far.y * textureSampleLevel(wide, smp, q * ${SIZE}, max(0.0, lod - 4.0)).rg; }
  return vec2f(s.x - ${LOWEST}, s.y);
}`);

const glint = shader<'float'>(`
fn glint(q: vec2f, v: vec3f, px: f32, l: vec3f) -> f32 {
  let size = ${f(1 / 512)};
  let g = q / size; let i = vec2i(floor(g));
  var h = u32(i.x & 131071) * 374761393u + u32(i.y & 114687) * 668265263u;
  h = (h ^ (h >> 13u)) * 1274126177u; h = h ^ (h >> 16u);
  let r = vec4f(vec4u(h, h >> 8u, h >> 16u, h >> 24u) & vec4u(255u)) / 255.0;
  // A flat of ice tilted some way, seen when it throws the light at the eye.
  let n = normalize(vec3f(r.x - 0.5, 0.55, r.y - 0.5));
  let c = dot(reflect(v, n), l);
  let away = length(fract(g) - 0.25 - 0.5 * r.zw) * size;
  return smoothstep(0.975, 0.997, c) * (1.0 - smoothstep(0.0006, 0.0006 + px, away)) * min(1.0, 0.0015 / px) * step(0.9, r.w);
}`);

/** How much snow lies on the ice at a spot: 0 black ice, 1 none to be seen. kind: how far it is ice at all. */
export const dusty = shader<'float'>(`
fn dusty(q: vec2f, kind: f32, broad: texture_2d<f32>, tile: sampler) -> f32 {
  let a = textureSampleLevel(broad, tile, ${turned(LUMPS, 0.9)} * q, 1.0).b; let b = textureSampleLevel(broad, tile, ${turned(LUMPS * 2.63, 2.6)} * q, 1.0).b;
  // Swept hours ago: snow has drifted back in from the edges, in tongues, and lies in a thin veil over the rest.
  let c = textureSampleLevel(broad, tile, ${turned(LUMPS * 6.3, 0.35)} * q, 1.0).b;
  return clamp(0.05 + 0.66 * smoothstep(0.40, 0.82, a * 0.4 + c * 0.65) + smoothstep(0.55, 1.0, a * 0.25 + b * 0.25 + c * 0.3 + 0.85 * (1.0 - kind)), 0.0, 0.95);
}`);

/** The snow everything stands on, and the ice. */
export class GroundMesh {
  readonly meshes: Mesh[] = [];
  /** What a mirror in the ice has to know. */
  readonly ice: Record<string, unknown>;
  /** What stands in the snow has to know: how loose snow lies, and how high. */
  readonly snow: { loose: unknown; land: unknown };
  private pieces: { x: number; z: number; low: number; high: number; cliff: boolean }[] = [];
  private spots: InstancedBufferAttribute[] = [];
  private owned: { dispose(): void }[] = [];
  private high: Int16Array;
  private kinds: Uint8Array;
  private cols = W * FINE;
  private rows = D * FINE;
  private box = new Box3();

  constructor(v: View, world: World, light: Light, prints: Prints) {
    const { cols, rows } = this;
    this.high = world.crate.get<Int16Array>('height');
    this.kinds = world.crate.get<Uint8Array>('kind');
    const h = this.high, data = new Uint16Array(cols * rows * 4), at = (i: number, j: number) => h[mod(j, rows) * cols + mod(i, cols)] / 1000, half = DataUtils.toHalfFloat;
    for (let j = 0, k = 0; j < rows; j++) for (let i = 0; i < cols; i++, k += 4) {
      data[k] = half(at(i, j)); data[k + 1] = half((at(i + 1, j) - at(i - 1, j)) * FINE / 2); data[k + 2] = half((at(i, j + 1) - at(i, j - 1)) * FINE / 2);
    }
    const land = new DataTexture(data, cols, rows, RGBAFormat, HalfFloatType), sort = new DataTexture(new Uint8Array(cols * rows * 4), cols, rows, RGBAFormat);
    for (let i = 0, a = sort.image.data as Uint8Array; i < cols * rows; i++) { a[i * 4] = this.kinds[i * 3]; a[i * 4 + 1] = this.kinds[i * 3 + 1]; a[i * 4 + 2] = this.kinds[i * 3 + 2]; a[i * 4 + 3] = 255; }
    // Which way the electric light mostly comes from, and the sodium: level parts, as shares of it.
    const has = world.crate.has('toward'), [tr, tc, tn] = has ? world.crate.shape('toward') : [2, 2, 4], raw = has ? world.crate.get<Int8Array>('toward') : new Int8Array(16), toward = new DataTexture(new Uint8Array(tr * tc * 4), tc, tr, RGBAFormat);
    for (let i = 0, a = toward.image.data as Uint8Array; i < tr * tc; i++) for (let k = 0; k < 4; k++) a[i * 4 + k] = k < tn ? raw[i * tn + k] + 128 : 128;
    for (const t of [land, sort, toward]) { t.wrapS = t.wrapT = RepeatWrapping; t.magFilter = LinearFilter; t.minFilter = t === land ? LinearFilter : LinearMipmapLinearFilter; t.generateMipmaps = t !== land; t.anisotropy = t === land ? 1 : 4; t.needsUpdate = true; }

    for (let z = -D / 2; z < D / 2; z += PIECE) for (let x = -W / 2; x < W / 2; x += PIECE) {
      let low = 99, high = -99, last = 0, cliff = false;
      for (let j = 0; j <= PIECE * FINE; j += 4) for (let i = 0; i <= PIECE * FINE; i += 4) { const y = at((x + W / 2) * FINE + i, (z + D / 2) * FINE + j); low = Math.min(low, y); high = Math.max(high, y); if (i && Math.abs(y - last) > 0.7) cliff = true; last = y; }
      this.pieces.push({ x, z, low: low - 0.5, high: high + 0.3, cliff });
    }

    const { grain, lumps } = snowfield(), fine = texture(grain), broad = texture(lumps);
    const sharp = texture(prints.sharp.target.texture), middle = texture(prints.middle.target.texture), wide = texture(prints.wide.texture), kind = texture(sort), lands = texture(land), dirs = texture(toward), a = texture(world.ground.a), b = texture(world.ground.b), m = world.head.most;
    this.snow = { loose: fine, land: lands };
    this.ice = { kind, kindS: sampler(kind), broad, tile: sampler(broad) };
    const place = varyingProperty('vec3', 'vGround');
    const lay = shader(`
fn layGround(corner: vec3f, spot: vec4f, land: texture_2d<f32>) -> vec4f {
  let q = spot.xy + corner.xz;
  // Corners stand in the middle of the picture's cells' edges: read between four of them.
  let g = (q * ${SIZE} + 0.5) * vec2f(${cols}.0, ${rows}.0) - 0.5; let i = floor(g); let t = g - i;
  let size = vec2i(${cols}, ${rows}); let k = ((vec2i(i) % size) + size) % size; let n = (k + 1) % size;
  let y = mix(mix(textureLoad(land, k, 0).x, textureLoad(land, vec2i(n.x, k.y), 0).x, t.x), mix(textureLoad(land, vec2i(k.x, n.y), 0).x, textureLoad(land, n, 0).x, t.x), t.y);
  return vec4f(q.x, y - corner.y, q.y, 1.0);
}`);
    const material = new NodeMaterial();
    material.vertexNode = Fn(() => {
      const p = lay({ corner: positionGeometry, spot: attribute('spot', 'vec4'), land: lands }).toVar() as unknown as { xyz: never };
      place.assign(p.xyz);
      return cameraProjectionMatrix.mul(cameraViewMatrix).mul(p as never);
    })();
    material.fragmentNode = shader(`
fn snowGround(p: vec3f, eye: vec3f, tele: f32, land: texture_2d<f32>, kind: texture_2d<f32>, dirs: texture_2d<f32>, sharp: texture_2d<f32>, middle: texture_2d<f32>, wide: texture_2d<f32>, smp: sampler, a: texture_2d<f32>, b: texture_2d<f32>, aS: sampler, fine: texture_2d<f32>, broad: texture_2d<f32>, tile: sampler, night: vec3f, torch: vec4f, from_: vec3f, sodium: vec3f, air3: texture_3d<f32>, mains: texture_2d<f32>, smooth_: sampler) -> vec4f {
  let dx = dpdx(p.xz); let dy = dpdy(p.xz);
  let away = distance(p, eye); let v = (p - eye) / away; let looks = away / tele;
  let at = p.xz * ${SIZE} + 0.5;
  let ground = textureSampleLevel(land, smp, at, 0.0);
  let sort = textureSampleGrad(kind, smp, at, dx * ${SIZE}, dy * ${SIZE}).rgb;
  // How fast the line of sight sinks toward the snow, which itself slopes.
  let sink = min(-0.05, v.y - dot(ground.yz, v.xz));
  // Size of a pixel on the snow: its narrow way, and its long way.
  let px = min(length(dx), length(dy)); let long = max(length(dx), length(dy));
  let lod = max(0.0, log2(max(px * 1.6, long * 0.35) / ${f(SHARP.side / SHARP.px)}));
  let box = max(abs(p.x - eye.x), abs(p.z - eye.z));
  let far = vec2f(smoothstep(2.9, 3.4, box), smoothstep(24.0, 29.0, box));

  // Look into the relief: march from just above the snow to the floor of the deepest print.
  var q = p.xz;
  let close = 1.0 - smoothstep(6.0, 9.0, looks);
  let slant = v.xz / sink * close;
  // Most snow nobody has walked on. One look at a coarse copy of the map, here and as far along as the sight could reach into a hole, and all that follows about prints is spared.
  var trodden = far.y > 0.0;
  for (var i = 0; i < 3 && !trodden; i++) {
    let c = textureSampleLevel(middle, smp, (p.xz + slant * (0.03 - 0.065 * f32(i))) * ${f(1 / MIDDLE.side)}, 4.0).rg; trodden = abs(c.x - ${LOWEST}) > 0.0005 || c.y > 0.003;
  }
  if (close > 0.0 && trodden) {
    const TOP = 0.03; const STEPS = 12;
    let drop = (TOP + 0.13) / f32(STEPS);
    var y = TOP;
    for (var i = 0; i <= STEPS; i++) {
      let gap = y - printAt(p.xz + slant * y, lod, far, sharp, middle, wide, smp).x;
      if (gap <= 0.0) {
        // Between this step and the last: halved until the wall of the hole is smooth.
        var high_ = y + drop; var low_ = y;
        if (i == 0) { high_ = y; }
        for (var k = 0; k < 5; k++) { let mid = 0.5 * (high_ + low_); if (mid > printAt(p.xz + slant * mid, lod, far, sharp, middle, wide, smp).x) { high_ = mid; } else { low_ = mid; } }
        y = high_;
        break;
      }
      y -= drop;
    }
    q = p.xz + slant * y;
  }
  var here = vec2f(0.0); if (trodden) { here = printAt(q, lod, far, sharp, middle, wide, smp); }
  let h = here.x; var slope = vec2f(0.0);
  let w = max(max(0.0039, px), 0.016 * far.x + 0.05 * far.y);
  if (trodden) {
    let r1 = printAt(q + vec2f(w, 0.0), lod, far, sharp, middle, wide, smp).x; let l1 = printAt(q - vec2f(w, 0.0), lod, far, sharp, middle, wide, smp).x;
    let f1 = printAt(q + vec2f(0.0, w), lod, far, sharp, middle, wide, smp).x; let b1 = printAt(q - vec2f(0.0, w), lod, far, sharp, middle, wide, smp).x;
    // Far off, a print is a faint dent and not a dash.
    slope = vec2f(r1 - l1, f1 - b1) / (2.0 * w) * (1.0 - 0.55 * far.y);
  }

  // Light: what lands on level snow here, and which way most of it comes.
  let ea = textureSampleGrad(a, aS, at, dx * ${SIZE}, dy * ${SIZE}).rgb; let eb = textureSampleGrad(b, aS, at, dx * ${SIZE}, dy * ${SIZE}).rgb;
  let up = textureSampleLevel(mains, smooth_, at, 0.0);
  let electric = ea * ea * vec3f(${m.slice(0, 3).map(f).join(', ')}) * up.rgb;
  let lamp = sodium * (eb.g * eb.g * ${f(m[4])} * up.a);
  let sky = night * (eb.r * eb.r);
  let toward = (textureSampleLevel(dirs, smp, at, 0.0) * 255.0 - 128.0) / 127.0;

  // What stands between this spot and the light: the steepest rise of the snow toward it, and all round for the sky.
  let reach = max(1.0, px / 0.008); let soft = lod + log2(reach);
  let el = max(dot(electric, vec3f(0.4)), 1e-9); let so = max(dot(lamp, vec3f(0.4)), 1e-9);
  let main = (toward.xy * el + toward.zw * so) / (el + so);
  let flat = length(main); let way = main / max(flat, 1e-4);
  var ledge = 0.0; var round_ = 0.0;
  if (trodden) {
    let c1 = printAt(q + way * 0.02 * reach, soft + 0.8, far, sharp, middle, wide, smp).x; let c2 = printAt(q + way * 0.05 * reach, soft + 1.6, far, sharp, middle, wide, smp).x; let c3 = printAt(q + way * 0.11 * reach, soft + 2.4, far, sharp, middle, wide, smp).x;
    ledge = max(max((c1 - h) / 0.02, (c2 - h) / 0.05), (c3 - h) / 0.11) / reach;
    let r2 = printAt(q + vec2f(0.05, 0.02) * reach, soft + 1.8, far, sharp, middle, wide, smp).x; let l2 = printAt(q - vec2f(0.05, 0.02) * reach, soft + 1.8, far, sharp, middle, wide, smp).x;
    let f2 = printAt(q + vec2f(-0.02, 0.05) * reach, soft + 1.8, far, sharp, middle, wide, smp).x; let b2 = printAt(q - vec2f(-0.02, 0.05) * reach, soft + 1.8, far, sharp, middle, wide, smp).x;
    round_ = 0.25 * (r2 + l2 + f2 + b2);
  }
  let rim = max(0.0, round_ - h) / (0.055 * reach);
  let open = 1.0 / (1.0 + 0.8 * rim);

  // Loose snow: two turned layers of each scale, so no tile shows. Trodden snow keeps less of it.
  const G1 = ${turned(GRAIN, 0.47)}; const G2 = ${turned(GRAIN * 1.7, 2.1)};
  const L1 = ${turned(LUMPS, 0.9)}; const L2 = ${turned(LUMPS * 2.63, 2.6)}; const L3 = ${turned(LUMPS * 4.7, 1.55)};
  let grains = 1.0 - smoothstep(10.0, 15.0, looks);
  var g1 = vec4f(0.5); var g2 = vec4f(0.5);
  if (grains > 0.0) {
    g1 = mix(g1, textureSampleGrad(fine, tile, G1 * q, G1 * dx, G1 * dy), grains); g2 = mix(g2, textureSampleGrad(fine, tile, G2 * q, G2 * dx, G2 * dy), grains);
  }
  let l_1 = textureSampleGrad(broad, tile, L1 * q, L1 * dx, L1 * dy); let l_2 = textureSampleGrad(broad, tile, L2 * q, L2 * dx, L2 * dy);
  let pressed = clamp(here.y, 0.0, 1.0); let packed = sort.r;
  let loose = (1.0 - 0.65 * pressed) * mix(1.0, 0.55, packed);
  let g1s = (g1.rg * 2.0 - 1.0) * G1 * ${f(GRAIN)}; let g2s = (g2.rg * 2.0 - 1.0) * G2 * ${f(GRAIN * 1.7)};
  let l1s = (l_1.rg * 2.0 - 1.0) * L1 * ${f(LUMPS)}; let l2s = (l_2.rg * 2.0 - 1.0) * L2 * ${f(LUMPS * 2.63)};
  // What the wind has shaped: long low swells, a few metres from one to the next.
  let l_3 = textureSampleGrad(broad, tile, L3 * q, L3 * dx, L3 * dy); let l3s = (l_3.rg * 2.0 - 1.0) * L3 * ${f(LUMPS * 4.7)};
  slope += (g1s * 0.8 + g2s * 0.6) * mix(mix(0.36, 0.16, smoothstep(2.0, 9.0, looks)), 0.5, max(pressed, packed * 0.6)) + (l1s * 0.4 + l2s * 0.6 + l3s * 0.9) * loose;
  let swell = ground.yz + (l1s * 0.4 + l2s * 0.6 + l3s * 0.9) * loose;
  let blotch = (l_1.a + l_2.a - 1.0) * 2.7;
  let lump = (l_1.b + l_2.b - 1.0) * ${f(LUMPS_TALL)};

  let whole = slope + ground.yz;
  let n = normalize(vec3f(-whole.x, 1.0, -whole.y));
  // Against level snow: the baked light already knows the lie of the land, so only what is finer than that counts.
  let tilt = -slope;
  let nook = clamp(1.0 + (g1.b - 0.5) * mix(0.2, 0.45, pressed) + (g2.b - 0.5) * 0.16 + lump * 3.0, 0.78, 1.16);
  let high = sqrt(max(0.06, 1.0 - min(flat * flat, 0.94)));
  // Snow is lit through as well as on: light creeps round into what leans away.
  let lean = clamp((1.0 + dot(tilt, main) / high) / sqrt(1.0 + dot(slope, slope)), 0.12, 2.6);
  let shade = 1.0 - (0.58 - 0.25 * far.y) * smoothstep(0.35 * high / max(flat, 0.05), 1.7 * high / max(flat, 0.05), ledge);
  // White under coloured lamps is still seen as white: as on houses and trees.
  let seen_ = mix(electric, dot(electric, vec3f(0.45, 0.45, 0.1)) * vec3f(1.12, 0.9, 0.7), 0.4);
  let direct = (seen_ + lamp) * (0.72 * lean * shade + 0.28 * open);
  // Where nothing but the sky lights it, a hole is dark because it sees less of the sky, and that is all there is to see it by.
  // The sky is a little brighter over the town than over the woods; without that, blue snow has no shape at all.
  let skylit = sky * mix(open * open * 0.55, 1.0, open) * (0.45 + 0.55 * n.y) * clamp(1.0 - dot(swell, vec2f(-0.83, 0.56)) * 1.5, 0.45, 1.6);
  let edge = clamp((h - round_) / 0.02, 0.0, 1.0) * (1.0 - far.x);
  let own_lamp = torchAt(p, n, torch, from_);
  let lit = (direct * (1.0 + 0.3 * edge) + skylit + own_lamp) * nook;

  // Trodden snow is greyer; on the road it is half ice, with a little of the grit and the dark below.
  let grey = clamp(pressed * 0.34 + packed * (0.33 + 0.18 * clamp(blotch, 0.0, 1.0) + 0.5 * pressed), 0.0, 1.0);
  var albedo = mix(vec3f(0.88, 0.885, 0.89), vec3f(0.33, 0.33, 0.34), grey);
  albedo = mix(albedo, vec3f(0.09, 0.09, 0.1), smoothstep(0.75, 1.15, packed * pressed + 0.35 * blotch * packed) * 0.75);
  let l = normalize(vec3f(main.x, high, main.y));
  let sparkle = select(0.0, glint(q, v, px, l), looks < 8.0) * (1.0 - smoothstep(4.0, 8.0, looks)) * (1.0 - 0.7 * pressed) * (1.0 - packed * 0.6);
  var sum = albedo * 0.3183 * lit + (electric + lamp + sky) * sparkle * 2.2 * open;
  // Before the camcorder's own lamp the crystals light up one after the other as one walks.
  if (torch.w > 0.0 && looks < 8.0) { sum += own_lamp * glint(q, v, px, normalize(vec3f(-v.x, max(-v.y, 0.15), -v.z))) * 2.4 * (1.0 - smoothstep(4.0, 8.0, looks)) * (1.0 - 0.7 * pressed); }
  // Packed snow shines a little when looked at low, toward the light.
  let gloss = packed * pow(1.0 - clamp(-v.y, 0.0, 1.0), 5.0) * 0.16;
  if (gloss > 0.002) { let r = reflect(v, normalize(vec3f(-slope.x * 0.3, 1.0, -slope.y * 0.3))); sum += gloss * airAt(p + r * 5.0, sodium, air3, mains, smooth_) * 0.2; }

  // Black ice under a dusting of snow.
  // Its edge is where the wind left it, not where the plan drew it.
  let icy = sort.g + (l_1.b + l_2.b + l_3.b - 1.5) * 0.55 * (1.0 - sort.g) * step(0.02, sort.g);
  if (sort.g > 0.02) {
    let dust = dusty(p.xz, icy, broad, tile);
    let bent = normalize(vec3f(-(l1s + l2s) * 0.08 - (g1s + g2s) * 0.012, 1.0).xzy);
    let r = reflect(v, bent); let f0 = 0.03 + 0.97 * pow(1.0 - clamp(-v.y, 0.0, 1.0), 5.0);
    // Lines skates have cut, white in the black.
    let cut = abs(fract(length(q - vec2f(-30.0, 2.0)) * 0.9 + 0.35 * sin(q.x * 0.9 + q.y * 0.4)) - 0.5); let cut2 = abs(fract(length(q - vec2f(-5.0, 21.0)) * 0.7 + 0.3 * sin(q.y * 1.1 - q.x * 0.6)) - 0.5);
    let scratch = (1.0 - smoothstep(0.0, 0.006 + long, min(cut, cut2))) * 0.006 / (0.006 + long) * 1.0 * smoothstep(0.34, 0.58, l_2.b * 0.6 + g1.b * 0.4);
    // Dark ice takes from lamps how bright they are and little of their colour: in their full brown it was mud. A lamp's own image lies in it as a streak (bulbs.ts).
    let near_ = airAt(p + r * 7.0, sodium, air3, mains, smooth_) * 0.15; const GREY = vec3f(0.35, 0.5, 0.15);
    let mirror = mix(dot(near_, GREY) * vec3f(0.62, 0.92, 1.45), near_, 0.18);
    let black = vec3f(0.007, 0.013, 0.022) * mix(vec3f(dot(lit, GREY)), lit, 0.2) * 0.3183 + f0 * (mirror + heaven(r, night)) + albedo * 0.3183 * lit * scratch;
    sum = mix(sum, mix(black, sum, dust), smoothstep(0.12, 0.75, icy));
  }
  return vec4f(sum, exp(-${DISTANCE} * away));
}`, [printAt, glint, airAt, torchAt, heaven, dusty])({ p: place, eye: cameraPosition, tele: v.tele, land: lands, kind, dirs, sharp, middle, wide, smp: sampler(sharp), a, b, aS: sampler(a), fine, broad, tile: sampler(fine), night: v.night, ...light.place }) as never;

    for (const { step } of LEVELS) {
      const n = (PIECE * FINE) / step, pos: number[] = [], idx: number[] = [], c = step / FINE, N = n + 3;
      // With a hem let down round it, so that no gap shows where it meets a coarser piece.
      for (let j = -1; j <= n + 1; j++) for (let i = -1; i <= n + 1; i++) { const u = Math.min(n, Math.max(0, i)), w = Math.min(n, Math.max(0, j)); pos.push(u * c, u !== i || w !== j ? 0.12 * step : 0, w * c); }
      for (let j = 0; j < N - 1; j++) for (let i = 0; i < N - 1; i++) { const o = j * N + i; idx.push(o, o + N, o + 1, o + 1, o + N, o + N + 1); }
      const g = new InstancedBufferGeometry(), spot = new InstancedBufferAttribute(new Float32Array(this.pieces.length * 4), 4);
      g.setAttribute('position', new BufferAttribute(new Float32Array(pos), 3)); g.setIndex(new BufferAttribute(new Uint16Array(idx), 1)); g.setAttribute('spot', spot);
      const mesh = new Mesh(g, material);
      mesh.frustumCulled = false; mesh.renderOrder = 2;
      this.meshes.push(mesh); this.spots.push(spot); this.owned.push(g);
    }
    this.owned.push(material, grain, lumps, land, sort, toward);
  }

  private read(x: number, z: number, get: (i: number) => number): number {
    const gx = (x + W / 2) * FINE - 0.5, gz = (z + D / 2) * FINE - 0.5, i = Math.floor(gx), j = Math.floor(gz), u = gx - i, v = gz - j, at = (a: number, b: number) => get(mod(b, this.rows) * this.cols + mod(a, this.cols));
    return (at(i, j) * (1 - u) + at(i + 1, j) * u) * (1 - v) + (at(i, j + 1) * (1 - u) + at(i + 1, j + 1) * u) * v;
  }
  height(x: number, z: number): number { return this.read(x, z, (i) => this.high[i] / 1000); }
  /** What is underfoot: packed, ice, and how deep the fresh snow is, each 0 to 1. */
  under(x: number, z: number): { packed: number; ice: number; deep: number } { return { packed: this.read(x, z, (i) => this.kinds[i * 3] / 255), ice: this.read(x, z, (i) => this.kinds[i * 3 + 1] / 255), deep: this.read(x, z, (i) => this.kinds[i * 3 + 2] / 255) }; }

  /** Lays out the pieces in the picture, each at its nearest copy. */
  follow(eye: Vector3, sight: Frustum): void {
    const many = LEVELS.map(() => 0);
    for (const { x, z, low, high, cliff } of this.pieces) {
      const px = eye.x + way(eye.x, x + PIECE / 2, W) - PIECE / 2, pz = eye.z + way(eye.z, z + PIECE / 2, D) - PIECE / 2;
      this.box.min.set(px, low, pz); this.box.max.set(px + PIECE, high, pz + PIECE);
      if (!sight.intersectsBox(this.box)) continue;
      const d = this.box.distanceToPoint(eye), // Where the ground breaks off under a house, a coarser piece would drag the hole out through the wall.
        k = cliff ? 0 : LEVELS.findIndex((l) => d < l.to), a = this.spots[k].array as Float32Array, n = many[k]++;
      a[n * 4] = px; a[n * 4 + 1] = pz;
    }
    LEVELS.forEach((_, k) => {
      const n = many[k], s = this.spots[k], g = this.meshes[k].geometry as InstancedBufferGeometry;
      this.meshes[k].visible = n > 0;
      g.instanceCount = n;
      if (n) { s.clearUpdateRanges(); s.addUpdateRange(0, n * 4); s.needsUpdate = true; }
    });
  }

  dispose(): void { for (const d of this.owned) d.dispose(); }
}
