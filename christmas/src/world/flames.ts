import { CustomBlending, DataTexture, DoubleSide, Float32BufferAttribute, Group, InstancedBufferAttribute, InstancedBufferGeometry, LinearFilter, Mesh, NodeMaterial, OneFactor, OneMinusSrcAlphaFactor, RGFormat, RepeatWrapping, Vector3, ZeroFactor } from 'three/webgpu';
import { Fn as flow, attribute, cameraProjectionMatrix, cameraViewMatrix, positionGeometry, sampler, texture, uniform, varyingProperty } from 'three/tsl';
import { seeded } from '../core/random';
import { shader } from '../core/shader';
import type { Lot, World } from './data';
import { DISTANCE } from './haze';
import { D, NEAREST, W, mod } from './layout';
import { type Light } from './light';
import type { View } from './view';

const Fn = flow as unknown as (f: () => unknown) => () => never, near = shader<'vec3'>(NEAREST);
const f = (n: number) => n.toFixed(6);
/** What tools/pack.py calls a candle and a fire among the lamps, and how many numbers it gives to each lamp. */
const CANDLE = 3, FIRE = 4, EACH = 9;

/** A room something burns in: from its lowest corner to its highest, in its house's own axes (x across, y up, z out from the front, so mostly below zero), which way its fire looks, and its window: from, to, sill and top. */
interface Room { lo: [number, number, number]; hi: [number, number, number]; faces?: [x: number, z: number]; pane?: [x0: number, x1: number, y0: number, y1: number] }
/** By lot. tools/houses/homes.py, tools/gran/gplan.py and tools/blue/bplan.py have the walls. The lowest corner lies under the floor, or the floor gets nothing; and no room with a window toward a street lamp belongs to it but the one with the fire, or that lamp would shine on in a power cut. */
const ROOMS: Record<string, Room> = {
  couple: { lo: [-2.5, 0.4, -7.62], hi: [0.5, 3, -4.25] },
  icicles: { lo: [-6.9, 0.4, -4.7], hi: [-2.0, 3.05, -0.1], faces: [-1, 0], pane: [-5.45, -3.45, 1.05, 2.65] }, candles: { lo: [-6.25, 0.65, -7.85], hi: [-1.72, 3.3, -0.1], faces: [1, 0], pane: [-5.5, -2.1, 1.37, 2.89] }, kids: { lo: [0.9, 0.3, -4.6], hi: [6.1, 2.95, -0.1], faces: [-1, 0], pane: [2.4, 4.9, 0.95, 2.4] },
  party: { lo: [1.35, 0.25, -4.7], hi: [6.65, 2.9, -0.1], faces: [0, 1], pane: [2.6, 5.3, 0.85, 2.35] }, blue: { lo: [-0.35, 0.33, -7.15], hi: [4.65, 3, -4.02] }, dinner: { lo: [-4.75, 0.6, -4.9], hi: [-0.9, 3.45, -0.1], pane: [-3.25, -2.25, 1.27, 2.97] }, grandmother: { lo: [0.95, 0.36, -7.15], hi: [5.15, 3.05, -0.15], faces: [-1, 0] },
};
/** One flame or fire. much: against a table lamp; at: in the axes of whatever it belongs to; seed: no two flicker alike. */
export interface Flame { fire: boolean; at: Vector3; colour: [number, number, number]; much: number; seed: number }

/** How bright a fire is at this moment against its mean: three pairs of slow and quick waves whose lengths have nothing to do with each other, so it never repeats, and never jumps. */
export const flicker = shader<'float'>(`
fn flicker(t: f32, seed: f32) -> f32 {
  return 1.0 + 0.1 * sin(t * 1.93 + seed * 6.1) * sin(t * 1.13 + seed * 2.7) + 0.075 * sin(t * 5.31 + seed * 9.3) * sin(t * 3.67 + seed * 4.9) + 0.035 * sin(t * 11.7 + seed * 3.1) * sin(t * 8.3 + seed * 5.7);
}`);

/** Every lamp that is a flame, as an asset has it that stands `at`, turned by `yaw`. outside: only those in nobody's house. */
export function flamesOf(world: World, at: { x: number; y: number; z: number }, yaw: number, outside = false): Flame[] {
  const all = world.crate.get<Float32Array>('lamp'), out: Flame[] = [], c = Math.cos(yaw), s = Math.sin(yaw);
  for (let i = 0; i < all.length; i += EACH) {
    if (all[i + 8] !== CANDLE && all[i + 8] !== FIRE) continue;
    if (outside && world.head.lots.some((l) => housed(world, l, i))) continue;
    const x = all[i] - at.x, z = all[i + 2] - at.z, much = Math.max(all[i + 3], all[i + 4], all[i + 5]);
    out.push({ fire: all[i + 8] === FIRE, at: new Vector3(x * c - z * s, all[i + 1] - at.y, x * s + z * c), colour: [all[i + 3] / much, all[i + 4] / much, all[i + 5] / much], much, seed: ((i / EACH) * 0.618) % 1 });
  }
  return out;
}
const within = (p: Vector3, { lo, hi }: Room) => p.x > lo[0] && p.y > lo[1] && p.z > lo[2] && p.x < hi[0] && p.y < hi[1] && p.z < hi[2];
/** Whether lamp number i / EACH stands in this one's room. */
function housed(world: World, l: Lot, i: number): boolean {
  const room = ROOMS[l.name], a = world.crate.get<Float32Array>('lamp'), c = Math.cos(l.yaw), s = Math.sin(l.yaw), x = a[i] - l.x, z = a[i + 2] - l.z;
  return !!room && within(new Vector3(x * c - z * s, a[i + 1] - l.y, x * s + z * c), room);
}
/** The room of a house something burns in, and what does. */
export function burningIn(world: World, lot: Lot): { room: Room; flames: Flame[] } | null {
  const room = ROOMS[lot.name], flames = room ? flamesOf(world, lot, lot.yaw).filter((q) => within(q.at, room)) : [];
  return flames.length ? { room, flames } : null;
}

/**
 * When the street is dark a room with a fire in it still shines out of its window, on snow that nothing else lights. So little that the lamps drown it at other times, when it is not drawn at all.
 * Worked out where the picture has the snow, from how far off that is: the window is a shining sheet, and gives as much as one sees of it from there.
 */
export function outOfWindows(v: View & { clear: unknown }, world: World, light: Light): Mesh | null {
  const at: number[] = [], way: number[] = [], much: number[] = [], lie: number[] = [], height = world.crate.get<Int16Array>('height'), [deep, wide] = world.crate.shape('height');
  /** The yard before a window as a plane: how high at its foot, and how it goes on outward and to the right. */
  const slope = (x: number, z: number, ox: number, oz: number, middle = 3.6) => {
    let sum = 0, out = 0, side = 0, o2 = 0, s2 = 0, n = 0;
    for (let i = 0; i < 9; i++) for (let k = -3; k <= 3; k++) {
      const a = i * 0.7 - 2.8, b = k * 0.8, u = mod(Math.round(((x + ox * (a + middle) + oz * b) / W + 0.5) * wide), wide), v = mod(Math.round(((z + oz * (a + middle) - ox * b) / D + 0.5) * deep), deep), y = height[v * wide + u] / 1000;
      sum += y; out += y * a; side += y * b; o2 += a * a; s2 += b * b; n++;
    }
    return [sum / n - (out / o2) * middle, out / o2, side / s2];
  };
  for (const lot of world.head.lots) {
    const it = burningIn(world, lot), pane = it?.room.pane;
    if (!it || !pane) continue;
    const [x0, x1, y0, y1] = pane, c = Math.cos(lot.yaw), s = Math.sin(lot.yaw), x = (x0 + x1) / 2, sum = it.flames.reduce((a, q) => a + q.much, 0);
    at.push(lot.x + x * c, lot.y + (y0 + y1) / 2, lot.z - x * s, it.flames[0].seed); way.push(s, c, 0); lie.push(...slope(lot.x + x * c, lot.z - x * s, s, c)); much.push(sum * (x1 - x0) * (y1 - y0));
  }
  // A candle in a jar, out in the snow, has no window: it shines all round.
  for (const q of flamesOf(world, { x: 0, y: 0, z: 0 }, 0, true)) if (!q.fire) { at.push(...q.at.toArray(), q.seed); way.push(0, 1, 1); lie.push(...slope(q.at.x, q.at.z, 0, 1, 0)); much.push(q.much); }
  if (!at.length) return null;
  const g = new InstancedBufferGeometry(), m = new NodeMaterial(), p = varyingProperty('vec3', 'vGlowP'), w = varyingProperty('vec4', 'vGlowW'), out = varyingProperty('vec4', 'vGlowOut'), land = varyingProperty('vec3', 'vGlowLand');
  g.setAttribute('position', new Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 3)); g.setIndex([0, 1, 2, 0, 2, 3]);
  g.setAttribute('spot', new InstancedBufferAttribute(new Float32Array(at), 4)); g.setAttribute('way', new InstancedBufferAttribute(new Float32Array(way), 3)); g.setAttribute('much', new InstancedBufferAttribute(new Float32Array(much), 1));
  g.setAttribute('lie', new InstancedBufferAttribute(new Float32Array(lie), 3));
  g.instanceCount = much.length;
  const put = shader<'mat4'>(`
fn putGlow(corner: vec3f, spot: vec4f, way: vec3f, much: f32, eye: vec3f, right: vec3f, up_: vec3f, ahead: vec3f, lens: vec2f, t: f32, mains: texture_2d<f32>, smooth_: sampler) -> mat4x4f {
  let up = textureSampleLevel(mains, smooth_, spot.xz * vec2f(${f(1 / W)}, ${f(1 / D)}) + 0.5, 0.0).r; let mid = nearest(spot.xyz, eye); let there = select(0.0, 1.0, up < 0.6 && distance(mid, eye) < 60.0);
  // A card over all the snow it reaches; for whoever stands on that, one before their eyes.
  let heart = mid + vec3f(way.x * 3.5, -1.2, way.y * 3.5); let far = distance(heart, eye); let close = far < 9.0;
  let from_ = select(heart, eye + ahead * 0.5, close); let wide = select(vec2f(7.5), lens * 0.505, close) * there;
  let q = from_ + right * corner.x * wide.x + up_ * corner.y * wide.y;
  return mat4x4f(vec4f(q, 0.0), vec4f(mid, much * flicker(t, spot.w) * (1.0 - smoothstep(0.1, 0.6, up)) * there), vec4f(way, 0.0), vec4f(0.0));
}`, [near, flicker]);
  m.vertexNode = Fn(() => {
    const a = put({ corner: positionGeometry, spot: attribute('spot', 'vec4'), way: attribute('way', 'vec3'), much: attribute('much', 'float'), eye: v.eye, right: v.right, up_: v.up, ahead: v.ahead, lens: v.lens, t: v.clock, mains: light.place.mains, smooth_: light.place.smooth_ }).toVar() as unknown as { element(i: number): { xyz: never } };
    p.assign(a.element(0).xyz); w.assign(a.element(1) as never); out.assign(a.element(2) as never); land.assign(attribute('lie', 'vec3'));
    return cameraProjectionMatrix.mul(cameraViewMatrix).mul(a.element(0).xyz);
  })();
  m.fragmentNode = shader(`
fn drawGlow(p: vec3f, w: vec4f, out_: vec4f, land: vec3f, eye: vec3f, clear: f32, air: vec3f) -> vec4f {
  let far = -log(max(clear, 0.0001)) / ${DISTANCE}; let there = eye + normalize(p - eye) * far; let to = there - w.xyz; let off = dot(to.xz, out_.xy);
  // Of what stands about one sees the side that is turned away from the window: only the ground has any.
  let lies = 1.0 - smoothstep(0.05, 0.17, there.y - (land.x + land.y * off + land.z * dot(to.xz, vec2f(out_.y, -out_.x))));
  if (out_.z > 0.5) { // What it stands on keeps its own shade.
    let d2 = dot(to, to) + 0.02; let foot = smoothstep(0.2, 0.55, length(to.xz)); return vec4f(vec3f(1.0, 0.36, 0.08) * w.w * max(-to.y, 0.0) / (d2 * sqrt(d2)) * 0.03 * lies * foot * exp(-air.x * far), 0.0);
  }
  if (off < 0.12 || far > 60.0 || lies <= 0.0) { return vec4f(0.0); }
  let d2 = dot(to, to) + 1.2; let leaves = off / sqrt(d2); let falls = 0.25 + 0.75 * max(-to.y, 0.0) / sqrt(d2);
  return vec4f(vec3f(1.0, 0.32, 0.06) * w.w * leaves * falls / d2 * 0.0055 * lies * (1.0 - smoothstep(25.0, 49.0, d2)) * exp(-air.x * far), 0.0);
}`)({ p, w, out_: out, land, eye: v.eye, clear: v.clear, air: v.air }) as never;
  m.transparent = true; m.depthTest = m.depthWrite = false; m.side = DoubleSide; m.blending = CustomBlending; m.blendSrc = OneFactor; m.blendDst = OneMinusSrcAlphaFactor;
  const mesh = new Mesh(g, m);
  mesh.frustumCulled = false; mesh.renderOrder = -1.5;
  return mesh;
}

/** Cloudy noise in two sizes that repeats both ways: large and soft, small and torn. */
function clouds(): DataTexture {
  const n = 128, out = new Uint8Array(n * n * 2), rand = seeded(61);
  [[[6, 1], [12, 0.45]], [[16, 1], [32, 0.6]]].forEach((layers, ch) => {
    const sum = new Float32Array(n * n);
    for (const [cells, weight] of layers) {
      const grid = Float32Array.from({ length: cells * cells }, rand), at = (x: number, y: number) => grid[((y + cells) % cells) * cells + ((x + cells) % cells)], ease = (u: number) => u * u * (3 - 2 * u);
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
        const gx = (x / n) * cells, gy = (y / n) * cells, i = Math.floor(gx), j = Math.floor(gy), u = ease(gx - i), v = ease(gy - j);
        sum[y * n + x] += weight * ((at(i, j) * (1 - u) + at(i + 1, j) * u) * (1 - v) + (at(i, j + 1) * (1 - u) + at(i + 1, j + 1) * u) * v);
      }
    }
    const total = layers.reduce((a, l) => a + l[1], 0);
    sum.forEach((v, i) => { out[i * 2 + ch] = Math.max(0, Math.min(255, ((v / total - 0.5) * 1.5 + 0.5) * 255)); });
  });
  const t = new DataTexture(out, n, n, RGFormat);
  t.wrapS = t.wrapT = RepeatWrapping; t.minFilter = t.magFilter = LinearFilter; t.needsUpdate = true;
  return t;
}

/**
 * What burns. A hearth fire is five sheets of flame one behind another, worked out for each pixel of the fireplace's opening: tongues that stand on the logs, swing, are torn off by the air that rushes up between them, blue where they
 * leave the wood. Sparks go up from it now and then. A candle's flame is one drop, dark round its wick. None of it hangs on any wire.
 */
export class Flames {
  readonly group = new Group();
  private owned: { dispose(): void }[] = [];
  private noise = clouds();
  /** Air that whoever walks by takes along. */
  private wake = new Vector3();
  private then = 0;

  constructor(private view: View, world: World) {
    this.owned.push(this.noise);
    const hearths: number[] = [], ways: number[] = [], candles: number[] = [], sparks: number[] = [], beside: number[] = [], p = new Vector3();
    for (const lot of world.head.lots) {
      const it = burningIn(world, lot);
      if (!it) continue;
      const c = Math.cos(lot.yaw), s = Math.sin(lot.yaw), put = (q: Vector3) => p.set(lot.x + q.x * c + q.z * s, lot.y + q.y, lot.z - q.x * s + q.z * c);
      for (const q of it.flames) {
        put(q.at);
        if (!q.fire) { candles.push(...p.toArray(), 0); continue; }
        const [fx, fz] = it.room.faces ?? [0, 1], wx = fx * c + fz * s, wz = -fx * s + fz * c, alive = q.much > 0.2 ? 1 : 0.12, off = alive === 1 ? -0.03 : 0.13;
        // The lamp hangs a hand before the opening of a fire that burns, and within the hearth where only embers are left.
        hearths.push(p.x + wx * off, p.y - 0.24, p.z + wz * off, q.seed); ways.push(wx, wz, alive);
        for (let i = 0; i < (alive === 1 ? 5 : 1); i++) { sparks.push(p.x + wx * (off - 0.16), p.y - 0.1, p.z + wz * (off - 0.16), (q.seed + i * 0.381) % 1); beside.push(-wz, wx); }
      }
    }
    // Those out in the yards: a jar on a step. The stove in the shelter has a door, and what shows through its slits is iron.
    for (const q of flamesOf(world, { x: 0, y: 0, z: 0 }, 0, true)) {
      if (!q.fire) candles.push(...q.at.toArray(), 1);
      else if (q.much > 1) { const [x, y, z] = q.at.toArray(); hearths.push(x, y - 0.2, z, q.seed); ways.push(0, 0, 1); for (let i = 0; i < 9; i++) { sparks.push(x, y + 0.1, z, (q.seed + i * 0.381) % 1); beside.push(Math.cos(i * 0.7), Math.sin(i * 0.7)); } }
    }
    if (hearths.length) this.group.add(this.hearths(hearths, ways), this.sparks(sparks, beside));
    if (candles.length) this.group.add(this.candles(candles));
  }

  private mesh(corners: number[], each: Record<string, [number[], number]>, m: NodeMaterial): Mesh {
    const g = new InstancedBufferGeometry();
    g.setAttribute('position', new Float32BufferAttribute(corners, 3)); g.setIndex([0, 1, 2, 0, 2, 3]);
    for (const [name, [list, size]] of Object.entries(each)) { g.setAttribute(name, new InstancedBufferAttribute(new Float32Array(list), size)); g.instanceCount = list.length / size; }
    // Light on light. What lies behind keeps its distance, by which the air is worked out; and glass, frost and all, comes over it.
    m.transparent = true; m.depthWrite = false; m.side = DoubleSide; m.blending = CustomBlending; m.blendSrc = OneFactor; m.blendDst = OneMinusSrcAlphaFactor; m.blendSrcAlpha = ZeroFactor; m.blendDstAlpha = OneFactor;
    const mesh = new Mesh(g, m);
    mesh.frustumCulled = false; mesh.renderOrder = 7;
    this.owned.push(g, m);
    return mesh;
  }

  /** The opening of each fireplace, and behind it the fire. */
  private hearths(at: number[], ways: number[]): Mesh {
    const { view: v, noise } = this, m = new NodeMaterial(), tile = texture(noise), q = varyingProperty('vec4', 'vFireQ'), eye = varyingProperty('vec4', 'vFireEye');
    const put = shader<'mat4'>(`
fn putFire(corner: vec3f, spot: vec4f, way: vec3f, eye: vec3f, tele: f32) -> mat4x4f {
  let foot = nearest(spot.xyz, eye); let to = eye - foot;
  // One in the open has no wall behind it: it is the same from every side, and larger.
  let open_ = dot(way.xy, way.xy) < 0.01; let face = select(way.xy, normalize(to.xz + vec2f(1e-4, 0.0)), open_); let big = select(1.0, 1.3, open_); let right = vec3f(face.y, 0.0, -face.x);
  // Seen from before it, and no further than one can tell it from a lamp.
  let there = select(0.0, 1.0, dot(to.xz, face) > 0.0 && length(to) < 60.0 * tele);
  let x = corner.x * 0.42 * there; let y = corner.y * 0.68 * there;
  return mat4x4f(vec4f(foot + right * x * big + vec3f(0.0, y * big, 0.0), spot.w), vec4f(x, y, 0.0, way.z), vec4f(vec3f(dot(to, right), to.y, dot(to.xz, face)) / big, length(to)), vec4f(0.0));
}`, [near]);
    m.vertexNode = Fn(() => {
      const a = put({ corner: positionGeometry, spot: attribute('spot', 'vec4'), way: attribute('way', 'vec3'), eye: v.eye, tele: v.tele }).toVar() as unknown as { element(i: number): { xyz: never; w: never } };
      q.assign(a.element(1) as never); (q as unknown as { z: { assign(x: unknown): void } }).z.assign(a.element(0).w); eye.assign(a.element(2) as never);
      return cameraProjectionMatrix.mul(cameraViewMatrix).mul(a.element(0).xyz);
    })();
    m.fragmentNode = shader(`
fn drawFire(q: vec4f, eye: vec4f, t: f32, tile: texture_2d<f32>, smp: sampler) -> vec4f {
  // Right, up, and out of the wall. A ray through the opening, met by one sheet after another.
  let from_ = vec3f(q.xy, 0.0); let ray = from_ - eye.xyz; let seed = q.z; let alive = q.w; let blow = flicker(t, seed);
  var sum = vec3f(0.0);
  for (var k = 0; k < 5; k++) {
    let f = f32(k); let back = 0.055 + 0.05 * f; let p = from_ + ray * (back / max(-ray.z, 0.05));
    // Those in front lick up before the logs, those behind stand on them.
    let foot = 0.055 + 0.03 * f; let y = p.y - foot; if (y < 0.0 || abs(p.x) > 0.36) { continue; }
    let s = seed * 7.0 + f * 1.37; let T = t * (0.94 + 0.05 * f) + s * 9.0;
    // The air rushes up, faster the higher, and takes them along: broad swings first, small ones on top of them.
    let large = textureSampleLevel(tile, smp, vec2f(p.x * 0.8 + s, y * 0.62 - T * 0.42), 0.0).x - 0.5;
    let small = textureSampleLevel(tile, smp, vec2f(p.x * 1.5 + large * 0.35 + s * 1.7, y * 0.75 - T * 0.95), 0.0).y - 0.5;
    let x = p.x + large * 0.42 * smoothstep(0.0, 0.34, y) + small * 0.13 * smoothstep(0.02, 0.2, y);
    var field = -1.0; var up = 1.0;
    for (var i = 0; i < 3; i++) {
      let a = f32(i) + 3.0 * f; let own = fract(a * 0.618 + seed);
      // Each lives by itself: it grows, stands for a while and sinks back into the coals.
      let life = 0.62 + 0.3 * sin(T * (0.9 + 0.5 * own) + a * 2.4) + 0.16 * sin(T * (3.1 + 1.3 * own) + a * 5.1);
      let tall = mix(0.1 * max(0.0, life * 2.2 - 1.5), mix(0.2, 0.5, smoothstep(0.0, 3.0, f) * (0.55 + 0.45 * own)) * life * blow, step(0.5, alive)) + 0.004;
      let v = y / tall; if (v > 1.05) { continue; }
      let c = (f32(i) - 1.0) * 0.17 + (own - 0.5) * 0.11; let wide = mix(0.045, 0.075, own) * mix(0.55, 1.0, step(0.5, alive));
      let r = wide * (0.35 + 1.75 * v) * max(1.0 - v, 0.0) * 1.35 + 0.0004;
      let here = 1.0 - abs(x - c * (1.0 - 0.35 * v)) / r - 0.35 * v;
      if (here > field) { field = here; up = v; }
    }
    // Torn off toward its tip: what is gone lets the dark through, and what is left goes up alone.
    field -= smoothstep(0.35, 1.05, up) * (small * 1.6 + 0.35);
    if (field <= 0.0) { continue; }
    let body = smoothstep(0.0, 0.3, field); let edge = exp(-pow((field - 0.16) / 0.13, 2.0));
    // Hot in its belly, where it is straw yellow; orange as it thins; red at the last.
    let heat = clamp(field * 1.05 * (1.12 - 0.95 * up) + 0.1 * edge, 0.0, 1.0);
    let hue = mix(mix(vec3f(1.0, 0.13, 0.012), vec3f(1.0, 0.3, 0.035), smoothstep(0.02, 0.3, heat)), vec3f(1.0, 0.56, 0.17), smoothstep(0.28, 0.85, heat));
    sum += hue * body * (0.14 + 0.85 * heat + 0.26 * edge) * (0.85 + 0.9 * small) * (1.0 - 0.55 * smoothstep(0.5, 1.1, up)) * smoothstep(0.0, 0.13, y) * (0.62 + 0.38 * smoothstep(0.05, 0.25, y));
    // Where it leaves the wood it burns blue, and hardly shows.
    sum += vec3f(0.04, 0.1, 0.5) * mix(0.02, 0.035, step(0.5, alive)) * body * smoothstep(0.0, 0.012, y) * exp(-y * y * 1100.0);
  }
  return vec4f(sum * 0.045 * blow, 0.0);
}`, [flicker])({ q, eye, t: v.clock, tile, smp: sampler(tile) }) as never;
    return this.mesh([-1, 0, 0, 1, 0, 0, 1, 1, 0, -1, 1, 0], { spot: [at, 4], way: [ways, 3] }, m);
  }

  /** A crack in the wood, and something goes up the chimney. Each has its own time, and mostly nothing to do. */
  private sparks(at: number[], beside: number[]): Mesh {
    const { view: v } = this, m = new NodeMaterial(), c = varyingProperty('vec4', 'vSparkC');
    const put = shader<'mat4'>(`
fn putSpark(corner: vec3f, spot: vec4f, side: vec2f, eye: vec3f, right: vec3f, up: vec3f, t: f32, pixel: f32) -> mat4x4f {
  let every = 5.0 + 6.0 * spot.w; let n = t / every + spot.w * 17.0; let dice = fract(sin(vec3f(1.0, 2.0, 3.0) * (floor(n) * 12.9898 + spot.w * 78.233)) * 43758.5453);
  // It leaves fast, is slowed, and rises with the hot air; for a second or so it lives.
  let age = fract(n) * every - dice.x * every * 0.6; let life = 0.55 + 0.7 * dice.y; let k = age / life; let foot = nearest(spot.xyz, eye);
  let on = step(0.0, k) * step(k, 1.0) * step(length(foot - eye), 14.0);
  let away = (dice.z - 0.5) * 0.3 + (dice.x - 0.5) * 0.36 * (1.0 - exp(-3.0 * max(age, 0.0))) + 0.025 * sin(age * 13.0 + dice.y * 6.0);
  let p = foot + vec3f(side.x * away, 0.03 + 0.5 * k * (0.7 + 0.6 * dice.y), side.y * away);
  let far = distance(p, eye); let r = max(0.0022, 0.9 * pixel * far);
  return mat4x4f(vec4f(p + (right * corner.x + up * corner.y) * r * 2.0 * on, on), vec4f(corner.xy, (1.0 - k) * (0.0022 / r) * (0.0022 / r), 1.0 - k), vec4f(0.0), vec4f(0.0));
}`, [near]);
    m.vertexNode = Fn(() => {
      const a = put({ corner: positionGeometry, spot: attribute('spot', 'vec4'), side: attribute('side', 'vec2'), eye: v.eye, right: v.right, up: v.up, t: v.clock, pixel: this.pixel() }).toVar() as unknown as { element(i: number): { xyz: never } };
      c.assign(a.element(1) as never);
      return cameraProjectionMatrix.mul(cameraViewMatrix).mul(a.element(0).xyz);
    })();
    m.fragmentNode = shader('fn drawSpark(c: vec4f) -> vec4f { return vec4f(mix(vec3f(1.0, 0.12, 0.01), vec3f(1.0, 0.42, 0.08), c.w) * exp(-3.5 * dot(c.xy, c.xy)) * c.z * 0.5, 0.0); }')({ c }) as never;
    return this.mesh([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], { spot: [at, 4], side: [beside, 2] }, m);
  }

  /** One drop of light each, on a card that turns with whoever looks, and the air round it that it lights. */
  private candles(at: number[]): Mesh {
    const { view: v } = this, m = new NodeMaterial(), q = varyingProperty('vec4', 'vWaxQ'), w = varyingProperty('vec4', 'vWaxW'), wake = uniform(this.wake).onFrameUpdate(() => { this.stir(); return undefined as never; });
    const put = shader<'mat4'>(`
fn putCandle(corner: vec3f, spot: vec4f, eye: vec3f, wake: vec3f, gale: vec3f, t: f32, tele: f32, pixel: f32) -> mat4x4f {
  let foot = nearest(spot.xyz, eye) - vec3f(0.0, 0.021, 0.0); let to = foot.xz - eye.xz; let d = max(length(to), 0.05); let across = vec3f(-to.y, 0.0, to.x) / d; let own = fract(spot.x * 0.73 + spot.z * 0.37);
  let there = select(0.0, 1.0, d < 45.0 * tele);
  // It stands still for a while, then shivers, and leans from whoever goes by; in its jar out of doors it never quite rests.
  let restless = smoothstep(0.35, 0.95, sin(t * 0.41 + own * 40.0) * sin(t * 0.23 + own * 17.0)) * 0.6 + 0.35 * spot.w;
  let lean = 0.1 * sin(t * 1.1 + own * 30.0) + restless * 0.5 * sin(t * 9.7 + own * 9.0) * sin(t * 3.3) + dot(wake * exp(-d * d * 0.5) + gale * 0.25 * spot.w, across);
  let r = max(0.09, 7.0 * pixel * d);
  return mat4x4f(vec4f(foot + across * corner.x * r * there + vec3f(0.0, 0.016 + corner.y * r * there, 0.0), own), vec4f(corner.x * r, 0.016 + corner.y * r, clamp(lean, -1.2, 1.2), 1.0 - 0.22 * restless * (0.5 + 0.5 * sin(t * 7.9 + own * 5.0))), vec4f(pixel * d, own, 0.0, 0.0), vec4f(0.0));
}`, [near]);
    m.vertexNode = Fn(() => {
      const a = put({ corner: positionGeometry, spot: attribute('spot', 'vec4'), eye: v.eye, wake, gale: v.gale, t: v.clock, tele: v.tele, pixel: this.pixel() }).toVar() as unknown as { element(i: number): { xyz: never } };
      q.assign(a.element(1) as never); w.assign(a.element(2) as never);
      return cameraProjectionMatrix.mul(cameraViewMatrix).mul(a.element(0).xyz);
    })();
    m.fragmentNode = shader(`
fn drawCandle(q: vec4f, w: vec4f, t: f32) -> vec4f {
  let tall = 0.044 * q.w * (1.0 + 0.05 * sin(t * 2.3 + w.y * 20.0)); let v = q.y / tall;
  // From some way off it is a spark no thinner than a pixel, and as much dimmer as that makes it larger.
  let thin = 0.55 * w.x; let x = q.x - q.z * 0.014 * max(v, 0.0) * max(v, 0.0);
  let shape = 0.0066 * sqrt(clamp(v * 3.4 + 0.12, 0.0, 1.0)) * pow(clamp(1.0 - v, 0.0, 1.0), 0.62) * 1.25; let r = shape + thin;
  let inside = exp(-pow(abs(x) / max(r, 1e-4), 2.6) * 1.6) * smoothstep(-0.12 - 14.0 * thin, 0.04, v) * (1.0 - smoothstep(0.93, 1.06 + 14.0 * thin, v)) * (0.0052 / (0.0052 + thin));
  // Dark and clear round the wick, straw and white above it, amber where it ends; a blue cup holds it from below.
  let wick = exp(-pow(x / 0.0024, 2.0)) * exp(-pow((v - 0.13) / 0.15, 2.0)); let hot = smoothstep(0.1, 0.42, v);
  let hue = mix(vec3f(1.0, 0.42, 0.075), vec3f(1.0, 0.68, 0.3), hot * (1.0 - smoothstep(0.55, 1.0, v)));
  var sum = hue * inside * (0.35 + 0.65 * hot) * (1.0 - 0.75 * wick) * 0.17 + vec3f(0.04, 0.13, 0.6) * inside * (1.0 - smoothstep(0.02, 0.3, v)) * 0.03;
  // The eye's own halo, and the warm air's.
  let far = length(vec2f(q.x, q.y - 0.02)); let edge = 1.0 - smoothstep(0.055, 0.088, far);
  sum += vec3f(1.0, 0.36, 0.07) * (0.0022 * exp(-far * 30.0) + 0.00011 / (0.0004 + far * far) * 0.0011) * edge * q.w * step(thin, 0.006);
  return vec4f(sum, 0.0);
}`)({ q, w, t: v.clock }) as never;
    return this.mesh([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], { spot: [at, 4] }, m);
  }

  /** How much of a metre one pixel is wide, a metre off. */
  private pixel(): unknown { const { lens, pixels } = this.view as unknown as Record<string, { y: { div(n: unknown): unknown } }>; return lens.y.div(pixels.y); }

  private stir(): void {
    const { wake } = this, now = this.view.clock.value, dt = now - this.then, w = this.view.walk.value;
    this.then = now;
    if (dt <= 0 || dt > 0.5) return;
    const k = 1 - Math.exp(-dt * 3);
    wake.x += (w.x - wake.x) * k; wake.z += (w.z - wake.z) * k;
  }

  dispose(): void { for (const d of this.owned) d.dispose(); }
}
