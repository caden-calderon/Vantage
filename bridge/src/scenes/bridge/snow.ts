import {
  AddEquation, BufferAttribute, BufferGeometry, type ComputeNode, CustomBlending, DoubleSide, IndirectStorageBufferAttribute, Matrix4, Mesh, NodeMaterial,
  type Node, OneFactor, OneMinusSrcAlphaFactor, type PerspectiveCamera, Scene, StorageBufferAttribute, type Texture, type WebGPURenderer,
} from 'three/webgpu';
import { Fn, If, atomicAdd, instanceIndex, sampler, screenUV, storage, texture, uint, uniform, varyingProperty, vertexIndex } from 'three/tsl';
import { shader } from '../../core/shader';
import { FIRE_HUE, FIRE_X, FIRE_Y, fireAt } from './fires';
import { BAY, HALF_WIDTH, RAIL_TOP } from './layout';
import { deckH, glowAt } from './light';
import { INKS, ink4, moodAt, tint } from './moods';
import { awake } from './strange';
import type { View } from './view';
import { curtains, swirl } from './weather';

/**
 * Three depths of snow, far to near so near flakes cover far ones: the side of the box each repeats in (metres, divides
 * WRAP), how far out it is seen, smallest and largest flake across, and its share of all flakes. Small flakes are only
 * drawn close by; at a distance they are part of the haze.
 */
const DEPTHS = [
  { box: 30, reach: 19.5, size: [0.006, 0.016], share: 0.46 },
  { box: 15, reach: 9.7, size: [0.0036, 0.014], share: 0.46 },
  { box: 6.25, reach: 4.05, size: [0.0022, 0.012], share: 0.08 },
];
/** Room for this share of the flakes. About one in ten is in the picture; a very wide window shows more. */
const SEEN = 0.3;
const list = (f: (d: (typeof DEPTHS)[number]) => number) => `array<f32, 3>(${DEPTHS.map((d) => f(d).toFixed(4)).join(', ')})`;

/** Falling snow: a pure function of time, so any moment can be drawn again. `scene` is drawn in its own pass, over the solids. */
export class Snowfall {
  readonly scene = new Scene();
  private owned: { dispose(): void }[] = [];
  private seen = uniform(new Matrix4());
  private sift: ComputeNode;
  /** What to draw of each depth, as the GPU reads it: corners, copies, first corner, first flake, 0. */
  private orders: IndirectStorageBufferAttribute;

  constructor(count: number, v: View & { clear: Node<'float'>; wake: Node<'vec3'>; flow: Node<'float'>; fires: Node; burning: Node<'float'> }, clumps: Texture, cloud: Node) {
    const ends = DEPTHS.map((_, i) => Math.round(count * DEPTHS.slice(0, i + 1).reduce((sum, d) => sum + d.share, 0)));
    // Most flakes are out of sight. Each is worked out once, before drawing, and only those in the picture are kept, a list for each depth.
    const starts = ends.map((_, i) => Math.round((i ? ends[i - 1] : 0) * SEEN)), room = Math.round(count * SEEN);
    const kept = new StorageBufferAttribute(room * 3, 4);
    this.orders = new IndirectStorageBufferAttribute(new Uint32Array(starts.flatMap((s) => [0, 1, 0, s * 4, 0])), 1);
    const g = new BufferGeometry(), most = Math.max(...starts.map((s, i) => (starts[i + 1] ?? room) - s)), index = new Uint32Array(most * 6);
    for (let i = 0; i < most; i++) index.set([i * 4, i * 4 + 1, i * 4 + 2, i * 4 + 2, i * 4 + 1, i * 4 + 3], i * 6);
    g.setIndex(new BufferAttribute(index, 1));
    g.setIndirect(this.orders, starts.map((_, i) => i * 20));

    // Each flake has a fixed home in the moving air, repeated every box. The box hangs in front of the eye, where it is
    // seen, and flakes fade by their distance alone, so walking and turning never make one appear.
    const flake = shader<'mat4'>(`
fn flake(id: u32, eye: vec3f, ahead: vec3f, drift: vec3f, gale: vec3f, walk: vec3f, t: f32, air: vec3f, seen: mat4x4f, tall: f32, screen: vec2f, stage: f32, wave: vec3f, wake: vec3f, flow: f32, amount: f32, fires: texture_2d<f32>, burning: f32, inks: texture_2d<f32>, inkS: sampler, cloud: texture_3d<f32>, cloudS: sampler) -> mat4x4f {
  let nothing = mat4x4f(vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0));
  let layer = select(select(0, 1, id >= ${ends[0]}u), 2, id >= ${ends[1]}u);
  var h = vec4u(id, id ^ 0x9e3779b9u, id + 0x7f4a7c15u, id * 3u) * 1664525u + 1013904223u;
  h += h.yzxy * h.wxyz; h ^= h >> vec4u(16u); h += h.yzxy * h.wxyz;
  let seed = vec4f(h >> vec4u(8u)) / 16777216.0;
  var boxes = ${list((d) => d.box)}; var reaches = ${list((d) => d.reach)};
  var least = ${list((d) => d.size[0])}; var most = ${list((d) => d.size[1])};
  let box = boxes[layer]; let reach = reaches[layer];
  let r1 = fract(seed.w * 37.0); let r2 = fract(seed.z * 91.7); let r3 = fract(seed.x * 57.3); let r4 = fract(seed.y * 73.1);
  // Big flakes are rare, and fall a little faster.
  let across = mix(least[layer], most[layer], r2 * r2 * r2);
  let pace = vec3f(0.8 + 0.4 * r1, 0.78 + 0.25 * r3 + 22.0 * across, 0.8 + 0.4 * r1);
  let turn = seed.xyz * 6.2831853; let beat = vec3f(1.7, 2.3, 1.9) + 2.6 * vec3f(r3, r4, r1);
  let sway = vec3f(0.11, 0.05, 0.11) * (0.4 + r4);
  // Less the push the air gives near the eye, so the box surrounds where its flakes really end up.
  var centre = eye + ahead * reach * 0.64;
  if (layer == 2) { centre -= swirl(eye, t); }
  let home = seed.xyz * box + drift * pace;
  let base = centre + (fract((home - centre) / box + 0.5) - 0.5) * box;
  let shutter = 0.0125 * mix(0.4, 1.0, smoothstep(0.4, 5.0, length(base - eye)));
  let rough = seen * vec4f(base, 1.0);
  if (rough.w < -0.8 || abs(rough.x) > rough.w + 2.4 || abs(rough.y) > rough.w + 2.8) { return nothing; }
  let at = base + swirl(base, t) + sway * sin(t * beat + turn);
  let moved = gale * pace * shutter;
  let was = base - moved + swirl(base - moved, t - shutter * flow) + sway * sin((t - shutter * flow) * beat + turn);
  let a = seen * vec4f(at, 1.0);
  // Where it was when the shutter opened, as seen from where the eye was then.
  let b = seen * vec4f(was + walk * shutter, 1.0);
  let to = at - eye; let d = length(to);
  if (a.w < 0.16 || b.w < 0.1 || d > reach || abs(a.x) > a.w * 1.15 + 0.1 || abs(a.y) > a.w * 1.15 + 0.1) { return nothing; }

  let rel = abs(base - centre) / box;
  var there = (1.0 - smoothstep(0.7, 1.0, d / reach)) * (1.0 - smoothstep(0.42, 0.5, max(rel.x, max(rel.y, rel.z)))) * smoothstep(0.25, 0.9, d);
  there *= smoothstep(-0.12, 0.12, curtains(base, drift, d, cloud, cloudS) * 0.8 * amount - fract(seed.w * 7.31));
  // Sheltered air behind each railing: only some of the snow gets there.
  let y = at.y - deckH(at.z);
  let shelter = exp(-max(0.0, ${HALF_WIDTH.toFixed(2)} - abs(at.x)) * 0.9) * step(abs(at.x), ${HALF_WIDTH.toFixed(2)}) * (1.0 - smoothstep(${(RAIL_TOP * 0.6).toFixed(2)}, ${(RAIL_TOP * 1.5).toFixed(2)}, y));
  there *= 1.0 - shelter * smoothstep(0.25, 0.35, r3);
  if (there < 0.004) { return nothing; }

  let scale = screen.y / tall;
  let real = 0.5 * across * scale / a.w;
  let blur = 0.006 * max(0.0, 1.0 / d - 0.5) * scale;
  let r = max(real * 1.2, 1.15) + blur;
  let pa = a.xy / a.w * screen; let pb = b.xy / b.w * screen;
  let travel = pa - pb; let long = length(travel);
  let dir = select(vec2f(0.0, 1.0), travel / max(long, 1e-4), long > 1e-3);
  let half = 0.5 * long / r;

  // Facets catch the lamps now and then as it tumbles.
  // Only far enough off to be a sparkle: up close the same thing is a flash in the face.
  let sparkle = smoothstep(1.6, 4.5, d);
  let glint = 0.28 + mix(0.35, 1.5, sparkle) * r4 * r4 * r4 + 2.2 * pow(max(0.0, sin(t * (4.0 + 9.0 * r1) + turn.x)), 10.0) * r3 * sparkle;
  let mood = moodAt(at.z, stage, wave);
  let light = glowAt(at, to / d, air * vec3f(1.0, 0.75, 0.14), ink4(mood, ${INKS.indexOf('glow')}.0, inks, inkS) * vec4f(1.0, 1.0, 1.0, 0.6)) * glint * awake(at.z, wake);
  // Close to a fire it is that which lights them.
  var warm = 0.0;
  if (burning > 0.0) {
    let k = floor(at.z * ${(1 / BAY).toFixed(8)} - 0.5); let s = sign(at.x);
    let o = at - vec3f(${FIRE_X.toFixed(3)} * s, deckH(at.z) + ${FIRE_Y.toFixed(3)}, (k + 1.0) * ${BAY.toFixed(8)});
    warm = fireAt(k, s, fires) / (dot(o, o) + 0.05) * glint * 0.12;
  }
  // A little kinder to small ones than their area, as a camera's sharpening is.
  // Near the lens a flake is a soft ghost, there for a frame or two.
  let ghost = mix(0.5, 1.0, smoothstep(0.5, 2.2, d));
  let cover = min(1.0, 1.7 * pow(real / r, 1.5)) * there * ghost * exp(-air.x * d);
  return mat4x4f(vec4f(0.5 * (pa + pb), dir), vec4f(light, cover, d, r), vec4f(half, seed.y, blur / r, floor(mood * 256.0) + min(warm / (1.0 + warm), 0.99)), vec4f(f32(layer) + 1.0, 0.0, 0.0, 0.0));
}`, [awake, curtains, deckH, fireAt, glowAt, ink4, moodAt, swirl]);

    const orders = storage(this.orders, 'uint').toAtomic(), list3 = storage(kept, 'vec4');
    this.sift = Fn(() => {
      const f = flake({
        id: instanceIndex, eye: v.eye, ahead: v.ahead, drift: v.drift, gale: v.gale, walk: v.walk, t: v.time, air: v.air,
        seen: this.seen, tall: v.lens.y, screen: v.pixels, ...v.moods.place, wake: v.wake, flow: v.flow, amount: v.snowfall, fires: v.fires, burning: v.burning, ...v.moods.paints, cloud, cloudS: sampler(cloud as never),
      }).toVar() as unknown as { element(i: number): Node<'vec4'> };
      starts.forEach((start, i) => If(f.element(3).x.equal(i + 1), () => {
        const slot = atomicAdd(orders.element(uint(i * 5)), uint(6)).div(6).toVar() as unknown as Node<'uint'>;
        If(slot.lessThan(uint((starts[i + 1] ?? room) - start)), () => {
          const at = slot.add(uint(start)).mul(3);
          for (let k = 0; k < 3; k++) list3.element(at.add(uint(k))).assign(f.element(k));
        }).Else(() => { atomicAdd(orders.element(uint(i * 5)), uint(0xfffffffa)); });
      }));
    })().compute(count).setName('Snow in sight');

    // Two triangles a flake, stretched the way it moved.
    const place = shader<'mat4'>(`
fn place(corner: u32, mid: vec4f, lit: vec4f, form: vec4f, screen: vec2f) -> mat4x4f {
  let c = vec2f(f32(corner & 1u), f32((corner >> 1u) & 1u)) * 2.0 - 1.0;
  let p = mid.xy + mid.zw * c.y * lit.w * (1.0 + form.x) + vec2f(-mid.w, mid.z) * c.x * lit.w;
  return mat4x4f(vec4f(p / screen, 0.0, 1.0), lit, vec4f(c.x, c.y * (1.0 + form.x), form.xy), vec4f(form.z, form.w, 0.0, 0.0));
}`);
    const hue = shader<'vec3'>(`fn hue() -> vec3f { return ${FIRE_HUE}; }`)({});
    const flakes = storage(kept, 'vec4').toReadOnly();
    const lit = varyingProperty('vec4', 'vFlakeLit'), shape = varyingProperty('vec4', 'vFlakeShape'), soft = varyingProperty('float', 'vFlakeSoft'), ink = varyingProperty('vec3', 'vFlakeInk');
    const m = new NodeMaterial();
    m.vertexNode = Fn(() => {
      const at = vertexIndex.div(4).mul(3).toVar();
      const f = place({ corner: vertexIndex, mid: flakes.element(at), lit: flakes.element(at.add(1)), form: flakes.element(at.add(2)), screen: v.pixels }).toVar() as unknown as { element(i: number): Node<'vec4'> };
      lit.assign(f.element(1));
      shape.assign(f.element(2));
      soft.assign(f.element(3).x);
      // Two lights in one number: the mood in 256ths, and what a fire adds.
      const both = f.element(3).y, w = both.fract(), warm = w.div(w.oneMinus());
      const sum = lit.x.add(warm).max(1e-5);
      ink.assign((tint({ mood: both.floor().div(256), row: 2, ...v.moods.paints }) as never as Node<'vec3'>).mul(lit.x).add(hue.mul(warm)).div(sum));
      lit.x.assign(sum);
      return f.element(0);
    })() as never;
    const art = texture(clumps);
    m.fragmentNode = shader(`
fn drawFlake(lit: vec4f, shape: vec4f, soft: f32, lamp: vec3f, power: f32, clear: f32, snow: vec4f, flash: vec3f, toward: vec3f, uv: vec2f, right: vec3f, up: vec3f, ahead: vec3f, lens: vec2f, art: texture_2d<f32>, artS: sampler) -> vec4f {
  let behind = -log(max(clear, 0.0001)) / 0.02;
  if (lit.z > behind + 0.05) { return vec4f(0.0); }
  let half = shape.z; let r = lit.w;
  // A smear: what a flake too small or too fast to make out leaves behind.
  let e = max(0.0, abs(shape.y) - half);
  // Lopsided and uneven along its length, never a clean capsule.
  let odd = shape.w * 61.0; let rough = smoothstep(1.4, 3.0, r) * (1.0 - soft);
  let side = shape.x * (1.0 + rough * (0.42 + 0.3 * sin(shape.y * 2.3 + odd) + 0.22 * sin(shape.y * 5.1 - odd * 1.7))) + rough * 0.24 * sin(shape.y * 1.7 + odd * 2.3);
  let edge = max(0.0, 1.0 - side * side - e * e);
  let along = shape.y / (1.0 + half);
  let taper = max(0.0, 1.0 - 0.45 * abs(along) - 0.4 * rough * along * sin(odd * 3.1)) * (1.0 + 0.3 * rough * sin(shape.y * 3.3 + odd * 1.3));
  let smear = edge * edge * taper * 1.5 / (1.0 + 1.27 * half);
  // Its own ragged shape, turning while the shutter is open.
  let detail = smoothstep(1.7, 3.2, r) * (1.0 - smoothstep(1.6, 3.4, half)) * (1.0 - smoothstep(0.75, 0.97, soft));
  var a = smear;
  if (detail > 0.0) {
    let pick = floor(shape.w * 16.0); let cell = vec2f(pick % 4.0, floor(pick / 4.0));
    let level = clamp(log2(26.0 / r) + 0.6 * half, 0.0, 5.0);
    let fuzz = clamp(max(level, 3.6 * soft), 0.0, 4.0);
    var sum = 0.0;
    for (var i = 0; i < 6; i++) {
      let o = (f32(i) / 5.0 * 2.0 - 1.0) * half;
      let spin = shape.w * 97.0 + 0.25 * f32(i);
      let c = cos(spin); let s = sin(spin);
      let q = vec2f(shape.x, shape.y - o) * 0.72;
      let uv = vec2f(c * q.x - s * q.y, (s * q.x + c * q.y) * (1.1 + 0.3 * sin(spin * 1.7))) * 0.5 + 0.5;
      let inside = step(max(abs(uv.x - 0.5), abs(uv.y - 0.5)), 0.49);
      sum += textureSampleLevel(art, artS, (cell + clamp(uv, vec2f(0.03), vec2f(0.97))) * 0.25, fuzz).x * inside;
    }
    a = mix(smear, min(1.0, sum / 6.0 * 1.5) * smoothstep(0.0, 0.25, edge), detail);
  }
  a = clamp(a * lit.y * snow.w, 0.0, 1.0);
  let bright = snow.x * lit.x / (1.0 + 0.3 * lit.x);
  var struck = vec3f(0.0);
  if (flash.b > 0.0) {
    // Snow sends most light on nearly the way it came: flakes between here and the lightning blaze, those across from it only show.
    let q = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0) * lens;
    let near = dot(normalize(ahead + right * q.x + up * q.y), toward) - 1.0;
    struck = flash * (0.75 + 2.2 * exp(near * 4.0));
  }
  return vec4f((lamp * power * bright + struck) * a, a * snow.y);
}`)({ lit, shape, soft, lamp: ink, power: v.power, clear: v.clear, snow: v.snow, flash: v.storm.flash, toward: v.storm.toward, uv: screenUV, right: v.right, up: v.up, ahead: v.ahead, lens: v.lens, art, artS: sampler(art) }) as never;
    m.transparent = true;
    m.depthTest = false;
    m.depthWrite = false;
    m.blending = CustomBlending;
    m.blendEquation = AddEquation;
    m.blendSrc = OneFactor;
    m.blendDst = OneMinusSrcAlphaFactor;
    m.side = DoubleSide;
    const mesh = new Mesh(g, m);
    mesh.frustumCulled = false;
    // Sifted only now, with the solids already on their way: done first, the GPU would finish at once and wait for them.
    mesh.onBeforeRender = (renderer, _scene, camera) => this.update(renderer as unknown as WebGPURenderer, camera as PerspectiveCamera);
    this.scene.add(mesh);
    this.owned = [g, m, this.sift, kept, this.orders];
  }

  /** Find the flakes in the picture. */
  private update(renderer: WebGPURenderer, camera: PerspectiveCamera): void {
    this.seen.value.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    // Sends the empty orders again.
    this.orders.needsUpdate = true;
    renderer.compute(this.sift);
  }

  dispose(): void { for (const d of this.owned) d.dispose(); }
}
