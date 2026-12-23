import { AddEquation, BufferAttribute, BufferGeometry, CustomBlending, DataTexture, DoubleSide, HalfFloatType, DataUtils, InstancedBufferAttribute, InstancedMesh, CylinderGeometry, IcosahedronGeometry, LatheGeometry, Matrix4, NearestFilter, type Node, NodeMaterial, OneFactor, RGFormat, TorusGeometry, Vector2, Vector3 } from 'three/webgpu';
import { attribute, cameraProjectionMatrix, cameraViewMatrix, positionGeometry, sampler, texture, uniform, varying, vec4 } from 'three/tsl';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { seeded } from '../../core/random';
import { shader } from '../../core/shader';
import { postAt } from './bays';
import { BAY, WRAP, deckHeight } from './layout';
import type { View } from './view';

/** Small fires in iron bowls at the railing's foot, midway between two posts: how far out, and how high the flame's middle is. The stone's light from them is baked for this place: FIRE in tools/lights.py. */
export const FIRE_X = 3.06, FIRE_Y = 0.27;
/** What one of them throws on a white surface a metre off. */
const HUE = [1, 0.36, 0.06].map((v) => v * 0.24);
export const FIRE_HUE = `vec3f(${HUE.map((v) => v.toFixed(4)).join(', ')})`;

const COUNT = Math.round(WRAP / BAY), REACH = 40, MOST = 40;
/** Which bays have one, on which side: every few, now left, now right, never quite regular. */
const SPOTS = (() => {
  const rand = seeded(41), out: { b: number; side: number }[] = [];
  let side = 1;
  for (let b = 1; b < COUNT - 1; b += 1 + Math.floor(rand() * 2.4)) { out.push({ b, side }); if (rand() < 0.8) side = -side; }
  return out;
})();

/** How strongly the fires in a bay burn now, right and left; 0 where there is none. */
const firesAt = shader<'vec2'>(`
fn firesAt(b: f32, fires: texture_2d<f32>) -> vec2f { return textureLoad(fires, vec2i(i32(b - ${COUNT}.0 * floor(b / ${COUNT}.0)), 0), 0).xy; }`);

/** The same on one side. */
export const fireAt = shader<'float'>(`
fn fireAt(b: f32, side: f32, fires: texture_2d<f32>) -> f32 {
  let both = firesAt(b, fires);
  return select(both.x, both.y, side < 0.0);
}`, [firesAt]);

/** Fires on the deck's snow, times FIRE_HUE. rise, ends: as the deck measures them, the steepest thing standing toward +x and -x, and along the bridge. */
export const fireLight = shader<'float'>(`
fn fireLight(q: vec2f, n: vec3f, rise: vec2f, ends: f32, fires: texture_2d<f32>) -> f32 {
  let b = floor(q.y * ${(1 / BAY).toFixed(8)} - 0.5);
  var sum = 0.0;
  for (var i = 0; i < 3; i++) {
    let k = b + f32(i) - 1.0; let both = firesAt(k, fires);
    // Never one on either side of the same bay.
    let burns = both.x + both.y; let s = select(-1.0, 1.0, both.x > 0.0);
    if (burns <= 0.0) { continue; }
    let to = vec3f(${FIRE_X.toFixed(3)} * s - q.x, ${FIRE_Y.toFixed(3)}, (k + 1.0) * ${BAY.toFixed(8)} - q.y);
    let d2 = dot(to, to); let l = to / sqrt(d2); let flat = length(to.xz);
    // Low light: whatever stands up toward it throws a long shadow. Its own bowl keeps it from what is right below.
    let rim = (select(rise.y, rise.x, to.x > 0.0) * abs(to.x) + ends * 0.5 * abs(to.z)) / max(flat, 0.01);
    sum += burns / (d2 + 0.004) * max(0.0, (dot(n, l) + 0.06) / 1.06) * (1.0 - 0.9 * smoothstep(0.6, 1.7, rim * flat / ${FIRE_Y.toFixed(3)})) * smoothstep(0.07, 0.3, flat);
  }
  return sum;
}`, [firesAt]);

/** A fire bowl as a smith would beat one out: three splayed feet, an uneven rim, two rings to carry it by, with coals and split wood in it. `kind`: 0 iron, 1 wood, 2 coals. */
function brazier(): BufferGeometry {
  const rand = seeded(7), parts: BufferGeometry[] = [], m = new Matrix4(), up = new Vector3(0, 1, 0);
  const add = (g: BufferGeometry, kind: number, dent = 0) => {
    const flat = g, p = flat.getAttribute('position');
    if (dent) for (let i = 0; i < p.count; i++) {
      const x = p.getX(i), y = p.getY(i), z = p.getZ(i), a = Math.atan2(z, x), k = 1 + dent * (Math.sin(a * 3 + y * 30) + 0.7 * Math.sin(a * 7 + 1.3 + y * 50) + 0.4 * Math.sin(a * 13 + y * 90));
      p.setXYZ(i, x * k, y + dent * 0.12 * Math.sin(a * 5 + 0.6) * Math.min(1, y * 6), z * k);
    }
    flat.computeVertexNormals();
    flat.deleteAttribute('uv');
    flat.setAttribute('kind', new BufferAttribute(new Float32Array(p.count).fill(kind), 1));
    parts.push(flat);
  };
  // Outside up to the rolled rim, and down inside again.
  const outline = [[0.004, 0.082], [0.04, 0.084], [0.075, 0.097], [0.1, 0.122], [0.117, 0.158], [0.126, 0.198], [0.133, 0.206], [0.134, 0.214], [0.127, 0.218], [0.119, 0.212], [0.11, 0.178], [0.092, 0.15], [0.004, 0.145]];
  add(new LatheGeometry(outline.map(([x, y]) => new Vector2(x, y)), 36), 0, 0.018);
  /** A bar from one place to another, thinner toward its end. */
  const bar = (from: Vector3, to: Vector3, r0: number, r1: number, sides: number, kind: number) => {
    const way = to.clone().sub(from), g = new CylinderGeometry(r1, r0, way.length(), sides, 3), turn = m.lookAt(new Vector3(), way, Math.abs(way.y) > 0.99 * way.length() ? new Vector3(1, 0, 0) : up);
    g.rotateX(-Math.PI / 2).applyMatrix4(turn).translate(...from.clone().addScaledVector(way, 0.5).toArray());
    return add(g, kind);
  };
  for (let i = 0; i < 3; i++) {
    const a = i * 2.0944 + 0.4, c = Math.cos(a), s = Math.sin(a);
    bar(new Vector3(c * 0.082, 0.104, s * 0.082), new Vector3(c * 0.112, 0.045, s * 0.112), 0.011, 0.009, 7, 0);
    bar(new Vector3(c * 0.112, 0.048, s * 0.112), new Vector3(c * 0.106, 0, s * 0.106), 0.009, 0.008, 7, 0);
    bar(new Vector3(c * 0.103, 0.005, s * 0.103), new Vector3(c * 0.132, 0.004, s * 0.132), 0.011, 0.007, 7, 0);
  }
  for (const a of [1.45, 1.45 + Math.PI]) {
    const ring = new TorusGeometry(0.026, 0.0042, 6, 18);
    add(ring.rotateY(Math.PI / 2 - a).rotateZ(0.1).translate(Math.cos(a) * 0.136, 0.168, Math.sin(a) * 0.136), 0);
  }
  for (let i = 0; i < 19; i++) {
    const a = i * 2.39996, r = 0.092 * Math.sqrt((i + 0.4) / 19), g = new IcosahedronGeometry(0.017 + 0.01 * rand(), 1), p = g.getAttribute('position');
    // Its corners stand apart, face by face: the same corner must move the same way in all of them.
    for (let k = 0; k < p.count; k++) { const q = 1 + 0.22 * Math.sin(p.getX(k) * 300 + i) * Math.sin(p.getY(k) * 260 + i * 2); p.setXYZ(k, p.getX(k) * q, p.getY(k) * q * 0.8, p.getZ(k) * q); }
    add(g.rotateY(a).translate(Math.cos(a) * r, 0.158 + 0.012 * rand() + 0.02 * (1 - r / 0.092), Math.sin(a) * r), 2);
  }
  for (const [a, lean, long] of [[0.3, 0.1, 0.17], [2.5, 0.13, 0.15], [4.5, 0.09, 0.19], [5.4, 0.05, 0.13]]) {
    const c = Math.cos(a), s = Math.sin(a);
    bar(new Vector3(c * long, 0.2 + lean * 0.35, s * long), new Vector3(-c * 0.025, 0.178 + lean * 0.5, -s * 0.025), 0.0125, 0.009, 5, 1);
  }
  const whole = mergeGeometries(parts.map((g) => (g.index ? g.toNonIndexed() : g)));
  for (const g of parts) g.dispose();
  return whole;
}

/** Half the width of the square a fire's halo is drawn on, metres. */
const HALO = 2.4;

export class Fires {
  /** Strength by bay: red on the right, green on the left. */
  readonly map: DataTexture;
  /** Above 0 while any burn close enough to be seen. */
  readonly burning = uniform(0);
  /** The bowls stand among the solids; flames and what they light in the air are drawn with the snow. */
  readonly bowls: InstancedMesh;
  readonly flames: InstancedMesh;
  /** The bowls again, for the bridge overhead. */
  readonly twins: InstancedMesh;
  private data = new Uint16Array(COUNT * 2);
  /** The same without the flutter, for whoever walks by. */
  private stands = new Float32Array(COUNT * 2);
  private where: InstancedBufferAttribute;
  private owned: { dispose(): void }[] = [];

  constructor() {
    this.map = new DataTexture(this.data, COUNT, 1, RGFormat, HalfFloatType);
    this.map.minFilter = this.map.magFilter = NearestFilter;
    this.map.needsUpdate = true;
    const bowl = brazier();
    this.bowls = new InstancedMesh(bowl, undefined as never, MOST);
    this.twins = new InstancedMesh(bowl, undefined as never, 0);
    this.twins.instanceMatrix = this.bowls.instanceMatrix;
    this.bowls.frustumCulled = this.twins.frustumCulled = false;
    const quad = new BufferGeometry();
    quad.setAttribute('position', new BufferAttribute(new Float32Array([-1, -1, 0, 1, -1, 0, -1, 1, 0, 1, 1, 0]), 3));
    quad.setIndex([0, 1, 2, 2, 1, 3]);
    this.where = new InstancedBufferAttribute(new Float32Array(MOST * 8), 4);
    quad.setAttribute('fire', this.where);
    this.flames = new InstancedMesh(quad, undefined as never, MOST * 2);
    this.flames.frustumCulled = false;
    this.owned.push(this.map, bowl, quad, this.bowls, this.flames);
  }

  /** The flame, and the snowy air round it that it lights: a small light's glow along a ray through even air has a closed form. */
  paint(v: View & { clear: Node<'float'> }, cloud: Node): void {
    const fire = attribute('fire', 'vec4'), at = varying(shader<'vec3'>(`
fn quadAt(c: vec3f, fire: vec4f, right: vec3f, up: vec3f) -> vec3f { return fire.xyz + (right * c.x + up * c.y) * ${HALO.toFixed(2)}; }`)({ c: positionGeometry, fire, right: v.right, up: v.up }), 'vFireAt');
    const m = new NodeMaterial();
    m.vertexNode = cameraProjectionMatrix.mul(cameraViewMatrix).mul(vec4(at as never, 1)) as never;
    m.fragmentNode = shader(`
fn flame(p: vec3f, c: vec3f, lit: vec4f, eye: vec3f, ahead: vec3f, up: vec3f, clear: f32, thick: f32, t: f32, power: f32, flash: vec3f, cloud: texture_3d<f32>, cloudS: sampler) -> vec4f {
  // Below 0 it hangs from the bridge overhead, and burns downward.
  let fire = vec4f(lit.xyz, abs(lit.w)); let hangs = sign(lit.w);
  let v = normalize(p - eye); let far = -log(max(clear, 0.0001)) / 0.02;
  let to = fire.xyz - eye; let near = dot(to, v); let off = max(length(to - v * near), 0.035);
  let seen = exp(-thick * near);
  let edge = max(0.0, 1.0 - dot(c.xy, c.xy));
  // How much of the ray lies in its light, up to whatever stands in the way.
  let air = (atan((min(far, 400.0) - near) / off) + atan(near / off)) / off;
  // Not all at once when it goes by.
  let glow = thick * air * edge * edge * seen * smoothstep(0.1, 0.8, dot(to, ahead)) * 0.55;
  var sum = ${FIRE_HUE} * glow;
  // The flame itself: a few tongues that lean and part, hotter toward the coals.
  let x = c.x * ${HALO.toFixed(2)}; let y = hangs * c.y * ${HALO.toFixed(2)} / max(up.y, 0.4) + 0.085;
  if (abs(x) < 0.14 && y > -0.03 && y < 0.36 && near < far + 0.06) {
    let own = fire.x * 3.1 + fire.z * 0.77;
    let n = textureSampleLevel(cloud, cloudS, vec3f(x * 1.6 + own, y * 1.1 - t * 0.55, own + t * 0.09), 0.0).x - 0.5;
    let n2 = textureSampleLevel(cloud, cloudS, vec3f(x * 4.6 - own, y * 2.4 - t * 1.15, own * 1.7), 0.0).x - 0.5;
    let tall = 0.2 * (0.72 + 0.35 * fire.w) * (1.0 + 1.1 * n);
    let h = clamp(y / tall, 0.0, 1.0);
    let wide = 0.062 * pow(1.0 - h, 0.75) * (0.62 + 0.38 * smoothstep(0.0, 0.25, h));
    let lean = (n * 0.16 + n2 * 0.05) * h;
    let d = abs(x - lean + n2 * 0.03) / max(wide, 0.001);
    let body = (1.0 - smoothstep(0.45, 1.05, d)) * smoothstep(1.0, 0.8, h) * step(-0.02, y);
    let core = (1.0 - smoothstep(0.0, 0.75, d)) * (1.0 - smoothstep(0.1, 0.75, h));
    sum += (vec3f(1.0, 0.3, 0.035) * body * 3.0 + vec3f(1.0, 0.62, 0.2) * core * 6.0) * seen;
  }
  return vec4f(sum * fire.w * power, 0.0);
}`)({ p: at, c: varying(positionGeometry), lit: varying(fire), eye: v.eye, ahead: v.ahead, up: v.up, clear: v.clear, thick: v.air.x, t: v.clock, power: v.power, flash: v.storm.flash, cloud, cloudS: sampler(cloud as never) }) as never;
    m.transparent = true; m.depthTest = m.depthWrite = false; m.side = DoubleSide;
    m.blending = CustomBlending; m.blendEquation = AddEquation; m.blendSrc = m.blendDst = OneFactor;
    this.flames.material = m;
    this.owned.push(m);
  }

  get lit() { return { fires: texture(this.map) }; }

  /** `burns`: how strongly fires burn at a place, by its mood. `above`: the height of the mirror in which the other bridge hangs, or 0. */
  update(t: number, eye: Vector3, above: number, burns: (z: number) => number): void {
    this.stands.fill(0);
    const here = Math.floor(eye.z / BAY), m = new Matrix4(), near: { b: number; side: number; f: number }[] = [];
    this.data.fill(0);
    for (const { b: spot, side } of SPOTS) {
      const b = spot + COUNT * Math.round((here - spot) / COUNT);
      const w = Math.abs(b - here) < REACH + 22 ? burns(postAt(b) + BAY / 2) : 0;
      if (w < 0.02) continue;
      // Each flutters in its own time, and sinks now and then as the wind finds it.
      const o = spot * 7.31 + side, f = w * (0.9 + 0.055 * Math.sin(t * 7.3 + o) + 0.045 * Math.sin(t * 11.9 + o * 2.3) + 0.09 * Math.sin(t * 1.7 + o * 1.3) * Math.sin(t * 0.61 + o));
      this.stands[spot + (side < 0 ? COUNT : 0)] = Math.min(1, w * 1.6);
      this.data[spot * 2 + (side < 0 ? 1 : 0)] = DataUtils.toHalfFloat(f);
      if (Math.abs(b - here) < REACH) near.push({ b, side, f });
    }
    this.burning.value = near.length;
    this.map.needsUpdate = true;
    near.sort((p, q) => Math.abs(p.b - here) - Math.abs(q.b - here));
    near.length = Math.min(near.length, MOST);
    near.forEach(({ b, side, f }, i) => {
      const z = postAt(b) + BAY / 2, y = deckHeight(z), k = Math.min(1, f * 1.6), a = b * 2.7 + side;
      this.where.setXYZW(i, side * FIRE_X, y + FIRE_Y, z, f);
      if (above) this.where.setXYZW(near.length + i, side * FIRE_X, 2 * above - y - FIRE_Y, z, -f);
      this.bowls.setMatrixAt(i, m.makeRotationY(a).scale(new Vector3(k, k, k)).setPosition(side * FIRE_X, y - 0.004, z));
    });
    // Drawn once at no size, so that no shader is left to be built on the way.
    if (!near.length) { this.where.setXYZW(0, 0, -900, 0, 0); this.bowls.setMatrixAt(0, m.makeScale(0, 0, 0)); }
    this.bowls.count = this.twins.count = Math.max(1, near.length);
    this.flames.count = this.bowls.count * (above && near.length ? 2 : 1);
    this.bowls.visible = this.flames.visible = near.length > 0 || !this.ready;
    this.ready = true;
    this.where.needsUpdate = this.bowls.instanceMatrix.needsUpdate = true;
  }
  private ready = false;

  /**
   * How far from the middle of the deck there is room to walk at a place, on the side of x. Past a bowl the way narrows and widens again
   * over a step or two each way, so whoever walks along the railing is led round it and never stopped by it.
   */
  room(x: number, z: number, most: number): number {
    let k = 0;
    for (let i = -1; i <= 1; i++) {
      const b = Math.round(z / BAY) - 1 + i, off = Math.abs(z - (b + 1) * BAY) / 1.7;
      if (off < 1) k = Math.max(k, this.stands[(((b % COUNT) + COUNT) % COUNT) + (x < 0 ? COUNT : 0)] * (1 - off * off) ** 2);
    }
    return most + (Math.min(most, FIRE_X - 0.42) - most) * k;
  }

  dispose(): void { for (const d of this.owned) d.dispose(); }
}
