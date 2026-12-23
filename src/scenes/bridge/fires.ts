import { AddEquation, BufferAttribute, BufferGeometry, CustomBlending, DataTexture, DoubleSide, HalfFloatType, DataUtils, InstancedBufferAttribute, InstancedMesh, LatheGeometry, Matrix4, NearestFilter, type Node, NodeMaterial, OneFactor, RedFormat, Vector2, type Vector3 } from 'three/webgpu';
import { attribute, cameraProjectionMatrix, cameraViewMatrix, positionGeometry, sampler, texture, uniform, varying, vec4 } from 'three/tsl';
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

/** How strongly the fire in a bay burns now; 0 where there is none. */
export const fireAt = shader<'float'>(`
fn fireAt(b: f32, side: f32, fires: texture_2d<f32>) -> f32 {
  return textureLoad(fires, vec2i(i32(b - ${COUNT}.0 * floor(b / ${COUNT}.0)), select(0, 1, side < 0.0)), 0).x;
}`);

/** Fires on the deck's snow, times FIRE_HUE. rise, ends: as the deck measures them, the steepest thing standing toward +x and -x, and along the bridge. */
export const fireLight = shader<'float'>(`
fn fireLight(q: vec2f, n: vec3f, rise: vec2f, ends: f32, fires: texture_2d<f32>) -> f32 {
  let b = floor(q.y * ${(1 / BAY).toFixed(8)} - 0.5);
  var sum = 0.0;
  for (var i = 0; i < 6; i++) {
    let s = 1.0 - 2.0 * f32(i / 3); let k = b + f32(i % 3) - 1.0;
    let burns = fireAt(k, s, fires);
    if (burns <= 0.0) { continue; }
    let to = vec3f(${FIRE_X.toFixed(3)} * s - q.x, ${FIRE_Y.toFixed(3)}, (k + 1.0) * ${BAY.toFixed(8)} - q.y);
    let d2 = dot(to, to); let l = to / sqrt(d2); let flat = length(to.xz);
    // Low light: whatever stands up toward it throws a long shadow. Its own bowl keeps it from what is right below.
    let rim = (select(rise.y, rise.x, to.x > 0.0) * abs(to.x) + ends * 0.5 * abs(to.z)) / max(flat, 0.01);
    sum += burns / (d2 + 0.004) * max(0.0, (dot(n, l) + 0.06) / 1.06) * (1.0 - 0.9 * smoothstep(0.6, 1.7, rim * flat / ${FIRE_Y.toFixed(3)})) * smoothstep(0.07, 0.3, flat);
  }
  return sum;
}`, [fireAt]);

/** Half the width of the square a fire's halo is drawn on, metres. */
const HALO = 2.4;

export class Fires {
  /** Strength by bay, across, and side, down. */
  readonly map: DataTexture;
  /** Above 0 while any burn close enough to be seen. */
  readonly burning = uniform(0);
  /** The bowls stand among the solids; flames and what they light in the air are drawn with the snow. */
  readonly bowls: InstancedMesh;
  readonly flames: InstancedMesh;
  private data = new Uint16Array(COUNT * 2);
  private where: InstancedBufferAttribute;
  private owned: { dispose(): void }[] = [];

  constructor() {
    this.map = new DataTexture(this.data, COUNT, 2, RedFormat, HalfFloatType);
    this.map.minFilter = this.map.magFilter = NearestFilter;
    this.map.needsUpdate = true;
    const outline = [[0, 0], [0.075, 0], [0.078, 0.012], [0.03, 0.03], [0.022, 0.07], [0.03, 0.095], [0.085, 0.125], [0.118, 0.17], [0.128, 0.212], [0.12, 0.214], [0.106, 0.185], [0.09, 0.172], [0, 0.18]];
    const bowl = new LatheGeometry(outline.map(([x, y]) => new Vector2(x, y)), 28);
    this.bowls = new InstancedMesh(bowl, undefined as never, MOST);
    this.bowls.frustumCulled = false;
    const quad = new BufferGeometry();
    quad.setAttribute('position', new BufferAttribute(new Float32Array([-1, -1, 0, 1, -1, 0, -1, 1, 0, 1, 1, 0]), 3));
    quad.setIndex([0, 1, 2, 2, 1, 3]);
    this.where = new InstancedBufferAttribute(new Float32Array(MOST * 4), 4);
    quad.setAttribute('fire', this.where);
    this.flames = new InstancedMesh(quad, undefined as never, MOST);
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
fn flame(p: vec3f, c: vec3f, fire: vec4f, eye: vec3f, ahead: vec3f, up: vec3f, clear: f32, thick: f32, t: f32, power: f32, flash: vec3f, cloud: texture_3d<f32>, cloudS: sampler) -> vec4f {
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
  let x = c.x * ${HALO.toFixed(2)}; let y = c.y * ${HALO.toFixed(2)} / max(up.y, 0.4) + 0.085;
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
}`)({ p: at, c: varying(positionGeometry), fire: varying(fire), eye: v.eye, ahead: v.ahead, up: v.up, clear: v.clear, thick: v.air.x, t: v.clock, power: v.power, flash: v.storm.flash, cloud, cloudS: sampler(cloud as never) }) as never;
    m.transparent = true; m.depthTest = m.depthWrite = false; m.side = DoubleSide;
    m.blending = CustomBlending; m.blendEquation = AddEquation; m.blendSrc = m.blendDst = OneFactor;
    this.flames.material = m;
    this.owned.push(m);
  }

  get lit() { return { fires: texture(this.map) }; }

  /** `burns`: how strongly fires burn at a place, by its mood. */
  update(t: number, eye: Vector3, burns: (z: number) => number): void {
    const here = Math.floor(eye.z / BAY), m = new Matrix4(), near: { b: number; side: number; f: number }[] = [];
    this.data.fill(0);
    for (const { b: spot, side } of SPOTS) {
      const b = spot + COUNT * Math.round((here - spot) / COUNT);
      const w = Math.abs(b - here) < REACH + 22 ? burns(postAt(b) + BAY / 2) : 0;
      if (w < 0.02) continue;
      // Each flutters in its own time, and sinks now and then as the wind finds it.
      const o = spot * 7.31 + side, f = w * (0.9 + 0.055 * Math.sin(t * 7.3 + o) + 0.045 * Math.sin(t * 11.9 + o * 2.3) + 0.09 * Math.sin(t * 1.7 + o * 1.3) * Math.sin(t * 0.61 + o));
      this.data[spot + (side < 0 ? COUNT : 0)] = DataUtils.toHalfFloat(f);
      if (Math.abs(b - here) < REACH) near.push({ b, side, f });
    }
    this.burning.value = near.length;
    this.map.needsUpdate = true;
    near.sort((p, q) => Math.abs(p.b - here) - Math.abs(q.b - here));
    near.length = Math.min(near.length, MOST);
    near.forEach(({ b, side, f }, i) => {
      const z = postAt(b) + BAY / 2, y = deckHeight(z), k = Math.min(1, f * 1.6);
      this.where.setXYZW(i, side * FIRE_X, y + FIRE_Y, z, f);
      this.bowls.setMatrixAt(i, m.makeScale(k, k, k).setPosition(side * FIRE_X, y - 0.004, z));
    });
    // Drawn once at no size, so that no shader is left to be built on the way.
    if (!near.length) { this.where.setXYZW(0, 0, -900, 0, 0); this.bowls.setMatrixAt(0, m.makeScale(0, 0, 0)); }
    this.bowls.count = this.flames.count = Math.max(1, near.length);
    this.bowls.visible = this.flames.visible = near.length > 0 || !this.ready;
    this.ready = true;
    this.where.needsUpdate = this.bowls.instanceMatrix.needsUpdate = true;
  }
  private ready = false;

  dispose(): void { for (const d of this.owned) d.dispose(); }
}
