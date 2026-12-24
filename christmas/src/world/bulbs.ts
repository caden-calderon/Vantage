import { Float32BufferAttribute, InstancedBufferAttribute, InstancedBufferGeometry, Mesh, NodeMaterial, type Vector3 } from 'three/webgpu';
import { Fn as flow, attribute, cameraPosition, cameraProjectionMatrix, cameraViewMatrix, positionGeometry, texture, varyingProperty } from 'three/tsl';
import { shader } from '../core/shader';
import type { World } from './data';
import { DISTANCE } from './haze';
import { D, NEAREST, REACH, W } from './layout';
import type { Power } from './power';
import type { View } from './view';

/** three's typings know nothing of functions that hand back a matrix's columns. */
const Fn = flow as unknown as (f: () => unknown) => () => never;
/** Metres within which a bulb is a thing of glass, and beyond which it is a spark. They overlap by nothing: each knows its own. */
const CLOSE = 7;
const near = shader<'vec3'>(NEAREST);

/** How far on a bulb is, 0 to 1: those that blink do so in their own time, hard on and off; a string with a flasher goes as one. */
const alive = shader<'float'>(`
fn alive(seed: f32, string: f32, blink: f32, t: f32) -> f32 {
  if (blink < 0.5) { return 1.0; }
  let id = select(seed, string * 0.317 + 0.1, blink > 1.5);
  let r = fract(id * vec2f(91.7, 57.3));
  let long = mix(1.1, 3.1, r.x); let at = t / long + r.y * 17.0;
  let one = fract(sin(floor(at) * 12.9898 + id * 78.233) * 43758.5453);
  return step(fract(at), 0.45 + 0.4 * one);
}`);

/** Every old bulb there is. Drawn with the solids and as solid as they: a branch or a sash hides one cleanly, and the haze takes its share by its own distance. */
export class Bulbs {
  readonly sparks: Mesh;
  readonly glass: Mesh;
  private owned: { dispose(): void }[] = [];
  private grid = new Map<number, number[]>();
  private nearAt: InstancedBufferAttribute;
  private nearWay: InstancedBufferAttribute;
  private nearKind: InstancedBufferAttribute;
  private here = [NaN, NaN];
  private count: number;
  private data: { at: Float32Array; way: Float32Array; kind: Float32Array; hue: Float32Array };
  private nearHue: InstancedBufferAttribute;

  constructor(v: View, world: World, power: Power) {
    const { head, crate } = world, at = crate.get('bulb_at'), look = crate.get('bulb_look'), n = (this.count = at.length / 3), { size, strength, kinds } = head.bulbs;
    // Place and seed; the way it points and its length; radius, circuit, blink and string; light and whether the glass is clear.
    const a = new Float32Array(n * 4), b = new Float32Array(n * 4), c = new Float32Array(n * 4), d = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) {
      const [x, y, z, kind, color, circuit, blink, dead, buried, clear, string] = look.subarray(i * 11, i * 11 + 11), [r, long] = size[kind], light = strength[kind][color];
      a.set([at[i * 3], at[i * 3 + 1], at[i * 3 + 2], ((i * 0.61803) % 1)], i * 4);
      b.set([x, y, z, long], i * 4);
      c.set([r, circuit, blink, string + circuit * 40], i * 4);
      // A spark is as bright as the glass is: its light over the round it shows. What lies under snow is drawn by the snow.
      const area = Math.PI * r * long * 0.72 * 4, k = dead ? 0 : (1 - buried) / area;
      d.set([light[0] * k, light[1] * k, light[2] * k, clear || kinds[kind] === 'mini' || kinds[kind] === 'icicle' ? 1 : 0], i * 4);
      const cell = this.cell(at[i * 3], at[i * 3 + 2]);
      (this.grid.get(cell) ?? this.grid.set(cell, []).get(cell)!).push(i);
    }
    this.data = { at: a, way: b, kind: c, hue: d };
    const circuits = texture(power.circuits);
    const lit = varyingProperty('vec3', 'vBulbLit'), away = varyingProperty('float', 'vBulbAway'), side = varyingProperty('vec3', 'vBulbSide'), form = varyingProperty('vec4', 'vBulbForm');

    // --- From afar: a round spark that never gets smaller than about a pixel, and is dimmed by as much as it was enlarged.
    const quad = new InstancedBufferGeometry();
    quad.setAttribute('position', new Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 3));
    quad.setIndex([0, 1, 2, 0, 2, 3]);
    quad.setAttribute('bAt', new InstancedBufferAttribute(a, 4)); quad.setAttribute('bWay', new InstancedBufferAttribute(b, 4)); quad.setAttribute('bKind', new InstancedBufferAttribute(c, 4)); quad.setAttribute('bHue', new InstancedBufferAttribute(d, 4));
    quad.instanceCount = n;
    const all = { at: attribute('bAt', 'vec4'), way: attribute('bWay', 'vec4'), kind: attribute('bKind', 'vec4'), hue: attribute('bHue', 'vec4') };
    const spark = shader<'mat4'>(`
fn spark(corner: vec3f, at: vec4f, way: vec4f, kind: vec4f, hue: vec4f, eye: vec3f, view: mat4x4f, proj: mat4x4f, pixels: vec2f, t: f32, circuits: texture_2d<f32>) -> mat4x4f {
  let mid = nearest(at.xyz + way.xyz * way.w * 0.45, eye);
  let d = distance(mid, eye);
  let gone = mat4x4f(vec4f(0.0, 0.0, -2.0, 1.0), vec4f(0.0), vec4f(0.0), vec4f(0.0));
  if (d < ${CLOSE.toFixed(1)} || d > ${REACH.toFixed(1)}) { return gone; }
  let own = textureLoad(circuits, vec2i(i32(kind.y), 0), 0);
  let light = hue.rgb * own.rgb * alive(at.w, kind.w, kind.z, t);
  var c = view * vec4f(mid, 1.0);
  // Toward the eye by its own thickness, so it does not sink into the board it hangs on.
  c = vec4f(c.xyz * (1.0 - 0.02 / d), 1.0);
  let p = proj * c;
  let scale = proj[1][1] * pixels.y / d;
  let real = vec2f(kind.x * 0.95, way.w * 0.42) * scale;
  let up = normalize((view * vec4f(way.xyz, 0.0)).xy + vec2f(1e-5));
  let long = length((view * vec4f(way.xyz, 0.0)).xy);
  let half = vec2f(max(real.x, 0.72), max(mix(real.x, real.y, long), 0.72));
  let less = min(1.0, real.x * mix(real.x, real.y, long) / (half.x * half.y));
  let o = vec2f(up.y, -up.x) * corner.x * half.x + up * corner.y * half.y;
  // Fades before its next copy could be as near, and is not there where it does not burn.
  let edge = 1.0 - smoothstep(${(REACH - 14).toFixed(1)}, ${REACH.toFixed(1)}, d);
  if (max(light.r, max(light.g, light.b)) * less * edge <= 1e-6 && d > 25.0) { return gone; }
  return mat4x4f(vec4f(p.xy + o / pixels * p.w, p.z, p.w), vec4f(light * less * edge, d), vec4f(corner.xy, hue.a, min(half.x, 8.0)), vec4f(0.0));
}`, [near, alive]);
    const m = new NodeMaterial();
    const s = spark({ corner: positionGeometry, ...all, eye: cameraPosition, view: cameraViewMatrix, proj: cameraProjectionMatrix, pixels: v.pixels, t: v.clock, circuits }).toVar() as unknown as { element(i: number): { rgb: never; a: never; xyz: never } & never };
    m.vertexNode = Fn(() => { lit.assign((s.element(1) as { rgb: never }).rgb); away.assign((s.element(1) as { a: never }).a); form.assign(s.element(2)); return s.element(0); })();
    m.fragmentNode = shader(`
fn drawSpark(lit: vec3f, form: vec4f, away: f32) -> vec4f {
  let r = dot(form.xy, form.xy);
  // Below two pixels it is all of its square; larger ones are round.
  if (r > 1.0 && form.w > 1.4) { discard; }
  let whole = select(1.0, 1.27, form.w <= 1.4);
  let hot = mix(1.0, 0.7 + 1.6 * exp(-r * 5.0), smoothstep(1.5, 4.0, form.w));
  return vec4f(lit * hot / whole, exp(-${DISTANCE} * away));
}`)({ lit, form, away }) as never;
    this.sparks = new Mesh(quad, m);
    this.sparks.frustumCulled = false;
    this.sparks.renderOrder = 5;

    // --- Close to: glass, with a wire in it if one can see through.
    const profile = [[0.0, 0.5], [0.05, 0.62], [0.18, 0.9], [0.32, 1], [0.48, 0.95], [0.65, 0.74], [0.8, 0.48], [0.92, 0.22], [1, 0]], sides = 12, pos: number[] = [], nrm: number[] = [], idx: number[] = [];
    profile.forEach(([h, r], j) => {
      const [h0, r0] = profile[Math.max(0, j - 1)], [h1, r1] = profile[Math.min(profile.length - 1, j + 1)], long = 3.4, slope = (r0 - r1) / Math.max(1e-3, (h1 - h0) * long), k = 1 / Math.hypot(1, slope);
      for (let i = 0; i <= sides; i++) { const w = (i / sides) * 2 * Math.PI; pos.push(Math.cos(w) * r, h, Math.sin(w) * r); nrm.push(Math.cos(w) * k, slope * k, Math.sin(w) * k); if (j && i < sides) { const q = j * (sides + 1) + i, o = q - sides - 1; idx.push(o, q, o + 1, o + 1, q, q + 1); } }
    });
    const shape = new InstancedBufferGeometry(), most = 900, room = () => { const x = new InstancedBufferAttribute(new Float32Array(most * 4), 4); return x; };
    shape.setAttribute('position', new Float32BufferAttribute(pos, 3)); shape.setAttribute('normal', new Float32BufferAttribute(nrm, 3)); shape.setIndex(idx);
    this.nearAt = room(); this.nearWay = room(); this.nearKind = room(); this.nearHue = room();
    shape.setAttribute('bAt', this.nearAt); shape.setAttribute('bWay', this.nearWay); shape.setAttribute('bKind', this.nearKind); shape.setAttribute('bHue', this.nearHue);
    shape.instanceCount = 1;
    const bulb = shader<'mat4'>(`
fn bulb(corner: vec3f, normal: vec3f, at: vec4f, way: vec4f, kind: vec4f, hue: vec4f, eye: vec3f, view: mat4x4f, proj: mat4x4f, t: f32, circuits: texture_2d<f32>) -> mat4x4f {
  let foot = nearest(at.xyz, eye); let y = way.xyz;
  let x = normalize(cross(y, select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(y.y) > 0.9))); let z = cross(x, y);
  let p = foot + (x * corner.x + z * corner.z) * kind.x + y * corner.y * way.w;
  let n = x * normal.x + z * normal.z + y * normal.y;
  let d = distance(p, eye); let own = textureLoad(circuits, vec2i(i32(kind.y), 0), 0);
  let shown = step(distance(foot + y * way.w * 0.45, eye), ${CLOSE.toFixed(1)});
  let light = hue.rgb * own.rgb * alive(at.w, kind.w, kind.z, t);
  return mat4x4f(proj * view * vec4f(p, 1.0) * vec4f(1.0, 1.0, 1.0, 1.0) * shown + vec4f(0.0, 0.0, -2.0, 1.0) * (1.0 - shown), vec4f(light, d), vec4f(n, hue.a), vec4f(corner.x, corner.y, corner.z, at.w));
}`, [near, alive]);
    const g = new NodeMaterial(), q = bulb({ corner: positionGeometry, normal: attribute('normal', 'vec3'), ...all, eye: cameraPosition, view: cameraViewMatrix, proj: cameraProjectionMatrix, t: v.clock, circuits }).toVar() as never as { element(i: number): never };
    const seen = varyingProperty('vec4', 'vBulbSeen');
    g.vertexNode = Fn(() => { seen.assign(q.element(1)); form.assign(q.element(2)); side.assign((q.element(3) as { xyz: never }).xyz); return q.element(0); })();
    g.fragmentNode = shader(`
fn drawGlass(seen: vec4f, form: vec4f, inside: vec3f, right: vec3f, up: vec3f, ahead: vec3f) -> vec4f {
  let n = normalize(form.xyz); let facing = clamp(-dot(n, ahead), 0.0, 1.0);
  let light = seen.rgb; let most = max(light.r, max(light.g, light.b));
  // Painted glass glows all over, a little less toward its rim, hotter where the wire is; clear glass is darker and the wire in it nearly white.
  let level = exp(-pow((inside.y - 0.42) * 3.2, 2.0));
  let painted = light * (0.62 + 0.38 * facing) * (0.75 + 0.6 * level * facing);
  let wire = exp(-pow(length(vec2f(dot(inside.xz, normalize(right.xz + vec2f(1e-4))) * 1.0, (inside.y - 0.42) * 3.0)) * 2.6, 2.0)) * facing * facing;
  let clear = light * (0.35 + 0.75 * (1.0 - facing)) + (light * 2.0 + vec3f(1.0, 0.62, 0.3) * most * 2.2) * smoothstep(0.35, 0.95, wire);
  let shine = pow(max(0.0, dot(reflect(ahead, n), normalize(vec3f(0.3, 0.8, 0.5)))), 24.0) * 0.0012;
  return vec4f(mix(painted, clear, form.w) + vec3f(0.0006, 0.0007, 0.001) + shine, exp(-${DISTANCE} * seen.w));
}`)({ seen, form, inside: side, right: v.right, up: v.up, ahead: v.ahead }) as never;
    this.glass = new Mesh(shape, g);
    this.glass.frustumCulled = false;
    this.owned = [quad, m, shape, g];
  }

  private cell(x: number, z: number): number { return (Math.floor(((x + W / 2 + W) % W) / 4) % 64) * 64 + (Math.floor(((z + D / 2 + D) % D) / 4) % 56); }

  /** Which bulbs are near enough to be things. */
  follow(eye: Vector3): void {
    if (Math.hypot(eye.x - this.here[0], eye.z - this.here[1]) < 0.4) return;
    this.here = [eye.x, eye.z];
    let n = 0;
    const seen = new Set<number>(), { at, way, kind, hue } = this.data, reach = CLOSE + 0.6;
    for (let i = -2; i <= 2; i++) for (let j = -2; j <= 2; j++) {
      const c = this.cell(eye.x + i * 4, eye.z + j * 4);
      if (seen.has(c)) continue;
      seen.add(c);
      for (const b of this.grid.get(c) ?? []) {
        const dx = at[b * 4] - eye.x, dz = at[b * 4 + 2] - eye.z, x = dx - W * Math.round(dx / W), z = dz - D * Math.round(dz / D), y = at[b * 4 + 1] - eye.y;
        if (x * x + y * y + z * z > reach * reach || n >= this.nearAt.count) continue;
        for (const [to, from] of [[this.nearAt, at], [this.nearWay, way], [this.nearKind, kind], [this.nearHue, hue]] as const) (to.array as Float32Array).set(from.subarray(b * 4, b * 4 + 4), n * 4);
        n++;
      }
    }
    // Never none: a shader not yet built would be built in the middle of a walk.
    (this.glass.geometry as InstancedBufferGeometry).instanceCount = Math.max(1, n);
    for (const a of [this.nearAt, this.nearWay, this.nearKind, this.nearHue]) { a.clearUpdateRanges(); a.addUpdateRange(0, Math.max(1, n) * 4); a.needsUpdate = true; }
  }

  get many(): number { return this.count; }
  dispose(): void { for (const d of this.owned) d.dispose(); }
}