import { CustomBlending, DoubleSide, Float32BufferAttribute, InstancedBufferAttribute, InstancedBufferGeometry, Mesh, NodeMaterial, OneFactor, type Vector3, ZeroFactor } from 'three/webgpu';
import { Fn as flow, attribute, cameraPosition, cameraProjectionMatrix, cameraViewMatrix, int, ivec2, positionGeometry, texture, textureLoad, varyingProperty } from 'three/tsl';
import { shader } from '../core/shader';
import type { World } from './data';
import { dusty } from './ground';
import { DISTANCE } from './haze';
import { D, NEAREST, REACH, W } from './layout';
import type { Power } from './power';
import type { View } from './view';

/** three's typings know nothing of functions that hand back a matrix's columns. */
const Fn = flow as unknown as (f: () => unknown) => () => never;
/** What a bulb shows of its real brightness, which is some thousand times that of the snow round it: enough to be the brightest thing there, not so much that its glow swallows the tree it hangs in. */
const SHOWN = 0.03;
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

/** Before a bright wall the eye narrows, and a painted bulb would sink into the light it throws there. It never does to anyone who looks: a burning thing stays the brightest in the picture. */
export const keen = shader<'float'>(`
fn keen(state: texture_2d<f32>) -> f32 { return exp(-1.5 * min(textureLoad(state, vec2i(0), 0).x, 0.0)); }`);

/** What a burnt-out bulb keeps of its light: nothing one could see, but its colour can still be told from it. */
const FAINT = 1e-7;
/**
 * A bulb that is not burning: its paint, dull, as the night and whatever else is lit about it show it. hue: the light it would give; volts: of its own circuit. Clear glass is next to nothing.
 */
const cold = shader<'vec3'>(`
fn cold(hue: vec4f, night: vec3f, volts: f32) -> vec3f {
  let paint = pow(hue.rgb / max(max(hue.r, max(hue.g, hue.b)), 1e-12), vec3f(0.6)) * mix(0.32, 0.07, hue.a);
  return paint * (night * 0.3183 * 0.62 + vec3f(1.0, 0.6, 0.3) * 0.0011 * volts);
}`);

/** Every old bulb there is. Drawn with the solids and as solid as they: a branch or a sash hides one cleanly, and the haze takes its share by its own distance. */
export class Bulbs {
  readonly sparks: Mesh;
  readonly glass: Mesh;
  /** What the pond's ice shows of them, drawn out toward the eye. */
  readonly mirrored: Mesh;
  private owned: { dispose(): void }[] = [];
  private grid = new Map<number, number[]>();
  private nearAt: InstancedBufferAttribute;
  private nearWay: InstancedBufferAttribute;
  private nearKind: InstancedBufferAttribute;
  private here = [NaN, NaN];
  private count: number;
  private pond: [number, number] = [0, 0];
  private data: { at: Float32Array; way: Float32Array; kind: Float32Array; hue: Float32Array };
  private nearHue: InstancedBufferAttribute;

  constructor(v: View, world: World, power: Power, ice: Record<string, unknown>, private state: unknown) {
    const { head, crate } = world, at = crate.get('bulb_at'), look = crate.get('bulb_look'), n = (this.count = at.length / 3), { size, strength, kinds } = head.bulbs;
    // Place and seed; the way it points and its length; radius, circuit, blink and string; light and whether the glass is clear.
    const a = new Float32Array(n * 4), b = new Float32Array(n * 4), c = new Float32Array(n * 4), d = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) {
      const [x, y, z, kind, color, circuit, blink, dead, buried, clear, string] = look.subarray(i * 11, i * 11 + 11), [r, long] = size[kind], light = strength[kind][color];
      a.set([at[i * 3], at[i * 3 + 1], at[i * 3 + 2], ((i * 0.61803) % 1)], i * 4);
      b.set([x, y, z, long], i * 4);
      c.set([r, circuit, blink, string + circuit * 40], i * 4);
      // A spark is as bright as the glass is: its light over the round it shows. What lies under snow is drawn by the snow.
      // Eyes even the colours out: against a clear bulb of its kind, a red, green or blue one looks nearer to it than the light they throw is.
      const lum = (c: number[]) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2], even = kinds[kind] === 'sodium' ? 1 : (lum(strength[kind][0]) / Math.max(lum(light), 1e-9)) ** 0.62 * 0.62;
      // Old blue was cobalt paint over a weak yellow wire: the darkest bulb of the string, and never electric.
      const cobalt = light[2] > 2 * light[0] && light[2] > 2 * light[1] ? 0.6 : 1;
      const area = Math.PI * r * long * 0.72 * 4, k = Math.max(FAINT, dead ? 0 : (SHOWN * even * cobalt * (1 - buried)) / area);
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
fn spark(corner: vec3f, at: vec4f, way: vec4f, kind: vec4f, hue: vec4f, eye: vec3f, view: mat4x4f, proj: mat4x4f, pixels: vec2f, t: f32, circuits: texture_2d<f32>, state: texture_2d<f32>, night: vec3f) -> mat4x4f {
  let mid = nearest(at.xyz + way.xyz * way.w * 0.45, eye);
  let d = distance(mid, eye);
  let gone = mat4x4f(vec4f(0.0, 0.0, -2.0, 1.0), vec4f(0.0), vec4f(0.0), vec4f(0.0));
  if (d < ${CLOSE.toFixed(1)} || d > ${REACH.toFixed(1)}) { return gone; }
  let own = textureLoad(circuits, vec2i(i32(kind.y), 0), 0);
  let light = hue.rgb * own.rgb * alive(at.w, kind.w, kind.z, t) * keen(state);
  var c = view * vec4f(mid, 1.0);
  // Toward the eye by its own thickness, so it does not sink into the board it hangs on.
  c = vec4f(c.xyz * (1.0 - 0.02 / d), 1.0);
  let p = proj * c;
  let scale = proj[1][1] * pixels.y / d;
  // Seen as film and wet eyes see them: rounder and fatter than the glass is.
  let real = vec2f(kind.x * 2.2, way.w * 0.7) * scale * select(1.0, 2.6, kind.x < 0.004);
  let up = normalize((view * vec4f(way.xyz, 0.0)).xy + vec2f(1e-5));
  let long = length((view * vec4f(way.xyz, 0.0)).xy);
  let half = vec2f(max(real.x, 1.05), max(mix(real.x, real.y, long), 1.05));
  // Dimmed by as much as it was enlarged, though not all the way: a far string is still a string. Minis more so: a hundred of them on one small tree must stay a hundred and not become a glowing hand.
  let less = pow(min(1.0, real.x * mix(real.x, real.y, long) / (half.x * half.y)), select(0.45, 0.95, kind.x < 0.004));
  let o = vec2f(up.y, -up.x) * corner.x * half.x + up * corner.y * half.y;
  // Fades before its next copy could be as near, and is not there where it does not burn.
  let edge = 1.0 - smoothstep(${(REACH - 14).toFixed(1)}, ${REACH.toFixed(1)}, d);
  if (max(light.r, max(light.g, light.b)) * less * edge <= 1e-6 && d > 25.0) { return gone; }
  return mat4x4f(vec4f(p.xy + o / pixels * p.w, p.z, p.w), vec4f((light + cold(hue, night, own.a)) * less * edge, d), vec4f(corner.xy, select(-2.0, hue.a, max(light.r, max(light.g, light.b)) > 1e-4), min(half.x, 8.0)), vec4f(0.0));
}`, [near, alive, keen, cold]);
    const m = new NodeMaterial();
    const s = spark({ night: v.night, corner: positionGeometry, ...all, eye: cameraPosition, view: cameraViewMatrix, proj: cameraProjectionMatrix, pixels: v.pixels, t: v.clock, circuits, state }).toVar() as unknown as { element(i: number): { rgb: never; a: never; xyz: never } & never };
    m.vertexNode = Fn(() => { lit.assign((s.element(1) as { rgb: never }).rgb); away.assign((s.element(1) as { a: never }).a); form.assign(s.element(2)); return s.element(0); })();
    m.fragmentNode = shader(`
fn drawSpark(lit: vec3f, form: vec4f, away: f32) -> vec4f {
  let r = dot(form.xy, form.xy);
  // Below two pixels it is all of its square; larger ones are round.
  if (r > 1.0 && form.w > 1.4) { discard; }
  let whole = select(1.0, 1.27, form.w <= 1.4);
  let most = dot(lit, vec3f(0.62, 0.4, 0.05)); let heart = exp(-r * 4.0);
  // form.z: 0 painted, 1 clear, -2 not burning, and then there is no wire to be seen.
  // The wire is the same hot thing in every bulb, whatever the glass: it shows as a warm heart, less so through the painted ones, and hardly at all through blue.
  let wire = vec3f(1.0, 0.62, 0.3) * most * mix(0.5, 0.75, form.z);
  let glass = lit * mix(1.0, 0.75 + 0.9 * heart, smoothstep(1.2, 3.0, form.w));
  return vec4f((glass + wire * mix(0.12, heart, smoothstep(1.4, 3.0, form.w))) / whole, exp(-${DISTANCE} * away));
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
    const shape = new InstancedBufferGeometry(), most = 1700, room = () => { const x = new InstancedBufferAttribute(new Float32Array(most * 4), 4); return x; };
    shape.setAttribute('position', new Float32BufferAttribute(pos, 3)); shape.setAttribute('normal', new Float32BufferAttribute(nrm, 3)); shape.setIndex(idx);
    this.nearAt = room(); this.nearWay = room(); this.nearKind = room(); this.nearHue = room();
    shape.setAttribute('bAt', this.nearAt); shape.setAttribute('bWay', this.nearWay); shape.setAttribute('bKind', this.nearKind); shape.setAttribute('bHue', this.nearHue);
    shape.instanceCount = 1;
    const bulb = shader<'mat4'>(`
fn bulb(corner: vec3f, normal: vec3f, at: vec4f, way: vec4f, kind: vec4f, hue: vec4f, eye: vec3f, view: mat4x4f, proj: mat4x4f, t: f32, circuits: texture_2d<f32>, state: texture_2d<f32>) -> mat4x4f {
  let foot = nearest(at.xyz, eye); let y = way.xyz;
  let x = normalize(cross(y, select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(y.y) > 0.9))); let z = cross(x, y);
  let p = foot + (x * corner.x + z * corner.z) * kind.x + y * corner.y * way.w;
  let n = x * normal.x + z * normal.z + y * normal.y;
  let d = distance(p, eye); let own = textureLoad(circuits, vec2i(i32(kind.y), 0), 0);
  let shown = step(distance(foot + y * way.w * 0.45, eye), ${CLOSE.toFixed(1)});
  let light = hue.rgb * own.rgb * alive(at.w, kind.w, kind.z, t) * keen(state);
  return mat4x4f(proj * view * vec4f(p, 1.0) * vec4f(1.0, 1.0, 1.0, 1.0) * shown + vec4f(0.0, 0.0, -2.0, 1.0) * (1.0 - shown), vec4f(light, d), vec4f(n, hue.a), vec4f(corner.x, corner.y, corner.z, at.w));
}`, [near, alive, keen]);
    const g = new NodeMaterial(), q = bulb({ corner: positionGeometry, normal: attribute('normal', 'vec3'), ...all, eye: cameraPosition, view: cameraViewMatrix, proj: cameraProjectionMatrix, t: v.clock, circuits, state }).toVar() as never as { element(i: number): never };
    const seen = varyingProperty('vec4', 'vBulbSeen'), tone = varyingProperty('vec3', 'vBulbTone');
    g.vertexNode = Fn(() => { tone.assign(cold({ hue: attribute('bHue', 'vec4'), night: v.night, volts: textureLoad(power.circuits, ivec2(int(attribute('bKind', 'vec4').y), 0)).a }) as never); seen.assign(q.element(1)); form.assign(q.element(2)); side.assign((q.element(3) as { xyz: never }).xyz); return q.element(0); })();
    g.fragmentNode = shader(`
fn drawGlass(seen: vec4f, form: vec4f, inside: vec3f, right: vec3f, up: vec3f, ahead: vec3f, tone: vec3f, night: vec3f) -> vec4f {
  let n = normalize(form.xyz); let facing = clamp(-dot(n, ahead), 0.0, 1.0);
  let light = seen.rgb; let most = max(light.r, max(light.g, light.b));
  // Painted glass glows all over, a little less toward its rim, hotter where the wire is; clear glass is darker and the wire in it nearly white.
  let up_ = (inside.y - 0.42) * 3.2; let level = exp(-up_ * up_);
  let painted = light * (0.62 + 0.38 * facing) * (0.75 + 0.6 * level * facing);
  let wire = exp(-pow(length(vec2f(dot(inside.xz, normalize(right.xz + vec2f(1e-4))) * 1.0, (inside.y - 0.42) * 3.0)) * 2.6, 2.0)) * facing * facing;
  let clear = light * (0.35 + 0.75 * (1.0 - facing)) + (light * 2.0 + vec3f(1.0, 0.62, 0.3) * most * 2.2) * smoothstep(0.35, 0.95, wire);
  let shine = pow(max(0.0, dot(reflect(ahead, n), normalize(vec3f(0.3, 0.8, 0.5)))), 24.0);
  // Off, it is a small painted thing in the dark: light from above on its shoulder, the sky in its rim.
  let off = tone * (0.55 + 0.75 * clamp(n.y * 0.5 + 0.5, 0.0, 1.0)) + night * 0.3183 * (0.03 + 0.25 * pow(1.0 - facing, 4.0) * clamp(n.y + 0.4, 0.0, 1.0) + 0.5 * shine);
  return vec4f(mix(painted, clear, form.w) * 0.8 + off, exp(-${DISTANCE} * seen.w));
}`)({ seen, form, inside: side, right: v.right, up: v.up, ahead: v.ahead, tone, night: v.night }) as never;
    this.glass = new Mesh(shape, g);
    this.glass.frustumCulled = false;

    // --- In the ice: each bulb once more, at the spot of the pond where the eye meets it, a streak lying in the ice itself, so that banks and benches hide it as they should.
    const { pond } = head, pick: number[] = [];
    for (let i = 0; i < n; i++) if (Math.hypot(at[i * 3] - pond.x, at[i * 3 + 2] - pond.z) < 78 && at[i * 3 + 1] > pond.y + 0.3 && d[i * 4] + d[i * 4 + 1] + d[i * 4 + 2] > 0) pick.push(i);
    const streaks = new InstancedBufferGeometry(), take = (from: Float32Array) => { const x = new Float32Array(pick.length * 4); pick.forEach((i, k) => x.set(from.subarray(i * 4, i * 4 + 4), k * 4)); return new InstancedBufferAttribute(x, 4); };
    streaks.setAttribute('position', new Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 3)); streaks.setIndex([0, 1, 2, 0, 2, 3]);
    streaks.setAttribute('bAt', take(a)); streaks.setAttribute('bWay', take(b)); streaks.setAttribute('bKind', take(c)); streaks.setAttribute('bHue', take(d));
    streaks.instanceCount = pick.length;
    const streak = shader<'mat4'>(`
fn streak(corner: vec3f, at: vec4f, way: vec4f, kind: vec4f, hue: vec4f, eye: vec3f, view: mat4x4f, proj: mat4x4f, pixels: vec2f, t: f32, circuits: texture_2d<f32>) -> mat4x4f {
  const ICE = ${(pond.y + 0.012).toFixed(4)};
  let gone = mat4x4f(vec4f(0.0, 0.0, -2.0, 1.0), vec4f(0.0), vec4f(0.0), vec4f(0.0));
  // Not across the edge of the world: the pond is in the middle of it.
  let there = vec3f(at.x, 2.0 * ICE - at.y, at.z); let to = there - eye; let d = length(to);
  let far = distance(eye.xz, vec2f(${pond.x.toFixed(2)}, ${pond.z.toFixed(2)})); if (eye.y < ICE + 0.1 || far > 55.0) { return gone; }
  let meet = eye + to * (eye.y - ICE) / (eye.y - there.y);
  // Ice that has been skated on is rough one way more than the other: a light is drawn out along the line of sight, the more the farther off it is behind the ice.
  let flat = normalize(to.xz); let across = vec2f(flat.y, -flat.x); let near_ = length(meet - eye); let behind = d - near_;
  let long = min(0.55 * near_, (0.05 + 0.035 * behind) * near_ / max(eye.y - ICE, 0.4) * 0.6);
  let half = max(0.006 + 0.0035 * behind, near_ * 0.8 / (proj[1][1] * pixels.y));
  let q = meet.xz + across * corner.x * half + flat * corner.y * long;
  let v = normalize(meet - eye); let f0 = 0.035 + 0.965 * pow(1.0 - clamp(-v.y, 0.0, 1.0), 5.0);
  let size = 2.0 * kind.x * way.w * 0.72;
  // The same light spread over a longer patch, as much as the eye would see of it there.
  let spread = size / max(half * long * 4.0 * clamp(-v.y, 0.05, 1.0), 1e-5) * (near_ * near_) / (d * d);
  return mat4x4f(proj * view * vec4f(q.x, ICE, q.y, 1.0), vec4f(hue.rgb * textureLoad(circuits, vec2i(i32(kind.y), 0), 0).rgb * ${(0.5 / SHOWN).toFixed(2)} * alive(at.w, kind.w, kind.z, t) * f0 * min(spread, 1.0) * smoothstep(55.0, 44.0, far), d), vec4f(corner.xy, q), vec4f(near_, 0.0, 0.0, 0.0));
}`, [alive]);
    const mm = new NodeMaterial(), k = streak({ corner: positionGeometry, ...all, eye: cameraPosition, view: cameraViewMatrix, proj: cameraProjectionMatrix, pixels: v.pixels, t: v.clock, circuits }).toVar() as never as { element(i: number): never };
    mm.vertexNode = Fn(() => { seen.assign(k.element(1)); form.assign(k.element(2)); return k.element(0); })();
    mm.fragmentNode = shader(`
fn drawStreak(seen: vec4f, form: vec4f, air: vec3f, kind: texture_2d<f32>, kindS: sampler, broad: texture_2d<f32>, tile: sampler) -> vec4f {
  let ice = textureSampleLevel(kind, kindS, form.zw * vec2f(${(1 / W).toFixed(8)}, ${(1 / D).toFixed(8)}) + 0.5, 0.0).g;
  let clear = smoothstep(0.3, 0.7, ice) * (1.0 - dusty(form.zw, ice, broad, tile));
  let y = abs(form.y); let shape = exp(-form.x * form.x * 3.0) * (1.0 - y * y) * (0.35 + 0.65 * exp(-y * 4.0));
  return vec4f(seen.rgb * clear * shape * exp(-air.x * max(0.0, seen.w * 0.5)), 0.0);
}`, [dusty])({ seen, form, air: v.air, ...ice }) as never;
    mm.transparent = true; mm.depthWrite = false; mm.side = DoubleSide;
    mm.blending = CustomBlending; mm.blendSrc = OneFactor; mm.blendDst = OneFactor; mm.blendSrcAlpha = ZeroFactor; mm.blendDstAlpha = OneFactor;
    this.mirrored = new Mesh(streaks, mm);
    this.mirrored.frustumCulled = false; this.mirrored.renderOrder = 6;
    this.pond = [pond.x, pond.z];
    this.owned = [quad, m, shape, g, streaks, mm];
  }

  /** The light each bulb strews in the snowy air round it, and in the eye: a soft disc in its own colour, drawn over the air. `clear`: distance to what stands there, as the solids keep it. */
  halos(v: View, power: Power, clear: unknown): Mesh {
    const from = this.sparks.geometry as InstancedBufferGeometry, g = new InstancedBufferGeometry(), m = new NodeMaterial();
    for (const n of ['position', 'bAt', 'bWay', 'bKind', 'bHue']) g.setAttribute(n, from.getAttribute(n));
    g.setIndex(from.getIndex()); g.instanceCount = from.instanceCount;
    const lit = varyingProperty('vec4', 'vHaloLit'), at = varyingProperty('vec3', 'vHaloAt');
    const halo = shader<'mat4'>(`
fn halo(corner: vec3f, at: vec4f, way: vec4f, kind: vec4f, hue: vec4f, eye: vec3f, view: mat4x4f, proj: mat4x4f, pixels: vec2f, t: f32, circuits: texture_2d<f32>, state: texture_2d<f32>) -> mat4x4f {
  let mid = nearest(at.xyz + way.xyz * way.w * 0.45, eye); let d = distance(mid, eye);
  let gone = mat4x4f(vec4f(0.0, 0.0, -2.0, 1.0), vec4f(0.0), vec4f(0.0), vec4f(0.0));
  if (d > 70.0 || d < 0.3 || kind.x > 0.05) { return gone; }
  let light = hue.rgb * textureLoad(circuits, vec2i(i32(kind.y), 0), 0).rgb * alive(at.w, kind.w, kind.z, t) * keen(state);
  if (max(light.r, max(light.g, light.b)) <= 1e-7) { return gone; }
  let p = proj * view * vec4f(mid, 1.0); let scale = proj[1][1] * pixels.y / d;
  // About as wide as a hand held round it; no two alike, since one is painted thicker and another hangs behind a twig.
  let own = 0.62 + 0.75 * fract(at.w * 57.31);
  let r = clamp(0.115 * own * scale * max(0.35, smoothstep(0.0, 0.014, kind.x)), 3.5, 90.0);
  let much = 0.068 * (0.75 + 0.5 * fract(at.w * 23.7)) * (1.0 - smoothstep(45.0, 70.0, d)) * min(1.0, 0.115 * scale / r) * select(1.0, 1.0 / (1.0 + d * d * 0.006), kind.x < 0.004) * smoothstep(0.3, 1.5, d);
  return mat4x4f(vec4f(p.xy + corner.xy * r / pixels * p.w, p.z, p.w), vec4f(light * much, d), vec4f(corner.xy, 0.0, 0.0), vec4f(0.0));
}`, [near, alive, keen]);
    const k = halo({ corner: positionGeometry, at: attribute('bAt', 'vec4'), way: attribute('bWay', 'vec4'), kind: attribute('bKind', 'vec4'), hue: attribute('bHue', 'vec4'), eye: v.eye, view: cameraViewMatrix, proj: cameraProjectionMatrix, pixels: v.pixels, t: v.clock, circuits: texture(power.circuits), state: this.state }).toVar() as never as { element(i: number): { xyz: never } };
    m.vertexNode = Fn(() => { lit.assign(k.element(1) as never); at.assign(k.element(2).xyz); return k.element(0) as never; })();
    m.fragmentNode = shader(`
fn drawHalo(lit: vec4f, at: vec3f, clear: f32) -> vec4f {
  let r2 = dot(at.xy, at.xy); if (r2 >= 1.0) { return vec4f(0.0); }
  let behind = -log(max(clear, 0.0001)) / ${DISTANCE};
  let soft = (1.0 / (1.0 + 14.0 * r2) - 0.0667) * (1.0 - r2);
  return vec4f(lit.rgb * soft * smoothstep(-0.35, -0.05, behind - lit.w), 0.0);
}`)({ lit, at, clear }) as never;
    m.transparent = true; m.depthTest = m.depthWrite = false; m.side = DoubleSide; m.blending = CustomBlending; m.blendSrc = OneFactor; m.blendDst = OneFactor;
    const mesh = new Mesh(g, m);
    mesh.frustumCulled = false; mesh.renderOrder = -1;
    this.owned.push(g, m);
    return mesh;
  }

  private cell(x: number, z: number): number { return (Math.floor(((x + W / 2 + W) % W) / 4) % (W / 4)) * (D / 4) + (Math.floor(((z + D / 2 + D) % D) / 4) % (D / 4)); }

  /** Which bulbs are near enough to be things. */
  follow(eye: Vector3): void {
    this.mirrored.visible = Math.hypot(eye.x - this.pond[0], eye.z - this.pond[1]) < 55;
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