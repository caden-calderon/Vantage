import {
  AddEquation, BufferAttribute, CustomBlending, DataTexture, DoubleSide, FloatType, Group, InstancedBufferAttribute, InstancedBufferGeometry, Matrix4, Mesh, NearestFilter,
  type Node, NodeMaterial, OneFactor, OneMinusSrcAlphaFactor, type PerspectiveCamera, RGBAFormat, Vector3, Vector4,
} from 'three/webgpu';
import { Fn, attribute, sampler, screenCoordinate, screenUV, texture, uniform, varyingProperty, vertexIndex } from 'three/tsl';
import { seeded } from '../../core/random';
import { shader } from '../../core/shader';
import { LAKE_Y } from './layout';
import { SHORE_X } from './shore';
import type { View } from './view';

/** How high the clouds hang over the ice. The channel goes on inside them, but nobody sees that. */
export const CLOUD = 170;
/** Beyond this nothing of the channel comes through the snow, and only the cloud is lit. */
export const LOST = 750;
/** Room for this many pieces of channel, each drawn twice: itself and in the ice. */
const MOST = 1100, PUFFS = 54, GRAINS = 70;
/** Points along the channel that light the air round it. */
const LIGHTS = 8;
/** Brightness of the channel at its first stroke, close up; and its half width in metres, which the light in the air and in the eye makes many times wider. */
const FIERCE = 420, THICK = 0.06;

type P = [number, number, number];
interface Way { at: P[]; strong: number[]; when: number[]; branch: boolean; thick: number }

/**
 * One lightning channel, from the cloud to the foot at 0, 0, 0: long stretches that wander, kinks of every size within them, and
 * branches that leave it downward, thin out and end in the air. The mean bend between neighbouring pieces is near the 16 degrees measured on real ones.
 */
function grow(seed: number, fine: number): Way[] {
  const r = seeded(seed), bell = () => (r() + r() + r() + r() - 2) * 1.73;
  const length = (a: P, b: P) => Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
  /** Bends a straight way: every half again, by a share of its length that is mostly small and now and then large. */
  const wander = (a: P, b: P, rough: number): P[] => {
    let way = [a, b];
    for (let long = length(a, b); long > fine; long /= 2) {
      const next: P[] = [way[0]], calm = Math.min(1, 0.6 + 0.25 * Math.log10(long + 1));
      for (let i = 1; i < way.length; i++) {
        const p = way[i - 1], q = way[i], far = length(p, q) * rough * calm * (long < 50 && r() < 0.16 ? 1.6 : 0.8);
        next.push([(p[0] + q[0]) / 2 + bell() * far, (p[1] + q[1]) / 2 + bell() * far * 0.55, (p[2] + q[2]) / 2 + bell() * far], q);
      }
      way = next;
    }
    return way;
  };
  const ways: Way[] = [], turn = r() * 6.283, off = 14 + 34 * r();
  // The last stretch comes down nearly upright, to meet what reaches up for it.
  const down = 0.13 + 0.08 * r(), knee: P = [Math.cos(turn) * off * down * 0.6 + bell(), CLOUD * down, Math.sin(turn) * off * down * 0.6 + bell()];
  const main = [...wander([Math.cos(turn) * off, CLOUD + 12, Math.sin(turn) * off], knee, 0.125), ...wander(knee, [0, 0, 0], 0.105).slice(1)], n = main.length - 1;
  const slow = [r() * 9, r() * 9, r() * 9];
  // Uneven along its length, and it goes into the cloud by degrees.
  const uneven = (t: number) => 0.85 + 0.3 * Math.sin(slow[0] + t * 11) * Math.sin(slow[1] + t * 27) + 0.18 * Math.sin(slow[2] + t * 71);
  ways.push({ at: main, branch: false, thick: THICK, when: main.map((_, i) => i / n), strong: main.map((p, i) => uneven(i / n) * (0.75 + 0.4 * (i / n)) * Math.min(1, Math.max(0, (CLOUD + 6 - p[1]) / 45)) ** 1.5) });
  const branch = (from: P, along: P, when: number, long: number, strong: number, thick: number, depth: number, spin: number) => {
    const lean = 0.5 + 0.8 * r(), k = Math.hypot(...along) || 1;
    let d: P = [along[0] / k + Math.cos(spin) * lean, along[1] / k - 0.25, along[2] / k + Math.sin(spin) * lean];
    const m = Math.hypot(...d);
    d = [d[0] / m, Math.min(d[1] / m, -0.3), d[2] / m];
    // It never reaches the ground: the first one to do that is the channel.
    const room = (from[1] - 5) / -d[1], reach = Math.min(long, room);
    if (reach < 4) return;
    const way = wander(from, [from[0] + d[0] * reach, from[1] + d[1] * reach, from[2] + d[2] * reach], 0.115), end = way.length - 1;
    ways.push({ at: way, branch: true, thick, when: way.map((_, i) => when + ((i / end) * reach) / CLOUD), strong: way.map((p, i) => strong * (1 - i / end) ** 1.25 * Math.min(1, Math.max(0, (CLOUD - p[1]) / 40))) });
    if (depth < 2) for (let i = 0, twigs = Math.floor(0.6 + 2.6 * r()); i < twigs; i++) {
      const at = Math.floor((0.1 + 0.7 * r()) * end), next = way[Math.min(end, at + 1 + Math.floor(end / 8))], left = 1 - at / end;
      branch(way[at], [next[0] - way[at][0], next[1] - way[at][1], next[2] - way[at][2]], when + ((at / end) * reach) / CLOUD, reach * left * (0.3 + 0.6 * r()), strong * left * (0.25 + 0.4 * r()), thick * 0.75, depth + 1, spin + (r() < 0.5 ? -1 : 1) * (0.9 + 1.2 * r()));
    }
  };
  for (let i = 0, boughs = 7 + Math.floor(6 * r()), spin = r() * 6.283; i < boughs; i++) {
    // More of them low down, where the leader looked for the ground.
    const t = 0.12 + 0.8 * Math.sqrt((i + r()) / boughs) * 0.98, at = Math.min(n - 1, Math.floor(t * n)), next = main[Math.min(n, at + Math.ceil(n / 14))];
    branch(main[at], [next[0] - main[at][0], next[1] - main[at][1], next[2] - main[at][2]], at / n, CLOUD * (0.05 + 0.36 * r() ** 1.8), 0.02 + 0.24 * r() ** 1.9, THICK * 0.6, 0, spin);
    // Neighbours part to different sides.
    spin += 2.4 + bell() * 0.7;
  }
  return ways;
}

/** How much light comes through the air to a pixel from r metres off, through the snow that is really there; 0 behind anything solid. mirrored: by way of the ice, and only where that is bare. */
const passes = shader<'float'>(`
fn passes(pixel: vec2f, uv: vec2f, v: vec3f, r: f32, mirrored: f32, eye: vec3f, solid: texture_2d<f32>, fog: texture_2d<f32>, noise: texture_3d<f32>, noiseS: sampler) -> f32 {
  let a = textureLoad(solid, vec2i(pixel), 0).a;
  // Of the coarse picture's neighbours the deepest: a close one's clear air would make a bright seam along every edge.
  let size = vec2f(textureDimensions(fog)); let c = vec2i(floor(uv * size - 0.5)); let top = vec2i(size) - 1;
  var f = textureLoad(fog, clamp(c, vec2i(0), top), 0).yz;
  for (var i = 1; i < 4; i++) { let g = textureLoad(fog, clamp(c + vec2i(i & 1, i >> 1), vec2i(0), top), 0).yz; if (g.x < f.x) { f = g; } }
  let clear = pow(max(f.x, 1e-6), min(r / max(f.y, 1.0), 6.0));
  if (mirrored < 0.5) {
    let here = exp(-0.02 * r);
    return clear * (1.0 - smoothstep(here * 1.02, here * 1.25 + 0.0002, a));
  }
  if (v.y > -0.004) { return 0.0; }
  let t = (${LAKE_Y.toFixed(2)} - eye.y) / v.y; let ice = exp(-0.02 * t);
  if (abs(a - ice) > 0.03 * ice + 0.0002) { return 0.0; }
  let p = eye + v * t;
  let rafts = smoothstep(0.52, 0.72, textureSampleLevel(noise, noiseS, p * 0.065, 0.0).x * 0.65 + textureSampleLevel(noise, noiseS, p * 0.335, 0.0).x * 0.35);
  return clear * (0.03 + 0.97 * pow(1.0 + v.y, 5.0)) * (1.0 - 0.93 * rafts) * step(t, r);
}`);

const ray = shader<'vec3'>(`
fn ray(uv: vec2f, right: vec3f, up: vec3f, ahead: vec3f, lens: vec2f) -> vec3f {
  let q = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0) * lens;
  return normalize(ahead + right * q.x + up * q.y);
}`);

/** What lightning's light and heat are doing now. Storm leads them. */
export interface Heat {
  /** Main channel, branches, how far it has cooled (0 to 1), how far down the leader has come (above 1.2 there is none). */
  hot: { value: Vector4 };
  /** Light thrown on the surroundings, 1 at the first stroke; the scorched spot; seconds since the hit; 1 where it hit ice in sight. */
  cast: { value: Vector4 };
}

/**
 * The lightning channel itself and what it does where it strikes. Drawn over the air and under the flakes, and only while there is
 * one near enough to be made out. The channel is a line of light, blurred: each piece is an exact stretch of that line, so they add up without a seam.
 */
export class Bolt {
  readonly group = new Group();
  private origin = uniform(new Vector3(0, LAKE_Y, 0));
  private seen = uniform(new Matrix4());
  /** Over the ice, or behind the trees of the far shore. */
  private hidden = uniform(0);
  private channel: Mesh<InstancedBufferGeometry, NodeMaterial>;
  private burst: Mesh<InstancedBufferGeometry, NodeMaterial>;
  private air: Mesh<InstancedBufferGeometry, NodeMaterial>;
  private a = new InstancedBufferAttribute(new Float32Array(MOST * 8), 4);
  private b = new InstancedBufferAttribute(new Float32Array(MOST * 8), 4);
  private c = new InstancedBufferAttribute(new Float32Array(MOST * 8), 4);
  private lights = new DataTexture(new Float32Array(LIGHTS * 4), LIGHTS, 1, RGBAFormat, FloatType);
  private drawn = false;
  private owned: { dispose(): void }[] = [];

  constructor(v: View, heat: Heat, fog: Node, solid: Node, cloud: Node) {
    const pixel = screenCoordinate.xy, uv = screenUV, basis = { right: v.right, up: v.up, ahead: v.ahead, lens: v.lens }, sky = { noise: cloud, noiseS: sampler(cloud as never) };
    const quad = (copies: number) => { const g = new InstancedBufferGeometry(); g.setIndex(new BufferAttribute(new Uint16Array([0, 1, 2, 2, 1, 3]), 1)); g.instanceCount = copies; this.owned.push(g); return g; };
    const mesh = (g: InstancedBufferGeometry, order: number, hides: boolean) => {
      const m = new NodeMaterial();
      m.transparent = true; m.depthTest = m.depthWrite = false; m.side = DoubleSide;
      m.blending = CustomBlending; m.blendEquation = AddEquation; m.blendSrc = OneFactor; m.blendDst = hides ? OneMinusSrcAlphaFactor : OneFactor;
      const mesh = new Mesh(g, m);
      mesh.frustumCulled = false; mesh.renderOrder = order;
      this.owned.push(m);
      this.group.add(mesh);
      return mesh;
    };

    const strip = quad(0);
    strip.setAttribute('boltA', this.a); strip.setAttribute('boltB', this.b); strip.setAttribute('boltC', this.c);
    this.channel = mesh(strip, -1, false);
    // a, b: where a piece begins and ends, and its half width; how much farther than plain light it carries through snow, below 0 in the ice.
    // c: strength at either end, how bright it stays as the channel breaks up, and when the leader came by, less 2 on a branch.
    const lay = shader<'mat4'>(`
fn lay(corner: u32, a: vec4f, b: vec4f, c: vec4f, origin: vec3f, seen: mat4x4f, screen: vec2f, tall: f32, hot: vec4f, eye: vec3f) -> mat4x4f {
  let nothing = mat4x4f(vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0));
  let mirrored = b.w < 0.0; let wide = abs(b.w) < 0.95;
  var p = origin + a.xyz; var q = origin + b.xyz;
  if (mirrored) { p.y = ${(2 * LAKE_Y).toFixed(2)} - p.y; q.y = ${(2 * LAKE_Y).toFixed(2)} - q.y; }
  let e = seen * vec4f(p, 1.0); let f = seen * vec4f(q, 1.0);
  if (min(e.w, f.w) < 1.0) { return nothing; }
  let twig = c.w < 0.0; let when = select(c.w, c.w + 2.0, twig);
  // As it cools it comes apart into beads.
  var now = select(hot.x * mix(1.0, 3.2 * c.z * c.z * c.z * c.z, hot.z), hot.y, twig);
  // Before that the leader feels its way down, faint but for its tips.
  if (hot.w < 1.2) { let gone = hot.w - when; if (gone > 0.0) { now += 0.0012 + 0.012 * exp(-gone * 28.0); } }
  let light = now * max(c.x, c.y);
  if (light < 1e-7) { return nothing; }
  let m = 0.5 * (e.xy / e.w + f.xy / f.w) * screen; let way = f.xy / f.w * screen - e.xy / e.w * screen;
  let long = max(length(way), 1e-3); let dir = way / long;
  let real = a.w * screen.y / tall / (0.5 * (e.w + f.w));
  // The ice is not quite a mirror: what stands high over it is drawn out of true.
  let rough = select(0.0, 0.5 + 0.02 * (origin.y + 0.5 * (a.y + b.y) - ${LAKE_Y.toFixed(2)}), mirrored);
  let sigma = max(real, 0.8) + rough;
  let reach = sigma * select(4.7, 3.4, wide);
  let k = vec2f(f32(corner & 1u), f32(corner >> 1u)) * 2.0 - 1.0;
  let half = 0.5 * long + reach;
  let at = m + dir * k.y * half + vec2f(-dir.y, dir.x) * k.x * reach;
  return mat4x4f(vec4f(at / screen, 0.0, 1.0), vec4f(k.x * reach, k.y * half + 0.5 * long, long, sigma),
    vec4f(c.xy * now * real / sigma, 0.5 * (length(p - eye) + length(q - eye)), b.w), vec4f(0.5 * (a.y + b.y), 0.0, 0.0, 0.0));
}`);
    const form = varyingProperty('vec4', 'vBoltForm'), power = varyingProperty('vec4', 'vBoltPower'), high = varyingProperty('float', 'vBoltHigh');
    this.channel.material.vertexNode = Fn(() => {
      const m = lay({ corner: vertexIndex, a: attribute('boltA', 'vec4'), b: attribute('boltB', 'vec4'), c: attribute('boltC', 'vec4'), origin: this.origin, seen: this.seen, screen: v.pixels, tall: v.lens.y, hot: heat.hot, eye: v.eye }).toVar() as unknown as { element(i: number): Node<'vec4'> };
      form.assign(m.element(1)); power.assign(m.element(2)); high.assign(m.element(3).x);
      return m.element(0);
    })() as never;
    this.channel.material.fragmentNode = shader(`
fn channel(form: vec4f, power: vec4f, high: f32, hot: vec4f, hidden: f32, pixel: vec2f, uv: vec2f, right: vec3f, up: vec3f, ahead: vec3f, lens: vec2f, eye: vec3f, solid: texture_2d<f32>, fog: texture_2d<f32>, noise: texture_3d<f32>, noiseS: sampler) -> vec4f {
  let k = 0.7071 / form.w;
  // A stretch of a line, blurred: a bell across it, and at its ends the bell's own running sum, so the next one carries on exactly.
  let ends = 0.5 * (tanh(1.2 * k * form.y) - tanh(1.2 * k * (form.y - form.z)));
  let across = form.x * k;
  let light = mix(power.x, power.y, clamp(form.y / form.z, 0.0, 1.0)) * exp(-across * across) * ends;
  if (light * ${FIERCE.toFixed(1)} < 1e-5) { return vec4f(0.0); }
  let v = ray(uv, right, up, ahead, lens);
  var t = passes(pixel, uv, v, power.z, step(power.w, 0.0), eye, solid, fog, noise, noiseS);
  // Light bent only a little by a flake still arrives, from beside where it set out.
  t = pow(t, abs(power.w));
  if (hidden > 0.5) { t *= smoothstep(3.5, 9.0, high + 3.0 * sin(v.x * 90.0) * sin(v.z * 173.0)) * step(0.0, power.w); }
  // White hot, blue in the air round it; then it goes the way of iron.
  let warm = smoothstep(0.1, 1.0, hot.z);
  return vec4f(mix(vec3f(0.8, 0.88, 1.08), vec3f(1.0, 0.6, 0.36), warm) * light * t * ${FIERCE.toFixed(1)}, 0.0);
}`, [passes, ray])({ form, power, high, hot: heat.hot, hidden: this.hidden, pixel, uv, ...basis, eye: v.eye, solid, fog, ...sky }) as never;

    // Its light in the snow between, all over the picture. Every point of it lights the air along a ray as one over the square of the
    // way between them, and that has a closed form: how wide an angle of the ray it sees, over how near the ray passes.
    this.lights.minFilter = this.lights.magFilter = NearestFilter;
    this.owned.push(this.lights);
    this.air = mesh(quad(1), -3, false);
    this.air.material.vertexNode = shader(`
fn sheet(i: u32) -> vec4f { return vec4f(f32(i & 1u) * 2.0 - 1.0, f32(i >> 1u) * 2.0 - 1.0, 0.0, 1.0); }`)({ i: vertexIndex }) as never;
    this.air.material.fragmentNode = shader(`
fn lightAir(pixel: vec2f, uv: vec2f, right: vec3f, up: vec3f, ahead: vec3f, lens: vec2f, eye: vec3f, air: vec3f, thrown: vec4f, flash: vec3f, origin: vec3f, lights: texture_2d<f32>, solid: texture_2d<f32>, fog: texture_2d<f32>, noise: texture_3d<f32>, noiseS: sampler) -> vec4f {
  if (thrown.x < 0.0005) { return vec4f(0.0); }
  let v = ray(uv, right, up, ahead, lens);
  let a = textureLoad(solid, vec2i(pixel), 0).a;
  let far = select(-log(max(a, 1e-5)) / 0.02, 900.0, a < 0.0008);
  let thick = air.x * 0.55;
  var sum = 0.0;
  for (var i = 0; i < ${LIGHTS}; i++) {
    let s = textureLoad(lights, vec2i(i, 0), 0);
    let to = origin + s.xyz - eye; let along = dot(to, v); let d = length(to);
    let h = sqrt(max(d * d - along * along, 0.0) + s.w * s.w);
    // The snow in front of the light is what glows toward us; what comes off its far side has the longer way.
    sum += (atan((min(far, 900.0) - along) / h) + atan(along / h)) / h * exp(-thick * (max(along, 0.35 * d) + 0.6 * h));
  }
  var out = sum * ${(1 / LIGHTS).toFixed(5)} * air.x * 62.0;
  // On the ice round its foot.
  if (thrown.w > 0.5 && v.y < -0.004) {
    let t = (${LAKE_Y.toFixed(2)} - eye.y) / v.y; let ice = exp(-0.02 * t);
    if (abs(a - ice) < 0.03 * ice + 0.0002) {
      let p = eye + v * t; let gap = length(p.xz - origin.xz);
      let rafts = smoothstep(0.52, 0.72, textureSampleLevel(noise, noiseS, p * 0.065, 0.0).x * 0.65 + textureSampleLevel(noise, noiseS, p * 0.335, 0.0).x * 0.35);
      out += 26.0 / (gap + 0.7) * exp(-gap * 0.06) * mix(0.05, 0.45, rafts) * passes(pixel, uv, v, t, 0.0, eye, solid, fog, noise, noiseS);
    }
  }
  return vec4f(vec3f(0.66, 0.77, 1.0) * out * thrown.x, 0.0);
}`, [passes, ray])({ pixel, uv, ...basis, eye: v.eye, air: v.air, thrown: heat.cast, flash: v.storm.flash, origin: this.origin, lights: texture(this.lights), solid, fog, ...sky }) as never;

    // Where it strikes: a burst of light, snow and steam thrown up, and a spot that glows on for a while.
    const n = PUFFS + GRAINS + 2, push = new Float32Array(n * 8), kind = new Float32Array(n * 8), r = seeded(71);
    for (let i = 0; i < n; i++) {
      const turn = r() * 6.283, grain = i >= PUFFS && i < PUFFS + GRAINS, low = r() < 0.55, out = grain ? 2.5 + 11 * r() ** 2 : low ? 5 + 13 * r() : 0.5 + 4 * r(), up = grain ? 4 + 15 * r() ** 1.5 : low ? 0.5 + 3 * r() : 4 + 22 * r() ** 1.5;
      for (const side of [0, 1]) {
        push.set([Math.cos(turn) * out, up, Math.sin(turn) * out, grain ? 0.022 + 0.05 * r() ** 2 : 0.45 + 1.1 * r() ** 2], (i + side * n) * 4);
        kind.set([i < PUFFS ? 0 : grain ? 1 : i === n - 1 ? 3 : 2, r(), r(), side], (i + side * n) * 4);
      }
    }
    const spray = quad(n * 2);
    spray.setAttribute('boltPush', new InstancedBufferAttribute(push, 4)); spray.setAttribute('boltKind', new InstancedBufferAttribute(kind, 4));
    this.burst = mesh(spray, -2, true);
    const toss = shader<'mat4'>(`
fn toss(corner: u32, push: vec4f, kind: vec4f, origin: vec3f, seen: mat4x4f, screen: vec2f, tall: f32, thrown: vec4f, gale: vec3f, eye: vec3f) -> mat4x4f {
  let nothing = mat4x4f(vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0));
  if (thrown.w < 0.5) { return nothing; }
  let t = thrown.z; let k = vec2f(f32(corner & 1u), f32(corner >> 1u)) * 2.0 - 1.0;
  var p = vec3f(0.0); var size = push.w; var there = 1.0; var smear = vec2f(0.0);
  if (kind.x < 1.5) {
    let grain = kind.x > 0.5;
    if (t <= 0.0) { return nothing; }
    // Thrown hard and stopped soon by the air: powder at once, crumbs of ice much later.
    let drag = select(2.0 + 1.2 * kind.y, 0.5, grain); let sink = select(0.45, 19.0, grain);
    let gone = (1.0 - exp(-drag * t)) / drag;
    p = vec3f(push.x * gone, (push.y + sink) * gone - sink * t, push.z * gone);
    if (grain) { if (p.y < 0.0) { return nothing; } there = 1.0 - smoothstep(0.7, 1.5, t); }
    else {
      size = push.w * (0.35 + 2.6 * (1.0 - exp(-1.5 * t)) + 0.35 * t);
      p.y = max(p.y, 0.0) + 0.35 * size;
      let slip = t - (1.0 - exp(-t * 1.2)) / 1.2;
      p += vec3f(gale.x, 0.0, gale.z) * slip * (0.5 + 0.5 * kind.z);
      there = smoothstep(0.0, 0.03, t) * exp(-t * (0.35 + 0.6 * kind.z)) * (1.0 - smoothstep(4.0, 6.0, t)) / (1.0 + 0.5 * size);
    }
  } else if (kind.x < 2.5) { size = 1.5; p.y = 0.3; there = thrown.x * thrown.x; }
  else { size = 0.5; there = thrown.y; }
  if (there < 0.0005) { return nothing; }
  p += origin; if (kind.w > 0.5) { p.y = ${(2 * LAKE_Y).toFixed(2)} - p.y; }
  let e = seen * vec4f(p, 1.0);
  if (e.w < 1.0) { return nothing; }
  let scale = screen.y / tall / e.w; let real = size * scale;
  var half = vec2f(max(real, 1.2)); there *= min(1.0, real * real / (half.x * half.x) * select(1.0, 2.5, kind.x == 1.0));
  // A spot on the ice is seen nearly from the side.
  if (kind.x > 2.5) { half.y = max(half.y * max(0.12, (eye.y - origin.y) / e.w), 1.0); }
  return mat4x4f(vec4f((e.xy / e.w * screen + k * half * 1.6) / screen, 0.0, 1.0), vec4f(k * 1.6, kind.x, there), vec4f(length(p - eye), kind.w, kind.y, p.y), vec4f(0.0));
}`);
    const puff = varyingProperty('vec4', 'vBurstForm'), place = varyingProperty('vec4', 'vBurstPlace');
    this.burst.material.vertexNode = Fn(() => {
      const m = toss({ corner: vertexIndex, push: attribute('boltPush', 'vec4'), kind: attribute('boltKind', 'vec4'), origin: this.origin, seen: this.seen, screen: v.pixels, tall: v.lens.y, thrown: heat.cast, gale: v.gale, eye: v.eye }).toVar() as unknown as { element(i: number): Node<'vec4'> };
      puff.assign(m.element(1)); place.assign(m.element(2));
      return m.element(0);
    })() as never;
    this.burst.material.fragmentNode = shader(`
fn spray(puff: vec4f, place: vec4f, thrown: vec4f, glow: vec3f, pixel: vec2f, uv: vec2f, right: vec3f, up: vec3f, ahead: vec3f, lens: vec2f, eye: vec3f, solid: texture_2d<f32>, fog: texture_2d<f32>, noise: texture_3d<f32>, noiseS: sampler) -> vec4f {
  let q = puff.xy; let r2 = dot(q, q);
  if (r2 > 2.5) { return vec4f(0.0); }
  let t = passes(pixel, uv, ray(uv, right, up, ahead, lens), place.x, place.y, eye, solid, fog, noise, noiseS) * puff.w;
  if (t < 1e-6) { return vec4f(0.0); }
  let bell = exp(-2.2 * r2) - 0.004;
  if (puff.z > 2.5) { return vec4f(vec3f(1.0, 0.3, 0.06) * bell * t * 14.0, 0.0); }
  if (puff.z > 1.5) { return vec4f(vec3f(0.85, 0.9, 1.0) * bell * t * 90.0, 0.0); }
  let light = vec3f(0.72, 0.82, 1.0) * thrown.x * 3.4 + vec3f(1.0, 0.32, 0.08) * thrown.y * 0.25 / (1.0 + max(0.0, place.w + 2.1)) + glow * 0.075;
  if (puff.z > 0.5) { return vec4f(light * bell * t * 1.5, 0.0); }
  // Ragged: the cloud noise, a different piece of it for each, and thinner toward its rim.
  let s = textureSampleLevel(noise, noiseS, vec3f(q * 0.11 + place.z * 7.3, place.z * 3.1 + thrown.z * 0.02), 0.0).x * 0.65 + textureSampleLevel(noise, noiseS, vec3f(q * 0.29 - place.z * 5.0, place.z + thrown.z * 0.05), 0.0).x * 0.35;
  let body = max(bell, 0.0) * smoothstep(0.22, 0.7, s + 0.35 * bell);
  return vec4f(light * body * 0.55, body * 0.45) * t;
}`, [passes, ray])({ puff, place, thrown: heat.cast, glow: v.moods.air, pixel, uv, ...basis, eye: v.eye, solid, fog, ...sky }) as never;
  }

  /** A new channel, down to a place on the ice or beyond it. */
  form(seed: number, foot: Vector3, distance: number): void {
    const { a, b, c } = this, fine = Math.max(1.1, distance / 130), r = seeded(seed + 1), ways = grow(seed, fine);
    this.origin.value.set(foot.x, LAKE_Y, foot.z);
    this.hidden.value = Math.abs(foot.x) > SHORE_X ? 1 : 0;
    let n = 0;
    const piece = (p: P, q: P, wide: number, far: number, s: number, e: number, bead: number, when: number) => { if (n >= MOST || Math.max(s, e) < 1e-4) return; a.setXYZW(n, ...p, wide); b.setXYZW(n, ...q, far); c.setXYZW(n, s, e, bead, when); n++; };
    const main = ways[0];
    // Light scattered a little on its way: soft and wide round the channel, and it comes from farther than the channel itself can be seen.
    // Near by it is kept well below what it really is, for the eye's sake; far off there is no need to.
    const more = 1 + 4 * Math.min(1, Math.max(0, (distance - 110) / 200));
    for (const [each, wide, far, k] of [[2, 0.5, 0.78, 0.012], [7, 2.6, 0.6, 0.0022]]) for (let i = 0, step = Math.max(1, Math.round(each / fine)); i < main.at.length - 1; i += step) {
      const j = Math.min(i + step, main.at.length - 1);
      piece(main.at[i], main.at[j], wide, far, main.strong[i] * k * more, main.strong[j] * k * more, 0.76, main.when[i]);
    }
    let bead = r();
    for (const w of ways) for (let i = 0; i < w.at.length - 1; i++) {
      bead += (r() - bead) * 0.75;
      piece(w.at[i], w.at[i + 1], w.thick, 0.96, w.strong[i] * more, w.strong[i + 1] * more, bead, w.branch ? w.when[i] - 2 : w.when[i]);
    }
    // The same again, in the ice.
    for (let i = 0; i < n; i++) { a.copyAt(n + i, a, i); b.copyAt(n + i, b, i); b.setW(n + i, -b.getW(i)); c.copyAt(n + i, c, i); }
    for (const x of [a, b, c]) x.needsUpdate = true;
    this.channel.geometry.instanceCount = this.hidden.value ? n : n * 2;
    const { data } = this.lights.image as { data: Float32Array };
    for (let i = 0; i < LIGHTS; i++) {
      // Closer together toward the ground, each as soft as its neighbours are far.
      const t = ((i + 0.5) / LIGHTS) ** 1.5, high = t * (CLOUD - 15), near = main.at.reduce((m, p) => (Math.abs(p[1] - high) < Math.abs(m[1] - high) ? p : m));
      data.set([near[0], near[1], near[2], Math.max(4, 1.5 * (((i + 1) / LIGHTS) ** 1.5 - (i / LIGHTS) ** 1.5) * CLOUD * 0.8)], i * 4);
    }
    this.lights.needsUpdate = true;
  }

  /** The world was moved under the walker. */
  shift(z: number): void { this.origin.value.z += z; }

  /** Before each frame. The first one draws everything once, dark, so that no shader is left to be built when the first strike comes. */
  update(camera: PerspectiveCamera, heat: Heat): void {
    const { hot, cast } = heat, first = !this.drawn;
    this.drawn = true;
    this.seen.value.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this.channel.visible = first || hot.value.x + hot.value.y > 0 || hot.value.w < 1.2;
    this.air.visible = first || cast.value.x > 0.0005;
    this.burst.visible = first || (cast.value.w > 0.5 && cast.value.z < 6);
  }

  dispose(): void { for (const o of this.owned) o.dispose(); }
}
