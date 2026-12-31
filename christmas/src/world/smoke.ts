import { CustomBlending, DoubleSide, Float32BufferAttribute, InstancedBufferAttribute, InstancedBufferGeometry, Mesh, type Node, NodeMaterial, OneFactor, OneMinusSrcAlphaFactor, Vector3 } from 'three/webgpu';
import { Fn as flow, attribute, cameraProjectionMatrix, cameraViewMatrix, positionGeometry, sampler, uniform, varyingProperty } from 'three/tsl';
import { shader } from '../core/shader';
import type { World } from './data';
import { outOfWindows } from './flames';
import { DISTANCE } from './haze';
import { D, NEAREST, REACH, W } from './layout';
import { type Light, airAt, heaven } from './light';
import type { View } from './view';

const Fn = flow as unknown as (f: () => unknown) => () => never, near = shader<'vec3'>(NEAREST);
/** Chimneys whose fire is still in, by house: across, up and back from the middle of its front, metres. The dark house has none. Lower ones are furnace pipes in a wall, that puff and rest: exactly where `vents` in tools/houses/extras.py puts them (the `furnace` in the house's sounds). */
const FLUES: Record<string, [number, number, number, number][]> = {
  show: [[-7.6, 7.7, -4.9, 1]], kids: [[-2.9, 6.8, -5, 1]], dinner: [[-5.8, 9.6, -4.3, 1]], couple: [[5.7, 5.9, -4.4, 1]], candles: [[-5.8, 9.5, -4, 1]], blue: [[0, 7.7, -3.6, 1]], engineer: [[8.9, 9.3, -4.3, 0.8]],
  grandmother: [[5.4, 7.9, -3.6, 1]], ladder: [[-9.2, 6.1, -3.6, 0.9]], party: [[3.95, 5.6, -4.17, 1], [9.65, 0.57, -3.6, 0.4]], den: [[-1.75, 0.62, -8.15, 0.4]], icicles: [[-7.25, 0.57, -7, 0.4]],
};

/** A kind of steam. wide: metres from the middle of what steams to its rim, by which all else is counted; tall: where the last of it is gone; pace: how fast it rises, metres a second; much: how thick;
 * lean: how far the wind carries it for each metre up; sky: how much of the night it gets, or -1 for a candle's light and nothing else; fine: how broad its threads are against that width; loose: 0 where it leaves in threads, 1 where it comes up in rags, -1 for one thread out of a wick. */
interface Steam { wide: number; tall: number; pace: number; much: number; lean: number; sky: number; fine: number; loose: number }
/** By the size a spot is given in tools/pack.py: up to each of these it is such steam. */
const STEAMS: [upTo: number, Steam][] = [
  // The spout of a kettle: a jet as thin as a finger.
  [0.065, { wide: 0.02, tall: 0.32, pace: 0.17, much: 1.1, lean: 0, sky: 0, fine: 2, loose: 0.3 }],
  // A cup out in the cold, more of it and leaning; a cup indoors.
  [0.085, { wide: 0.034, tall: 0.36, pace: 0.09, much: 1.7, lean: 0.4, sky: 1, fine: 1.2, loose: 0.1 }],
  [0.1, { wide: 0.036, tall: 0.27, pace: 0.068, much: 0.65, lean: 0, sky: 0, fine: 1, loose: 0 }],
  // A dish, a pot put out to cool, a manhole.
  [0.15, { wide: 0.075, tall: 0.42, pace: 0.11, much: 0.7, lean: 0, sky: 0, fine: 0.8, loose: 0.2 }],
  [0.3, { wide: 0.1, tall: 1.05, pace: 0.22, much: 0.72, lean: 0.45, sky: 1, fine: 1.3, loose: 0.55 }],
  [0.35, { wide: 0.3, tall: 2.7, pace: 0.34, much: 1.8, lean: 0.55, sky: 1, fine: 2.4, loose: 1 }],
];
/** A candle somebody has just blown out, by house, where its wick ends: across, up and out from the middle of the front. Its thread stands up straight for a hand, then begins to curl; the candles still burning light it. */
const SNUFFED: Record<string, [number, number, number]> = { dinner: [-2.75, 1.775, -2.61] };
const THREAD: Steam = { wide: 0.016, tall: 0.44, pace: 0.11, much: 1.6, lean: 0, sky: -1, fine: 0.42, loose: -1 };
/** Rows a card is made of, so that it can bend with the wind. */
const ROWS = 7;

/**
 * What rises. Smoke that stands up out of a chimney in still air, leans, and comes apart in the snow, and the breath of furnaces; and steam: off cups, a kettle, a pot put out to cool, a manhole.
 * Steam is no cloud. It leaves what is hot in a few smooth sheets, drawn thin at once, that one sees where they are folded or on edge: as threads. They are rolled up by the air they push through, part, and are gone.
 */
export class Smoke {
  readonly mesh: Mesh;
  private owned: { dispose(): void }[] = [];
  /** Air that is still moving where the walker has gone by: which way, and how much. */
  private wake = new Vector3();
  private then = 0;

  constructor(private v: View & { clear: Node<'float'> }, world: World, private light: Light, private cloud: Node) {
    const flues: number[] = [], cups: number[] = [], made: number[] = [], look: number[] = [], hut = world.head.things.find((t) => t.asset === 'hut');
    for (const l of world.head.lots) for (const [x, y, z, size] of FLUES[l.name] ?? []) { const c = Math.cos(l.yaw), s = Math.sin(l.yaw); flues.push(l.x + x * c + z * s, l.y + y, l.z - x * s + z * c, size); }
    if (hut) { const c = Math.cos(hut.yaw), s = Math.sin(hut.yaw), x = -0.95, z = -1.95; flues.push(hut.x + x * c + z * s, hut.y + 3.72, hut.z - x * s + z * c, 0.55); }
    (world.head.steam ?? []).forEach(([x, y, z, size], i) => {
      const k = (STEAMS.find(([upTo]) => size <= upTo) ?? STEAMS[STEAMS.length - 1])[1];
      cups.push(x, y, z, (i * 0.618 + 0.13) % 1); made.push(k.wide, k.tall, k.pace, k.much); look.push(k.lean, k.sky, k.fine, k.loose);
    });
    for (const l of world.head.lots) if (SNUFFED[l.name]) {
      const [x, y, z] = SNUFFED[l.name], c = Math.cos(l.yaw), s = Math.sin(l.yaw), k = THREAD;
      cups.push(l.x + x * c + z * s, l.y + y, l.z - x * s + z * c, 0.31); made.push(k.wide, k.tall, k.pace, k.much); look.push(k.lean, k.sky, k.fine, k.loose);
    }
    this.mesh = this.smoke(this.card({ spot: [flues, 4] }));
    if (cups.length) this.mesh.add(this.steam(this.card({ spot: [cups, 4], made: [made, 4], look: [look, 4] })));
    const glow = outOfWindows(v, world, light);
    if (glow) { this.mesh.add(glow); this.owned.push(glow.geometry, glow.material as NodeMaterial); }
  }

  /** A strip of ROWS, one for each spot: across -1 to 1, up 0 to 1. */
  private card(each: Record<string, [number[], number]>): InstancedBufferGeometry {
    const g = new InstancedBufferGeometry(), at: number[] = [], index: number[] = [];
    for (let i = 0; i <= ROWS; i++) { at.push(-1, i / ROWS, 0, 1, i / ROWS, 0); if (i) index.push(2 * i - 2, 2 * i - 1, 2 * i + 1, 2 * i - 2, 2 * i + 1, 2 * i); }
    g.setAttribute('position', new Float32BufferAttribute(at, 3)); g.setIndex(index);
    for (const [name, [list, size]] of Object.entries(each)) { g.setAttribute(name, new InstancedBufferAttribute(new Float32Array(list), size)); g.instanceCount = list.length / size; }
    return g;
  }

  private drawn(g: InstancedBufferGeometry, m: NodeMaterial): Mesh {
    m.transparent = true; m.depthTest = m.depthWrite = false; m.side = DoubleSide; m.blending = CustomBlending; m.blendSrc = OneFactor; m.blendDst = OneMinusSrcAlphaFactor;
    const mesh = new Mesh(g, m);
    mesh.frustumCulled = false; mesh.renderOrder = -1;
    this.owned.push(g, m);
    return mesh;
  }

  private smoke(g: InstancedBufferGeometry): Mesh {
    const { v, light, cloud } = this, at = varyingProperty('vec4', 'vSmokeAt'), p = varyingProperty('vec4', 'vSmokeP'), m = new NodeMaterial();
    const rise = shader<'mat4'>(`
fn rise(corner: vec3f, spot: vec4f, eye: vec3f, gale: vec3f) -> mat4x4f {
  let foot = nearest(spot.xyz, eye); let to = foot.xz - eye.xz; let d = length(to);
  let across = vec3f(-to.y, 0.0, to.x) / max(d, 0.1);
  let big = spot.w; let tall = select(9.0, 2.6, big < 0.5) * (0.6 + 0.4 * big); let h = corner.y;
  // It leans with the wind, more the higher it is. Past what is drawn there is none.
  let lean = vec3f(gale.x, 0.0, gale.z) * h * h * tall * 0.55; let x = corner.x * (0.3 + 2.4 * h) * big * select(0.0, 1.0, d < ${(REACH - 10).toFixed(1)});
  let q = foot + across * x + vec3f(0.0, h * tall, 0.0) + lean;
  // Metres across, not shares of a row: rows are not all as wide, and shares would break along every edge.
  return mat4x4f(vec4f(q, distance(q, eye)), vec4f(x, h, spot.x * 0.37 + spot.z * 0.21, big), vec4f(0.0), vec4f(0.0));
}`, [near]);
    m.vertexNode = Fn(() => {
      const q = rise({ corner: positionGeometry, spot: attribute('spot', 'vec4'), eye: v.eye, gale: v.gale }).toVar() as unknown as { element(i: number): { xyz: never } };
      p.assign(q.element(0) as never); at.assign(q.element(1) as never);
      return cameraProjectionMatrix.mul(cameraViewMatrix).mul(q.element(0).xyz);
    })();
    m.fragmentNode = shader(`
fn drawSmoke(p: vec4f, at: vec4f, t: f32, clear: f32, air: vec3f, night: vec3f, sodium: vec3f, air3: texture_3d<f32>, mains: texture_2d<f32>, smooth_: sampler, cloud: texture_3d<f32>, cloudS: sampler) -> vec4f {
  // Hidden by whatever stands before it, softly.
  let behind = -log(max(clear, 0.0001)) / ${DISTANCE}; let shown = smoothstep(-0.2, 0.6, behind - p.w);
  if (shown <= 0.0) { return vec4f(0.0); }
  let h = at.y; let small = at.w < 0.5; let pace = select(0.09, 0.3, small);
  // It wanders from side to side as it goes up, and turns over on itself.
  let bend = (0.34 * sin(h * 7.0 - t * 0.5 + at.z * 5.0) + 0.2 * sin(h * 15.0 - t * 0.9 + at.z * 9.0)) * smoothstep(0.02, 0.5, h); let x = at.x / ((0.3 + 2.4 * h) * at.w) - bend;
  let q = vec3f(x * (0.12 + 0.3 * h), h * 0.8 - t * pace, at.z + t * 0.012);
  let a = textureSampleLevel(cloud, cloudS, q * vec3f(1.0, 0.8, 1.0), 0.0).x; let b = textureSampleLevel(cloud, cloudS, q * 2.3 + vec3f(a * 0.25, 0.0, 0.3), 0.0).x;
  let body = 1.0 - smoothstep(0.05, 0.62, abs(x + (a - 0.5) * 1.3 * h));
  let puff = select(1.0, smoothstep(0.35, 0.6, sin(t * 0.23 + at.z) * 0.5 + 0.5), small);
  let thick = body * smoothstep(0.2, 0.75, a * 0.6 + b * 0.5 + 0.35 * (1.0 - h)) * smoothstep(0.0, 0.05, h) * (1.0 - smoothstep(0.05, 0.6, h)) * puff;
  let cover = thick * 0.3 * smoothstep(0.35, 0.62, b + 0.25 * (1.0 - h)) * shown;
  if (cover < 0.0004) { return vec4f(0.0); }
  let lit = airAt(p.xyz, sodium, air3, mains, smooth_) * 0.14 + heaven(vec3f(0.0, 0.4, 0.0), night) * 2.6;
  return vec4f(lit * exp(-air.x * p.w), 1.0) * cover;
}`, [airAt, heaven])({ p, at, t: v.clock, clear: v.clear, air: v.air, night: v.night, ...light.place, cloud, cloudS: sampler(cloud as never) }) as never;
    return this.drawn(g, m);
  }

  private steam(g: InstancedBufferGeometry): Mesh {
    const { v, light, cloud } = this, m = new NodeMaterial();
    const p = varyingProperty('vec4', 'vSteamP'), at = varyingProperty('vec4', 'vSteamAt'), lit = varyingProperty('vec4', 'vSteamLit'), way = varyingProperty('vec4', 'vSteamWay'), made = varyingProperty('vec4', 'vSteamMade');
    const wake = uniform(this.wake).onFrameUpdate(() => { this.stir(); return undefined as never; });
    const rise = shader<'mat4'>(`
fn riseSteam(corner: vec3f, spot: vec4f, made: vec4f, look: vec4f, eye: vec3f, gale: vec3f, wake: vec3f, night: vec3f, tele: f32, sodium: vec3f, air3: texture_3d<f32>, mains: texture_2d<f32>, smooth_: sampler) -> mat4x4f {
  let foot = nearest(spot.xyz, eye); let to = foot.xz - eye.xz; let d = max(length(to), 0.1);
  let across = vec3f(-to.y, 0.0, to.x) / d; let h = corner.y; let up = h * made.y;
  // Whoever goes by takes the air along: it bends after them, comes loose, and settles.
  let near_ = exp(-d * d * 0.7); let stir = length(wake) * near_;
  let lean = vec3f(gale.x, 0.0, gale.z) * look.x * made.y * pow(h, 1.4) + vec3f(wake.x, 0.0, wake.z) * near_ * 0.34 * made.y * h * h;
  // Too small to be seen there is none.
  let x = corner.x * (1.9 * made.x + 0.3 * up) * select(0.0, 1.0, d < min(${(REACH - 10).toFixed(1)}, 260.0 * max(made.x, 0.03) * tele));
  let q = foot + across * x + vec3f(0.0, up, 0.0) + lean;
  // Drops as fine as these throw most of the light on, the way it was going: a lamp behind them lights them up, one behind whoever looks hardly at all.
  let v = normalize(foot + vec3f(0.0, 0.5 * made.y, 0.0) - eye); let mid = q + vec3f(0.0, 0.1, 0.0);
  let here = airAt(mid, sodium, air3, mains, smooth_); let back = airAt(mid + v * 0.95, sodium, air3, mains, smooth_); let front = airAt(mid - v * 0.95, sodium, air3, mains, smooth_);
  const Y = vec3f(0.2126, 0.7152, 0.0722); let toward = dot(back, Y) / max(dot(back + front, Y), 1e-7);
  // Not every room's own light was worked out for its air: indoors there is at least so much, while the mains is up.
  let room = vec3f(0.15, 0.062, 0.02) * textureSampleLevel(mains, smooth_, foot.xz * vec2f(${(1 / W).toFixed(8)}, ${(1 / D).toFixed(8)}) + 0.5, 0.0).rgb * (1.0 - look.y);
  var light = (max(here, room) + back * 0.8 + front * 0.25) * mix(0.35, 1.5, smoothstep(0.25, 0.85, toward)) * 0.16 + heaven(vec3f(0.0, 0.4, 0.0), night) * 2.4 * max(look.y, 0.0);
  if (look.y < 0.0) { light = vec3f(0.05, 0.02, 0.0045); }
  // White in any light but a very yellow one: under a bulb it would pass for a flame.
  light = mix(light, dot(light, Y) * vec3f(1.2, 1.0, 0.78), 0.45);
  return mat4x4f(vec4f(q, distance(q, eye)), vec4f(x / made.x, up / made.x, spot.w, stir), vec4f(light, look.z), vec4f(across.xz, look.w, 0.0));
}`, [near, airAt, heaven]);
    m.vertexNode = Fn(() => {
      const mk = attribute('made', 'vec4');
      const q = rise({ corner: positionGeometry, spot: attribute('spot', 'vec4'), made: mk, look: attribute('look', 'vec4'), eye: v.eye, gale: v.gale, wake, night: v.night, tele: v.tele, ...light.place }).toVar() as unknown as { element(i: number): { xyz: never } };
      p.assign(q.element(0) as never); at.assign(q.element(1) as never); lit.assign(q.element(2) as never); way.assign(q.element(3) as never); made.assign(mk);
      return cameraProjectionMatrix.mul(cameraViewMatrix).mul(q.element(0).xyz);
    })();
    m.fragmentNode = shader(`
fn drawSteam(p: vec4f, at: vec4f, lit: vec4f, way: vec4f, made: vec4f, t: f32, pixel: f32, clear: f32, air: vec3f, cloud: texture_3d<f32>, cloudS: sampler) -> vec4f {
  let wide = made.x; let behind = -log(max(clear, 0.0001)) / ${DISTANCE};
  // Only what stands well before the cup hides it: its own rim never does, for steam is not seen before it is over it.
  let shown = smoothstep(-4.5, -1.8, (behind - p.w) / max(wide, 0.03)); if (shown <= 0.0) { return vec4f(0.0); }
  // From here on everything is counted in half widths of the cup, y up from what steams in it.
  let tall = made.y / wide; let y0 = at.y; let seed = at.z; let stir = min(at.w, 1.5); let T = t * made.z / wide; let look = way.xy; let loose = max(way.z, 0.0); let one = step(way.z, -0.5);
  let up = y0 / tall;
  var q = vec2f(at.x, y0);
  // The air it pushes through rolls it up: rings that climb with it and grow, each a little to one side.
  for (var k = 0; k < 2; k++) {
    let n = T / (1.2 * tall) + f32(k) * 0.46 + seed; let u = fract(n); let id = fract(sin(floor(n) * 12.9898 + f32(k) * 4.1 + seed * 78.2) * 43758.5453); let a = id * 6.2832;
    let hub = u * 1.2 * tall; let s = dot(vec2f(cos(a), sin(a)), look); let r = 0.6 + 0.2 * hub; let d = q - vec2f(s * (0.5 + 0.1 * hub), hub);
    let turn = s * (2.7 + 1.5 * stir) * smoothstep(0.06, 0.5, u) * exp(-dot(d, d) / (r * r)); let c = cos(turn); let e = sin(turn);
    q = vec2f(s * (0.5 + 0.1 * hub), hub) + vec2f(d.x * c - d.y * e, d.x * e + d.y * c);
  }
  let y = max(q.y, 0.0);
  // Four threads, the edges and folds of the sheets between them. Drawn together just over the cup, they swing as one, and lose each other further up.
  let swing = (0.05 * pow(y, 1.4) + 0.12 * loose * y) * (1.0 + 1.2 * stir) * mix(1.0, smoothstep(2.0, 11.0, y), one); let apart = 0.15 * max(0.0, y - mix(1.5, 9.0, one)); let pull = mix(mix(0.72, 0.3, smoothstep(0.0, 3.5, y)), 0.85, loose) * (1.0 - 0.94 * one);
  let soft_ = lit.w * (0.045 + 0.028 * y); let w = max(soft_, 0.75 * pixel * p.w / wide); let bright = soft_ / w * 0.06 / (0.06 + soft_ * 0.55);
  var old = 0.0; var sum = 0.0;
  for (var i = 0; i < 4; i++) {
    let f = f32(i); let a = seed * 40.0 + f * 1.9 + 0.13 * t; let lag = f * 0.42 + seed * 20.0;
    let o = vec2f(cos(a), sin(a)) * pull + swing * vec2f(sin(0.95 * (y - T) + lag) + 0.45 * sin(2.1 * (y - T) + 2.0 * lag), cos(0.8 * (y - T) + lag * 1.3) + 0.45 * sin(1.9 * (y - T) - lag)) + apart * vec2f(cos(f * 2.4 + seed * 9.0), sin(f * 2.4 + seed * 9.0));
    let c = dot(o, look); let d = (q.x - c) / w; let own = (0.3 + 0.7 * sin(t * 0.23 + f * 2.3 + seed * 50.0 + y * 0.5) * sin(t * 0.23 + f * 2.3 + seed * 50.0 + y * 0.5)) * (1.0 - smoothstep(0.35 + 0.16 * f, 0.7 + 0.16 * f, up)); sum += exp(-d * d) * bright * own;
    // A sheet has only so much in it, however wide it is drawn.
    if (i > 0) { let lo = min(c, old); let hi = max(c, old); sum += 0.7 * own * smoothstep(-w, w, q.x - lo) * smoothstep(-w, w, hi - q.x) * soft_ / (hi - lo + 2.0 * w); }
    old = c;
  }
  // It comes unevenly, is worn away from thin places first, and is gone.
  let n = textureSampleLevel(cloud, cloudS, vec3f(q.x * 0.085 + seed, (y - T) * 0.05, seed * 7.0 + t * 0.02), 0.0).x;
  let m = textureSampleLevel(cloud, cloudS, vec3f(q.x * 0.21 + n * 0.3, (y - T * 1.15) * 0.1, seed * 3.0 - t * 0.03), 0.0).x;
  let worn = smoothstep(up * 0.85 - 0.1 + 0.2 * loose, up * 0.85 + 0.38 + 0.2 * loose, n * 0.65 + m * 0.35) * mix(1.0, smoothstep(0.2, 0.75, m), min(1.0, up * 2.5 + loose)); let breath = 0.62 + 0.38 * sin(t * 0.37 + seed * 30.0 + n * 2.0);
  let thick = sum * worn * breath * made.w * shown * smoothstep(0.25, 1.5, y0 + 0.4 * loose + one) * (1.0 - smoothstep(0.3, 1.0, up));
  let cover = 1.0 - exp(-thick);
  return vec4f(lit.rgb * exp(-air.x * p.w), 0.55) * cover;
}`)({ p, at, lit, way, made, t: v.clock, pixel: (v.lens as never as { y: { div(n: unknown): unknown } }).y.div((v.pixels as never as { y: unknown }).y), clear: v.clear, air: v.air, cloud, cloudS: sampler(cloud as never) }) as never;
    return this.drawn(g, m);
  }

  /** The air goes along with whoever moves in it, a little late, and is still again a second or two after. */
  private stir(): void {
    const { v, wake } = this, now = v.clock.value, dt = now - this.then, w = v.walk.value;
    this.then = now;
    if (dt <= 0 || dt > 0.5) return;
    const fast = Math.hypot(w.x, w.z) > Math.hypot(wake.x, wake.z) ? 5 : 1.3, k = 1 - Math.exp(-dt * fast);
    wake.x += (w.x - wake.x) * k; wake.z += (w.z - wake.z) * k;
  }

  dispose(): void { for (const d of this.owned) d.dispose(); }
}
