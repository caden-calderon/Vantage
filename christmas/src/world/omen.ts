import { Group, InstancedBufferAttribute, type InstancedBufferGeometry, Matrix4, Mesh, NodeMaterial, Vector3, Vector4 } from 'three/webgpu';
import { Fn as flow, attribute, cameraPosition, cameraProjectionMatrix, cameraViewMatrix, int, uniform, uniformArray, varyingProperty } from 'three/tsl';
import { shader } from '../core/shader';
import type { Model, World } from './data';
import { DISTANCE } from './haze';
import { heaven } from './light';
import { shapeOf } from './solids';
import type { View } from './view';

const Fn = flow as unknown as (f: () => unknown) => () => never;
const f = (n: number) => n.toFixed(5);
/** Metres up, metres a second, and how long it is in sight. */
const HIGH = 104, SPEED = 21, LASTS = 24;
/** Metres off over the ground where it is nearest, and how wide the bow is that it flies. */
const AWAY = 78, BOW = 420;
/** A little larger than life, or nobody would see it at all. */
const LARGE = 1.9;
/** Pairs of deer, metres from one to the next, from the last to the sleigh, and from the middle to either side. */
const PAIRS = 4, APART = 2.45, BEHIND = 2.0, BESIDE = 0.55;
/** As far off as the page tells distances apart: whatever is farther is written as this, and takes the rest of the air on itself. */
const SEEN = 70;

type Point = readonly [x: number, y: number, z: number];
/** Bones as tools/props/sky.py numbers them: body, rump, neck, head, four legs, and the three ends of the harness that move with somebody else. The sleigh's come after those of all deer. */
const BONES = 21, TRACE = 18, REIN = 19, YOKE = 20, DEER = PAIRS * 2, SLEIGH = DEER * BONES, LANTERN = SLEIGH + 1, DRIVER = SLEIGH + 2, CAP = SLEIGH + 3;
/** Where they turn, x to the deer's left, y up from the harness, z ahead: PIVOTS in sky.py. A leg's joints from the top, by the left one. */
const RUMP: Point = [0, 0.12, -0.2], NECK: Point = [0, 0.16, 0.46], HEAD: Point = [0, 0.35, 0.95];
const FORE: Point[] = [[0.115, 0.08, 0.4], [0.12, -0.5, 0.4], [0.12, -0.79, 0.395]], HIND: Point[] = [[0.105, 0.12, -0.5], [0.115, -0.17, -0.4], [0.12, -0.44, -0.71], [0.12, -0.79, -0.675]];
/** Of the harness: the collar's ring for the reins and its hook for the traces, the driver's left fist, the crook the lantern hangs from, his seat and the fold of his cap. */
const RING: Point = [0.215, 0.2, 0.43], HOOK: Point = [0.236, 0, 0.44], FIST: Point = [0.2, 0.64, -1.13], CROOK: Point = [0.67, 1.5, -1.66], SEAT: Point = [0, 0.2, -1.75], FOLD: Point = [0.02, 1.36, -1.84];
/** The nose, a berry on the end of the muzzle, and the flame of the lantern. */
const NOSE: Point = [0, 0.2309, 1.3634], FLAME: Point = [0.67, 1.31, -1.66];
/** What can stand before either light, as balls: a deer's muzzle, skull, neck and body, with the bone each is on; the driver, the sack and the tub. */
const LUMPS: [bone: number, at: Point, r: number][] = [[3, [0, 0.23, 1.313], 0.045], [3, [0, 0.279, 1.198], 0.055], [3, [0, 0.375, 1.02], 0.085], [2, [0, 0.17, 0.7], 0.15], [0, [0, 0.05, 0.24], 0.26], [0, [0, 0.07, -0.12], 0.21], [1, [0, 0.12, -0.46], 0.18]];
const LOAD: [bone: number, at: Point, r: number][] = [[DRIVER, [0, 1.17, -1.68], 0.16], [DRIVER, [0, 0.72, -1.72], 0.27], [SLEIGH, [0, 0.55, -2.5], 0.45], [SLEIGH, [0, 0.95, -2.6], 0.28], [SLEIGH, [0, 0.1, -1.6], 0.4], [SLEIGH, [0, 0.25, -2.4], 0.5]];

/** Turns a second, and when in each turn a leg comes down: hind left, hind right, fore left, fore right, then all four are off the ground. */
const PACE = 1.32, DOWN = { hind: [0, 0.09], fore: [0.42, 0.53] };
/** A gallop by eighths of a turn from where a hoof comes down, in degrees, each joint against the one above it, forward positive. For three eighths the leg is straight and goes back under the body; then it folds and is brought
 * forward again. A knee folds its shank back, a hock forward; the foot trails. */
const GAIT = {
  fore: [[34, 13, -12, -38, -34, -2, 34, 46], [0, 0, 0, -8, -70, -102, -64, -12], [10, 24, 18, -28, -55, -50, -30, 0]],
  hind: [[36, 17, -7, -33, -34, -4, 26, 41], [-14, -4, 4, 16, -12, -54, -52, -30], [14, 6, -5, -32, 8, 54, 54, 32], [5, 20, 16, -28, -50, -45, -25, 0]],
};
/** A value from eight that come round again, without a corner. */
const round = (k: number[], at: number) => {
  const x = (at - Math.floor(at)) * 8, i = Math.floor(x), u = x - i, a = k[(i + 7) % 8], b = k[i % 8], c = k[(i + 1) % 8], d = k[(i + 2) % 8];
  return 0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (3 * b - a - 3 * c + d) * u * u * u);
};
const RAD = Math.PI / 180, wave = (at: number, top: number) => Math.cos(2 * Math.PI * (at - top));

/**
 * Something passes over, far up in the snow: a line of small shapes that seem to run and a larger one behind them. They are really there, eight bodies in harness and what they pull, a hundred metres up and lit by
 * nothing but the town below; it is the snow in between that never lets anybody be sure.
 * All of it is two shapes hung on bones that are worked out here, so whatever is tied to something goes where that goes: traces, reins, and the light on the first one's nose.
 */
export class Omen {
  readonly group = new Group();
  /** What the air has to know of it: where its first small light is and how much of it there is, and where the lantern. Either is far under the ground while something stands before it. */
  readonly lead = uniform(new Vector4());
  readonly lantern = uniform(new Vector4());
  /** Where all of it was when a camera's shutter opened, a sixtieth of a second ago, from where it is now; drawn in to the distance the page has it at (SEEN). Whoever follows it with a lens sees it sharp and the sky smeared. */
  readonly past = uniform(new Vector3());
  onPass: (from: { x: number; y: number; z: number }, seconds: number) => void = () => {};
  /** It is out of sight again. */
  onGone: () => void = () => {};
  private age = -1;
  private here = uniform(0);
  /** Where the two lights really are. */
  private nose = uniform(new Vector3());
  private flame = uniform(new Vector3());
  private bones = Array.from({ length: SLEIGH + 4 }, () => new Matrix4().makeScale(0, 0, 0));
  private skeleton = uniformArray(this.bones, 'mat4');
  private owned: { dispose(): void }[] = [];
  /** Where the bow begins, which way, and to which hand it bends. */
  private from = new Vector3();
  private yaw = 0;
  private bend = 1;

  constructor(private view: View, world: World) {
    const deer = world.moving.get('sky_deer'), sleigh = world.moving.get('sky_sleigh');
    if (!deer || !sleigh) return;
    const lit = world.head.palette.findIndex((p) => p[2] === 2);
    this.group.add(this.make(deer, Array.from({ length: DEER }, (_, i) => i), lit), this.make(sleigh, [DEER], lit));
    // Once in the first frame, so that no shader is left to be built later.
    this.group.visible = true;
  }

  private make(m: Model, slots: number[], lit: number): Mesh {
    const part = m.parts.near, g = shapeOf(m, 'near', true) as InstancedBufferGeometry, n = new NodeMaterial(), v = this.view, [u0, v0, u1, v1] = part.tile;
    g.setAttribute('slot', new InstancedBufferAttribute(new Float32Array(slots), 1)); g.instanceCount = slots.length;
    const p = varyingProperty('vec4', 'vSkyP'), nrm = varyingProperty('vec3', 'vSkyN'), tint = varyingProperty('vec4', 'vSkyTint');
    const hang = shader<'vec2'>(`fn hang(coords: vec4f) -> vec2f { return vec2f(${f(u0)}, ${f(v0)}) + coords.xy * vec2f(${f(u1 - u0)}, ${f(v1 - v0)}); }`);
    const put = shader<'mat4'>(`
fn putSky(place: vec4u, normal: vec4f, share: vec2f, slot: f32, one: mat4x4f, two: mat4x4f) -> mat4x4f {
  var q = vec3f(place.xyz) / 65535.0 * vec3f(${part.lo.map((x, i) => f(part.hi[i] - x)).join(', ')}) + vec3f(${part.lo.map(f).join(', ')});
  let shines = place.w == ${lit}u;
  // The first one's nose is a size larger than the others'.
  if (shines && slot < 0.5) { const NOSE = vec3f(${NOSE.map(f).join(', ')}); q = NOSE + (q - NOSE) * 1.35; }
  let bone = one * (1.0 - share.y) + two * share.y;
  return mat4x4f(vec4f((bone * vec4f(q, 1.0)).xyz, select(0.0, 1.0, shines) + 2.0 * slot), vec4f(normalize((bone * vec4f(normal.xyz, 0.0)).xyz + vec3f(1e-9)), 0.0), vec4f(0.0), vec4f(0.0));
}`);
    n.vertexNode = Fn(() => {
      const slot = attribute('slot', 'float'), hung = hang({ coords: attribute('coords', 'vec4') }).toVar() as unknown as { x: { round(): never }; y: never }, base = (slot as unknown as { mul(n: number): never }).mul(BONES);
      const bone = (k: unknown) => this.skeleton.element(int((base as unknown as { add(k: unknown): { round(): never } }).add(k).round()) as never);
      const a = put({ place: attribute('place', 'uvec4'), normal: attribute('normal', 'vec4'), share: hung, slot, one: bone((attribute('tint', 'vec4').a as unknown as { mul(n: number): unknown }).mul(255)), two: bone(hung.x) }).toVar() as unknown as { element(i: number): { xyz: never } };
      p.assign(a.element(0) as never); nrm.assign(a.element(1).xyz); tint.assign(attribute('tint', 'vec4'));
      return cameraProjectionMatrix.mul(cameraViewMatrix).mul(a.element(0).xyz);
    })();
    n.fragmentNode = shader(`
fn drawSky(p: vec4f, n0: vec3f, tint: vec4f, eye: vec3f, night: vec3f, here: f32, flame: vec3f, nose: vec3f) -> vec4f {
  let away = distance(p.xyz, eye); let v = (p.xyz - eye) / away; let sky = heaven(v, night); let n = normalize(n0);
  let slot = floor(p.w * 0.5 + 0.25); let shines = p.w - 2.0 * slot > 0.5;
  // No two coats alike.
  let coat = tint.rgb * select(1.0, 0.78 + 0.44 * fract(slot * 0.618 + 0.3), slot < ${DEER - 0.5});
  // The clouds above it glow a little, and so does the town under it: a back that is nearly the sky's own grey, a belly with a breath of orange, sides that are neither.
  var body = coat * (night * 0.3183 * 0.55 * max(n.y, 0.0) + vec3f(1.0, 0.55, 0.28) * 0.006 * pow(max(0.25 - 0.75 * n.y, 0.0), 1.5));
  let to = flame - p.xyz; let far = dot(to, to);
  body += coat * vec3f(1.0, 0.45, 0.13) * 0.12 * max(0.0, dot(n, normalize(to)) * 0.7 + 0.3) / (0.8 + far);
  let red = nose - p.xyz; let off = dot(red, red);
  body += coat * vec3f(1.0, 0.07, 0.03) * 0.0045 * max(0.0, dot(n, normalize(red)) * 0.8 + 0.2) / (0.1 + off);
  // What burns itself, a little less toward its rim: the flame behind its glass, and one nose. The other seven are only wet.
  if (shines && slot > ${DEER - 0.5}) { body = tint.rgb * 0.05; }
  if (shines && slot < 0.5) { body = vec3f(1.0, 0.045, 0.02) * 0.011 * (0.35 + 0.65 * max(0.0, -dot(n, v))); }
  // What the page takes for ${SEEN} metres off keeps only the light that comes through the rest.
  let through = exp(-0.005 * max(0.0, away - ${SEEN.toFixed(1)})) * here;
  return vec4f(mix(sky, body, through), exp(-${DISTANCE} * min(away, ${SEEN.toFixed(1)})));
}`, [heaven])({ p, n0: nrm, tint, eye: cameraPosition, night: v.night, here: this.here, flame: this.flame, nose: this.nose }) as never;
    const mesh = new Mesh(g, n);
    mesh.frustumCulled = false; mesh.renderOrder = 4;
    this.owned.push(g, n);
    return mesh;
  }

  /** Across the sky ahead of whoever looks that way. */
  pass(eye: Vector3, yaw: number): void {
    if (this.age >= 0) return;
    this.age = 0;
    const side = Math.random() < 0.5 ? 1 : -1, a = yaw + side * (1.45 + 0.2 * Math.random()), half = (SPEED * LASTS) / 2;
    const cx = eye.x - Math.sin(yaw) * AWAY, cz = eye.z - Math.cos(yaw) * AWAY;
    // It bends round whoever stands below.
    this.bend = -side; this.yaw = a;
    const p = this.spot(-half, new Vector3());
    this.from.set(cx, HIGH, cz);
    this.onPass({ x: cx + p.x, y: HIGH, z: cz + p.z }, LASTS);
  }
  shift(x: number, z: number): void { this.from.x += x; this.from.z += z; }

  /** Metres from the middle of the bow to a place `s` metres along it; and the heading there comes from two of them. */
  private spot(s: number, out: Vector3): Vector3 {
    const u = s / BOW, dx = -Math.sin(this.yaw), dz = -Math.cos(this.yaw), on = BOW * Math.sin(u), off = BOW * (1 - Math.cos(u)) * this.bend;
    return out.set(dx * on - dz * off, 5 * Math.sin(s * 0.021) + 0.9 * Math.sin(s * 0.13), dz * on + dx * off);
  }

  update(dt: number): void {
    if (this.age < 0) return;
    this.age += dt;
    const u = this.age / LASTS, ease = (x: number) => { const t = Math.min(1, Math.max(0, x)); return t * t * (3 - 2 * t); };
    this.here.value = ease(u * 6) * ease((1 - u) * 6);
    if (u >= 1) { this.age = -1; if (dt) this.onGone(); }
    this.pose((this.age - LASTS / 2) * SPEED, this.age);
    const { bones, view: { eye, tele } } = this, now = (this.age - LASTS / 2) * SPEED, was = this.spot(now - SPEED / 60, this.past.value).sub(this.spot(now, this.scratch));
    was.multiplyScalar(SEEN / Math.max(SEEN, this.scratch.setFromMatrixPosition(bones[0]).distanceTo(eye.value)));
    // Through a long lens one sees the things themselves, and needs less of the glow that stands for them.
    const glow = this.here.value * (1 - 0.8 * ease((tele.value - 2) / 9)), light = (at: { value: Vector3 }, where: Point, bone: number, into: { value: Vector4 }) => {
      const p = at.value.set(...where).applyMatrix4(bones[bone]);
      into.value.set(p.x, this.hidden(p, eye.value) ? -1e5 : p.y, p.z, glow);
    };
    light(this.nose, NOSE, 3, this.lead);
    light(this.flame, FLAME, LANTERN, this.lantern);
  }

  /** Where everybody is at that place along the bow, at that moment of the run. */
  private pose(at: number, t: number): void {
    const { bones, scratch: a, scratch2: b, turn, spare } = this;
    const stand = (m: Matrix4, back: number, side: number, up: number, pitch: number, size: number) => {
      this.spot(at - back * LARGE, a); this.spot(at - back * LARGE + 0.5, b); b.sub(a);
      const long = Math.hypot(b.x, b.z), slope = Math.atan2(b.y, long) + pitch;
      // The heading first, then up or down along the way, then leaning into the bow.
      m.makeRotationY(Math.atan2(b.x, b.z)).multiply(turn.makeRotationX(-slope)).multiply(turn.makeRotationZ(0.16 * this.bend)).scale(b.set(size, size, size));
      m.setPosition(this.from.x + a.x, this.from.y + a.y, this.from.z + a.z);
      m.multiply(turn.makeTranslation((side * LARGE) / size, (up * LARGE) / size, 0));
    };
    /** A bone on another, turned about its joint: forward, and for some a little to the side. */
    const joint = (into: number, on: number, [x, y, z]: Point, forward: number, aside = 0) => {
      const m = bones[into].copy(bones[on]).multiply(turn.makeTranslation(x, y, z)).multiply(turn.makeRotationX(-forward));
      if (aside) m.multiply(turn.makeRotationZ(aside));
      m.multiply(turn.makeTranslation(-x, -y, -z));
    };
    for (let i = 0; i < DEER; i++) {
      const o = i * BONES, k = t * PACE + i * 0.37 + (i % 2) * 0.21 + 0.05 * Math.sin(t * 0.7 + i * 2.1), size = LARGE * (0.97 + 0.06 * ((i * 0.618) % 1));
      const rock = 5.5 * RAD * wave(k, 0.15);
      stand(bones[o], (i >> 1) * APART, i % 2 ? BESIDE : -BESIDE, 0.055 * wave(k, 0.97), rock, size);
      // Gathered and stretched: the back bends while the hind legs come under it. The head goes against the body, a little late, so that it nods and yet looks ahead.
      joint(o + 1, o, RUMP, 11 * RAD * wave(k, 0.95));
      joint(o + 2, o, NECK, -1.0 * rock + 7 * RAD * wave(k, 0.32) - 3 * RAD, 0.05 * Math.sin(t * 0.8 + i * 1.7));
      joint(o + 3, o + 2, HEAD, -8 * RAD * wave(k, 0.42) + 4 * RAD);
      [-1, 1].forEach((_, side) => {
        const own = (q: Point): Point => (side ? [-q[0], q[1], q[2]] : q), fore = k - DOWN.fore[side], hind = k - DOWN.hind[side];
        FORE.forEach((q, j) => joint(o + 4 + side * 3 + j, j ? o + 3 + side * 3 + j : o, own(q), round(GAIT.fore[j], fore) * RAD));
        HIND.forEach((q, j) => joint(o + 10 + side * 4 + j, j ? o + 9 + side * 4 + j : o + 1, own(q), round(GAIT.hind[j], hind) * RAD));
      });
    }
    stand(bones[SLEIGH], (PAIRS - 1) * APART + BEHIND, 0, 0.03 * Math.sin(t * 2.3), 1.3 * RAD * Math.sin(t * 2.3 - 1.1), LARGE);
    joint(LANTERN, SLEIGH, CROOK, 9 * RAD * Math.sin(t * 2.3 - 2.2) - 7 * RAD, 0.07 * Math.sin(t * 1.7));
    joint(DRIVER, SLEIGH, SEAT, 2.2 * RAD * Math.sin(t * 2.3 - 1.9), 0.02 * Math.sin(t * 1.15));
    joint(CAP, DRIVER, FOLD, 10 * RAD * Math.sin(t * 7.3) + 5 * RAD * Math.sin(t * 11.9), 0.12 * Math.sin(t * 5.1));
    // The harness ends on whoever comes behind: his place, as seen from the one in front.
    for (let i = 0; i < DEER; i++) {
      const o = i * BONES, side = i % 2 ? 1 : -1, next = o + 2 * BONES;
      if (i < DEER - 2) { bones[o + TRACE].copy(bones[next]).multiply(turn.makeTranslation(0, 0, APART)); bones[o + REIN].copy(bones[o + TRACE]); }
      else {
        bones[o + TRACE].copy(bones[SLEIGH]).multiply(turn.makeTranslation(side * BESIDE, 0, APART - HOOK[2] + 0.115));
        // Both reins of a deer run together in one fist.
        bones[o + REIN].copy(bones[DRIVER]).multiply(turn.makeTranslation(side * FIST[0], FIST[1], FIST[2] + 0.07)).multiply(spare.makeScale(0.07, 1, 1)).multiply(turn.makeTranslation(0, -RING[1], APART - RING[2]));
      }
      // And halfway to the one beside him.
      const other = bones[(i ^ 1) * BONES], own = bones[o];
      a.set(0, -0.24, 0.57).applyMatrix4(other); b.set(0, -0.24, 0.57).applyMatrix4(own); a.sub(b).multiplyScalar(0.5);
      bones[o + YOKE].copy(own).premultiply(turn.makeTranslation(a.x, a.y, a.z));
    }
  }

  /** Whether a head, a body or the load stands between a light and the eye. */
  private hidden(p: Vector3, eye: Vector3): boolean {
    const { bones, scratch: c, scratch2: d } = this, long = d.copy(eye).sub(p).length();
    d.divideScalar(long);
    const before = (bone: number, at: Point, r: number) => { const s = c.set(...at).applyMatrix4(bones[bone]).sub(p).dot(d); return s > 0 && c.addScaledVector(d, -s).length() < r * LARGE; };
    for (let i = 0; i < DEER; i++) for (const [bone, at, r] of LUMPS) if (before(i * BONES + bone, at, r)) return true;
    return LOAD.some(([bone, at, r]) => before(bone, at, r));
  }

  /** For whoever films it: that moment of a pass, held. And where a deer is, or behind the last of them the sleigh. */
  hold(age: number): void { this.age = age; this.update(0); }
  where(who: number): Matrix4 { return this.bones[who * BONES]; }

  /** After the first frame it is drawn only while there is something to see. */
  rest(): void { this.group.visible = this.age >= 0; if (this.age < 0) { this.lead.value.w = this.lantern.value.w = this.here.value = 0; this.past.value.set(0, 0, 0); } }
  dispose(): void { for (const d of this.owned) d.dispose(); }
  private scratch = new Vector3();
  private scratch2 = new Vector3();
  private turn = new Matrix4();
  private spare = new Matrix4();
}
