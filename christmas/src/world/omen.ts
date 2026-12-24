import { Group, Mesh, NodeMaterial, Vector3, Vector4 } from 'three/webgpu';
import { Fn as flow, attribute, cameraPosition, cameraProjectionMatrix, cameraViewMatrix, modelWorldMatrix, uniform, varyingProperty } from 'three/tsl';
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
/** Pairs of deer, metres from one to the next, and from the last to the sleigh. */
const PAIRS = 4, APART = 2.45, BEHIND = 2.0;
/** As far off as the page tells distances apart: whatever is farther is written as this, and takes the rest of the air on itself. */
const SEEN = 70;

/**
 * Something passes over, far up in the snow: a line of small shapes that seem to run and a larger one behind them. They are really there, eight bodies and what they pull, a hundred metres up and lit by nothing but the town
 * below; it is the snow in between that never lets anybody be sure.
 */
export class Omen {
  readonly group = new Group();
  /** What the air has to know of it: where its first small light is and how much of it there is, and where the lantern. */
  readonly lead = uniform(new Vector4());
  readonly lantern = uniform(new Vector4());
  onPass: (from: { x: number; y: number; z: number }, seconds: number) => void = () => {};
  private age = -1;
  private here = uniform(0);
  private deer: Mesh[] = [];
  private sleigh?: Mesh;
  private owned: { dispose(): void }[] = [];
  /** Where the bow begins, which way, and to which hand it bends. */
  private from = new Vector3();
  private yaw = 0;
  private bend = 1;

  constructor(private view: View, world: World) {
    const deer = world.moving.get('sky_deer'), sleigh = world.moving.get('sky_sleigh');
    if (!deer || !sleigh) return;
    for (let i = 0; i < PAIRS * 2; i++) this.deer.push(this.make(deer, i * 0.37 + (i % 2) * 0.21, true));
    this.sleigh = this.make(sleigh, 0, false);
    this.group.add(...this.deer, this.sleigh);
    // Once in the first frame, so that no shader is left to be built later.
    this.group.visible = true;
  }

  private make(m: Model, seed: number, runs: boolean): Mesh {
    const part = m.parts.near, g = shapeOf(m, 'near'), n = new NodeMaterial(), v = this.view;
    const p = varyingProperty('vec3', 'vSkyP'), nrm = varyingProperty('vec3', 'vSkyN'), tint = varyingProperty('vec4', 'vSkyTint'), mat = varyingProperty('float', 'vSkyMat');
    const put = shader<'mat4'>(`
fn putSky(place: vec4u, normal: vec4f, leg: f32, t: f32, world: mat4x4f) -> mat4x4f {
  var q = vec3f(place.xyz) / 65535.0 * vec3f(${part.lo.map((x, i) => f(part.hi[i] - x)).join(', ')}) + vec3f(${part.lo.map(f).join(', ')});
  var n = normal.xyz;
${runs ? `  // A gallop: the front pair nearly together, the hind pair half a stride later; knees give as a leg comes forward.
  let run = t * 9.4 + ${f(seed * 6.283)};
  if (leg > 0.12) {
    let hind = leg > 0.62; let far = fract(leg * 2.0 + 0.1) < 0.35;
    let a = 0.62 * sin(run + select(0.0, 2.9, hind) + select(0.0, 0.55, far)); let hip = vec3f(0.0, 0.05, select(0.42, -0.42, hind));
    var d = q - hip; let low = clamp((-d.y - 0.42) / 0.5, 0.0, 1.0);
    d.z -= low * 0.32 * max(0.0, cos(run + select(0.0, 2.9, hind) + select(0.0, 0.55, far))) * 1.0;
    d = vec3f(d.x, d.y * cos(a) - d.z * sin(a), d.y * sin(a) + d.z * cos(a)); q = hip + d;
    n = vec3f(n.x, n.y * cos(a) - n.z * sin(a), n.y * sin(a) + n.z * cos(a));
  }
  q.y += 0.1 * sin(run + 0.8); q += vec3f(0.0, q.z * 0.06 * sin(run), 0.0);` : '  q.y += 0.05 * sin(t * 2.3);'}
  return mat4x4f(vec4f((world * vec4f(q, 1.0)).xyz, f32(place.w)), vec4f(normalize((world * vec4f(n, 0.0)).xyz), 0.0), vec4f(0.0), vec4f(0.0));
}`);
    n.vertexNode = Fn(() => {
      const a = put({ place: attribute('place', 'uvec4'), normal: attribute('normal', 'vec4'), leg: attribute('tint', 'vec4').a, t: v.clock, world: modelWorldMatrix }).toVar() as unknown as { element(i: number): { xyz: never; w: never } };
      p.assign(a.element(0).xyz); mat.assign(a.element(0).w); nrm.assign(a.element(1).xyz); tint.assign(attribute('tint', 'vec4'));
      return cameraProjectionMatrix.mul(cameraViewMatrix).mul(a.element(0).xyz);
    })();
    n.fragmentNode = shader(`
fn drawSky(p: vec3f, n: vec3f, tint: vec4f, mat: f32, eye: vec3f, night: vec3f, here: f32, lantern: vec4f) -> vec4f {
  let away = distance(p, eye); let v = (p - eye) / away; let sky = heaven(v, night);
  // The clouds above it glow a little, and so does the town under it: a back that is nearly the sky's own grey, a belly with a breath of orange, sides that are neither.
  var body = tint.rgb * (night * 0.3183 * 0.55 * max(n.y, 0.0) + vec3f(1.0, 0.55, 0.28) * 0.006 * pow(max(0.25 - 0.75 * n.y, 0.0), 1.5));
  let to = lantern.xyz - p; let far = dot(to, to);
  body += tint.rgb * vec3f(1.0, 0.45, 0.13) * 0.12 * max(0.0, dot(n, normalize(to)) * 0.7 + 0.3) / (0.8 + far);
  // What the page takes for ${SEEN} metres off keeps only the light that comes through the rest.
  let through = exp(-0.005 * max(0.0, away - ${SEEN.toFixed(1)})) * here;
  return vec4f(mix(sky, body, through), exp(-${DISTANCE} * min(away, ${SEEN.toFixed(1)})));
}`, [heaven])({ p, n: nrm, tint, mat, eye: cameraPosition, night: v.night, here: this.here, lantern: this.lantern }) as never;
    const mesh = new Mesh(g, n);
    mesh.frustumCulled = false; mesh.renderOrder = 4; mesh.scale.setScalar(LARGE);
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
    if (u >= 1) this.age = -1;
    const at = (this.age - LASTS / 2) * SPEED, a = this.scratch, b = this.scratch2;
    const stand = (m: Mesh, back: number, side: number) => {
      this.spot(at - back * LARGE, a); this.spot(at - back * LARGE + 0.5, b); b.sub(a);
      m.rotation.set(-Math.atan2(b.y, Math.hypot(b.x, b.z)), Math.atan2(b.x, b.z), 0.16 * this.bend, 'YXZ');
      m.position.copy(this.from).add(a);
      const long = Math.hypot(b.x, b.z);
      m.position.x += (b.z / long) * side * LARGE; m.position.z -= (b.x / long) * side * LARGE;
    };
    this.deer.forEach((m, i) => stand(m, (i >> 1) * APART, i % 2 ? 0.55 : -0.55));
    if (this.sleigh) {
      stand(this.sleigh, (PAIRS - 1) * APART + BEHIND, 0);
      this.sleigh.updateMatrixWorld();
      const l = a.set(0.67, 1.3, -1.67).applyMatrix4(this.sleigh.matrixWorld);
      this.lantern.value.set(l.x, l.y, l.z, this.here.value);
      this.deer[0].updateMatrixWorld();
      const n = a.set(0, 0.62, 1.3).applyMatrix4(this.deer[0].matrixWorld);
      this.lead.value.set(n.x, n.y, n.z, this.here.value);
    }
  }
  /** After the first frame it is drawn only while there is something to see. */
  rest(): void { this.group.visible = this.age >= 0; if (this.age < 0) this.lead.value.w = this.lantern.value.w = this.here.value = 0; }
  dispose(): void { for (const d of this.owned) d.dispose(); }
  private scratch = new Vector3();
  private scratch2 = new Vector3();
}
